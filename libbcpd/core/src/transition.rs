//! Rows of the offline changepoint table as products with the transition
//! matrix of the changepoints.

use crate::error::Error;
use crate::logspace::{log_add_exp, log_sum_exp};

const NEG_INF: f64 = f64::NEG_INFINITY;

/// `ln 2` in two parts. The high part has 32 trailing zero bits, so its
/// product with an exponent of `f64` is exact.
const LN2_HIGH: f64 = 6.931_471_803_691_238e-1;
const LN2_LOW: f64 = 1.908_214_929_270_587_7e-10;

/// The constants of the row products of the offline changepoint table. The
/// defaults are the ones to use. Other values exist for tests, which send a
/// short series through every branch that a long one takes.
///
/// Row `j` of the table is row `j - 1` times the transition matrix `W`,
/// where `W[a, t]` is the probability that the segment starting at `a` ends
/// at `t`. `W` is at most 1 and does not depend on `j`, so its exponential
/// is taken once and each row costs one product. A row spans far more than
/// the range of `f64`, so the product is not taken at one scale: the
/// previous row is cut into blocks of `block` consecutive entries, each
/// block is divided by a power of two near its largest entry, and the
/// partial sums of the blocks are added with their exponents.
///
/// Two kinds of terms are left out of a product. One is an entry of the
/// previous row more than `exp(log_range)` below the largest of its block.
/// The other is an entry of `W` below `exp(log_floor)`. Every product that
/// is kept is then at least `exp(log_floor - log_range) / 2`, a normal
/// `f64`, so none underflows. For every column the mass left out has an
/// upper bound, and a column whose product exceeds that bound by
/// `exp(margin)` is exact to rounding. Every other column is evaluated by
/// the sum of logarithms, which loses nothing however small.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProductSettings {
    /// Entries of the previous row per block.
    pub block: usize,
    /// An entry this far below the largest of its block, in logarithm, is
    /// left out of the product.
    pub log_range: f64,
    /// A transition probability below this, in logarithm, is left out.
    pub log_floor: f64,
    /// A product is kept if it exceeds the bound on what was left out by
    /// this, in logarithm. 37 is about `1 / f64::EPSILON`.
    pub margin: f64,
}

impl Default for ProductSettings {
    /// The constants of the Python package: blocks of 32, a range of 100,
    /// a floor of -600 and a margin of 37.
    fn default() -> Self {
        Self {
            block: 32,
            log_range: 100.0,
            log_floor: -600.0,
            margin: 37.0,
        }
    }
}

impl ProductSettings {
    /// Rejects constants with which a kept product could underflow.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        let kept = self.log_range - self.log_floor;
        if self.block > 0 && self.log_range >= 0.0 && kept <= 700.0 && self.margin.is_finite() {
            Ok(())
        } else {
            Err(Error::InvalidProductSettings)
        }
    }
}

/// `2^exponent` for an integer `exponent <= 0`, and 0 below `2^-1000`.
#[inline]
fn power_of_two(exponent: f64) -> f64 {
    if exponent < -1000.0 {
        0.0
    } else {
        f64::from_bits(((1023 + exponent as i64) as u64) << 52)
    }
}

/// A sum of positive terms whose sizes span more than the range of `f64`:
/// `mantissa * 2^exponent`. The exponent is an integer held as `f64`: a log
/// prior of -1e9 puts it past the range of `i32`.
#[derive(Debug, Clone, Copy)]
struct ScaledSum {
    mantissa: f64,
    exponent: f64,
}

impl ScaledSum {
    const ZERO: Self = Self {
        mantissa: 0.0,
        exponent: 0.0,
    };

    /// Adds `value * 2^exponent`. `value` is a normal, positive `f64`.
    #[inline]
    fn add(&mut self, value: f64, exponent: f64) {
        debug_assert!(value >= f64::MIN_POSITIVE);
        // value = fraction * 2^own with fraction in [1, 2).
        let bits = value.to_bits();
        let own = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let exponent = exponent + f64::from(own);
        let fraction = f64::from_bits((bits & !(0x7ff << 52)) | (1023 << 52));
        if self.mantissa == 0.0 {
            *self = Self {
                mantissa: fraction,
                exponent,
            };
            return;
        }
        // Scaling by a power of two is exact, and a term more than 2^1000
        // below the other is far below its rounding.
        let above = exponent - self.exponent;
        if above > 0.0 {
            self.mantissa = self.mantissa * power_of_two(-above) + fraction;
            self.exponent = exponent;
        } else {
            self.mantissa += fraction * power_of_two(above);
        }
    }

    fn ln(self) -> f64 {
        if self.mantissa == 0.0 {
            return NEG_INF;
        }
        self.mantissa.ln() + self.exponent * LN2_LOW + self.exponent * LN2_HIGH
    }
}

/// The transition matrix of a series, and the buffers of one row product.
///
/// Rows and columns are indexed from 0 here: row `i` is the segment start
/// `a = i + 1` and column `c` is the changepoint `t = c + 1`, both in
/// `0..size` with `size = n - 2`. `W[i][c]` is 0 for `c < i`, so row `i` is
/// stored from its diagonal on.
pub(crate) struct TransitionRows {
    n: usize,
    size: usize,
    settings: ProductSettings,
    /// Row `i` at `offset(i)`, columns `i..size`.
    transition: Vec<f64>,
    /// `reach[c]`: the number of leading rows that can hold an entry of
    /// column `c` that is below the floor.
    reach: Vec<usize>,
    partial: Vec<f64>,
    sums: Vec<ScaledSum>,
    running: Vec<f64>,
    terms: Vec<f64>,
}

impl TransitionRows {
    /// From `P` (`n` by `n`, row-major), `Q` and `ln g(l)` at `l - 1`.
    ///
    /// The matrix takes `4 n^2` bytes: failing to allocate it is an error
    /// and not an abort.
    pub(crate) fn new(
        p: &[f64],
        q: &[f64],
        log_mass: &[f64],
        settings: &ProductSettings,
    ) -> Result<Self, Error> {
        let n = q.len();
        let size = n - 2;
        let entries = size * (size + 1) / 2;
        let mut transition = Vec::new();
        transition
            .try_reserve_exact(entries)
            .map_err(|_| Error::OutOfMemory {
                bytes: entries.saturating_mul(8),
            })?;
        transition.resize(entries, 0.0);
        let mut reach = vec![0; size];
        let mut filled = 0;
        for i in 0..size {
            let row = &mut transition[filled..filled + size - i];
            filled += size - i;
            // A start with zero evidence is never reached: its row is 0.
            let start = q[i + 1];
            if start == NEG_INF {
                continue;
            }
            // ln W[a, t] = ln(P[a, t] g(t - a + 1) Q[t + 1]) - ln Q[a].
            let segments = &p[(i + 1) * n + i + 1..];
            let later = &q[i + 2..];
            for (k, (((slot, segment), rest), mass)) in row
                .iter_mut()
                .zip(segments)
                .zip(later)
                .zip(log_mass)
                .enumerate()
            {
                let log_transition = segment + rest + mass - start;
                if log_transition >= settings.log_floor {
                    *slot = log_transition.exp();
                } else if log_transition > NEG_INF {
                    reach[i + k] = i + 1;
                }
            }
        }
        Ok(Self {
            n,
            size,
            settings: *settings,
            transition,
            reach,
            partial: vec![0.0; size],
            sums: vec![ScaledSum::ZERO; size],
            running: Vec::with_capacity(size + 1),
            terms: Vec::with_capacity(size),
        })
    }

    /// Where row `i` starts in `transition`.
    fn offset(&self, i: usize) -> usize {
        i * self.size - i * i.saturating_sub(1) / 2
    }

    /// Row `j >= 1` of the table from row `j - 1`. `previous` and `out` are
    /// whole rows of `n - 1` entries, and `out` is `-inf` on entry.
    pub(crate) fn row(
        &mut self,
        j: usize,
        previous: &[f64],
        out: &mut [f64],
        p: &[f64],
        q: &[f64],
        log_mass: &[f64],
    ) {
        // Entry i of the previous row is the mass that a segment starts at
        // row i of W. Rows below j - 1 hold none.
        let first = j - 1;
        let size = self.size;
        let ProductSettings {
            block,
            log_range,
            log_floor,
            margin,
        } = self.settings;
        self.sums[first..].fill(ScaledSum::ZERO);
        let mut dropped = NEG_INF;
        let mut start = first;
        while start < size {
            let end = ((start / block + 1) * block).min(size);
            let top = previous[start..end].iter().copied().fold(NEG_INF, f64::max);
            if top > NEG_INF {
                // The block is divided by 2^scale, which is at least its
                // largest entry and less than twice that.
                let scale = (top / std::f64::consts::LN_2).ceil();
                self.partial[start..].fill(0.0);
                for (i, &entry) in previous.iter().enumerate().take(end).skip(start) {
                    if entry == NEG_INF {
                        continue;
                    }
                    if entry - top < -log_range {
                        dropped = log_add_exp(dropped, entry);
                        continue;
                    }
                    let weight = (entry - scale * LN2_HIGH - scale * LN2_LOW).exp();
                    let offset = self.offset(i);
                    let row = &self.transition[offset..offset + size - i];
                    for (sum, transition) in self.partial[i..].iter_mut().zip(row) {
                        *sum += weight * transition;
                    }
                }
                for (sum, &partial) in self.sums[start..].iter_mut().zip(&self.partial[start..]) {
                    if partial > 0.0 {
                        sum.add(partial, scale);
                    }
                }
            }
            start = end;
        }

        // running[r] is the log mass of the first r entries of the previous
        // row from `first` on. Only columns with an entry below the floor
        // read it.
        let deepest = self.reach[first..].iter().copied().max().unwrap_or(0);
        self.running.clear();
        self.running.push(NEG_INF);
        for &entry in &previous[first..deepest.max(first)] {
            let last = self.running[self.running.len() - 1];
            self.running.push(log_add_exp(last, entry));
        }
        for c in first..size {
            let mut value = self.sums[c].ln();
            // An upper bound on the mass left out of column c, since W <= 1:
            // the entries of the previous row that were dropped, and
            // exp(log_floor) times the entries whose W is below the floor.
            let below = self.reach[c].saturating_sub(first);
            let left_out = log_add_exp(log_floor + self.running[below], dropped);
            if left_out > NEG_INF && value < left_out + margin {
                value = self.log_space(c, first, previous, p, q, log_mass);
            }
            out[c + 1] = value;
        }
    }

    /// Column `c` of a row by the sum of logarithms over rows `first..=c`.
    fn log_space(
        &mut self,
        c: usize,
        first: usize,
        previous: &[f64],
        p: &[f64],
        q: &[f64],
        log_mass: &[f64],
    ) -> f64 {
        let n = self.n;
        self.terms.clear();
        for i in first..=c {
            // A start with zero evidence holds no mass, and the division
            // by its evidence would be 0 / 0.
            let start = q[i + 1];
            if start == NEG_INF {
                continue;
            }
            let head = previous[i] - start;
            self.terms
                .push(p[(i + 1) * n + c + 1] + q[c + 2] + log_mass[c - i] + head);
        }
        log_sum_exp(&self.terms)
    }
}

#[cfg(test)]
mod tests {
    use super::ScaledSum;

    /// `2^e + 2^(e - 1)` for exponents past `i32`, against the closed form
    /// `e ln 2 + ln 1.5`.
    #[test]
    fn a_scaled_sum_holds_exponents_past_32_bits() {
        for exponent in [-3.0e9, -1.0e12, -1.0e300] {
            let mut sum = ScaledSum::ZERO;
            sum.add(1.0, exponent);
            sum.add(0.5, exponent);
            let expected = exponent * std::f64::consts::LN_2 + 1.5_f64.ln();
            assert!(((sum.ln() - expected) / expected).abs() < 1e-15);
        }
    }
}
