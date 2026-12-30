//! Sums of probabilities held as logarithms.

/// `ln(exp(a) + exp(b))`. Neither argument is NaN or `+inf`.
#[inline]
pub(crate) fn log_add_exp(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        return high;
    }
    high + (low - high).exp().ln_1p()
}

/// `ln(sum of exp(values))`, `-inf` for no value. No value is NaN or `+inf`.
pub(crate) fn log_sum_exp(values: &[f64]) -> f64 {
    let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    let sum: f64 = values.iter().map(|&value| (value - top).exp()).sum();
    top + sum.ln()
}
