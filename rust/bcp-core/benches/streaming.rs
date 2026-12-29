//! Timings of the kernel on the workloads of `benchmarks/performance.py`.
//!
//! ```text
//! cargo bench -p bcp-core --bench streaming
//! ```
//!
//! Prints the best wall time of `BCP_BENCH_REPEATS` runs (default 5) per
//! workload, size and precision. The series have the shape of
//! `benchmarks/workloads.py` (segment means 0, 2, -1, 1.5 with unit
//! Gaussian noise) but come from a generator in this file, so they are not
//! the same numbers as the NumPy series.

use std::hint::black_box;
use std::time::{Duration, Instant};

use bcp_core::{online_changepoint_detection, ConstantHazard, OnlineDetector, Real, StudentT};

const SEGMENT_MEANS: [f64; 4] = [0.0, 2.0, -1.0, 1.5];
/// `online` in `benchmarks/performance.py`: four equal segments, the whole
/// run-length matrix.
const BATCH_SIZES: [usize; 5] = [250, 500, 1000, 2000, 5000];
/// `streaming`: segments of 250 and `max_run_length = 1000`.
const STREAMING_SIZES: [usize; 2] = [10_000, 50_000];
const STREAMING_SEGMENT: usize = 250;
const STREAMING_BOUND: usize = 1000;

/// Standard normal deviates from splitmix64 and the Box-Muller transform.
struct Noise(u64);

impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * self.uniform()).cos()
    }
}

fn series(observations: usize, segment: usize) -> Vec<f64> {
    let mut noise = Noise(0);
    (0..observations)
        .map(|i| SEGMENT_MEANS[(i / segment) % SEGMENT_MEANS.len()] + noise.normal())
        .collect()
}

fn best_of(repeats: usize, mut run: impl FnMut()) -> Duration {
    (0..repeats)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        })
        .min()
        .expect("at least one repeat")
}

fn report(workload: &str, precision: &str, observations: usize, best: Duration) {
    println!(
        "{workload:<10} {precision:<4} {observations:>7} {:>12.3} ms {:>10.1} ns/observation",
        best.as_secs_f64() * 1e3,
        best.as_secs_f64() * 1e9 / observations as f64,
    );
}

fn batch<T: Real>(precision: &str, repeats: usize) {
    for observations in BATCH_SIZES {
        let data = series(observations, observations / 4);
        let best = best_of(repeats, || {
            let hazard = ConstantHazard::new(observations as f64 / 4.0).unwrap();
            let model = StudentT::<T>::new(0.1, 0.1, 1.0, 0.0).unwrap();
            black_box(online_changepoint_detection(black_box(&data), hazard, model, None).unwrap());
        });
        report("online", precision, observations, best);
    }
}

fn streaming<T: Real>(precision: &str, repeats: usize) {
    for observations in STREAMING_SIZES {
        let data = series(observations, STREAMING_SEGMENT);
        let best = best_of(repeats, || {
            let hazard = ConstantHazard::new(STREAMING_SEGMENT as f64).unwrap();
            let model = StudentT::<T>::new(0.1, 0.1, 1.0, 0.0).unwrap();
            let mut detector = OnlineDetector::new(hazard, model, Some(STREAMING_BOUND)).unwrap();
            for x in black_box(&data) {
                detector.update(x).unwrap();
            }
            black_box(detector.map_run_length());
        });
        report("streaming", precision, observations, best);
    }
}

fn main() {
    let repeats = std::env::var("BCP_BENCH_REPEATS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&repeats| repeats > 0)
        .unwrap_or(5);
    println!("best of {repeats} runs");
    batch::<f32>("f32", repeats);
    batch::<f64>("f64", repeats);
    streaming::<f32>("f32", repeats);
    streaming::<f64>("f64", repeats);
}
