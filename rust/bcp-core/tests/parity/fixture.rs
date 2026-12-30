//! Reads the fixture files and runs the detector on them.

use std::collections::HashMap;

use bcp_core::{online_changepoint_detection, ConstantHazard, Real, RunLengthPosterior, StudentT};

/// One fixture: lines of `key value value ...`.
pub struct Fixture {
    name: String,
    entries: HashMap<String, Vec<f64>>,
}

impl Fixture {
    pub fn load(name: &str) -> Self {
        let path = format!("{}/tests/fixtures/{name}.txt", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let entries = text
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let mut fields = line.split(' ');
                let key = fields.next().expect("a key").to_string();
                let values = fields
                    .map(|v| {
                        v.parse()
                            .unwrap_or_else(|e| panic!("{path}: {key}: {v}: {e}"))
                    })
                    .collect();
                (key, values)
            })
            .collect();
        Self {
            name: name.to_string(),
            entries,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn get(&self, key: &str) -> Option<&[f64]> {
        self.entries.get(key).map(Vec::as_slice)
    }

    pub fn values(&self, key: &str) -> &[f64] {
        self.get(key)
            .unwrap_or_else(|| panic!("{}: no key {key}", self.name))
    }

    pub fn scalar(&self, key: &str) -> f64 {
        match self.values(key) {
            [value] => *value,
            other => panic!("{}: {key} holds {} values", self.name, other.len()),
        }
    }

    pub fn indices(&self, key: &str) -> Vec<usize> {
        self.values(key).iter().map(|&v| v as usize).collect()
    }

    pub fn student_t<T: Real>(&self) -> StudentT<T> {
        StudentT::new(
            self.scalar("alpha"),
            self.scalar("beta"),
            self.scalar("kappa"),
            self.scalar("mu"),
        )
        .expect("a valid prior")
    }

    /// The detector on the fixture's series, prior and constant hazard.
    pub fn run<T: Real>(&self, max_run_length: Option<usize>) -> RunLengthPosterior<T> {
        online_changepoint_detection(
            self.values("data"),
            ConstantHazard::new(self.scalar("lam")).expect("a valid hazard"),
            self.student_t::<T>(),
            max_run_length,
        )
        .expect("the detector runs")
    }

    /// The largest absolute difference between `result` and the columns
    /// stored under `<prefix>col.<t>`. The columns must have equal lengths.
    pub fn column_error<T: Real>(&self, result: &RunLengthPosterior<T>, prefix: &str) -> f64 {
        let mut worst = 0.0_f64;
        for t in self.indices(&format!("{prefix}columns")) {
            let expected = self.values(&format!("{prefix}col.{t}"));
            let actual = result.column(t);
            assert_eq!(actual.len(), expected.len(), "{}: column {t}", self.name);
            for (a, e) in actual.iter().zip(expected) {
                worst = worst.max((a.to_f64() - e).abs());
            }
        }
        worst
    }

    /// The number of columns whose MAP run length differs from the one
    /// stored under `<prefix>map_run_lengths`.
    pub fn map_mismatches<T: Real>(&self, result: &RunLengthPosterior<T>, prefix: &str) -> usize {
        let expected = self.indices(&format!("{prefix}map_run_lengths"));
        assert_eq!(result.map_run_lengths().len(), expected.len());
        result
            .map_run_lengths()
            .iter()
            .zip(&expected)
            .filter(|(a, e)| a != e)
            .count()
    }
}

/// Asserts `measured <= tolerance` and prints both.
pub fn check(what: &str, measured: f64, tolerance: f64) {
    println!("{what}: {measured:.3e} (tolerance {tolerance:.0e})");
    assert!(
        measured <= tolerance,
        "{what}: {measured:e} exceeds {tolerance:e}"
    );
}
