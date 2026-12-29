//! Against `reference_mv_bocpd` of `tests/_reference_bocpd.py` in one
//! dimension: a float64 NumPy recursion with `scipy` densities.

use crate::fixture::{check, Fixture};

/// Measured: 8.2e-15.
const F64: f64 = 1e-10;
/// Measured: 1.1e-6.
const F32: f64 = 2e-5;

#[test]
fn unbounded_matches_the_numpy_reference() {
    let fixture = Fixture::load("numpy_unbounded");
    let wide = fixture.run::<f64>(None);
    check("unbounded f64", fixture.column_error(&wide, ""), F64);
    assert_eq!(fixture.map_mismatches(&wide, ""), 0);
    let narrow = fixture.run::<f32>(None);
    check("unbounded f32", fixture.column_error(&narrow, ""), F32);
    assert_eq!(fixture.map_mismatches(&narrow, ""), 0);
}

#[test]
fn bounded_matches_the_truncated_numpy_reference() {
    for bound in [1, 5, 20] {
        let fixture = Fixture::load(&format!("numpy_bounded_{bound}"));
        assert_eq!(fixture.scalar("max_run_length") as usize, bound);
        let wide = fixture.run::<f64>(Some(bound));
        check(
            &format!("bound {bound} f64"),
            fixture.column_error(&wide, ""),
            F64,
        );
        assert_eq!(fixture.map_mismatches(&wide, ""), 0);
        let narrow = fixture.run::<f32>(Some(bound));
        check(
            &format!("bound {bound} f32"),
            fixture.column_error(&narrow, ""),
            F32,
        );
        assert_eq!(fixture.map_mismatches(&narrow, ""), 0);
    }
}
