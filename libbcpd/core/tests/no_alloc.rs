//! With `max_run_length` set, `OnlineDetector::update` allocates nothing,
//! up to 16 dimensions.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use bcpd::{
    ConstantHazard, Likelihood, MultivariateT, NormalKnownVariance, OnlineDetector, Poisson, Real,
    StudentT,
};

struct Counting;

thread_local! {
    /// Allocations made by this thread. Per thread, because the test
    /// harness allocates on its own thread while a test runs.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    ALLOCATIONS.with(|n| n.set(n.get() + 1));
}

// SAFETY: every call is forwarded to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn allocations() -> usize {
    ALLOCATIONS.with(Cell::get)
}

/// A level shift, long enough to pass the bound.
fn series() -> Vec<f64> {
    (0..1000)
        .map(|i| f64::from(i % 7) * 0.3 + if i < 500 { 0.0 } else { 4.0 })
        .collect()
}

fn allocations_of_updates<T: Real>(max_run_length: Option<usize>) -> usize {
    let model = StudentT::<T>::new(0.1, 0.1, 1.0, 0.0).unwrap();
    allocations_of(model, &series(), max_run_length)
}

fn allocations_of<T: Real>(
    model: impl Likelihood<T, Observation = f64>,
    data: &[f64],
    max_run_length: Option<usize>,
) -> usize {
    let hazard = ConstantHazard::new(100.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, model, max_run_length).unwrap();
    let before = allocations();
    for x in data {
        detector.update(x).unwrap();
    }
    allocations() - before
}

/// The same series in every one of `dims` dimensions.
fn allocations_of_multivariate_updates(dims: usize, max_run_length: Option<usize>) -> usize {
    let rows: Vec<f64> = series().iter().flat_map(|&x| vec![x; dims]).collect();
    let hazard = ConstantHazard::new(100.0).unwrap();
    let identity: Vec<f64> = (0..dims * dims)
        .map(|i| if i % (dims + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let model = MultivariateT::<f32>::new(dims as f64, 1.0, &vec![0.0; dims], &identity).unwrap();
    let mut detector = OnlineDetector::new(hazard, model, max_run_length).unwrap();
    let before = allocations();
    for x in rows.chunks_exact(dims) {
        detector.update(x).unwrap();
    }
    allocations() - before
}

#[test]
fn a_bounded_update_allocates_nothing() {
    assert_eq!(allocations_of_updates::<f64>(Some(64)), 0);
    assert_eq!(allocations_of_updates::<f32>(Some(64)), 0);
    // The counter works: without a bound the buffers grow.
    assert!(allocations_of_updates::<f64>(None) > 0);

    let normal = NormalKnownVariance::<f32>::default();
    assert_eq!(allocations_of(normal, &series(), Some(64)), 0);
    let counts: Vec<f64> = series().iter().map(|x| x.round()).collect();
    assert_eq!(
        allocations_of(Poisson::<f32>::default(), &counts, Some(64)),
        0
    );

    // Up to 16 dimensions. Above, scoring an observation allocates its
    // work space, once per update.
    assert_eq!(allocations_of_multivariate_updates(3, Some(64)), 0);
    assert_eq!(allocations_of_multivariate_updates(16, Some(64)), 0);
    assert_eq!(allocations_of_multivariate_updates(17, Some(64)), 1000);
}
