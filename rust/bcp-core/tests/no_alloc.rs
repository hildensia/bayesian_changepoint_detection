//! With `max_run_length` set, `OnlineDetector::update` allocates nothing.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use bcp_core::{ConstantHazard, OnlineDetector, Real, StudentT};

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
    let data = series();
    let hazard = ConstantHazard::new(100.0).unwrap();
    let model = StudentT::<T>::new(0.1, 0.1, 1.0, 0.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, model, max_run_length).unwrap();
    let before = allocations();
    for x in &data {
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
}
