//! The floating-point types the kernel runs in.

use std::fmt::{Debug, Display};
use std::ops::{Add, Div, Mul, Sub};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A floating-point type for the detector state: `f32` or `f64`.
///
/// The trait is sealed. Observations and prior parameters are always `f64`;
/// `Real` is the precision of the run-length posterior and of the
/// per-run-length statistics (`Poisson` keeps its statistics in `f64`).
/// `f32` matches the Torch backend, whose online state is float32 by
/// design. `f64` matches the NumPy references.
pub trait Real:
    sealed::Sealed
    + Copy
    + PartialOrd
    + Debug
    + Display
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// `0`.
    const ZERO: Self;
    /// `1`.
    const ONE: Self;
    /// `-inf`, the logarithm of probability zero.
    const NEG_INFINITY: Self;
    /// The smallest positive value with full precision.
    const MIN_POSITIVE: Self;

    /// Rounds an `f64` to this type.
    fn from_f64(value: f64) -> Self;
    /// Widens to `f64` (exact).
    fn to_f64(self) -> f64;
    /// Natural logarithm.
    fn ln(self) -> Self;
    /// `ln(1 + self)`, accurate near zero.
    fn ln_1p(self) -> Self;
    /// Exponential.
    fn exp(self) -> Self;
    /// Square root.
    fn sqrt(self) -> Self;
    /// `sqrt(self^2 + other^2)` without overflow or underflow of the squares.
    fn hypot(self, other: Self) -> Self;
    /// `false` for NaN and for either infinity.
    fn is_finite(self) -> bool;
}

macro_rules! impl_real {
    ($float:ty) => {
        impl Real for $float {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NEG_INFINITY: Self = <$float>::NEG_INFINITY;
            const MIN_POSITIVE: Self = <$float>::MIN_POSITIVE;

            #[inline]
            fn from_f64(value: f64) -> Self {
                value as $float
            }
            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline]
            fn ln(self) -> Self {
                <$float>::ln(self)
            }
            #[inline]
            fn ln_1p(self) -> Self {
                <$float>::ln_1p(self)
            }
            #[inline]
            fn exp(self) -> Self {
                <$float>::exp(self)
            }
            #[inline]
            fn sqrt(self) -> Self {
                <$float>::sqrt(self)
            }
            #[inline]
            fn hypot(self, other: Self) -> Self {
                <$float>::hypot(self, other)
            }
            #[inline]
            fn is_finite(self) -> bool {
                <$float>::is_finite(self)
            }
        }
    };
}

impl_real!(f32);
impl_real!(f64);
