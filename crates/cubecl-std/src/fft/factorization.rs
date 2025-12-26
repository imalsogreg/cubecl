//! FFT length factorization utilities.
//!
//! This module provides utilities for factoring FFT lengths to determine
//! the best algorithm to use.

/// Supported radices for mixed-radix FFT.
/// Radix-2 and radix-3 provide efficient coverage for 6-smooth numbers.
/// Lengths with larger prime factors use Bluestein's algorithm.
pub const SUPPORTED_RADICES: &[usize] = &[2, 3];

/// Result of factoring an FFT length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FftFactorization {
    /// Length is a power of 2 - use optimized radix-2
    PowerOfTwo,
    /// Length factors into supported small primes
    MixedRadix(Vec<usize>),
    /// Length has large prime factors - requires Bluestein
    RequiresBluestein,
}

/// Factor an FFT length to determine the best algorithm.
///
/// Returns information about how to best compute the FFT for this length.
/// Factors are returned in ascending order (smallest radix first) for standard
/// Cooley-Tukey DIT processing.
pub fn factor_fft_length(n: usize) -> FftFactorization {
    if n == 0 {
        return FftFactorization::RequiresBluestein;
    }

    if n == 1 {
        return FftFactorization::PowerOfTwo;
    }

    // Check if power of 2
    if n & (n - 1) == 0 {
        return FftFactorization::PowerOfTwo;
    }

    // Try to factor into supported radices
    let mut remaining = n;
    let mut factors = Vec::new();

    for &radix in SUPPORTED_RADICES {
        while remaining % radix == 0 {
            factors.push(radix);
            remaining /= radix;
        }
    }

    if remaining == 1 {
        // Successfully factored into supported radices
        FftFactorization::MixedRadix(factors)
    } else {
        // Has prime factors larger than our supported radices
        FftFactorization::RequiresBluestein
    }
}

/// Find the next power of 2 greater than or equal to n.
pub fn next_power_of_two(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    if n & (n - 1) == 0 {
        return n;
    }
    1 << (usize::BITS - (n - 1).leading_zeros())
}

/// Find the smallest power of 2 that is >= 2n - 1.
/// This is the minimum FFT size needed for Bluestein's algorithm.
pub fn bluestein_fft_size(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    next_power_of_two(2 * n - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_power_of_two() {
        assert_eq!(factor_fft_length(1), FftFactorization::PowerOfTwo);
        assert_eq!(factor_fft_length(2), FftFactorization::PowerOfTwo);
        assert_eq!(factor_fft_length(4), FftFactorization::PowerOfTwo);
        assert_eq!(factor_fft_length(8), FftFactorization::PowerOfTwo);
        assert_eq!(factor_fft_length(1024), FftFactorization::PowerOfTwo);
    }

    #[test]
    fn test_mixed_radix() {
        // 6 = 2 * 3
        assert_eq!(
            factor_fft_length(6),
            FftFactorization::MixedRadix(vec![2, 3])
        );
        // 12 = 2 * 2 * 3
        assert_eq!(
            factor_fft_length(12),
            FftFactorization::MixedRadix(vec![2, 2, 3])
        );
        // 9 = 3 * 3
        assert_eq!(
            factor_fft_length(9),
            FftFactorization::MixedRadix(vec![3, 3])
        );
        // 18 = 2 * 3 * 3
        assert_eq!(
            factor_fft_length(18),
            FftFactorization::MixedRadix(vec![2, 3, 3])
        );
        // 24 = 2 * 2 * 2 * 3
        assert_eq!(
            factor_fft_length(24),
            FftFactorization::MixedRadix(vec![2, 2, 2, 3])
        );
        // 36 = 2 * 2 * 3 * 3
        assert_eq!(
            factor_fft_length(36),
            FftFactorization::MixedRadix(vec![2, 2, 3, 3])
        );
        // 48 = 2 * 2 * 2 * 2 * 3
        assert_eq!(
            factor_fft_length(48),
            FftFactorization::MixedRadix(vec![2, 2, 2, 2, 3])
        );
        // 72 = 2 * 2 * 2 * 3 * 3
        assert_eq!(
            factor_fft_length(72),
            FftFactorization::MixedRadix(vec![2, 2, 2, 3, 3])
        );
    }

    #[test]
    fn test_requires_bluestein() {
        // 5 is prime > 3
        assert_eq!(factor_fft_length(5), FftFactorization::RequiresBluestein);
        // 7 is prime > 3
        assert_eq!(factor_fft_length(7), FftFactorization::RequiresBluestein);
        // 11 is prime > 3
        assert_eq!(factor_fft_length(11), FftFactorization::RequiresBluestein);
        // 13 is prime > 3
        assert_eq!(factor_fft_length(13), FftFactorization::RequiresBluestein);
        // 10 = 2 * 5
        assert_eq!(factor_fft_length(10), FftFactorization::RequiresBluestein);
        // 15 = 3 * 5
        assert_eq!(factor_fft_length(15), FftFactorization::RequiresBluestein);
        // 21 = 3 * 7
        assert_eq!(factor_fft_length(21), FftFactorization::RequiresBluestein);
        // 22 = 2 * 11
        assert_eq!(factor_fft_length(22), FftFactorization::RequiresBluestein);
    }

    #[test]
    fn test_next_power_of_two() {
        assert_eq!(next_power_of_two(0), 1);
        assert_eq!(next_power_of_two(1), 1);
        assert_eq!(next_power_of_two(2), 2);
        assert_eq!(next_power_of_two(3), 4);
        assert_eq!(next_power_of_two(4), 4);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(7), 8);
        assert_eq!(next_power_of_two(8), 8);
        assert_eq!(next_power_of_two(9), 16);
    }

    #[test]
    fn test_bluestein_fft_size() {
        // For n=5: 2*5-1 = 9, next power of 2 is 16
        assert_eq!(bluestein_fft_size(5), 16);
        // For n=7: 2*7-1 = 13, next power of 2 is 16
        assert_eq!(bluestein_fft_size(7), 16);
        // For n=11: 2*11-1 = 21, next power of 2 is 32
        assert_eq!(bluestein_fft_size(11), 32);
    }
}
