//! Fast Fourier Transform (FFT) implementation for CubeCL.
//!
//! This module provides GPU-accelerated FFT and IFFT operations supporting
//! arbitrary input lengths through a combination of algorithms:
//!
//! - **Mixed-radix Cooley-Tukey**: For lengths that factor into small primes (2, 3)
//! - **Bluestein's algorithm**: For arbitrary lengths including large primes
//!
//! # Data Format
//!
//! Complex numbers are represented as pairs of floats in the format `[real, imaginary]`.
//! Input tensors should have shape `[batch_size, length, 2]` where:
//! - `batch_size`: Number of independent FFTs to compute
//! - `length`: The FFT length (any positive integer)
//! - `2`: Real and imaginary components
//!
//! # Example
//!
//! ```rust,ignore
//! use cubecl_std::fft::{fft, ifft};
//!
//! // Compute FFT of input data (any length supported)
//! let output = fft::<R, f32>(&client, input, batch_size, length);
//!
//! // Compute inverse FFT
//! let reconstructed = ifft::<R, f32>(&client, output, batch_size, length);
//! ```
//!
//! # Algorithm Selection
//!
//! The implementation automatically selects the best algorithm:
//! - Power of 2: Uses optimized radix-2 Cooley-Tukey
//! - Factors into 2, 3: Uses mixed-radix Cooley-Tukey
//! - Other lengths: Uses Bluestein's algorithm (converts to power-of-2 convolution)

mod bluestein;
mod factorization;
mod mixed_radix;
mod radix2;

use cubecl_core::prelude::*;
use cubecl_core::server::Handle;
use num_traits::NumCast;

pub use bluestein::fft_bluestein;
pub use mixed_radix::fft_mixed_radix;
pub use radix2::{fft_radix2, ifft_radix2};

use factorization::{factor_fft_length, FftFactorization};

/// Computes the forward Fast Fourier Transform (FFT) of the input data.
///
/// This function automatically selects the best algorithm based on the input length:
/// - Power of 2: Radix-2 Cooley-Tukey
/// - Composite of small primes: Mixed-radix Cooley-Tukey
/// - Other: Bluestein's algorithm
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex data in [batch, length, 2] format
/// * `batch_size` - Number of independent FFTs to compute
/// * `length` - The FFT length (any positive integer)
///
/// # Returns
///
/// A handle to the output data containing the frequency domain representation.
///
/// # Panics
///
/// Panics if `length` is 0.
pub fn fft<R: Runtime, F: Float + CubeElement + NumCast>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
) -> Handle {
    fft_impl::<R, F>(client, input, batch_size, length, false)
}

/// Computes the inverse Fast Fourier Transform (IFFT) of the input data.
///
/// This function automatically selects the best algorithm based on the input length.
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex frequency data in [batch, length, 2] format
/// * `batch_size` - Number of independent IFFTs to compute
/// * `length` - The IFFT length (any positive integer)
///
/// # Returns
///
/// A handle to the output data containing the time domain representation.
/// Note: The output is NOT normalized. Divide by `length` to get the true IFFT.
///
/// # Panics
///
/// Panics if `length` is 0.
pub fn ifft<R: Runtime, F: Float + CubeElement + NumCast>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
) -> Handle {
    fft_impl::<R, F>(client, input, batch_size, length, true)
}

fn fft_impl<R: Runtime, F: Float + CubeElement + NumCast>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
    inverse: bool,
) -> Handle {
    assert!(length > 0, "FFT length must be positive");

    if length == 1 {
        return input;
    }

    let factorization = factor_fft_length(length);

    match factorization {
        FftFactorization::PowerOfTwo => {
            // Use optimized radix-2 algorithm
            if inverse {
                ifft_radix2::<R, F>(client, input, batch_size, length)
            } else {
                fft_radix2::<R, F>(client, input, batch_size, length)
            }
        }
        FftFactorization::MixedRadix(factors) => {
            // Use mixed-radix Cooley-Tukey for composite lengths
            fft_mixed_radix::<R, F>(client, input, batch_size, length, &factors, inverse)
        }
        FftFactorization::RequiresBluestein => {
            // Use Bluestein's algorithm for arbitrary lengths
            fft_bluestein::<R, F>(client, input, batch_size, length, inverse)
        }
    }
}
