//! Bluestein's FFT algorithm for arbitrary-length transforms.
//!
//! This module implements Bluestein's algorithm (also known as the chirp-z transform),
//! which converts an arbitrary-length DFT into a convolution that can be computed
//! using power-of-2 FFTs.
//!
//! The algorithm works by:
//! 1. Multiply input by a chirp signal
//! 2. Convolve with another chirp signal (via FFT)
//! 3. Multiply by chirp again to get the result

use core::f64::consts::PI;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_core as cubecl;
use num_traits::NumCast;

use super::factorization::bluestein_fft_size;
use super::radix2::{fft_radix2, ifft_radix2};

/// Computes FFT using Bluestein's algorithm for arbitrary lengths.
///
/// This algorithm works for any input length by converting the DFT
/// into a convolution computed via power-of-2 FFTs.
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex data in [batch, length, 2] format
/// * `batch_size` - Number of independent FFTs to compute
/// * `length` - The FFT length (any positive integer)
/// * `inverse` - If true, compute inverse FFT
///
/// # Returns
///
/// A handle to the output data.
pub fn fft_bluestein<R: Runtime, F: Float + CubeElement + NumCast>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
    inverse: bool,
) -> Handle {
    if length <= 1 {
        return input;
    }

    // Find the FFT size for the convolution (power of 2 >= 2*length - 1)
    let fft_size = bluestein_fft_size(length);

    // Step 1: Precompute chirp signals on the host and upload
    // b[n] = exp(i * π * n² / N) for forward FFT
    // For inverse: b[n] = exp(-i * π * n² / N)
    let chirp = compute_chirp::<F>(length, fft_size, inverse);
    let chirp_handle = client.create_from_slice(F::as_bytes(&chirp));

    // Step 2: Multiply input by chirp and zero-pad to fft_size
    // For forward FFT: a[n] = x[n] * exp(-iπn²/N)
    let padded = client.empty(batch_size * fft_size * 2 * core::mem::size_of::<F>());
    launch_chirp_multiply_and_pad::<R, F>(
        client,
        &input,
        &chirp_handle,
        &padded,
        batch_size,
        length,
        fft_size,
        false, // do NOT conjugate - use chirp directly
    );

    // Step 3: Prepare the chirp convolution kernel (conjugate of chirp, wrapped)
    // For forward FFT: b[n] = exp(+iπn²/N) = conj(chirp)
    let chirp_kernel = prepare_chirp_kernel_conjugate::<F>(&chirp, length, fft_size);
    let chirp_kernel_handle = client.create_from_slice(F::as_bytes(&chirp_kernel));

    // Step 4: FFT both signals
    let padded_fft = fft_radix2::<R, F>(client, padded, batch_size, fft_size);
    let chirp_fft = fft_radix2::<R, F>(client, chirp_kernel_handle, 1, fft_size);

    // Step 5: Pointwise complex multiplication
    let product = client.empty(batch_size * fft_size * 2 * core::mem::size_of::<F>());
    launch_complex_multiply::<R, F>(
        client,
        &padded_fft,
        &chirp_fft,
        &product,
        batch_size,
        fft_size,
    );

    // Step 6: Inverse FFT
    let conv_result = ifft_radix2::<R, F>(client, product, batch_size, fft_size);

    // Step 7: Multiply by chirp and extract result (first N elements, scaled)
    // For forward FFT: X[k] = result[k] * exp(-iπk²/N) = result[k] * chirp[k]
    let output = client.empty(batch_size * length * 2 * core::mem::size_of::<F>());
    launch_chirp_multiply_and_extract::<R, F>(
        client,
        &conv_result,
        &chirp_handle,
        &output,
        batch_size,
        length,
        fft_size,
        false, // do NOT conjugate - use chirp directly
    );

    output
}

/// Compute the chirp signal: b[n] = exp(i * sign * π * n² / N)
/// For forward FFT (inverse=false): chirp = exp(-iπn²/N), so sign = -1
/// For inverse FFT (inverse=true): chirp = exp(+iπn²/N), so sign = +1
fn compute_chirp<F: Float + CubeElement + NumCast>(
    length: usize,
    fft_size: usize,
    inverse: bool,
) -> Vec<F> {
    let zero: F = NumCast::from(0.0f64).unwrap();
    let mut chirp = vec![zero; fft_size * 2];
    // For forward FFT: exp(-iπn²/N), for inverse: exp(+iπn²/N)
    let sign: f64 = if inverse { 1.0 } else { -1.0 };

    for n in 0..length {
        let angle: f64 = sign * PI * (n * n) as f64 / length as f64;
        chirp[n * 2] = NumCast::from(angle.cos()).unwrap(); // real
        chirp[n * 2 + 1] = NumCast::from(angle.sin()).unwrap(); // imag
    }

    chirp
}

/// Prepare the chirp convolution kernel with conjugated values.
/// Places conj(chirp[0..N-1]) at the start and conj(chirp[N-1..1]) wrapped at the end.
/// This is needed because we convolve with exp(+iπn²/N) = conj(exp(-iπn²/N)).
fn prepare_chirp_kernel_conjugate<F: Float + CubeElement + NumCast>(
    chirp: &[F],
    length: usize,
    fft_size: usize,
) -> Vec<F> {
    let zero: F = NumCast::from(0.0f64).unwrap();
    let mut kernel = vec![zero; fft_size * 2];

    // First part: conj(chirp[0..N-1])
    for n in 0..length {
        kernel[n * 2] = chirp[n * 2]; // real stays same
        kernel[n * 2 + 1] = zero - chirp[n * 2 + 1]; // negate imag for conjugate
    }

    // Wrapped part: conj(chirp[N-1..1]) at positions [M-N+1..M-1]
    for n in 1..length {
        let dest_idx = fft_size - n;
        kernel[dest_idx * 2] = chirp[n * 2]; // real stays same
        kernel[dest_idx * 2 + 1] = zero - chirp[n * 2 + 1]; // negate imag for conjugate
    }

    kernel
}

fn launch_chirp_multiply_and_pad<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: &Handle,
    chirp: &Handle,
    output: &Handle,
    batch_size: usize,
    length: usize,
    fft_size: usize,
    conjugate: bool,
) {
    let total_output_elements = batch_size * fft_size;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_output_elements as u32 + 255) / 256, 1, 1);

    unsafe {
        chirp_multiply_pad_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(input, batch_size * length * 2, 1),
            ArrayArg::from_raw_parts::<F>(chirp, fft_size * 2, 1),
            ArrayArg::from_raw_parts::<F>(output, batch_size * fft_size * 2, 1),
            ScalarArg::new(length as u32),
            ScalarArg::new(fft_size as u32),
            ScalarArg::new(conjugate as u32),
        )
        .expect("Chirp multiply and pad kernel launch failed");
    }
}

#[cube(launch_unchecked)]
fn chirp_multiply_pad_kernel<F: Float>(
    input: &Array<F>,
    chirp: &Array<F>,
    output: &mut Array<F>,
    length: u32,
    fft_size: u32,
    conjugate: u32,
) {
    let idx = ABSOLUTE_POS;
    let batch_idx = idx / fft_size;
    let local_idx = idx % fft_size;

    let out_real_idx = (batch_idx * fft_size + local_idx) * 2;
    let out_imag_idx = out_real_idx + 1;

    if out_imag_idx < output.len() {
        if local_idx < length {
            // Within input range: multiply by conjugate of chirp
            let in_real_idx = (batch_idx * length + local_idx) * 2;
            let in_imag_idx = in_real_idx + 1;

            let x_real = input[in_real_idx];
            let x_imag = input[in_imag_idx];

            let c_real = chirp[local_idx * 2];
            let c_imag_raw = chirp[local_idx * 2 + 1];

            // Conjugate if requested
            let c_imag = if conjugate != 0 { -c_imag_raw } else { c_imag_raw };

            // Complex multiplication: (x_real + i*x_imag) * (c_real + i*c_imag)
            output[out_real_idx] = x_real * c_real - x_imag * c_imag;
            output[out_imag_idx] = x_real * c_imag + x_imag * c_real;
        } else {
            // Zero padding
            output[out_real_idx] = F::new(0.0);
            output[out_imag_idx] = F::new(0.0);
        }
    }
}

fn launch_complex_multiply<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    a: &Handle,
    b: &Handle,
    output: &Handle,
    batch_size: usize,
    length: usize,
) {
    let total_elements = batch_size * length;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_elements as u32 + 255) / 256, 1, 1);

    unsafe {
        complex_multiply_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(a, batch_size * length * 2, 1),
            ArrayArg::from_raw_parts::<F>(b, length * 2, 1),
            ArrayArg::from_raw_parts::<F>(output, batch_size * length * 2, 1),
            ScalarArg::new(length as u32),
        )
        .expect("Complex multiply kernel launch failed");
    }
}

#[cube(launch_unchecked)]
fn complex_multiply_kernel<F: Float>(
    a: &Array<F>,
    b: &Array<F>,
    output: &mut Array<F>,
    length: u32,
) {
    let idx = ABSOLUTE_POS;
    let batch_idx = idx / length;
    let local_idx = idx % length;

    let a_real_idx = (batch_idx * length + local_idx) * 2;
    let a_imag_idx = a_real_idx + 1;
    let b_real_idx = local_idx * 2;
    let b_imag_idx = b_real_idx + 1;

    if a_imag_idx < a.len() {
        let a_real = a[a_real_idx];
        let a_imag = a[a_imag_idx];
        let b_real = b[b_real_idx];
        let b_imag = b[b_imag_idx];

        // Complex multiplication
        output[a_real_idx] = a_real * b_real - a_imag * b_imag;
        output[a_imag_idx] = a_real * b_imag + a_imag * b_real;
    }
}

fn launch_chirp_multiply_and_extract<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: &Handle,
    chirp: &Handle,
    output: &Handle,
    batch_size: usize,
    length: usize,
    fft_size: usize,
    conjugate: bool,
) {
    let total_elements = batch_size * length;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_elements as u32 + 255) / 256, 1, 1);

    unsafe {
        chirp_multiply_extract_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(input, batch_size * fft_size * 2, 1),
            ArrayArg::from_raw_parts::<F>(chirp, fft_size * 2, 1),
            ArrayArg::from_raw_parts::<F>(output, batch_size * length * 2, 1),
            ScalarArg::new(length as u32),
            ScalarArg::new(fft_size as u32),
            ScalarArg::new(conjugate as u32),
        )
        .expect("Chirp multiply and extract kernel launch failed");
    }
}

#[cube(launch_unchecked)]
fn chirp_multiply_extract_kernel<F: Float>(
    input: &Array<F>,
    chirp: &Array<F>,
    output: &mut Array<F>,
    length: u32,
    fft_size: u32,
    conjugate: u32,
) {
    let idx = ABSOLUTE_POS;
    let batch_idx = idx / length;
    let local_idx = idx % length;

    let out_real_idx = (batch_idx * length + local_idx) * 2;
    let out_imag_idx = out_real_idx + 1;

    if out_imag_idx < output.len() {
        // Read from the convolution result (first 'length' elements of each batch)
        let in_real_idx = (batch_idx * fft_size + local_idx) * 2;
        let in_imag_idx = in_real_idx + 1;

        let x_real = input[in_real_idx];
        let x_imag = input[in_imag_idx];

        let c_real = chirp[local_idx * 2];
        let c_imag_raw = chirp[local_idx * 2 + 1];

        // Conjugate if requested
        let c_imag = if conjugate != 0 { -c_imag_raw } else { c_imag_raw };

        // Complex multiplication and scale by 1/fft_size (from IFFT normalization)
        let scale = F::new(1.0) / F::cast_from(fft_size);
        let result_real = (x_real * c_real - x_imag * c_imag) * scale;
        let result_imag = (x_real * c_imag + x_imag * c_real) * scale;

        output[out_real_idx] = result_real;
        output[out_imag_idx] = result_imag;
    }
}
