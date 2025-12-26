//! Radix-2 Cooley-Tukey FFT implementation.
//!
//! This module implements the decimation-in-time (DIT) variant of the
//! Cooley-Tukey FFT algorithm for GPU execution.

use core::f32::consts::PI;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_core as cubecl;

/// Computes the forward FFT using radix-2 Cooley-Tukey algorithm.
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex data in [batch, length, 2] format
/// * `batch_size` - Number of independent FFTs to compute
/// * `length` - The FFT length (must be a power of 2)
///
/// # Returns
///
/// A handle to the output data containing the frequency domain representation.
///
/// # Panics
///
/// Panics if `length` is not a power of 2.
pub fn fft_radix2<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
) -> Handle {
    fft_radix2_impl::<R, F>(client, input, batch_size, length, false)
}

/// Computes the inverse FFT using radix-2 Cooley-Tukey algorithm.
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex frequency data in [batch, length, 2] format
/// * `batch_size` - Number of independent IFFTs to compute
/// * `length` - The IFFT length (must be a power of 2)
///
/// # Returns
///
/// A handle to the output data containing the time domain representation.
/// Note: The output is NOT normalized. Divide by `length` to get the true IFFT.
///
/// # Panics
///
/// Panics if `length` is not a power of 2.
pub fn ifft_radix2<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
) -> Handle {
    fft_radix2_impl::<R, F>(client, input, batch_size, length, true)
}

fn fft_radix2_impl<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
    inverse: bool,
) -> Handle {
    assert!(
        length > 0 && (length & (length - 1)) == 0,
        "FFT length must be a power of 2, got {length}"
    );

    if length == 1 {
        // FFT of length 1 is just the input
        return input;
    }

    let num_stages = (length as f32).log2() as usize;
    let total_elements = batch_size * length * 2;

    // Create two buffers for ping-pong computation
    // First, do bit-reversal permutation of input
    let mut buffer_a = client.empty(total_elements * core::mem::size_of::<F>());
    launch_bit_reversal::<R, F>(client, &input, &mut buffer_a, batch_size, length, num_stages);

    let mut buffer_b = client.empty(total_elements * core::mem::size_of::<F>());

    // Execute FFT stages (no bit-reversal during stages)
    for stage in 0..num_stages {
        // Determine input/output for this stage (ping-pong)
        let (input_handle, output_handle) = if stage % 2 == 0 {
            (&buffer_a, &mut buffer_b)
        } else {
            (&buffer_b, &mut buffer_a)
        };

        // Launch the FFT stage kernel
        launch_fft_stage::<R, F>(
            client,
            input_handle,
            output_handle,
            batch_size,
            length,
            stage,
            inverse,
        );
    }

    // Return the buffer containing the final result
    if num_stages % 2 == 0 {
        buffer_a
    } else {
        buffer_b
    }
}

fn launch_bit_reversal<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: &Handle,
    output: &mut Handle,
    batch_size: usize,
    length: usize,
    num_stages: usize,
) {
    let total_elements = batch_size * length;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_elements as u32 + 255) / 256, 1, 1);

    unsafe {
        bit_reversal_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(input, batch_size * length * 2, 1),
            ArrayArg::from_raw_parts::<F>(output, batch_size * length * 2, 1),
            ScalarArg::new(length as u32),
            ScalarArg::new(num_stages as u32),
        )
        .expect("Bit reversal kernel launch failed");
    }
}

#[cube(launch_unchecked)]
fn bit_reversal_kernel<F: Float>(
    input: &Array<F>,
    output: &mut Array<F>,
    length: u32,
    num_stages: u32,
) {
    let idx = ABSOLUTE_POS;
    let batch_idx = idx / length;
    let local_idx = idx % length;

    let batch_offset = batch_idx * length * 2;
    let reversed_idx = bit_reverse(local_idx, num_stages);

    let in_real_idx = batch_offset + local_idx * 2;
    let in_imag_idx = in_real_idx + 1;
    let out_real_idx = batch_offset + reversed_idx * 2;
    let out_imag_idx = out_real_idx + 1;

    if in_imag_idx < input.len() {
        output[out_real_idx] = input[in_real_idx];
        output[out_imag_idx] = input[in_imag_idx];
    }
}

fn launch_fft_stage<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: &Handle,
    output: &mut Handle,
    batch_size: usize,
    length: usize,
    stage: usize,
    inverse: bool,
) {
    // Each work item processes one butterfly operation
    // For length N, we have N/2 butterflies per batch
    let butterflies_per_batch = length / 2;
    let total_butterflies = batch_size * butterflies_per_batch;

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_butterflies as u32 + 255) / 256, 1, 1);

    unsafe {
        fft_stage_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(input, batch_size * length * 2, 1),
            ArrayArg::from_raw_parts::<F>(output, batch_size * length * 2, 1),
            ScalarArg::new(length as u32),
            ScalarArg::new(stage as u32),
            ScalarArg::new(inverse as u32),
        )
        .expect("FFT stage kernel launch failed");
    }
}

/// FFT stage kernel implementing one level of the Cooley-Tukey butterfly operations.
///
/// Each work item computes one butterfly operation, combining two complex numbers
/// using a twiddle factor.
#[cube(launch_unchecked)]
fn fft_stage_kernel<F: Float>(
    input: &Array<F>,
    output: &mut Array<F>,
    length: u32,
    stage: u32,
    inverse: u32,
) {
    let butterfly_idx = ABSOLUTE_POS;

    // Calculate which batch and which butterfly within the batch
    let butterflies_per_batch = length / 2;
    let batch_idx = butterfly_idx / butterflies_per_batch;
    let local_butterfly = butterfly_idx % butterflies_per_batch;

    // Bounds check
    let batch_offset = batch_idx * length * 2;

    if batch_offset < input.len() {
        // Calculate the butterfly structure for this stage
        // Distance between butterfly pairs doubles each stage
        let butterfly_span = 1u32 << (stage + 1);
        let half_span = 1u32 << stage;

        // Determine which butterfly group and position within
        let group = local_butterfly / half_span;
        let pos_in_group = local_butterfly % half_span;

        // Calculate the actual indices for the butterfly
        let idx_even = group * butterfly_span + pos_in_group;
        let idx_odd = idx_even + half_span;

        // Load complex values from input (already bit-reversed)
        let even_real_idx = batch_offset + idx_even * 2;
        let even_imag_idx = even_real_idx + 1;
        let odd_real_idx = batch_offset + idx_odd * 2;
        let odd_imag_idx = odd_real_idx + 1;

        let even_real = input[even_real_idx];
        let even_imag = input[even_imag_idx];
        let odd_real = input[odd_real_idx];
        let odd_imag = input[odd_imag_idx];

        // Compute twiddle factor: w = exp(-2πi * k / N) for forward FFT
        // For inverse FFT: w = exp(+2πi * k / N)
        let k = pos_in_group;
        let n = butterfly_span;

        let sign = if inverse != 0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        let angle = sign * F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(n);

        let twiddle_real = F::cos(angle);
        let twiddle_imag = F::sin(angle);

        // Complex multiplication: twiddle * odd
        // (a + bi)(c + di) = (ac - bd) + (ad + bc)i
        let t_real = twiddle_real * odd_real - twiddle_imag * odd_imag;
        let t_imag = twiddle_real * odd_imag + twiddle_imag * odd_real;

        // Butterfly operation:
        // X_even = E + T
        // X_odd = E - T
        let x_even_real = even_real + t_real;
        let x_even_imag = even_imag + t_imag;
        let x_odd_real = even_real - t_real;
        let x_odd_imag = even_imag - t_imag;

        // Write output to same indices (in-place pattern)
        output[even_real_idx] = x_even_real;
        output[even_imag_idx] = x_even_imag;
        output[odd_real_idx] = x_odd_real;
        output[odd_imag_idx] = x_odd_imag;
    }
}

/// Reverse the bits of an index for the FFT output reordering.
#[cube]
fn bit_reverse(x: u32, num_bits: u32) -> u32 {
    let mut val = x;
    let mut result = 0u32;
    let mut i = 0u32;

    // Unroll-friendly loop with explicit counter
    while i < num_bits {
        result = (result << 1) | (val & 1);
        val = val >> 1;
        i += 1;
    }

    result
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_is_power_of_2() {
        assert!(1 & (1 - 1) == 0); // 1 is power of 2
        assert!(2 & (2 - 1) == 0); // 2 is power of 2
        assert!(4 & (4 - 1) == 0); // 4 is power of 2
        assert!(8 & (8 - 1) == 0); // 8 is power of 2
        assert!(3 & (3 - 1) != 0); // 3 is not power of 2
        assert!(5 & (5 - 1) != 0); // 5 is not power of 2
    }
}
