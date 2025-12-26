//! Mixed-radix Cooley-Tukey FFT implementation.
//!
//! This module implements FFT for lengths that factor into small primes (2, 3)
//! using the Cooley-Tukey decomposition with specialized butterfly operations.

use core::f32::consts::PI;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_core as cubecl;

/// Computes FFT using mixed-radix Cooley-Tukey algorithm.
///
/// The length must factor completely into the supported radices (2, 3).
///
/// # Arguments
///
/// * `client` - The compute client for GPU execution
/// * `input` - Input handle containing complex data in [batch, length, 2] format
/// * `batch_size` - Number of independent FFTs to compute
/// * `length` - The FFT length (must factor into 2, 3)
/// * `factors` - The prime factorization of the length
/// * `inverse` - If true, compute inverse FFT
///
/// # Returns
///
/// A handle to the output data.
pub fn fft_mixed_radix<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    length: usize,
    factors: &[usize],
    inverse: bool,
) -> Handle {
    if length <= 1 {
        return input;
    }

    // For single-factor cases, use specialized implementations
    if factors.len() == 1 {
        return match factors[0] {
            2 => fft_radix2_single::<R, F>(client, input, batch_size, inverse),
            3 => fft_radix3_single::<R, F>(client, input, batch_size, inverse),
            _ => panic!("Unsupported radix: {}", factors[0]),
        };
    }

    let total_elements = batch_size * length * 2;

    // Create two buffers for ping-pong computation
    let mut buffer_a = input;
    let mut buffer_b = client.empty(total_elements * core::mem::size_of::<F>());

    // Process each factor as a stage
    let mut current_n = 1; // Product of factors processed so far

    for (stage_idx, &radix) in factors.iter().enumerate() {
        let n_next = current_n * radix;

        // Determine input/output for this stage (ping-pong)
        let (input_handle, output_handle) = if stage_idx % 2 == 0 {
            (&buffer_a, &mut buffer_b)
        } else {
            (&buffer_b, &mut buffer_a)
        };

        // Launch the appropriate butterfly kernel for this radix
        launch_mixed_radix_stage::<R, F>(
            client,
            input_handle,
            output_handle,
            batch_size,
            length,
            radix,
            current_n,
            inverse,
        );

        current_n = n_next;
    }

    // Return the buffer containing the final result
    if factors.len() % 2 == 0 {
        buffer_a
    } else {
        buffer_b
    }
}

/// Single radix-2 DFT (length 2)
fn fft_radix2_single<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    _inverse: bool,
) -> Handle {
    // For length 2, the DFT is simply:
    // X[0] = x[0] + x[1]
    // X[1] = x[0] - x[1]
    // Same for forward and inverse (inverse just needs 1/2 scaling which we skip)
    let output = client.empty(batch_size * 2 * 2 * core::mem::size_of::<F>());

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((batch_size as u32 + 255) / 256, 1, 1);

    unsafe {
        dft2_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(&input, batch_size * 2 * 2, 1),
            ArrayArg::from_raw_parts::<F>(&output, batch_size * 2 * 2, 1),
        )
        .expect("DFT2 kernel launch failed");
    }

    output
}

#[cube(launch_unchecked)]
fn dft2_kernel<F: Float>(input: &Array<F>, output: &mut Array<F>) {
    let batch_idx = ABSOLUTE_POS;
    let base = batch_idx * 4; // 2 complex numbers = 4 floats

    if base + 3 < input.len() {
        let x0_real = input[base];
        let x0_imag = input[base + 1];
        let x1_real = input[base + 2];
        let x1_imag = input[base + 3];

        // X[0] = x[0] + x[1]
        output[base] = x0_real + x1_real;
        output[base + 1] = x0_imag + x1_imag;

        // X[1] = x[0] - x[1]
        output[base + 2] = x0_real - x1_real;
        output[base + 3] = x0_imag - x1_imag;
    }
}

/// Single radix-3 DFT (length 3)
fn fft_radix3_single<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: Handle,
    batch_size: usize,
    inverse: bool,
) -> Handle {
    let output = client.empty(batch_size * 3 * 2 * core::mem::size_of::<F>());

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((batch_size as u32 + 255) / 256, 1, 1);

    unsafe {
        dft3_kernel::launch_unchecked::<F, R>(
            client,
            cube_count,
            cube_dim,
            ArrayArg::from_raw_parts::<F>(&input, batch_size * 3 * 2, 1),
            ArrayArg::from_raw_parts::<F>(&output, batch_size * 3 * 2, 1),
            ScalarArg::new(inverse as u32),
        )
        .expect("DFT3 kernel launch failed");
    }

    output
}

/// 3-point DFT kernel using optimized formulas
/// W_3 = exp(-2πi/3) = -0.5 - i*sqrt(3)/2
/// W_3^2 = exp(-4πi/3) = -0.5 + i*sqrt(3)/2
#[cube(launch_unchecked)]
fn dft3_kernel<F: Float>(input: &Array<F>, output: &mut Array<F>, inverse: u32) {
    let batch_idx = ABSOLUTE_POS;
    let base = batch_idx * 6; // 3 complex numbers = 6 floats

    if base + 5 < input.len() {
        let x0_real = input[base];
        let x0_imag = input[base + 1];
        let x1_real = input[base + 2];
        let x1_imag = input[base + 3];
        let x2_real = input[base + 4];
        let x2_imag = input[base + 5];

        // Optimized 3-point DFT:
        // t1 = x1 + x2
        // t2 = x0 - t1/2
        // t3 = i * sqrt(3)/2 * (x1 - x2)  [sign flips for inverse]
        // X[0] = x0 + t1
        // X[1] = t2 - t3
        // X[2] = t2 + t3

        let t1_real = x1_real + x2_real;
        let t1_imag = x1_imag + x2_imag;

        let t2_real = x0_real - t1_real * F::new(0.5);
        let t2_imag = x0_imag - t1_imag * F::new(0.5);

        // sqrt(3)/2 ≈ 0.866025403784
        let sqrt3_2 = F::new(0.866025403784);
        let diff_real = x1_real - x2_real;
        let diff_imag = x1_imag - x2_imag;

        // i * (a + bi) = -b + ai
        // For inverse FFT, we use -i instead of i
        // Compute sign factor: 1 for inverse, -1 for forward
        let sign = if inverse != 0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        let t3_real = sign * sqrt3_2 * diff_imag;
        let t3_imag = -sign * sqrt3_2 * diff_real;

        // X[0] = x0 + t1
        output[base] = x0_real + t1_real;
        output[base + 1] = x0_imag + t1_imag;

        // X[1] = t2 - t3
        output[base + 2] = t2_real - t3_real;
        output[base + 3] = t2_imag - t3_imag;

        // X[2] = t2 + t3
        output[base + 4] = t2_real + t3_real;
        output[base + 5] = t2_imag + t3_imag;
    }
}

/// Launch a single mixed-radix stage with the given radix
fn launch_mixed_radix_stage<R: Runtime, F: Float + CubeElement>(
    client: &ComputeClient<R>,
    input: &Handle,
    output: &mut Handle,
    batch_size: usize,
    total_length: usize,
    radix: usize,
    current_n: usize,
    inverse: bool,
) {
    // Number of butterflies: total_length / radix per batch
    let butterflies_per_batch = total_length / radix;
    let total_butterflies = batch_size * butterflies_per_batch;

    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static((total_butterflies as u32 + 255) / 256, 1, 1);

    match radix {
        2 => unsafe {
            mixed_radix2_stage_kernel::launch_unchecked::<F, R>(
                client,
                cube_count,
                cube_dim,
                ArrayArg::from_raw_parts::<F>(input, batch_size * total_length * 2, 1),
                ArrayArg::from_raw_parts::<F>(output, batch_size * total_length * 2, 1),
                ScalarArg::new(total_length as u32),
                ScalarArg::new(current_n as u32),
                ScalarArg::new(inverse as u32),
            )
            .expect("Mixed radix-2 stage kernel launch failed");
        },
        3 => unsafe {
            mixed_radix3_stage_kernel::launch_unchecked::<F, R>(
                client,
                cube_count,
                cube_dim,
                ArrayArg::from_raw_parts::<F>(input, batch_size * total_length * 2, 1),
                ArrayArg::from_raw_parts::<F>(output, batch_size * total_length * 2, 1),
                ScalarArg::new(total_length as u32),
                ScalarArg::new(current_n as u32),
                ScalarArg::new(inverse as u32),
            )
            .expect("Mixed radix-3 stage kernel launch failed");
        },
        _ => panic!("Unsupported radix: {}", radix),
    }
}

/// Mixed radix-2 stage kernel
/// Implements Cooley-Tukey butterfly for radix 2 in the context of mixed-radix FFT
#[cube(launch_unchecked)]
fn mixed_radix2_stage_kernel<F: Float>(
    input: &Array<F>,
    output: &mut Array<F>,
    total_length: u32,
    current_n: u32,
    inverse: u32,
) {
    let idx = ABSOLUTE_POS;
    let butterflies_per_batch = total_length / 2;
    let batch_idx = idx / butterflies_per_batch;
    let butterfly_idx = idx % butterflies_per_batch;

    let batch_offset = batch_idx * total_length * 2;

    if batch_offset < input.len() {
        // Compute indices for this butterfly
        // In Stockham formulation: read from strided positions, write to consecutive
        let n_next = current_n * 2;
        let group = butterfly_idx / current_n;
        let pos = butterfly_idx % current_n;

        // Input indices (strided by total_length / n_next = stride between groups)
        let stride = total_length / n_next;
        let in_idx0 = group * current_n + pos;
        let in_idx1 = in_idx0 + butterflies_per_batch;

        // Output indices (Stockham auto-sort)
        let out_idx0 = group * n_next + pos;
        let out_idx1 = out_idx0 + current_n;

        // Load inputs
        let x0_real = input[batch_offset + in_idx0 * 2];
        let x0_imag = input[batch_offset + in_idx0 * 2 + 1];
        let x1_real = input[batch_offset + in_idx1 * 2];
        let x1_imag = input[batch_offset + in_idx1 * 2 + 1];

        // Compute twiddle factor: W_N^(pos * stride) where N = total_length
        let k = pos * stride;
        let sign = if inverse != 0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        let angle = sign * F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(total_length);
        let tw_real = F::cos(angle);
        let tw_imag = F::sin(angle);

        // Apply twiddle to x1
        let t_real = tw_real * x1_real - tw_imag * x1_imag;
        let t_imag = tw_real * x1_imag + tw_imag * x1_real;

        // Butterfly
        output[batch_offset + out_idx0 * 2] = x0_real + t_real;
        output[batch_offset + out_idx0 * 2 + 1] = x0_imag + t_imag;
        output[batch_offset + out_idx1 * 2] = x0_real - t_real;
        output[batch_offset + out_idx1 * 2 + 1] = x0_imag - t_imag;
    }
}

/// Mixed radix-3 stage kernel
#[cube(launch_unchecked)]
fn mixed_radix3_stage_kernel<F: Float>(
    input: &Array<F>,
    output: &mut Array<F>,
    total_length: u32,
    current_n: u32,
    inverse: u32,
) {
    let idx = ABSOLUTE_POS;
    let butterflies_per_batch = total_length / 3;
    let batch_idx = idx / butterflies_per_batch;
    let butterfly_idx = idx % butterflies_per_batch;

    let batch_offset = batch_idx * total_length * 2;

    if batch_offset < input.len() {
        let n_next = current_n * 3;
        let group = butterfly_idx / current_n;
        let pos = butterfly_idx % current_n;

        let stride = total_length / n_next;

        // Input indices
        let in_idx0 = group * current_n + pos;
        let in_idx1 = in_idx0 + butterflies_per_batch;
        let in_idx2 = in_idx1 + butterflies_per_batch;

        // Output indices
        let out_idx0 = group * n_next + pos;
        let out_idx1 = out_idx0 + current_n;
        let out_idx2 = out_idx1 + current_n;

        // Load inputs
        let x0_real = input[batch_offset + in_idx0 * 2];
        let x0_imag = input[batch_offset + in_idx0 * 2 + 1];
        let x1_real = input[batch_offset + in_idx1 * 2];
        let x1_imag = input[batch_offset + in_idx1 * 2 + 1];
        let x2_real = input[batch_offset + in_idx2 * 2];
        let x2_imag = input[batch_offset + in_idx2 * 2 + 1];

        // Compute twiddle factors
        let k = pos * stride;
        let sign = if inverse != 0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };

        // W_N^k and W_N^(2k)
        let angle1 = sign * F::new(2.0 * PI) * F::cast_from(k) / F::cast_from(total_length);
        let angle2 = angle1 * F::new(2.0);
        let tw1_real = F::cos(angle1);
        let tw1_imag = F::sin(angle1);
        let tw2_real = F::cos(angle2);
        let tw2_imag = F::sin(angle2);

        // Apply twiddles
        let t1_real = tw1_real * x1_real - tw1_imag * x1_imag;
        let t1_imag = tw1_real * x1_imag + tw1_imag * x1_real;
        let t2_real = tw2_real * x2_real - tw2_imag * x2_imag;
        let t2_imag = tw2_real * x2_imag + tw2_imag * x2_real;

        // 3-point DFT on (x0, t1, t2)
        let sum_real = t1_real + t2_real;
        let sum_imag = t1_imag + t2_imag;

        let half_sum_real = sum_real * F::new(0.5);
        let half_sum_imag = sum_imag * F::new(0.5);

        let sqrt3_2 = F::new(0.866025403784);
        let diff_real = t1_real - t2_real;
        let diff_imag = t1_imag - t2_imag;

        // For 3-point DFT with roots of unity (not general twiddles)
        // The sign here depends on forward/inverse
        let dft_sign = if inverse != 0 {
            F::new(1.0)
        } else {
            F::new(-1.0)
        };
        let i_diff_real = dft_sign * sqrt3_2 * diff_imag;
        let i_diff_imag = -dft_sign * sqrt3_2 * diff_real;

        // Outputs (matching dft3_kernel pattern: X[1] uses -, X[2] uses +)
        output[batch_offset + out_idx0 * 2] = x0_real + sum_real;
        output[batch_offset + out_idx0 * 2 + 1] = x0_imag + sum_imag;

        output[batch_offset + out_idx1 * 2] = x0_real - half_sum_real - i_diff_real;
        output[batch_offset + out_idx1 * 2 + 1] = x0_imag - half_sum_imag - i_diff_imag;

        output[batch_offset + out_idx2 * 2] = x0_real - half_sum_real + i_diff_real;
        output[batch_offset + out_idx2 * 2 + 1] = x0_imag - half_sum_imag + i_diff_imag;
    }
}
