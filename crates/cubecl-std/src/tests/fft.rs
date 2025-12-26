//! Tests for FFT and IFFT operations.

use core::f32::consts::PI;
use cubecl_core::prelude::*;
use cubecl_core::Runtime;
use cubecl_runtime::client::ComputeClient;

use crate::fft::{fft, fft_radix2, ifft};

// ============================================================================
// Power-of-2 FFT Tests (Radix-2)
// ============================================================================

/// Test FFT of a single element (length 1).
/// FFT of a single value should return the same value.
pub fn test_fft_single_element<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1.0 + 0.0i]
    let input_data: Vec<f32> = vec![1.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 1);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    assert!(
        (actual[0] - 1.0).abs() < 1e-5,
        "Real part: expected 1.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-5,
        "Imag part: expected 0.0, got {}",
        actual[1]
    );
}

/// Test FFT of length 2 delta function.
/// FFT of [1, 0] should be [1, 1] (constant spectrum).
pub fn test_fft_length2_delta<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1.0 + 0.0i, 0.0 + 0.0i]
    let input_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 2);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of [1, 0] = [1, 1]
    assert!(
        (actual[0] - 1.0).abs() < 1e-5,
        "Output[0] real: expected 1.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-5,
        "Output[0] imag: expected 0.0, got {}",
        actual[1]
    );
    assert!(
        (actual[2] - 1.0).abs() < 1e-5,
        "Output[1] real: expected 1.0, got {}",
        actual[2]
    );
    assert!(
        actual[3].abs() < 1e-5,
        "Output[1] imag: expected 0.0, got {}",
        actual[3]
    );
}

/// Test FFT of length 4 with known values.
/// FFT of [1, 0, 0, 0] should be [1, 1, 1, 1] (constant spectrum).
pub fn test_fft_length4_delta<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 0, 0, 0] (complex)
    let input_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 4);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..4 {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-5,
            "Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-5,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of constant signal.
/// FFT of [1, 1, 1, 1] should have all energy at DC (index 0).
pub fn test_fft_constant_signal<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 1, 1, 1] (complex, all real)
    let input_data: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 4);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of constant = [4, 0, 0, 0]
    assert!(
        (actual[0] - 4.0).abs() < 1e-5,
        "DC component: expected 4.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-5,
        "DC imag: expected 0.0, got {}",
        actual[1]
    );

    // Other components should be zero
    for i in 1..4 {
        assert!(
            actual[i * 2].abs() < 1e-5,
            "Output[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-5,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test round-trip: IFFT(FFT(x)) should approximately equal x * N.
/// Note: Our IFFT is not normalized, so the result is scaled by N.
pub fn test_fft_ifft_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 8;
    // Create some test data
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        // Real part: sin wave
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        // Imaginary part: 0
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));

    // Forward FFT
    let freq = fft::<R, f32>(&client, input, 1, length);

    // Inverse FFT
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    // Check that we get back the original (scaled by N)
    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-4,
            "Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-4,
            "Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test batch FFT - multiple independent FFTs.
pub fn test_fft_batch<R: Runtime>(client: ComputeClient<R>) {
    let length = 4;
    let batch_size = 2;

    // Batch 0: delta at 0: [1, 0, 0, 0]
    // Batch 1: constant: [1, 1, 1, 1]
    let input_data: Vec<f32> = vec![
        // Batch 0
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // Batch 1
        1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    ];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, batch_size, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // Batch 0: FFT of delta = [1, 1, 1, 1]
    for i in 0..4 {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-5,
            "Batch 0, Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
    }

    // Batch 1: FFT of constant = [4, 0, 0, 0]
    let batch1_offset = length * 2;
    assert!(
        (actual[batch1_offset] - 4.0).abs() < 1e-5,
        "Batch 1, DC: expected 4.0, got {}",
        actual[batch1_offset]
    );
    for i in 1..4 {
        assert!(
            actual[batch1_offset + i * 2].abs() < 1e-5,
            "Batch 1, Output[{}] real: expected 0.0, got {}",
            i,
            actual[batch1_offset + i * 2]
        );
    }
}

// ============================================================================
// Arbitrary-Length FFT Tests (Bluestein's Algorithm)
// ============================================================================

/// Test radix-2 FFT for length 8 constant signal
pub fn test_fft_length8_constant<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 1, 1, 1, 1, 1, 1, 1] (complex, all real)
    let input_data: Vec<f32> = vec![
        1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    ];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft_radix2::<R, f32>(&client, input, 1, 8);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // Expected: DC = 8, all others = 0
    assert!(
        (actual[0] - 8.0).abs() < 1e-4,
        "DC: expected 8.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-4,
        "DC imag: expected 0.0, got {}",
        actual[1]
    );

    for i in 1..8 {
        assert!(
            actual[i * 2].abs() < 1e-4,
            "X[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "X[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 3 constant (prime, requires Bluestein).
/// FFT of [1, 1, 1] should be [3, 0, 0] (all energy at DC).
pub fn test_fft_length3_constant<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 1, 1] (complex, all real)
    let input_data: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 3);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of constant = [3, 0, 0]
    assert!(
        (actual[0] - 3.0).abs() < 1e-4,
        "DC component: expected 3.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-4,
        "DC imag: expected 0.0, got {}",
        actual[1]
    );

    // Other components should be zero
    for i in 1..3 {
        assert!(
            actual[i * 2].abs() < 1e-4,
            "Output[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 3 (prime, requires Bluestein).
/// FFT of [1, 0, 0] should be [1, 1, 1] (constant spectrum).
pub fn test_fft_length3_delta<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 0, 0] (complex)
    let input_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 3);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..3 {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-4,
            "Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 5 delta (prime, requires Bluestein).
/// FFT of [1, 0, 0, 0, 0] should be [1, 1, 1, 1, 1] (constant spectrum).
pub fn test_fft_length5_delta<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 0, 0, 0, 0] (complex)
    let input_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 5);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..5 {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-4,
            "Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 5 (prime, requires Bluestein).
/// FFT of constant signal [1, 1, 1, 1, 1] should have all energy at DC.
pub fn test_fft_length5_constant<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 1, 1, 1, 1] (complex, all real)
    let input_data: Vec<f32> = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 5);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of constant = [5, 0, 0, 0, 0]
    assert!(
        (actual[0] - 5.0).abs() < 1e-4,
        "DC component: expected 5.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-4,
        "DC imag: expected 0.0, got {}",
        actual[1]
    );

    // Other components should be zero
    for i in 1..5 {
        assert!(
            actual[i * 2].abs() < 1e-4,
            "Output[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 7 (prime, requires Bluestein).
/// Round-trip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length7_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 7;
    // Create some test data
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        // Real part: sin wave
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        // Imaginary part: 0
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));

    // Forward FFT
    let freq = fft::<R, f32>(&client, input, 1, length);

    // Inverse FFT
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    // Check that we get back the original (scaled by N)
    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-3,
            "Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-3,
            "Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 6 (mixed-radix: 2 * 3).
/// Roundtrip test.
pub fn test_fft_length6_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 6;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-3,
            "Length 6: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-3,
            "Length 6: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 6 (mixed-radix: 2 * 3).
/// FFT of delta should give constant spectrum.
pub fn test_fft_length6_delta<R: Runtime>(client: ComputeClient<R>) {
    // Input: [1, 0, 0, 0, 0, 0] (complex)
    let input_data: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let input = client.create_from_slice(f32::as_bytes(&input_data));

    let output = fft::<R, f32>(&client, input, 1, 6);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..6 {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-4,
            "Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 11 (prime > 7, definitely requires Bluestein).
pub fn test_fft_length11_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 11;
    // Create test data: complex exponential (should give a single spike in frequency domain)
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    let k = 3; // Frequency bin
    for n in 0..length {
        let angle = 2.0 * PI * (k * n) as f32 / length as f32;
        input_data.push(angle.cos()); // real
        input_data.push(angle.sin()); // imag
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));

    // Forward FFT
    let freq = fft::<R, f32>(&client, input, 1, length);

    // Inverse FFT
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    // Check round-trip (scaled by N)
    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-2,
            "Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-2,
            "Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

// ============================================================================
// Mixed-Radix FFT Tests
// ============================================================================

/// Test FFT of length 9 (3*3, pure radix-3).
/// Round-trip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length9_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 9;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-3,
            "Length 9: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-3,
            "Length 9: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 12 (4*3 = 2^2*3, mixed radix-2 and radix-3).
/// FFT of delta should give constant spectrum.
pub fn test_fft_length12_delta<R: Runtime>(client: ComputeClient<R>) {
    let length = 12;
    let mut input_data: Vec<f32> = vec![0.0; length * 2];
    input_data[0] = 1.0; // delta at position 0

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..length {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-4,
            "Length 12: Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-4,
            "Length 12: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 10 (uses Bluestein).
/// Roundtrip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length10_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 10;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-3,
            "Length 10: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-3,
            "Length 10: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 25 (uses Bluestein).
/// Roundtrip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length25_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 25;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-2,
            "Length 25: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-2,
            "Length 25: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 15 (uses Bluestein).
/// Roundtrip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length15_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 15;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-2,
            "Length 15: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-2,
            "Length 15: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 15 (uses Bluestein).
/// FFT of constant signal should have all energy at DC.
pub fn test_fft_length15_constant<R: Runtime>(client: ComputeClient<R>) {
    let length = 15;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for _ in 0..length {
        input_data.push(1.0);
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of constant = [15, 0, 0, ...]
    assert!(
        (actual[0] - 15.0).abs() < 1e-3,
        "Length 15: DC component: expected 15.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-3,
        "Length 15: DC imag: expected 0.0, got {}",
        actual[1]
    );

    for i in 1..length {
        assert!(
            actual[i * 2].abs() < 1e-3,
            "Length 15: Output[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-3,
            "Length 15: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 21 (uses Bluestein).
/// Constant signal test: FFT of [1, 1, 1, ...] should have all energy at DC.
pub fn test_fft_length21_constant<R: Runtime>(client: ComputeClient<R>) {
    let length = 21;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for _ in 0..length {
        input_data.push(1.0);
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of constant = [21, 0, 0, ...]
    assert!(
        (actual[0] - 21.0).abs() < 1e-3,
        "Length 21: DC component: expected 21.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-3,
        "Length 21: DC imag: expected 0.0, got {}",
        actual[1]
    );

    for i in 1..length {
        assert!(
            actual[i * 2].abs() < 1e-3,
            "Length 21: Output[{}] real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-3,
            "Length 21: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test IFFT of length 21 (uses Bluestein).
/// IFFT of [1, 1, 1, ...] should give [21, 0, 0, ...] (delta * N).
pub fn test_ifft_length21_constant<R: Runtime>(client: ComputeClient<R>) {
    let length = 21;
    // Input: [1, 1, 1, ...] (which is FFT of delta)
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for _ in 0..length {
        input_data.push(1.0);
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = ifft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // IFFT of [1,1,1,...] = delta * N = [21, 0, 0, ...]
    assert!(
        (actual[0] - 21.0).abs() < 1e-2,
        "Length 21 IFFT: Sample 0 real: expected 21.0, got {}",
        actual[0]
    );
    assert!(
        actual[1].abs() < 1e-2,
        "Length 21 IFFT: Sample 0 imag: expected 0.0, got {}",
        actual[1]
    );

    for i in 1..length {
        assert!(
            actual[i * 2].abs() < 1e-2,
            "Length 21 IFFT: Sample {} real: expected 0.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-2,
            "Length 21 IFFT: Sample {} imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 21 (uses Bluestein).
/// Roundtrip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length21_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 21;
    // Simple test: use pure real sinusoid at frequency 1
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-2,
            "Length 21: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-2,
            "Length 21: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 35 (uses Bluestein).
/// FFT of delta should give constant spectrum.
pub fn test_fft_length35_delta<R: Runtime>(client: ComputeClient<R>) {
    let length = 35;
    let mut input_data: Vec<f32> = vec![0.0; length * 2];
    input_data[0] = 1.0; // delta at position 0

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..length {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-3,
            "Length 35: Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-3,
            "Length 35: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 35 (uses Bluestein).
/// Roundtrip test: IFFT(FFT(x)) ≈ x * N
pub fn test_fft_length35_roundtrip<R: Runtime>(client: ComputeClient<R>) {
    let length = 35;
    let mut input_data: Vec<f32> = Vec::with_capacity(length * 2);
    for i in 0..length {
        input_data.push((2.0 * PI * i as f32 / length as f32).sin());
        input_data.push(0.0);
    }

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let freq = fft::<R, f32>(&client, input, 1, length);
    let reconstructed = ifft::<R, f32>(&client, freq, 1, length);

    let actual = client.read_one(reconstructed);
    let actual = f32::from_bytes(&actual);

    for i in 0..length {
        let expected_real = input_data[i * 2] * length as f32;
        let expected_imag = input_data[i * 2 + 1] * length as f32;

        assert!(
            (actual[i * 2] - expected_real).abs() < 1e-2,
            "Length 35: Sample {} real: expected {}, got {}",
            i,
            expected_real,
            actual[i * 2]
        );
        assert!(
            (actual[i * 2 + 1] - expected_imag).abs() < 1e-2,
            "Length 35: Sample {} imag: expected {}, got {}",
            i,
            expected_imag,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 30 (uses Bluestein).
/// Delta test: FFT of [1, 0, 0, ...] should give [1, 1, 1, ...]
pub fn test_fft_length30_delta<R: Runtime>(client: ComputeClient<R>) {
    let length = 30;
    let mut input_data: Vec<f32> = vec![0.0; length * 2];
    input_data[0] = 1.0; // delta at position 0

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..length {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-3,
            "Length 30: Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-3,
            "Length 30: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

/// Test FFT of length 210 (uses Bluestein).
/// Delta test: FFT of [1, 0, 0, ...] should give [1, 1, 1, ...]
pub fn test_fft_length210_delta<R: Runtime>(client: ComputeClient<R>) {
    let length = 210;
    let mut input_data: Vec<f32> = vec![0.0; length * 2];
    input_data[0] = 1.0; // delta at position 0

    let input = client.create_from_slice(f32::as_bytes(&input_data));
    let output = fft::<R, f32>(&client, input, 1, length);

    let actual = client.read_one(output);
    let actual = f32::from_bytes(&actual);

    // FFT of delta = constant 1
    for i in 0..length {
        assert!(
            (actual[i * 2] - 1.0).abs() < 1e-2,
            "Length 210: Output[{}] real: expected 1.0, got {}",
            i,
            actual[i * 2]
        );
        assert!(
            actual[i * 2 + 1].abs() < 1e-2,
            "Length 210: Output[{}] imag: expected 0.0, got {}",
            i,
            actual[i * 2 + 1]
        );
    }
}

#[macro_export]
macro_rules! testgen_fft {
    () => {
        mod fft {
            use super::*;
            use $crate::tests::fft::*;

            // Power-of-2 tests (radix-2)
            #[test]
            fn test_fft_single_element_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_single_element::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length2_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length2_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length4_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length4_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_constant_signal_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_constant_signal::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_ifft_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_ifft_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_batch_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_batch::<TestRuntime>(client);
            }

            // Additional radix-2 test
            #[test]
            fn test_fft_length8_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length8_constant::<TestRuntime>(client);
            }

            // Arbitrary-length tests (Bluestein's algorithm)
            #[test]
            fn test_fft_length3_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length3_constant::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length3_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length3_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length5_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length5_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length5_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length5_constant::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length6_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length6_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length6_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length6_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length7_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length7_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length11_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length11_roundtrip::<TestRuntime>(client);
            }

            // Mixed-radix tests
            #[test]
            fn test_fft_length9_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length9_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length12_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length12_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length10_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length10_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length25_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length25_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length15_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length15_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length15_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length15_constant::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length21_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length21_constant::<TestRuntime>(client);
            }

            #[test]
            fn test_ifft_length21_constant_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_ifft_length21_constant::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length21_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length21_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length35_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length35_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length35_roundtrip_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length35_roundtrip::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length30_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length30_delta::<TestRuntime>(client);
            }

            #[test]
            fn test_fft_length210_delta_kernel() {
                let client = TestRuntime::client(&Default::default());
                test_fft_length210_delta::<TestRuntime>(client);
            }
        }
    };
}
