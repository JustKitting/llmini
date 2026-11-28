use cuda_core::DeviceBuffer;
use rust_kernels_cuda::optimizer::echelon::{
    EchelonModule, FrameModule, FrameScratch, Shape, TailArgs, TailScratch,
};

mod common;

#[test]
#[ignore = "checks the CUDA head bound for correlated rows"]
fn echelon_head_bound_sums_absolute_row_entries() -> Result<(), Box<dyn std::error::Error>> {
    let (_, stream, module) = common::cuda_test_module(EchelonModule::from_module)?;
    let gram = DeviceBuffer::from_host(
        &stream,
        &[1.0, -0.75, 0.25, -0.75, 1.0, 0.0, 0.25, 0.0, 1.0],
    )?;
    let mut bound = DeviceBuffer::zeroed(&stream, 1)?;
    module.head_gram_spectral_bound(&stream, &gram, &mut bound, 3)?;
    assert_eq!(bound.to_host_vec(&stream)?, [2.0]);
    Ok(())
}

#[test]
#[ignore = "runs native thin-frame QR and deficient-frame recovery on CUDA"]
fn echelon_frame_preserves_the_column_space() -> Result<(), Box<dyn std::error::Error>>
{
    let (_, stream, module) = common::cuda_test_module(FrameModule::from_module)?;
    let input = [
        2.0, -1.0, 0.0, 1.0, 1.0, 0.0, 3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0,
    ];
    let mut factors = DeviceBuffer::from_host(&stream, &input)?;
    let mut frames = DeviceBuffer::from_host(&stream, &[0.0; 16])?;
    let mut scratch = FrameScratch::new(&stream, 2, 2, 4)?;
    module.orthonormalize(&stream, &mut factors, &mut frames, &mut scratch, 2, 2, 4)?;
    let output = frames.to_host_vec(&stream)?;
    let consumed = factors.to_host_vec(&stream)?;
    assert_eq!(&consumed[..8], &input[..8]);
    assert_ne!(&consumed[8..], &input[8..]);
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    for (source, frame) in input.chunks_exact(8).zip(output.chunks_exact(8)) {
        let (q0, q1) = frame.split_at(4);
        common::assert_close(dot(q0, q0), 1.0, 2e-6);
        common::assert_close(dot(q1, q1), 1.0, 2e-6);
        common::assert_close(dot(q0, q1), 0.0, 2e-6);
        for vector in source.chunks_exact(4) {
            let (c0, c1) = (dot(q0, vector), dot(q1, vector));
            for (col, &element) in vector.iter().enumerate() {
                common::assert_close(c0 * q0[col] + c1 * q1[col], element, 4e-6);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "runs rank-128 Cholesky QR on the native Echelon frame widths"]
fn echelon_rank_128_frames_stay_orthogonal() -> Result<(), Box<dyn std::error::Error>> {
    const RANK: usize = 128;
    let (_, stream, module) = common::cuda_test_module(FrameModule::from_module)?;
    let mut scratch = FrameScratch::new(&stream, 1, RANK as u32, 8192)?;
    for width in [2048, 8192] {
        let signed = |row: usize, col: usize| {
            if (row & col).count_ones().is_multiple_of(2) { 1.0 } else { -1.0 }
        };
        let input: Vec<_> = (0..RANK * width)
            .map(|index| {
                let (row, col) = (index / width, index % width);
                signed(row, col) + 0.375 * signed(row.saturating_sub(1), col)
            })
            .collect();
        let mut factors = DeviceBuffer::from_host(&stream, &input)?;
        let mut frames = DeviceBuffer::zeroed(&stream, input.len())?;
        module.orthonormalize(
            &stream, &mut factors, &mut frames, &mut scratch, 1, RANK as u32, width as u32,
        )?;
        assert_eq!(factors.to_host_vec(&stream)?, input, "unexpected QR recovery");
        let frames = frames.to_host_vec(&stream)?;
        for (index, row) in frames.chunks_exact(width).enumerate() {
            for (other_index, other) in frames.chunks_exact(width).take(index + 1).enumerate() {
                let value: f32 = row.iter().zip(other).map(|(a, b)| a * b).sum();
                let expected = if index == other_index { 1.0 } else { 0.0 };
                common::assert_close(value, expected, 2e-4);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "compares full-width cooperative and single-block QR recovery on CUDA"]
fn echelon_cooperative_qr_preserves_rank_deficient_frames_bitwise()
-> Result<(), Box<dyn std::error::Error>> {
    const RANK: u32 = 128;
    let (_, stream, module) = common::cuda_test_module(FrameModule::from_module)?;
    let mut cooperative = FrameScratch::new(&stream, 1, RANK, 8320)?;
    let mut single_block = FrameScratch::new(&stream, 2, RANK, 8320)?;
    for width in [2048, 8320] {
        let elements = (RANK * width) as usize;
        // Repeated rows force recovery, while dense columns exercise each
        // independent reflector application and the inter-block barriers.
        let input: Vec<_> = (0..elements)
            .map(|index| {
                let row = (index as u32 / width) % 29;
                let col = index as u32 % width;
                let sample = (row * 1973 + col * 16807) ^ (col >> (row % 13));
                (sample % 257) as f32 / 128.0 - 1.0
            })
            .collect();
        let mut factors = DeviceBuffer::from_host(&stream, &input)?;
        let mut frames = DeviceBuffer::zeroed(&stream, elements)?;
        let mut reference_factors = DeviceBuffer::from_host(&stream, &input.repeat(2))?;
        let mut reference_frames = DeviceBuffer::zeroed(&stream, 2 * elements)?;
        module.orthonormalize(
            &stream, &mut factors, &mut frames, &mut cooperative, 1, RANK, width,
        )?;
        module.orthonormalize(
            &stream, &mut reference_factors, &mut reference_frames, &mut single_block, 2, RANK,
            width,
        )?;
        let factors = factors.to_host_vec(&stream)?;
        let reference_factors = reference_factors.to_host_vec(&stream)?;
        assert_ne!(factors, input, "recovery must run for width {width}");
        let frames = frames.to_host_vec(&stream)?;
        let reference_frames = reference_frames.to_host_vec(&stream)?;
        for ((actual, expected), name) in [
            ((factors, reference_factors), "reflectors"),
            ((frames, reference_frames), "frames"),
        ] {
            for (index, (value, original)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(value.to_bits(), original.to_bits(), "{name} at width {width}, {index}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "runs the native Echelon tail operations on CUDA"]
fn echelon_tail_removes_the_head_and_reuses_its_warm_vector()
-> Result<(), Box<dyn std::error::Error>> {
    let (_, stream, module) = common::cuda_test_module(EchelonModule::from_module)?;
    let shape = Shape::new(3, 4, 1)?;
    let mut state = module.new_tail_state(&stream, shape, 61)?;
    let mut scratch = TailScratch::new(&stream, shape)?;
    let momentum = DeviceBuffer::from_host(
        &stream,
        &[4.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )?;
    let projection = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut residual = DeviceBuffer::from_host(&stream, &projection)?;
    module.residual(&stream, &momentum, &mut residual, shape)?;
    let mut estimate = |residual| -> Result<_, Box<dyn std::error::Error>> {
        Ok(module
            .estimate_tail(TailArgs {
                stream: &stream,
                residual,
                state: &mut state,
                scratch: &mut scratch,
            })?
            .to_host_vec(&stream)?[0])
    };
    // The residual singular values are 2 and 1. Each complete power step
    // multiplies the squared ratio of their probe components by 16.
    let inverse_at_probe = |probe: i32| {
        let ratio_squared = 16.0_f64.powi(probe - 1);
        (1.0 / (1.05 * ((4.0 * ratio_squared + 1.0) / (ratio_squared + 1.0)).sqrt())) as f32
    };
    let cold = estimate(&residual)?;
    common::assert_close(cold, inverse_at_probe(6), 1e-6);
    let warm = estimate(&residual)?;
    assert!(warm <= cold);
    common::assert_close(warm, inverse_at_probe(8), 1e-6);

    let expected_residual = residual.to_host_vec(&stream)?;
    let mut fused_state = module.new_tail_state(&stream, shape, 61)?;
    let mut fused_scratch = TailScratch::new(&stream, shape)?;
    for expected in [cold, warm] {
        let mut projected = DeviceBuffer::from_host(&stream, &projection)?;
        let actual = module
            .estimate_tail_from_projection(
                &stream,
                &momentum,
                &mut projected,
                &mut fused_state,
                &mut fused_scratch,
            )?
            .to_host_vec(&stream)?;
        assert_eq!(actual[0].to_bits(), expected.to_bits());
        assert_eq!(projected.to_host_vec(&stream)?, expected_residual);
    }

    let zero_tail = DeviceBuffer::from_host(&stream, &projection)?;
    let mut zero_residual = DeviceBuffer::from_host(&stream, &projection)?;
    module.residual(&stream, &zero_tail, &mut zero_residual, shape)?;
    assert_eq!(estimate(&zero_residual)?, 0.0);
    Ok(())
}

#[test]
#[ignore = "runs the native Echelon null-space case on CUDA"]
fn echelon_tail_survives_probe_null_space() -> Result<(), Box<dyn std::error::Error>> {
    let (_, stream, module) = common::cuda_test_module(EchelonModule::from_module)?;
    let shape = Shape::new(3, 4, 1)?;
    // Seed 61 starts with [+0.5, -0.5, +0.5, +0.5]. The rank-two
    // tail annihilates it, and its spectral and Frobenius norms differ.
    let mut state = module.new_tail_state(&stream, shape, 61)?;
    let mut scratch = TailScratch::new(&stream, shape)?;
    let residual = DeviceBuffer::from_host(
        &stream,
        &[2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    )?;
    let inverse = module.estimate_tail(TailArgs {
        stream: &stream,
        residual: &residual,
        state: &mut state,
        scratch: &mut scratch,
    })?;
    let mut update = DeviceBuffer::zeroed(&stream, 12)?;
    module.add_tail(&stream, inverse, &residual, &mut update, shape)?;
    let expected = 1.0 / (1.05 * 10.0_f32.sqrt());
    let values = update.to_host_vec(&stream)?;
    common::assert_slice_close(
        &values,
        &[
            2.0 * expected, 2.0 * expected, 0.0, 0.0, 0.0, 0.0,
            expected, -expected, 0.0, 0.0, 0.0, 0.0,
        ],
        1e-6,
    );
    let actual_inverse = inverse.to_host_vec(&stream)?[0];
    let recovered = module
        .estimate_tail(TailArgs {
            stream: &stream,
            residual: &residual,
            state: &mut state,
            scratch: &mut scratch,
        })?
        .to_host_vec(&stream)?[0];
    common::assert_close(recovered, 1.0 / (1.05 * 8.0_f32.sqrt()), 1e-6);

    let mut fused_state = module.new_tail_state(&stream, shape, 61)?;
    for expected_inverse in [actual_inverse, recovered] {
        let mut projected = DeviceBuffer::zeroed(&stream, 12)?;
        let fused_inverse = module
            .estimate_tail_from_projection(
                &stream,
                &residual,
                &mut projected,
                &mut fused_state,
                &mut scratch,
            )?
            .to_host_vec(&stream)?[0];
        assert_eq!(expected_inverse.to_bits(), fused_inverse.to_bits());
    }
    Ok(())
}
