use std::error::Error;

use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use rust_kernels_cuda::optimizer::{
    MUON_COOPERATIVE_BLOCKS, MuonSlotDescriptor, MuonTmaFinishArgs, MuonTmaHyperballFinishArgs,
    MuonTmaSignUpdateArgs, OptimizerModule, SymExpLinSlotDescriptor,
};

use super::buffers::{zero_scale_values, zero_scales};
use crate::common;

const ROWS: usize = 32;
const COLS: usize = 32;
const LEN: usize = ROWS * COLS;
const SCHEDULE_BETA: f32 = 0.4;

fn disabled_symexp_slots(
    stream: &CudaStream,
) -> Result<DeviceBuffer<SymExpLinSlotDescriptor>, DriverError> {
    DeviceBuffer::from_host(stream, &[SymExpLinSlotDescriptor::default()])
}

pub fn run_schedule_amax_case() -> Result<(), Box<dyn Error>> {
    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let z: Vec<_> = (0..LEN).map(|i| (i as f32 - 511.0) / 997.0).collect();
    let x: Vec<_> = (0..LEN).map(|i| (307.0 - i as f32) / 613.0).collect();
    let expected = z
        .iter()
        .zip(x.iter())
        .map(|(&z, &x)| (z + SCHEDULE_BETA * (x - z)).abs())
        .fold(0.0_f32, f32::max);

    let grad = DeviceBuffer::<f32>::zeroed(&stream, LEN)?;
    let momentum = DeviceBuffer::<u16>::zeroed(&stream, LEN)?;
    let second_momentum = DeviceBuffer::<f32>::zeroed(&stream, COLS)?;
    let z_master = DeviceBuffer::from_host(&stream, &z)?;
    let x_master = DeviceBuffer::from_host(&stream, &x)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, LEN / 2)?;
    let scales = zero_scales(&stream, LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: ROWS as u32,
        cols: COLS as u32,
        learning_rate_multiplier: 1.0,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let polar_update = DeviceBuffer::<f32>::zeroed(&stream, LEN)?;
    let polar_bound_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * MUON_COOPERATIVE_BLOCKS)?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(&stream, COLS)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * COLS)?;
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &[1.0_f32])?;

    module.muon_tma_finish_update(MuonTmaFinishArgs {
        stream: &stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        polar_update: &polar_update,
        polar_bound_amax: &polar_bound_amax,
        polar_chunks: &mut polar_chunks,
        normuon_factors: &mut normuon_factors,
        normuon_chunks: &mut normuon_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: LEN as u32,
        matrix_rows: ROWS as u32,
        matrix_cols: COLS as u32,
        polar_cols: COLS as u32,
        learning_rate: 0.0,
        weight_decay: 0.0,
        average_coefficient: 0.0,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
        apply_polar_sqrt_bound: 0,
    })?;

    let actual = schedule_amax.to_host_vec(&stream)?[0];
    assert!(
        (actual - expected).abs() <= 1.0e-7,
        "actual={actual} expected={expected}"
    );
    common::assert_slice_close(&z_master.to_host_vec(&stream)?, &z, 0.0);
    common::assert_slice_close(&x_master.to_host_vec(&stream)?, &x, 0.0);
    Ok(())
}

pub fn run_qk_clip_case() -> Result<(), Box<dyn Error>> {
    run_qk_clip_shape(2048, 64, false)?;
    run_qk_clip_shape(2048, 6272, false)
}

pub fn run_hyperball_qk_clip_case() -> Result<(), Box<dyn Error>> {
    run_qk_clip_shape(64, 256, true)?;
    run_qk_clip_shape(2048, 64, true)?;
    run_qk_clip_shape(2048, 6272, true)
}

fn run_qk_clip_shape(
    input_dim: usize,
    output_dim: usize,
    hyperball: bool,
) -> Result<(), Box<dyn Error>> {
    let clip_len = input_dim * output_dim;
    let polar_cols = input_dim.max(output_dim);
    const HEAD_DIM: usize = 32;
    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let z = vec![1.0_f32; clip_len];
    let x = vec![2.0_f32; clip_len];
    let momentum_values = vec![3.0_f32; clip_len];
    let grad = DeviceBuffer::<f32>::zeroed(&stream, clip_len)?;
    let momentum_bits = common::f32_slice_to_bf16_bits(&momentum_values);
    let momentum_values = common::bf16_bits_slice_to_f32(&momentum_bits);
    let momentum = DeviceBuffer::from_host(&stream, &momentum_bits)?;
    let variance_values = vec![4.0_f32; clip_len];
    let variance =
        DeviceBuffer::from_host(&stream, &common::f32_slice_to_bf16_bits(&variance_values))?;
    let second_momentum = DeviceBuffer::<f32>::zeroed(&stream, polar_cols)?;
    let z_master = DeviceBuffer::from_host(&stream, &z)?;
    let x_master = DeviceBuffer::from_host(&stream, &x)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, clip_len / 2)?;
    let scales = zero_scales(&stream, clip_len)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: variance.cu_deviceptr(),
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: output_dim as u32,
        cols: input_dim as u32,
        learning_rate_multiplier: 1.0,
        qk_clip_factor_offset: 0,
        qk_clip_head_dim: HEAD_DIM as u32,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let polar_update = DeviceBuffer::<f32>::zeroed(&stream, clip_len)?;
    let polar_bound_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * clip_len.div_ceil(2048))?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(&stream, polar_cols)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * polar_cols)?;
    let mut hyperball_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * polar_cols)?;
    let head_factors: Vec<f32> = (0..input_dim / HEAD_DIM)
        .map(|head| if head % 2 == 0 { 0.5 } else { 0.25 })
        .collect();
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &head_factors)?;

    let finish = MuonTmaFinishArgs {
        stream: &stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        polar_update: &polar_update,
        polar_bound_amax: &polar_bound_amax,
        polar_chunks: &mut polar_chunks,
        normuon_factors: &mut normuon_factors,
        normuon_chunks: &mut normuon_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: clip_len as u32,
        matrix_rows: output_dim as u32,
        matrix_cols: input_dim as u32,
        polar_cols: polar_cols as u32,
        learning_rate: 0.0,
        weight_decay: 0.0,
        average_coefficient: 0.0,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
        apply_polar_sqrt_bound: 0,
    };
    if hyperball {
        module.muon_tma_finish_hyperball_update_deferred_quantization(
            MuonTmaHyperballFinishArgs {
                finish,
                hyperball_chunks: &mut hyperball_chunks,
                use_schedule_free: true,
            },
        )?;
    } else {
        module.muon_tma_finish_update_deferred_quantization(finish)?;
    }

    let mut expected_z = z;
    let mut expected_x = x;
    let mut expected_momentum = momentum_values;
    let mut expected_variance = variance_values;
    for col in 0..output_dim {
        let factor = if col >= 2 * input_dim {
            1.0
        } else if (col % input_dim / HEAD_DIM) % 2 == 0 {
            0.5
        } else {
            0.25
        };
        for index in col * input_dim..(col + 1) * input_dim {
            expected_z[index] *= factor;
            expected_x[index] *= factor;
            expected_momentum[index] *= factor;
            expected_variance[index] *= factor * factor;
        }
    }
    assert_eq!(z_master.to_host_vec(&stream)?, expected_z);
    assert_eq!(x_master.to_host_vec(&stream)?, expected_x);
    assert_eq!(
        momentum.to_host_vec(&stream)?,
        common::f32_slice_to_bf16_bits(&expected_momentum)
    );
    assert_eq!(
        variance.to_host_vec(&stream)?,
        common::f32_slice_to_bf16_bits(&expected_variance)
    );
    let expected_amax = expected_z
        .iter()
        .zip(&expected_x)
        .map(|(&z, &x)| (z + SCHEDULE_BETA * (x - z)).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(schedule_amax.to_host_vec(&stream)?[0], expected_amax);
    Ok(())
}

pub fn run_normuon_variance_case() -> Result<(), Box<dyn Error>> {
    for bound in [1.0, 64.0] {
        run_normuon_variance_with_bound(bound)?;
    }
    Ok(())
}

fn run_normuon_variance_with_bound(bound: f32) -> Result<(), Box<dyn Error>> {
    const NORM_ROWS: usize = 32;
    const NORM_COLS: usize = 32;
    const NORM_LEN: usize = NORM_ROWS * NORM_COLS;
    const LEARNING_RATE: f32 = 0.01;
    const BETA2: f32 = 0.95;

    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let polar_scale = bound.sqrt().recip();
    let update: Vec<_> = (0..NORM_LEN)
        .map(|index| {
            let row = index / NORM_COLS;
            let col = index % NORM_COLS;
            (row + 1) as f32 * (col % 7 + 1) as f32 / 128.0
        })
        .collect();
    let old_second: Vec<_> = (0..NORM_COLS)
        .map(|col| 0.01 + col as f32 / 10_000.0)
        .collect();

    let mut expected_second = Vec::with_capacity(NORM_COLS);
    let mut expected_factors = Vec::with_capacity(NORM_COLS);
    let mut raw_sumsq = 0.0_f32;
    let mut scaled_sumsq = 0.0_f32;
    for row in 0..NORM_ROWS {
        let row_sumsq = (0..NORM_COLS)
            .map(|col| (update[row * NORM_COLS + col] * polar_scale).powi(2))
            .sum::<f32>();
        let mean = row_sumsq / NORM_COLS as f32;
        let next = BETA2 * old_second[row] + (1.0 - BETA2) * mean;
        let factor = next.max(1.0e-10).sqrt().recip();
        expected_second.push(next);
        expected_factors.push(factor);
        raw_sumsq += row_sumsq;
        scaled_sumsq += row_sumsq * factor * factor;
    }
    let expected_scale = (raw_sumsq / scaled_sumsq.max(1.0e-10)).sqrt();

    let grad = DeviceBuffer::<f32>::zeroed(&stream, NORM_LEN)?;
    let momentum = DeviceBuffer::<u16>::zeroed(&stream, NORM_LEN)?;
    let second_momentum = DeviceBuffer::from_host(&stream, &old_second)?;
    let z_master = DeviceBuffer::<f32>::zeroed(&stream, NORM_LEN)?;
    let x_master = DeviceBuffer::<f32>::zeroed(&stream, NORM_LEN)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, NORM_LEN / 2)?;
    let scales = zero_scales(&stream, NORM_LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: NORM_ROWS as u32,
        cols: NORM_COLS as u32,
        learning_rate_multiplier: 1.0,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let polar_update = DeviceBuffer::from_host(&stream, &update)?;
    let polar_bound_amax = DeviceBuffer::from_host(&stream, &[bound])?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * MUON_COOPERATIVE_BLOCKS)?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(&stream, NORM_COLS)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * NORM_COLS)?;
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &[1.0_f32])?;

    module.muon_tma_finish_update_deferred_quantization(MuonTmaFinishArgs {
        stream: &stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        polar_update: &polar_update,
        polar_bound_amax: &polar_bound_amax,
        polar_chunks: &mut polar_chunks,
        normuon_factors: &mut normuon_factors,
        normuon_chunks: &mut normuon_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: NORM_LEN as u32,
        matrix_rows: NORM_ROWS as u32,
        matrix_cols: NORM_COLS as u32,
        polar_cols: NORM_COLS as u32,
        learning_rate: LEARNING_RATE,
        weight_decay: 0.0,
        average_coefficient: 1.0,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
        apply_polar_sqrt_bound: u32::from(bound > 1.0),
    })?;

    let actual_second = second_momentum.to_host_vec(&stream)?;
    let actual_factors = normuon_factors.to_host_vec(&stream)?;
    let actual_chunks = normuon_chunks.to_host_vec(&stream)?;
    common::assert_slice_close(&actual_second, &expected_second, 2.0e-6);
    common::assert_slice_close(&actual_factors, &expected_factors, 2.0e-5);
    assert!(
        (actual_chunks[0] - expected_scale).abs() <= 2.0e-6,
        "actual_scale={} expected_scale={expected_scale}",
        actual_chunks[0]
    );

    let muon_scale = 0.2 * (NORM_COLS as f32).sqrt();
    let expected_z: Vec<_> = update
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            -LEARNING_RATE
                * muon_scale
                * value
                * polar_scale
                * expected_factors[index / NORM_COLS]
                * expected_scale
        })
        .collect();
    common::assert_slice_close(&z_master.to_host_vec(&stream)?, &expected_z, 2.0e-6);
    common::assert_slice_close(&x_master.to_host_vec(&stream)?, &expected_z, 2.0e-6);

    let transformed_sumsq = update
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let transformed =
                value * polar_scale * actual_factors[index / NORM_COLS] * actual_chunks[0];
            transformed * transformed
        })
        .sum::<f32>();
    assert!(
        (transformed_sumsq - raw_sumsq).abs() <= raw_sumsq * 2.0e-5,
        "transformed_sumsq={transformed_sumsq} raw_sumsq={raw_sumsq}"
    );
    Ok(())
}

pub fn run_hyperball_update_case() -> Result<(), Box<dyn Error>> {
    const LEARNING_RATE: f32 = 0.018;
    const LR_MULTIPLIER: f32 = 0.75;
    const AVERAGE_COEFFICIENT: f32 = 0.3;
    const BETA2: f32 = 0.95;

    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let update: Vec<_> = (0..LEN)
        .map(|index| {
            let row = index / COLS;
            let col = index % COLS;
            ((row * 13 + col * 7) % 41) as f32 / 37.0 - 0.5
        })
        .collect();
    let old_second: Vec<_> = (0..ROWS).map(|row| 0.02 + row as f32 / 20_000.0).collect();
    let z_values: Vec<_> = (0..LEN)
        .map(|index| ((index * 29 % 211) as f32 - 105.0) / 173.0)
        .collect();
    let x_values: Vec<_> = (0..LEN)
        .map(|index| ((index * 17 % 157) as f32 - 78.0) / 199.0)
        .collect();

    let mut factors = vec![0.0_f32; ROWS];
    for row in 0..ROWS {
        let sumsq = update[row * COLS..(row + 1) * COLS]
            .iter()
            .map(|value| value * value)
            .sum::<f32>();
        let next_second = BETA2 * old_second[row] + (1.0 - BETA2) * sumsq / COLS as f32;
        factors[row] = next_second.max(1.0e-10).sqrt().recip();
    }
    let radius = z_values
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let update_norm = update
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let transformed = value * factors[index / COLS];
            transformed * transformed
        })
        .sum::<f32>()
        .sqrt();
    let step_scale = LEARNING_RATE * LR_MULTIPLIER * radius / update_norm;
    let candidate: Vec<_> = z_values
        .iter()
        .zip(update.iter())
        .enumerate()
        .map(|(index, (&z, &direction))| z - step_scale * direction * factors[index / COLS])
        .collect();
    let candidate_norm = candidate
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let projection = radius / candidate_norm;
    let expected_z: Vec<_> = candidate.iter().map(|value| value * projection).collect();
    let expected_x: Vec<_> = x_values
        .iter()
        .zip(expected_z.iter())
        .map(|(&x, &z)| x + AVERAGE_COEFFICIENT * (z - x))
        .collect();
    let expected_schedule_amax = expected_z
        .iter()
        .zip(expected_x.iter())
        .map(|(&z, &x)| (z + SCHEDULE_BETA * (x - z)).abs())
        .fold(0.0_f32, f32::max);

    let grad = DeviceBuffer::<f32>::zeroed(&stream, LEN)?;
    let momentum = DeviceBuffer::<u16>::zeroed(&stream, LEN)?;
    let second_momentum = DeviceBuffer::from_host(&stream, &old_second)?;
    let z_master = DeviceBuffer::from_host(&stream, &z_values)?;
    let x_master = DeviceBuffer::from_host(&stream, &x_values)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, LEN / 2)?;
    let scales = zero_scales(&stream, LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: ROWS as u32,
        cols: COLS as u32,
        learning_rate_multiplier: LR_MULTIPLIER,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let polar_update = DeviceBuffer::from_host(&stream, &update)?;
    let polar_bound_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * MUON_COOPERATIVE_BLOCKS)?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(&stream, COLS)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * COLS)?;
    let mut hyperball_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * COLS)?;
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &[1.0_f32])?;

    module.muon_tma_finish_hyperball_update_deferred_quantization(MuonTmaHyperballFinishArgs {
        finish: MuonTmaFinishArgs {
            stream: &stream,
            slots: &slots,
            symexp_lin_slots: &symexp_lin_slots,
            polar_update: &polar_update,
            polar_bound_amax: &polar_bound_amax,
            polar_chunks: &mut polar_chunks,
            normuon_factors: &mut normuon_factors,
            normuon_chunks: &mut normuon_chunks,
            qk_clip_factors: &qk_clip_factors,
            slot_index: 0,
            matrix_len: LEN as u32,
            matrix_rows: ROWS as u32,
            matrix_cols: COLS as u32,
            polar_cols: COLS as u32,
            learning_rate: LEARNING_RATE,
            weight_decay: 0.0,
            average_coefficient: AVERAGE_COEFFICIENT,
            schedule_beta: SCHEDULE_BETA,
            symexp_lin_beta: 0.0,
            apply_polar_sqrt_bound: 0,
        },
        hyperball_chunks: &mut hyperball_chunks,
        use_schedule_free: true,
    })?;

    let actual_z = z_master.to_host_vec(&stream)?;
    let actual_x = x_master.to_host_vec(&stream)?;
    common::assert_slice_close(&actual_z, &expected_z, 3.0e-5);
    common::assert_slice_close(&actual_x, &expected_x, 3.0e-5);
    let actual_radius = actual_z
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    assert!(
        (actual_radius - radius).abs() <= radius * 3.0e-5,
        "actual_radius={actual_radius} radius={radius}"
    );
    assert!((normuon_chunks.to_host_vec(&stream)?[1] - update_norm).abs() <= update_norm * 3.0e-5);
    assert!((schedule_amax.to_host_vec(&stream)?[0] - expected_schedule_amax).abs() <= 3.0e-5);
    assert!(bytes.to_host_vec(&stream)?.iter().all(|&value| value == 0));
    assert_eq!(scales.to_host_vec(&stream)?, zero_scale_values(LEN));
    Ok(())
}

pub fn run_hyperball_rectangular_update_case() -> Result<(), Box<dyn Error>> {
    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    for bound in [1.0, 64.0] {
        for (rows, cols) in [(32, 64), (64, 32), (128, 64)] {
            run_hyperball_shape(&stream, &module, rows, cols, bound)?;
        }
    }
    Ok(())
}

fn run_hyperball_shape(
    stream: &cuda_core::CudaStream,
    module: &OptimizerModule,
    rows: usize,
    cols: usize,
    bound: f32,
) -> Result<(), Box<dyn Error>> {
    const LEARNING_RATE: f32 = 0.018;
    const LR_MULTIPLIER: f32 = 0.625;
    const BETA2: f32 = 0.95;

    let len = rows * cols;
    let polar_rows = rows.min(cols);
    let polar_cols = rows.max(cols);
    let polar_scale = bound.sqrt().recip();
    let update: Vec<_> = (0..len)
        .map(|index| ((index * 23 % 101) as f32 - 50.0) / 71.0)
        .collect();
    let old_second: Vec<_> = (0..polar_cols)
        .map(|neuron| 0.015 + neuron as f32 / 30_000.0)
        .collect();
    let z_values: Vec<_> = (0..len)
        .map(|index| ((index * 31 % 193) as f32 - 96.0) / 151.0)
        .collect();

    let expected_second: Vec<_> = (0..polar_cols)
        .map(|neuron| {
            let sumsq = (0..polar_rows)
                .map(|row| (update[row * polar_cols + neuron] * polar_scale).powi(2))
                .sum::<f32>();
            BETA2 * old_second[neuron] + (1.0 - BETA2) * sumsq / polar_rows as f32
        })
        .collect();
    let direction: Vec<_> = (0..len)
        .map(|index| {
            let row = index / cols;
            let col = index % cols;
            let update_index = if rows > cols { col * rows + row } else { index };
            let neuron = if rows >= cols { row } else { col };
            update[update_index] * polar_scale / expected_second[neuron].max(1.0e-10).sqrt()
        })
        .collect();
    let radius = z_values
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let update_norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let step_scale = LEARNING_RATE * LR_MULTIPLIER * radius / update_norm;
    let candidate: Vec<_> = z_values
        .iter()
        .zip(direction.iter())
        .map(|(&z, &u)| z - step_scale * u)
        .collect();
    let candidate_norm = candidate
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    let projection = radius / candidate_norm;
    let expected_z: Vec<_> = candidate.iter().map(|value| value * projection).collect();

    let grad = DeviceBuffer::<f32>::zeroed(stream, len)?;
    let momentum = DeviceBuffer::<u16>::zeroed(stream, len)?;
    let second_momentum = DeviceBuffer::from_host(stream, &old_second)?;
    let z_master = DeviceBuffer::from_host(stream, &z_values)?;
    let x_master = DeviceBuffer::<f32>::zeroed(stream, len)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(stream, len / 2)?;
    let scales = zero_scales(stream, len)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: rows as u32,
        cols: cols as u32,
        learning_rate_multiplier: LR_MULTIPLIER,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(stream)?;
    let polar_update = DeviceBuffer::from_host(stream, &update)?;
    let polar_bound_amax = DeviceBuffer::from_host(stream, &[bound])?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(stream, 2 * MUON_COOPERATIVE_BLOCKS)?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(stream, polar_cols)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(stream, 2 * polar_cols)?;
    let mut hyperball_chunks = DeviceBuffer::<f32>::zeroed(stream, 2 * polar_cols)?;
    let qk_clip_factors = DeviceBuffer::from_host(stream, &[1.0_f32])?;

    module.muon_tma_finish_hyperball_update_deferred_quantization(MuonTmaHyperballFinishArgs {
        finish: MuonTmaFinishArgs {
            stream,
            slots: &slots,
            symexp_lin_slots: &symexp_lin_slots,
            polar_update: &polar_update,
            polar_bound_amax: &polar_bound_amax,
            polar_chunks: &mut polar_chunks,
            normuon_factors: &mut normuon_factors,
            normuon_chunks: &mut normuon_chunks,
            qk_clip_factors: &qk_clip_factors,
            slot_index: 0,
            matrix_len: len as u32,
            matrix_rows: rows as u32,
            matrix_cols: cols as u32,
            polar_cols: polar_cols as u32,
            learning_rate: LEARNING_RATE,
            weight_decay: 0.0,
            average_coefficient: 1.0,
            schedule_beta: SCHEDULE_BETA,
            symexp_lin_beta: 0.0,
            apply_polar_sqrt_bound: u32::from(bound > 1.0),
        },
        hyperball_chunks: &mut hyperball_chunks,
        use_schedule_free: false,
    })?;

    common::assert_slice_close(
        &second_momentum.to_host_vec(stream)?,
        &expected_second,
        2.0e-6,
    );
    let actual_z = z_master.to_host_vec(stream)?;

    common::assert_slice_close(&actual_z, &expected_z, 4.0e-5);
    common::assert_slice_close(&x_master.to_host_vec(stream)?, &expected_z, 4.0e-5);
    let actual_radius = actual_z
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    assert!(
        (actual_radius - radius).abs() <= radius * 4.0e-5,
        "shape={rows}x{cols} actual_radius={actual_radius} radius={radius}"
    );
    Ok(())
}

pub fn run_sign_update_case() -> Result<(), Box<dyn Error>> {
    run_sign_update(false)
}

pub fn run_muon_vs_sign_update_case() -> Result<(), Box<dyn Error>> {
    run_sign_update(true)
}

fn run_sign_update(variance_adaptive: bool) -> Result<(), Box<dyn Error>> {
    const SIGN_ROWS: usize = 32;
    const SIGN_COLS: usize = 32;
    const SIGN_LEN: usize = SIGN_ROWS * SIGN_COLS;
    const MU: f32 = 0.9;
    const GRAD_SCALE: f32 = 0.25;
    const LEARNING_RATE: f32 = 0.004;
    const LR_MULTIPLIER: f32 = 0.75;
    const WEIGHT_DECAY: f32 = 0.1;
    const AVERAGE_COEFFICIENT: f32 = 0.3;

    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let grad_values: Vec<_> = (0..SIGN_LEN)
        .map(|index| ((index * 41 % 97) as f32 - 48.0) / 37.0)
        .collect();
    let momentum_values: Vec<_> = (0..SIGN_LEN)
        .map(|index| ((index * 17 % 61) as f32 - 30.0) / 53.0)
        .collect();
    let variance_values: Vec<_> = (0..SIGN_LEN)
        .map(|index| 0.02 + (index * 19 % 89) as f32 / 401.0)
        .collect();
    let variance_bits = common::f32_slice_to_bf16_bits(&variance_values);
    let stored_variance_values = common::bf16_bits_slice_to_f32(&variance_bits);
    let second_values: Vec<_> = (0..SIGN_COLS)
        .map(|index| 0.25 + index as f32 / 1000.0)
        .collect();
    let z_values: Vec<_> = (0..SIGN_LEN)
        .map(|index| (index as f32 - 511.0) / 997.0)
        .collect();
    let x_values: Vec<_> = (0..SIGN_LEN)
        .map(|index| (307.0 - index as f32) / 613.0)
        .collect();

    let grad = DeviceBuffer::from_host(&stream, &grad_values)?;
    let momentum_bits = common::f32_slice_to_bf16_bits(&momentum_values);
    let momentum_values = common::bf16_bits_slice_to_f32(&momentum_bits);
    let momentum = DeviceBuffer::from_host(&stream, &momentum_bits)?;
    let variance = DeviceBuffer::from_host(&stream, &variance_bits)?;
    let second_momentum = DeviceBuffer::from_host(&stream, &second_values)?;
    let z_master = DeviceBuffer::from_host(&stream, &z_values)?;
    let x_master = DeviceBuffer::from_host(&stream, &x_values)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, SIGN_LEN / 2)?;
    let scales = zero_scales(&stream, SIGN_LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: variance.cu_deviceptr(),
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: SIGN_ROWS as u32,
        cols: SIGN_COLS as u32,
        learning_rate_multiplier: LR_MULTIPLIER,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let mut update_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2)?;
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &[1.0_f32])?;

    module.muon_tma_sign_update_deferred_quantization(MuonTmaSignUpdateArgs {
        stream: &stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        update_chunks: &mut update_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: SIGN_LEN as u32,
        mu: MU,
        grad_scale: GRAD_SCALE,
        variance_adaptive: variance_adaptive as u32,
        learning_rate: LEARNING_RATE,
        weight_decay: WEIGHT_DECAY,
        average_coefficient: AVERAGE_COEFFICIENT,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
    })?;

    let effective_lr = LEARNING_RATE * LR_MULTIPLIER;
    let decay = 1.0 - effective_lr * WEIGHT_DECAY;
    let mut expected_momentum = Vec::with_capacity(SIGN_LEN);
    let mut expected_variance = stored_variance_values.clone();
    let mut expected_z = Vec::with_capacity(SIGN_LEN);
    let mut expected_x = Vec::with_capacity(SIGN_LEN);
    let mut expected_schedule_amax = 0.0_f32;
    for index in 0..SIGN_LEN {
        let next_momentum =
            MU * momentum_values[index] + (1.0 - MU) * grad_values[index] * GRAD_SCALE;
        let direction_source = if variance_adaptive {
            let g = grad_values[index] * GRAD_SCALE;
            let innovation = momentum_values[index] - g;
            let next_variance =
                MU * stored_variance_values[index] + MU * (1.0 - MU) * innovation * innovation;
            expected_variance[index] =
                common::bf16_bits_to_f32(common::f32_to_bf16_bits(next_variance));
            next_momentum
        } else {
            next_momentum
        };
        let sign = if direction_source > 0.0 {
            1.0
        } else if direction_source < 0.0 {
            -1.0
        } else {
            0.0
        };
        let next_z = z_values[index] * decay - effective_lr * sign;
        let next_x = x_values[index] + AVERAGE_COEFFICIENT * (next_z - x_values[index]);
        expected_momentum.push(common::f32_to_bf16_bits(next_momentum));
        expected_z.push(next_z);
        expected_x.push(next_x);
        expected_schedule_amax =
            expected_schedule_amax.max((next_z + SCHEDULE_BETA * (next_x - next_z)).abs());
    }

    assert_eq!(momentum.to_host_vec(&stream)?, expected_momentum);
    common::assert_slice_close(
        &common::bf16_bits_slice_to_f32(&variance.to_host_vec(&stream)?),
        &expected_variance,
        0.0,
    );
    common::assert_slice_close(&z_master.to_host_vec(&stream)?, &expected_z, 1.0e-6);
    common::assert_slice_close(&x_master.to_host_vec(&stream)?, &expected_x, 1.0e-6);
    assert_eq!(second_momentum.to_host_vec(&stream)?, second_values);
    assert!((schedule_amax.to_host_vec(&stream)?[0] - expected_schedule_amax).abs() <= 1.0e-6);
    assert!(bytes.to_host_vec(&stream)?.iter().all(|&value| value == 0));
    assert_eq!(scales.to_host_vec(&stream)?, zero_scale_values(SIGN_LEN));
    Ok(())
}

pub fn run_sign_qk_clip_case() -> Result<(), Box<dyn Error>> {
    const CLIP_ROWS: usize = 2048;
    const CLIP_COLS: usize = 6272;
    const CLIP_LEN: usize = CLIP_ROWS * CLIP_COLS;
    const HEAD_DIM: usize = 32;
    const MU: f32 = 0.9;
    const LEARNING_RATE: f32 = 0.01;
    const AVERAGE_COEFFICIENT: f32 = 0.25;

    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let grad_values = vec![1.0_f32; CLIP_LEN];
    let momentum_values = vec![0.5_f32; CLIP_LEN];
    let z_values = vec![1.0_f32; CLIP_LEN];
    let x_values = vec![2.0_f32; CLIP_LEN];
    let grad = DeviceBuffer::from_host(&stream, &grad_values)?;
    let momentum_bits = common::f32_slice_to_bf16_bits(&momentum_values);
    let momentum_values = common::bf16_bits_slice_to_f32(&momentum_bits);
    let momentum = DeviceBuffer::from_host(&stream, &momentum_bits)?;
    let second_momentum = DeviceBuffer::<f32>::zeroed(&stream, CLIP_ROWS)?;
    let z_master = DeviceBuffer::from_host(&stream, &z_values)?;
    let x_master = DeviceBuffer::from_host(&stream, &x_values)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(&stream, CLIP_LEN / 2)?;
    let scales = zero_scales(&stream, CLIP_LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(&stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: CLIP_COLS as u32,
        cols: CLIP_ROWS as u32,
        learning_rate_multiplier: 1.0,
        qk_clip_factor_offset: 0,
        qk_clip_head_dim: HEAD_DIM as u32,
    };
    let slots = DeviceBuffer::from_host(&stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(&stream)?;
    let mut update_chunks = DeviceBuffer::<f32>::zeroed(&stream, 2 * CLIP_COLS)?;
    let head_factors: Vec<f32> = (0..CLIP_ROWS / HEAD_DIM)
        .map(|head| if head % 2 == 0 { 0.5 } else { 0.25 })
        .collect();
    let qk_clip_factors = DeviceBuffer::from_host(&stream, &head_factors)?;

    module.muon_tma_sign_update_deferred_quantization(MuonTmaSignUpdateArgs {
        stream: &stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        update_chunks: &mut update_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: CLIP_LEN as u32,
        mu: MU,
        grad_scale: 1.0,
        variance_adaptive: 0,
        learning_rate: LEARNING_RATE,
        weight_decay: 0.0,
        average_coefficient: AVERAGE_COEFFICIENT,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
    })?;

    let next_momentum = MU * 0.5 + (1.0 - MU);
    let next_z = 1.0 - LEARNING_RATE;
    let next_x = 2.0 + AVERAGE_COEFFICIENT * (next_z - 2.0);
    let mut expected_momentum = vec![0.0_f32; CLIP_LEN];
    let mut expected_z = vec![0.0_f32; CLIP_LEN];
    let mut expected_x = vec![0.0_f32; CLIP_LEN];
    let mut expected_schedule_amax = 0.0_f32;
    for col in 0..CLIP_COLS {
        let factor = if col >= 2 * CLIP_ROWS {
            1.0
        } else if (col % CLIP_ROWS / HEAD_DIM) % 2 == 0 {
            0.5
        } else {
            0.25
        };
        for index in col * CLIP_ROWS..(col + 1) * CLIP_ROWS {
            expected_momentum[index] = next_momentum * factor;
            expected_z[index] = next_z * factor;
            expected_x[index] = next_x * factor;
            expected_schedule_amax = expected_schedule_amax.max(
                (expected_z[index] + SCHEDULE_BETA * (expected_x[index] - expected_z[index])).abs(),
            );
        }
    }
    assert_eq!(
        momentum.to_host_vec(&stream)?,
        common::f32_slice_to_bf16_bits(&expected_momentum)
    );
    common::assert_slice_close(&z_master.to_host_vec(&stream)?, &expected_z, 1.0e-7);
    common::assert_slice_close(&x_master.to_host_vec(&stream)?, &expected_x, 1.0e-7);
    assert!((schedule_amax.to_host_vec(&stream)?[0] - expected_schedule_amax).abs() <= 1.0e-7);
    Ok(())
}

pub fn run_split_matches_reference_case() -> Result<(), Box<dyn Error>> {
    let (_, stream, module) = common::cuda_test_module(OptimizerModule::from_module)?;
    let split = run_finish(&stream, &module, false, true)?;
    let cooperative = run_finish(&stream, &module, true, true)?;
    let materialized = run_finish(&stream, &module, false, false)?;
    assert_eq!(split.second_momentum, materialized.second_momentum);
    assert_eq!(split, materialized);
    assert_eq!(split.z, cooperative.z);
    assert_eq!(split.x, cooperative.x);
    assert_eq!(split.second_momentum, cooperative.second_momentum);
    assert_eq!(split.schedule_amax, cooperative.schedule_amax);
    assert_eq!(split.bytes, cooperative.bytes);
    assert_eq!(split.scales, cooperative.scales);
    assert_eq!(split.global_scale, cooperative.global_scale);
    Ok(())
}

#[derive(Debug, PartialEq)]
struct FinishOutput {
    z: Vec<f32>,
    x: Vec<f32>,
    second_momentum: Vec<f32>,
    schedule_amax: Vec<f32>,
    bytes: Vec<u8>,
    scales: Vec<u8>,
    global_scale: Vec<f32>,
}

fn run_finish(
    stream: &cuda_core::CudaStream,
    module: &OptimizerModule,
    cooperative: bool,
    defer_bound: bool,
) -> Result<FinishOutput, Box<dyn Error>> {
    let z: Vec<_> = (0..LEN).map(|i| (i as f32 - 511.0) / 997.0).collect();
    let x: Vec<_> = (0..LEN).map(|i| (307.0 - i as f32) / 613.0).collect();
    let scale = if defer_bound { 1.0 } else { 0.5 };
    let update: Vec<_> = (0..LEN)
        .map(|i| (((i * 73 % 257) as f32 - 128.0) / 211.0) * scale)
        .collect();
    let grad = DeviceBuffer::<f32>::zeroed(stream, LEN)?;
    let momentum = DeviceBuffer::<u16>::zeroed(stream, LEN)?;
    let second_momentum = DeviceBuffer::<f32>::zeroed(stream, COLS)?;
    let z_master = DeviceBuffer::from_host(stream, &z)?;
    let x_master = DeviceBuffer::from_host(stream, &x)?;
    let schedule_amax = DeviceBuffer::<f32>::zeroed(stream, 1)?;
    let bytes = DeviceBuffer::<u8>::zeroed(stream, LEN / 2)?;
    let scales = zero_scales(stream, LEN)?;
    let global_scale = DeviceBuffer::<f32>::zeroed(stream, 1)?;
    let descriptor = MuonSlotDescriptor {
        grad: grad.cu_deviceptr(),
        momentum: momentum.cu_deviceptr(),
        variance: 0,
        second_momentum: second_momentum.cu_deviceptr(),
        z_master: z_master.cu_deviceptr(),
        x_master: x_master.cu_deviceptr(),
        schedule_amax: schedule_amax.cu_deviceptr(),
        bytes: bytes.cu_deviceptr(),
        scales: scales.cu_deviceptr(),
        global_scale: global_scale.cu_deviceptr(),
        rows: ROWS as u32,
        cols: COLS as u32,
        learning_rate_multiplier: 0.75,
        qk_clip_factor_offset: u32::MAX,
        qk_clip_head_dim: 0,
    };
    let slots = DeviceBuffer::from_host(stream, &[descriptor])?;
    let symexp_lin_slots = disabled_symexp_slots(stream)?;
    let polar_update = DeviceBuffer::from_host(stream, &update)?;
    let polar_bound_amax = DeviceBuffer::from_host(stream, &[4.0_f32])?;
    let mut polar_chunks = DeviceBuffer::<f32>::zeroed(stream, 2 * MUON_COOPERATIVE_BLOCKS)?;
    let mut normuon_factors = DeviceBuffer::<f32>::zeroed(stream, COLS)?;
    let mut normuon_chunks = DeviceBuffer::<f32>::zeroed(stream, 2 * COLS)?;
    let qk_clip_factors = DeviceBuffer::from_host(stream, &[1.0_f32])?;
    let args = MuonTmaFinishArgs {
        stream,
        slots: &slots,
        symexp_lin_slots: &symexp_lin_slots,
        polar_update: &polar_update,
        polar_bound_amax: &polar_bound_amax,
        polar_chunks: &mut polar_chunks,
        normuon_factors: &mut normuon_factors,
        normuon_chunks: &mut normuon_chunks,
        qk_clip_factors: &qk_clip_factors,
        slot_index: 0,
        matrix_len: LEN as u32,
        matrix_rows: ROWS as u32,
        matrix_cols: COLS as u32,
        polar_cols: COLS as u32,
        learning_rate: 0.03,
        weight_decay: 0.1,
        average_coefficient: 0.2,
        schedule_beta: SCHEDULE_BETA,
        symexp_lin_beta: 0.0,
        apply_polar_sqrt_bound: u32::from(defer_bound),
    };
    if cooperative {
        module.muon_tma_finish_update_cooperative_reference(args)?;
    } else {
        module.muon_tma_finish_update(args)?;
    }
    Ok(FinishOutput {
        z: z_master.to_host_vec(stream)?,
        x: x_master.to_host_vec(stream)?,
        second_momentum: second_momentum.to_host_vec(stream)?,
        schedule_amax: schedule_amax.to_host_vec(stream)?,
        bytes: bytes.to_host_vec(stream)?,
        scales: scales.to_host_vec(stream)?,
        global_scale: global_scale.to_host_vec(stream)?,
    })
}
