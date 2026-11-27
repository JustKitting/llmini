use std::fmt;

use gpt2_nvfp4::{
    GPT2_CONTEXT_LEN, GPT2_FULL_ATTENTION_WINDOW, GPT2_N_EMBD, GPT2_N_HEAD,
    attention_headwise_gate_enabled, stable_mask_gamma,
};
use rust_kernels_cuda::nvfp4::nvfp4_rowwise_value;

use crate::common::f16::tc_f16;

const HEAD_DIM: usize = GPT2_N_EMBD / GPT2_N_HEAD;
const ATTENTION_TOLERANCE: f32 = 1.0e-5;
const RESIDUAL_TOLERANCE: f32 = 2.0e-6;

pub fn assert_qkv_nonzero(qkv: &[f32]) {
    let nonzero = |start| {
        qkv[start..start + GPT2_N_EMBD]
            .iter()
            .any(|value| value.abs() > 1.0e-7)
    };
    assert!(nonzero(0) && nonzero(GPT2_N_EMBD) && nonzero(2 * GPT2_N_EMBD));
}

pub fn assert_attention_log_sum_exp(log_sum_exp: &[f32]) {
    assert!(log_sum_exp.iter().all(|value| value.is_finite()));
    assert!(log_sum_exp.iter().any(|value| value.abs() > 1.0e-7));
}

pub fn assert_attention_matches(qkv: &[f32], out: &[f32], qkv_dim: usize) {
    assert_eq!(
        HEAD_DIM, 64,
        "this fixture uses zero learned QK temperature"
    );
    let gamma = stable_mask_gamma();
    let gate = if attention_headwise_gate_enabled() {
        0.5
    } else {
        1.0
    };
    for row in [0, 1, 2, 17, 128, GPT2_CONTEXT_LEN - 1]
        .into_iter()
        .filter(|&r| r < GPT2_CONTEXT_LEN)
    {
        let first_key = (row + 1).saturating_sub(GPT2_FULL_ATTENTION_WINDOW);
        // Zero temperature makes all visible logits zero, including the
        // selective-attention mask. StableMask still adds future pseudo-mass.
        let future_mass = if gamma > 0.0 {
            (row + 1..GPT2_CONTEXT_LEN)
                .map(|key| (-(key as f32) * gamma).exp())
                .sum::<f32>()
        } else {
            0.0
        };
        let weight = tc_f16(1.0 / ((row + 1 - first_key) as f32 + future_mass));
        for head in [0, GPT2_N_HEAD / 2, GPT2_N_HEAD - 1] {
            for dim in [0, 1, HEAD_DIM / 2, HEAD_DIM - 1] {
                let mut expected = 0.0;
                for key in first_key..=row {
                    let index = key * qkv_dim + 2 * GPT2_N_EMBD + head * HEAD_DIM + dim;
                    let value = tc_f16(qkv[index]);
                    expected += weight * value;
                }

                let col = head * HEAD_DIM + dim;
                assert_scaled_close(
                    format_args!("row={row} head={head} dim={dim}"),
                    out[row * GPT2_N_EMBD + col],
                    gate * expected,
                    ATTENTION_TOLERANCE,
                );
            }
        }
    }
}

pub fn assert_output_amax(out: &[f32], output_amax: &[f32]) {
    for (row, actual) in output_amax.iter().copied().enumerate() {
        let row_base = row * GPT2_N_EMBD;
        let expected = out[row_base..row_base + GPT2_N_EMBD]
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f32, f32::max);
        assert_scaled_close(format_args!("row={row}"), actual, expected, 1.0e-7);
    }
}

pub fn assert_c_proj_residual_add(
    residual_before: &[f32],
    residual_after: &[f32],
    bytes: &[u8],
    scales: &[u8],
    globals: &[f32],
) {
    for (index, &before) in residual_before.iter().enumerate() {
        let row = index / GPT2_N_EMBD;
        let col = index % GPT2_N_EMBD;
        let expected = before + nvfp4_rowwise_value(bytes, scales, globals, GPT2_N_EMBD, row, col);
        assert_scaled_close(
            format_args!("index={index}"),
            residual_after[index],
            expected,
            RESIDUAL_TOLERANCE,
        );
    }
}

fn assert_scaled_close(
    context: fmt::Arguments<'_>,
    actual: f32,
    expected: f32,
    relative_tolerance: f32,
) {
    let error = (actual - expected).abs();
    let tolerance = expected.abs().max(1.0) * relative_tolerance;
    assert!(
        error <= tolerance,
        "{context} actual={actual:.8e} expected={expected:.8e} error={error:.8e} tolerance={tolerance:.8e}"
    );
}
