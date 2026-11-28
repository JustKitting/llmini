use std::fmt;

use gpt2_nvfp4::{
    GPT2_FULL_ATTENTION_WINDOW, GPT2_N_EMBD, GPT2_N_HEAD, attention_headwise_gate_enabled,
    partial_key_offset_enabled, selective_attention_enabled, stable_mask_gamma,
};
use rust_kernels_cuda::position::key_offset_dim;

use crate::common::f16::tc_f16;

const HEAD_DIM: usize = GPT2_N_EMBD / GPT2_N_HEAD;
const ATTENTION_TOLERANCE: f32 = 5.0e-5;
const RESIDUAL_TOLERANCE: f32 = 1.0e-7;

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

pub fn assert_attention_matches(qkv: &[f32], out: &[f32], tokens: usize, stride: usize) {
    let gamma = stable_mask_gamma();
    let gate = if attention_headwise_gate_enabled() {
        0.5
    } else {
        1.0
    };
    let window = GPT2_FULL_ATTENTION_WINDOW.min(tokens);
    let key_offset = partial_key_offset_enabled();
    let selective = selective_attention_enabled();
    for row in [0, 1, 2, 17, 64, tokens - 1] {
        let first = (row + 1).saturating_sub(window);
        // The selective head accumulates its own earlier positive scores.
        let correction = (first..=row)
            .map(|key| {
                if selective && key != 0 {
                    (key + 1..row)
                        .map(|query| attention_dot(qkv, stride, query, key, 0, key_offset).max(0.0))
                        .sum::<f32>()
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        for head in [0, GPT2_N_HEAD / 2, GPT2_N_HEAD - 1] {
            let scores = (first..=row)
                .zip(&correction)
                .map(|(key, mask)| {
                    (attention_dot(qkv, stride, row, key, head, key_offset) - mask)
                        / (HEAD_DIM as f32).sqrt()
                })
                .collect::<Vec<_>>();
            let future = (row + 1..tokens)
                .filter(|_| gamma > 0.0)
                .map(|key| -(key as f32) * gamma);
            let score_max = scores
                .iter()
                .copied()
                .chain(future.clone())
                .fold(f32::NEG_INFINITY, f32::max);
            let denom = scores
                .iter()
                .copied()
                .chain(future)
                .map(|score| (score - score_max).exp())
                .sum::<f32>();

            for dim in [0, 1, HEAD_DIM / 2, HEAD_DIM - 1] {
                let mut expected = 0.0;
                for (key, score) in (first..=row).zip(scores.iter().copied()) {
                    let weight = tc_f16((score - score_max).exp() / denom);
                    let value = tc_f16(qkv_value(qkv, stride, key, head, dim, 2 * GPT2_N_EMBD));
                    expected += weight * value;
                }

                let col = head * HEAD_DIM + dim;
                assert_scaled_close(
                    format_args!("row={row} head={head} dim={dim}"),
                    out[row * GPT2_N_EMBD + col],
                    expected * gate,
                    ATTENTION_TOLERANCE,
                );
            }
        }
    }
}

fn attention_dot(
    qkv: &[f32],
    stride: usize,
    query: usize,
    key: usize,
    head: usize,
    offset: bool,
) -> f32 {
    let q = |dim| qkv_value(qkv, stride, query, head, dim, 0);
    let k = |row, dim| qkv_value(qkv, stride, row, head, dim, GPT2_N_EMBD);
    let norm = |row, section| {
        (0..HEAD_DIM)
            .map(|dim| qkv_value(qkv, stride, row, head, dim, section).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(1.0e-12)
    };
    let previous = key.saturating_sub(1);
    let (query_scale, key_norm, previous_norm) = if HEAD_DIM == 64 {
        (
            (HEAD_DIM as f32).sqrt() / norm(query, 0),
            norm(key, GPT2_N_EMBD),
            norm(previous, GPT2_N_EMBD),
        )
    } else {
        (1.0, 1.0, 1.0)
    };
    (0..HEAD_DIM)
        .map(|dim| {
            let (row, denominator) = if offset && key_offset_dim(dim as u32, HEAD_DIM as u32) {
                (previous, previous_norm)
            } else {
                (key, key_norm)
            };
            tc_f16(q(dim) * query_scale) * tc_f16(k(row, dim) / denominator)
        })
        .sum()
}

fn qkv_value(
    qkv: &[f32],
    stride: usize,
    token: usize,
    head: usize,
    dim: usize,
    offset: usize,
) -> f32 {
    qkv[token * stride + offset + head * HEAD_DIM + dim]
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
    attention_out: &[f32],
    residual_after: &[f32],
) {
    for index in 0..residual_before.len() {
        let expected = residual_before[index] + attention_out[index];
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
