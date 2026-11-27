use gpt2_nvfp4::{GPT2_CONTEXT_LEN, GPT2_MLP, GPT2_N_EMBD};
use rust_kernels_cuda::{activation::RELU2_INITIAL_MEAN, nvfp4::nvfp4_rowwise_value};

const TOLERANCE: f32 = 2.0e-6;

pub fn assert_relu2_samples(activation: &[f32]) {
    for row in [0, 1, 17, GPT2_CONTEXT_LEN - 1] {
        assert_positive_relu2(activation, row, 0);
        assert_positive_relu2(activation, row, 37);
        assert_positive_relu2(activation, row, GPT2_N_EMBD + 11);
        assert_centered_zero(activation, row, GPT2_N_EMBD / 2);
        assert_centered_zero(activation, row, GPT2_N_EMBD + GPT2_N_EMBD / 2 + 5);
    }
}

pub fn assert_down_projection_residual_add(
    residual_before: &[f32],
    residual_after: &[f32],
    bytes: &[u8],
    scales: &[u8],
    globals: &[f32],
) {
    for row in [0, 1, 17, GPT2_CONTEXT_LEN - 1] {
        for col in [0, 37, GPT2_N_EMBD / 2, GPT2_N_EMBD - 1] {
            let expected = nvfp4_rowwise_value(bytes, scales, globals, GPT2_MLP, row, col);
            assert_residual_delta(residual_before, residual_after, row, col, expected);
        }
    }
}

fn assert_positive_relu2(activation: &[f32], row: usize, col: usize) {
    let actual = activation[row * GPT2_MLP + col];
    let expected = 0.25_f32 - RELU2_INITIAL_MEAN;
    let error = (actual - expected).abs();
    assert!(
        error <= TOLERANCE,
        "row={row} col={col} actual={actual:.8e} expected={expected:.8e} error={error:.8e}"
    );
}

fn assert_centered_zero(activation: &[f32], row: usize, col: usize) {
    let actual = activation[row * GPT2_MLP + col];
    assert_eq!(
        actual, -RELU2_INITIAL_MEAN,
        "row={row} col={col} actual={actual:.8e}"
    );
}

fn assert_residual_delta(
    residual_before: &[f32],
    residual_after: &[f32],
    row: usize,
    col: usize,
    expected_delta: f32,
) {
    let index = row * GPT2_N_EMBD + col;
    let actual_delta = residual_after[index] - residual_before[index];
    let error = (actual_delta - expected_delta).abs();
    assert!(
        error <= TOLERANCE,
        "row={row} col={col} actual_delta={actual_delta:.8e} expected_delta={expected_delta:.8e} error={error:.8e}"
    );
}
