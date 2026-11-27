use cuda_core::DeviceBuffer;
use gpt2_nvfp4::{
    AttentionDims, AttentionForwardArgs, AttentionWeights, GPT2_CONTEXT_LEN, GPT2_N_EMBD,
    GPT2_N_HEAD, HiddenStateDevice, HiddenVectorShape, Nvfp4Shape, QkvVectorShape, QkvWeightShape,
    ResidualWeightShape, RowwiseNvfp4Buffers,
};
use rust_kernels_cuda::attention::AttentionModule;
use rust_kernels_cuda::f16_tc_matmul::F16TcMatmulModule;
use rust_kernels_cuda::nvfp4::Nvfp4DecodeModule;
use rust_kernels_cuda::nvfp4_quant::Nvfp4QuantModule;
use rust_kernels_cuda::nvfp4_tma_matmul::{
    launcher::Nvfp4GemmModule, pad::TmaMatrixPadModule, scale_layout::sm120_scale_padded_mn_extent,
    tma::TmaNvfp4DeviceScaleDescriptors,
};
use rust_kernels_cuda::value_rms::ValueRmsModule;

#[path = "l2_attention/assertions.rs"]
mod assertions;
mod common;
#[path = "l2_attention/data.rs"]
mod data;

use assertions::{
    assert_attention_log_sum_exp, assert_attention_matches, assert_c_proj_residual_add,
    assert_output_amax, assert_qkv_nonzero,
};
use common::cuda_test_context;
use common::forward_scratch::CausalAttentionTcScratchBuffers;
use common::nvfp4::decode_rows_transposed;
use common::upload::{TestResult, attention_projection_tensors, upload_csf_nvfp4_bytes};
use data::{c_proj_identity_weight_bytes, hidden_input, qkv_identity_weight_bytes, residual_input};

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn attention_forward_quantizes_projects_and_applies_causal_attention() -> TestResult {
    let (_, stream, module) = cuda_test_context()?;
    let attention_module = AttentionModule::from_module(module.clone())?;
    let tc_module = F16TcMatmulModule::from_module(module.clone())?;
    let tma_module = Nvfp4GemmModule::from_module(module.clone())?;
    let tma_pad = TmaMatrixPadModule::from_module(module.clone())?;
    let value_rms = ValueRmsModule::from_module(module.clone())?;
    let decoder = Nvfp4DecodeModule::from_module(module.clone())?;
    let quant_module = Nvfp4QuantModule::from_module(module)?;
    let qkv_dim = AttentionDims::new(true).qkv_dim as usize;
    let elements = GPT2_CONTEXT_LEN * GPT2_N_EMBD;

    let (hidden, amax) = hidden_input();
    let residual = residual_input();
    let mut residual_dev = DeviceBuffer::from_host(&stream, &residual)?;
    let mut hidden_dev = DeviceBuffer::from_host(&stream, &hidden)?;
    let mut amax_dev = DeviceBuffer::from_host(&stream, &amax)?;
    let mut mean_dev = DeviceBuffer::<f32>::zeroed(&stream, GPT2_CONTEXT_LEN)?;
    let mut inv_std_dev = DeviceBuffer::<f32>::zeroed(&stream, GPT2_CONTEXT_LEN)?;
    let mut input_nvfp4 = RowwiseNvfp4Buffers::new(&stream, elements, GPT2_CONTEXT_LEN)?;
    let mut qkv_dev = DeviceBuffer::<f32>::zeroed(&stream, GPT2_CONTEXT_LEN * qkv_dim)?;
    let mut value_residual = DeviceBuffer::<f32>::zeroed(&stream, elements)?;
    let mut tma_descriptors = TmaNvfp4DeviceScaleDescriptors::new(&stream)?;
    let mut padded_weight = DeviceBuffer::<u8>::zeroed(
        &stream,
        sm120_scale_padded_mn_extent(qkv_dim) * GPT2_N_EMBD / 2,
    )?;
    let mut attention_log_sum_exp_dev =
        DeviceBuffer::<f32>::zeroed(&stream, GPT2_N_HEAD * GPT2_CONTEXT_LEN)?;
    let mut tc_scratch =
        CausalAttentionTcScratchBuffers::new(&stream, elements, 1, GPT2_N_HEAD, GPT2_CONTEXT_LEN)?;

    let qkv_weight = upload_csf_nvfp4_bytes::<QkvWeightShape>(
        &stream,
        &qkv_identity_weight_bytes(),
        GPT2_N_EMBD,
    )?;
    let qkv_bias = upload_csf_nvfp4_bytes::<QkvVectorShape>(
        &stream,
        &vec![0; QkvVectorShape::BYTE_LEN],
        QkvVectorShape::COLS.max(128).next_power_of_two(),
    )?;
    let c_proj_weight = upload_csf_nvfp4_bytes::<ResidualWeightShape>(
        &stream,
        &c_proj_identity_weight_bytes(),
        GPT2_N_EMBD,
    )?;
    let c_proj_bias = upload_csf_nvfp4_bytes::<HiddenVectorShape>(
        &stream,
        &vec![0; HiddenVectorShape::BYTE_LEN],
        GPT2_N_EMBD,
    )?;

    AttentionWeights::forward(AttentionForwardArgs {
        value_rms: &value_rms,
        value_projection_observer: None,
        block_index: 0,
        use_full_attention: true,
        module: &attention_module,
        tc_module: &tc_module,
        tma_module: &tma_module,
        tma_pad: &tma_pad,
        quant_module: &quant_module,
        input_nvfp4: input_nvfp4.scratch(),
        tc_scratch: tc_scratch.args(),
        tma_descriptors: &mut tma_descriptors,
        tma_weight_bytes_padded: &mut padded_weight,
        projections: attention_projection_tensors(
            &qkv_weight,
            &qkv_bias,
            &c_proj_weight,
            &c_proj_bias,
        ),
        qkv: &mut qkv_dev,
        value_residual: &mut value_residual,
        attention_log_sum_exp: &mut attention_log_sum_exp_dev,
        input_prequantized: false,
        hidden: HiddenStateDevice {
            stream: &stream,
            batch_size: 1,
            seq_len: GPT2_CONTEXT_LEN as u32,
            row_count: GPT2_CONTEXT_LEN as u32,
            residual: &mut residual_dev,
            normalized: &mut hidden_dev,
            normalized_amax: &mut amax_dev,
            mean: &mut mean_dev,
            inv_std: &mut inv_std_dev,
        },
        tape: None,
    })?;

    let qkv = qkv_dev.to_host_vec(&stream)?;
    let out = hidden_dev.to_host_vec(&stream)?;
    let attention_log_sum_exp = attention_log_sum_exp_dev.to_host_vec(&stream)?;
    let output_amax = amax_dev.to_host_vec(&stream)?;
    let residual_out = residual_dev.to_host_vec(&stream)?;
    assert_qkv_nonzero(&qkv);
    assert_attention_log_sum_exp(&attention_log_sum_exp);
    assert_attention_matches(&qkv, &out, qkv_dim);
    assert_output_amax(&out, &output_amax);
    let projected_input_transposed = decode_rows_transposed(
        &stream,
        &decoder,
        input_nvfp4.rowwise(),
        GPT2_CONTEXT_LEN,
        GPT2_N_EMBD,
    )?;
    assert_c_proj_residual_add(&residual, &residual_out, &projected_input_transposed);
    Ok(())
}
