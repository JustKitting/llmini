use cuda_core::DeviceBuffer;
use gpt2_nvfp4::{
    AttentionDims, AttentionForwardArgs, AttentionWeights, GPT2_N_EMBD, GPT2_N_HEAD,
    HiddenStateDevice, HiddenVectorShape, Nvfp4Shape, QkScaleShape, QkvVectorShape, QkvWeightShape,
    ResidualWeightShape, RowwiseNvfp4Buffers, XsaAlphaShape,
};
use rust_kernels_cuda::attention::AttentionModule;
use rust_kernels_cuda::f16_tc_matmul::F16TcMatmulModule;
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
use common::upload::{
    TestResult, attention_projection_tensors, upload_nvfp4_bytes, upload_zero_nvfp4,
};
use data::{c_proj_identity_weight_bytes, hidden_input, qkv_identity_weight_bytes, residual_input};

#[ignore = "requires generated sm_120a PTX"]
#[test]
fn attention_forward_quantizes_projects_and_applies_causal_attention() -> TestResult {
    const SEQUENCE: usize = 128;
    const VALUES: usize = SEQUENCE * GPT2_N_EMBD;
    let (_, stream, module) = cuda_test_context()?;
    let attention_module = AttentionModule::from_module(module.clone())?;
    let tc_module = F16TcMatmulModule::from_module(module.clone())?;
    let quant_module = Nvfp4QuantModule::from_module(module.clone())?;
    let value_rms = ValueRmsModule::from_module(module.clone())?;
    let tma = Nvfp4GemmModule::from_module(module.clone())?;
    let pad = TmaMatrixPadModule::from_module(module)?;
    let dims = AttentionDims::new(true);
    let (hidden, amax) = hidden_input(SEQUENCE);
    let residual = residual_input(SEQUENCE);
    let qkv_weight = upload_nvfp4_bytes::<QkvWeightShape>(&stream, qkv_identity_weight_bytes())?;
    let qkv_bias = upload_zero_nvfp4::<QkvVectorShape>(&stream)?;
    let qk_scale = upload_nvfp4_bytes::<QkScaleShape>(&stream, vec![0x22; QkScaleShape::BYTE_LEN])?;
    let xsa_alphas = upload_zero_nvfp4::<XsaAlphaShape>(&stream)?;
    let c_proj_weight =
        upload_nvfp4_bytes::<ResidualWeightShape>(&stream, c_proj_identity_weight_bytes())?;
    let c_proj_bias = upload_zero_nvfp4::<HiddenVectorShape>(&stream)?;

    let mut projections =
        attention_projection_tensors(&qkv_weight, &qkv_bias, &c_proj_weight, &c_proj_bias);
    projections.qk_scale = qk_scale.device();
    projections.xsa_alphas = xsa_alphas.device();
    let run = |add_residual| -> TestResult<_> {
        let mut residual_dev = DeviceBuffer::from_host(&stream, &residual)?;
        let mut hidden_dev = DeviceBuffer::from_host(&stream, &hidden)?;
        let mut amax_dev = DeviceBuffer::from_host(&stream, &amax)?;
        let mut mean_dev = DeviceBuffer::zeroed(&stream, SEQUENCE)?;
        let mut inv_std_dev = DeviceBuffer::zeroed(&stream, SEQUENCE)?;
        let mut input_nvfp4 = RowwiseNvfp4Buffers::new(&stream, VALUES, SEQUENCE)?;
        let mut qkv_dev = DeviceBuffer::zeroed(&stream, SEQUENCE * dims.qkv_dim as usize)?;
        let mut value_residual = DeviceBuffer::zeroed(&stream, VALUES)?;
        let mut lse = DeviceBuffer::zeroed(&stream, SEQUENCE * GPT2_N_HEAD)?;
        let mut tc_scratch =
            CausalAttentionTcScratchBuffers::new(&stream, VALUES, 1, GPT2_N_HEAD, SEQUENCE)?;
        let mut descriptors = TmaNvfp4DeviceScaleDescriptors::new(&stream)?;
        let mut padded_weight = DeviceBuffer::zeroed(
            &stream,
            sm120_scale_padded_mn_extent(dims.qkv_dim as usize) * GPT2_N_EMBD / 2,
        )?;
        let args = AttentionForwardArgs {
            documents: None,
            value_rms: &value_rms,
            value_projection_observer: None,
            block_index: 0,
            use_full_attention: true,
            module: &attention_module,
            tc_module: &tc_module,
            quant_module: &quant_module,
            tma_module: &tma,
            tma_pad: &pad,
            tma_descriptors: &mut descriptors,
            tma_weight_bytes_padded: &mut padded_weight,
            input_nvfp4: input_nvfp4.scratch(),
            tc_scratch: tc_scratch.args(),
            projections,
            qkv: &mut qkv_dev,
            value_residual: &mut value_residual,
            attention_log_sum_exp: &mut lse,
            input_prequantized: false,
            hidden: HiddenStateDevice {
                stream: &stream,
                batch_size: 1,
                seq_len: SEQUENCE as u32,
                row_count: SEQUENCE as u32,
                residual: &mut residual_dev,
                normalized: &mut hidden_dev,
                normalized_amax: &mut amax_dev,
                mean: &mut mean_dev,
                inv_std: &mut inv_std_dev,
            },
            tape: None,
        };
        if add_residual {
            AttentionWeights::forward(args)?;
        } else {
            AttentionWeights::forward_branch(args)?;
        }
        Ok((
            qkv_dev.to_host_vec(&stream)?,
            hidden_dev.to_host_vec(&stream)?,
            lse.to_host_vec(&stream)?,
            amax_dev.to_host_vec(&stream)?,
            residual_dev.to_host_vec(&stream)?,
        ))
    };
    let (qkv, out, attention_log_sum_exp, output_amax, residual_out) = run(true)?;
    let (_, branch_out, _, _, projected) = run(false)?;
    assert_eq!(out, branch_out);
    assert_qkv_nonzero(&qkv);
    assert_attention_log_sum_exp(&attention_log_sum_exp);
    assert_attention_matches(&qkv, &out, SEQUENCE, dims.qkv_dim as usize);
    assert_output_amax(&out, &output_amax);
    assert_c_proj_residual_add(&residual, &projected, &residual_out);
    Ok(())
}
