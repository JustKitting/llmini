use cuda_core::DriverError;
use rust_kernels_cuda::attention::{
    ApplyRopeArgs, AttentionOutputGate, CaptureValueResidualArgs, CausalAttentionTcArgs,
    ExclusiveSelfAttentionForwardArgs, HeadwiseAttentionGateForwardArgs, MixValueResidualArgs,
};

use super::tensors::AttentionForwardArgs;
use crate::types::HiddenStateDevice;
use crate::{
    AttentionDims, attention_headwise_gate_offset,
    partial_key_offset_enabled, selective_attention_enabled, stable_mask_gamma,
    uses_exclusive_self_attention,
};

pub(super) fn forward<'a, 'scratch>(
    args: AttentionForwardArgs<'a, 'scratch>,
) -> Result<HiddenStateDevice<'a>, DriverError> {
    forward_impl(args, true)
}

pub(super) fn forward_impl<'a, 'scratch>(
    args: AttentionForwardArgs<'a, 'scratch>,
    add_residual: bool,
) -> Result<HiddenStateDevice<'a>, DriverError> {
    #[cfg(feature = "kda-backward-inspection")]
    let _inspection = rust_kernels_cuda::attention::kda_inspection::forward_block(args.block_index as u32);
    let mut input_nvfp4 = args.input_nvfp4;
    let mut tape = args.tape;
    let dims = AttentionDims::new(args.use_full_attention);
    let hidden = args.hidden;

    if !args.input_prequantized {
        if let Some(tape) = tape.as_mut() {
            tape.qkv_input_nvfp4.swap_storage(&mut input_nvfp4);
        }
        input_nvfp4.quantize_hidden_precomputed(args.quant_module, &hidden, dims.embedding_dim)?;
    }
    if let Some(tape) = tape.as_mut() {
        tape.qkv_input_nvfp4.swap_storage(&mut input_nvfp4);
    }
    let input = match tape.as_ref() {
        Some(tape) => tape.qkv_input_nvfp4.saved(),
        None => input_nvfp4.device(),
    };

    super::project_attention_qkv(
        hidden.stream,
        args.tma_module,
        args.tma_pad,
        args.tma_descriptors,
        args.tma_weight_bytes_padded,
        input,
        args.projections,
        args.qkv,
        hidden.row_count,
        dims,
    )?;

    if args.block_index == 0 {
        args.module
            .capture_value_residual(CaptureValueResidualArgs {
                stream: hidden.stream,
                qkv: &*args.qkv,
                first_value: args.value_residual,
                row_count: hidden.row_count,
                embedding_dim: dims.embedding_dim,
                qkv_dim: dims.qkv_dim,
            })?;
    } else if crate::uses_value_residual(args.block_index) {
        args.module.mix_value_residual(MixValueResidualArgs {
            stream: hidden.stream,
            qkv: args.qkv,
            first_value: &*args.value_residual,
            row_count: hidden.row_count,
            embedding_dim: dims.embedding_dim,
            qkv_dim: dims.qkv_dim,
        })?;
    }

    if let Some(observer) = args.value_projection_observer {
        observer.observe(
            args.block_index,
            hidden.stream,
            args.qkv,
            hidden.row_count as usize,
            dims.embedding_dim as usize,
            dims.qkv_dim as usize,
            false,
        )?;
    }
    if crate::GPT2_VALUE_RMS {
        args.value_rms.forward(
            hidden.stream,
            args.qkv,
            hidden.row_count,
            dims.embedding_dim,
            dims.qkv_dim,
            !args.use_full_attention,
        )?;
    }

    if args.use_full_attention {
        let rope = ApplyRopeArgs {
            stream: hidden.stream,
            qkv: args.qkv,
            qkv_f16: tape.as_mut().map(|tape| &mut *tape.qkv_f16),
            row_count: hidden.row_count,
            seq_len: hidden.seq_len,
            batch_size: hidden.batch_size,
            embedding_dim: dims.embedding_dim,
            qkv_dim: dims.qkv_dim,
            head_count: dims.head_count,
            head_dim: dims.head_dim,
        };
        if let Some(documents) = args.documents {
            args.module.apply_rope_documents(rope, &documents.positions)?;
        } else {
            args.module.apply_rope(rope)?;
        }
    }

    let (qkv_f16, attention_out_f16, attention_probs_f16, kda_v_new, kda_akk_inv, kda_w, kda_aqk) =
        match tape.as_mut() {
            Some(tape) if args.use_full_attention => (
                Some(&mut *tape.qkv_f16),
                Some(&mut *tape.attention_out_f16),
                tape.attention_probs_f16
                    .as_mut()
                    .map(|buffer| &mut **buffer),
                None,
                None,
                None,
                None,
            ),
            Some(tape) => (
                Some(&mut *tape.qkv_f16),
                Some(&mut *tape.attention_out_f16),
                None,
                tape.kda_v_new.as_mut().map(|buffer| &mut **buffer),
                tape.kda_akk_inv.as_mut().map(|buffer| &mut **buffer),
                tape.kda_w.as_mut().map(|buffer| &mut **buffer),
                tape.kda_aqk.as_mut().map(|buffer| &mut **buffer),
            ),
            None => (None, None, None, None, None, None, None),
        };

    let attention_args = CausalAttentionTcArgs {
        stream: hidden.stream,
        tc_module: args.tc_module,
        qkv: &*args.qkv,
        qk_scale: args.projections.qk_scale,
        out: &mut *hidden.normalized,
        qkv_f16,
        attention_out_f16,
        forward_probs_f16: attention_probs_f16,
        kda_v_new,
        kda_akk_inv,
        kda_w,
        kda_aqk,
        log_sum_exp: args.attention_log_sum_exp,
        scratch: args.tc_scratch,
        row_count: hidden.row_count,
        seq_len: hidden.seq_len,
        batch_size: hidden.batch_size,
        embedding_dim: dims.embedding_dim,
        qkv_dim: dims.qkv_dim,
        head_count: dims.head_count,
        head_dim: dims.head_dim,
        attention_window: if args.use_full_attention {
            crate::config::full_attention_window(hidden.seq_len)
        } else {
            hidden.seq_len
        },
        partial_key_offset: args.use_full_attention && partial_key_offset_enabled(),
        selective_attention: args.use_full_attention && selective_attention_enabled(),
        stable_mask_gamma: if args.use_full_attention {
            stable_mask_gamma()
        } else {
            0.0
        },
    };
    if let Some(documents) = args.documents {
        if args.use_full_attention {
            args.module.causal_attention_tc_documents(attention_args, &documents.positions)?;
        } else {
            args.module.kda_attention_tc_segmented(attention_args, &documents.kda_ranges)?;
        }
    } else if args.use_full_attention {
        args.module.causal_attention_tc(attention_args)?;
    } else {
        args.module.kda_attention_tc(attention_args)?;
    }

    let gate = crate::config::attention_output_gate(args.use_full_attention);
    if uses_exclusive_self_attention(args.use_full_attention) {
        let (qkv_f16, raw_out_f16) = match tape.as_mut() {
            Some(tape) if args.use_full_attention => {
                (Some(&mut *tape.qkv_f16), Some(&mut *tape.attention_out_f16))
            }
            Some(tape) => (
                Some(&mut *tape.qkv_f16),
                Some(
                    &mut **tape
                        .headwise_gate_input_f16
                        .as_mut()
                        .expect("KDA XSA requires a raw-output tape"),
                ),
            ),
            None => (None, None),
        };
        args.module
            .exclusive_self_attention_forward(ExclusiveSelfAttentionForwardArgs {
                stream: hidden.stream,
                qkv: &*args.qkv,
                out: &mut *hidden.normalized,
                xsa_alphas: args.projections.xsa_alphas,
                qkv_f16,
                raw_out_f16,
                row_count: hidden.row_count,
                embedding_dim: dims.embedding_dim,
                qkv_dim: dims.qkv_dim,
                head_count: dims.head_count,
                head_dim: dims.head_dim,
                value_offset: 2 * dims.embedding_dim,
                gate_offset: attention_headwise_gate_offset(args.use_full_attention) as u32,
                alpha_offset: args.projections.xsa_alpha_offset,
                gate,
                kda_value_activation: !args.use_full_attention && !crate::GPT2_VALUE_RMS,
            })?;
    } else if gate != AttentionOutputGate::Disabled {
        let (qkv_f16, raw_out_f16) = match tape.as_mut() {
            Some(tape) if args.use_full_attention => {
                (Some(&mut *tape.qkv_f16), Some(&mut *tape.attention_out_f16))
            }
            Some(tape) => (
                Some(&mut *tape.qkv_f16),
                Some(
                    &mut **tape
                        .headwise_gate_input_f16
                        .as_mut()
                        .expect("KDA headwise gate requires a raw-output tape"),
                ),
            ),
            None => (None, None),
        };
        args.module
            .headwise_attention_gate_forward(HeadwiseAttentionGateForwardArgs {
                stream: hidden.stream,
                qkv: &*args.qkv,
                out: &mut *hidden.normalized,
                qkv_f16,
                raw_out_f16,
                row_count: hidden.row_count,
                embedding_dim: dims.embedding_dim,
                qkv_dim: dims.qkv_dim,
                head_count: dims.head_count,
                head_dim: dims.head_dim,
                gate_offset: attention_headwise_gate_offset(args.use_full_attention) as u32,
                gate,
            })?;
    }

    if let Some(tape) = tape.as_mut() {
        tape.c_proj_input_nvfp4.swap_storage(&mut input_nvfp4);
    }
    input_nvfp4.quantize_row_amax(
        args.quant_module,
        hidden.stream,
        &*hidden.normalized,
        &mut *hidden.normalized_amax,
        hidden.row_count,
        dims.embedding_dim,
    )?;

    if let Some(tape) = tape.as_mut() {
        tape.c_proj_input_nvfp4.swap_storage(&mut input_nvfp4);
    }
    let input = match tape.as_ref() {
        Some(tape) => tape.c_proj_input_nvfp4.saved(),
        None => input_nvfp4.device(),
    };

    args.tma_module.prepare_tma_nvfp4_csf_weight_into(
        hidden.stream,
        input.bytes,
        input.scales,
        args.projections.c_proj_weight_device.bytes,
        args.projections.c_proj_weight_device.scales,
        hidden.row_count,
        dims.embedding_dim,
        dims.embedding_dim,
        args.tma_descriptors,
    )?;
    args.tma_module.gemm_tma_nvfp4_rowwise_a_scale_projection(
        hidden.stream,
        args.tma_descriptors,
        &mut *hidden.residual,
        args.projections.c_proj_bias,
        hidden.row_count,
        dims.embedding_dim,
        dims.embedding_dim,
        input.global_scales,
        args.projections.c_proj_weight_device.global_scale,
        None,
        add_residual,
    )?;

    Ok(hidden)
}
