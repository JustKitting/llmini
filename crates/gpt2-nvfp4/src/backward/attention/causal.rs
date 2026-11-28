use cuda_core::DriverError;
use rust_kernels_cuda::attention::CausalAttentionBackwardTcArgs;

use super::types::AttentionCoreBackwardArgs;
use crate::{
    AttentionDims, GPT2_ATTENTION_BACKWARD_TILE_BUDGET,
    partial_key_offset_enabled, selective_attention_enabled,
};

pub fn causal_attention_backward(
    args: AttentionCoreBackwardArgs<'_, '_, '_>,
) -> Result<Option<u32>, DriverError> {
    assert!(
        !args.use_full_attention || args.reuse_forward_probs,
        "the GPT-2 full-attention backward scratch requires saved forward probabilities"
    );
    let dims = AttentionDims::new(args.use_full_attention);
    let tc_args = CausalAttentionBackwardTcArgs {
        reuse_forward_probs: args.reuse_forward_probs,
        forward_probs_f16: args.saved.attention_probs,
        stream: args.stream,
        tc_module: args.tc_module,
        qkv: args.saved.qkv,
        attention_out: args.saved.attention_out,
        kda_v_new: args.saved.kda_v_new,
        kda_akk_inv: args.saved.kda_akk_inv,
        kda_w: args.saved.kda_w,
        kda_aqk: args.saved.kda_aqk,
        d_out: args.d_attention_out,
        qk_scale: args.qk_scale,
        log_sum_exp: args.saved.attention_log_sum_exp,
        softmax_d: args.scratch.softmax_d,
        qk_norm_max: args.scratch.qk_norm_max,
        d_qkv: args.d_qkv,
        d_qkv_chunk_amax: args.d_qkv_chunk_amax,
        d_qk_scale: args.d_qk_scale,
        accumulate_value_grad: args.accumulate_value_grad,
        scratch: args.scratch.tc,
        row_count: args.saved.row_count,
        seq_len: args.saved.seq_len,
        batch_size: args.saved.batch_size,
        embedding_dim: dims.embedding_dim,
        qkv_dim: dims.qkv_dim,
        head_count: dims.head_count,
        head_dim: dims.head_dim,
        attention_window: if args.use_full_attention {
            crate::config::full_attention_window(args.saved.seq_len)
        } else {
            args.saved.seq_len
        },
        partial_key_offset: args.use_full_attention && partial_key_offset_enabled(),
        selective_attention: args.use_full_attention && selective_attention_enabled(),
        qk_norm_offset: (args.block_index as u32) * 2 * dims.head_count,
        backward_mask_seed: args.backward_mask_seed,
        backward_tile_budget: if args.use_full_attention {
            GPT2_ATTENTION_BACKWARD_TILE_BUDGET
        } else {
            0.0
        },
    };
    if let Some(documents) = args.documents {
        if args.use_full_attention {
            args.module
                .causal_attention_backward_tc_documents(
                    tc_args, &documents.positions, crate::GPT2_FULL_ATTN_DENSE_DV,
                )
                .map(Some)
        } else {
            args.module.kda_attention_backward_tc_segmented(tc_args, &documents.kda_ranges).map(Some)
        }
    } else if args.use_full_attention {
        if crate::GPT2_FULL_ATTN_DENSE_DV {
            args.module
                .causal_attention_backward_tc_dense_value(tc_args)
                .map(Some)
        } else {
            args.module.causal_attention_backward_tc(tc_args).map(Some)
        }
    } else if crate::GPT2_KDA_FULL_STATE_BACKWARD {
        args.module.kda_attention_backward_tc(tc_args).map(Some)
    } else {
        args.module
            .kda_attention_backward_tc_detached_chunk_state(tc_args)
            .map(Some)
    }
}
