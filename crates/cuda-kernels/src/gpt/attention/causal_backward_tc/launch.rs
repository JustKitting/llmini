use cuda_core::DriverError;

use super::gather::TC_BACKWARD_THREADS_PER_BLOCK;
use super::kernels::KDA_NORM_REDUCE_THREADS_PER_BLOCK;
use super::launch_config::attention_config;
use super::launch_grads::{
    run_grad_matmuls, run_grad_matmuls_sparse, run_qk_grad_matmuls_sparse, run_v_grad_matmul,
};
use super::launch_scores::{run_ds_scores, run_ds_scores_sparse, run_pair_scores};
use super::matmul::AttentionTcMatmulContext;
use super::selective::{
    SELECTIVE_BACKWARD_KEYS_PER_BLOCK, SELECTIVE_BACKWARD_THREADS_PER_BLOCK,
    SELECTIVE_ROW_SUM_THREADS_PER_BLOCK, SELECTIVE_TILE_ACTIVATE_THREADS_PER_BLOCK,
};
use super::sparse_probs::SPARSE_PROB_THREADS_PER_BLOCK;
use super::types::CausalAttentionBackwardTcArgs;
use crate::attention::AttentionModule;
use crate::f16_tc_matmul::cta_tile::CTA_M;
use crate::launch::launch_config;
use crate::launch::{grid_x_config, linear_config};
use crate::position::DocumentPositions;

impl AttentionModule {
    pub fn causal_attention_backward_tc(
        &self,
        args: CausalAttentionBackwardTcArgs<'_, '_, '_>,
    ) -> Result<u32, DriverError> {
        self.causal_attention_backward_tc_impl(args, false, None)
    }

    pub fn causal_attention_backward_tc_dense_value(
        &self,
        args: CausalAttentionBackwardTcArgs<'_, '_, '_>,
    ) -> Result<u32, DriverError> {
        self.causal_attention_backward_tc_impl(args, true, None)
    }

    pub fn causal_attention_backward_tc_documents(
        &self,
        args: CausalAttentionBackwardTcArgs<'_, '_, '_>,
        documents: &DocumentPositions,
        dense_value_gradient: bool,
    ) -> Result<u32, DriverError> {
        self.causal_attention_backward_tc_impl(args, dense_value_gradient, Some(documents))
    }

    fn causal_attention_backward_tc_impl(
        &self,
        args: CausalAttentionBackwardTcArgs<'_, '_, '_>,
        dense_value_gradient: bool,
        documents: Option<&DocumentPositions>,
    ) -> Result<u32, DriverError> {
        let mut params = args.params();
        if let Some(documents) = documents {
            params.documents =
                documents.launch_layout(args.stream, args.batch_size, args.row_count, args.seq_len)?;
        }
        if args.reuse_forward_probs {
            let elements = args
                .forward_probs_f16
                .map_or(args.scratch.p_half.len(), |p| p.len());
            params.probability_band = crate::f16_tc_matmul::score_band::matrix_band(
                args.batch_size * args.head_count,
                args.seq_len,
                params.attention_window,
                elements,
            );
        }
        let CausalAttentionBackwardTcArgs {
            reuse_forward_probs,
            forward_probs_f16,
            stream,
            tc_module,
            qkv,
            attention_out,
            kda_v_new: _,
            kda_akk_inv: _,
            kda_w: _,
            kda_aqk: _,
            d_out,
            qk_scale,
            log_sum_exp,
            softmax_d,
            qk_norm_max,
            d_qkv,
            d_qkv_chunk_amax,
            d_qk_scale,
            accumulate_value_grad,
            scratch,
            row_count: _,
            seq_len,
            batch_size,
            embedding_dim: _,
            qkv_dim: _,
            head_count,
            head_dim,
            attention_window: _,
            partial_key_offset: _,
            selective_attention,
            qk_norm_offset,
            backward_mask_seed,
            backward_tile_budget,
        } = args;
        if selective_attention {
            assert!(
                reuse_forward_probs,
                "selective attention backward requires saved forward probabilities"
            );
            let required_tape_elements = params.row_count as usize * params.qkv_dim as usize
                + (params.batch_size * params.seq_len * params.attention_window) as usize;
            assert!(
                qkv.len() >= required_tape_elements,
                "selective attention requires QKV tape tail with the forward ReLU mask"
            );
        }
        let batch_head = batch_size * head_count;
        let packed_selective_scores = batch_size * seq_len * params.attention_window;
        let tc_ctx = AttentionTcMatmulContext {
            stream,
            tc_module,
            batch_head,
            seq_len,
            head_dim,
            attention_window: params.attention_window,
        };
        let mut scratch = scratch;
        let linear = |n| linear_config(n, TC_BACKWARD_THREADS_PER_BLOCK);
        let kernels = &self.causal_attention_backward_tc.base;

        kernels.softmax_d_f16_kernel(
            stream,
            attention_config(seq_len, head_count, batch_size),
            attention_out,
            d_out,
            softmax_d,
            params,
        )?;
        if head_dim == 64 {
            kernels.gather_qkv_dout_norms_kernel(
                stream,
                linear(batch_head * seq_len * head_dim),
                qkv,
                d_out,
                qk_scale.bytes,
                qk_scale.scales,
                qk_scale.global_scale,
                scratch.q,
                scratch.k,
                scratch.v,
                scratch.d_out,
                scratch.q_f32,
                scratch.k_f32,
                params,
            )?;
            self.causal_attention_backward_tc
                .kda_elementwise
                .reduce_kda_qk_norm_max_kernel(
                    stream,
                    grid_x_config(head_count, KDA_NORM_REDUCE_THREADS_PER_BLOCK),
                    &*scratch.q_f32,
                    &*scratch.k_f32,
                    qk_norm_max,
                    qk_norm_offset,
                    params.row_count,
                    head_count,
                )?;
        } else {
            kernels.gather_qkv_dout_kernel(
                stream,
                linear(batch_head * seq_len * head_dim),
                qkv,
                d_out,
                scratch.q,
                scratch.k,
                scratch.v,
                scratch.d_out,
                params,
            )?;
        }
        if reuse_forward_probs {
            let probs_half = forward_probs_f16.unwrap_or(&*scratch.p_half);
            let mut score_storage;
            let ds_half = if scratch.reuse_score_storage {
                // Only the saved probabilities are read in this branch.
                // Forward scores are dead and the same stream orders all uses.
                score_storage = unsafe {
                    crate::kda_launch::BorrowedHalfScratch::new(
                        &*scratch.scores,
                        scratch.scores.len(),
                    )
                };
                &mut *score_storage
            } else {
                &mut *scratch.ds_half
            };
            if backward_tile_budget > 0.0 {
                let tiles = seq_len.div_ceil(CTA_M);
                kernels.sparsify_attention_probs_f16_kernel(
                    stream,
                    launch_config((tiles, tiles, batch_head), SPARSE_PROB_THREADS_PER_BLOCK),
                    probs_half,
                    &mut *scratch.p,
                    backward_mask_seed,
                    backward_tile_budget,
                    params,
                )?;
                run_ds_scores_sparse(
                    &tc_ctx,
                    &*scratch.d_out,
                    &*scratch.v,
                    probs_half,
                    softmax_d,
                    &*scratch.p,
                    ds_half,
                )?;
                if selective_attention {
                    assert!(
                        scratch.ds.len() >= packed_selective_scores as usize,
                        "selective attention requires one packed f32 row sum per visible score"
                    );
                    // Selective attention reuses the map for Q/K below.
                    // Finish dV before that map is changed.
                    run_v_grad_matmul(
                        &tc_ctx,
                        probs_half,
                        &*scratch.d_out,
                        (!dense_value_gradient).then_some(&*scratch.p),
                        &mut *scratch.d_v,
                    )?;
                    kernels.selective_attention_row_sums_sparse_kernel(
                        stream,
                        linear_config(packed_selective_scores, SELECTIVE_ROW_SUM_THREADS_PER_BLOCK),
                        &*ds_half,
                        &*scratch.p,
                        &mut *scratch.ds,
                        params,
                    )?;
                    kernels.selective_attention_backward_sparse_kernel(
                        stream,
                        grid_x_config(
                            batch_size * seq_len.div_ceil(SELECTIVE_BACKWARD_KEYS_PER_BLOCK),
                            SELECTIVE_BACKWARD_THREADS_PER_BLOCK,
                        ),
                        qkv,
                        &*scratch.p,
                        &*scratch.ds,
                        ds_half,
                        params,
                    )?;
                    let tiles = seq_len.div_ceil(CTA_M);
                    kernels.activate_selective_head_tiles_kernel(
                        stream,
                        linear_config(
                            batch_size * tiles * tiles,
                            SELECTIVE_TILE_ACTIVATE_THREADS_PER_BLOCK,
                        ),
                        &mut *scratch.p,
                        params,
                    )?;
                    run_qk_grad_matmuls_sparse(
                        &tc_ctx,
                        &*ds_half,
                        &*scratch.q,
                        &*scratch.k,
                        &*scratch.p,
                        &mut *scratch.d_q,
                        &mut *scratch.d_k,
                    )?;
                } else {
                    run_grad_matmuls_sparse(
                        &tc_ctx,
                        &*ds_half,
                        &*scratch.q,
                        &*scratch.k,
                        &*scratch.d_out,
                        probs_half,
                        &*scratch.p,
                        &mut *scratch.d_q,
                        &mut *scratch.d_k,
                        &mut *scratch.d_v,
                        dense_value_gradient,
                    )?;
                }
            } else {
                run_ds_scores(
                    &tc_ctx,
                    &*scratch.d_out,
                    &*scratch.v,
                    probs_half,
                    softmax_d,
                    ds_half,
                )?;
                if selective_attention {
                    assert!(
                        scratch.ds.len() >= packed_selective_scores as usize,
                        "selective attention requires one packed f32 row sum per visible score"
                    );
                    kernels.selective_attention_row_sums_dense_kernel(
                        stream,
                        linear_config(packed_selective_scores, SELECTIVE_ROW_SUM_THREADS_PER_BLOCK),
                        &*ds_half,
                        &mut *scratch.ds,
                        params,
                    )?;
                    kernels.selective_attention_backward_dense_kernel(
                        stream,
                        grid_x_config(
                            batch_size * seq_len.div_ceil(SELECTIVE_BACKWARD_KEYS_PER_BLOCK),
                            SELECTIVE_BACKWARD_THREADS_PER_BLOCK,
                        ),
                        qkv,
                        &*scratch.ds,
                        ds_half,
                        params,
                    )?;
                }
                run_grad_matmuls(
                    &tc_ctx,
                    ds_half,
                    scratch.q,
                    scratch.k,
                    scratch.d_out,
                    probs_half,
                    scratch.d_q,
                    scratch.d_k,
                    scratch.d_v,
                )?;
            }
        } else {
            assert!(
                !scratch.reuse_score_storage,
                "recomputed probabilities need independent score and derivative buffers"
            );
            run_pair_scores(&tc_ctx, &mut scratch)?;
            kernels.attention_prob_ds_f16_kernel(
                stream,
                linear(batch_head * seq_len * seq_len),
                scratch.scores,
                scratch.dot,
                log_sum_exp,
                softmax_d,
                scratch.p_half,
                scratch.ds_half,
                params,
            )?;
            run_grad_matmuls(
                &tc_ctx,
                scratch.ds_half,
                scratch.q,
                scratch.k,
                scratch.d_out,
                scratch.p_half,
                scratch.d_q,
                scratch.d_k,
                scratch.d_v,
            )?;
        }
        assert_eq!(
            params.embedding_dim,
            params.head_count * params.head_dim,
            "full-attention embedding must equal head_count * head_dim"
        );
        assert!(
            params.qkv_dim == 3 * params.embedding_dim
                || params.qkv_dim >= 3 * params.embedding_dim + params.head_count,
            "full-attention output must contain contiguous Q, K, V, optional head-gate, and padding sections"
        );
        let chunk_count = 3 * params.row_count;
        assert!(d_qkv_chunk_amax.len() >= chunk_count as usize);
        if head_dim == 64 {
            kernels.scatter_qknorm_dqkv_amax_kernel(
                stream,
                grid_x_config(chunk_count, TC_BACKWARD_THREADS_PER_BLOCK),
                qkv,
                &*scratch.q_f32,
                &*scratch.k_f32,
                scratch.d_q,
                scratch.d_k,
                scratch.d_v,
                qk_scale.bytes,
                qk_scale.scales,
                qk_scale.global_scale,
                d_qkv,
                &mut *scratch.g_f32,
                d_qkv_chunk_amax,
                u32::from(accumulate_value_grad),
                params,
            )?;
            kernels.reduce_qk_scale_grad_kernel(
                stream,
                grid_x_config(1, TC_BACKWARD_THREADS_PER_BLOCK),
                &*scratch.g_f32,
                d_qk_scale,
                params.row_count,
            )?;
        } else {
            kernels.scatter_dqkv_amax_kernel(
                stream,
                grid_x_config(chunk_count, TC_BACKWARD_THREADS_PER_BLOCK),
                scratch.d_q,
                scratch.d_k,
                scratch.d_v,
                d_qkv,
                d_qkv_chunk_amax,
                u32::from(accumulate_value_grad),
                params,
            )?;
            kernels.reduce_qk_scale_grad_kernel(
                stream,
                grid_x_config(1, TC_BACKWARD_THREADS_PER_BLOCK),
                &*scratch.g_f32,
                d_qk_scale,
                0,
            )?;
        }
        Ok(chunk_count)
    }
}
