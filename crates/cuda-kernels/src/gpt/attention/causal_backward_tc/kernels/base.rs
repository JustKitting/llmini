use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

use super::super::gather::{gather_body, gather_norms_body};
use super::super::probs::{ds_from_probs_f16_body, prob_ds_body, prob_ds_f16_body};
use super::super::scatter::{scatter_amax_body, scatter_body, scatter_qknorm_amax_body};
use super::super::selective::{
    SELECTIVE_BACKWARD_TILE_ELEMENTS, activate_selective_head_tiles_body,
    selective_attention_backward_dense_body, selective_attention_backward_sparse_body,
    selective_attention_row_sums_dense_body, selective_attention_row_sums_sparse_body,
};
use super::super::softmax_d::{CENTER_WARPS, centered_ds_body, softmax_d_f16_body};
use super::super::sparse_probs::sparsify_attention_probs_f16_body;
use crate::attention::CausalAttentionParams;
use crate::block_reduce::block_max_store_f32;
use crate::warp_reduce::thread_lane_warp;

#[cuda_module]
pub(super) mod module {
    use super::*;

    #[kernel]
    pub fn softmax_d_f16_kernel(
        out: &[u16],
        d_out: &[f32],
        softmax_d: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        static mut REDUCE: SharedArray<f32, 2> = SharedArray::UNINIT;
        softmax_d_f16_body(out, d_out, softmax_d, params, unsafe { &mut REDUCE });
    }

    #[kernel]
    pub fn centered_attention_ds_with_stable_mask_kernel(
        probs: &[u16],
        dot: &[f32],
        log_sum_exp: &[f32],
        tile_scales: &[f32],
        ds: DisjointSlice<u16>,
        sampled: u32,
        params: CausalAttentionParams,
    ) {
        static mut REDUCE: SharedArray<f32, CENTER_WARPS> = SharedArray::UNINIT;
        centered_ds_body(
            probs,
            dot,
            log_sum_exp,
            tile_scales,
            ds,
            sampled,
            params,
            unsafe { &mut REDUCE },
        );
    }

    #[kernel]
    pub fn gather_qkv_dout_kernel(
        qkv: &[u16],
        d_out_src: &[f32],
        q: DisjointSlice<u16>,
        k: DisjointSlice<u16>,
        v: DisjointSlice<u16>,
        d_out: DisjointSlice<u16>,
        params: CausalAttentionParams,
    ) {
        gather_body(qkv, d_out_src, q, k, v, d_out, params);
    }

    #[kernel]
    pub fn gather_qkv_dout_norms_kernel(
        qkv: &[u16],
        d_out_src: &[f32],
        qk_scale_bytes: &[u8],
        qk_scale_scales: &[u8],
        qk_scale_global_scale: &[f32],
        q: DisjointSlice<u16>,
        k: DisjointSlice<u16>,
        v: DisjointSlice<u16>,
        d_out: DisjointSlice<u16>,
        q_norms: DisjointSlice<f32>,
        k_norms: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        static mut Q_WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut K_WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut PREVIOUS_K_WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        gather_norms_body(
            qkv,
            d_out_src,
            qk_scale_bytes,
            qk_scale_scales,
            qk_scale_global_scale,
            q,
            k,
            v,
            d_out,
            q_norms,
            k_norms,
            params,
            unsafe { &mut Q_WARP_SUMS },
            unsafe { &mut K_WARP_SUMS },
            unsafe { &mut PREVIOUS_K_WARP_SUMS },
        );
    }

    #[kernel]
    pub fn attention_prob_ds_kernel(
        scores: &[f32],
        dot: &[f32],
        log_sum_exp: &[f32],
        softmax_d: &[f32],
        p: DisjointSlice<f32>,
        ds: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        prob_ds_body(scores, dot, log_sum_exp, softmax_d, p, ds, params);
    }

    #[kernel]
    pub fn attention_prob_ds_f16_kernel(
        scores: &[f32],
        dot: &[f32],
        log_sum_exp: &[f32],
        softmax_d: &[f32],
        p: DisjointSlice<u16>,
        ds: DisjointSlice<u16>,
        params: CausalAttentionParams,
    ) {
        prob_ds_f16_body(scores, dot, log_sum_exp, softmax_d, p, ds, params);
    }

    #[kernel]
    pub fn attention_ds_from_probs_f16_kernel(
        p: &[u16],
        dot: &[f32],
        softmax_d: &[f32],
        ds: DisjointSlice<u16>,
        params: CausalAttentionParams,
    ) {
        ds_from_probs_f16_body(p, dot, softmax_d, ds, params);
    }

    #[kernel]
    pub fn selective_attention_backward_dense_kernel(
        selection_mask_tape: &[u16],
        row_sums: &[f32],
        ds: DisjointSlice<u16>,
        params: CausalAttentionParams,
    ) {
        static mut DIRECT_TILE: SharedArray<f32, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        static mut ROW_SUM_TILE: SharedArray<f32, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        static mut SELECTION_TILE: SharedArray<u16, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        selective_attention_backward_dense_body(
            selection_mask_tape,
            row_sums,
            ds,
            params,
            unsafe { &mut DIRECT_TILE },
            unsafe { &mut ROW_SUM_TILE },
            unsafe { &mut SELECTION_TILE },
        );
    }

    #[kernel]
    pub fn selective_attention_backward_sparse_kernel(
        selection_mask_tape: &[u16],
        tile_scales: &[f32],
        row_sums: &[f32],
        ds: DisjointSlice<u16>,
        params: CausalAttentionParams,
    ) {
        static mut DIRECT_TILE: SharedArray<f32, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        static mut ROW_SUM_TILE: SharedArray<f32, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        static mut SELECTION_TILE: SharedArray<u16, SELECTIVE_BACKWARD_TILE_ELEMENTS> =
            SharedArray::UNINIT;
        selective_attention_backward_sparse_body(
            selection_mask_tape,
            tile_scales,
            row_sums,
            ds,
            params,
            unsafe { &mut DIRECT_TILE },
            unsafe { &mut ROW_SUM_TILE },
            unsafe { &mut SELECTION_TILE },
        );
    }

    #[kernel]
    pub fn selective_attention_row_sums_dense_kernel(
        ds: &[u16],
        row_sums: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        selective_attention_row_sums_dense_body(ds, row_sums, params);
    }

    #[kernel]
    pub fn selective_attention_row_sums_sparse_kernel(
        ds: &[u16],
        tile_scales: &[f32],
        row_sums: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        selective_attention_row_sums_sparse_body(ds, tile_scales, row_sums, params);
    }

    #[kernel]
    pub fn activate_selective_head_tiles_kernel(
        tile_scales: DisjointSlice<f32>,
        params: CausalAttentionParams,
    ) {
        activate_selective_head_tiles_body(tile_scales, params);
    }

    #[kernel]
    pub fn sparsify_attention_probs_f16_kernel(
        probs: &[u16],
        tile_scales: DisjointSlice<f32>,
        seed: u32,
        tile_budget: f32,
        params: CausalAttentionParams,
    ) {
        static mut REDUCE: SharedArray<f32, 8> = SharedArray::UNINIT;
        sparsify_attention_probs_f16_body(probs, tile_scales, seed, tile_budget, params, unsafe {
            &mut REDUCE
        });
    }

    #[kernel]
    pub fn scatter_dqkv_kernel(
        d_q: &[f32],
        d_k: &[f32],
        d_v: &[f32],
        d_qkv: DisjointSlice<f32>,
        accumulate_value_grad: u32,
        params: CausalAttentionParams,
    ) {
        scatter_body(d_q, d_k, d_v, d_qkv, accumulate_value_grad, params);
    }

    #[kernel]
    pub fn scatter_dqkv_amax_kernel(
        d_q: &[f32],
        d_k: &[f32],
        d_v: &[f32],
        d_qkv: DisjointSlice<f32>,
        mut d_qkv_chunk_amax: DisjointSlice<f32>,
        accumulate_value_grad: u32,
        params: CausalAttentionParams,
    ) {
        static mut SCATTER_AMAX: SharedArray<f32, 8> = SharedArray::UNINIT;

        let local_amax = scatter_amax_body(d_q, d_k, d_v, d_qkv, accumulate_value_grad, params);
        let (_, lane, warp_in_block) = thread_lane_warp();
        block_max_store_f32!(
            SCATTER_AMAX,
            d_qkv_chunk_amax[thread::blockIdx_x()],
            local_amax,
            lane,
            warp_in_block
        );
    }

    #[kernel]
    pub fn scatter_qknorm_dqkv_amax_kernel(
        qkv: &[u16],
        q_norms: &[f32],
        k_norms: &[f32],
        d_q: &[f32],
        d_k: &[f32],
        d_v: &[f32],
        qk_scale_bytes: &[u8],
        qk_scale_scales: &[u8],
        qk_scale_global_scale: &[f32],
        d_qkv: DisjointSlice<f32>,
        qk_scale_rows: DisjointSlice<f32>,
        mut d_qkv_chunk_amax: DisjointSlice<f32>,
        accumulate_value_grad: u32,
        params: CausalAttentionParams,
    ) {
        static mut QK_DOT_WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SCALE_GRAD_WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SCATTER_AMAX: SharedArray<f32, 8> = SharedArray::UNINIT;

        let local_amax = scatter_qknorm_amax_body(
            qkv,
            q_norms,
            k_norms,
            d_q,
            d_k,
            d_v,
            qk_scale_bytes,
            qk_scale_scales,
            qk_scale_global_scale,
            d_qkv,
            qk_scale_rows,
            accumulate_value_grad,
            params,
            unsafe { &mut QK_DOT_WARP_SUMS },
            unsafe { &mut SCALE_GRAD_WARP_SUMS },
        );
        let (_, lane, warp_in_block) = thread_lane_warp();
        block_max_store_f32!(
            SCATTER_AMAX,
            d_qkv_chunk_amax[thread::blockIdx_x()],
            local_amax,
            lane,
            warp_in_block
        );
    }

    #[kernel]
    pub fn reduce_qk_scale_grad_kernel(
        qk_scale_rows: &[f32],
        mut d_qk_scale: DisjointSlice<f32>,
        row_count: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x();
        let (_, lane, warp_in_block) = thread_lane_warp();
        let mut row = tid;
        let mut local = 0.0;
        while row < row_count {
            local += qk_scale_rows[row as usize];
            row += thread::blockDim_x();
        }
        let total = crate::block_reduce::block_sum_shared_f32(
            unsafe { &mut WARP_SUMS },
            local,
            lane,
            warp_in_block,
        );
        if tid < d_qk_scale.len() as u32 {
            unsafe {
                *d_qk_scale.get_unchecked_mut(tid as usize) = if tid == 0 { total } else { 0.0 };
            }
        }
    }
}

pub(super) use module::{LoadedModule, from_module};
