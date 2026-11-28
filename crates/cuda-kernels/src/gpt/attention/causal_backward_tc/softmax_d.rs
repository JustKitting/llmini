use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::attention::CausalAttentionParams;
use crate::attention::causal_tc::stable_mask_mass;
use crate::attention::layout::{hidden_index, row_index};
use crate::block_reduce::block_sum_shared_f32;
use crate::f16_tc_matmul::convert::{cvt_f32_f16, cvt_rn_f16_f32};
use crate::f16_tc_matmul::cta_tile::{CTA_M, CTA_N};
use crate::warp_reduce::warp_sum_f32;

pub(super) const CENTER_WARPS: usize = 4;
pub(super) const CENTER_THREADS: u32 = 32 * CENTER_WARPS as u32;

/// Center with the represented probabilities and dP that produce dS.
/// Include the zero-value StableMask entries before applying tile weights.
pub(super) fn centered_ds_body(
    probs: &[u16],
    dot: &[f32],
    log_sum_exp: &[f32],
    tile_scales: &[f32],
    mut ds: DisjointSlice<u16>,
    sampled: u32,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, CENTER_WARPS>,
) {
    let query = thread::blockIdx_x();
    let head = thread::blockIdx_y();
    let batch = thread::blockIdx_z();
    let tid = thread::threadIdx_x();
    let lane = warp::lane_id();
    let warp_index = tid / 32;
    let batch_head = batch * params.head_count + head;
    let row = (batch_head * params.seq_len + query) as usize;
    let row_base = row * params.seq_len as usize;
    let first_key = params.first_visible_key(query);
    let valid = batch * params.seq_len + query < params.row_count;
    let anchor = if valid {
        dot[row_base + first_key as usize]
    } else {
        0.0
    };

    let pseudo_mass = if valid && tid == 0 && params.stable_mask_gamma > 0.0 {
        stable_mask_mass(query, log_sum_exp[row], &params)
    } else {
        0.0
    };
    let mut mass = pseudo_mass;
    // A fixed pseudo-key has dP = 0, so its contribution relative to the anchor is -anchor.
    let mut weighted = if pseudo_mass == 0.0 {
        0.0
    } else {
        -pseudo_mass * anchor
    };
    let mut key = first_key + tid;
    if valid {
        while key <= query {
            let index = row_base + key as usize;
            let p = cvt_f32_f16(probs[index]);
            mass += p;
            weighted += p * (dot[index] - anchor);
            key += CENTER_THREADS;
        }
    }
    let mass = block_sum_shared_f32(reduce, mass, lane, warp_index);
    let weighted = block_sum_shared_f32(reduce, weighted, lane, warp_index);
    let center = if mass == 0.0 { 0.0 } else { weighted / mass };
    let tiles = params.seq_len.div_ceil(CTA_M);
    let query_tile = query / CTA_M;
    key = first_key + tid;
    while key <= query {
        let index = row_base + key as usize;
        let scale = if sampled != 0 {
            tile_scales[((batch_head * tiles + query_tile) * tiles + key / CTA_N) as usize]
        } else {
            1.0
        };
        let gradient = if valid && scale != 0.0 {
            cvt_f32_f16(probs[index]) * ((dot[index] - anchor) - center) * scale
        } else {
            0.0
        };
        unsafe { *ds.get_unchecked_mut(index) = cvt_rn_f16_f32(gradient) };
        key += CENTER_THREADS;
    }
}

#[inline(always)]
fn value(
    values: &[f32],
    batch: u32,
    token: u32,
    head: u32,
    dim: u32,
    params: &CausalAttentionParams,
) -> f32 {
    values[hidden_index(batch, token, head, dim, params)]
}

#[inline(always)]
fn reduce_head(local: f32, lane: u32, warp_in_head: u32, shared: &mut SharedArray<f32, 2>) -> f32 {
    let warp_total = warp_sum_f32(local);
    if lane == 0 {
        shared[warp_in_head as usize] = warp_total;
    }
    thread::sync_threads();

    if warp_in_head == 0 && lane == 0 {
        shared[0] += shared[1];
    }
    thread::sync_threads();
    shared[0]
}

pub(super) fn softmax_d_f16_body(
    out: &[u16],
    d_out: &[f32],
    mut softmax_d: DisjointSlice<f32>,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, 2>,
) {
    let token = thread::blockIdx_x();
    let head = thread::blockIdx_y();
    let batch = thread::blockIdx_z();
    let dim = thread::threadIdx_x();
    let lane = warp::lane_id();
    let row = row_index(batch, token, &params);
    if token >= params.seq_len || head >= params.head_count || row >= params.row_count {
        return;
    }

    let local = if dim < params.head_dim {
        value_f16(out, batch, token, head, dim, &params)
            * value(d_out, batch, token, head, dim, &params)
    } else {
        0.0
    };
    let sum = reduce_head(local, lane, dim / 32, reduce);

    if dim == 0 {
        let index = (batch as usize * params.head_count as usize + head as usize)
            * params.seq_len as usize
            + token as usize;
        unsafe {
            *softmax_d.get_unchecked_mut(index) = sum;
        }
    }
}

#[inline(always)]
fn value_f16(
    values: &[u16],
    batch: u32,
    token: u32,
    head: u32,
    dim: u32,
    params: &CausalAttentionParams,
) -> f32 {
    cvt_f32_f16(values[hidden_index(batch, token, head, dim, params)])
}
