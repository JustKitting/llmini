use cuda_device::{DisjointSlice, SharedArray, thread};

use super::gather::TC_FORWARD_THREADS_PER_BLOCK;
use crate::attention::CausalAttentionParams;
use crate::f16_tc_matmul::convert::cvt_rn_f16_f32;
use crate::float_ptx::{exp_f32, ln_f32, max_f32, safe_positive_denom};
use crate::position::PAD_POSITION;

mod index;
mod reduce;

use index::{log_sum_exp_index, score, score_index};
use reduce::{block_reduce_max, block_reduce_sum};

pub(super) const WARPS_PER_BLOCK: usize = (TC_FORWARD_THREADS_PER_BLOCK / 32) as usize;
// The maximum remains live while the sum reuses the per-warp slots.
pub(super) const REDUCE_ELEMENTS: usize = WARPS_PER_BLOCK + 1;
pub(super) const NEG_INFINITY: f32 = -3.4028235e38_f32;

#[derive(Clone, Copy)]
struct SoftmaxRow<'a> {
    batch: u32,
    head: u32,
    query: u32,
    position: u32,
    length: u32,
    first_key: u32,
    tid: u32,
    params: &'a CausalAttentionParams,
}

pub(super) fn softmax_body(
    scores: &[f32],
    mut probs: DisjointSlice<f32>,
    mut log_sum_exp: DisjointSlice<f32>,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) {
    let query = thread::blockIdx_x();
    let head = thread::blockIdx_y();
    let batch = thread::blockIdx_z();
    let tid = thread::threadIdx_x();
    let row = batch * params.seq_len + query;
    let (position, length) = if row < params.row_count {
        params.document_row(batch, query)
    } else {
        (PAD_POSITION, 0)
    };
    let ctx = SoftmaxRow {
        batch,
        head,
        query,
        position,
        length,
        first_key: params
            .first_visible_key(query)
            .max(query.saturating_sub(position)),
        tid,
        params: &params,
    };
    if position == PAD_POSITION {
        zero_prob_row(&mut probs, ctx);
        if tid == 0 {
            unsafe {
                *log_sum_exp.get_unchecked_mut(log_sum_exp_index(batch, query, head, ctx.params)) =
                    0.0;
            }
        }
        return;
    }

    let max_score = query_max::<false>(scores, &[], ctx, reduce);
    let denom = safe_positive_denom(query_denom::<false>(scores, &[], ctx, max_score, reduce));
    if tid == 0 {
        unsafe {
            *log_sum_exp.get_unchecked_mut(log_sum_exp_index(batch, query, head, ctx.params)) =
                max_score + ln_f32(denom);
        }
    }

    let mut key = tid;
    while key < params.seq_len {
        let prob = if key >= ctx.first_key && key <= query {
            exp_f32(masked_score::<false>(scores, &[], ctx, key) - max_score) / denom
        } else {
            0.0
        };
        unsafe {
            *probs.get_unchecked_mut(score_index(batch, head, query, key, ctx.params)) = prob;
        }
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
}

pub(super) fn softmax_f16_body(
    scores: &[f32],
    probs: DisjointSlice<u16>,
    log_sum_exp: DisjointSlice<f32>,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) {
    softmax_f16_impl::<false>(scores, &[], probs, log_sum_exp, params, reduce);
}

pub(super) fn softmax_selective_f16_body(
    scores: &[f32],
    mask_values: &[f32],
    probs: DisjointSlice<u16>,
    log_sum_exp: DisjointSlice<f32>,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) {
    softmax_f16_impl::<true>(scores, mask_values, probs, log_sum_exp, params, reduce);
}

fn softmax_f16_impl<const SELECTIVE: bool>(
    scores: &[f32],
    mask_values: &[f32],
    mut probs: DisjointSlice<u16>,
    mut log_sum_exp: DisjointSlice<f32>,
    params: CausalAttentionParams,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) {
    let query = thread::blockIdx_x();
    let head = thread::blockIdx_y();
    let batch = thread::blockIdx_z();
    let tid = thread::threadIdx_x();
    let row = batch * params.seq_len + query;
    let (position, length) = if row < params.row_count {
        params.document_row(batch, query)
    } else {
        (PAD_POSITION, 0)
    };
    let physical_first_key = params.first_visible_key(query);
    let ctx = SoftmaxRow {
        batch,
        head,
        query,
        position,
        length,
        first_key: physical_first_key.max(query.saturating_sub(position)),
        tid,
        params: &params,
    };
    if position == PAD_POSITION {
        zero_prob_row_f16(&mut probs, ctx);
        if tid == 0 {
            unsafe {
                *log_sum_exp.get_unchecked_mut(log_sum_exp_index(batch, query, head, ctx.params)) =
                    0.0;
            }
        }
        return;
    }

    let max_score = query_max::<SELECTIVE>(scores, mask_values, ctx, reduce);
    let denom = safe_positive_denom(query_denom::<SELECTIVE>(
        scores,
        mask_values,
        ctx,
        max_score,
        reduce,
    ));
    if tid == 0 {
        unsafe {
            *log_sum_exp.get_unchecked_mut(log_sum_exp_index(batch, query, head, ctx.params)) =
                max_score + ln_f32(denom);
        }
    }

    let clear_from = if params.probability_band == 0 {
        0
    } else {
        physical_first_key
    };
    let mut key = clear_from + tid;
    while key < ctx.first_key {
        unsafe {
            *probs.get_unchecked_mut(score_index(batch, head, query, key, ctx.params)) = 0;
        }
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }

    let mut key = ctx.first_key + tid;
    while key <= query {
        let prob =
            exp_f32(masked_score::<SELECTIVE>(scores, mask_values, ctx, key) - max_score) / denom;
        unsafe {
            *probs.get_unchecked_mut(score_index(batch, head, query, key, ctx.params)) =
                cvt_rn_f16_f32(prob);
        }
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
}

fn zero_prob_row(probs: &mut DisjointSlice<f32>, ctx: SoftmaxRow<'_>) {
    let mut key = ctx.tid;
    while key < ctx.params.seq_len {
        unsafe {
            *probs
                .get_unchecked_mut(score_index(ctx.batch, ctx.head, ctx.query, key, ctx.params)) =
                0.0;
        }
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
}

fn zero_prob_row_f16(probs: &mut DisjointSlice<u16>, ctx: SoftmaxRow<'_>) {
    let (first, end) = if ctx.params.probability_band == 0 {
        (0, ctx.params.seq_len)
    } else {
        (ctx.params.first_visible_key(ctx.query), ctx.query + 1)
    };
    let mut key = first + ctx.tid;
    while key < end {
        unsafe {
            *probs
                .get_unchecked_mut(score_index(ctx.batch, ctx.head, ctx.query, key, ctx.params)) =
                0;
        }
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
}

fn query_max<const SELECTIVE: bool>(
    scores: &[f32],
    mask_values: &[f32],
    ctx: SoftmaxRow<'_>,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) -> f32 {
    let mut local = if ctx.tid == 0 {
        stable_mask_max(ctx.position, ctx.length, ctx.params.stable_mask_gamma)
    } else {
        NEG_INFINITY
    };
    let mut key = ctx.first_key + ctx.tid;
    while key <= ctx.query {
        local = max_f32(
            local,
            masked_score::<SELECTIVE>(scores, mask_values, ctx, key),
        );
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
    block_reduce_max(local, ctx.tid, reduce)
}

fn query_denom<const SELECTIVE: bool>(
    scores: &[f32],
    mask_values: &[f32],
    ctx: SoftmaxRow<'_>,
    max_score: f32,
    reduce: &mut SharedArray<f32, REDUCE_ELEMENTS>,
) -> f32 {
    let mut local = if ctx.tid == 0 {
        stable_mask_mass(
            ctx.position,
            ctx.length,
            max_score,
            ctx.params.stable_mask_gamma,
        )
    } else {
        0.0
    };
    let mut key = ctx.first_key + ctx.tid;
    while key <= ctx.query {
        local += exp_f32(masked_score::<SELECTIVE>(scores, mask_values, ctx, key) - max_score);
        key += TC_FORWARD_THREADS_PER_BLOCK;
    }
    block_reduce_sum(local, ctx.tid, reduce)
}

#[inline(always)]
fn masked_score<const SELECTIVE: bool>(
    scores: &[f32],
    mask_values: &[f32],
    ctx: SoftmaxRow<'_>,
    key: u32,
) -> f32 {
    if SELECTIVE {
        let distance = ctx.query - key;
        let packed_index = ((ctx.batch * ctx.params.seq_len + ctx.query)
            * ctx.params.attention_window
            + distance) as usize;
        (scores[ctx
            .params
            .qk_score_index(ctx.batch, ctx.head, ctx.query, key)]
            - mask_values[packed_index])
            * ctx.params.scale
    } else {
        score(scores, ctx.batch, ctx.head, ctx.query, key, ctx.params)
    }
}

#[inline(always)]
fn stable_mask_max(position: u32, length: u32, gamma: f32) -> f32 {
    if gamma > 0.0 && position + 1 < length {
        -((position + 1) as f32) * gamma
    } else {
        NEG_INFINITY
    }
}

#[inline(always)]
fn stable_mask_mass(position: u32, length: u32, max_score: f32, gamma: f32) -> f32 {
    let future_count = length - (position + 1);
    if gamma <= 0.0 || future_count == 0 {
        return 0.0;
    }

    // StableMask assigns pseudo-logit -j*gamma to zero-indexed future key j.
    // Sum the upper triangle analytically instead of materializing it.
    let first_logit = -((position + 1) as f32) * gamma;
    let ratio = exp_f32(-gamma);
    let geometric_sum = (1.0 - exp_f32(-gamma * future_count as f32)) / (1.0 - ratio);
    exp_f32(first_logit - max_score) * geometric_sum
}
