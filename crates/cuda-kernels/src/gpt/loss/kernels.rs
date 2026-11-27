use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

use super::{CROSS_ENTROPY_THREADS_PER_BLOCK, CROSS_ENTROPY_WARPS_PER_BLOCK, CrossEntropyParams};
use crate::block_reduce::{
    block_max_leader_f32, block_max_shared_f32_for_warps, block_sum_shared_f32,
};
use crate::float_ptx::{abs_f32, exp_preserve_subnormal_f32, log1p_f32, max_f32};
use crate::warp_reduce::thread_lane_warp;

pub use module::{LoadedModule, from_module};

// Use the same reductions and loss in training and in read-only scoring.
macro_rules! cross_entropy_loss {
    (
        $logits:ident, $targets:ident, $losses:ident, $params:ident,
        $row:ident, $thread:ident, $lane:ident, $warp_in_block:ident, $REDUCE:ident,
        ($row_base:ident, $row_max:ident, $denom:ident, $target:ident, $col:ident)
    ) => {
        let $row_base = $row as usize * $params.vocab_size as usize;
        let mut local_max = f32::NEG_INFINITY;
        let mut local_argmax = f32::NEG_INFINITY;
        let mut $col = $thread;
        while $col < $params.vocab_size {
            let score = $logits[$row_base + $col as usize];
            if score > local_max || (score == local_max && local_argmax == f32::NEG_INFINITY) {
                local_argmax = -($col as f32);
            }
            local_max = max_f32(local_max, score);
            $col += CROSS_ENTROPY_THREADS_PER_BLOCK;
        }
        let $row_max = unsafe {
            block_max_shared_f32_for_warps(
                &mut $REDUCE,
                CROSS_ENTROPY_WARPS_PER_BLOCK,
                local_max,
                $lane,
                $warp_in_block,
                f32::NEG_INFINITY,
            )
        };
        // Select the earliest row maximum across threads. The loss below
        // excludes that one term and retains all the other tied classes.
        if local_max != $row_max {
            local_argmax = f32::NEG_INFINITY;
        }
        let maximum_col = -unsafe {
            block_max_shared_f32_for_warps(
                &mut $REDUCE,
                CROSS_ENTROPY_WARPS_PER_BLOCK,
                local_argmax,
                $lane,
                $warp_in_block,
                f32::NEG_INFINITY,
            )
        } as i32;
        let mut local_sum = 0.0_f32;
        $col = $thread;
        while $col < $params.vocab_size {
            if $col != maximum_col as u32 {
                local_sum +=
                    exp_preserve_subnormal_f32($logits[$row_base + $col as usize] - $row_max);
            }
            $col += CROSS_ENTROPY_THREADS_PER_BLOCK;
        }
        let nonmaximum_sum =
            unsafe { block_sum_shared_f32(&mut $REDUCE, local_sum, $lane, $warp_in_block) };
        let $denom = 1.0 + nonmaximum_sum;
        let $target = $targets[$row as usize];
        if $thread == 0 {
            let target_logit = $logits[$row_base + $target as usize];
            unsafe {
                *$losses.get_unchecked_mut($row as usize) =
                    ($row_max - target_logit) + log1p_f32(nonmaximum_sum);
            }
        }
    };
}

#[cuda_module]
pub(super) mod loss_only {
    use super::*;

    #[kernel]
    pub fn cross_entropy_loss_kernel(
        logits: &[f32],
        targets: &[u32],
        mut losses: DisjointSlice<f32>,
        params: CrossEntropyParams,
    ) {
        static mut REDUCE: SharedArray<f32, { CROSS_ENTROPY_WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;
        let row = thread::blockIdx_x();
        let (thread, lane, warp_in_block) = thread_lane_warp();
        if row < params.token_count {
            cross_entropy_loss!(
                logits,
                targets,
                losses,
                params,
                row,
                thread,
                lane,
                warp_in_block,
                REDUCE,
                (row_base, row_max, _denom, target, col)
            );
        }
    }
}

#[cuda_module]
mod module {
    use super::*;

    #[kernel]
    pub fn cross_entropy_kernel(
        logits: &[f32],
        targets: &[u32],
        mut losses: DisjointSlice<f32>,
        mut dlogits: DisjointSlice<f32>,
        mut dlogits_row_amax: DisjointSlice<f32>,
        params: CrossEntropyParams,
    ) {
        static mut REDUCE: SharedArray<f32, { CROSS_ENTROPY_WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let row = thread::blockIdx_x();
        let (thread, lane, warp_in_block) = thread_lane_warp();

        if row < params.token_count {
            cross_entropy_loss!(
                logits,
                targets,
                losses,
                params,
                row,
                thread,
                lane,
                warp_in_block,
                REDUCE,
                (row_base, row_max, denom, target, col)
            );
            let mut local_dlogits_amax = 0.0_f32;
            let mut local_nontarget_sum = 0.0_f32;
            col = thread;
            while col < params.vocab_size {
                if col != target {
                    let probability =
                        exp_preserve_subnormal_f32(logits[row_base + col as usize] - row_max)
                            / denom;
                    let dlogit = probability / params.token_count as f32;
                    local_nontarget_sum += dlogit;
                    local_dlogits_amax = max_f32(local_dlogits_amax, abs_f32(dlogit));
                    unsafe {
                        *dlogits.get_unchecked_mut(row_base + col as usize) = dlogit;
                    }
                }
                col += CROSS_ENTROPY_THREADS_PER_BLOCK;
            }

            let target_gradient = -unsafe {
                block_sum_shared_f32(&mut REDUCE, local_nontarget_sum, lane, warp_in_block)
            };
            if thread == 0 {
                unsafe {
                    *dlogits.get_unchecked_mut(row_base + target as usize) = target_gradient;
                }
                local_dlogits_amax = max_f32(local_dlogits_amax, abs_f32(target_gradient));
            }

            if let Some(row_dlogits_amax) = unsafe {
                block_max_leader_f32(&mut REDUCE, local_dlogits_amax, lane, warp_in_block)
            } {
                unsafe {
                    *dlogits_row_amax.get_unchecked_mut(row as usize) = row_dlogits_amax;
                }
            }
        }
    }
}
