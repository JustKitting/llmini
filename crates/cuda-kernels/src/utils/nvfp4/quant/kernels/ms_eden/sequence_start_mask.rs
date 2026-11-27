use super::csf::module::fp32_pair_csf_body;
use crate::amax::{amax4_f32, max4_f32};
use crate::block_reduce::block_max_store_f32;
use crate::float_ptx::{abs_f32, max_f32};
use crate::nvfp4_quant::{
    config::WARPS_PER_BLOCK,
    kernels::row_amax::{
        TENSOR_AMAX_VALUES_PER_BLOCK, tensor_amax_chunk_indices, tensor_chunk_amax8,
    },
};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, thread};

#[cuda_module]
pub(crate) mod module {
    use super::*;

    #[kernel]
    pub fn ms_eden_sequence_start_mask_chunk_amax_kernel(
        x: &[f32],
        mut out: DisjointSlice<f32>,
        count: u32,
        cols: u32,
        sequence_len: u32,
    ) {
        static mut AMAX: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        let (chunk, lane, warp, base, i0, i1, i2, i3, i4, i5, i6, i7) = tensor_amax_chunk_indices();

        let local = if cols == TENSOR_AMAX_VALUES_PER_BLOCK {
            if chunk % sequence_len == 0 {
                if thread::threadIdx_x() == 0 {
                    unsafe { *out.get_unchecked_mut(chunk as usize) = 0.0 };
                }
                return;
            }
            max_f32(
                amax4_f32(
                    x[i0 as usize],
                    x[i1 as usize],
                    x[i2 as usize],
                    x[i3 as usize],
                ),
                amax4_f32(
                    x[i4 as usize],
                    x[i5 as usize],
                    x[i6 as usize],
                    x[i7 as usize],
                ),
            )
        } else {
            tensor_chunk_amax8!(
                base,
                count,
                [i0, i1, i2, i3, i4, i5, i6, i7],
                masked_value(x, cols, sequence_len),
                checked_abs_masked_value(x, cols, sequence_len)
            )
        };
        block_max_store_f32!(AMAX, out[chunk], local, lane, warp);
    }

    #[inline(always)]
    fn masked_value(x: &[f32], cols: u32, sequence_len: u32, i: u32) -> f32 {
        if (i / cols) % sequence_len == 0 {
            0.0
        } else {
            x[i as usize]
        }
    }

    #[inline(always)]
    fn checked_abs_masked_value(
        x: &[f32],
        cols: u32,
        sequence_len: u32,
        i: u32,
        count: u32,
    ) -> f32 {
        if i < count {
            abs_f32(masked_value(x, cols, sequence_len, i))
        } else {
            0.0
        }
    }

    #[kernel]
    #[launch_bounds(512, 3)]
    pub fn ms_eden_sequence_start_mask_pair_kernel(
        x: &[f32],
        out: DisjointSlice<u8>,
        scales: DisjointSlice<u8>,
        trans_out: DisjointSlice<u8>,
        trans_scales: DisjointSlice<u8>,
        global: &[f32],
        rows: u32,
        cols: u32,
        k: u32,
        trans_k: u32,
        seed: u32,
        round_seed: u32,
        transpose_round_seed: u32,
        factor: f32,
        sequence_len: u32,
    ) {
        fp32_pair_csf_body(
            x,
            out,
            scales,
            trans_out,
            trans_scales,
            core::ptr::null_mut(),
            global,
            rows,
            cols,
            k,
            trans_k,
            seed,
            round_seed,
            transpose_round_seed,
            factor,
            sequence_len,
        );
    }
}
