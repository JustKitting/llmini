//! Causal RMS input of latent feedback. Dense products use shared NVFP4 TMA.
use crate::{
    block_reduce::block_sum_shared_f32,
    f16_tc_matmul::convert::load_f32x2_global,
    float_ptx::sqrt_f32,
    nvfp4_quant::{SCALE_OVERRIDE, kernels::four_six::module::rowwise_derived_amax_cached_body},
};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};
#[cuda_module]
pub mod kernels {
    use super::*;
    static mut REDUCE: SharedArray<f32, 8> = SharedArray::UNINIT;

    #[inline(always)]
    fn preceding_row_inverse(top: &[f32], base: u32, d: u32, tid: u32, epsilon: f32) -> f32 {
        let mut square = 0.0;
        let mut j = tid;
        while j < d {
            let x = top[(base + j) as usize];
            square += x * x;
            j += 256;
        }
        let square = unsafe { block_sum_shared_f32(&mut REDUCE, square, tid % 32, tid / 32) };
        1.0 / sqrt_f32(square / d as f32 + epsilon)
    }

    #[kernel]
    pub fn latent_feedback_shifted_rms_kernel(
        top: &[f32],
        mut out: DisjointSlice<f32>,
        n: u32,
        d: u32,
        seq: u32,
        epsilon: f32,
    ) {
        let row = thread::blockIdx_x();
        let tid = thread::threadIdx_x();
        if row >= n {
            return;
        }
        if row % seq == 0 {
            let mut j = tid;
            while j < d {
                unsafe {
                    *out.get_unchecked_mut((row * d + j) as usize) = 0.0;
                }
                j += 256;
            }
            return;
        }
        let base = (row - 1) * d;
        let inverse = preceding_row_inverse(top, base, d, tid, epsilon);
        let mut j = tid;
        while j < d {
            unsafe {
                *out.get_unchecked_mut((row * d + j) as usize) = top[(base + j) as usize] * inverse;
            }
            j += 256;
        }
    }

    #[kernel]
    pub fn latent_feedback_shifted_rms_pack_2048_kernel(
        top: &[f32],
        amax: DisjointSlice<f32>,
        out_fp4: DisjointSlice<u8>,
        out_scales: DisjointSlice<u8>,
        out_global_scale: DisjointSlice<f32>,
        n: u32,
        seq: u32,
        epsilon: f32,
    ) {
        const WIDTH: usize = 2048;
        let row = thread::blockIdx_x();
        if row >= n {
            return;
        }
        let first = row % seq == 0;
        let base = row.saturating_sub(1) * WIDTH as u32;
        let inverse = if first {
            0.0
        } else {
            preceding_row_inverse(top, base, WIDTH as u32, thread::threadIdx_x(), epsilon)
        };
        unsafe {
            rowwise_derived_amax_cached_body::<WIDTH, 2>(
                |column| {
                    if first {
                        return [0.0; 4];
                    }
                    let offset = base as usize + column;
                    let (x0, x1) = load_f32x2_global(top.as_ptr(), offset);
                    let (x2, x3) = load_f32x2_global(top.as_ptr(), offset + 2);
                    [x0 * inverse, x1 * inverse, x2 * inverse, x3 * inverse]
                },
                amax,
                out_fp4,
                out_scales,
                out_global_scale,
                n,
                SCALE_OVERRIDE,
                &mut REDUCE,
            );
        }
    }
}
