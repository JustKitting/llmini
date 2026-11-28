use std::sync::Arc;

use cuda_core::{CudaModule, CudaStream, DeviceBuffer, DeviceCopy, DriverError};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread};

use crate::{
    block_reduce::block_sum_shared_f32,
    float_ptx::{abs_f32, fma_f32, sqrt_f32},
    launch::{grid_x_config, launch_config},
    warp_reduce::{thread_lane_warp, warp_sum_f32},
};

const SOLVE_THREADS: u32 = 32;
const MAX_RANK: u32 = 128;
const FACTOR_GROUPS: u32 = 4;
const FACTOR_THREADS: u32 = FACTOR_GROUPS * MAX_RANK;
const GRAM_THREADS: u32 = 256;
const FACTOR_WARPS: usize = (FACTOR_THREADS / 32) as usize;
const FACTOR_ELEMENTS: usize = (MAX_RANK * (MAX_RANK + 1) / 2) as usize;
const GRAM_WARPS: u32 = GRAM_THREADS / 32;
const DIAGONAL_SHIFT: f32 = 1.0e-6;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FrameShape {
    pub batch: u32,
    pub rank: u32,
    pub width: u32,
}

unsafe impl DeviceCopy for FrameShape {}

pub struct FrameScratch {
    first_frame: DeviceBuffer<f32>,
    gram: DeviceBuffer<f32>,
    valid: DeviceBuffer<u32>,
}

impl FrameScratch {
    pub fn new(
        stream: &CudaStream,
        batch: u32,
        rank: u32,
        width: u32,
    ) -> Result<Self, DriverError> {
        let shape = FrameShape { batch, rank, width };
        let elements = shape.elements()?;
        if rank > MAX_RANK {
            return Err(DriverError(1));
        }
        Ok(Self {
            first_frame: DeviceBuffer::zeroed(stream, elements)?,
            gram: DeviceBuffer::zeroed(stream, (batch * rank * rank) as usize)?,
            valid: DeviceBuffer::zeroed(stream, batch as usize)?,
        })
    }

    pub(super) fn valid(&self) -> &DeviceBuffer<u32> {
        &self.valid
    }
}

impl FrameShape {
    pub(super) fn elements(self) -> Result<usize, DriverError> {
        self.rank
            .checked_mul(self.width)
            .and_then(|size| size.checked_mul(self.batch))
            .filter(|&size| size != 0 && self.rank <= self.width)
            .map(|size| size as usize)
            .ok_or(DriverError(1))
    }
}

pub(super) struct CholeskyModule(kernels::LoadedModule);

impl CholeskyModule {
    pub(super) fn from_module(module: Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self(kernels::from_module(module)?))
    }

    pub(super) fn orthonormalize(
        &self,
        stream: &CudaStream,
        factors: &DeviceBuffer<f32>,
        frames: &mut DeviceBuffer<f32>,
        scratch: &mut FrameScratch,
        shape: FrameShape,
    ) -> Result<(), DriverError> {
        if shape.rank > MAX_RANK
            || scratch.first_frame.len() < shape.elements()?
            || scratch.gram.len() < (shape.batch * shape.rank * shape.rank) as usize
            || scratch.valid.len() < shape.batch as usize
        {
            return Err(DriverError(1));
        }
        self.pass(
            stream,
            factors,
            &mut scratch.first_frame,
            &mut scratch.gram,
            &mut scratch.valid,
            shape,
            0,
        )?;
        self.pass(
            stream,
            &scratch.first_frame,
            frames,
            &mut scratch.gram,
            &mut scratch.valid,
            shape,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        stream: &CudaStream,
        input: &DeviceBuffer<f32>,
        output: &mut DeviceBuffer<f32>,
        gram: &mut DeviceBuffer<f32>,
        valid: &mut DeviceBuffer<u32>,
        shape: FrameShape,
        second: u32,
    ) -> Result<(), DriverError> {
        self.0.echelon_frame_gram_kernel(
            stream,
            launch_config(
                (
                    shape.rank.div_ceil(2 * GRAM_WARPS),
                    shape.rank,
                    shape.batch,
                ),
                GRAM_THREADS,
            ),
            input,
            gram,
            valid,
            shape,
            second,
        )?;
        self.0.echelon_frame_cholesky_kernel(
            stream,
            grid_x_config(shape.batch, FACTOR_THREADS),
            gram,
            valid,
            shape.rank,
            second,
        )?;
        self.0.echelon_frame_triangular_solve_kernel(
            stream,
            launch_config(
                (shape.width.div_ceil(SOLVE_THREADS), shape.batch, 1),
                SOLVE_THREADS,
            ),
            input,
            gram,
            valid,
            output,
            shape,
        )
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn echelon_frame_gram_kernel(
        input: &[f32],
        mut gram: DisjointSlice<f32>,
        valid: &[u32],
        shape: FrameShape,
        second: u32,
    ) {
        let batch = thread::blockIdx_z();
        if second != 0 && valid[batch as usize] == 0 {
            return;
        }
        let (_, lane, warp) = thread_lane_warp();
        let row = thread::blockIdx_y();
        let col = 2 * (thread::blockIdx_x() * GRAM_WARPS + warp);
        if col > row {
            return;
        }
        let a = (batch * shape.rank + row) * shape.width;
        let b = (batch * shape.rank + col) * shape.width;
        let paired = col < row;
        let mut first = 0.0;
        let mut next = 0.0;
        for k in (lane..shape.width).step_by(32) {
            // The two dot products share their left operand and keep the
            // same per-lane accumulation order as independent warps.
            let left = input[(a + k) as usize];
            first = fma_f32(left, input[(b + k) as usize], first);
            if paired {
                next = fma_f32(left, input[(b + shape.width + k) as usize], next);
            }
        }
        let first = warp_sum_f32(first);
        let next = if paired { warp_sum_f32(next) } else { 0.0 };
        if lane == 0 {
            let index = ((batch * shape.rank + col) * shape.rank + row) as usize;
            unsafe {
                *gram.get_unchecked_mut(index) = first;
                if paired {
                    *gram.get_unchecked_mut(index + shape.rank as usize) = next;
                }
            }
        }
    }

    #[kernel]
    pub fn echelon_frame_cholesky_kernel(
        mut gram: DisjointSlice<f32>,
        mut valid: DisjointSlice<u32>,
        rank: u32,
        second: u32,
    ) {
        static mut REDUCTION: SharedArray<f32, FACTOR_WARPS> = SharedArray::UNINIT;
        static mut LOWER: SharedArray<f32, FACTOR_ELEMENTS> = SharedArray::UNINIT;
        let batch = thread::blockIdx_x() as usize;
        let status = unsafe { valid.as_mut_ptr().add(batch) };
        if second != 0 && unsafe { *status } == 0 {
            return;
        }
        let (tid, lane, warp) = thread_lane_warp();
        let row = tid % MAX_RANK;
        let group = tid / MAX_RANK;
        let gram = unsafe { gram.as_mut_ptr().add(batch * (rank * rank) as usize) };
        let diagonal = if tid < rank {
            unsafe { *gram.add((row * rank + row) as usize) }
        } else {
            0.0
        };
        let mean =
            unsafe { block_sum_shared_f32(&mut REDUCTION, diagonal, lane, warp) } / rank as f32;
        if !(mean > 0.0 && mean < f32::INFINITY) {
            if tid == 0 {
                unsafe { *status = 0 };
            }
            return;
        }
        if second != 0 {
            // The first Gram is regularized. A deficient frame can still
            // come out of its solve. Bound the second Gram away from zero
            // so its diagonal shift doesn't erase directions in the result.
            let mut off_diagonal = 0.0;
            if tid < rank {
                for col in 0..row {
                    off_diagonal += abs_f32(unsafe { *gram.add((col * rank + row) as usize) });
                }
                for col in row + 1..rank {
                    off_diagonal += abs_f32(unsafe { *gram.add((row * rank + col) as usize) });
                }
            }
            let deficient = if tid < rank && !(diagonal - off_diagonal > 0.5 * mean) {
                1.0
            } else {
                0.0
            };
            let deficient = unsafe { block_sum_shared_f32(&mut REDUCTION, deficient, lane, warp) };
            if deficient != 0.0 {
                if tid == 0 {
                    unsafe { *status = 0 };
                }
                return;
            }
        }
        // Keep the trailing rank-one updates in shared memory. Each packed
        // column stores rows col..rank, with adjacent rows on adjacent lanes.
        // The groups update independent columns for a given pivot.
        if row < rank {
            let mut col = group;
            while col <= row {
                let index = packed_index(rank, col, row);
                unsafe { LOWER[index] = *gram.add((col * rank + row) as usize) };
                col += FACTOR_GROUPS;
            }
        }
        let shift = mean * DIAGONAL_SHIFT;
        if tid == 0 {
            unsafe { LOWER[0] = checked_root(LOWER[0] + shift) };
        }
        thread::sync_threads();
        for k in 0..rank {
            let pivot_index = packed_index(rank, k, k);
            let factor = unsafe { LOWER[pivot_index] };
            if factor == 0.0 {
                if tid == 0 {
                    unsafe { *status = 0 };
                }
                return;
            }
            if tid > k && tid < rank {
                let index = packed_index(rank, k, row);
                unsafe { LOWER[index] /= factor };
            }
            thread::sync_threads();
            if row > k && row < rank {
                let value = unsafe { LOWER[packed_index(rank, k, row)] };
                let mut trailing = k + 1 + group;
                while trailing <= row {
                    let index = packed_index(rank, trailing, row);
                    unsafe {
                        LOWER[index] = fma_f32(
                            -value,
                            LOWER[packed_index(rank, k, trailing)],
                            LOWER[index],
                        )
                    };
                    trailing += FACTOR_GROUPS;
                }
            }
            // Group zero owns the next diagonal element. Its writer can
            // prepare the next pivot before the trailing update barrier.
            if tid == k + 1 && tid < rank {
                let next_index = packed_index(rank, tid, tid);
                unsafe { LOWER[next_index] = checked_root(LOWER[next_index] + shift) };
            }
            thread::sync_threads();
        }
        if row < rank {
            let mut col = group;
            while col <= row {
                let index = packed_index(rank, col, row);
                unsafe { *gram.add((col * rank + row) as usize) = LOWER[index] };
                col += FACTOR_GROUPS;
            }
        }
        if tid == 0 {
            unsafe { *status = 1 };
        }
    }

    #[inline(always)]
    fn checked_root(value: f32) -> f32 {
        if value > 0.0 && value < f32::INFINITY {
            sqrt_f32(value)
        } else {
            0.0
        }
    }

    #[inline(always)]
    fn packed_index(rank: u32, col: u32, row: u32) -> usize {
        (col * (2 * rank - col - 1) / 2 + row) as usize
    }

    #[kernel]
    pub fn echelon_frame_triangular_solve_kernel(
        input: &[f32],
        lower: &[f32],
        valid: &[u32],
        mut output: DisjointSlice<f32>,
        shape: FrameShape,
    ) {
        static mut SOLVED: SharedArray<f32, { (MAX_RANK * SOLVE_THREADS) as usize }> =
            SharedArray::UNINIT;
        let batch = thread::blockIdx_y();
        let lane = thread::threadIdx_x();
        let offset = thread::blockIdx_x() * SOLVE_THREADS + lane;
        if valid[batch as usize] == 0 || offset >= shape.width {
            return;
        }
        let first = batch * shape.rank * shape.width + offset;
        let lower_base = batch * shape.rank * shape.rank;
        let mut row = 0;
        // Work on two RHS rows together so their FMA chains can overlap.
        // Each row still subtracts prior solutions in increasing order.
        while row + 1 < shape.rank {
            let index = (first + row * shape.width) as usize;
            let next_index = index + shape.width as usize;
            let mut value = input[index];
            let mut next_value = input[next_index];
            for j in 0..row {
                let factor = (lower_base + j * shape.rank + row) as usize;
                let solved = unsafe { SOLVED[(j * SOLVE_THREADS + lane) as usize] };
                value = fma_f32(-lower[factor], solved, value);
                next_value = fma_f32(-lower[factor + 1], solved, next_value);
            }
            let diagonal = (lower_base + row * shape.rank + row) as usize;
            let value = value / lower[diagonal];
            let next_value = fma_f32(-lower[diagonal + 1], value, next_value)
                / lower[diagonal + shape.rank as usize + 1];
            let solved = (row * SOLVE_THREADS + lane) as usize;
            unsafe {
                SOLVED[solved] = value;
                SOLVED[solved + SOLVE_THREADS as usize] = next_value;
                *output.get_unchecked_mut(index) = value;
                *output.get_unchecked_mut(next_index) = next_value;
            }
            row += 2;
        }
        if row < shape.rank {
            let index = (first + row * shape.width) as usize;
            let mut value = input[index];
            for j in 0..row {
                let factor = lower[(lower_base + j * shape.rank + row) as usize];
                let solved = unsafe { SOLVED[(j * SOLVE_THREADS + lane) as usize] };
                value = fma_f32(-factor, solved, value);
            }
            let value = value / lower[(lower_base + row * shape.rank + row) as usize];
            unsafe {
                *output.get_unchecked_mut(index) = value;
            }
        }
    }
}
