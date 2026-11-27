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
const FACTOR_THREADS: u32 = 128;
const GRAM_THREADS: u32 = 256;
const FACTOR_WARPS: usize = (FACTOR_THREADS / 32) as usize;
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
        if rank > FACTOR_THREADS {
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
        if shape.rank > FACTOR_THREADS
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
        static mut COLUMN: SharedArray<f32, { FACTOR_THREADS as usize }> = SharedArray::UNINIT;
        let batch = thread::blockIdx_x() as usize;
        let status = unsafe { valid.as_mut_ptr().add(batch) };
        if second != 0 && unsafe { *status } == 0 {
            return;
        }
        let (row, lane, warp) = thread_lane_warp();
        let gram = unsafe { gram.as_mut_ptr().add(batch * (rank * rank) as usize) };
        let diagonal = if row < rank {
            unsafe { *gram.add((row * rank + row) as usize) }
        } else {
            0.0
        };
        let mean =
            unsafe { block_sum_shared_f32(&mut REDUCTION, diagonal, lane, warp) } / rank as f32;
        if !(mean > 0.0 && mean < f32::INFINITY) {
            if row == 0 {
                unsafe { *status = 0 };
            }
            return;
        }
        if second != 0 {
            // The first Gram is regularized. A deficient frame can still
            // come out of its solve. Bound the second Gram away from zero
            // so its diagonal shift doesn't erase directions in the result.
            let mut off_diagonal = 0.0;
            if row < rank {
                for col in 0..row {
                    off_diagonal += abs_f32(unsafe { *gram.add((col * rank + row) as usize) });
                }
                for col in row + 1..rank {
                    off_diagonal += abs_f32(unsafe { *gram.add((row * rank + col) as usize) });
                }
            }
            let deficient = if row < rank && !(diagonal - off_diagonal > 0.5 * mean) {
                1.0
            } else {
                0.0
            };
            let deficient = unsafe { block_sum_shared_f32(&mut REDUCTION, deficient, lane, warp) };
            if deficient != 0.0 {
                if row == 0 {
                    unsafe { *status = 0 };
                }
                return;
            }
        }
        let shift = mean * DIAGONAL_SHIFT;
        for k in 0..rank {
            let col = unsafe { gram.add((k * rank) as usize) };
            if row == k {
                let pivot = unsafe { *col.add(k as usize) } + shift;
                let factor = if pivot > 0.0 && pivot < f32::INFINITY {
                    sqrt_f32(pivot)
                } else {
                    0.0
                };
                unsafe { COLUMN[k as usize] = factor };
            }
            thread::sync_threads();
            let factor = unsafe { COLUMN[k as usize] };
            if factor == 0.0 {
                if row == 0 {
                    unsafe { *status = 0 };
                }
                return;
            }
            if row == k {
                unsafe { *col.add(k as usize) = factor };
            } else if row > k && row < rank {
                let value = unsafe { *col.add(row as usize) / factor };
                unsafe {
                    *col.add(row as usize) = value;
                    COLUMN[row as usize] = value;
                }
            }
            thread::sync_threads();
            if row > k && row < rank {
                let value = unsafe { COLUMN[row as usize] };
                for trailing in k + 1..=row {
                    let cell = unsafe { &mut *gram.add((trailing * rank + row) as usize) };
                    *cell = fma_f32(-value, unsafe { COLUMN[trailing as usize] }, *cell);
                }
            }
            thread::sync_threads();
        }
        if row == 0 {
            unsafe { *status = 1 };
        }
    }

    #[kernel]
    pub fn echelon_frame_triangular_solve_kernel(
        input: &[f32],
        lower: &[f32],
        valid: &[u32],
        mut output: DisjointSlice<f32>,
        shape: FrameShape,
    ) {
        static mut SOLVED: SharedArray<f32, { (FACTOR_THREADS * SOLVE_THREADS) as usize }> =
            SharedArray::UNINIT;
        let batch = thread::blockIdx_y();
        let lane = thread::threadIdx_x();
        let offset = thread::blockIdx_x() * SOLVE_THREADS + lane;
        if valid[batch as usize] == 0 || offset >= shape.width {
            return;
        }
        let first = batch * shape.rank * shape.width + offset;
        let lower_base = batch * shape.rank * shape.rank;
        for row in 0..shape.rank {
            let index = (first + row * shape.width) as usize;
            let mut value = input[index];
            for j in 0..row {
                let factor = lower[(lower_base + j * shape.rank + row) as usize];
                let solved = unsafe { SOLVED[(j * SOLVE_THREADS + lane) as usize] };
                value = fma_f32(-factor, solved, value);
            }
            let value = value / lower[(lower_base + row * shape.rank + row) as usize];
            unsafe {
                SOLVED[(row * SOLVE_THREADS + lane) as usize] = value;
                *output.get_unchecked_mut(index) = value;
            }
        }
    }
}
