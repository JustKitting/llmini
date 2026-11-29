use cuda_device::{
    DisjointSlice, SharedArray, cooperative_launch, cuda_module, grid, kernel, thread,
};

use crate::block_reduce::{
    block_max_store_f32, block_sum_quad_leader_f32_for_warps, block_sum_shared_f32,
};
use crate::device_ptr::read_f32;
use crate::f16_tc_matmul::convert::{
    load_f32_global_read_only, load_f32x2_global, store_f32x2_global,
};
use crate::float_ptx::{abs_f32, fma_f32, max_f32, sqrt_f32};
use crate::nvfp4_quant::kernels::four_six::helpers::four_six_global_scale;
use crate::nvfp4_quant::kernels::row_amax::TENSOR_AMAX_VALUES_PER_BLOCK;
use crate::optimizer::symexp_lin::{Scalars as SymExpLinScalars, ScalePointers};
use crate::optimizer::{MuonSlotDescriptor, SymExpLinSlotDescriptor};
use crate::warp_reduce::warp_sum_f32;

use super::super::super::threads::{WARP_SIZE, WARPS_PER_BLOCK};
use super::super::super::work_grid::WorkGrid;
use super::super::polar::fused::{
    normalize_source_to_x, reduce_source_sumsq_chunks_to_inv_norm, source_sumsq_chunks,
};
use super::hyperball::{
    HYPERBALL_TRANSPOSE_TILE_ELEMS, QkClip, project_transposed_update_and_average_tiles,
    project_update_and_average_chunks, reduce_parameter_stats,
};
use super::momentum::momentum_orient;
use super::quant::{encode_four_six, quantize_updated_master};
use super::types::{MuonMatrixShape, MuonUpdateScalars};
use super::update::{update_master_chunks, update_sign_master_chunks};

const NORMUON_BETA2: f32 = 0.95;
const NORMUON_EPSILON: f32 = 1.0e-10;
const NORMUON_MAX_WARPS_PER_BLOCK: usize = 32;

#[inline(always)]
fn polar_sqrt_bound_scale(bound: f32, apply: u32) -> f32 {
    if apply != 0 && bound > 1.0 {
        1.0 / sqrt_f32(bound)
    } else {
        1.0
    }
}

#[inline(always)]
fn symexp_lin_scalars(
    desc: SymExpLinSlotDescriptor,
    schedule_beta: f32,
    beta: f32,
) -> SymExpLinScalars {
    ScalePointers {
        exponential_z: desc.exponential_z,
        exponential_x: desc.exponential_x,
        linear_z: desc.linear_z,
        linear_x: desc.linear_x,
        curvature_z: desc.curvature_z,
        curvature_x: desc.curvature_x,
    }
    .scalars(schedule_beta, beta)
}

#[cuda_module]
pub(crate) mod module {
    use super::*;

    #[kernel]
    #[cooperative_launch]
    pub fn muon_tma_prepare_polar_kernel(
        slots: &[MuonSlotDescriptor],
        mut oriented: DisjointSlice<f32>,
        mut polar_x: DisjointSlice<f32>,
        mut polar_chunks: DisjointSlice<f32>,
        slot_index: u32,
        mu: f32,
        grad_scale: f32,
        nesterov: u32,
        variance_adaptive: u32,
        bias_correction_inv: f32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        let transposed = shape.polar_transposed();
        let work = WorkGrid::x_axis();

        momentum_orient(
            ptr_const(desc.grad),
            ptr_mut(desc.momentum),
            ptr_mut(desc.variance),
            oriented.as_mut_ptr(),
            work,
            shape,
            mu,
            grad_scale,
            transposed,
            nesterov != 0,
            variance_adaptive != 0,
            bias_correction_inv,
        );
        grid::sync();

        let polar_rows = if transposed { desc.cols } else { desc.rows };
        let polar_cols = if transposed { desc.rows } else { desc.cols };
        unsafe {
            normalize_source_to_x(
                oriented.as_mut_ptr(),
                polar_x.as_mut_ptr(),
                polar_chunks.as_mut_ptr(),
                &mut WARP_SUMS,
                work,
                polar_rows,
                polar_cols,
                polar_rows,
                polar_cols,
                false,
            );
        }
    }

    #[kernel]
    pub fn muon_tma_momentum_orient_kernel(
        slots: &[MuonSlotDescriptor],
        mut oriented: DisjointSlice<f32>,
        mut polar_chunks: DisjointSlice<f32>,
        slot_index: u32,
        mu: f32,
        grad_scale: f32,
        nesterov: u32,
        variance_adaptive: u32,
        bias_correction_inv: f32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        let local_sumsq = momentum_orient(
            ptr_const(desc.grad),
            ptr_mut(desc.momentum),
            ptr_mut(desc.variance),
            oriented.as_mut_ptr(),
            WorkGrid::x_axis(),
            shape,
            mu,
            grad_scale,
            shape.polar_transposed(),
            nesterov != 0,
            variance_adaptive != 0,
            bias_correction_inv,
        );
        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp = tid / WARP_SIZE;
        let block_sumsq = unsafe { block_sum_shared_f32(&mut WARP_SUMS, local_sumsq, lane, warp) };
        if tid == 0 {
            unsafe {
                *polar_chunks.get_unchecked_mut(thread::blockIdx_x() as usize) = block_sumsq;
            }
        }
    }

    #[kernel]
    pub fn muon_tma_source_sumsq_chunks_kernel(
        source: &[f32],
        mut polar_chunks: DisjointSlice<f32>,
        matrix_len: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        unsafe {
            source_sumsq_chunks(
                source.as_ptr(),
                polar_chunks.as_mut_ptr(),
                &mut WARP_SUMS,
                WorkGrid::x_axis(),
                matrix_len,
            );
        }
    }

    #[kernel]
    pub fn muon_tma_reduce_source_norm_kernel(
        mut polar_chunks: DisjointSlice<f32>,
        chunk_count: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        unsafe {
            reduce_source_sumsq_chunks_to_inv_norm(
                polar_chunks.as_mut_ptr(),
                &mut WARP_SUMS,
                chunk_count,
                1,
            );
        }
    }

    #[kernel]
    #[cooperative_launch]
    pub fn muon_tma_reduce_source_norm_partials_kernel(
        mut polar_chunks: DisjointSlice<f32>,
        chunk_count: u32,
        chunks_per_partial: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp = tid / WARP_SIZE;
        let start = thread::blockIdx_x() * chunks_per_partial;
        let limit = start + chunks_per_partial;
        let end = if limit < chunk_count {
            limit
        } else {
            chunk_count
        };
        let mut local = 0.0;
        let mut chunk = start + tid;
        while chunk < end {
            local += read_f32(polar_chunks.as_mut_ptr(), chunk);
            chunk += thread::blockDim_x();
        }
        let partial = unsafe { block_sum_shared_f32(&mut WARP_SUMS, local, lane, warp) };
        if tid == 0 {
            unsafe {
                *polar_chunks.get_unchecked_mut(start as usize) = partial;
            }
        }
        grid::sync();

        if thread::blockIdx_x() == 0 {
            unsafe {
                reduce_source_sumsq_chunks_to_inv_norm(
                    polar_chunks.as_mut_ptr(),
                    &mut WARP_SUMS,
                    thread::gridDim_x(),
                    chunks_per_partial,
                );
            }
        }
    }

    #[kernel]
    pub fn muon_tma_scale_source_to_x_kernel(
        source: &[f32],
        mut polar_x: DisjointSlice<f32>,
        polar_chunks: &[f32],
        mut polar_x_chunk_amax: DisjointSlice<f32>,
        matrix_len: u32,
    ) {
        static mut CHUNK_AMAX: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;

        let inv_norm = polar_chunks[0];
        let chunk = thread::blockIdx_x();
        let thread = thread::threadIdx_x();
        let lane = thread & (WARP_SIZE - 1);
        let warp = thread / WARP_SIZE;
        let base = chunk * TENSOR_AMAX_VALUES_PER_BLOCK;
        let mut offset = thread * 2;
        let mut local_amax = 0.0;
        let out = polar_x.as_mut_ptr();
        while offset < TENSOR_AMAX_VALUES_PER_BLOCK {
            let index = base + offset;
            if index + 1 < matrix_len {
                let i = index as usize;
                let (source0, source1) = load_f32x2_global(source.as_ptr(), i);
                let value0 = source0 * inv_norm;
                let value1 = source1 * inv_norm;
                store_f32x2_global(out, i, value0, value1);
                local_amax = max_f32(local_amax, abs_f32(value0));
                local_amax = max_f32(local_amax, abs_f32(value1));
            } else if index < matrix_len {
                let value = source[index as usize] * inv_norm;
                unsafe { *out.add(index as usize) = value };
                local_amax = max_f32(local_amax, abs_f32(value));
            }
            offset += thread::blockDim_x() * 2;
        }
        block_max_store_f32!(
            CHUNK_AMAX,
            polar_x_chunk_amax[chunk],
            local_amax,
            lane,
            warp
        );
    }

    #[kernel]
    pub fn muon_tma_normuon_stats_kernel(
        slots: &[MuonSlotDescriptor],
        polar_update: &[f32],
        polar_bound_amax: &[f32],
        mut normuon_factors: DisjointSlice<f32>,
        mut normuon_chunks: DisjointSlice<f32>,
        mut hyperball_chunks: DisjointSlice<f32>,
        slot_index: u32,
        matrix_len: u32,
        polar_cols: u32,
        collect_hyperball_stats: u32,
        apply_polar_sqrt_bound: u32,
    ) {
        static mut RAW_SUMS: SharedArray<f32, NORMUON_MAX_WARPS_PER_BLOCK> = SharedArray::UNINIT;
        static mut SCALED_SUMS: SharedArray<f32, NORMUON_MAX_WARPS_PER_BLOCK> = SharedArray::UNINIT;
        static mut PARAMETER_SUMS: SharedArray<f32, NORMUON_MAX_WARPS_PER_BLOCK> =
            SharedArray::UNINIT;
        static mut DOT_SUMS: SharedArray<f32, NORMUON_MAX_WARPS_PER_BLOCK> = SharedArray::UNINIT;

        let block = thread::blockIdx_x();
        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp = tid / WARP_SIZE;
        let active_warps = thread::blockDim_x() / WARP_SIZE;
        let desc = slots[slot_index as usize];
        let polar_rows = matrix_len / polar_cols;
        // The final Polar step leaves the bound as a scalar for this path.
        // Apply it to the reductions before updating the variance EMA.
        let update_scale = polar_sqrt_bound_scale(polar_bound_amax[0], apply_polar_sqrt_bound);
        let update_scale_squared = update_scale * update_scale;

        if desc.rows == desc.cols {
            let mut raw_sumsq = 0.0;
            let mut parameter_sumsq = 0.0;
            let mut parameter_update_dot = 0.0;
            let mut inner_col = tid;
            while inner_col < polar_cols {
                let index = block * polar_cols + inner_col;
                let value = load_f32_global_read_only(polar_update.as_ptr(), index as usize);
                raw_sumsq = fma_f32(value, value, raw_sumsq);
                if collect_hyperball_stats != 0 {
                    let parameter =
                        load_f32_global_read_only(ptr_const(desc.z_master), index as usize);
                    parameter_sumsq = fma_f32(parameter, parameter, parameter_sumsq);
                    parameter_update_dot = fma_f32(parameter, value, parameter_update_dot);
                }
                inner_col += thread::blockDim_x();
            }
            if let Some((raw_total, _, parameter_total, dot_total)) = unsafe {
                block_sum_quad_leader_f32_for_warps(
                    &mut RAW_SUMS,
                    &mut SCALED_SUMS,
                    &mut PARAMETER_SUMS,
                    &mut DOT_SUMS,
                    active_warps,
                    raw_sumsq,
                    0.0,
                    parameter_sumsq,
                    parameter_update_dot,
                    lane,
                    warp,
                )
            } {
                let state = ptr_mut::<f32>(desc.second_momentum);
                let old = unsafe { *state.add(block as usize) };
                let raw_total = raw_total * update_scale_squared;
                let mean = raw_total / polar_cols as f32;
                let next = NORMUON_BETA2 * old + (1.0 - NORMUON_BETA2) * mean;
                let factor = 1.0 / sqrt_f32(max_f32(next, NORMUON_EPSILON));
                let block_count = thread::gridDim_x();
                unsafe {
                    *state.add(block as usize) = next;
                    *normuon_factors.as_mut_ptr().add(block as usize) = factor;
                    *normuon_chunks.as_mut_ptr().add(block as usize) = raw_total;
                    *normuon_chunks
                        .as_mut_ptr()
                        .add((block_count + block) as usize) = raw_total * factor * factor;
                    if collect_hyperball_stats != 0 {
                        *hyperball_chunks.as_mut_ptr().add(block as usize) = parameter_total;
                        *hyperball_chunks
                            .as_mut_ptr()
                            .add((block_count + block) as usize) =
                            dot_total * update_scale * factor;
                    }
                }
            }
        } else {
            let col = block * active_warps + warp;
            let mut raw_sumsq = 0.0;
            let mut scaled_sumsq = 0.0;
            let mut parameter_sumsq = 0.0;
            let mut parameter_update_dot = 0.0;
            if col < polar_cols {
                let mut row = lane;
                while row < polar_rows {
                    let update_index = row * polar_cols + col;
                    let value =
                        load_f32_global_read_only(polar_update.as_ptr(), update_index as usize);
                    raw_sumsq = fma_f32(value, value, raw_sumsq);
                    if collect_hyperball_stats != 0 {
                        let parameter_index = if desc.rows > desc.cols {
                            col * polar_rows + row
                        } else {
                            update_index
                        };
                        let parameter = load_f32_global_read_only(
                            ptr_const(desc.z_master),
                            parameter_index as usize,
                        );
                        parameter_sumsq = fma_f32(parameter, parameter, parameter_sumsq);
                        parameter_update_dot = fma_f32(parameter, value, parameter_update_dot);
                    }
                    row += WARP_SIZE;
                }
                raw_sumsq = warp_sum_f32(raw_sumsq);
                parameter_sumsq = warp_sum_f32(parameter_sumsq);
                parameter_update_dot = warp_sum_f32(parameter_update_dot);
                if lane == 0 {
                    let state = ptr_mut::<f32>(desc.second_momentum);
                    let old = unsafe { *state.add(col as usize) };
                    raw_sumsq *= update_scale_squared;
                    let mean = raw_sumsq / polar_rows as f32;
                    let next = NORMUON_BETA2 * old + (1.0 - NORMUON_BETA2) * mean;
                    let factor = 1.0 / sqrt_f32(max_f32(next, NORMUON_EPSILON));
                    unsafe {
                        *state.add(col as usize) = next;
                        *normuon_factors.as_mut_ptr().add(col as usize) = factor;
                    }
                    scaled_sumsq = raw_sumsq * factor * factor;
                    parameter_update_dot *= update_scale * factor;
                } else {
                    raw_sumsq = 0.0;
                    parameter_sumsq = 0.0;
                    parameter_update_dot = 0.0;
                }
            }

            if let Some((raw_total, scaled_total, parameter_total, dot_total)) = unsafe {
                block_sum_quad_leader_f32_for_warps(
                    &mut RAW_SUMS,
                    &mut SCALED_SUMS,
                    &mut PARAMETER_SUMS,
                    &mut DOT_SUMS,
                    active_warps,
                    raw_sumsq,
                    scaled_sumsq,
                    parameter_sumsq,
                    parameter_update_dot,
                    lane,
                    warp,
                )
            } {
                let block_count = thread::gridDim_x();
                unsafe {
                    *normuon_chunks.as_mut_ptr().add(block as usize) = raw_total;
                    *normuon_chunks
                        .as_mut_ptr()
                        .add((block_count + block) as usize) = scaled_total;
                    if collect_hyperball_stats != 0 {
                        *hyperball_chunks.as_mut_ptr().add(block as usize) = parameter_total;
                        *hyperball_chunks
                            .as_mut_ptr()
                            .add((block_count + block) as usize) = dot_total;
                    }
                }
            }
        }
    }

    #[kernel]
    pub fn muon_tma_normuon_reduce_scale_kernel(
        mut normuon_chunks: DisjointSlice<f32>,
        chunk_count: u32,
    ) {
        static mut RAW_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut SCALED_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp = tid / WARP_SIZE;
        let mut raw_sumsq = 0.0;
        let mut scaled_sumsq = 0.0;
        let chunks = normuon_chunks.as_mut_ptr();
        let mut chunk = tid;
        while chunk < chunk_count {
            raw_sumsq += read_f32(chunks, chunk);
            scaled_sumsq += read_f32(chunks, chunk_count + chunk);
            chunk += thread::blockDim_x();
        }
        let raw_total = unsafe { block_sum_shared_f32(&mut RAW_SUMS, raw_sumsq, lane, warp) };
        let scaled_total =
            unsafe { block_sum_shared_f32(&mut SCALED_SUMS, scaled_sumsq, lane, warp) };
        if tid == 0 {
            unsafe {
                *normuon_chunks.as_mut_ptr() =
                    sqrt_f32(raw_total / max_f32(scaled_total, NORMUON_EPSILON));
                *normuon_chunks.as_mut_ptr().add(1) =
                    sqrt_f32(max_f32(scaled_total, NORMUON_EPSILON));
            }
        }
    }

    #[kernel]
    pub fn muon_tma_hyperball_reduce_parameter_stats_kernel(
        mut hyperball_chunks: DisjointSlice<f32>,
        chunk_count: u32,
    ) {
        static mut PARAMETER_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;
        static mut DOT_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        unsafe {
            reduce_parameter_stats(
                hyperball_chunks.as_mut_ptr(),
                &mut PARAMETER_SUMS,
                &mut DOT_SUMS,
                chunk_count,
            );
        }
    }

    #[kernel]
    pub fn muon_tma_hyperball_project_chunks_kernel(
        slots: &[MuonSlotDescriptor],
        symexp_lin_slots: &[SymExpLinSlotDescriptor],
        polar_update: &[f32],
        polar_bound_amax: &[f32],
        mut polar_chunks: DisjointSlice<f32>,
        normuon_factors: &[f32],
        normuon_chunks: &[f32],
        hyperball_chunks: &[f32],
        qk_clip_factors: &[f32],
        slot_index: u32,
        learning_rate: f32,
        average_coefficient: f32,
        schedule_beta: f32,
        symexp_lin_beta: f32,
        use_schedule_free: u32,
        apply_polar_sqrt_bound: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let symexp_lin = symexp_lin_scalars(
            symexp_lin_slots[slot_index as usize],
            schedule_beta,
            symexp_lin_beta,
        );
        let work = WorkGrid::x_axis();
        let radius = hyperball_chunks[0];
        let parameter_update_dot = hyperball_chunks[1];
        let update_norm = max_f32(normuon_chunks[1], NORMUON_EPSILON);
        let step_scale = learning_rate * desc.learning_rate_multiplier * radius / update_norm;
        let candidate_sumsq = max_f32(
            radius * radius - 2.0 * step_scale * parameter_update_dot
                + step_scale * step_scale * update_norm * update_norm,
            NORMUON_EPSILON,
        );
        let projection_scale = radius / sqrt_f32(candidate_sumsq);
        let update_scale = polar_sqrt_bound_scale(polar_bound_amax[0], apply_polar_sqrt_bound);

        unsafe {
            project_update_and_average_chunks(
                polar_update.as_ptr(),
                ptr_mut(desc.grad),
                ptr_mut(desc.z_master),
                ptr_mut(desc.x_master),
                normuon_factors.as_ptr(),
                polar_chunks.as_mut_ptr(),
                desc.rows,
                desc.cols,
                step_scale * update_scale,
                projection_scale,
                average_coefficient,
                schedule_beta,
                symexp_lin,
                use_schedule_free != 0,
                QkClip::new(desc, qk_clip_factors.as_ptr()),
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                work,
            );
        }
    }

    #[kernel]
    pub fn muon_tma_hyperball_project_transposed_tiles_kernel(
        slots: &[MuonSlotDescriptor],
        symexp_lin_slots: &[SymExpLinSlotDescriptor],
        polar_update: &[f32],
        polar_bound_amax: &[f32],
        mut polar_chunks: DisjointSlice<f32>,
        normuon_factors: &[f32],
        normuon_chunks: &[f32],
        hyperball_chunks: &[f32],
        qk_clip_factors: &[f32],
        slot_index: u32,
        learning_rate: f32,
        average_coefficient: f32,
        schedule_beta: f32,
        symexp_lin_beta: f32,
        use_schedule_free: u32,
        apply_polar_sqrt_bound: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;
        static mut TRANSPOSE_TILE: SharedArray<f32, HYPERBALL_TRANSPOSE_TILE_ELEMS> =
            SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let symexp_lin = symexp_lin_scalars(
            symexp_lin_slots[slot_index as usize],
            schedule_beta,
            symexp_lin_beta,
        );
        let work = WorkGrid::x_axis();
        let radius = hyperball_chunks[0];
        let parameter_update_dot = hyperball_chunks[1];
        let update_norm = max_f32(normuon_chunks[1], NORMUON_EPSILON);
        let step_scale = learning_rate * desc.learning_rate_multiplier * radius / update_norm;
        let candidate_sumsq = max_f32(
            radius * radius - 2.0 * step_scale * parameter_update_dot
                + step_scale * step_scale * update_norm * update_norm,
            NORMUON_EPSILON,
        );
        let projection_scale = radius / sqrt_f32(candidate_sumsq);
        let update_scale = polar_sqrt_bound_scale(polar_bound_amax[0], apply_polar_sqrt_bound);

        unsafe {
            project_transposed_update_and_average_tiles(
                polar_update.as_ptr(),
                ptr_mut(desc.grad),
                ptr_mut(desc.z_master),
                ptr_mut(desc.x_master),
                normuon_factors.as_ptr(),
                polar_chunks.as_mut_ptr(),
                desc.rows,
                desc.cols,
                step_scale * update_scale,
                projection_scale,
                average_coefficient,
                schedule_beta,
                symexp_lin,
                use_schedule_free != 0,
                QkClip::new(desc, qk_clip_factors.as_ptr()),
                &mut TRANSPOSE_TILE,
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                work,
            );
        }
    }

    #[kernel]
    #[cooperative_launch]
    pub fn muon_tma_finish_update_kernel(
        slots: &[MuonSlotDescriptor],
        symexp_lin_slots: &[SymExpLinSlotDescriptor],
        polar_update: &[f32],
        polar_bound_amax: &[f32],
        mut polar_chunks: DisjointSlice<f32>,
        normuon_factors: &[f32],
        normuon_chunks: &[f32],
        slot_index: u32,
        learning_rate: f32,
        weight_decay: f32,
        average_coefficient: f32,
        schedule_beta: f32,
        symexp_lin_beta: f32,
        apply_polar_sqrt_bound: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let symexp_lin = symexp_lin_scalars(
            symexp_lin_slots[slot_index as usize],
            schedule_beta,
            symexp_lin_beta,
        );
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        let len = shape.len();
        let work = WorkGrid::x_axis();
        let scalars = MuonUpdateScalars {
            mu: 0.0,
            grad_scale: 1.0,
            learning_rate: learning_rate * desc.learning_rate_multiplier,
            weight_decay,
            average_coefficient,
            iterations: 0,
        };
        let polar_update_scale =
            polar_sqrt_bound_scale(polar_bound_amax[0], apply_polar_sqrt_bound);

        unsafe {
            update_master_chunks(
                polar_update.as_ptr(),
                ptr_mut(desc.grad),
                ptr_mut(desc.z_master),
                ptr_mut(desc.x_master),
                ptr_mut(desc.momentum),
                ptr_mut(desc.variance),
                polar_chunks.as_mut_ptr(),
                normuon_factors.as_ptr(),
                normuon_chunks[0],
                core::ptr::null(),
                u32::MAX,
                0,
                shape.rows,
                shape.cols,
                len,
                shape.master_transposed(),
                polar_update_scale,
                scalars.learning_rate,
                scalars.weight_decay,
                scalars.average_coefficient,
                schedule_beta,
                symexp_lin,
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                work,
            );
        }
        grid::sync();

        unsafe {
            quantize_updated_master(
                ptr_const(desc.x_master),
                polar_chunks.as_mut_ptr(),
                ptr_mut(desc.schedule_amax),
                ptr_mut(desc.bytes),
                ptr_mut(desc.scales),
                ptr_mut(desc.global_scale),
                len,
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                work,
            );
        }
    }

    #[kernel]
    pub fn muon_tma_update_master_chunks_kernel(
        slots: &[MuonSlotDescriptor],
        symexp_lin_slots: &[SymExpLinSlotDescriptor],
        polar_update: &[f32],
        polar_bound_amax: &[f32],
        mut polar_chunks: DisjointSlice<f32>,
        normuon_factors: &[f32],
        normuon_chunks: &[f32],
        qk_clip_factors: &[f32],
        slot_index: u32,
        learning_rate: f32,
        weight_decay: f32,
        average_coefficient: f32,
        schedule_beta: f32,
        symexp_lin_beta: f32,
        apply_polar_sqrt_bound: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let symexp_lin = symexp_lin_scalars(
            symexp_lin_slots[slot_index as usize],
            schedule_beta,
            symexp_lin_beta,
        );
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        let polar_update_scale =
            polar_sqrt_bound_scale(polar_bound_amax[0], apply_polar_sqrt_bound);

        unsafe {
            update_master_chunks(
                polar_update.as_ptr(),
                ptr_mut(desc.grad),
                ptr_mut(desc.z_master),
                ptr_mut(desc.x_master),
                ptr_mut(desc.momentum),
                ptr_mut(desc.variance),
                polar_chunks.as_mut_ptr(),
                normuon_factors.as_ptr(),
                normuon_chunks[0],
                qk_clip_factors.as_ptr(),
                desc.qk_clip_factor_offset,
                desc.qk_clip_head_dim,
                shape.rows,
                shape.cols,
                shape.len(),
                shape.master_transposed(),
                polar_update_scale,
                learning_rate * desc.learning_rate_multiplier,
                weight_decay,
                average_coefficient,
                schedule_beta,
                symexp_lin,
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                WorkGrid::x_axis(),
            );
        }
    }

    #[kernel]
    pub fn muon_tma_sign_update_master_chunks_kernel(
        slots: &[MuonSlotDescriptor],
        symexp_lin_slots: &[SymExpLinSlotDescriptor],
        mut update_chunks: DisjointSlice<f32>,
        qk_clip_factors: &[f32],
        slot_index: u32,
        mu: f32,
        grad_scale: f32,
        variance_adaptive: u32,
        learning_rate: f32,
        weight_decay: f32,
        average_coefficient: f32,
        schedule_beta: f32,
        symexp_lin_beta: f32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let desc = slots[slot_index as usize];
        let symexp_lin = symexp_lin_scalars(
            symexp_lin_slots[slot_index as usize],
            schedule_beta,
            symexp_lin_beta,
        );
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        unsafe {
            update_sign_master_chunks(
                ptr_mut(desc.grad),
                ptr_mut(desc.z_master),
                ptr_mut(desc.x_master),
                ptr_mut(desc.momentum),
                ptr_mut(desc.variance),
                update_chunks.as_mut_ptr(),
                qk_clip_factors.as_ptr(),
                desc.qk_clip_factor_offset,
                desc.qk_clip_head_dim,
                shape.cols,
                shape.len(),
                mu,
                grad_scale,
                variance_adaptive != 0,
                learning_rate * desc.learning_rate_multiplier,
                weight_decay,
                average_coefficient,
                schedule_beta,
                symexp_lin,
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                WorkGrid::x_axis(),
            );
        }
    }

    #[kernel]
    pub fn muon_tma_reduce_update_amax_kernel(
        slots: &[MuonSlotDescriptor],
        polar_chunks: &[f32],
        slot_index: u32,
        chunk_count: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp_in_block = tid / WARP_SIZE;
        let chunks = polar_chunks.as_ptr();
        let schedule_chunks = unsafe { chunks.add(chunk_count as usize) };
        let mut chunk = tid;
        let mut local_master_amax = 0.0;
        let mut local_schedule_amax = 0.0;
        while chunk < chunk_count {
            local_master_amax = max_f32(local_master_amax, read_f32(chunks, chunk));
            local_schedule_amax = max_f32(local_schedule_amax, read_f32(schedule_chunks, chunk));
            chunk += thread::blockDim_x();
        }
        if let Some((master_amax, schedule_amax)) = unsafe {
            crate::block_reduce::block_max_pair_leader_f32(
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                local_master_amax,
                local_schedule_amax,
                lane,
                warp_in_block,
            )
        } {
            let desc = slots[slot_index as usize];
            unsafe {
                *ptr_mut::<f32>(desc.global_scale) = four_six_global_scale(master_amax, 1.0);
                *ptr_mut::<f32>(desc.schedule_amax) = schedule_amax;
            }
        }
    }

    #[kernel]
    #[cooperative_launch]
    pub fn muon_tma_reduce_update_amax_partials_kernel(
        slots: &[MuonSlotDescriptor],
        mut polar_chunks: DisjointSlice<f32>,
        slot_index: u32,
        chunk_count: u32,
        chunks_per_partial: u32,
    ) {
        static mut WARP_SUMS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> = SharedArray::UNINIT;
        static mut WARP_MAX_PAIRS: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
            SharedArray::UNINIT;

        let tid = thread::threadIdx_x();
        let lane = tid & (WARP_SIZE - 1);
        let warp = tid / WARP_SIZE;
        let start = thread::blockIdx_x() * chunks_per_partial;
        let limit = start + chunks_per_partial;
        let end = if limit < chunk_count {
            limit
        } else {
            chunk_count
        };
        let schedule_offset = chunk_count as usize;
        let mut local_master_amax = 0.0;
        let mut local_schedule_amax = 0.0;
        let mut chunk = start + tid;
        while chunk < end {
            local_master_amax = max_f32(local_master_amax, unsafe {
                *polar_chunks.as_mut_ptr().add(chunk as usize)
            });
            local_schedule_amax = max_f32(local_schedule_amax, unsafe {
                *polar_chunks
                    .as_mut_ptr()
                    .add(schedule_offset + chunk as usize)
            });
            chunk += thread::blockDim_x();
        }
        if let Some((master_amax, schedule_amax)) = unsafe {
            crate::block_reduce::block_max_pair_leader_f32(
                &mut WARP_SUMS,
                &mut WARP_MAX_PAIRS,
                local_master_amax,
                local_schedule_amax,
                lane,
                warp,
            )
        } {
            unsafe {
                *polar_chunks.get_unchecked_mut(start as usize) = master_amax;
                *polar_chunks.get_unchecked_mut(schedule_offset + start as usize) = schedule_amax;
            }
        }
        grid::sync();

        if thread::blockIdx_x() == 0 {
            let chunks = polar_chunks.as_mut_ptr();
            let schedule_chunks = unsafe { chunks.add(schedule_offset) };
            let mut partial = tid;
            let mut local_master_amax = 0.0;
            let mut local_schedule_amax = 0.0;
            while partial < thread::gridDim_x() {
                let index = partial * chunks_per_partial;
                local_master_amax = max_f32(local_master_amax, read_f32(chunks, index));
                local_schedule_amax =
                    max_f32(local_schedule_amax, read_f32(schedule_chunks, index));
                partial += thread::blockDim_x();
            }
            if let Some((master_amax, schedule_amax)) = unsafe {
                crate::block_reduce::block_max_pair_leader_f32(
                    &mut WARP_SUMS,
                    &mut WARP_MAX_PAIRS,
                    local_master_amax,
                    local_schedule_amax,
                    lane,
                    warp,
                )
            } {
                let desc = slots[slot_index as usize];
                unsafe {
                    *ptr_mut::<f32>(desc.global_scale) = four_six_global_scale(master_amax, 1.0);
                    *ptr_mut::<f32>(desc.schedule_amax) = schedule_amax;
                }
            }
        }
    }

    #[kernel]
    pub fn muon_tma_encode_updated_master_kernel(slots: &[MuonSlotDescriptor], slot_index: u32) {
        let desc = slots[slot_index as usize];
        let shape = MuonMatrixShape {
            rows: desc.rows,
            cols: desc.cols,
        };
        encode_four_six(
            ptr_const(desc.x_master),
            ptr_mut(desc.bytes),
            ptr_mut(desc.scales),
            ptr_mut(desc.global_scale),
            shape.len(),
            WorkGrid::x_axis(),
        );
    }
}

#[inline(always)]
fn ptr_const<T>(ptr: u64) -> *const T {
    ptr as usize as *const T
}

#[inline(always)]
fn ptr_mut<T>(ptr: u64) -> *mut T {
    ptr as usize as *mut T
}
