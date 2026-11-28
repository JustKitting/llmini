use std::sync::Arc;

use std::mem::size_of;

use cuda_core::{CudaModule, CudaStream, DeviceBuffer, DriverError, memory};
use cuda_device::{DisjointSlice, SharedArray, cuda_module, kernel, thread, warp};

use crate::atomic::atomic_add_f32;
use crate::block_reduce::block_max_pair_shared_f32;
use crate::float_ptx::{abs_f32, max_f32};
use crate::launch::{grid_x_config, linear_config};
use crate::layer_norm_utils::{f16_column, nvfp4_column};
use crate::nvfp4::Nvfp4DeviceTensor;
use crate::nvfp4_quant::kernels::four_six::helpers::{
    GROUP_SIZE, GROUP_THREADS, activation_grid_group_scale, four_six_global_scale, four_six_lane,
    store_four_six_payload_word,
};
use crate::position::{DocumentPositions, PAD_POSITION, document_length, document_position};
use crate::warp_reduce::thread_lane_warp;

const THREADS_PER_BLOCK: u32 = 256;
const WARP_SIZE: u32 = 32;
const WARPS_PER_BLOCK: u32 = THREADS_PER_BLOCK / WARP_SIZE;
const CANON_KERNEL_SIZE: u32 = 4;
const WEIGHT_ROW_PARTITIONS: u32 = 16;
const WEIGHT_ROWS_PER_WARP: u32 = 8;
const WEIGHT_ROWS_PER_PARTITION: u32 = WARPS_PER_BLOCK * WEIGHT_ROWS_PER_WARP;
const WEIGHT_ROW_STRIDE: u32 = WEIGHT_ROWS_PER_PARTITION * WEIGHT_ROW_PARTITIONS;
const CANON_QUANT_MAX_WIDTH: usize = 2048;
const CANON_QUANT_ROWS_PER_BLOCK: u32 = 2;
const CANON_QUANT_ROW_STRIDE: usize = CANON_QUANT_MAX_WIDTH + CANON_QUANT_MAX_WIDTH / GROUP_SIZE;
const CANON_QUANT_ROWS_ELEMS: usize = CANON_QUANT_ROWS_PER_BLOCK as usize * CANON_QUANT_ROW_STRIDE;

#[inline(always)]
fn canon_quant_shared_index(col: usize) -> usize {
    col + col / GROUP_SIZE
}

macro_rules! launch_canon {
    ($module:expr, $legacy:ident, $documents:ident, $positions:expr, $stream:expr, $config:expr; $($arg:expr),+ $(,)?) => {{
        if let Some(positions) = $positions {
            $module.$documents($stream, $config, $($arg,)+ positions)
        } else {
            $module.$legacy($stream, $config, $($arg),+)
        }
    }};
}

pub struct CanonForwardArgs<'a, 'out> {
    pub stream: &'a CudaStream,
    pub input: &'a DeviceBuffer<f32>,
    pub weight: &'a DeviceBuffer<f32>,
    pub output: &'out mut DeviceBuffer<f32>,
    pub row_count: u32,
    pub seq_len: u32,
    pub width: u32,
}

pub struct CanonQuantizeArgs<'a, 'out> {
    pub stream: &'a CudaStream,
    pub input: &'a DeviceBuffer<f32>,
    pub weight: &'a DeviceBuffer<f32>,
    pub amax: &'out mut DeviceBuffer<f32>,
    pub out_fp4: &'out mut DeviceBuffer<u8>,
    pub out_scales: &'out mut DeviceBuffer<u8>,
    pub out_global_scale: &'out mut DeviceBuffer<f32>,
    pub row_count: u32,
    pub seq_len: u32,
    pub width: u32,
}

pub struct CanonBackwardArgs<'a, 'out> {
    pub stream: &'a CudaStream,
    pub residual_f16: &'a DeviceBuffer<u16>,
    pub mean: &'a DeviceBuffer<f32>,
    pub inv_std: &'a DeviceBuffer<f32>,
    pub norm_weight: Nvfp4DeviceTensor<'a>,
    pub norm_bias: Nvfp4DeviceTensor<'a>,
    pub canon_weight: &'a DeviceBuffer<f32>,
    pub d_output: &'a DeviceBuffer<f32>,
    pub d_input: &'out mut DeviceBuffer<f32>,
    pub d_weight: &'out mut DeviceBuffer<f32>,
    pub row_count: u32,
    pub seq_len: u32,
    pub width: u32,
    pub norm_output_scale: f32,
}

pub struct CanonModule {
    module: kernels::LoadedModule,
}

impl CanonModule {
    pub fn from_module(module: Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self {
            module: kernels::from_module(module)?,
        })
    }

    pub fn forward(&self, args: CanonForwardArgs<'_, '_>) -> Result<(), DriverError> {
        self.forward_impl(args, None)
    }

    pub fn forward_documents(
        &self,
        args: CanonForwardArgs<'_, '_>,
        positions: &DocumentPositions,
    ) -> Result<(), DriverError> {
        self.forward_impl(args, Some(positions))
    }

    fn forward_impl(
        &self,
        args: CanonForwardArgs<'_, '_>,
        positions: Option<&DocumentPositions>,
    ) -> Result<(), DriverError> {
        let element_count = args.row_count * args.width;
        assert!(args.input.len() >= element_count as usize);
        assert!(args.weight.len() >= (args.width * CANON_KERNEL_SIZE) as usize);
        assert!(args.output.len() >= element_count as usize);
        assert!(args.seq_len > 0);
        assert_eq!(args.row_count % args.seq_len, 0);

        let positions = positions
            .map(|p| p.bind(args.stream, args.row_count, args.seq_len))
            .transpose()?;
        launch_canon!(
            self.module, canon_forward_f32_kernel, canon_forward_documents_f32_kernel, positions,
            args.stream,
            linear_config(element_count, THREADS_PER_BLOCK);
            args.input,
            args.weight,
            args.output,
            args.row_count,
            args.seq_len,
            args.width,
        )
    }

    pub fn forward_quantized(&self, args: CanonQuantizeArgs<'_, '_>) -> Result<(), DriverError> {
        self.forward_quantized_impl(args, None)
    }

    pub fn forward_quantized_documents(
        &self,
        args: CanonQuantizeArgs<'_, '_>,
        positions: &DocumentPositions,
    ) -> Result<(), DriverError> {
        self.forward_quantized_impl(args, Some(positions))
    }

    fn forward_quantized_impl(
        &self,
        args: CanonQuantizeArgs<'_, '_>,
        positions: Option<&DocumentPositions>,
    ) -> Result<(), DriverError> {
        let element_count = args.row_count * args.width;
        assert!(args.input.len() >= element_count as usize);
        assert!(args.weight.len() >= (args.width * CANON_KERNEL_SIZE) as usize);
        assert!(args.amax.len() >= args.row_count as usize);
        assert!(args.out_fp4.len() >= element_count as usize / 2);
        assert!(
            args.out_scales.len()
                >= crate::nvfp4::csf::rowwise_encoded_len(
                    args.row_count as usize,
                    args.width as usize
                )
        );
        assert!(args.out_global_scale.len() >= args.row_count as usize);
        assert!(args.seq_len > 0);
        assert_eq!(args.row_count % args.seq_len, 0);
        assert!(args.width as usize <= CANON_QUANT_MAX_WIDTH);
        assert!(args.width.is_multiple_of(GROUP_SIZE as u32));

        let positions = positions
            .map(|p| p.bind(args.stream, args.row_count, args.seq_len))
            .transpose()?;
        launch_canon!(
            self.module, canon_forward_quantized_f32_kernel, canon_forward_quantized_documents_f32_kernel,
            positions,
            args.stream,
            grid_x_config(
                args.row_count.div_ceil(CANON_QUANT_ROWS_PER_BLOCK),
                THREADS_PER_BLOCK,
            );
            args.input,
            args.weight,
            args.amax,
            args.out_fp4,
            args.out_scales,
            args.out_global_scale,
            args.row_count,
            args.seq_len,
            args.width,
        )
    }

    pub fn backward(&self, args: CanonBackwardArgs<'_, '_>) -> Result<(), DriverError> {
        self.backward_impl(args, None)
    }

    pub fn backward_documents(
        &self,
        args: CanonBackwardArgs<'_, '_>,
        positions: &DocumentPositions,
    ) -> Result<(), DriverError> {
        self.backward_impl(args, Some(positions))
    }

    fn backward_impl(
        &self,
        args: CanonBackwardArgs<'_, '_>,
        positions: Option<&DocumentPositions>,
    ) -> Result<(), DriverError> {
        let element_count = args.row_count * args.width;
        let weight_count = args.width * CANON_KERNEL_SIZE;
        assert!(args.residual_f16.len() >= element_count as usize);
        assert!(args.mean.len() >= args.row_count as usize);
        assert!(args.inv_std.len() >= args.row_count as usize);
        assert!(args.canon_weight.len() >= weight_count as usize);
        assert!(args.d_output.len() >= element_count as usize);
        assert!(args.d_input.len() >= element_count as usize);
        assert!(args.d_weight.len() >= weight_count as usize);
        assert!(args.seq_len > 0);
        assert_eq!(args.row_count % args.seq_len, 0);

        let positions = positions
            .map(|p| p.bind(args.stream, args.row_count, args.seq_len))
            .transpose()?;
        unsafe {
            memory::memset_d8_async(
                args.d_weight.cu_deviceptr(),
                0,
                weight_count as usize * size_of::<f32>(),
                args.stream.cu_stream(),
            )?;
        }
        launch_canon!(
            self.module, canon_backward_weight_f32_kernel, canon_backward_documents_f32_kernel,
            positions,
            args.stream,
            grid_x_config(
                args.width.div_ceil(WARP_SIZE) * WEIGHT_ROW_PARTITIONS,
                THREADS_PER_BLOCK,
            );
            args.residual_f16,
            args.mean,
            args.inv_std,
            args.norm_weight.bytes,
            args.norm_weight.scales,
            args.norm_bias.bytes,
            args.norm_bias.scales,
            args.norm_weight.global_scale,
            args.norm_bias.global_scale,
            args.d_output,
            args.canon_weight,
            args.d_input,
            args.d_weight,
            args.row_count,
            args.seq_len,
            args.width,
            args.norm_output_scale,
        )
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    static mut WEIGHT_0_PARTIALS: SharedArray<f32, { THREADS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;
    static mut WEIGHT_1_PARTIALS: SharedArray<f32, { THREADS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;
    static mut WEIGHT_2_PARTIALS: SharedArray<f32, { THREADS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;
    static mut WEIGHT_3_PARTIALS: SharedArray<f32, { THREADS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;
    static mut CANON_QUANT_ROWS: SharedArray<f32, CANON_QUANT_ROWS_ELEMS> = SharedArray::UNINIT;
    static mut CANON_QUANT_AMAX_0: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;
    static mut CANON_QUANT_AMAX_1: SharedArray<f32, { WARPS_PER_BLOCK as usize }> =
        SharedArray::UNINIT;

    #[inline(always)]
    fn position(row: u32, seq_len: u32, documents: Option<&[u32]>) -> u32 {
        if let Some(documents) = documents {
            document_position(documents, row)
        } else {
            row % seq_len
        }
    }

    #[kernel]
    pub fn canon_forward_f32_kernel(
        input: &[f32],
        weight: &[f32],
        output: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
    ) {
        forward_body(input, weight, output, row_count, seq_len, width, None);
    }

    #[kernel]
    pub fn canon_forward_documents_f32_kernel(
        input: &[f32],
        weight: &[f32],
        output: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        documents: &[u32],
    ) {
        forward_body(
            input,
            weight,
            output,
            row_count,
            seq_len,
            width,
            Some(documents),
        );
    }

    #[inline(always)]
    fn forward_body(
        input: &[f32],
        weight: &[f32],
        mut output: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        documents: Option<&[u32]>,
    ) {
        let index = thread::blockIdx_x() * THREADS_PER_BLOCK + thread::threadIdx_x();
        let element_count = row_count * width;
        if index >= element_count {
            return;
        }

        let row = index / width;
        let col = index % width;
        let position = position(row, seq_len, documents);
        if position == PAD_POSITION {
            unsafe { *output.get_unchecked_mut(index as usize) = 0.0 };
            return;
        }
        let row_base = row as usize * width as usize;
        let weight_base = col as usize * CANON_KERNEL_SIZE as usize;
        let mut value = input[row_base + col as usize];
        let mut lag = 0;
        while lag < CANON_KERNEL_SIZE {
            if lag <= position {
                let source_row = row - lag;
                let source = input[source_row as usize * width as usize + col as usize];
                value += weight[weight_base + lag as usize] * source;
            }
            lag += 1;
        }

        unsafe {
            *output.get_unchecked_mut(index as usize) = value;
        }
    }

    #[kernel]
    pub fn canon_forward_quantized_f32_kernel(
        input: &[f32],
        weight: &[f32],
        amax: DisjointSlice<f32>,
        out_fp4: DisjointSlice<u8>,
        out_scales: DisjointSlice<u8>,
        out_global_scale: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
    ) {
        forward_quantized_body(
            input,
            weight,
            amax,
            out_fp4,
            out_scales,
            out_global_scale,
            row_count,
            seq_len,
            width,
            None,
        );
    }

    #[kernel]
    pub fn canon_forward_quantized_documents_f32_kernel(
        input: &[f32],
        weight: &[f32],
        amax: DisjointSlice<f32>,
        out_fp4: DisjointSlice<u8>,
        out_scales: DisjointSlice<u8>,
        out_global_scale: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        documents: &[u32],
    ) {
        forward_quantized_body(
            input,
            weight,
            amax,
            out_fp4,
            out_scales,
            out_global_scale,
            row_count,
            seq_len,
            width,
            Some(documents),
        );
    }

    #[inline(always)]
    fn forward_quantized_body(
        input: &[f32],
        weight: &[f32],
        mut amax: DisjointSlice<f32>,
        mut out_fp4: DisjointSlice<u8>,
        mut out_scales: DisjointSlice<u8>,
        mut out_global_scale: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        documents: Option<&[u32]>,
    ) {
        let row_0 = thread::blockIdx_x() * CANON_QUANT_ROWS_PER_BLOCK;
        let row_1 = row_0 + 1;
        let (thread_id, lane, warp_in_block) = thread_lane_warp();
        if row_0 >= row_count {
            return;
        }

        let has_row_1 = row_1 < row_count;
        let position_0 = position(row_0, seq_len, documents);
        let position_1 = if has_row_1 {
            position(row_1, seq_len, documents)
        } else {
            PAD_POSITION
        };
        let active_0 = position_0 != PAD_POSITION;
        let active_1 = position_1 != PAD_POSITION;
        let row_base_0 = row_0 as usize * width as usize;
        let row_base_1 = row_1 as usize * width as usize;
        let mut local_amax_0 = 0.0f32;
        let mut local_amax_1 = 0.0f32;
        let mut col = thread_id;
        while col < width {
            let weight_base = col as usize * CANON_KERNEL_SIZE as usize;
            let weight_0 = weight[weight_base];
            let weight_1 = weight[weight_base + 1];
            let weight_2 = weight[weight_base + 2];
            let weight_3 = weight[weight_base + 3];
            let col_usize = col as usize;
            let input_0 = if active_0 {
                input[row_base_0 + col_usize]
            } else {
                0.0
            };
            let mut value_0 = input_0;
            value_0 += weight_0 * input_0;

            let input_m1 = if active_0 && position_0 >= 1 {
                input[row_base_0 - width as usize + col_usize]
            } else {
                0.0
            };
            if active_0 && position_0 >= 1 {
                value_0 += weight_1 * input_m1;
            }
            let input_m2 = if active_0 && position_0 >= 2 {
                input[row_base_0 - 2 * width as usize + col_usize]
            } else {
                0.0
            };
            if active_0 && position_0 >= 2 {
                value_0 += weight_2 * input_m2;
            }
            if active_0 && position_0 >= 3 {
                let input_m3 = input[row_base_0 - 3 * width as usize + col_usize];
                value_0 += weight_3 * input_m3;
            }

            let shared_col = canon_quant_shared_index(col_usize);
            unsafe {
                CANON_QUANT_ROWS[shared_col] = value_0;
            }
            local_amax_0 = max_f32(local_amax_0, abs_f32(value_0));

            if has_row_1 {
                let input_1 = if active_1 {
                    input[row_base_1 + col_usize]
                } else {
                    0.0
                };
                let mut value_1 = input_1;
                value_1 += weight_0 * input_1;
                if active_1 && position_1 >= 1 {
                    value_1 += weight_1 * input_0;
                }
                if active_1 && position_1 >= 2 {
                    value_1 += weight_2 * input_m1;
                }
                if active_1 && position_1 >= 3 {
                    value_1 += weight_3 * input_m2;
                }
                unsafe {
                    CANON_QUANT_ROWS[CANON_QUANT_ROW_STRIDE + shared_col] = value_1;
                }
                local_amax_1 = max_f32(local_amax_1, abs_f32(value_1));
            }
            col += THREADS_PER_BLOCK;
        }

        let (tensor_amax_0, tensor_amax_1) = unsafe {
            block_max_pair_shared_f32(
                &mut CANON_QUANT_AMAX_0,
                &mut CANON_QUANT_AMAX_1,
                local_amax_0,
                local_amax_1,
                lane,
                warp_in_block,
            )
        };
        let global_scale_0 = four_six_global_scale(tensor_amax_0, 1.0);
        let global_scale_1 = four_six_global_scale(tensor_amax_1, 1.0);
        if thread_id == 0 {
            unsafe {
                *amax.get_unchecked_mut(row_0 as usize) = tensor_amax_0;
                *out_global_scale.get_unchecked_mut(row_0 as usize) = global_scale_0;
                if has_row_1 {
                    *amax.get_unchecked_mut(row_1 as usize) = tensor_amax_1;
                    *out_global_scale.get_unchecked_mut(row_1 as usize) = global_scale_1;
                }
            }
        }

        let (lane_in_group, group_mask, group_leader) = four_six_lane();
        let groups_per_row = width / GROUP_SIZE as u32;
        let groups_per_block = THREADS_PER_BLOCK / GROUP_THREADS as u32;
        let mut group_in_row = thread_id / GROUP_THREADS as u32;
        while group_in_row < groups_per_row {
            let local_base = group_in_row as usize * GROUP_SIZE;
            let lane_base = local_base + 4 * lane_in_group;
            let shared_lane_base = canon_quant_shared_index(lane_base);
            let (value_00, value_01, value_02, value_03) = unsafe {
                (
                    CANON_QUANT_ROWS[shared_lane_base],
                    CANON_QUANT_ROWS[shared_lane_base + 1],
                    CANON_QUANT_ROWS[shared_lane_base + 2],
                    CANON_QUANT_ROWS[shared_lane_base + 3],
                )
            };
            let (scale_bits_0, payload_word_0) = activation_grid_group_scale(
                value_00,
                value_01,
                value_02,
                value_03,
                global_scale_0,
                1.0,
                group_mask,
                group_leader,
                lane_in_group,
            );
            let group_0 = row_0 * groups_per_row + group_in_row;
            let output_base_0 = group_0 as usize * GROUP_SIZE;
            unsafe {
                crate::nvfp4::csf::store_row_warp(
                    out_scales.as_mut_ptr(),
                    row_count,
                    width.div_ceil(128) * 128,
                    row_0,
                    group_in_row,
                    scale_bits_0,
                );
                store_four_six_payload_word(
                    out_fp4.as_mut_ptr(),
                    output_base_0,
                    lane_in_group,
                    payload_word_0,
                );
            }

            if has_row_1 {
                let row_1_base = CANON_QUANT_ROW_STRIDE + shared_lane_base;
                let (value_10, value_11, value_12, value_13) = unsafe {
                    (
                        CANON_QUANT_ROWS[row_1_base],
                        CANON_QUANT_ROWS[row_1_base + 1],
                        CANON_QUANT_ROWS[row_1_base + 2],
                        CANON_QUANT_ROWS[row_1_base + 3],
                    )
                };
                let (scale_bits_1, payload_word_1) = activation_grid_group_scale(
                    value_10,
                    value_11,
                    value_12,
                    value_13,
                    global_scale_1,
                    1.0,
                    group_mask,
                    group_leader,
                    lane_in_group,
                );
                let group_1 = row_1 * groups_per_row + group_in_row;
                let output_base_1 = group_1 as usize * GROUP_SIZE;
                unsafe {
                    crate::nvfp4::csf::store_row_warp(
                        out_scales.as_mut_ptr(),
                        row_count,
                        width.div_ceil(128) * 128,
                        row_1,
                        group_in_row,
                        scale_bits_1,
                    );
                    store_four_six_payload_word(
                        out_fp4.as_mut_ptr(),
                        output_base_1,
                        lane_in_group,
                        payload_word_1,
                    );
                }
            }
            group_in_row += groups_per_block;
        }
    }

    #[expect(clippy::too_many_arguments, reason = "CUDA ABI uses explicit buffers")]
    #[kernel]
    pub fn canon_backward_weight_f32_kernel(
        residual_f16: &[u16],
        mean: &[f32],
        inv_std: &[f32],
        norm_weight_bytes: &[u8],
        norm_weight_scales: &[u8],
        norm_bias_bytes: &[u8],
        norm_bias_scales: &[u8],
        norm_weight_global_scale: &[f32],
        norm_bias_global_scale: &[f32],
        d_output: &[f32],
        canon_weight: &[f32],
        d_input: DisjointSlice<f32>,
        d_weight: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        norm_output_scale: f32,
    ) {
        backward_body(
            residual_f16,
            mean,
            inv_std,
            norm_weight_bytes,
            norm_weight_scales,
            norm_bias_bytes,
            norm_bias_scales,
            norm_weight_global_scale,
            norm_bias_global_scale,
            d_output,
            canon_weight,
            d_input,
            d_weight,
            row_count,
            seq_len,
            width,
            norm_output_scale,
            None,
        );
    }

    #[kernel]
    pub fn canon_backward_documents_f32_kernel(
        residual_f16: &[u16],
        mean: &[f32],
        inv_std: &[f32],
        norm_weight_bytes: &[u8],
        norm_weight_scales: &[u8],
        norm_bias_bytes: &[u8],
        norm_bias_scales: &[u8],
        norm_weight_global_scale: &[f32],
        norm_bias_global_scale: &[f32],
        d_output: &[f32],
        canon_weight: &[f32],
        d_input: DisjointSlice<f32>,
        d_weight: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        norm_output_scale: f32,
        documents: &[u32],
    ) {
        backward_body(
            residual_f16,
            mean,
            inv_std,
            norm_weight_bytes,
            norm_weight_scales,
            norm_bias_bytes,
            norm_bias_scales,
            norm_weight_global_scale,
            norm_bias_global_scale,
            d_output,
            canon_weight,
            d_input,
            d_weight,
            row_count,
            seq_len,
            width,
            norm_output_scale,
            Some(documents),
        );
    }

    #[inline(always)]
    fn backward_body(
        residual_f16: &[u16],
        mean: &[f32],
        inv_std: &[f32],
        norm_weight_bytes: &[u8],
        norm_weight_scales: &[u8],
        norm_bias_bytes: &[u8],
        norm_bias_scales: &[u8],
        norm_weight_global_scale: &[f32],
        norm_bias_global_scale: &[f32],
        d_output: &[f32],
        canon_weight: &[f32],
        mut d_input: DisjointSlice<f32>,
        mut d_weight: DisjointSlice<f32>,
        row_count: u32,
        seq_len: u32,
        width: u32,
        norm_output_scale: f32,
        documents: Option<&[u32]>,
    ) {
        let block = thread::blockIdx_x();
        let partition = block % WEIGHT_ROW_PARTITIONS;
        let col_tile = block / WEIGHT_ROW_PARTITIONS;
        let (tid, lane, warp_in_block) = thread_lane_warp();
        let col = col_tile * WARP_SIZE + lane;
        let mut grad_0 = 0.0f32;
        let mut grad_1 = 0.0f32;
        let mut grad_2 = 0.0f32;
        let mut grad_3 = 0.0f32;

        if col < width {
            let norm_gamma = nvfp4_column(
                norm_weight_bytes,
                norm_weight_scales,
                norm_weight_global_scale[0],
                0,
                col,
                width,
            );
            let norm_beta = nvfp4_column(
                norm_bias_bytes,
                norm_bias_scales,
                norm_bias_global_scale[0],
                0,
                col,
                width,
            );
            let canon_weight_base = col as usize * CANON_KERNEL_SIZE as usize;
            let canon_weight_0 = canon_weight[canon_weight_base];
            let canon_weight_1 = canon_weight[canon_weight_base + 1];
            let canon_weight_2 = canon_weight[canon_weight_base + 2];
            let canon_weight_3 = canon_weight[canon_weight_base + 3];
            let mut source_group =
                partition * WEIGHT_ROWS_PER_PARTITION + warp_in_block * WEIGHT_ROWS_PER_WARP;
            while source_group < row_count {
                let mut d_0 = d_output[(source_group * width + col) as usize];
                let mut d_1 = if source_group + 1 < row_count {
                    d_output[((source_group + 1) * width + col) as usize]
                } else {
                    0.0
                };
                let mut d_2 = if source_group + 2 < row_count {
                    d_output[((source_group + 2) * width + col) as usize]
                } else {
                    0.0
                };
                let mut row_in_group = 0;
                while row_in_group < WEIGHT_ROWS_PER_WARP {
                    let source_row = source_group + row_in_group;
                    if source_row >= row_count {
                        break;
                    }
                    let source_base = source_row as usize * width as usize;
                    let d_3_row = source_row + 3;
                    let d_3 = if d_3_row < row_count {
                        d_output[(d_3_row * width + col) as usize]
                    } else {
                        0.0
                    };
                    let d_base = source_base + col as usize;
                    let position = position(source_row, seq_len, documents);
                    let input_grad = if position == PAD_POSITION {
                        0.0
                    } else {
                        let length =
                            documents.map_or(seq_len, |layout| document_length(layout, source_row));
                        let remaining = length - position;
                        let residual = f16_column(residual_f16, source_base, col, width);
                        let row_mean = warp::shuffle_f32(
                            if lane == 0 {
                                mean[source_row as usize]
                            } else {
                                0.0
                            },
                            0,
                        );
                        let row_inv_std = warp::shuffle_f32(
                            if lane == 0 {
                                inv_std[source_row as usize]
                            } else {
                                0.0
                            },
                            0,
                        );
                        let normalized = ((residual - row_mean) * row_inv_std * norm_gamma
                            + norm_beta)
                            * norm_output_scale;
                        let mut input_grad = d_0 + canon_weight_0 * d_0;
                        grad_0 += d_0 * normalized;
                        if remaining > 1 {
                            input_grad += canon_weight_1 * d_1;
                            grad_1 += d_1 * normalized;
                        }
                        if remaining > 2 {
                            input_grad += canon_weight_2 * d_2;
                            grad_2 += d_2 * normalized;
                        }
                        if remaining > 3 {
                            input_grad += canon_weight_3 * d_3;
                            grad_3 += d_3 * normalized;
                        }
                        input_grad
                    };
                    unsafe {
                        *d_input.get_unchecked_mut(d_base) = input_grad;
                    }
                    d_0 = d_1;
                    d_1 = d_2;
                    d_2 = d_3;
                    row_in_group += 1;
                }
                source_group += WEIGHT_ROW_STRIDE;
            }
        }

        unsafe {
            WEIGHT_0_PARTIALS[tid as usize] = grad_0;
            WEIGHT_1_PARTIALS[tid as usize] = grad_1;
            WEIGHT_2_PARTIALS[tid as usize] = grad_2;
            WEIGHT_3_PARTIALS[tid as usize] = grad_3;
        }
        thread::sync_threads();

        if warp_in_block == 0 && col < width {
            let mut sum_0 = 0.0f32;
            let mut sum_1 = 0.0f32;
            let mut sum_2 = 0.0f32;
            let mut sum_3 = 0.0f32;
            let mut partial_warp = 0;
            while partial_warp < WARPS_PER_BLOCK {
                let partial = (partial_warp * WARP_SIZE + lane) as usize;
                unsafe {
                    sum_0 += WEIGHT_0_PARTIALS[partial];
                    sum_1 += WEIGHT_1_PARTIALS[partial];
                    sum_2 += WEIGHT_2_PARTIALS[partial];
                    sum_3 += WEIGHT_3_PARTIALS[partial];
                }
                partial_warp += 1;
            }
            let base = col as usize * CANON_KERNEL_SIZE as usize;
            unsafe {
                atomic_add_f32(d_weight.as_mut_ptr().add(base), sum_0);
                atomic_add_f32(d_weight.as_mut_ptr().add(base + 1), sum_1);
                atomic_add_f32(d_weight.as_mut_ptr().add(base + 2), sum_2);
                atomic_add_f32(d_weight.as_mut_ptr().add(base + 3), sum_3);
            }
        }
    }
}
