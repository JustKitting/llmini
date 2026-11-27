use std::sync::Arc;

use cuda_core::{
    CudaModule, DeviceBuffer, DriverError, sys::cudaError_enum_CUDA_ERROR_INVALID_VALUE,
};

use super::args::MsEdenPairDeviceScaleQuantArgs;
use super::launcher::Nvfp4QuantModule;
use super::{
    kernels::ms_eden::sequence_start_mask,
    shape::{grid_config, tensor_amax_chunk_count},
};

pub struct MsEdenSequenceStartMaskModule(sequence_start_mask::module::LoadedModule);

impl MsEdenSequenceStartMaskModule {
    pub fn from_module(module: Arc<CudaModule>) -> Result<Self, DriverError> {
        Ok(Self(sequence_start_mask::module::from_module(module)?))
    }
}

#[derive(Clone, Copy)]
pub struct MsEdenSequenceStartMask<'a> {
    pub module: &'a MsEdenSequenceStartMaskModule,
    pub sequence_len: u32,
}

impl Nvfp4QuantModule {
    pub fn fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax(
        &self,
        args: MsEdenPairDeviceScaleQuantArgs<'_, '_>,
    ) -> Result<(), DriverError> {
        self.fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax_impl(
            args, None, None,
        )
        .map(|_| ())
    }

    pub fn fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax_with_bias(
        &self,
        args: MsEdenPairDeviceScaleQuantArgs<'_, '_>,
        out_bias: &mut DeviceBuffer<f32>,
    ) -> Result<bool, DriverError> {
        self.fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax_impl(
            args,
            Some(out_bias),
            None,
        )
    }

    pub fn pack_ms_eden_pair_masked_sequence_starts(
        &self,
        args: MsEdenPairDeviceScaleQuantArgs<'_, '_>,
        mask: MsEdenSequenceStartMask<'_>,
    ) -> Result<(), DriverError> {
        self.fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax_impl(
            args,
            None,
            Some(mask),
        )
        .map(|_| ())
    }

    fn fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax_impl(
        &self,
        args: MsEdenPairDeviceScaleQuantArgs<'_, '_>,
        out_bias: Option<&mut DeviceBuffer<f32>>,
        mask: Option<MsEdenSequenceStartMask<'_>>,
    ) -> Result<bool, DriverError> {
        super::launcher::validate_csf_scales(args.out_scales, args.row_count, args.dst_row_len)?;
        super::launcher::validate_csf_scales(
            args.transpose_out_scales,
            args.src_row_len,
            args.transpose_dst_row_len,
        )?;
        let chunk_count = if let Some(mask) = mask {
            let invalid = DriverError(cudaError_enum_CUDA_ERROR_INVALID_VALUE);
            let count = args
                .row_count
                .checked_mul(args.src_row_len)
                .ok_or(invalid)?;
            let chunk_count = tensor_amax_chunk_count(count);
            if mask.sequence_len == 0
                || !args.row_count.is_multiple_of(mask.sequence_len)
                || args.x.len() < count as usize
                || args.out_chunk_amax.len() < chunk_count as usize
                || args.precomputed_chunk_count.is_some()
            {
                return Err(invalid);
            }
            mask.module
                .0
                .ms_eden_sequence_start_mask_chunk_amax_kernel(
                    args.stream,
                    grid_config(chunk_count),
                    args.x,
                    &mut *args.out_chunk_amax,
                    count,
                    args.src_row_len,
                    mask.sequence_len,
                )?;
            chunk_count
        } else if let Some(chunk_count) = args.precomputed_chunk_count {
            chunk_count
        } else {
            self.tensor_chunk_amax_f32(
                args.stream,
                args.x,
                &mut *args.out_chunk_amax,
                args.row_count * args.src_row_len,
            )?
        };

        self.quartet_backward_ms_eden_global_scale_from_chunks(
            args.stream,
            &*args.out_chunk_amax,
            &mut *args.out_global_scale,
            chunk_count,
        )?;

        let grid = crate::launch::launch_config(
            ((args.row_count / 128) * (args.dst_row_len / 128), 1, 1),
            512,
        );
        if let Some(mask) = mask {
            mask.module.0.ms_eden_sequence_start_mask_pair_kernel(
                args.stream,
                grid,
                args.x,
                args.out_fp4,
                args.out_scales,
                args.transpose_out_fp4,
                args.transpose_out_scales,
                &*args.out_global_scale,
                args.row_count,
                args.src_row_len,
                args.dst_row_len,
                args.transpose_dst_row_len,
                args.sign_seed,
                args.scale_seed,
                args.transpose_scale_seed,
                args.scale_override,
                mask.sequence_len,
            )?;
            return Ok(false);
        }

        let mut empty_bias;
        let fused_bias = out_bias.is_some();
        let bias = if let Some(b) = out_bias {
            unsafe {
                cuda_core::memory::memset_d8_async(
                    b.cu_deviceptr(),
                    0,
                    b.len() * 4,
                    args.stream.cu_stream(),
                )?;
            }
            b
        } else {
            empty_bias = DeviceBuffer::zeroed(args.stream, 0)?;
            &mut empty_bias
        };
        self.ms_eden_csf.ms_eden_fp32_pair_csf_kernel(
            args.stream,
            grid,
            args.x,
            args.out_fp4,
            args.out_scales,
            args.transpose_out_fp4,
            args.transpose_out_scales,
            bias,
            &*args.out_global_scale,
            args.row_count,
            args.src_row_len,
            args.dst_row_len,
            args.transpose_dst_row_len,
            args.sign_seed,
            args.scale_seed,
            args.transpose_scale_seed,
            args.scale_override,
        )?;
        Ok(fused_bias)
    }
}
