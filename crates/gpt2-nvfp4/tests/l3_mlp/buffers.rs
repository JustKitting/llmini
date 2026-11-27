use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{GPT2_CONTEXT_LEN, GPT2_MLP, RowwiseNvfp4Buffers};
use rust_kernels_cuda::nvfp4_tma_matmul::tma::TmaNvfp4DeviceScaleDescriptors;

pub struct ScratchBuffers {
    pub residual: DeviceBuffer<f32>,
    pub normalized: DeviceBuffer<f32>,
    pub amax: DeviceBuffer<f32>,
    pub mean: DeviceBuffer<f32>,
    pub inv_std: DeviceBuffer<f32>,
    pub input_nvfp4: RowwiseNvfp4Buffers,
    pub paired: DeviceBuffer<f32>,
    pub activation: DeviceBuffer<f32>,
    pub activation_nvfp4: RowwiseNvfp4Buffers,
    pub route_scores: DeviceBuffer<f32>,
    pub route_masks: DeviceBuffer<u64>,
    pub tma_descriptors: TmaNvfp4DeviceScaleDescriptors,
}

impl ScratchBuffers {
    pub fn new(
        stream: &CudaStream,
        normalized: &[f32],
        amax: &[f32],
        residual: &[f32],
    ) -> Result<Self, DriverError> {
        let activation_elements = GPT2_CONTEXT_LEN * GPT2_MLP;
        Ok(Self {
            residual: DeviceBuffer::from_host(stream, residual)?,
            normalized: DeviceBuffer::from_host(stream, normalized)?,
            amax: DeviceBuffer::from_host(stream, amax)?,
            mean: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN)?,
            inv_std: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN)?,
            input_nvfp4: RowwiseNvfp4Buffers::new(stream, normalized.len(), GPT2_CONTEXT_LEN)?,
            paired: DeviceBuffer::zeroed(stream, 0)?,
            activation: DeviceBuffer::zeroed(stream, activation_elements)?,
            activation_nvfp4: RowwiseNvfp4Buffers::new(
                stream,
                activation_elements,
                GPT2_CONTEXT_LEN,
            )?,
            route_scores: DeviceBuffer::zeroed(stream, 0)?,
            route_masks: DeviceBuffer::zeroed(stream, 0)?,
            tma_descriptors: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
        })
    }
}
