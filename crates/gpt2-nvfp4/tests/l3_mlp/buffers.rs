use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{
    GPT2_CONTEXT_LEN, GPT2_MLP, GPT2_MLP_ROUTE_FEATURE_TILES, GPT2_MLP_ROUTE_TILE, GPT2_MLP_UP,
    GPT2_N_EMBD, HiddenState, RowwiseNvfp4Buffers,
};

pub struct ScratchBuffers {
    pub residual: DeviceBuffer<f32>,
    pub normalized: DeviceBuffer<f32>,
    pub amax: DeviceBuffer<f32>,
    pub mean: DeviceBuffer<f32>,
    pub inv_std: DeviceBuffer<f32>,
    pub input_nvfp4: RowwiseNvfp4Buffers,
    pub paired: DeviceBuffer<f32>,
    pub route_scores: DeviceBuffer<f32>,
    pub route_masks: DeviceBuffer<u64>,
    pub activation: DeviceBuffer<f32>,
    pub activation_nvfp4: RowwiseNvfp4Buffers,
}

impl ScratchBuffers {
    pub fn new(
        stream: &CudaStream,
        normalized: &[f32],
        amax: &[f32],
        residual: &[f32],
    ) -> Result<Self, DriverError> {
        Ok(Self {
            residual: DeviceBuffer::from_host(stream, residual)?,
            normalized: DeviceBuffer::from_host(stream, normalized)?,
            amax: DeviceBuffer::from_host(stream, amax)?,
            mean: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN)?,
            inv_std: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN)?,
            input_nvfp4: RowwiseNvfp4Buffers::new(
                stream,
                GPT2_CONTEXT_LEN * GPT2_N_EMBD,
                GPT2_CONTEXT_LEN,
            )?,
            paired: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN * GPT2_MLP_UP)?,
            route_scores: DeviceBuffer::zeroed(
                stream,
                (GPT2_CONTEXT_LEN / GPT2_MLP_ROUTE_TILE) * GPT2_MLP_ROUTE_FEATURE_TILES,
            )?,
            route_masks: DeviceBuffer::zeroed(
                stream,
                (GPT2_CONTEXT_LEN / GPT2_MLP_ROUTE_TILE)
                    + GPT2_MLP_ROUTE_FEATURE_TILES
                        * (GPT2_CONTEXT_LEN / GPT2_MLP_ROUTE_TILE).div_ceil(64),
            )?,
            activation: DeviceBuffer::zeroed(stream, GPT2_CONTEXT_LEN * GPT2_MLP)?,
            activation_nvfp4: RowwiseNvfp4Buffers::new(
                stream,
                GPT2_CONTEXT_LEN * GPT2_MLP,
                GPT2_CONTEXT_LEN,
            )?,
        })
    }
}
