use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{
    AttentionCoreScratchBuffers, BlockAttentionBackwardScratch, GPT2_N_EMBD, GPT2_QKV,
    GPT2_VALUE_RMS, HiddenState, LinearScratch, QkvActivation, ValueRmsBackwardScratch,
};
use rust_kernels_cuda::nvfp4_tma_matmul::{
    scale_layout::sm120_scale_padded_mn_extent, tma::TmaNvfp4DeviceScaleDescriptors,
};

pub struct BlockAttentionScratch {
    c_proj: LinearScratch,
    qkv: LinearScratch,
    core: AttentionCoreScratchBuffers,
    value_qkv: DeviceBuffer<f32>,
    value_padded_weight: DeviceBuffer<u8>,
    value_descriptors: TmaNvfp4DeviceScaleDescriptors,
    raw_first_value: DeviceBuffer<f32>,
}

impl BlockAttentionScratch {
    pub fn new(stream: &CudaStream) -> Result<Self, DriverError> {
        Ok(Self {
            c_proj: LinearScratch::new(stream, GPT2_N_EMBD, GPT2_N_EMBD)?,
            qkv: LinearScratch::new(stream, GPT2_N_EMBD, GPT2_QKV)?,
            core: AttentionCoreScratchBuffers::new(stream)?,
            value_qkv: DeviceBuffer::zeroed(
                stream,
                if GPT2_VALUE_RMS {
                    QkvActivation::LEN
                } else {
                    1
                },
            )?,
            value_padded_weight: DeviceBuffer::zeroed(
                stream,
                if GPT2_VALUE_RMS {
                    sm120_scale_padded_mn_extent(GPT2_QKV) * GPT2_N_EMBD / 2
                } else {
                    1
                },
            )?,
            value_descriptors: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
            raw_first_value: DeviceBuffer::zeroed(
                stream,
                if GPT2_VALUE_RMS { HiddenState::LEN } else { 1 },
            )?,
        })
    }

    pub fn block(&mut self) -> BlockAttentionBackwardScratch<'_> {
        BlockAttentionBackwardScratch {
            value_rms: ValueRmsBackwardScratch {
                qkv: &mut self.value_qkv,
                padded_weight: &mut self.value_padded_weight,
                descriptors: &mut self.value_descriptors,
                raw_first_value: &self.raw_first_value,
                observer: None,
            },
            c_proj: self.c_proj.c_proj(),
            core: self.core.args(),
            qkv: self.qkv.qkv(),
        }
    }
}
