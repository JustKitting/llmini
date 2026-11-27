use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{
    AttentionCoreScratchBuffers, AttentionLogSumExp, GPT2_BOUNDED_SWIGLU, GPT2_MLP_ROUTE_MASKS,
    GPT2_MLP_ROUTE_SCORES, GPT2_MLP_UP, GPT2_N_EMBD, GPT2_QKV, GPT2_TOKEN_ROWS, HiddenState,
    Logits, MlpActivation, QkvActivation, RowwiseNvfp4Buffers,
};
use rust_kernels_cuda::nvfp4_tma_matmul::{
    scale_layout::sm120_scale_padded_mn_extent, tma::TmaNvfp4DeviceScaleDescriptors,
};

pub struct ForwardScratch {
    pub residual: DeviceBuffer<f32>,
    pub normalized: DeviceBuffer<f32>,
    pub normalized_amax: DeviceBuffer<f32>,
    pub mean: DeviceBuffer<f32>,
    pub inv_std: DeviceBuffer<f32>,
    pub hidden_nvfp4: RowwiseNvfp4Buffers,
    pub mlp_paired: DeviceBuffer<f32>,
    pub mlp_activation: DeviceBuffer<f32>,
    pub mlp_activation_nvfp4: RowwiseNvfp4Buffers,
    pub qkv: DeviceBuffer<f32>,
    pub value_residual: DeviceBuffer<f32>,
    pub attention_log_sum_exp: DeviceBuffer<f32>,
    pub attention_tc: AttentionCoreScratchBuffers,
    pub tma_descriptors: TmaNvfp4DeviceScaleDescriptors,
    pub tma_weight_bytes_padded: DeviceBuffer<u8>,
    pub mlp_route_scores: DeviceBuffer<f32>,
    pub mlp_route_masks: DeviceBuffer<u64>,
    pub logits: DeviceBuffer<f32>,
}

impl ForwardScratch {
    pub fn new(stream: &CudaStream) -> Result<Self, DriverError> {
        Ok(Self {
            residual: DeviceBuffer::zeroed(stream, HiddenState::LEN)?,
            normalized: DeviceBuffer::zeroed(stream, HiddenState::LEN)?,
            normalized_amax: DeviceBuffer::zeroed(stream, GPT2_TOKEN_ROWS)?,
            mean: DeviceBuffer::zeroed(stream, GPT2_TOKEN_ROWS)?,
            inv_std: DeviceBuffer::zeroed(stream, GPT2_TOKEN_ROWS)?,
            hidden_nvfp4: RowwiseNvfp4Buffers::new(stream, HiddenState::LEN, GPT2_TOKEN_ROWS)?,
            mlp_paired: DeviceBuffer::zeroed(
                stream,
                if GPT2_BOUNDED_SWIGLU {
                    GPT2_TOKEN_ROWS * GPT2_MLP_UP
                } else {
                    0
                },
            )?,
            mlp_activation: DeviceBuffer::zeroed(stream, MlpActivation::LEN)?,
            mlp_activation_nvfp4: RowwiseNvfp4Buffers::new(
                stream,
                MlpActivation::LEN,
                GPT2_TOKEN_ROWS,
            )?,
            qkv: DeviceBuffer::zeroed(stream, QkvActivation::LEN)?,
            value_residual: DeviceBuffer::zeroed(stream, HiddenState::LEN)?,
            attention_log_sum_exp: DeviceBuffer::zeroed(stream, AttentionLogSumExp::LEN)?,
            attention_tc: AttentionCoreScratchBuffers::new(stream)?,
            tma_descriptors: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
            tma_weight_bytes_padded: DeviceBuffer::zeroed(
                stream,
                sm120_scale_padded_mn_extent(GPT2_QKV) * GPT2_N_EMBD / 2,
            )?,
            mlp_route_scores: DeviceBuffer::zeroed(stream, GPT2_MLP_ROUTE_SCORES)?,
            mlp_route_masks: DeviceBuffer::zeroed(stream, GPT2_MLP_ROUTE_MASKS)?,
            logits: DeviceBuffer::zeroed(stream, Logits::LEN)?,
        })
    }
}
