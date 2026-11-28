use cuda_core::{CudaStream, DeviceBuffer};
use rust_kernels_cuda::attention::AttentionModule;
use rust_kernels_cuda::canon::CanonModule;
use rust_kernels_cuda::f16_tc_matmul::F16TcMatmulModule;
use rust_kernels_cuda::layer_norm_backward::LayerNormBackwardModule;
use rust_kernels_cuda::residual::ResidualBackwardModule;

use crate::Gpt2Rng;
use crate::LayerNormTensors;
use crate::backward::{
    AttentionBackwardModules, AttentionBackwardSeeds, AttentionCProjScratch, AttentionCoreScratch,
    AttentionQkvScratch,
};
use crate::types::{
    AttentionProjectionTensors, BlockBackwardGrads, BlockForwardSaved, CanonTensors,
};

#[derive(Clone, Copy)]
pub struct BlockAttentionBackwardModules<'a> {
    pub value_rms: &'a rust_kernels_cuda::value_rms::ValueRmsModule,
    pub tma: &'a rust_kernels_cuda::nvfp4_tma_matmul::launcher::Nvfp4GemmModule,
    pub pad: &'a rust_kernels_cuda::nvfp4_tma_matmul::pad::TmaMatrixPadModule,
    pub residual: &'a ResidualBackwardModule,
    pub layer_norm: &'a LayerNormBackwardModule,
    pub attention: &'a AttentionModule,
    pub canon: &'a CanonModule,
    pub f16_tc: &'a F16TcMatmulModule,
    pub linear: AttentionBackwardModules<'a>,
}

pub struct BlockAttentionBackwardScratch<'scratch> {
    pub value_rms: ValueRmsBackwardScratch<'scratch>,
    pub c_proj: AttentionCProjScratch<'scratch>,
    pub core: AttentionCoreScratch<'scratch>,
    pub qkv: AttentionQkvScratch<'scratch>,
}

impl<'scratch> BlockAttentionBackwardScratch<'scratch> {
    pub fn reborrow(&mut self) -> BlockAttentionBackwardScratch<'_> {
        BlockAttentionBackwardScratch {
            value_rms: self.value_rms.reborrow(),
            c_proj: self.c_proj.reborrow(),
            core: self.core.reborrow(),
            qkv: self.qkv.reborrow(),
        }
    }
}

pub struct ValueRmsBackwardScratch<'a> {
    pub qkv: &'a mut DeviceBuffer<f32>,
    pub padded_weight: &'a mut DeviceBuffer<u8>,
    pub descriptors:
        &'a mut rust_kernels_cuda::nvfp4_tma_matmul::tma::TmaNvfp4DeviceScaleDescriptors,
    pub raw_first_value: &'a DeviceBuffer<f32>,
    pub observer: Option<&'a dyn crate::ValueProjectionObserver>,
}
impl ValueRmsBackwardScratch<'_> {
    pub fn reborrow(&mut self) -> ValueRmsBackwardScratch<'_> {
        ValueRmsBackwardScratch {
            qkv: self.qkv,
            padded_weight: self.padded_weight,
            descriptors: self.descriptors,
            raw_first_value: self.raw_first_value,
            observer: self.observer,
        }
    }
}

#[derive(Clone, Copy)]
pub struct BlockAttentionBackwardSeeds {
    pub c_proj: AttentionBackwardSeeds,
    pub qkv: AttentionBackwardSeeds,
}

impl BlockAttentionBackwardSeeds {
    pub fn from_rng(rng: &mut Gpt2Rng) -> Self {
        Self {
            c_proj: AttentionBackwardSeeds::from_rng(rng),
            qkv: AttentionBackwardSeeds::from_rng(rng),
        }
    }
}

pub struct BlockAttentionBackwardArgs<'a, 'scratch, 'out> {
    pub documents: Option<&'a crate::BackboneDocuments>,
    pub block_index: usize,
    pub use_full_attention: bool,
    pub reuse_forward_probs: bool,
    pub stream: &'a CudaStream,
    pub modules: BlockAttentionBackwardModules<'a>,
    pub saved: BlockForwardSaved<'a>,
    pub ln_1: LayerNormTensors<'a>,
    pub canon_a: CanonTensors<'a>,
    pub projections: AttentionProjectionTensors<'a>,
    pub d_residual_after_attention: &'scratch DeviceBuffer<f32>,
    pub precomputed_d_residual_after_attention_amax_chunks: Option<u32>,
    pub d_residual_in: &'scratch mut DeviceBuffer<f32>,
    pub d_residual_in_chunk_amax: &'scratch mut DeviceBuffer<f32>,
    pub d_hidden: &'scratch mut DeviceBuffer<f32>,
    pub d_qkv: &'scratch mut DeviceBuffer<f32>,
    pub d_value_residual: &'scratch mut DeviceBuffer<f32>,
    pub d_xsa_alphas: &'scratch mut DeviceBuffer<f32>,
    pub grads: BlockBackwardGrads<'out>,
    pub scratch: BlockAttentionBackwardScratch<'scratch>,
    pub seeds: BlockAttentionBackwardSeeds,
}
