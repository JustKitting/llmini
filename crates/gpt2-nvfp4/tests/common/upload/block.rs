use cuda_core::{CudaStream, DeviceBuffer};
use gpt2_nvfp4::{AttentionProjectionTensors, Gpt2BlockWeights, MlpProjectionTensors, Nvfp4Shape};
use rust_kernels_cuda::nvfp4::Nvfp4DeviceTensor;

use super::{
    TestResult, UploadedLayerNorm, UploadedLinear, UploadedNvfp4, UploadedPair,
    attention_projection_tensors, mlp_projection_tensors, upload_layer_norm, upload_nvfp4,
    upload_nvfp4_k,
};

pub struct UploadedBlock {
    pub ln_1: UploadedLayerNorm,
    pub attn_qkv: UploadedLinear,
    pub attn_qk_scale: UploadedNvfp4,
    pub attn_c_proj: UploadedLinear,
    pub ln_2: UploadedLayerNorm,
    pub mlp_up: UploadedLinear,
    pub mlp_down: UploadedLinear,
    pub canon_a: DeviceBuffer<f32>,
    pub canon_c: DeviceBuffer<f32>,
}

impl UploadedBlock {
    pub fn attention_tensors<'a>(
        &'a self,
        xsa_alphas: Nvfp4DeviceTensor<'a>,
        xsa_offset: u32,
    ) -> AttentionProjectionTensors<'a> {
        let mut tensors = attention_projection_tensors(
            &self.attn_qkv.weight,
            &self.attn_qkv.bias,
            &self.attn_c_proj.weight,
            &self.attn_c_proj.bias,
        );
        tensors.qk_scale = self.attn_qk_scale.device();
        tensors.xsa_alphas = xsa_alphas;
        tensors.xsa_alpha_offset = xsa_offset;
        tensors
    }

    pub fn mlp_tensors(&self) -> MlpProjectionTensors<'_> {
        mlp_projection_tensors(
            &self.mlp_up.weight,
            &self.mlp_up.bias,
            &self.mlp_down.weight,
            &self.mlp_down.bias,
        )
    }
}

pub fn upload_block(stream: &CudaStream, block: &Gpt2BlockWeights) -> TestResult<UploadedBlock> {
    Ok(UploadedBlock {
        ln_1: upload_layer_norm(stream, &block.ln_1)?,
        attn_qkv: upload_linear(stream, &block.attn.c_attn)?,
        attn_qk_scale: upload_nvfp4(stream, &block.attn.qk_scale)?,
        attn_c_proj: upload_linear(stream, &block.attn.c_proj)?,
        ln_2: upload_layer_norm(stream, &block.ln_2)?,
        mlp_up: upload_linear(stream, &block.mlp.c_fc)?,
        mlp_down: upload_linear(stream, &block.mlp.c_proj)?,
        canon_a: DeviceBuffer::from_host(stream, &block.canon_a.values)?,
        canon_c: DeviceBuffer::from_host(stream, &block.canon_c.values)?,
    })
}

fn upload_linear<W: Nvfp4Shape, B: Nvfp4Shape>(
    stream: &CudaStream,
    linear: &gpt2_nvfp4::LinearWeights<W, B>,
) -> TestResult<UploadedLinear> {
    Ok(UploadedPair {
        weight: upload_nvfp4_k(stream, &linear.weight, W::ROWS)?,
        bias: upload_nvfp4(stream, &linear.bias)?,
    })
}
