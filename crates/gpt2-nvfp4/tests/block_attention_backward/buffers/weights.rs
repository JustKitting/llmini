use cuda_core::{CudaStream, DeviceBuffer};
use gpt2_nvfp4::{
    AttentionProjectionTensors, CanonTensors, GPT2_CANON_WEIGHT_COUNT, GPT2_N_EMBD, GPT2_QKV,
    HiddenVectorShape, LayerNormTensors, Nvfp4Shape, QkvVectorShape, QkvWeightShape,
    ResidualWeightShape,
};

use crate::common::nvfp4::{E2M1_ONE_PAIR, repeating_identity_bytes};
use crate::common::upload::{
    TestResult, UploadedNvfp4, attention_projection_tensors, layer_norm_tensors,
    upload_csf_nvfp4_bytes,
};

pub struct WeightBuffers {
    qkv_weight: UploadedNvfp4,
    qkv_bias: UploadedNvfp4,
    c_proj_weight: UploadedNvfp4,
    c_proj_bias: UploadedNvfp4,
    ln_weight: UploadedNvfp4,
    ln_bias: UploadedNvfp4,
    canon_a: DeviceBuffer<f32>,
}

impl WeightBuffers {
    pub fn new(stream: &CudaStream) -> TestResult<Self> {
        Ok(Self {
            qkv_weight: upload_csf_nvfp4_bytes::<QkvWeightShape>(
                stream,
                &repeating_identity_bytes(QkvWeightShape::BYTE_LEN, GPT2_QKV, GPT2_N_EMBD),
                GPT2_N_EMBD,
            )?,
            qkv_bias: upload_filled::<QkvVectorShape>(
                stream,
                0,
                QkvVectorShape::COLS.max(128).next_power_of_two(),
            )?,
            c_proj_weight: upload_csf_nvfp4_bytes::<ResidualWeightShape>(
                stream,
                &repeating_identity_bytes(ResidualWeightShape::BYTE_LEN, GPT2_N_EMBD, GPT2_N_EMBD),
                GPT2_N_EMBD,
            )?,
            c_proj_bias: upload_filled::<HiddenVectorShape>(stream, 0, GPT2_N_EMBD)?,
            ln_weight: upload_filled::<HiddenVectorShape>(stream, E2M1_ONE_PAIR, GPT2_N_EMBD)?,
            ln_bias: upload_filled::<HiddenVectorShape>(stream, 0, GPT2_N_EMBD)?,
            canon_a: DeviceBuffer::from_host(stream, &vec![0.125; GPT2_CANON_WEIGHT_COUNT])?,
        })
    }

    pub fn ln_1(&self) -> LayerNormTensors<'_> {
        layer_norm_tensors(&self.ln_weight, &self.ln_bias)
    }

    pub fn canon_a(&self) -> CanonTensors<'_> {
        CanonTensors {
            weight: &self.canon_a,
        }
    }

    pub fn projections(&self) -> AttentionProjectionTensors<'_> {
        attention_projection_tensors(
            &self.qkv_weight,
            &self.qkv_bias,
            &self.c_proj_weight,
            &self.c_proj_bias,
        )
    }
}

fn upload_filled<S: Nvfp4Shape>(
    stream: &CudaStream,
    byte: u8,
    width: usize,
) -> TestResult<UploadedNvfp4> {
    upload_csf_nvfp4_bytes::<S>(stream, &vec![byte; S::BYTE_LEN], width)
}
