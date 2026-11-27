use cuda_core::CudaStream;
use gpt2_nvfp4::{
    GPT2_MLP, GPT2_N_EMBD, HiddenVectorShape, MlpDownWeightShape, MlpProjectionTensors,
    MlpUpWeightShape, MlpVectorShape, Nvfp4Shape,
};

use crate::common::upload::{
    TestResult, UploadedNvfp4, mlp_projection_tensors, upload_csf_nvfp4_bytes,
};
use crate::data::{mlp_down_identity_weight_bytes, mlp_up_repeat_weight_bytes};

pub struct WeightBuffers {
    up_weight: UploadedNvfp4,
    up_bias: UploadedNvfp4,
    down_weight: UploadedNvfp4,
    down_bias: UploadedNvfp4,
}

impl WeightBuffers {
    pub fn new(stream: &CudaStream) -> TestResult<Self> {
        Ok(Self {
            up_weight: upload_csf_nvfp4_bytes::<MlpUpWeightShape>(
                stream,
                &mlp_up_repeat_weight_bytes(),
                GPT2_N_EMBD,
            )?,
            up_bias: upload_csf_nvfp4_bytes::<MlpVectorShape>(
                stream,
                &vec![0; MlpVectorShape::BYTE_LEN],
                GPT2_MLP.next_power_of_two(),
            )?,
            down_weight: upload_csf_nvfp4_bytes::<MlpDownWeightShape>(
                stream,
                &mlp_down_identity_weight_bytes(),
                GPT2_MLP,
            )?,
            down_bias: upload_csf_nvfp4_bytes::<HiddenVectorShape>(
                stream,
                &vec![0; HiddenVectorShape::BYTE_LEN],
                GPT2_N_EMBD,
            )?,
        })
    }

    pub fn projections(&self) -> MlpProjectionTensors<'_> {
        mlp_projection_tensors(
            &self.up_weight,
            &self.up_bias,
            &self.down_weight,
            &self.down_bias,
        )
    }
}
