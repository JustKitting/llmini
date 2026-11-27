use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{GPT2_N_EMBD, HiddenState, NEXTLAT_HIDDEN, NEXTLAT_INPUT};

use super::super::device_buffer::zero;

pub struct NextLatGradBuffers {
    // Ping buffer: d_act2 -> d_act1 -> d_normalized.
    pub d_act2: DeviceBuffer<f32>,
    // Pong buffer: d_pre2 -> d_pre1 -> d_concat.
    pub d_pre2: DeviceBuffer<f32>,
    pub d_next_token_embeddings: DeviceBuffer<f32>,
    pub d_current_states: DeviceBuffer<f32>,
    pub d_norm_weight: DeviceBuffer<f32>,
    pub d_norm_bias: DeviceBuffer<f32>,
    pub d_input_projection_weight: DeviceBuffer<f32>,
    pub d_input_projection_bias: DeviceBuffer<f32>,
    pub d_transition_weight: DeviceBuffer<f32>,
    pub d_transition_bias: DeviceBuffer<f32>,
    pub d_output_projection_weight: DeviceBuffer<f32>,
    pub d_output_projection_bias: DeviceBuffer<f32>,
}

impl NextLatGradBuffers {
    pub fn new(stream: &CudaStream, token_head: bool) -> Result<Self, DriverError> {
        let buffer = |len| zero(stream, if token_head { len } else { 0 });
        Ok(Self {
            d_act2: buffer(gpt2_nvfp4::NextLatHiddenActivation::LEN)?,
            d_pre2: buffer(gpt2_nvfp4::NextLatHiddenActivation::LEN)?,
            d_next_token_embeddings: buffer(HiddenState::LEN)?,
            d_current_states: buffer(HiddenState::LEN)?,
            d_norm_weight: buffer(NEXTLAT_INPUT)?,
            d_norm_bias: buffer(NEXTLAT_INPUT)?,
            d_input_projection_weight: buffer(NEXTLAT_INPUT * NEXTLAT_HIDDEN)?,
            d_input_projection_bias: buffer(NEXTLAT_HIDDEN)?,
            d_transition_weight: buffer(NEXTLAT_HIDDEN * NEXTLAT_HIDDEN)?,
            d_transition_bias: buffer(NEXTLAT_HIDDEN)?,
            d_output_projection_weight: buffer(NEXTLAT_HIDDEN * GPT2_N_EMBD)?,
            d_output_projection_bias: buffer(GPT2_N_EMBD)?,
        })
    }
}
