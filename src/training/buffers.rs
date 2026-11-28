use cuda_core::{CudaStream, DeviceBuffer, DriverError};
use gpt2_nvfp4::{
    AttentionLogSumExp, GPT2_MLP_ROUTE_MASKS, GPT2_MLP_ROUTE_SCORES, GPT2_TOKEN_ROWS, HiddenState,
    Logits, MlpActivation, QkvActivation, RowwiseNvfp4Buffers,
};

use super::device_buffer::zero;
use super::forward_tma::ForwardTmaBuffers;
use super::grad_clip::GradientClipBuffers;
use super::grads::BackwardBuffers;
use super::next_latent::{NextLatBuffers, NextLatGradBuffers, NextLatScratchBuffers};
use super::optimizer::OptimizerScratch;
use super::optimizer_muon::MuonPointerTables;
use super::optimizer_state::OptimizerStateBuffers;
use super::optimizer_tc_scratch::MuonScratchBuffers;
use super::scratch::BackwardScratchBuffers;
use super::tape::ForwardTapeBuffers;
use crate::training::runtime::Runtime;
use crate::upload::UploadedModel;

pub struct TrainBuffers {
    pub residual: DeviceBuffer<f32>,
    pub normalized: DeviceBuffer<f32>,
    pub normalized_amax: DeviceBuffer<f32>,
    pub mean: DeviceBuffer<f32>,
    pub inv_std: DeviceBuffer<f32>,
    pub hidden_nvfp4: RowwiseNvfp4Buffers,
    pub mlp_act: DeviceBuffer<f32>,
    pub mlp_route_scores: DeviceBuffer<f32>,
    pub mlp_route_masks: DeviceBuffer<u64>,
    pub mlp_activation_nvfp4: RowwiseNvfp4Buffers,
    pub qkv: DeviceBuffer<f32>,
    pub value_residual: DeviceBuffer<f32>,
    pub log_sum_exp: DeviceBuffer<f32>,
    pub logits: DeviceBuffer<f32>,
    pub forward_tma: ForwardTmaBuffers,
    pub next_latent: Option<NextLatBuffers>,
    pub next_latent_grads: NextLatGradBuffers,
    pub next_latent_scratch: Option<NextLatScratchBuffers>,
    pub tape: ForwardTapeBuffers,
    pub backward: BackwardBuffers,
    pub scratch: BackwardScratchBuffers,
    pub optimizer: OptimizerScratch,
    pub optimizer_state: OptimizerStateBuffers,
    pub muon: MuonScratchBuffers,
    pub muon_tables: MuonPointerTables,
    pub grad_clip: GradientClipBuffers,
}

impl TrainBuffers {
    pub fn new(
        stream: &CudaStream,
        runtime: &Runtime,
        uploaded: &UploadedModel,
        token_head: bool,
    ) -> Result<Self, DriverError> {
        let backward = BackwardBuffers::new(stream, token_head)?;
        let next_latent_grads = NextLatGradBuffers::new(stream, token_head)?;
        let optimizer_state = OptimizerStateBuffers::new(
            stream, &runtime.decode, &runtime.optimizer, uploaded, token_head,
        )?;
        let (muon_tables, grad_clip) = if token_head {
            let tables = MuonPointerTables::new(
                stream,
                uploaded,
                &backward,
                &next_latent_grads,
                &optimizer_state,
            )?;
            let clip = GradientClipBuffers::new(stream, &backward, &next_latent_grads, &tables)?;
            (tables, clip)
        } else {
            let tables = MuonPointerTables::new_backbone(
                stream,
                uploaded,
                &backward,
                &optimizer_state,
                None,
            )?;
            let clip = GradientClipBuffers::new_backbone(stream, &backward, &tables, &[], &[])?;
            (tables, clip)
        };

        Ok(Self {
            residual: zero(stream, HiddenState::LEN)?,
            normalized: zero(stream, HiddenState::LEN)?,
            normalized_amax: zero(stream, GPT2_TOKEN_ROWS)?,
            mean: zero(stream, GPT2_TOKEN_ROWS)?,
            inv_std: zero(stream, GPT2_TOKEN_ROWS)?,
            hidden_nvfp4: RowwiseNvfp4Buffers::gpt2_rows(stream, HiddenState::LEN)?,
            mlp_act: zero(stream, MlpActivation::LEN)?,
            mlp_route_scores: zero(stream, GPT2_MLP_ROUTE_SCORES)?,
            mlp_route_masks: zero(stream, GPT2_MLP_ROUTE_MASKS)?,
            mlp_activation_nvfp4: RowwiseNvfp4Buffers::gpt2_rows(stream, MlpActivation::LEN)?,
            qkv: zero(stream, QkvActivation::LEN)?,
            value_residual: zero(stream, HiddenState::LEN)?,
            log_sum_exp: zero(stream, AttentionLogSumExp::LEN)?,
            logits: zero(stream, if token_head { Logits::LEN } else { 0 })?,
            forward_tma: ForwardTmaBuffers::new(stream)?,
            next_latent: token_head
                .then(|| NextLatBuffers::new(stream))
                .transpose()?,
            next_latent_grads,
            next_latent_scratch: token_head
                .then(|| NextLatScratchBuffers::new(stream))
                .transpose()?,
            // Routed H-Net needs capacity for the longest chunk sequence in
            // the batch. Its backward pass reconstructs the KDA intermediates.
            tape: ForwardTapeBuffers::new(stream, token_head)?,
            backward,
            scratch: BackwardScratchBuffers::new(stream, token_head)?,
            optimizer: OptimizerScratch::new(stream)?,
            optimizer_state,
            muon: MuonScratchBuffers::new(stream)?,
            muon_tables,
            grad_clip,
        })
    }
}
