//! Run the native backbone on H-Net chunks and keep its training tape live.
use cuda_core::DeviceBuffer;
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_MLP_ROUTE_TILE, GPT2_N_EMBD, GPT2_SEQ_LEN};
use rust_kernels_cuda::{
    hnet_rms_norm::{RmsForward, RmsNormModule, RmsShape, RmsTape},
    hnet_stage::{HnetStage, StagePlan, WidthAdjoints},
    nvfp4::Nvfp4DeviceTensor,
};

use super::{Trainer, forward::ForwardInput, learning_rate::schedule_free_beta, schedule_free};
use crate::AppResult;

mod answers;
mod bytes;
mod hierarchy;
mod launch;
mod optimizer;
mod outer;
mod parameters;
mod projection;
mod snapshot;

pub(super) use launch::{replay_nonfinite, replay_overflow};
pub(super) use launch::run as run_hnet_training;
pub(super) use launch::{EvaluationData, evaluate as evaluate_hnet};

const OUTER_LAYERS: usize = 4;

#[derive(Debug)]
struct RoutedCapacityExceeded {
    batch: u32,
    stride: u32,
    routed_chunks: u32,
}

impl std::fmt::Display for RoutedCapacityExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "H-Net routing produced {} sequences with {} aligned chunks each; native backbone capacity is {} by {}",
            self.batch, self.stride, GPT2_BATCH_SIZE, GPT2_SEQ_LEN
        )
    }
}

impl std::error::Error for RoutedCapacityExceeded {}

pub(super) fn outer_qkv_gradient_section(
    name: &str,
    values: usize,
    offset: usize,
    chunk_values: usize,
) -> Option<&'static str> {
    use gpt2_nvfp4::KDA_CHUNK_SIZE;
    use parameters::{OUTER_WIDTH as WIDTH, packed_qkv_width};

    if !(name.starts_with("hnet.encoder.") || name.starts_with("hnet.decoder."))
        || !name.ends_with(".qkv")
        || values != packed_qkv_width() * WIDTH
    {
        return None;
    }

    // The outer KDA projection stores full width matrices followed by one
    // beta row per head and the alignment padding.
    let projection = WIDTH * WIDTH;
    let sections = [
        ("query", projection),
        ("key", 2 * projection),
        ("value", 3 * projection),
        ("decay", 4 * projection),
        ("beta", 4 * projection + (WIDTH / KDA_CHUNK_SIZE) * WIDTH),
        ("padding", values),
    ];
    let (section, end) = sections.into_iter().find(|&(_, end)| offset < end)?;
    (offset + chunk_values <= end).then_some(section)
}

pub(in crate::training) struct RoutedBackboneTape<'trainer, 'stage, 'plan, 'scale> {
    documents: Option<gpt2_nvfp4::BackboneDocuments>,
    trainer: &'trainer mut Trainer,
    stage: &'stage HnetStage,
    plan: &'stage StagePlan<'plan>,
    output: DeviceBuffer<u16>,
    norm: &'stage RmsNormModule,
    norm_tape: RmsTape<'scale>,
}

impl Trainer {
    pub(in crate::training) fn forward_routed_backbone<'trainer, 'stage, 'plan, 'scale>(
        &'trainer mut self,
        stage: &'stage HnetStage,
        plan: &'stage StagePlan<'plan>,
        encoded: &DeviceBuffer<u16>,
        learned_padding: Option<&DeviceBuffer<u16>>,
        norm: &'stage RmsNormModule,
        scale: Nvfp4DeviceTensor<'scale>,
    ) -> AppResult<RoutedBackboneTape<'trainer, 'stage, 'plan, 'scale>> {
        let (output, norm_tape, documents) =
            self.forward_routed_features(stage, plan, encoded, learned_padding, norm, scale, true)?;
        Ok(RoutedBackboneTape {
            documents,
            trainer: self,
            stage,
            plan,
            output,
            norm,
            norm_tape,
        })
    }

    fn forward_routed_features<'scale>(
        &mut self,
        stage: &HnetStage,
        plan: &StagePlan<'_>,
        encoded: &DeviceBuffer<u16>,
        learned_padding: Option<&DeviceBuffer<u16>>,
        norm: &RmsNormModule,
        scale: Nvfp4DeviceTensor<'scale>,
        training: bool,
    ) -> AppResult<(DeviceBuffer<u16>, RmsTape<'scale>, Option<gpt2_nvfp4::BackboneDocuments>)> {
        self.ensure_ready()?;
        if self.engram.is_some() || self.latent_feedback.is_some() {
            return Err(
                "a routed backbone has neither token-indexed Engram nor token feedback".into(),
            );
        }
        let batch_size = plan.batch();
        let seq_len = plan.inner_stride();
        if batch_size as usize > GPT2_BATCH_SIZE || seq_len as usize > GPT2_SEQ_LEN {
            return Err(RoutedCapacityExceeded {
                batch: batch_size,
                stride: seq_len,
                routed_chunks: plan.routed_chunks(),
            }
            .into());
        }
        if plan.features() as usize > GPT2_N_EMBD
            || !seq_len.is_multiple_of(GPT2_MLP_ROUTE_TILE as u32)
            || !plan.uses_stream(&self.runtime.stream)
        {
            return Err("routed chunks do not fit the native backbone shape or stream".into());
        }

        if training {
            schedule_free::materialize_backbone_training_weights(
                &self.runtime,
                &mut self.uploaded,
                &mut self.buffers.optimizer,
                &self.buffers.optimizer_state,
                &self.buffers.backward,
            )?;
            if let (Some(mhc), Some(weights)) = (&mut self.mhc, &mut self.uploaded.mhc) {
                mhc.materialize(
                    &self.runtime,
                    weights,
                    &mut self.buffers.optimizer,
                    schedule_free_beta(self.buffers.optimizer_state.next_step()),
                    false,
                )?;
            }
        }
        let chunks = stage.gather(plan, encoded)?;
        let inner_width = GPT2_N_EMBD as u32;
        stage.write_residual(
            plan,
            &chunks,
            inner_width,
            learned_padding,
            &mut self.buffers.residual,
        )?;
        let inner_spans = plan.read_inner_document_spans()?;
        #[cfg(feature = "kda-backward-inspection")]
        if rust_kernels_cuda::attention::kda_inspection::requested_block().is_some() {
            eprintln!("hnet_replay_inner_document_spans stride={seq_len} spans={inner_spans:?}");
        }
        let documents = inner_spans
            .map(|spans| gpt2_nvfp4::BackboneDocuments::from_spans(
                &self.runtime.stream, batch_size, seq_len, &spans,
            ))
            .transpose()?;
        self.forward_pass(
            ForwardInput::Residual {
                batch_size,
                seq_len,
                documents: documents.as_ref(),
            },
            false,
            false,
            false,
        )?;
        let (output, tape) = norm.represented(RmsForward {
            stream: &self.runtime.stream,
            residual: &self.buffers.residual,
            lengths: plan.inner_lengths(),
            scale,
            shape: RmsShape {
                batch: batch_size,
                stride: seq_len,
                width: inner_width,
                output_width: plan.features(),
            },
        })?;
        Ok((output, tape, documents))
    }
}

#[cfg(test)]
mod tests;

impl RoutedBackboneTape<'_, '_, '_, '_> {
    pub(in crate::training) fn output(&self) -> &DeviceBuffer<u16> {
        &self.output
    }

    /// Return the compact adjoint in the exact shape of the original gather.
    /// The caller scatters it and adds the encoder residual and router paths.
    pub(in crate::training) fn backward(
        self,
        output_gradient: &DeviceBuffer<f32>,
        transform_weight_gradients: bool,
    ) -> AppResult<(WidthAdjoints, DeviceBuffer<f32>)> {
        let inner_width = GPT2_N_EMBD as u32;
        let (output_gradient, scale_gradient) = self.norm.backward(
            &self.trainer.runtime.stream,
            self.norm_tape,
            output_gradient,
        )?;
        self.trainer.enqueue_residual_backward(
            self.plan.batch(),
            self.plan.inner_stride(),
            &output_gradient,
            self.documents.as_ref(),
            transform_weight_gradients,
        )?;
        let width = self.stage.split_input_adjoint(
            self.plan,
            &self.trainer.buffers.backward.d_embedding_residual,
            inner_width,
        )?;
        Ok((width, scale_gradient))
    }
}
