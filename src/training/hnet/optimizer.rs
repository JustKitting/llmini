use cuda_core::DeviceBuffer;
use gpt2_nvfp4::{GPT2_N_HEAD, Gpt2Rng};
use rust_kernels_cuda::{hnet_stage::RatioObjective, optimizer::KDA_QK_CLIP_TAU};
use serde_json::{Value, json};

use super::{Trainer, bytes::ByteBatch, hierarchy::HierarchyScratch, parameters::Parameters};
use crate::{
    AppResult,
    training::{
        OptimizerTrace,
        grad_clip::GradientClipBuffers,
        learning_rate::schedule_free_beta,
        optimizer_apply::{WeightUpdateArgs, apply_backbone_weight_updates},
        optimizer_muon::MuonPointerTables,
    },
};

pub(super) struct HnetStep {
    pub backbone_rows: u32,
    pub routed_chunks: u32,
    pub byte_ce: f32,
    pub ratio_loss: f32,
    pub optimizer: OptimizerTrace,
}

impl HnetStep {
    pub fn has_nonfinite(&self) -> bool {
        !(self.byte_ce + self.ratio_loss).is_finite()
            || !self.optimizer.grad_norm.is_finite()
            || self.optimizer.skip_non_finite
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hnet_separates_finite_spike_rejections_from_numerical_failures() {
        let mut step = HnetStep {
            backbone_rows: 128,
            routed_chunks: 103,
            byte_ce: 5.0,
            ratio_loss: 0.03,
            optimizer: OptimizerTrace {
                grad_norm: 2.0,
                update_skipped: true,
                skip_grad_norm_spike: true,
                ..OptimizerTrace::default()
            },
        };
        assert!(!step.has_nonfinite());

        step.optimizer.skip_non_finite = true;
        assert!(step.has_nonfinite());
        step.optimizer.skip_non_finite = false;
        step.optimizer.grad_norm = f32::INFINITY;
        assert!(step.has_nonfinite());
        step.optimizer.grad_norm = 2.0;
        step.ratio_loss = f32::NAN;
        assert!(step.has_nonfinite());
    }
}

impl Trainer {
    // The norms are produced by backward even on a rejected update. Its
    // previous clipping factors are stale, so only report those on acceptance.
    pub(super) fn backbone_qk_report(&self, skipped: bool) -> AppResult<Value> {
        let stream = &self.runtime.stream;
        let norms = self
            .buffers
            .scratch
            .attention_core
            .qk_norm_max()
            .to_host_vec(stream)?;
        let factors = (!skipped)
            .then(|| self.buffers.optimizer.kda_clip_factors.to_host_vec(stream))
            .transpose()?;
        let layers: Vec<_> = norms
            .chunks_exact(2 * GPT2_N_HEAD)
            .enumerate()
            .map(|(layer, norms)| {
                let (query, key) = norms.split_at(GPT2_N_HEAD);
                let start = layer * GPT2_N_HEAD;
                json!({
                    "query_norm_max":query, "key_norm_max":key,
                    "applied_factor":factors.as_ref().map(|v| &v[start..start + GPT2_N_HEAD]),
                })
            })
            .collect();
        Ok(json!({"tau":KDA_QK_CLIP_TAU, "layers":layers}))
    }

    pub(super) fn train_hnet_step(
        &mut self,
        scratch: &mut HierarchyScratch,
        parameters: &mut Parameters,
        batch: &ByteBatch,
        ratio: RatioObjective,
        rng: &mut Gpt2Rng,
    ) -> AppResult<HnetStep> {
        let step = self.buffers.optimizer_state.next_step();
        let mut pass = self.compute_hnet_gradients(scratch, parameters, batch, ratio, rng, true)?;
        let loss = pass.byte_ce + pass.ratio_loss;
        let result = self
            .update_hnet_backbone(pass.backbone_rows, Some(loss))
            .map_err(|error| format!("routed backbone update: {error}"))?;
        parameters
            .update(&self.runtime, step, &result, scratch.outer.qk_norm_max(), rng)
            .map_err(|error| format!("outer weight update: {error}"))?;
        pass.optimizer = result.trace;
        Ok(pass)
    }

    fn compute_hnet_gradients(
        &mut self,
        scratch: &mut HierarchyScratch,
        parameters: &mut Parameters,
        batch: &ByteBatch,
        ratio: RatioObjective,
        rng: &mut Gpt2Rng,
        transform_weight_gradients: bool,
    ) -> AppResult<HnetStep> {
        parameters.materialize(
            &self.runtime,
            &mut self.buffers.optimizer,
            schedule_free_beta(self.buffers.optimizer_state.next_step()),
        )
        .map_err(|error| format!("outer weight materialization: {error}"))?;
        let (weights, gradients) = parameters.training_views();
        let (adjoints, lookup) = self.backward_hnet_bytes(
            scratch,
            batch,
            weights.embedding,
            weights.hierarchy(),
            gradients,
            ratio,
            rng,
            transform_weight_gradients,
        )?;
        let stream = &self.runtime.stream;
        parameters
            .bind_gradients(stream, &adjoints, &lookup)
            .map_err(|error| format!("outer gradient binding: {error}"))?;
        let nll_sum: f32 = adjoints.byte_losses.to_host_vec(stream)?.into_iter().sum();
        let ratio_loss = adjoints.ratio_loss.to_host_vec(stream)?[0];
        let byte_ce = nll_sum / batch.scored_targets as f32;
        Ok(HnetStep {
            backbone_rows: adjoints.backbone_rows,
            routed_chunks: adjoints.routed_chunks,
            byte_ce,
            ratio_loss,
            optimizer: OptimizerTrace::default(),
        })
    }

    /// Re-run the rejected batch while its pre-update optimizer state is still live.
    /// The second pass restores the normal transformed gradients and reductions.
    pub(super) fn replay_hnet_gradients(
        &mut self,
        scratch: &mut HierarchyScratch,
        parameters: &mut Parameters,
        batch: &ByteBatch,
        ratio: RatioObjective,
        rng_states: [u64; 2],
        attempt: usize,
    ) -> AppResult<Value> {
        let tables = &self.buffers.muon_tables;
        let physical_matrices: Vec<u64> = tables
            .matrix_grad_ranges()
            .into_iter()
            .map(|(ptr, _)| ptr)
            .collect();
        let physical_clip = GradientClipBuffers::new_backbone(
            &self.runtime.stream,
            &self.buffers.backward,
            tables,
            &parameters.named_gradients(),
            &physical_matrices,
        )?;
        let next_rng = self.rng.clone();
        let mut replay = |trainer: &mut Trainer, transform_weight_gradients| -> AppResult<Value> {
            trainer.rng = Gpt2Rng::new(rng_states[0]);
            let mut outer_rng = Gpt2Rng::new(rng_states[1]);
            let pass = trainer.compute_hnet_gradients(
                scratch, parameters, batch, ratio, &mut outer_rng, transform_weight_gradients,
            )?;
            let norm = trainer
                .buffers
                .grad_clip
                .clip(&trainer.runtime.stream, &trainer.runtime.optimizer)?
                .norm;
            let mut report = trainer.completed_gradient_components(attempt, norm)?;
            report["scope"] = json!("in_process_gradient_replay");
            report["source"] = json!("Native backward and norm reduction before any optimizer update");
            report["byte_ce"] = json!(pass.byte_ce);
            report["ratio_loss"] = json!(pass.ratio_loss);
            report["routed_chunks"] = json!(pass.routed_chunks);
            report["backbone_rows"] = json!(pass.backbone_rows);
            Ok(report)
        };
        let training_clip = std::mem::replace(&mut self.buffers.grad_clip, physical_clip);
        let physical = replay(self, false);
        self.buffers.grad_clip = training_clip;
        let training = replay(self, true);
        self.rng = next_rng;
        Ok(json!({
            "physical": physical?,
            "training": training?,
        }))
    }

    /// Install the routed-backbone update tables and include the hierarchy's
    /// parameter gradients in the same norm reduction. These buffers must
    /// keep their device addresses for the lifetime of the training loop.
    pub(super) fn prepare_hnet_optimizer(
        &mut self,
        hierarchy_gradients: &[(&str, &DeviceBuffer<f32>)],
    ) -> AppResult {
        self.ensure_ready()?;
        if self.engram.is_some() || self.latent_feedback.is_some() {
            return Err("token-indexed modules do not have a routed-backbone update".into());
        }
        let stream = &self.runtime.stream;
        let tables = MuonPointerTables::new_backbone(
            stream,
            &self.uploaded,
            &self.buffers.backward,
            &self.buffers.optimizer_state,
            self.mhc.as_ref(),
        )?;
        let mut extra = hierarchy_gradients.to_vec();
        let recompute = self.mhc.as_ref().map_or_else(Vec::new, |mhc| {
            extra.extend(mhc.named_gradients());
            mhc.units
                .iter()
                .map(|unit| unit.grad.cu_deviceptr())
                .collect()
        });
        let clip = GradientClipBuffers::new_backbone(
            stream,
            &self.buffers.backward,
            &tables,
            &extra,
            &recompute,
        )?;
        self.buffers.muon_tables = tables;
        self.buffers.grad_clip = clip;
        self.buffers.optimizer_state.invalidate_scheduled_values();
        self.buffers.optimizer_state.invalidate_training_weights();
        Ok(())
    }

    pub(super) fn update_hnet_backbone(
        &mut self,
        rows: u32,
        observed_loss: Option<f32>,
    ) -> AppResult<crate::training::optimizer_apply::WeightUpdateResult> {
        let updates = apply_backbone_weight_updates(WeightUpdateArgs {
            stream: &self.runtime.stream,
            runtime: &self.runtime,
            batch: rows,
            uploaded: &mut self.uploaded,
            grads: &mut self.buffers.backward,
            next_latent_grads: &mut self.buffers.next_latent_grads,
            observed_loss,
            scratch: &mut self.buffers.optimizer,
            state: &mut self.buffers.optimizer_state,
            muon: &mut self.buffers.muon,
            muon_tables: &self.buffers.muon_tables,
            tape: &self.buffers.tape,
            qk_norm_max: self.buffers.scratch.attention_core.qk_norm_max(),
            grad_clip: &mut self.buffers.grad_clip,
        })?;
        if !updates.trace.update_skipped
            && let Some(mhc) = &mut self.mhc
        {
            mhc.update_vectors(
                &self.runtime,
                self.buffers.optimizer_state.step,
                updates.average_coefficient,
                updates.grad_scale,
            )?;
        }
        Ok(updates)
    }
}
