use cuda_core::DeviceBuffer;
use gpt2_nvfp4::{AttentionCoreScratchBuffers, GPT2_MLP_ROUTE_TILE, Gpt2Rng, RowwiseNvfp4Buffers};
use rust_kernels_cuda::{
    attention::KdaSequenceRanges,
    embedding::EmbeddingArgs,
    hnet_byte_head::{BYTE_BOS, BYTE_LOGIT_STRIDE, ByteHeadModule, ByteLossArgs, ByteProjection},
    hnet_rms_norm::{RmsForward, RmsNormModule, RmsShape, RmsTape},
    hnet_stage::{HnetDocumentSpans, HnetStage, RatioObjective, StagePlan, StageShape},
    linear_backward::{
        LinearBackwardInputTranspose, LinearBackwardMsEdenArgs, LinearBackwardMsEdenScratchBuffers,
        LinearBackwardWeightTranspose,
    },
    nvfp4_tma_matmul::tma::TmaNvfp4DeviceScaleDescriptors,
    optimizer::EmbeddingLookupGradArgs,
};

use super::{
    OUTER_LAYERS, Trainer,
    bytes::ByteBatch,
    outer::{OuterBlockGradients, OuterScratch, OuterTape, OuterWeights},
    projection::{StageParameterAdjoints, StageProjectionScratch, StageProjections, StageWeights},
};
use crate::{AppResult, training::runtime::Runtime, upload::UploadedNvfp4};

pub(super) struct HierarchyBatch<'a> {
    pub packed: Option<&'a PackedOuter>,
    pub inputs: &'a DeviceBuffer<u32>,
    pub embeddings: &'a mut DeviceBuffer<f32>,
    pub valid_lengths: &'a DeviceBuffer<u32>,
    pub targets: &'a DeviceBuffer<u32>,
    pub scored_targets: u32,
}

struct EmbeddedBatch {
    packed: Option<PackedOuter>,
    inputs: DeviceBuffer<u32>,
    targets: DeviceBuffer<u32>,
    lengths: DeviceBuffer<u32>,
    embeddings: DeviceBuffer<f32>,
    scored_targets: u32,
}

pub(super) struct PackedOuter {
    documents: HnetDocumentSpans,
    ranges: KdaSequenceRanges,
}

impl EmbeddedBatch {
    fn view(&mut self) -> HierarchyBatch<'_> {
        HierarchyBatch {
            packed: self.packed.as_ref(),
            inputs: &self.inputs,
            embeddings: &mut self.embeddings,
            valid_lengths: &self.lengths,
            targets: &self.targets,
            scored_targets: self.scored_targets,
        }
    }
}

pub(super) struct HierarchyWeights<'a> {
    pub encoder: &'a [OuterWeights<'a>],
    pub decoder: &'a [OuterWeights<'a>],
    pub encoder_norm: &'a UploadedNvfp4,
    pub backbone_norm: &'a UploadedNvfp4,
    pub decoder_norm: &'a UploadedNvfp4,
    pub stage: StageWeights<'a>,
    pub width_padding: Option<&'a DeviceBuffer<u16>>,
    pub byte_readout: &'a UploadedNvfp4,
}

pub(super) struct OuterGradients<'a> {
    pub encoder: Vec<OuterBlockGradients<'a>>,
    pub decoder: Vec<OuterBlockGradients<'a>>,
}

pub(super) struct HierarchyAdjoints {
    pub backbone_rows: u32,
    pub routed_chunks: u32,
    pub byte_losses: DeviceBuffer<f32>,
    pub ratio_loss: DeviceBuffer<f32>,
    pub embeddings: DeviceBuffer<f32>,
    pub encoder_norm: DeviceBuffer<f32>,
    pub backbone_norm: DeviceBuffer<f32>,
    pub decoder_norm: DeviceBuffer<f32>,
    pub stage: StageParameterAdjoints,
    pub width_padding: Option<DeviceBuffer<f32>>,
    pub byte_readout: DeviceBuffer<f32>,
}

#[derive(Debug, PartialEq)]
pub(super) struct HnetScores {
    pub losses: Vec<f32>,
    pub routed_chunks: u32,
    pub backbone_rows: u32,
}

pub(super) struct HierarchyScratch {
    capacity_stride: u32,
    shape: StageShape,
    stage: HnetStage,
    stage_projection: StageProjectionScratch,
    pub(super) outer: OuterScratch,
    norms: RmsNormModule,
    byte: ByteReadoutScratch,
}

struct ByteReadoutScratch {
    byte_head: ByteHeadModule,
    byte_descriptors: TmaNvfp4DeviceScaleDescriptors,
    byte_backward: LinearBackwardMsEdenScratchBuffers,
    row_amax: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    d_logits: DeviceBuffer<f32>,
}

impl HierarchyScratch {
    pub(super) fn capacity_shape(&self) -> (u32, u32) {
        (self.shape.batch, self.capacity_stride)
    }

    // Keep the CUDA allocations at capacity and change only the active launch dimensions.
    fn select_stride(&mut self, stride: u32) -> AppResult<StageShape> {
        let alignment = GPT2_MLP_ROUTE_TILE as u32;
        if stride == 0
            || stride > self.capacity_stride
            || (stride != self.capacity_stride && !stride.is_multiple_of(alignment))
        {
            return Err("H-Net byte stride exceeds scratch capacity or is unaligned".into());
        }
        self.shape.outer_stride = stride;
        self.outer.set_stride(stride);
        self.stage_projection.set_rows(self.shape.batch * stride);
        Ok(self.shape)
    }

    #[cfg(test)]
    pub(super) fn assert_byte_pack_matches_rescan(
        &self,
        runtime: &Runtime,
        seeds: [u32; 2],
    ) -> AppResult {
        super::tests::assert_gradient_pack_matches_rescan(
            runtime,
            &self.byte.d_logits,
            &self.byte.byte_backward,
            self.shape.batch * self.shape.outer_stride,
            BYTE_LOGIT_STRIDE,
            seeds,
        )
    }

    pub fn new(
        runtime: &Runtime,
        batch: u32,
        stride: u32,
        width: u32,
        rms: bool,
    ) -> AppResult<Self> {
        let shape = StageShape {
            batch,
            outer_stride: stride,
            features: width,
            router_width: width,
            inner_alignment: GPT2_MLP_ROUTE_TILE as u32,
        };
        let rows = batch
            .checked_mul(stride)
            .ok_or("H-Net byte rows overflow")?;
        let logit_values = rows
            .checked_mul(BYTE_LOGIT_STRIDE)
            .ok_or("H-Net byte logits overflow")? as usize;
        let stream = &runtime.stream;
        Ok(Self {
            capacity_stride: stride,
            shape,
            stage: runtime.hnet_stage_module()?,
            stage_projection: StageProjectionScratch::new(runtime, shape)?,
            outer: OuterScratch::new(runtime, batch, stride, width, rms)?,
            norms: runtime.hnet_rms_norm_module()?,
            byte: ByteReadoutScratch {
                byte_head: runtime.hnet_byte_head_module()?,
                byte_descriptors: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
                byte_backward: LinearBackwardMsEdenScratchBuffers::new(
                    stream,
                    rows as usize,
                    width as usize,
                    BYTE_LOGIT_STRIDE as usize,
                )?,
                row_amax: DeviceBuffer::zeroed(stream, rows as usize)?,
                logits: DeviceBuffer::zeroed(stream, logit_values)?,
                d_logits: DeviceBuffer::zeroed(stream, logit_values)?,
            },
        })
    }
}

impl ByteReadoutScratch {
    fn score(
        &mut self,
        runtime: &Runtime,
        decoded: &DeviceBuffer<f32>,
        targets: &DeviceBuffer<u32>,
        scored_targets: u32,
        weights: &UploadedNvfp4,
        shape: StageShape,
    ) -> AppResult<(DeviceBuffer<f32>, RowwiseNvfp4Buffers)> {
        let rows = shape.batch * shape.outer_stride;
        let width = shape.features;
        if weights.scale_k != width || weights.scale_rows != BYTE_LOGIT_STRIDE {
            return Err("H-Net byte readout has the wrong dimensions".into());
        }
        let stream = &runtime.stream;
        let mut saved = RowwiseNvfp4Buffers::new(stream, decoded.len(), rows as usize)?;
        saved.scratch().quantize_row_amax(
            &runtime.quant,
            stream,
            decoded,
            &mut self.row_amax,
            rows,
            width,
        )?;
        self.byte_head.project(ByteProjection {
            stream,
            tma: &runtime.tma_gemm,
            descriptors: &mut self.byte_descriptors,
            decoder_values: saved.rowwise(),
            weights: weights.device(),
            logits: &mut self.logits,
            rows,
            width,
        })?;
        let mut losses = DeviceBuffer::zeroed(stream, rows as usize)?;
        self.byte_head.loss(ByteLossArgs {
            stream,
            logits: &self.logits,
            targets,
            losses: &mut losses,
            dlogits: &mut self.d_logits,
            row_amax: &mut self.byte_backward.e_h.chunk_amax,
            rows,
            valid_targets: scored_targets,
        })?;
        Ok((losses, saved))
    }

    fn readout(
        &mut self,
        runtime: &Runtime,
        decoded: &DeviceBuffer<f32>,
        batch: &HierarchyBatch<'_>,
        weights: &UploadedNvfp4,
        shape: StageShape,
        rng: &mut Gpt2Rng,
    ) -> AppResult<(DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>)> {
        let (losses, saved) = self.score(
            runtime,
            decoded,
            batch.targets,
            batch.scored_targets,
            weights,
            shape,
        )?;
        let stream = &runtime.stream;
        let rows = shape.batch * shape.outer_stride;
        let width = shape.features;
        let mut d_weight = DeviceBuffer::zeroed(stream, (width * BYTE_LOGIT_STRIDE) as usize)?;
        let mut d_decoder = DeviceBuffer::zeroed(stream, decoded.len())?;
        runtime.linear.backward_ms_eden(LinearBackwardMsEdenArgs {
            stream,
            quant_module: &runtime.quant,
            e: &self.d_logits,
            weight_t: LinearBackwardWeightTranspose::Nvfp4(weights.device()),
            input_t: LinearBackwardInputTranspose::RowwiseNvfp4(saved.rowwise()),
            scratch: self.byte_backward.as_args(),
            dinput: &mut d_decoder,
            dweight: &mut d_weight,
            dbias: None,
            token_count: rows,
            input_dim: width,
            output_dim: BYTE_LOGIT_STRIDE,
            sign_seed: rng.next_u32(),
            scale_seed: rng.next_u32(),
            precomputed_e_amax_chunks: Some(rows),
        })?;
        Ok((losses, d_decoder, d_weight))
    }
}

impl Trainer {
    pub(super) fn backward_hnet_bytes(
        &mut self,
        scratch: &mut HierarchyScratch,
        batch: &ByteBatch,
        embedding: &UploadedNvfp4,
        weights: HierarchyWeights<'_>,
        gradients: OuterGradients<'_>,
        ratio: RatioObjective,
        rng: &mut Gpt2Rng,
    ) -> AppResult<(HierarchyAdjoints, DeviceBuffer<f32>)> {
        let shape = scratch.select_stride(batch.stride)?;
        let rows = shape.batch * shape.outer_stride;
        let stream = self.runtime.stream.clone();
        let mut embedded = embed_byte_batch(&self.runtime, batch, shape, embedding)
            .map_err(|error| format!("byte embedding: {error}"))?;
        let adjoints = self.backward_hnet(
            scratch,
            embedded.view(),
            embedding,
            weights,
            gradients,
            ratio,
            rng,
        )?;
        let mut lookup = DeviceBuffer::zeroed(&stream, embedding.len)?;
        self.runtime
            .optimizer
            .add_embedding_lookup_grad(EmbeddingLookupGradArgs {
                stream: &stream,
                tokens: &embedded.inputs,
                d_embedding_residual: &adjoints.embeddings,
                d_token_embedding: &mut lookup,
                token_count: rows,
                embedding_dim: shape.features,
            })?;
        Ok((adjoints, lookup))
    }

    /// The caller materializes the averaged parameters once before scanning the holdout.
    pub(super) fn score_hnet_bytes(
        &mut self,
        scratch: &mut HierarchyScratch,
        batch: &ByteBatch,
        embedding: &UploadedNvfp4,
        weights: HierarchyWeights<'_>,
        ratio: RatioObjective,
    ) -> AppResult<HnetScores> {
        let shape = scratch.select_stride(batch.stride)?;
        let mut embedded = embed_byte_batch(&self.runtime, batch, shape, embedding)?;
        let (projections, _) = project_encoder(
            &self.runtime,
            scratch,
            &mut self.buffers.scratch.attention_core,
            &mut embedded.embeddings,
            &embedded.lengths,
            &weights,
            embedded.packed.as_ref(),
        )?;
        let stream = self.runtime.stream.clone();
        let stage = &scratch.stage;
        let plan = route(
            stage,
            &stream,
            &projections.query,
            &projections.key,
            &embedded.lengths,
            shape,
            ratio,
            embedded.packed.as_ref(),
        )?;
        let (inner, _, _) = self.forward_routed_features(
            stage,
            &plan,
            &projections.encoded,
            weights.width_padding,
            &scratch.norms,
            weights.backbone_norm.device(),
            false,
        )?;
        let smoothed = stage.smooth_chunks(&plan, &inner)?;
        let mut decoder_input = stage.decoder_input(
            &smoothed,
            &projections.residual,
            weights.stage.residual_bias.device(),
        )?;
        forward_stack(
            &self.runtime,
            &mut scratch.outer,
            &mut self.buffers.scratch.attention_core,
            weights.decoder,
            &mut decoder_input,
            embedded.packed.as_ref(),
        )?;
        let (decoded, _) = normalize_outer(
            &scratch.norms,
            &self.runtime,
            shape,
            &embedded.lengths,
            &decoder_input,
            weights.decoder_norm,
        )?;
        drop(decoder_input);
        let (losses, _) = scratch.byte.score(
            &self.runtime,
            &decoded,
            &embedded.targets,
            embedded.scored_targets,
            weights.byte_readout,
            shape,
        )?;
        Ok(HnetScores {
            losses: losses.to_host_vec(&stream)?,
            routed_chunks: plan.routed_chunks(),
            backbone_rows: plan.batch() * plan.inner_stride(),
        })
    }

    /// Differentiate the native byte hierarchy. The trunk gradients stay in
    /// the trainer's existing optimizer buffers, and the outer adjoints are
    /// written into the supplied encoder and decoder gradient buffers.
    pub(super) fn backward_hnet(
        &mut self,
        scratch: &mut HierarchyScratch,
        batch: HierarchyBatch<'_>,
        embedding: &UploadedNvfp4,
        weights: HierarchyWeights<'_>,
        gradients: OuterGradients<'_>,
        ratio: RatioObjective,
        rng: &mut Gpt2Rng,
    ) -> AppResult<HierarchyAdjoints> {
        let (
            StageProjections {
                encoded: represented,
                query,
                key,
                residual,
                tape,
            },
            encoder_normalization,
        ) = project_encoder(
            &self.runtime,
            scratch,
            &mut self.buffers.scratch.attention_core,
            batch.embeddings,
            batch.valid_lengths,
            &weights,
            batch.packed,
        )?;
        let stream = self.runtime.stream.clone();
        let stage = &scratch.stage;
        let plan = route(
            stage,
            &stream,
            &query,
            &key,
            batch.valid_lengths,
            scratch.shape,
            ratio,
            batch.packed,
        )
        .map_err(|error| format!("chunk routing: {error}"))?;
        let backbone_rows = plan.batch() * plan.inner_stride();
        let routed_chunks = plan.routed_chunks();
        let inner = self
            .forward_routed_backbone(
                stage,
                &plan,
                &represented,
                weights.width_padding,
                &scratch.norms,
                weights.backbone_norm.device(),
            )
            .map_err(|error| {
                if error.is::<super::RoutedCapacityExceeded>() {
                    error
                } else {
                    format!(
                        "routed backbone forward (stride {}): {error}",
                        plan.inner_stride()
                    )
                    .into()
                }
            })?;
        drop(represented);
        let smoothed = stage
            .smooth_chunks(&plan, &inner.output)
            .map_err(|error| format!("chunk smoothing: {error}"))?;
        let mut decoder_input = stage
            .decoder_input(&smoothed, &residual, weights.stage.residual_bias.device())
            .map_err(|error| format!("decoder input: {error}"))?;
        drop(residual);
        let decoder = forward_stack(
            &inner.trainer.runtime,
            &mut scratch.outer,
            &mut inner.trainer.buffers.scratch.attention_core,
            weights.decoder,
            &mut decoder_input,
            batch.packed,
        )
        .map_err(|error| format!("outer decoder: {error}"))?;
        let (decoded, decoder_normalization) = normalize_outer(
            &scratch.norms,
            &inner.trainer.runtime,
            scratch.shape,
            batch.valid_lengths,
            &decoder_input,
            weights.decoder_norm,
        )
        .map_err(|error| format!("outer decoder normalization: {error}"))?;
        drop(decoder_input);
        // The decoder tape is independent of the byte loss and projection scratch.
        let (byte_losses, d_readout, byte_readout) = scratch
            .byte
            .readout(
                &inner.trainer.runtime,
                &decoded,
                &batch,
                weights.byte_readout,
                scratch.shape,
                rng,
            )
            .map_err(|error| format!("byte readout backward: {error}"))?;
        drop(decoded);
        let (d_decoded, decoder_norm) = scratch
            .norms
            .backward(&stream, decoder_normalization, &d_readout)
            .map_err(|error| format!("outer decoder normalization backward: {error}"))?;
        drop(d_readout);
        let mut d_skip = backward_stack(
            &inner.trainer.runtime,
            &mut scratch.outer,
            &mut inner.trainer.buffers.scratch.attention_core,
            decoder,
            gradients.decoder,
            d_decoded,
            OUTER_LAYERS,
            rng,
            batch.packed,
        )
        .map_err(|error| {
            format!(
                "outer decoder backward (byte stride {}, routed stride {}): {error}",
                scratch.shape.outer_stride,
                plan.inner_stride(),
            )
        })?;
        stage.mask_decoder_input_adjoint(&plan, &mut d_skip)?;
        let route_adjoint = stage
            .backward(&smoothed, &d_skip)
            .map_err(|error| format!("chunk routing backward: {error}"))?;
        drop(smoothed);
        let (inner_adjoint, backbone_norm) =
            inner.backward(&route_adjoint.d_inner).map_err(|error| {
                format!(
                    "routed backbone backward (stride {}): {error}",
                    plan.inner_stride()
                )
            })?;
        let mut d_encoded = stage.scatter(&plan, &inner_adjoint.d_features)?;
        let ratio_loss = plan.into_ratio_loss();
        drop(query);
        drop(key);
        let stage = scratch
            .stage_projection
            .backward(
                &self.runtime,
                &mut scratch.outer,
                tape,
                &route_adjoint,
                &d_skip,
                &mut d_encoded,
                [rng.next_u32(), rng.next_u32()],
            )
            .map_err(|error| format!("router projections backward: {error}"))?;
        let (d_encoder, encoder_norm) = scratch
            .norms
            .backward(&stream, encoder_normalization, &d_encoded)
            .map_err(|error| format!("outer encoder normalization backward: {error}"))?;
        drop(d_encoded);
        // Rebuild the original encoder tape after the decoder tape is gone.
        // The byte input, weights and stream are the same as in the forward pass.
        self.runtime.embedding.token_embedding(EmbeddingArgs {
            stream: &stream,
            tokens: batch.inputs,
            token_embedding: embedding.device(),
            residual: batch.embeddings,
            hidden_len: (batch.inputs.len() as u32) * scratch.shape.features,
            embedding_dim: scratch.shape.features,
        })?;
        let encoder = forward_stack(
            &self.runtime,
            &mut scratch.outer,
            &mut self.buffers.scratch.attention_core,
            weights.encoder,
            batch.embeddings,
            batch.packed,
        )
        .map_err(|error| format!("outer encoder tape reconstruction: {error}"))?;
        let embeddings = backward_stack(
            &self.runtime,
            &mut scratch.outer,
            &mut self.buffers.scratch.attention_core,
            encoder,
            gradients.encoder,
            d_encoder,
            0,
            rng,
            batch.packed,
        )
        .map_err(|error| format!("outer encoder backward: {error}"))?;
        Ok(HierarchyAdjoints {
            backbone_rows,
            routed_chunks,
            byte_losses,
            ratio_loss,
            embeddings,
            encoder_norm,
            backbone_norm,
            decoder_norm,
            stage,
            width_padding: inner_adjoint.d_padding,
            byte_readout,
        })
    }
}

fn project_encoder<'a>(
    runtime: &Runtime,
    scratch: &mut HierarchyScratch,
    attention: &mut AttentionCoreScratchBuffers,
    embeddings: &mut DeviceBuffer<f32>,
    lengths: &DeviceBuffer<u32>,
    weights: &HierarchyWeights<'a>,
    packed: Option<&PackedOuter>,
) -> AppResult<(StageProjections<'a>, RmsTape<'a>)> {
    drop(
        forward_stack(
            runtime,
            &mut scratch.outer,
            attention,
            weights.encoder,
            embeddings,
            packed,
        )
        .map_err(|error| format!("outer encoder: {error}"))?,
    );
    let (encoded, tape) = normalize_outer(
        &scratch.norms,
        runtime,
        scratch.shape,
        lengths,
        embeddings,
        weights.encoder_norm,
    )
    .map_err(|error| format!("outer encoder normalization: {error}"))?;
    let projections = scratch
        .stage_projection
        .forward(runtime, &mut scratch.outer, weights.stage, &encoded)
        .map_err(|error| format!("router projections: {error}"))?;
    Ok((projections, tape))
}

pub(super) fn replay_route(
    runtime: &Runtime,
    batch: &ByteBatch,
    embedding: &UploadedNvfp4,
    weights: HierarchyWeights<'_>,
    ratio: RatioObjective,
    outer_rms_norm: bool,
) -> AppResult<(u32, u32)> {
    let mut probe = RouterProbe::new(
        runtime,
        batch.lengths.len() as u32,
        batch.stride,
        embedding.scale_k,
        outer_rms_norm,
    )?;
    probe.with_plan(runtime, batch, embedding, weights, ratio, |plan| {
        runtime.stream.synchronize()?;
        Ok((plan.inner_stride(), plan.routed_chunks()))
    })
}

pub(super) struct RouterProbe {
    scratch: HierarchyScratch,
    attention: AttentionCoreScratchBuffers,
}

impl RouterProbe {
    pub fn new(
        runtime: &Runtime,
        batch_size: u32,
        capacity: u32,
        width: u32,
        outer_rms_norm: bool,
    ) -> AppResult<Self> {
        Ok(Self {
            scratch: HierarchyScratch::new(runtime, batch_size, capacity, width, outer_rms_norm)?,
            attention: AttentionCoreScratchBuffers::for_kda(
                &runtime.stream,
                batch_size,
                capacity,
                width / gpt2_nvfp4::KDA_CHUNK_SIZE as u32,
            )?,
        })
    }

    pub fn with_plan<T>(
        &mut self,
        runtime: &Runtime,
        batch: &ByteBatch,
        embedding: &UploadedNvfp4,
        weights: HierarchyWeights<'_>,
        ratio: RatioObjective,
        visit: impl FnOnce(&StagePlan<'_>) -> AppResult<T>,
    ) -> AppResult<T> {
        let shape = self.scratch.select_stride(batch.stride)?;
        let mut embedded = embed_byte_batch(runtime, batch, shape, embedding)?;
        let (projections, _) = project_encoder(
            runtime,
            &mut self.scratch,
            &mut self.attention,
            &mut embedded.embeddings,
            &embedded.lengths,
            &weights,
            embedded.packed.as_ref(),
        )?;
        let plan = route(
            &self.scratch.stage,
            &runtime.stream,
            &projections.query,
            &projections.key,
            &embedded.lengths,
            shape,
            ratio,
            embedded.packed.as_ref(),
        )?;
        visit(&plan)
    }
}

fn normalize_outer<'a>(
    module: &RmsNormModule,
    runtime: &Runtime,
    shape: StageShape,
    lengths: &DeviceBuffer<u32>,
    residual: &DeviceBuffer<f32>,
    scale: &'a UploadedNvfp4,
) -> AppResult<(DeviceBuffer<f32>, RmsTape<'a>)> {
    Ok(module.residual(RmsForward {
        stream: &runtime.stream,
        residual,
        lengths,
        scale: scale.device(),
        shape: RmsShape {
            batch: shape.batch,
            stride: shape.outer_stride,
            width: shape.features,
            output_width: shape.features,
        },
    })?)
}

fn embed_byte_batch(
    runtime: &Runtime,
    batch: &ByteBatch,
    shape: StageShape,
    embedding: &UploadedNvfp4,
) -> AppResult<EmbeddedBatch> {
    let rows = shape.batch * shape.outer_stride;
    if batch.lengths.len() != shape.batch as usize
        || batch.stride != shape.outer_stride
        || batch.inputs.len() != rows as usize
        || batch.targets.len() != rows as usize
        || embedding.scale_rows != BYTE_BOS + 1
        || embedding.scale_k != shape.features
    {
        return Err("byte batch or lookup table has the wrong dimensions for H-Net".into());
    }
    let stream = &runtime.stream;
    let packed = (!batch.document_spans.is_empty())
        .then(|| -> Result<PackedOuter, cuda_core::DriverError> {
            Ok(PackedOuter {
                documents: HnetDocumentSpans::from_host(
                    stream,
                    shape.batch,
                    shape.outer_stride,
                    &batch.document_spans,
                )?,
                ranges: KdaSequenceRanges::from_document_spans(
                    stream,
                    shape.batch,
                    shape.outer_stride,
                    &batch.document_spans,
                )?,
            })
        })
        .transpose()?;
    let features = rows * shape.features;
    let inputs = DeviceBuffer::from_host(stream, &batch.inputs)?;
    let targets = DeviceBuffer::from_host(stream, &batch.targets)?;
    let lengths = DeviceBuffer::from_host(stream, &batch.lengths)?;
    let mut embeddings = DeviceBuffer::zeroed(stream, features as usize)?;
    runtime.embedding.token_embedding(EmbeddingArgs {
        stream,
        tokens: &inputs,
        token_embedding: embedding.device(),
        residual: &mut embeddings,
        hidden_len: features,
        embedding_dim: shape.features,
    })?;
    Ok(EmbeddedBatch {
        packed,
        inputs,
        targets,
        lengths,
        embeddings,
        scored_targets: batch.scored_targets,
    })
}

fn route<'a>(
    stage: &HnetStage,
    stream: &'a cuda_core::CudaStream,
    query: &'a DeviceBuffer<u16>,
    key: &'a DeviceBuffer<u16>,
    lengths: &'a DeviceBuffer<u32>,
    shape: StageShape,
    objective: RatioObjective,
    packed: Option<&'a PackedOuter>,
) -> Result<StagePlan<'a>, cuda_core::DriverError> {
    if let Some(packed) = packed {
        stage.route_documents(
            stream,
            query,
            key,
            lengths,
            shape,
            objective,
            &packed.documents,
        )
    } else {
        stage.route(stream, query, key, lengths, shape, objective)
    }
}

fn forward_stack<'a>(
    runtime: &Runtime,
    scratch: &mut OuterScratch,
    attention: &mut AttentionCoreScratchBuffers,
    weights: &[OuterWeights<'a>],
    residual: &mut DeviceBuffer<f32>,
    packed: Option<&PackedOuter>,
) -> AppResult<Vec<OuterTape<'a>>> {
    if weights.is_empty() {
        return Err("H-Net outer stack has no blocks".into());
    }
    weights
        .iter()
        .map(|&weight| {
            scratch.forward(
                runtime,
                attention,
                weight,
                residual,
                packed.map(|p| &p.ranges),
            )
        })
        .collect()
}

fn backward_stack(
    runtime: &Runtime,
    scratch: &mut OuterScratch,
    attention: &mut AttentionCoreScratchBuffers,
    tapes: Vec<OuterTape<'_>>,
    gradients: Vec<OuterBlockGradients<'_>>,
    mut gradient: DeviceBuffer<f32>,
    layer_offset: usize,
    rng: &mut Gpt2Rng,
    packed: Option<&PackedOuter>,
) -> AppResult<DeviceBuffer<f32>> {
    if tapes.len() != gradients.len() {
        return Err("outer adjoints do not match the H-Net stack".into());
    }
    for (layer, (tape, adjoints)) in tapes.into_iter().zip(gradients).enumerate().rev() {
        gradient = tape.backward(
            runtime,
            scratch,
            attention,
            &gradient,
            adjoints,
            layer_offset + layer,
            [rng.next_u32(), rng.next_u32()],
            packed.map(|p| &p.ranges),
        )?;
    }
    Ok(gradient)
}
