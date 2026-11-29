use cuda_core::{DeviceBuffer, memory};
use gpt2_nvfp4::{
    AttentionCoreScratchBuffers, GPT2_LAYER_NORM_EPSILON, KDA_CHUNK_SIZE, RowwiseNvfp4Buffers,
};
use rust_kernels_cuda::{
    attention::{CausalAttentionBackwardTcArgs, CausalAttentionTcArgs, KdaSequenceRanges},
    hnet_rms_norm::{RmsForward, RmsNormModule, RmsShape, RmsTape},
    layer_norm::{GptLayerNormArgs, GptLayerNormSaveXhatF16Args},
    layer_norm_backward::{LayerNormBackwardInputAddArgs, LayerNormBackwardParamArgs},
    linear_backward::{
        LinearBackwardInputTranspose, LinearBackwardMsEdenArgs, LinearBackwardMsEdenScratchBuffers,
        LinearBackwardWeightTranspose,
    },
    lm_head::LmHeadTmaArgs,
    nvfp4_tma_matmul::tma::TmaNvfp4DeviceScaleDescriptors,
    residual::ResidualGradAccumulateArgs,
};

use serde_json::{Value, json};

use crate::{AppResult, training::runtime::Runtime, upload::UploadedNvfp4};

use super::OUTER_LAYERS;

const HEAD_DIM: u32 = KDA_CHUNK_SIZE as u32;
const PROJECTION_TILE: u32 = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    batch: u32,
    sequence: u32,
    rows: u32,
    width: u32,
    heads: u32,
    qkv: u32,
}

/// Shared launch storage for the encoder and decoder blocks at one level.
pub(super) struct OuterScratch {
    shape: Shape,
    rms: Option<(RmsNormModule, DeviceBuffer<u32>)>,
    projection: TmaNvfp4DeviceScaleDescriptors,
    qkv_backward: LinearBackwardMsEdenScratchBuffers,
    pub(super) output_backward: LinearBackwardMsEdenScratchBuffers,
    pub(super) features: DeviceBuffer<f32>,
    qkv: DeviceBuffer<f32>,
    d_qkv: DeviceBuffer<f32>,
    row_amax: DeviceBuffer<f32>,
    forward_mean: DeviceBuffer<f32>,
    forward_inv_std: DeviceBuffer<f32>,
    log_sum_exp: DeviceBuffer<f32>,
    qk_norm_max: DeviceBuffer<f32>,
    unused_qk_scale_grad: DeviceBuffer<f32>,
}

#[derive(Clone, Copy)]
pub(super) struct OuterWeights<'a> {
    pub qkv: &'a UploadedNvfp4,
    pub output: &'a UploadedNvfp4,
    pub norm_scale: &'a UploadedNvfp4,
    pub norm_bias: &'a UploadedNvfp4,
}

pub(super) struct OuterTape<'a> {
    shape: Shape,
    weights: OuterWeights<'a>,
    normalized: RowwiseNvfp4Buffers,
    mixed: RowwiseNvfp4Buffers,
    saved: Option<SavedOuter<'a>>,
}

struct SavedOuter<'a> {
    norm: NormalizationTape<'a>,
    qkv: DeviceBuffer<u16>,
    chunk_states: DeviceBuffer<u16>,
}

enum NormalizationTape<'a> {
    Layer {
        xhat: DeviceBuffer<u16>,
        mean: DeviceBuffer<f32>,
        inv_std: DeviceBuffer<f32>,
    },
    Rms(RmsTape<'a>),
}

pub(super) struct OuterBlockGradients<'a> {
    pub qkv: &'a mut DeviceBuffer<f32>,
    pub output: &'a mut DeviceBuffer<f32>,
    pub norm_scale: &'a mut DeviceBuffer<f32>,
    pub norm_bias: &'a mut DeviceBuffer<f32>,
}

impl OuterScratch {
    pub(super) fn set_stride(&mut self, stride: u32) {
        self.shape.sequence = stride;
        self.shape.rows = self.shape.batch * stride;
    }

    pub(super) fn qk_norm_max(&self) -> &DeviceBuffer<f32> {
        &self.qk_norm_max
    }

    pub(super) fn qk_norm_report(&self, runtime: &Runtime) -> AppResult<Value> {
        let heads = self.shape.heads as usize;
        let norms = self.qk_norm_max.to_host_vec(&runtime.stream)?;
        let layers: Vec<_> = norms
            .chunks_exact(2 * heads)
            .map(|layer| {
                let (q, k) = layer.split_at(heads);
                json!({"query_norm_max": q, "key_norm_max": k})
            })
            .collect();
        let (encoder, decoder) = layers.split_at(OUTER_LAYERS);
        Ok(json!({"encoder": encoder, "decoder": decoder}))
    }

    #[cfg(test)]
    pub(super) fn assert_qkv_pack_matches_rescan(
        &self,
        runtime: &Runtime,
        seeds: [u32; 2],
    ) -> AppResult {
        super::tests::assert_gradient_pack_matches_rescan(
            runtime,
            &self.d_qkv,
            &self.qkv_backward,
            self.shape.rows,
            self.shape.qkv,
            seeds,
        )
    }

    pub fn new(
        runtime: &Runtime,
        batch: u32,
        sequence: u32,
        width: u32,
        rms: bool,
    ) -> AppResult<Self> {
        let rows = batch.checked_mul(sequence).ok_or("outer batch overflows")?;
        if rows == 0
            || !rows.is_multiple_of(PROJECTION_TILE)
            || !width.is_multiple_of(PROJECTION_TILE)
            || width == 0
            || !sequence.is_multiple_of(HEAD_DIM)
        {
            return Err(
                "H-Net outer blocks require full KDA chunks and aligned NVFP4 projections".into(),
            );
        }
        let heads = width / HEAD_DIM;
        let qkv = width
            .checked_mul(4)
            .and_then(|value| value.checked_add(heads))
            .and_then(|value| value.checked_next_multiple_of(PROJECTION_TILE))
            .ok_or("outer projection width overflows")?;
        let qkv_values = rows
            .checked_mul(qkv)
            .ok_or("outer projection size overflows")? as usize;
        width
            .checked_mul(qkv)
            .ok_or("outer parameter size overflows")?;
        let attention_rows = (rows * heads) as usize;
        let stream = &runtime.stream;
        Ok(Self {
            shape: Shape {
                batch,
                sequence,
                rows,
                width,
                heads,
                qkv,
            },
            rms: if rms {
                Some((
                    runtime.hnet_rms_norm_module()?,
                    // Match the existing KDA blocks' physical row extent.
                    DeviceBuffer::from_host(stream, &vec![sequence; batch as usize])?,
                ))
            } else {
                None
            },
            projection: TmaNvfp4DeviceScaleDescriptors::new(stream)?,
            qkv_backward: LinearBackwardMsEdenScratchBuffers::new(
                stream,
                rows as usize,
                width as usize,
                qkv as usize,
            )?,
            output_backward: LinearBackwardMsEdenScratchBuffers::new(
                stream,
                rows as usize,
                width as usize,
                width as usize,
            )?,
            features: DeviceBuffer::zeroed(stream, (rows * width) as usize)?,
            qkv: DeviceBuffer::zeroed(stream, qkv_values)?,
            // The recurrence writes active Q/K/V/G/beta columns. Keep the
            // unused columns at zero for the projection's weight adjoint.
            d_qkv: DeviceBuffer::zeroed(stream, qkv_values)?,
            row_amax: DeviceBuffer::zeroed(stream, rows as usize)?,
            forward_mean: DeviceBuffer::zeroed(stream, rows as usize)?,
            forward_inv_std: DeviceBuffer::zeroed(stream, rows as usize)?,
            log_sum_exp: DeviceBuffer::zeroed(stream, attention_rows)?,
            qk_norm_max: DeviceBuffer::zeroed(stream, 4 * heads as usize * OUTER_LAYERS)?,
            unused_qk_scale_grad: DeviceBuffer::zeroed(stream, heads as usize)?,
        })
    }

    pub fn forward<'a>(
        &mut self,
        runtime: &Runtime,
        attention: &mut AttentionCoreScratchBuffers,
        weights: OuterWeights<'a>,
        residual: &mut DeviceBuffer<f32>,
        ranges: Option<&KdaSequenceRanges>,
        save_backward: bool,
    ) -> AppResult<OuterTape<'a>> {
        let shape = self.shape;
        let stream = &runtime.stream;
        let features = (shape.rows * shape.width) as usize;
        if residual.len() != features {
            return Err("H-Net outer input does not match the block shape".into());
        }
        for (weight, rows) in [
            (weights.qkv, shape.qkv),
            (weights.output, shape.width),
            (weights.norm_scale, 1),
            (weights.norm_bias, 1),
        ] {
            if weight.scale_k != shape.width || weight.scale_rows != rows {
                return Err("H-Net outer parameter does not match the block shape".into());
            }
        }
        let mut normalized = RowwiseNvfp4Buffers::new(stream, features, shape.rows as usize)?;
        let norm = if let Some((norm, lengths)) = &self.rms {
            let args = RmsForward {
                stream,
                residual,
                lengths,
                scale: weights.norm_scale.device(),
                shape: RmsShape {
                    batch: shape.batch,
                    stride: shape.sequence,
                    width: shape.width,
                    output_width: shape.width,
                },
            };
            let tape = if save_backward {
                Some(NormalizationTape::Rms(
                    norm.residual_into(args, &mut self.features)?,
                ))
            } else {
                norm.residual_forward_into(args, &mut self.features)?;
                None
            };
            normalized.scratch().quantize_row_amax(
                &runtime.quant,
                stream,
                &self.features,
                &mut self.row_amax,
                shape.rows,
                shape.width,
            )?;
            tape
        } else {
            let tape = if save_backward {
                let mut xhat = DeviceBuffer::zeroed(stream, features)?;
                let mut mean = DeviceBuffer::zeroed(stream, shape.rows as usize)?;
                let mut inv_std = DeviceBuffer::zeroed(stream, shape.rows as usize)?;
                runtime
                    .layer_norm
                    .gpt_layer_norm_save_xhat_f16(GptLayerNormSaveXhatF16Args {
                        stream,
                        residual,
                        weight: weights.norm_scale.device(),
                        bias: weights.norm_bias.device(),
                        normalized: &mut self.features,
                        normalized_amax: &mut self.row_amax,
                        xhat_f16: &mut xhat,
                        mean: &mut mean,
                        inv_std: &mut inv_std,
                        row_count: shape.rows,
                        embedding_dim: shape.width,
                        epsilon: GPT2_LAYER_NORM_EPSILON,
                        output_scale: 1.0,
                    })?;
                Some(NormalizationTape::Layer {
                    xhat,
                    mean,
                    inv_std,
                })
            } else {
                runtime.layer_norm.gpt_layer_norm(GptLayerNormArgs {
                    stream,
                    residual,
                    weight: weights.norm_scale.device(),
                    bias: weights.norm_bias.device(),
                    normalized: &mut self.features,
                    normalized_amax: &mut self.row_amax,
                    mean: &mut self.forward_mean,
                    inv_std: &mut self.forward_inv_std,
                    row_count: shape.rows,
                    embedding_dim: shape.width,
                    epsilon: GPT2_LAYER_NORM_EPSILON,
                    output_scale: 1.0,
                })?;
                None
            };
            normalized.scratch().quantize_precomputed_amax(
                &runtime.quant,
                stream,
                &self.features,
                &self.row_amax,
                shape.rows,
                shape.width,
            )?;
            tape
        };
        let saved = norm
            .map(|norm| -> Result<_, cuda_core::DriverError> {
                Ok(SavedOuter {
                    norm,
                    qkv: DeviceBuffer::zeroed(stream, (shape.rows * shape.qkv) as usize)?,
                    chunk_states: DeviceBuffer::zeroed(stream, features)?,
                })
            })
            .transpose()?;
        let mut tape = OuterTape {
            shape,
            weights,
            normalized,
            mixed: RowwiseNvfp4Buffers::new(stream, features, shape.rows as usize)?,
            saved,
        };
        runtime.lm_head.logits_tma(LmHeadTmaArgs {
            stream,
            tma: &runtime.tma_gemm,
            descriptors: &mut self.projection,
            input: tape.normalized.rowwise(),
            weight: weights.qkv.device(),
            logits: &mut self.qkv,
            token_count: shape.rows,
            input_dim: shape.width,
            vocab_size: shape.qkv,
        })?;
        let (qkv_f16, attention_out_f16) = tape.saved.as_mut().map_or((None, None), |saved| {
            (Some(&mut saved.qkv), Some(&mut saved.chunk_states))
        });
        let attention_args = CausalAttentionTcArgs {
            stream,
            tc_module: &runtime.f16_tc_matmul,
            qkv: &self.qkv,
            qk_scale: weights.norm_scale.device(),
            out: &mut self.features,
            qkv_f16,
            attention_out_f16,
            forward_probs_f16: None,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            log_sum_exp: &mut self.log_sum_exp,
            scratch: attention.forward_kda(),
            row_count: shape.rows,
            seq_len: shape.sequence,
            batch_size: shape.batch,
            embedding_dim: shape.width,
            qkv_dim: shape.qkv,
            head_count: shape.heads,
            head_dim: HEAD_DIM,
            attention_window: shape.sequence,
            partial_key_offset: false,
            selective_attention: false,
            stable_mask_gamma: 0.0,
        };
        if let Some(ranges) = ranges {
            runtime
                .attention
                .kda_attention_tc_segmented(attention_args, ranges)?;
        } else {
            runtime.attention.kda_attention_tc(attention_args)?;
        }
        tape.mixed.scratch().quantize_row_amax(
            &runtime.quant,
            stream,
            &self.features,
            &mut self.row_amax,
            shape.rows,
            shape.width,
        )?;
        // The mixed activations are now packed in the tape. Reuse their FP32
        // workspace for the output projection and carry the residual in place.
        runtime.lm_head.logits_tma(LmHeadTmaArgs {
            stream,
            tma: &runtime.tma_gemm,
            descriptors: &mut self.projection,
            input: tape.mixed.rowwise(),
            weight: weights.output.device(),
            logits: &mut self.features,
            token_count: shape.rows,
            input_dim: shape.width,
            vocab_size: shape.width,
        })?;
        runtime
            .residual
            .grad_accumulate(ResidualGradAccumulateArgs {
                stream,
                branch: &self.features,
                out: residual,
                len: features as u32,
            })?;
        Ok(tape)
    }
}

impl OuterTape<'_> {
    pub fn backward(
        self,
        runtime: &Runtime,
        scratch: &mut OuterScratch,
        attention: &mut AttentionCoreScratchBuffers,
        gradient: &DeviceBuffer<f32>,
        adjoints: OuterBlockGradients<'_>,
        kda_layer: usize,
        [sign_seed, scale_seed]: [u32; 2],
        ranges: Option<&KdaSequenceRanges>,
    ) -> AppResult<DeviceBuffer<f32>> {
        let shape = self.shape;
        if kda_layer >= 2 * OUTER_LAYERS {
            return Err("H-Net outer KDA layer exceeds its norm scratch capacity".into());
        }
        let features = (shape.rows * shape.width) as usize;
        if scratch.shape != shape || gradient.len() != features {
            return Err("H-Net outer gradient does not match the forward block shape".into());
        }
        let SavedOuter {
            norm,
            qkv,
            chunk_states,
        } = self
            .saved
            .ok_or("H-Net outer backward state was not saved")?;
        let stream = &runtime.stream;
        let width = shape.width as usize;
        let weights = self.weights;
        if adjoints.qkv.len() != width * shape.qkv as usize
            || adjoints.output.len() != width * width
            || adjoints.norm_scale.len() != width
            || adjoints.norm_bias.len() != width
        {
            return Err("H-Net outer weight gradients do not match the block shape".into());
        }
        runtime.linear.backward_ms_eden(LinearBackwardMsEdenArgs {
            stream,
            quant_module: &runtime.quant,
            e: gradient,
            weight_t: LinearBackwardWeightTranspose::Nvfp4(weights.output.device()),
            input_t: LinearBackwardInputTranspose::RowwiseNvfp4(self.mixed.rowwise()),
            scratch: scratch.output_backward.as_args(),
            dinput: &mut scratch.features,
            dweight: adjoints.output,
            dbias: None,
            token_count: shape.rows,
            input_dim: shape.width,
            output_dim: shape.width,
            sign_seed,
            scale_seed,
            precomputed_e_amax_chunks: None,
        })?;
        drop(self.mixed);
        let attention = attention.args();
        // Full-state correction reduces the active columns after their final
        // write. The unused projection columns stay zero.
        let qkv_scratch = scratch.qkv_backward.as_args();
        let attention_args = CausalAttentionBackwardTcArgs {
            stream,
            tc_module: &runtime.f16_tc_matmul,
            reuse_forward_probs: false,
            forward_probs_f16: None,
            qkv: &qkv,
            attention_out: &chunk_states,
            kda_v_new: None,
            kda_akk_inv: None,
            kda_w: None,
            kda_aqk: None,
            d_out: &scratch.features,
            qk_scale: weights.norm_scale.device(),
            log_sum_exp: &scratch.log_sum_exp,
            softmax_d: attention.softmax_d,
            qk_norm_max: &mut scratch.qk_norm_max,
            d_qkv: &mut scratch.d_qkv,
            d_qkv_chunk_amax: &mut *qkv_scratch.e_h.chunk_amax,
            d_qk_scale: &mut scratch.unused_qk_scale_grad,
            accumulate_value_grad: false,
            scratch: attention.tc,
            row_count: shape.rows,
            seq_len: shape.sequence,
            batch_size: shape.batch,
            embedding_dim: shape.width,
            qkv_dim: shape.qkv,
            head_count: shape.heads,
            head_dim: HEAD_DIM,
            attention_window: shape.sequence,
            partial_key_offset: false,
            selective_attention: false,
            qk_norm_offset: kda_layer as u32 * 2 * shape.heads,
            backward_mask_seed: 0,
            backward_tile_budget: 0.0,
        };
        let qkv_amax_chunks = if let Some(ranges) = ranges {
            runtime
                .attention
                .kda_attention_backward_tc_segmented(attention_args, ranges)?
        } else {
            runtime
                .attention
                .kda_attention_backward_tc(attention_args)?
        };
        drop(qkv);
        drop(chunk_states);
        runtime.linear.backward_ms_eden(LinearBackwardMsEdenArgs {
            stream,
            quant_module: &runtime.quant,
            e: &scratch.d_qkv,
            weight_t: LinearBackwardWeightTranspose::Nvfp4(weights.qkv.device()),
            input_t: LinearBackwardInputTranspose::RowwiseNvfp4(self.normalized.rowwise()),
            scratch: qkv_scratch,
            dinput: &mut scratch.features,
            dweight: adjoints.qkv,
            dbias: None,
            token_count: shape.rows,
            input_dim: shape.width,
            output_dim: shape.qkv,
            sign_seed: sign_seed.wrapping_add(1),
            scale_seed: scale_seed.wrapping_add(1),
            precomputed_e_amax_chunks: Some(qkv_amax_chunks),
        })?;
        drop(self.normalized);
        let mut d_input = DeviceBuffer::zeroed(stream, features)?;
        match norm {
            NormalizationTape::Layer {
                xhat,
                mean,
                inv_std,
            } => {
                runtime.layer_norm_backward.backward_params_xhat_f16(
                    LayerNormBackwardParamArgs {
                        stream,
                        residual: &xhat,
                        d_normalized: &scratch.features,
                        mean: &mean,
                        inv_std: &inv_std,
                        d_weight: adjoints.norm_scale,
                        d_bias: adjoints.norm_bias,
                        output_scale: 1.0,
                        row_count: shape.rows,
                        embedding_dim: shape.width,
                    },
                )?;
                runtime.layer_norm_backward.backward_input_add_xhat_f16(
                    LayerNormBackwardInputAddArgs {
                        stream,
                        residual: &xhat,
                        d_normalized: &scratch.features,
                        mean: &mean,
                        inv_std: &inv_std,
                        weight: weights.norm_scale.device(),
                        direct: gradient,
                        d_residual: &mut d_input,
                        output_scale: 1.0,
                        row_count: shape.rows,
                        embedding_dim: shape.width,
                    },
                )?;
            }
            NormalizationTape::Rms(tape) => {
                let (norm, _) = scratch
                    .rms
                    .as_ref()
                    .ok_or("missing H-Net RMSNorm scratch")?;
                norm.backward_into(
                    stream,
                    tape,
                    &scratch.features,
                    &mut d_input,
                    adjoints.norm_scale,
                )?;
                runtime
                    .residual
                    .grad_accumulate(ResidualGradAccumulateArgs {
                        stream,
                        branch: gradient,
                        out: &mut d_input,
                        len: features as u32,
                    })?;
                // Keep the reserved checkpoint slot inert for bias-free blocks.
                unsafe {
                    memory::memset_d8_async(
                        adjoints.norm_bias.cu_deviceptr(),
                        0,
                        adjoints.norm_bias.num_bytes(),
                        stream.cu_stream(),
                    )
                }?;
            }
        }
        Ok(d_input)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{packed_matrix, unit_norm_scale};
    use super::*;
    use gpt2_nvfp4::Gpt2Rng;

    #[test]
    #[ignore = "native wide H-Net projection followed by residual addition"]
    fn native_wide_hnet_residual_reuse_matches_separate_output() -> AppResult {
        const BATCH: u32 = 8;
        const STRIDE: u32 = 11_904;
        const WIDTH: u32 = 512;
        let runtime = Runtime::new()?;
        let stream = &runtime.stream;
        let mut scratch = OuterScratch::new(&runtime, BATCH, STRIDE, WIDTH, false)?;
        let mut attention =
            AttentionCoreScratchBuffers::for_kda(stream, BATCH, STRIDE, WIDTH / HEAD_DIM)?;
        let shape = scratch.shape;
        let features = (shape.rows * shape.width) as usize;
        let mut rng = Gpt2Rng::new(911);
        let qkv = packed_matrix(stream, shape.qkv as usize, WIDTH as usize, &mut rng)?;
        let output = packed_matrix(stream, WIDTH as usize, WIDTH as usize, &mut rng)?;
        let scale = unit_norm_scale(stream, WIDTH as usize)?;
        let weights = OuterWeights {
            qkv: &qkv,
            output: &output,
            norm_scale: &scale,
            norm_bias: &scale,
        };
        let input: Vec<_> = (0..features)
            .map(|_| (rng.next_u32() % 65) as f32 / 32.0 - 1.0)
            .collect();
        let mut original = DeviceBuffer::from_host(stream, &input)?;
        let mut in_place = DeviceBuffer::from_host(stream, &input)?;
        let tape = scratch.forward(&runtime, &mut attention, weights, &mut in_place, None, true)?;
        let mut separate = DeviceBuffer::zeroed(stream, features)?;
        runtime.lm_head.logits_tma(LmHeadTmaArgs {
            stream,
            tma: &runtime.tma_gemm,
            descriptors: &mut scratch.projection,
            input: tape.mixed.rowwise(),
            weight: weights.output.device(),
            logits: &mut separate,
            token_count: shape.rows,
            input_dim: WIDTH,
            vocab_size: WIDTH,
        })?;
        runtime
            .residual
            .grad_accumulate(ResidualGradAccumulateArgs {
                stream,
                branch: &original,
                out: &mut separate,
                len: features as u32,
            })?;
        let expected = separate.to_host_vec(stream)?;
        let got = in_place.to_host_vec(stream)?;
        assert!(
            got.iter()
                .zip(&input)
                .any(|(next, original)| next != original)
        );
        assert!(
            got.iter()
                .zip(&expected)
                .all(|(&new, &old)| new.is_finite() && new.to_bits() == old.to_bits())
        );
        drop(tape);
        drop(separate);
        drop(expected);
        let forward_only = scratch.forward(
            &runtime,
            &mut attention,
            weights,
            &mut original,
            None,
            false,
        )?;
        assert!(forward_only.saved.is_none());
        let mismatch = original
            .to_host_vec(stream)?
            .iter()
            .zip(&got)
            .position(|(&actual, &expected)| actual.to_bits() != expected.to_bits());
        assert_eq!(mismatch, None, "LayerNorm output differs at element");
        drop(forward_only);
        drop(original);
        drop(in_place);
        drop(got);
        drop(scratch);

        let mut scratch = OuterScratch::new(&runtime, BATCH, STRIDE, WIDTH, true)?;
        let spans = (0..BATCH)
            .flat_map(|row| {
                let start = row * STRIDE;
                let split = start + STRIDE / 2;
                [[start, split - 13], [split, start + STRIDE - 5]]
            })
            .collect::<Vec<_>>();
        let ranges = KdaSequenceRanges::from_document_spans(stream, BATCH, STRIDE, &spans)?;
        let mut saved_output = DeviceBuffer::from_host(stream, &input)?;
        let mut forward_output = DeviceBuffer::from_host(stream, &input)?;
        let saved = scratch.forward(
            &runtime,
            &mut attention,
            weights,
            &mut saved_output,
            Some(&ranges),
            true,
        )?;
        let forward = scratch.forward(
            &runtime,
            &mut attention,
            weights,
            &mut forward_output,
            Some(&ranges),
            false,
        )?;
        assert!(saved.saved.is_some());
        assert!(forward.saved.is_none());
        assert!(
            saved_output
                .to_host_vec(stream)?
                .iter()
                .zip(forward_output.to_host_vec(stream)?)
                .all(|(&actual, expected)| actual.is_finite()
                    && actual.to_bits() == expected.to_bits())
        );
        println!(
            "hnet_outer_residual_bitwise_match rows={} features={features}",
            shape.rows
        );
        Ok(())
    }
}
