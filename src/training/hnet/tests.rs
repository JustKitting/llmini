use cuda_core::{CudaStream, DeviceBuffer};
use gpt2_nvfp4::{GPT2_MLP_ROUTE_TILE, GPT2_N_EMBD, Gpt2Rng};
use rust_kernels_cuda::{
    hnet_stage::{RatioObjective, StageShape},
    linear_backward::LinearBackwardMsEdenScratchBuffers,
    nvfp4::csf,
    nvfp4_quant::MsEdenPairDeviceScaleQuantArgs,
    nvfp4_tc_matmul::{QUARTET_MS_EDEN_SCALE_OVERRIDE, nvfp4_tc_matmul_padded_k},
};

use super::{Trainer, outer::OuterBlockGradients};
use crate::{AppResult, training::runtime::Runtime, upload::UploadedNvfp4};

pub(super) fn assert_gradient_pack_matches_rescan(
    runtime: &Runtime,
    gradient: &DeviceBuffer<f32>,
    actual: &LinearBackwardMsEdenScratchBuffers,
    rows: u32,
    columns: u32,
    seeds: [u32; 2],
) -> AppResult {
    let stream = &runtime.stream;
    let mut bytes = DeviceBuffer::zeroed(stream, actual.e_h.bytes.len())?;
    let mut scales = DeviceBuffer::zeroed(stream, actual.e_h.scales.len())?;
    let mut transpose_bytes = DeviceBuffer::zeroed(stream, actual.e_t_h.bytes.len())?;
    let mut transpose_scales = DeviceBuffer::zeroed(stream, actual.e_t_h.scales.len())?;
    let mut chunks = DeviceBuffer::zeroed(stream, actual.e_h.chunk_amax.len())?;
    let mut global = DeviceBuffer::zeroed(stream, 1)?;
    runtime
        .quant
        .fp32_pair_to_nvfp4_quartet_backward_ms_eden_derived_device_scale_no_chunk_amax(
            MsEdenPairDeviceScaleQuantArgs {
                stream,
                x: gradient,
                out_fp4: &mut bytes,
                out_scales: &mut scales,
                transpose_out_fp4: &mut transpose_bytes,
                transpose_out_scales: &mut transpose_scales,
                out_chunk_amax: &mut chunks,
                out_global_scale: &mut global,
                row_count: rows,
                src_row_len: columns,
                dst_row_len: nvfp4_tc_matmul_padded_k(columns),
                transpose_dst_row_len: nvfp4_tc_matmul_padded_k(rows),
                scale_override: QUARTET_MS_EDEN_SCALE_OVERRIDE,
                sign_seed: seeds[0],
                scale_seed: seeds[1],
                transpose_scale_seed: seeds[1] ^ 0x85eb_ca6b,
                precomputed_chunk_count: None,
            },
        )?;
    assert_eq!(
        actual.e_h.global_scale.to_host_vec(stream)?[0].to_bits(),
        global.to_host_vec(stream)?[0].to_bits(),
        "gradient global scale"
    );
    for (name, observed, expected) in [
        ("row payload", &actual.e_h.bytes, &bytes),
        ("row scales", &actual.e_h.scales, &scales),
        ("transpose payload", &actual.e_t_h.bytes, &transpose_bytes),
        ("transpose scales", &actual.e_t_h.scales, &transpose_scales),
    ] {
        assert!(
            observed.to_host_vec(stream)? == expected.to_host_vec(stream)?,
            "gradient {name} differs from a full rescan"
        );
    }
    Ok(())
}

pub(super) fn packed_matrix(
    stream: &CudaStream,
    rows: usize,
    width: usize,
    rng: &mut Gpt2Rng,
) -> AppResult<UploadedNvfp4> {
    let bytes: Vec<u8> = (0..rows * width / 2)
        .map(|_| rng.next_u32() as u8)
        .collect();
    let scales = csf::encode_host(&vec![0x38; rows * width / 16], rows, width);
    UploadedNvfp4::from_host(stream, &bytes, &scales, 0.013, rows * width)
}

pub(super) fn unit_norm_scale(stream: &CudaStream, width: usize) -> AppResult<UploadedNvfp4> {
    let scales = csf::encode_host(&vec![0x38; width / 16], 1, width);
    UploadedNvfp4::from_host(stream, &vec![0x22; width / 2], &scales, 1.0, width)
}

struct TestBlockGradients {
    qkv: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
    norm_scale: DeviceBuffer<f32>,
    norm_bias: DeviceBuffer<f32>,
}

impl TestBlockGradients {
    fn poisoned(stream: &CudaStream, qkv: usize, width: usize) -> AppResult<Self> {
        let buffer = |len| DeviceBuffer::from_host(stream, &vec![f32::NAN; len]);
        Ok(Self {
            qkv: buffer(qkv * width)?,
            output: buffer(width * width)?,
            norm_scale: buffer(width)?,
            norm_bias: buffer(width)?,
        })
    }

    fn view(&mut self) -> OuterBlockGradients<'_> {
        OuterBlockGradients {
            qkv: &mut self.qkv,
            output: &mut self.output,
            norm_scale: &mut self.norm_scale,
            norm_bias: &mut self.norm_bias,
        }
    }
}

#[test]
#[ignore = "requires sm_120a PTX and the native NVFP4 H-Net outer block"]
fn outer_hnet_block_is_causal_and_preserves_recurrent_adjoint() -> AppResult {
    for rms in [false, true] {
        check_outer_block_causality_and_adjoint(rms)?;
    }
    Ok(())
}

fn check_outer_block_causality_and_adjoint(rms: bool) -> AppResult {
    use super::outer::{OuterScratch, OuterWeights};

    const BATCH: usize = 2;
    const SEQUENCE: usize = 128;
    const WIDTH: usize = 512;
    const QKV: usize = 2176;
    let runtime = Runtime::new()?;
    let stream = &runtime.stream;
    let mut rng = Gpt2Rng::new(911);
    let qkv = packed_matrix(stream, QKV, WIDTH, &mut rng)?;
    let output = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let scales = csf::encode_host(&[0x38; WIDTH / 16], 1, WIDTH);
    let norm_scale = UploadedNvfp4::from_host(stream, &[0x22; WIDTH / 2], &scales, 1.0, WIDTH)?;
    let norm_bias = UploadedNvfp4::from_host(stream, &[0; WIDTH / 2], &scales, 1.0, WIDTH)?;
    let weights = OuterWeights {
        qkv: &qkv,
        output: &output,
        norm_scale: &norm_scale,
        norm_bias: &norm_bias,
    };
    let mut scratch = OuterScratch::new(&runtime, BATCH as u32, SEQUENCE as u32, WIDTH as u32, rms)?;
    let mut attention = gpt2_nvfp4::AttentionCoreScratchBuffers::for_kda(
        stream,
        BATCH as u32,
        SEQUENCE as u32,
        (WIDTH / gpt2_nvfp4::KDA_CHUNK_SIZE) as u32,
    )?;
    let input: Vec<_> = (0..BATCH * SEQUENCE * WIDTH)
        .map(|_| (rng.next_u32() % 65) as f32 / 32.0 - 1.0)
        .collect();
    let prefix = 93 * WIDTH;
    let mut altered = input.clone();
    for value in &mut altered[prefix..SEQUENCE * WIDTH] {
        *value = -*value;
    }
    let mut input_dev = DeviceBuffer::from_host(stream, &input)?;
    let mut altered_dev = DeviceBuffer::from_host(stream, &altered)?;
    let tape = scratch.forward(&runtime, &mut attention, weights, &mut input_dev, None)?;
    scratch.forward(&runtime, &mut attention, weights, &mut altered_dev, None)?;
    let output = input_dev.to_host_vec(stream)?;
    let altered_output = altered_dev.to_host_vec(stream)?;
    assert!(output.iter().all(|x| x.is_finite()));
    assert_ne!(output[..prefix], input[..prefix]);
    assert_eq!(output[..prefix], altered_output[..prefix]);
    assert_eq!(
        output[SEQUENCE * WIDTH..],
        altered_output[SEQUENCE * WIDTH..]
    );

    let mut gradient = vec![0.0; input.len()];
    for (i, value) in gradient[(SEQUENCE - 1) * WIDTH..SEQUENCE * WIDTH]
        .iter_mut()
        .enumerate()
    {
        *value = [0.001, -0.002, 0.003][i % 3];
    }
    let gradient = DeviceBuffer::from_host(stream, &gradient)?;
    // The optimizer reuses these destinations between batches. The reverse
    // kernels must overwrite every entry, including padded projection columns.
    let mut adjoint = TestBlockGradients::poisoned(stream, QKV, WIDTH)?;
    let d_input = tape.backward(
        &runtime,
        &mut scratch,
        &mut attention,
        &gradient,
        adjoint.view(),
        super::OUTER_LAYERS,
        [17, 19],
        None,
    )?;
    let norms = scratch.qk_norm_report(&runtime)?;
    let head_count = WIDTH / gpt2_nvfp4::KDA_CHUNK_SIZE;
    for projection in ["query_norm_max", "key_norm_max"] {
        let values = norms["decoder"][0][projection].as_array().unwrap();
        assert_eq!(values.len(), head_count);
        assert!(values.iter().all(|value| value.as_f64().unwrap() > 0.0));
        let untouched = norms["encoder"][0][projection].as_array().unwrap();
        assert_eq!(untouched.len(), head_count);
        assert!(untouched.iter().all(|value| value.as_f64() == Some(0.0)));
    }
    scratch.assert_qkv_pack_matches_rescan(&runtime, [18, 20])?;
    let d_input = d_input.to_host_vec(stream)?;
    assert!(d_input.iter().all(|value| value.is_finite()));
    assert!(d_input[..64 * WIDTH].iter().any(|value| *value != 0.0));
    assert!(
        d_input[SEQUENCE * WIDTH..]
            .iter()
            .all(|value| *value == 0.0)
    );
    let d_qkv = adjoint.qkv.to_host_vec(stream)?;
    let active = (4 * WIDTH + WIDTH / 64) * WIDTH;
    assert!(d_qkv[..active].iter().any(|value| *value != 0.0));
    assert!(d_qkv[active..].iter().all(|value| *value == 0.0));
    for parameter in [
        d_qkv,
        adjoint.output.to_host_vec(stream)?,
        adjoint.norm_scale.to_host_vec(stream)?,
    ] {
        assert!(parameter.iter().all(|value| value.is_finite()));
        assert!(parameter.iter().any(|value| *value != 0.0));
    }
    let bias_adjoint = adjoint.norm_bias.to_host_vec(stream)?;
    assert!(bias_adjoint.iter().all(|value| value.is_finite()));
    assert_eq!(bias_adjoint.iter().all(|&value| value == 0.0), rms);
    Ok(())
}

#[test]
#[ignore = "uses the CUDA outer blocks, routed inner backbone, and byte head"]
fn native_hnet_hierarchy_reverses_masked_byte_loss() -> AppResult {
    use rust_kernels_cuda::hnet_byte_head::{BYTE_BOS, BYTE_EOS, BYTE_LOGIT_STRIDE};

    use super::{
        bytes::{ByteDocuments, MAGIC},
        hierarchy::{HierarchyScratch, HierarchyWeights, OuterGradients},
        outer::OuterWeights,
        projection::StageWeights,
    };

    const STRIDE: usize = 128;
    const WIDTH: usize = 512;
    const QKV: usize = 2176;
    let lengths = [113, 57];
    let mut trainer = Trainer::new_hnet_backbone(0x484e4554, 1)?;
    let stream = trainer.runtime.stream.clone();
    let stream = stream.as_ref();
    let mut rng = Gpt2Rng::new(19);
    let scales = csf::encode_host(&[0x38; WIDTH / 16], 1, WIDTH);
    let norm_scale = UploadedNvfp4::from_host(stream, &[0x22; WIDTH / 2], &scales, 1.0, WIDTH)?;
    let norm_bias = UploadedNvfp4::from_host(stream, &[0; WIDTH / 2], &scales, 1.0, WIDTH)?;
    let encoder_mixer = packed_matrix(stream, QKV, WIDTH, &mut rng)?;
    let encoder_output = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let decoder_mixer = packed_matrix(stream, QKV, WIDTH, &mut rng)?;
    let decoder_output = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let encoder = [OuterWeights {
        qkv: &encoder_mixer,
        output: &encoder_output,
        norm_scale: &norm_scale,
        norm_bias: &norm_bias,
    }];
    let decoder = [OuterWeights {
        qkv: &decoder_mixer,
        output: &decoder_output,
        norm_scale: &norm_scale,
        norm_bias: &norm_bias,
    }];
    let query = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let key = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let residual = packed_matrix(stream, WIDTH, WIDTH, &mut rng)?;
    let byte_readout = packed_matrix(stream, BYTE_LOGIT_STRIDE as usize, WIDTH, &mut rng)?;
    let byte_embedding = packed_matrix(stream, (BYTE_BOS + 1) as usize, WIDTH, &mut rng)?;
    let padding = DeviceBuffer::zeroed(stream, GPT2_N_EMBD - WIDTH)?;
    let full_stride = 2 * STRIDE;
    let mut scratch = HierarchyScratch::new(&trainer.runtime, 2, full_stride as u32, WIDTH as u32, false)?;
    let mut framed = MAGIC.to_vec();
    framed.extend(2_u32.to_le_bytes());
    for length in lengths {
        let bytes = length - 1_u32;
        framed.extend(bytes.to_le_bytes());
        framed.push(1);
        framed.extend((0..bytes).map(|i| (i * 73 % 256) as u8));
    }
    let mut source = ByteDocuments::new(framed.as_slice())?;
    let batch = source
        .next_holdout_batch(2, full_stride as u32, STRIDE as u32, STRIDE as u32)?
        .unwrap();
    assert_eq!(batch.lengths, lengths);
    let full = ByteDocuments::new(framed.as_slice())?
        .next_holdout_batch(2, full_stride as u32, STRIDE as u32, full_stride as u32)?
        .unwrap();
    let backbone_norm = unit_norm_scale(stream, GPT2_N_EMBD)?;
    let weights = || HierarchyWeights {
        encoder: &encoder,
        decoder: &decoder,
        encoder_norm: &norm_scale,
        backbone_norm: &backbone_norm,
        decoder_norm: &norm_scale,
        stage: StageWeights {
            query: &query,
            key: &key,
            residual: &residual,
            residual_bias: &norm_bias,
        },
        width_padding: Some(&padding),
        byte_readout: &byte_readout,
    };
    let ratio = RatioObjective {
        target: 4.0,
        weight: 0.03,
    };
    let padded = trainer.score_hnet_bytes(&mut scratch, &full, &byte_embedding, weights(), ratio)?;
    let compact = trainer.score_hnet_bytes(&mut scratch, &batch, &byte_embedding, weights(), ratio)?;
    assert_eq!(compact.routed_chunks, padded.routed_chunks);
    assert_eq!(compact.backbone_rows, padded.backbone_rows);
    for ((full, short), length) in padded
        .losses
        .chunks_exact(full_stride)
        .zip(compact.losses.chunks_exact(STRIDE))
        .zip(lengths)
    {
        for (&full, &short) in full.iter().zip(short).take(length as usize) {
            assert!((full - short).abs() < 1e-5);
        }
    }
    let mut encoder_adjoints =
        TestBlockGradients::poisoned(stream, encoder_mixer.scale_rows as usize, WIDTH)?;
    let mut decoder_adjoints =
        TestBlockGradients::poisoned(stream, decoder_mixer.scale_rows as usize, WIDTH)?;
    let mut byte_rng = rng.clone();
    let byte_seeds = [byte_rng.next_u32(), byte_rng.next_u32()];
    let (adjoints, d_lookup) = trainer.backward_hnet_bytes(
        &mut scratch,
        &batch,
        &byte_embedding,
        weights(),
        OuterGradients {
            encoder: vec![encoder_adjoints.view()],
            decoder: vec![decoder_adjoints.view()],
        },
        ratio,
        &mut rng,
        true,
    )?;
    scratch.assert_byte_pack_matches_rescan(&trainer.runtime, byte_seeds)?;
    assert!(adjoints.ratio_loss.to_host_vec(stream)?[0].is_finite());
    let losses = adjoints.byte_losses.to_host_vec(stream)?;
    let d_embeddings = adjoints.embeddings.to_host_vec(stream)?;
    for (sequence, length) in lengths.into_iter().enumerate() {
        let first = sequence * STRIDE;
        let last = first + length as usize;
        let end = first + STRIDE;
        assert!(
            losses[first..last]
                .iter()
                .all(|loss| loss.is_finite() && *loss > 0.0)
        );
        assert!(losses[last..end].iter().all(|loss| *loss == 0.0));
        assert!(
            d_embeddings[last * WIDTH..end * WIDTH]
                .iter()
                .all(|value| *value == 0.0)
        );
    }
    let d_readout = adjoints.byte_readout.to_host_vec(stream)?;
    assert!(
        d_readout[(BYTE_EOS as usize + 1) * WIDTH..]
            .iter()
            .all(|value| *value == 0.0)
    );
    let d_lookup = d_lookup.to_host_vec(stream)?;
    let eos = BYTE_EOS as usize * WIDTH;
    let bos = BYTE_BOS as usize * WIDTH;
    assert!(d_lookup.iter().all(|g| g.is_finite()));
    assert!(d_lookup[eos..bos].iter().all(|g| *g == 0.0));
    assert!(d_lookup[bos..].iter().any(|g| *g != 0.0));
    for matrix in [
        &encoder_adjoints.qkv,
        &decoder_adjoints.qkv,
        &adjoints.stage.query,
        &adjoints.stage.key,
        &adjoints.stage.residual,
        &adjoints.stage.residual_bias,
        &adjoints.encoder_norm,
        &adjoints.backbone_norm,
        &adjoints.decoder_norm,
        adjoints.width_padding.as_ref().unwrap(),
    ] {
        let values = matrix.to_host_vec(stream)?;
        assert!(values.iter().all(|value| value.is_finite()));
        assert!(values.iter().any(|value| *value != 0.0));
    }
    assert_eq!(
        trainer.score_hnet_bytes(&mut scratch, &full, &byte_embedding, weights(), ratio)?,
        padded
    );
    Ok(())
}

#[test]
#[ignore = "runs one complete H-Net update on CUDA"]
fn native_hnet_step_updates_the_outer_and_inner_parameters() -> AppResult {
    check_native_hnet_step(false)
}

#[test]
#[ignore = "runs a complete native NVFP4 H-Net update over packed documents"]
fn native_packed_hnet_step_updates_the_outer_and_inner_parameters() -> AppResult {
    check_native_hnet_step(true)
}

fn check_native_hnet_step(packed: bool) -> AppResult {
    use rust_kernels_cuda::{
        embedding::EmbeddingArgs,
        hnet_byte_head::{BYTE_BOS, BYTE_EOS},
    };

    use super::{
        bytes::{ByteDocuments, MAGIC},
        hierarchy::{HierarchyScratch, replay_route},
        parameters::{OUTER_WIDTH, Parameters},
        snapshot::Snapshot,
    };

    let outer_layers = 1;
    let mut trainer = Trainer::new_hnet_backbone(720, outer_layers)?;
    assert!(trainer.buffers.logits.is_empty());
    assert!(trainer.buffers.backward.dlogits.is_empty());
    assert!(trainer.buffers.next_latent.is_none());
    let stream = trainer.runtime.stream.clone();
    let branches = 2 * (outer_layers + gpt2_nvfp4::GPT2_N_LAYER);
    let expected = 0.02 / (branches as f32).sqrt();
    for block in &trainer.uploaded.blocks {
        for projection in [&block.attn_c_proj, &block.mlp_down] {
            assert_eq!(
                projection.weight.global_scale.to_host_vec(&stream)?,
                [expected]
            );
        }
        for projection in [&block.attn_qkv, &block.mlp_up] {
            assert_eq!(projection.weight.global_scale.to_host_vec(&stream)?, [0.02]);
        }
    }
    let mut parameters = Parameters::new(&mut trainer, outer_layers, 4.0, 92, None)?;
    let tokens = DeviceBuffer::from_host(
        &stream,
        &[0, u32::from(b' '), u32::from(b'a'), BYTE_EOS, BYTE_BOS],
    )?;
    let mut residual = DeviceBuffer::zeroed(&stream, tokens.len() * OUTER_WIDTH)?;
    let hidden_len = residual.len() as u32;
    trainer.runtime.embedding.token_embedding(EmbeddingArgs {
        stream: &stream,
        tokens: &tokens,
        token_embedding: parameters.weights().embedding.device(),
        residual: &mut residual,
        hidden_len,
        embedding_dim: OUTER_WIDTH as u32,
    })?;
    let values = residual.to_host_vec(&stream)?;
    let rms = (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32).sqrt();
    assert!((0.85..1.15).contains(&rms), "initial byte embedding RMS {rms}");

    let rms = parameters.outer_rms_norm;
    let mut scratch = HierarchyScratch::new(&trainer.runtime, 2, 128, OUTER_WIDTH as u32, rms)?;
    let before = trainer.buffers.optimizer_state.blocks[0]
        .ln_1
        .bias
        .z_master
        .to_host_vec(&stream)?;

    let texts = [
        b"abcdef abcdef abcdef".as_slice(),
        b"The training loss follows the byte targets.".as_slice(),
    ];
    let batch = if packed {
        let mut data = crate::hnet_packed_data::MAGIC.to_vec();
        data.extend(2_u32.to_le_bytes());
        data.extend(128_u32.to_le_bytes());
        for row in [&texts[..], &texts[0..1]] {
            let symbols = row.iter().flat_map(|text| {
                std::iter::once(BYTE_BOS as u16)
                    .chain(text.iter().copied().map(u16::from))
                    .chain(std::iter::once(BYTE_EOS as u16))
            }).collect::<Vec<_>>();
            data.extend((symbols.len() as u32).to_le_bytes());
            data.extend(1_u32.to_le_bytes());
            for word in symbols {
                data.extend(word.to_le_bytes());
            }
        }
        let batch = ByteDocuments::new(data.as_slice())?.next_training_batch(2, 128, 128, true)?.unwrap();
        assert_eq!(batch.document_spans.len(), 3);
        assert_eq!(batch.document_spans[1][0], 64);
        assert_eq!(batch.raw_bytes, (texts[0].len() * 2 + texts[1].len()) as u32);
        batch
    } else {
        let mut framed = MAGIC.to_vec();
        framed.extend(2_u32.to_le_bytes());
        for bytes in texts {
            framed.extend((bytes.len() as u32).to_le_bytes());
            framed.push(1);
            framed.extend(bytes);
        }
        ByteDocuments::new(framed.as_slice())?.next_batch(2, 128)?.unwrap()
    };
    let ratio = RatioObjective {
        target: 4.0,
        weight: 0.03,
    };
    let replay = if packed {
        let backbone_seed = trainer.rng.state();
        let replay = trainer.replay_hnet_gradients(
            &mut scratch, &mut parameters, &batch, ratio, [backbone_seed, 66], 1,
        )?;
        assert_eq!(trainer.rng.state(), backbone_seed);
        assert_eq!(trainer.buffers.optimizer_state.step, 0);
        assert_eq!(replay["physical"]["global_norm_reconciles"], true);
        assert_eq!(replay["training"]["global_norm_reconciles"], true);
        assert_eq!(replay["physical"]["byte_ce"], replay["training"]["byte_ce"]);
        assert_eq!(replay["physical"]["routed_chunks"], replay["training"]["routed_chunks"]);
        Some(replay)
    } else {
        None
    };
    let step = trainer.train_hnet_step(
        &mut scratch,
        &mut parameters,
        &batch,
        ratio,
        &mut Gpt2Rng::new(66),
    )?;
    if let Some(replay) = replay {
        let expected = replay["training"]["global_gradient_norm"].as_f64().unwrap();
        assert!((f64::from(step.optimizer.grad_norm) - expected).abs() < 5e-5 * expected.max(1.0));
        assert_eq!(replay["training"]["byte_ce"], serde_json::json!(step.byte_ce));
        assert_eq!(replay["training"]["ratio_loss"], serde_json::json!(step.ratio_loss));
    }
    assert!(!step.optimizer.update_skipped);
    assert!(step.byte_ce > 0.0);
    assert!(!step.has_nonfinite());
    assert_eq!(trainer.buffers.optimizer_state.step, 1);
    let gradient_components = trainer.completed_gradient_components(1, step.optimizer.grad_norm)?;
    assert_eq!(gradient_components["global_norm_reconciles"], true);
    let accepted_qk = trainer.backbone_qk_report(false)?;
    let rejected_qk = trainer.backbone_qk_report(true)?;
    assert_eq!(accepted_qk["layers"][0]["query_norm_max"], rejected_qk["layers"][0]["query_norm_max"]);
    assert_eq!(
        accepted_qk["layers"][0]["applied_factor"].as_array().unwrap().len(),
        gpt2_nvfp4::GPT2_N_HEAD
    );
    assert!(rejected_qk["layers"][0]["applied_factor"].is_null());
    let names = gradient_components["components"].as_array().unwrap();
    let backbone_qkv = names.iter().find(|entry| entry["name"] == "blocks.0.attn_qkv.weight").unwrap();
    assert!(backbone_qkv["qkv_sections_squared_l2"]["key"].as_f64().unwrap() >= 0.0);
    for expected in ["hnet.encoder.0.qkv", "hnet.decoder.0.qkv", "hnet.router.query"] {
        assert!(names.iter().any(|entry| entry["name"] == expected));
    }
    let decoder_qkv = names.iter().find(|entry| entry["name"] == "hnet.decoder.0.qkv").unwrap();
    let sections = decoder_qkv["qkv_sections_squared_l2"].as_object().unwrap();
    assert_eq!(sections.len(), 6);
    assert_eq!(sections["padding"], 0.0);
    let norm_squared = decoder_qkv["squared_l2"].as_f64().unwrap();
    let section_sum: f64 = sections.values().map(|value| value.as_f64().unwrap()).sum();
    assert!((norm_squared - section_sum).abs() < 1e-12 * norm_squared.max(1.0));
    assert!(names.iter().any(|entry| {
        entry["name"].as_str().is_some_and(|name| name.starts_with("blocks.0."))
    }));
    assert_ne!(
        trainer.buffers.optimizer_state.blocks[0]
            .ln_1
            .bias
            .z_master
            .to_host_vec(&stream)?,
        before
    );

    trainer.materialize_evaluation_weights()?;
    parameters.materialize(&trainer.runtime, &mut trainer.buffers.optimizer, 1.0)?;
    let averaged = parameters.weights();
    let losses = trainer.score_hnet_bytes(
        &mut scratch,
        &batch,
        averaged.embedding,
        averaged.hierarchy(),
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
    )?;
    assert_eq!(trainer.buffers.optimizer_state.step, 1);
    let mut outer_checkpoint = Vec::new();
    parameters.write_weights(&stream, &mut outer_checkpoint, 128)?;
    assert!(losses.routed_chunks >= 2 && losses.routed_chunks <= losses.backbone_rows);
    for (&target, &loss) in batch.targets.iter().zip(&losses.losses) {
        if target == u32::MAX {
            assert_eq!(loss, 0.0);
        } else {
            assert!(loss.is_finite() && loss > 0.0);
        }
    }
    if packed {
        let [start, end] = batch.document_spans[1];
        let length = end - start;
        let mut independent = super::bytes::ByteBatch::empty(2, 128)?;
        independent.inputs[..length as usize].copy_from_slice(&batch.inputs[start as usize..end as usize]);
        independent.targets[..length as usize].copy_from_slice(&batch.targets[start as usize..end as usize]);
        independent.lengths[0] = length;
        independent.document_spans.push([0, length]);
        independent.raw_bytes = texts[1].len() as u32;
        independent.scored_targets = length;
        let independent_scores = trainer.score_hnet_bytes(
            &mut scratch, &independent, averaged.embedding, averaged.hierarchy(),
            RatioObjective { target: 4.0, weight: 0.03 },
        )?;
        for (&packed_loss, &isolated_loss) in losses.losses[start as usize..end as usize]
            .iter().zip(&independent_scores.losses[..length as usize])
        {
            assert!((packed_loss - isolated_loss).abs() < 2.0e-4,
                "packed document loss {packed_loss} differs from isolated loss {isolated_loss}");
        }
    }
    let weights = averaged.hierarchy();
    assert!(
        weights
            .width_padding
            .unwrap()
            .to_host_vec(&stream)?
            .iter()
            .any(|&bits| bits & 0x7fff != 0)
    );
    for name in ["hnet.encoder.0.norm_scale", "hnet.decoder.0.norm_scale"] {
        let norm = names.iter().find(|entry| entry["name"] == name).unwrap();
        assert!(norm["l2"].as_f64().unwrap() > 0.0, "{name}");
    }
    for (name, tensor, expected_nonzero) in [
        ("residual projection", weights.stage.residual, true),
        ("encoder norm bias", weights.encoder[0].norm_bias, !rms),
        ("decoder norm bias", weights.decoder[0].norm_bias, !rms),
    ] {
        assert!(tensor.global_scale_to_host(&stream)? > 0.0);
        assert_eq!(
            tensor
                .bytes
                .to_host_vec(&stream)?
                .into_iter()
                .any(|byte| byte & 0x77 != 0),
            expected_nonzero,
            "{name}",
        );
    }

    let mut backbone_checkpoint = Vec::new();
    crate::checkpoint::write_uploaded_model_to(
        &stream,
        &trainer.uploaded,
        &mut backbone_checkpoint,
    )?;
    drop(parameters);
    drop(scratch);
    drop(trainer);
    drop(stream);

    let mut reopened =
        Trainer::from_hnet_backbone_checkpoint(0x47505432, backbone_checkpoint.as_slice())?;
    drop(backbone_checkpoint);
    let snapshot = Snapshot::read(&reopened.runtime, outer_checkpoint.as_slice(), 1)?;
    assert_eq!(snapshot.byte_context, Some(128));
    assert_eq!(snapshot.outer_rms_norm, rms);
    let mut scratch = HierarchyScratch::new(&reopened.runtime, 2, 128, OUTER_WIDTH as u32, snapshot.outer_rms_norm)?;
    let saved = snapshot.weights();
    let saved_losses = reopened.score_hnet_bytes(
        &mut scratch,
        &batch,
        saved.embedding,
        saved.hierarchy(),
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
    )?;
    assert_eq!(losses, saved_losses);
    let saved_batch: super::bytes::ByteBatch =
        serde_json::from_slice(&serde_json::to_vec(&batch)?)?;
    let saved = snapshot.weights();
    let (stride, chunks) = replay_route(
        &reopened.runtime,
        &saved_batch,
        saved.embedding,
        saved.hierarchy(),
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
        snapshot.outer_rms_norm,
    )?;
    assert_eq!((2 * stride, chunks), (saved_losses.backbone_rows, saved_losses.routed_chunks));
    assert_eq!(reopened.buffers.optimizer_state.step, 0);
    Ok(())
}

#[test]
#[ignore = "requires sm_120a PTX and the full native KDA backbone"]
fn native_routed_backbone_executes_and_reverses_real_blocks() -> AppResult {
    let mut trainer = Trainer::new_full_kda(0x47505432)?;
    let stream = trainer.runtime.stream.clone();
    let extra = DeviceBuffer::from_host(&stream, &[3.0_f32, 4.0])?;
    trainer.prepare_hnet_optimizer(&[("hnet.test_outer_gradient", &extra)])?;
    let unused_gradient = [f32::NAN];
    for buffer in [
        &trainer.buffers.backward.d_lm_head_weight,
        &trainer.buffers.next_latent_grads.d_transition_weight,
    ] {
        unsafe {
            cuda_core::memory::memcpy_htod_async(
                buffer.cu_deviceptr(),
                unused_gradient.as_ptr(),
                size_of::<f32>(),
                stream.cu_stream(),
            )?;
        }
    }
    stream.synchronize()?;
    let stage = trainer.runtime.hnet_stage_module()?;
    const BATCH: usize = 2;
    const OUTER: usize = 256;
    const WIDTH: usize = 512;
    let lengths = [192, 91];
    let queries = [0x3c00_u16, 0].repeat(BATCH * OUTER);
    let mut keys = [0x3c00_u16, 0].repeat(BATCH * OUTER);
    // A negative cosine selects these positions. An orthogonal key is a
    // continuation under the released router's tie rule.
    for row in [41, 98, OUTER + 32] {
        keys[2 * row..2 * row + 2].copy_from_slice(&[0xbc00, 0x3c00]);
    }
    let encoded: Vec<_> = (0..BATCH * OUTER * WIDTH)
        .map(|index| [0x3000_u16, 0xb000, 0x3400, 0x2800][(index + index / WIDTH) % 4])
        .collect();
    let q = DeviceBuffer::from_host(&stream, &queries)?;
    let k = DeviceBuffer::from_host(&stream, &keys)?;
    let valid = DeviceBuffer::from_host(&stream, &lengths)?;
    let encoded = DeviceBuffer::from_host(&stream, &encoded)?;
    let plan = stage.route(
        &stream,
        &q,
        &k,
        &valid,
        StageShape {
            batch: BATCH as u32,
            outer_stride: OUTER as u32,
            features: WIDTH as u32,
            router_width: 2,
            inner_alignment: GPT2_MLP_ROUTE_TILE as u32,
        },
        RatioObjective {
            target: 4.0,
            weight: 0.03,
        },
    )?;
    assert_eq!(plan.inner_lengths().to_host_vec(&stream)?, [3, 2]);
    assert_eq!(plan.inner_stride(), GPT2_MLP_ROUTE_TILE as u32);
    let gathered = stage.gather(&plan, &encoded)?.to_host_vec(&stream)?;
    let padding = DeviceBuffer::zeroed(&stream, GPT2_N_EMBD - WIDTH)?;
    let rms = trainer.runtime.hnet_rms_norm_module()?;
    let scale = unit_norm_scale(&stream, GPT2_N_EMBD)?;
    let tape = trainer.forward_routed_backbone(
        &stage,
        &plan,
        &encoded,
        Some(&padding),
        &rms,
        scale.device(),
    )?;
    let native = tape.output().to_host_vec(&stream)?;
    assert_ne!(native, gathered);
    for (sequence, valid) in [3, 2].into_iter().enumerate() {
        let row_base = sequence * plan.inner_stride() as usize;
        let real = &native[row_base * WIDTH..(row_base + valid) * WIDTH];
        assert!(real.iter().all(|&bits| bits & 0x7c00 != 0x7c00));
        let tail =
            &native[(row_base + valid) * WIDTH..(row_base + plan.inner_stride() as usize) * WIDTH];
        assert!(tail.iter().all(|&bits| bits == 0));
    }

    let output_gradient = (0..BATCH * OUTER * WIDTH)
        .map(|i| [0.0001_f32, -0.0002, 0.0003][i % 3])
        .collect::<Vec<_>>();
    let output_gradient = DeviceBuffer::from_host(&stream, &output_gradient)?;
    let smoothed = stage.smooth_chunks(&plan, tape.output())?;
    let reverse = stage.backward(&smoothed, &output_gradient)?;
    drop(smoothed);
    let (inner_adjoint, scale_adjoint) = tape.backward(&reverse.d_inner, true)?;
    let scale_adjoint = scale_adjoint.to_host_vec(&stream)?;
    assert!(scale_adjoint[..WIDTH].iter().any(|grad| *grad != 0.0));
    assert!(scale_adjoint[WIDTH..].iter().all(|grad| *grad == 0.0));
    let d_padding = inner_adjoint.d_padding.unwrap().to_host_vec(&stream)?;
    assert_eq!(d_padding.len(), GPT2_N_EMBD - WIDTH);
    assert!(d_padding.iter().all(|grad| grad.is_finite()));
    assert!(d_padding.iter().any(|grad| *grad != 0.0));
    let encoder_adjoint = stage
        .scatter(&plan, &inner_adjoint.d_features)?
        .to_host_vec(&stream)?;
    assert!(encoder_adjoint.iter().all(|value| value.is_finite()));
    assert!(
        encoder_adjoint
            .chunks_exact(WIDTH)
            .enumerate()
            .all(|(row, grad)| {
                let selected = [0, 41, 98, OUTER, OUTER + 32].contains(&row);
                selected == grad.iter().any(|value| *value != 0.0)
            })
    );
    assert_eq!(trainer.buffers.optimizer_state.step, 0);
    let state = &trainer.buffers.optimizer_state;
    let before_block_affine = state.blocks[0].ln_1.bias.z_master.to_host_vec(&stream)?;
    let before_final_affine = state.ln_f.weight.z_master.to_host_vec(&stream)?;
    assert!(state.next_latent.is_none());
    assert!(state.token_embedding.is_none());
    let before_embedding_scale = trainer
        .uploaded
        .token_embedding
        .global_scale_to_host(&stream)?;
    let update = trainer.update_hnet_backbone(plan.batch() * plan.inner_stride(), None)?;
    assert!(!update.trace.update_skipped);
    assert!(update.trace.grad_norm.is_finite() && update.trace.grad_norm >= 5.0);
    let state = &trainer.buffers.optimizer_state;
    assert_eq!(state.step, 1);
    assert_ne!(
        state.blocks[0].ln_1.bias.z_master.to_host_vec(&stream)?,
        before_block_affine
    );
    assert_eq!(
        state.ln_f.weight.z_master.to_host_vec(&stream)?,
        before_final_affine
    );
    assert!(state.next_latent.is_none());
    assert!(state.token_embedding.is_none());
    assert_eq!(
        trainer
            .uploaded
            .token_embedding
            .global_scale_to_host(&stream)?,
        before_embedding_scale
    );
    Ok(())
}
