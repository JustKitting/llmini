use std::{
    fs::File,
    io::{BufReader, Write},
    path::Path,
    time::Instant,
};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_MLP_ROUTE_TILE, GPT2_SEQ_LEN, Gpt2Rng};
use rust_kernels_cuda::{hnet_byte_head::BYTE_BOS, hnet_stage::RatioObjective};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    OUTER_LAYERS, RoutedCapacityExceeded, Trainer,
    bytes::{ByteBatch, ByteDocuments},
    hierarchy::{HierarchyScratch, replay_route},
    parameters::{OUTER_WIDTH, Parameters, WeightViews},
    snapshot::{BACKBONE_FILE, OUTER_FILE, Snapshot},
};
use crate::{
    AppResult, reference_validation,
    training::{launch::TrainConfig, runtime::Runtime},
};

pub(super) const RATIO: RatioObjective = RatioObjective {
    target: 4.0,
    weight: 0.03,
};

#[derive(Default)]
struct RoutingCounts {
    outer_inputs: u64,
    outer_rows: u64,
    routed_chunks: u64,
    backbone_rows: u64,
}

impl RoutingCounts {
    fn add(&mut self, outer_inputs: u32, outer_rows: usize, chunks: u32, backbone_rows: u32) {
        self.outer_inputs += u64::from(outer_inputs);
        self.outer_rows += outer_rows as u64;
        self.routed_chunks += u64::from(chunks);
        self.backbone_rows += u64::from(backbone_rows);
    }

    fn report(&self) -> serde_json::Value {
        json!({
            "outer_inputs": self.outer_inputs,
            "outer_rows": self.outer_rows,
            "routed_chunks": self.routed_chunks,
            "backbone_rows": self.backbone_rows,
            "inputs_per_chunk": self.outer_inputs as f64 / self.routed_chunks as f64,
            "inputs_per_backbone_row": self.outer_inputs as f64 / self.backbone_rows as f64,
            "outer_padding_fraction": 1.0 - self.outer_inputs as f64 / self.outer_rows as f64,
            "backbone_padding_fraction":
                1.0 - self.routed_chunks as f64 / self.backbone_rows as f64,
        })
    }
}

pub(in crate::training) fn run(
    training: &Path,
    holdout: &Path,
    output: &Path,
    config: TrainConfig,
    ratio_loss_weight: Option<f32>,
    outer_adam_lr: Option<f32>,
    document_boundaries: bool,
) -> AppResult {
    let ratio = RatioObjective {
        weight: ratio_loss_weight.unwrap_or(RATIO.weight),
        ..RATIO
    };
    if !ratio.weight.is_finite() || ratio.weight < 0.0 {
        return Err("H-Net ratio loss weight must be finite and nonnegative".into());
    }
    if outer_adam_lr.is_some_and(|lr| !lr.is_finite() || lr <= 0.0) {
        return Err("H-Net outer Adam learning rate must be finite and positive".into());
    }
    if training.canonicalize()? == holdout.canonicalize()? {
        return Err("H-Net training and holdout must use separate byte documents".into());
    }
    let mut documents = open(training)?;
    open(holdout)?.require_document_layout()?;
    let batch_size = GPT2_BATCH_SIZE as u32;
    let alignment = GPT2_MLP_ROUTE_TILE as u32;
    let stride = documents.training_stride(GPT2_SEQ_LEN as u32, alignment)?;
    let mut pending = documents.next_training_batch(batch_size, stride, alignment, document_boundaries)?;
    if pending.is_none() {
        return Err("the H-Net training file has no byte targets".into());
    }
    let mut trainer = Trainer::new_hnet_backbone(config.seed, OUTER_LAYERS)?;
    let mut parameters = Parameters::new(
        &mut trainer,
        OUTER_LAYERS,
        ratio.target,
        config.seed ^ 0x485f_4e45,
        outer_adam_lr,
    )?;
    let mut scratch = HierarchyScratch::new(
        &trainer.runtime, batch_size, stride, OUTER_WIDTH as u32, parameters.outer_rms_norm,
    )?;
    println!("hnet_outer_rms_norm={}", parameters.outer_rms_norm);
    let mut rng = Gpt2Rng::new(config.seed ^ 0x5f4e_4554);
    println!("run_dir={}", output.display());
    println!("hnet_outer_qk_clip={}", parameters.outer_qk_clip_enabled());
    println!("hnet_document_boundaries={document_boundaries}");
    println!(
        "hnet_training_bytes={} hnet_holdout_bytes={} batch={} sequence_bytes={} routed_context={} outer_width={} encoder_layers={} decoder_layers={} ratio={} ratio_loss_weight={} outer_adam_lr={} seed={} steps={}",
        training.display(),
        holdout.display(),
        batch_size,
        stride,
        GPT2_SEQ_LEN,
        OUTER_WIDTH,
        OUTER_LAYERS,
        OUTER_LAYERS,
        ratio.target,
        ratio.weight,
        parameters.outer_adam_peak_lr(),
        config.seed,
        config.step_cap
    );

    let mut elapsed = 0.0;
    let mut attempts = 0;
    let mut trained_bytes = 0_u64;
    let mut routing = RoutingCounts::default();
    let stop_on_nonfinite = crate::training::env::env_bool("TRAIN_STOP_ON_NONFINITE").unwrap_or(false);
    let gradient_interval = crate::training::env::env_usize("TRAIN_GRADIENT_COMPONENT_INTERVAL")
        .filter(|&interval| interval > 0);
    let mut replay_norm = crate::training::env::env_f32("TRAIN_HNET_GRADIENT_REPLAY_NORM")
        .filter(|value| value.is_finite() && *value > 0.0);
    let replay_attempt = crate::training::env::env_usize("TRAIN_HNET_GRADIENT_REPLAY_ATTEMPT")
        .filter(|&attempt| attempt > 0);
    if let Some(threshold) = replay_norm {
        println!("hnet_gradient_replay_norm={threshold}");
    }
    if let Some(attempt) = replay_attempt {
        println!("hnet_gradient_replay_attempt={attempt}");
    }
    let mut gradient_log = gradient_interval
        .map(|_| File::create(output.join("gradient_components.jsonl")))
        .transpose()?;
    for index in 0..config.step_cap {
        if elapsed >= config.max_seconds {
            break;
        }
        let start = Instant::now();
        // Each reopening preserves the complete document boundaries at the epoch edge.
        let batch = if let Some(batch) = pending.take() {
            batch
        } else if let Some(batch) = documents.next_training_batch(batch_size, stride, alignment, document_boundaries)? {
            batch
        } else {
            documents = open(training)?;
            documents
                .next_training_batch(batch_size, stride, alignment, document_boundaries)?
                .ok_or("H-Net training file stopped supplying targets")?
        };
        let outer_rng_state = rng.state();
        let backbone_rng_state = trainer.rng.state();
        let step = match trainer.train_hnet_step(&mut scratch, &mut parameters, &batch, ratio, &mut rng)
        {
            Ok(step) => step,
            Err(error) => {
                let attempt = index + 1;
                if let Some(overflow) = error.downcast_ref::<RoutedCapacityExceeded>() {
                    let capture = output.join("route-overflow");
                    let saved = capture_failed_step(
                        &trainer,
                        &parameters,
                        &capture,
                        stride,
                        &batch,
                        json!({
                            "attempt": attempt,
                            "applied_updates": trainer.buffers.optimizer_state.step,
                            "source": training,
                            "trained_bytes": trained_bytes,
                            "seed": config.seed,
                            "outer_rng_state": outer_rng_state,
                            "backbone_rng_state": backbone_rng_state,
                            "ratio_target": ratio.target,
                            "ratio_loss_weight": ratio.weight,
                            "routed_context": GPT2_SEQ_LEN,
                            "routed_stride": overflow.stride,
                            "routed_chunks": overflow.routed_chunks,
                            "weights_view": "router_represented_training",
                            "backbone_executed": false,
                        }),
                    );
                    match saved {
                        Ok(()) => println!("hnet_route_overflow_capture={}", capture.display()),
                        Err(error) => eprintln!("hnet_route_overflow_capture_failed attempt={attempt}: {error}"),
                    }
                }
                return Err(format!("H-Net attempt {attempt}: {error}").into());
            }
        };
        trainer.runtime.stream.synchronize()?;
        let step_time = start.elapsed().as_secs_f64();
        elapsed += step_time;
        attempts = index + 1;
        trained_bytes += u64::from(batch.raw_bytes);
        let outer_inputs = batch.active_inputs();
        let routed_chunks = step.routed_chunks;
        routing.add(outer_inputs, batch.inputs.len(), routed_chunks, step.backbone_rows);
        let optimizer = step.optimizer;
        let nonfinite = step.has_nonfinite();
        if let (Some(interval), Some(file)) = (gradient_interval, gradient_log.as_mut())
            && (attempts == 1
                || attempts.is_multiple_of(interval)
                || attempts == config.step_cap
                || optimizer.update_skipped
                || nonfinite)
        {
            let mut snapshot =
                trainer.completed_gradient_components(attempts, optimizer.grad_norm)?;
            snapshot["byte_ce"] = json!(step.byte_ce);
            snapshot["ratio_loss"] = json!(step.ratio_loss);
            snapshot["trained_bytes"] = json!(trained_bytes);
            snapshot["outer_stride"] = json!(batch.stride);
            snapshot["routed_stride"] = json!(step.backbone_rows / batch_size);
            snapshot["update_skipped"] = json!(optimizer.update_skipped);
            snapshot["skip_loss_spike"] = json!(optimizer.skip_loss_spike);
            snapshot["skip_grad_norm_spike"] = json!(optimizer.skip_grad_norm_spike);
            snapshot["skip_non_finite"] = json!(optimizer.skip_non_finite);
            snapshot["outer_kda_norm_max"] = scratch.outer.qk_norm_report(&trainer.runtime)?;
            snapshot["backbone_qk"] = trainer.backbone_qk_report(optimizer.update_skipped)?;
            serde_json::to_writer(&mut *file, &snapshot)?;
            writeln!(file)?;
            file.flush()?;
        }
        if index.is_multiple_of(config.log_interval)
            || attempts == config.step_cap
            || optimizer.update_skipped
            || nonfinite
        {
            println!(
                "hnet_step attempt={attempts} optimizer_step={} outer_stride={} routed_stride={} outer_inputs={outer_inputs} routed_chunks={routed_chunks} byte_ce={:.8} ratio_loss={:.8} grad_norm={:.6} skipped={} skip_loss_spike={} skip_grad_norm_spike={} skip_non_finite={} step_ms={:.3} trained_bytes={trained_bytes}",
                trainer.buffers.optimizer_state.step,
                batch.stride,
                step.backbone_rows / batch_size,
                step.byte_ce,
                step.ratio_loss,
                optimizer.grad_norm,
                optimizer.update_skipped,
                optimizer.skip_loss_spike,
                optimizer.skip_grad_norm_spike,
                optimizer.skip_non_finite,
                step_time * 1000.0
            );
        }
        if stop_on_nonfinite && nonfinite {
            let capture = capture_failed_step(
                &trainer,
                &parameters,
                &output.join("nonfinite"),
                stride,
                &batch,
                json!({
                    "attempt": attempts,
                    "applied_updates": trainer.buffers.optimizer_state.step,
                    "source": training,
                    "trained_bytes": trained_bytes,
                    "seed": config.seed,
                    "outer_rng_state": outer_rng_state,
                    "backbone_rng_state": backbone_rng_state,
                    "ratio_target": ratio.target,
                    "ratio_loss_weight": ratio.weight,
                    "routed_context": GPT2_SEQ_LEN,
                    "routed_stride": step.backbone_rows / batch_size,
                    "weights_view": "represented_training",
                }),
            );
            match capture {
                Ok(()) => println!("hnet_nonfinite_capture={}", output.join("nonfinite").display()),
                Err(error) => eprintln!("hnet_nonfinite_capture_failed attempt={attempts}: {error}"),
            }
            return Err(format!("nonfinite H-Net training at attempted step {attempts}").into());
        }
        let selected_attempt = replay_attempt == Some(attempts);
        let rejected_gradient =
            !nonfinite && optimizer.skip_grad_norm_spike && optimizer.update_skipped;
        let threshold_replay =
            rejected_gradient && replay_norm.is_some_and(|threshold| optimizer.grad_norm >= threshold);
        if selected_attempt && !rejected_gradient {
            println!(
                "hnet_gradient_replay_not_rejected attempt={attempts} grad_norm={} update_skipped={}",
                optimizer.grad_norm, optimizer.update_skipped
            );
        }
        if threshold_replay {
            replay_norm = None;
        }
        if rejected_gradient && (selected_attempt || threshold_replay) {
            let path = output.join(format!("gradient-replay-{attempts}.json"));
            let saved = (|| -> AppResult<()> {
                let mut report = trainer.replay_hnet_gradients(
                    &mut scratch,
                    &mut parameters,
                    &batch,
                    ratio,
                    [backbone_rng_state, outer_rng_state],
                    attempts,
                )?;
                report["original"] = json!({
                    "gradient_norm": optimizer.grad_norm,
                    "byte_ce": step.byte_ce,
                    "ratio_loss": step.ratio_loss,
                    "applied_updates": trainer.buffers.optimizer_state.step,
                    "trained_bytes": trained_bytes,
                    "routed_chunks": step.routed_chunks,
                    "backbone_rows": step.backbone_rows,
                });
                let original_norm = f64::from(optimizer.grad_norm);
                let replayed = &report["training"];
                report["reproduced"] = json!(
                    replayed["byte_ce"] == report["original"]["byte_ce"]
                        && replayed["ratio_loss"] == report["original"]["ratio_loss"]
                        && replayed["routed_chunks"] == report["original"]["routed_chunks"]
                        && replayed["backbone_rows"] == report["original"]["backbone_rows"]
                        && replayed["global_gradient_norm"].as_f64().is_some_and(|norm| {
                            (norm - original_norm).abs() < 5e-5 * original_norm.max(1.0)
                        })
                );
                report["batch"] = serde_json::to_value(&batch)?;
                let temporary = path.with_extension("json.partial");
                let mut file = std::io::BufWriter::new(File::create_new(&temporary)?);
                serde_json::to_writer(&mut file, &report)?;
                file.flush()?;
                std::fs::rename(temporary, &path)?;
                Ok(())
            })();
            match saved {
                Ok(()) => println!("hnet_gradient_replay attempt={attempts} output={}", path.display()),
                Err(error) => eprintln!("hnet_gradient_replay_failed attempt={attempts}: {error}"),
            }
        }
        if config
            .eval_interval
            .is_some_and(|interval| attempts.is_multiple_of(interval))
            && attempts < config.step_cap
            && elapsed < config.max_seconds
        {
            let metrics = score_holdout(&mut trainer, &mut parameters, &mut scratch, holdout)?;
            println!("hnet_holdout attempt={attempts} {metrics}");
        }
    }

    materialize_averaged_weights(&mut trainer, &mut parameters)?;
    save_hnet_checkpoint(&trainer, &parameters, output, stride)?;
    let updates = trainer.buffers.optimizer_state.step;
    println!("hnet_checkpoint_saved attempt={attempts} completed_steps={updates}");

    let metrics = score_averaged(&mut trainer, &mut scratch, holdout, parameters.weights())?;
    println!(
        "hnet_holdout attempt={attempts} completed_steps={updates} train_seconds={elapsed:.3} {metrics}"
    );
    let report = json!({
        "training_documents": training, "holdout_documents": holdout, "seed": config.seed,
        "batch_size": batch_size, "context_bytes": stride, "routed_context": GPT2_SEQ_LEN,
        "encoder_layers": OUTER_LAYERS,
        "decoder_layers": OUTER_LAYERS, "outer_width": OUTER_WIDTH, "target_ratio": ratio.target,
        "ratio_loss_weight": ratio.weight, "outer_adam_lr": parameters.outer_adam_peak_lr(),
        "outer_rms_norm": parameters.outer_rms_norm,
        "attempts": attempts, "completed_steps": updates,
        "trained_bytes": trained_bytes, "train_seconds": elapsed, "holdout": metrics,
        "outer_inputs": routing.outer_inputs, "routed_chunks": routing.routed_chunks,
        "backbone_rows": routing.backbone_rows, "training_routing": routing.report(),
    });
    let temporary = output.join("holdout.json.partial");
    let metrics_output = File::create_new(&temporary)?;
    serde_json::to_writer_pretty(metrics_output, &report)?;
    std::fs::rename(temporary, output.join("holdout.json"))?;
    Ok(())
}

fn open(path: &Path) -> AppResult<ByteDocuments<BufReader<File>>> {
    Ok(ByteDocuments::new(BufReader::new(File::open(path)?))?)
}

fn capture_failed_step(
    trainer: &Trainer,
    parameters: &Parameters,
    capture: &Path,
    stride: u32,
    batch: &ByteBatch,
    mut metadata: serde_json::Value,
) -> AppResult {
    let staging = capture.with_extension("partial");
    std::fs::create_dir(&staging)?;
    save_hnet_checkpoint(trainer, parameters, &staging, stride)?;
    metadata["batch"] = serde_json::to_value(batch)?;
    let file = File::create_new(staging.join("batch.json"))?;
    let mut json_output = std::io::BufWriter::new(file);
    serde_json::to_writer(&mut json_output, &metadata)?;
    json_output.flush()?;
    std::fs::rename(staging, capture)?;
    Ok(())
}

#[derive(burn::serde::Deserialize)]
#[serde(crate = "burn::serde")]
struct OverflowCapture {
    attempt: u32,
    weights_view: String,
    routed_context: u32,
    routed_stride: u32,
    routed_chunks: u32,
    ratio_target: f32,
    ratio_loss_weight: f32,
    batch: ByteBatch,
}

pub(in crate::training) fn replay_overflow(path: &Path) -> AppResult {
    let capture: OverflowCapture =
        serde_json::from_reader(BufReader::new(File::open(path.join("batch.json"))?))?;
    let batch = &capture.batch;
    let rows = GPT2_BATCH_SIZE
        .checked_mul(batch.stride as usize)
        .ok_or("H-Net capture row count overflows")?;
    if capture.weights_view != "router_represented_training"
        || capture.routed_stride <= capture.routed_context
        || !capture.ratio_target.is_finite()
        || capture.ratio_target <= 1.0
        || !capture.ratio_loss_weight.is_finite()
        || capture.ratio_loss_weight < 0.0
        || batch.stride == 0
        || !batch.stride.is_multiple_of(GPT2_MLP_ROUTE_TILE as u32)
        || batch.inputs.len() != rows
        || batch.targets.len() != rows
        || batch.lengths.len() != GPT2_BATCH_SIZE
        || batch.lengths.iter().any(|&len| len > batch.stride)
        || batch.inputs.iter().any(|&token| token > BYTE_BOS)
    {
        return Err("invalid H-Net routing overflow capture".into());
    }

    let runtime = Runtime::new()?;
    let outer = path.join(OUTER_FILE);
    let snapshot = Snapshot::load(&runtime, &outer, OUTER_LAYERS)?;
    if snapshot
        .byte_context
        .is_none_or(|capacity| batch.stride > capacity)
    {
        return Err("captured H-Net batch exceeds the outer checkpoint byte context".into());
    }
    let weights = snapshot.weights();
    let (stride, chunks) = replay_route(
        &runtime,
        batch,
        weights.embedding,
        weights.hierarchy(),
        RatioObjective {
            target: capture.ratio_target,
            weight: capture.ratio_loss_weight,
        },
        snapshot.outer_rms_norm,
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "capture": path,
            "attempt": capture.attempt,
            "outer_stride": batch.stride,
            "captured_capacity": capture.routed_context,
            "captured_routed_stride": capture.routed_stride,
            "captured_routed_chunks": capture.routed_chunks,
            "replayed_routed_stride": stride,
            "replayed_routed_chunks": chunks,
            "reproduced": stride == capture.routed_stride && chunks == capture.routed_chunks,
        }))?
    );
    Ok(())
}

#[derive(burn::serde::Deserialize)]
#[serde(crate = "burn::serde")]
struct NonfiniteCapture {
    attempt: usize,
    applied_updates: u32,
    seed: u64,
    outer_rng_state: u64,
    backbone_rng_state: u64,
    weights_view: String,
    routed_context: u32,
    routed_stride: u32,
    ratio_target: f32,
    ratio_loss_weight: f32,
    batch: ByteBatch,
}

pub(in crate::training) fn replay_nonfinite(path: &Path) -> AppResult {
    let capture: NonfiniteCapture =
        serde_json::from_reader(BufReader::new(File::open(path.join("batch.json"))?))?;
    let batch = &capture.batch;
    if capture.weights_view != "represented_training"
        || capture.routed_context as usize != GPT2_SEQ_LEN
        || !capture.ratio_target.is_finite()
        || capture.ratio_target <= 1.0
        || !capture.ratio_loss_weight.is_finite()
        || capture.ratio_loss_weight < 0.0
        || capture.applied_updates as usize >= capture.attempt
        || batch.scored_targets == 0
        || batch.inputs.iter().any(|&token| token > BYTE_BOS)
    {
        return Err("invalid H-Net nonfinite capture".into());
    }
    let mut trainer =
        Trainer::from_hnet_backbone_checkpoint(capture.seed, File::open(path.join(BACKBONE_FILE))?)?;
    let snapshot = Snapshot::load(&trainer.runtime, &path.join(OUTER_FILE), OUTER_LAYERS)?;
    let context = snapshot.byte_context.ok_or("missing captured H-Net byte context")?;
    let mut parameters =
        Parameters::new(&mut trainer, OUTER_LAYERS, capture.ratio_target, capture.seed, None)?;
    let mut scratch = HierarchyScratch::new(
        &trainer.runtime,
        GPT2_BATCH_SIZE as u32,
        context,
        OUTER_WIDTH as u32,
        snapshot.outer_rms_norm,
    )?;
    trainer.rng = Gpt2Rng::new(capture.backbone_rng_state);
    let mut outer_rng = Gpt2Rng::new(capture.outer_rng_state);
    // The saved tensors already contain the represented training weights.
    // Avoid requantizing them from the newly allocated optimizer buffers.
    trainer.buffers.optimizer_state.step = capture.applied_updates;
    trainer.buffers.optimizer_state.mark_training_weights_ready();
    let ratio = RatioObjective { target: capture.ratio_target, weight: capture.ratio_loss_weight };
    let (_, gradients) = parameters.training_views();
    let weights = snapshot.weights();
    let (adjoints, lookup) = trainer.backward_hnet_bytes(
        &mut scratch, batch, weights.embedding, weights.hierarchy(), gradients, ratio,
        &mut outer_rng, true,
    )?;
    let stream = &trainer.runtime.stream;
    parameters.bind_gradients(stream, &adjoints, &lookup)?;
    let loss: f32 = adjoints.byte_losses.to_host_vec(stream)?.into_iter().sum();
    let norm = trainer.buffers.grad_clip.clip(stream, &trainer.runtime.optimizer)?.norm;
    let mut report = trainer.completed_gradient_components(capture.attempt, norm)?;
    let stride = adjoints.backbone_rows / GPT2_BATCH_SIZE as u32;
    report["scope"] = json!("captured_hnet_backward");
    report["source"] = json!(path);
    report["byte_ce"] = json!(loss / batch.scored_targets as f32);
    report["ratio_loss"] = json!(adjoints.ratio_loss.to_host_vec(stream)?[0]);
    report["captured_routed_stride"] = json!(capture.routed_stride);
    report["replayed_routed_stride"] = json!(stride);
    report["routed_chunks"] = json!(adjoints.routed_chunks);
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn save_hnet_checkpoint(
    trainer: &Trainer,
    parameters: &Parameters,
    output: &Path,
    stride: u32,
) -> AppResult {
    let backbone = output.join("hnet-backbone.ckpt.partial");
    let outer = output.join("hnet-outer.ckpt.partial");
    trainer.save_model(&backbone)?;
    parameters.save_weights(&trainer.runtime.stream, &outer, stride)?;
    std::fs::rename(backbone, output.join(BACKBONE_FILE))?;
    std::fs::rename(outer, output.join(OUTER_FILE))?;
    Ok(())
}

fn score_holdout(
    trainer: &mut Trainer,
    parameters: &mut Parameters,
    scratch: &mut HierarchyScratch,
    path: &Path,
) -> AppResult<serde_json::Value> {
    materialize_averaged_weights(trainer, parameters)?;
    score_averaged(trainer, scratch, path, parameters.weights())
}

fn materialize_averaged_weights(trainer: &mut Trainer, parameters: &mut Parameters) -> AppResult {
    trainer.materialize_evaluation_weights()?;
    parameters.materialize(&trainer.runtime, &mut trainer.buffers.optimizer, 1.0)
}

pub(in crate::training) enum EvaluationData<'a> {
    Documents(&'a Path),
    Answers(&'a Path),
}

pub(in crate::training) fn evaluate(
    run: &Path,
    input: EvaluationData<'_>,
    output: Option<&Path>,
) -> AppResult {
    let answers = match input {
        EvaluationData::Documents(holdout) => {
            open(holdout)?.require_document_layout()?;
            None
        }
        EvaluationData::Answers(path) => {
            Some(crate::training::reference_eval::answers::load(path)?)
        }
    };
    let backbone = run.join(BACKBONE_FILE);
    let outer = run.join(OUTER_FILE);
    let backbone_sha = crate::reference_validation::sha256(&backbone)?;
    let outer_sha = crate::reference_validation::sha256(&outer)?;
    let mut trainer = Trainer::from_hnet_backbone_checkpoint(0x47505432, File::open(&backbone)?)?;
    let snapshot = Snapshot::load(&trainer.runtime, &outer, OUTER_LAYERS)?;
    let context = snapshot.byte_context.unwrap_or(GPT2_SEQ_LEN as u32);
    let checkpoints = json!({
        "backbone_checkpoint": backbone,
        "backbone_sha256": backbone_sha,
        "outer_checkpoint": outer,
        "outer_sha256": outer_sha,
        "context_bytes": context,
        "routed_context": GPT2_SEQ_LEN,
        "batch_size": GPT2_BATCH_SIZE,
        "outer_rms_norm": snapshot.outer_rms_norm,
    });
    let mut report = match input {
        EvaluationData::Documents(holdout) => {
            let mut scratch = HierarchyScratch::new(
                &trainer.runtime,
                GPT2_BATCH_SIZE as u32,
                context,
                OUTER_WIDTH as u32,
                snapshot.outer_rms_norm,
            )?;
            let metrics = score_averaged(&mut trainer, &mut scratch, holdout, snapshot.weights())?;
            json!({"holdout_documents": holdout, "holdout": metrics})
        }
        EvaluationData::Answers(path) => {
            let (digest, records) = answers.expect("answer records loaded before CUDA");
            let mut result = super::answers::score(&mut trainer, &snapshot, &records, context)?;
            result["status"] = json!("completed");
            result["model"] = json!("hnet");
            result["answer_file"] = json!(path);
            result["answer_file_sha256"] = json!(digest);
            result
        }
    };
    report
        .as_object_mut()
        .unwrap()
        .extend(checkpoints.as_object().unwrap().clone());
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(path) = output {
        let mut file = File::create_new(path)?;
        writeln!(file, "{text}")?;
    }
    println!("{text}");
    Ok(())
}

fn score_averaged(
    trainer: &mut Trainer,
    scratch: &mut HierarchyScratch,
    path: &Path,
    weights: WeightViews<'_>,
) -> AppResult<serde_json::Value> {
    let mut documents = open(path)?;
    let start = Instant::now();
    let mut batches = 0_usize;
    let mut bytes = 0_u64;
    let mut targets = 0_u64;
    let mut nll = 0.0_f64;
    let mut routing = RoutingCounts::default();
    let mut digest = Sha256::new();
    let mut raw = Vec::new();
    let (batch_size, context) = scratch.capacity_shape();
    let continuation_stride =
        (context as usize * reference_validation::STRIDE / reference_validation::CONTEXT) as u32;
    let alignment = GPT2_MLP_ROUTE_TILE as u32;
    while let Some(batch) =
        documents.next_holdout_batch(batch_size, context, continuation_stride, alignment)?
    {
        let scores = trainer.score_hnet_bytes(
            scratch,
            &batch,
            weights.embedding,
            weights.hierarchy(),
            RATIO,
        )?;
        routing.add(
            batch.lengths.iter().sum(),
            batch.inputs.len(),
            scores.routed_chunks,
            scores.backbone_rows,
        );
        nll += scores.losses.into_iter().map(f64::from).sum::<f64>();
        bytes += u64::from(batch.raw_bytes);
        targets += u64::from(batch.scored_targets);
        raw.clear();
        raw.extend(batch.targets.iter().filter_map(|&id| u8::try_from(id).ok()));
        digest.update(&raw);
        batches += 1;
        if batches.is_multiple_of(100) {
            println!(
                "hnet_holdout_progress batches={batches} scored_targets={targets} raw_bytes={bytes} elapsed_s={:.3}",
                start.elapsed().as_secs_f64()
            );
        }
    }
    if bytes == 0 || !nll.is_finite() {
        return Err("the H-Net holdout is empty or has a nonfinite score".into());
    }
    Ok(json!({
        "byte_ce": nll / targets as f64,
        "bits_per_byte": nll / (std::f64::consts::LN_2 * bytes as f64),
        "scored_targets": targets, "raw_bytes": bytes,
        "continuation_stride_bytes": continuation_stride,
        "routing": routing.report(),
        "raw_sha256": format!("{:x}", digest.finalize()),
    }))
}
