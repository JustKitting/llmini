//! The exact captured 15559 failure: model/input/pass count, zero updates.
use crate::{AppResult, training::Trainer};
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};

#[test]
#[ignore = "requires CUDA and the captured Rational LoRM attempt 525 checkpoint"]
fn native_rational_feedback_replays_mlp_overflow_at_525() -> AppResult {
    use crate::training::gradient_inspection::window;
    use std::path::Path;

    let checkpoint =
        Path::new("target/runs/20261127_104608Z_fineweb_43200s/numerical_failure_weights.ckpt");
    crate::reference_validation::require_hash(
        checkpoint,
        "cc525f82f925913bd5832757d6b066b5f162b55a6ebdf3f1e7247dab53d51c0f",
    )?;
    assert_eq!((GPT2_BATCH_SIZE, GPT2_SEQ_LEN), (8, 2048));
    let input = window::load(
        Path::new("data/fineweb/shards/fineweb_mistral_v01_train_000001.bin"),
        8585216,
        GPT2_BATCH_SIZE,
        GPT2_SEQ_LEN,
    )?;
    assert_eq!(
        input.metadata["source_window_sha256"],
        "481118156cb9858e112d450a2bdc01631e46fd63124407c68b842a96f5b83284"
    );
    let mut trainer = Trainer::from_checkpoint(0x47505432, checkpoint)?;
    assert!(trainer.latent_feedback.is_some() && trainer.mhc.is_some() && trainer.engram.is_some());
    let batch = trainer.batch_from_windows(&input.tokens, GPT2_BATCH_SIZE)?;
    trainer.forward_for_passes(&batch, 2)?;
    let saved = trainer.buffers.tape.saved(
        &batch.tokens,
        batch.batch_size as u32,
        batch.seq_len as u32,
        batch.token_count as u32,
        &trainer.buffers.logits,
    );
    let stream = trainer.runtime.stream.as_ref();
    let counts = saved
        .blocks
        .iter()
        .map(|block| {
            Ok(block
                .mlp_up
                .to_host_vec(stream)?
                .into_iter()
                .filter(|&value| value & 0x7c00 == 0x7c00)
                .count())
        })
        .collect::<Result<Vec<_>, cuda_core::DriverError>>()?;
    let block = &trainer.uploaded.blocks[8];
    let up_scale = block.mlp_up.weight.global_scale.to_host_vec(stream)?[0];
    let down_scale = block.mlp_down.weight.global_scale.to_host_vec(stream)?[0];
    println!(
        "rational_feedback_attempt=525 passes=2 mlp_up_nonfinite={counts:?} block_8_up_global_scale={up_scale:e} block_8_down_global_scale={down_scale:e}"
    );
    assert_eq!(counts[8], 16370);
    assert!(
        counts
            .iter()
            .enumerate()
            .all(|(i, &count)| i == 8 || count == 0)
    );
    assert_eq!(trainer.buffers.optimizer_state.step, 0);
    Ok(())
}

#[test]
#[ignore = "native B8 replay of causal-feedback attempt15559, captured frozen weights/input, no optimizer replay"]
fn native_feedback_failure_15559_layernorm_tape_and_backward() -> AppResult {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let checkpoint =
        root.join("target/runs/20261115_111114Z_fineweb_43200s/numerical_failure_weights.ckpt");
    crate::reference_validation::require_hash(
        &checkpoint,
        "7233bcd236d91f6b1e9a6c1ef64689635d0745a65fb16b433a5816cbb4033f11",
    )?;
    assert_eq!((GPT2_BATCH_SIZE, GPT2_SEQ_LEN), (8, 2048));
    let path = root.join("target/checks/20261115/feedback-failure-15559-input.u16");
    crate::reference_validation::require_hash(
        &path,
        "c41df62b74ab4c4054df75afb09503ed40b54daae0d64625a469c701eb7939a3",
    )?;
    let raw = std::fs::read(&path)?;
    assert_eq!(raw.len(), (GPT2_BATCH_SIZE * GPT2_SEQ_LEN + 1) * 2);
    let contiguous = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect::<Vec<_>>();
    let mut windows = Vec::new();
    for i in 0..GPT2_BATCH_SIZE {
        windows
            .extend_from_slice(&contiguous[i * GPT2_SEQ_LEN..i * GPT2_SEQ_LEN + GPT2_SEQ_LEN + 1]);
    }
    let mut t = Trainer::new_feedback(0x47505432)?;
    t.load_model(&checkpoint)?;
    let batch = t.batch_from_windows(&windows, GPT2_BATCH_SIZE)?;
    let losses = t.eval_token_losses_for_passes(&batch, 2)?;
    assert!(losses.iter().all(|x| x.is_finite()));
    t.forward_for_passes(&batch, 2)?;
    let tape = t.buffers.tape.saved(
        &batch.tokens,
        8,
        2048,
        batch.token_count as u32,
        &t.buffers.logits,
    );
    let mut bad = Vec::new();
    for (index, b) in tape.blocks.iter().enumerate() {
        for (norm, saved) in [(1, &b.ln_1), (2, &b.ln_2)] {
            let nonfinite = saved
                .residual
                .to_host_vec(&t.runtime.stream)?
                .into_iter()
                .filter(|x| x & 0x7c00 == 0x7c00)
                .count();
            if nonfinite > 0 {
                bad.push((index, norm, nonfinite));
            }
        }
    }
    t.enqueue_numeric_probe_backward(&batch)?;
    let gradient = t
        .latent_feedback
        .as_ref()
        .unwrap()
        .grad
        .to_host_vec(&t.runtime.stream)?;
    let bad_gradient = gradient.iter().filter(|x| !x.is_finite()).count();
    let global = t
        .buffers
        .grad_clip
        .clip(&t.runtime.stream, &t.runtime.optimizer)?;
    println!(
        "feedback_failure_15559_replay primary_ce={} nonfinite_norm_tapes={bad:?} nonfinite_fusion_gradient={bad_gradient} passes=2 source=train_000013 offset=5046272 updates=0 optimizer_state_replayed=false",
        losses.iter().map(|&x| f64::from(x)).sum::<f64>() / losses.len() as f64
    );
    assert!(
        bad.is_empty(),
        "finite residuals must not overflow normalization tapes"
    );
    assert_eq!(
        bad_gradient, 0,
        "the exact captured full backward must stay finite"
    );
    assert!(
        global.norm.is_finite(),
        "every parameter/control gradient must remain finite"
    );
    println!(
        "feedback_failure_15559_global_gradient_norm={} all_gradients_finite=true",
        global.norm
    );
    assert_eq!(t.buffers.optimizer_state.step, 0);
    Ok(())
}
