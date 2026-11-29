use super::{advance_base_backward_rng, window};
use crate::{AppResult, training::Trainer};
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_N_EMBD, GPT2_SEQ_LEN, uses_full_attention};
use serde_json::json;
use std::{env, num::NonZeroU32, path::Path};

#[test]
#[ignore = "replay the captured twelve-layer LIDAS attempt on CUDA"]
fn native_replay_lidas_attempt_6669() -> AppResult {
    let checkpoint = env::var("NVFP4_LIDAS_FAILURE_CHECKPOINT")?;
    let shard = env::var("NVFP4_LIDAS_FAILURE_SHARD")?;
    let input = window::load(Path::new(&shard), 9_306_112, GPT2_BATCH_SIZE, GPT2_SEQ_LEN)?;
    let mut trainer = Trainer::from_checkpoint(0x47505432, Path::new(&checkpoint))?;
    assert_eq!(trainer.active_depth(), 12);
    let batch = trainer.batch_from_windows(&input.tokens, GPT2_BATCH_SIZE)?;
    trainer.forward_for_passes(&batch, 1)?;

    let stream = trainer.runtime.stream.as_ref();
    let saved = trainer.buffers.tape.saved(
        &batch.tokens,
        batch.batch_size as u32,
        batch.seq_len as u32,
        batch.token_count as u32,
        &trainer.buffers.logits,
    );
    let mut decay_tape = Vec::new();
    for (block, tape) in saved.blocks.iter().take(12).enumerate() {
        if uses_full_attention(block) {
            continue;
        }
        let raw = tape.qkv.to_host_vec(stream)?;
        let stride = raw.len() / batch.token_count;
        assert_eq!(stride, 8320);
        let mut nonfinite = 0;
        let mut first = None;
        for (row, values) in raw.chunks_exact(stride).enumerate() {
            for (i, &bits) in values[3 * GPT2_N_EMBD..4 * GPT2_N_EMBD].iter().enumerate() {
                if bits & 0x7c00 == 0x7c00 {
                    nonfinite += 1;
                    first.get_or_insert((row, 3 * GPT2_N_EMBD + i, bits));
                }
            }
        }
        decay_tape.push(json!({"block": block, "nonfinite": nonfinite, "first": first}));
    }

    advance_base_backward_rng(&mut trainer.rng, NonZeroU32::new(6669).unwrap());
    trainer.enqueue_numeric_probe_backward(&batch)?;
    let stream = trainer.runtime.stream.as_ref();
    crate::training::optimizer_apply::add_embedding_lookup_grad(
        stream, &trainer.runtime.optimizer, &batch,
        &mut trainer.buffers.backward, &mut trainer.buffers.next_latent_grads,
    )?;
    let norm = trainer.buffers.grad_clip.clip(stream, &trainer.runtime.optimizer)?.norm;
    let losses = trainer.buffers.backward.losses.to_host_vec(stream)?;
    let loss = losses[..batch.token_count].iter().sum::<f32>() / batch.token_count as f32;
    let updates = trainer.buffers.optimizer_state.step;
    println!(
        "lidas_failure_replay={}",
        json!({"attempt":6669,"active_depth":trainer.active_depth(),"window":input.metadata,
            "decay_tape":decay_tape,"training_loss":loss,"training_loss_bits":loss.to_bits(),
            "gradient_finite":norm.is_finite(),"global_gradient_norm":norm,"optimizer_updates":updates})
    );
    assert_eq!(updates, 0);
    Ok(())
}
