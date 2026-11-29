use super::{advance_base_backward_rng, window};
use crate::{AppResult, training::Trainer};
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_N_EMBD, GPT2_SEQ_LEN, uses_full_attention};
use serde_json::json;
use std::{env, num::NonZeroU32, path::Path};

fn nonfinite_halves(values: &[u16]) -> usize {
    values.iter().filter(|&&value| value & 0x7c00 == 0x7c00).count()
}

#[test]
#[ignore = "replay a captured native CUDA failure without optimizer updates"]
fn inspect_captured_lidas_failure() -> AppResult {
    let checkpoint = env::var("NVFP4_LIDAS_FAILURE_CHECKPOINT")?;
    let shard = env::var("NVFP4_LIDAS_FAILURE_SHARD")?;
    let offset = env::var("NVFP4_LIDAS_FAILURE_OFFSET")?.parse::<usize>()?;
    let attempt = env::var("NVFP4_LIDAS_FAILURE_ATTEMPT")?.parse::<NonZeroU32>()?;
    let input = window::load(Path::new(&shard), offset, GPT2_BATCH_SIZE, GPT2_SEQ_LEN)?;
    let mut trainer = Trainer::from_checkpoint(0x47505432, Path::new(&checkpoint))?;
    let depth = trainer.active_depth();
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
    let mut bad_tapes = Vec::new();
    for (block, tape) in saved.blocks.iter().take(depth).enumerate() {
        let qkv = tape.qkv.to_host_vec(stream)?;
        let stride = qkv.len() / batch.token_count;
        if uses_full_attention(block) {
            let nonfinite = nonfinite_halves(&qkv);
            if nonfinite > 0 {
                bad_tapes.push(json!({"block":block,"tape":"full_attention_qkv","nonfinite":nonfinite}));
            }
        } else {
            assert_eq!(stride, 8320);
            for (section, label) in ["query", "key", "value", "decay"].into_iter().enumerate() {
                let begin = section * GPT2_N_EMBD;
                let end = begin + GPT2_N_EMBD;
                let nonfinite: usize = qkv.chunks_exact(stride)
                    .map(|row| nonfinite_halves(&row[begin..end])).sum();
                if nonfinite > 0 {
                    bad_tapes.push(json!({"block":block,"tape":label,"nonfinite":nonfinite}));
                }
            }
        }
        drop(qkv);
        for (label, buffer) in [
            ("attention_out", Some(tape.attention_out)),
            ("mlp_up", Some(tape.mlp_up)),
            ("kda_v_new", tape.kda_v_new),
            ("kda_w", tape.kda_w),
        ] {
            if let Some(buffer) = buffer {
                let nonfinite = nonfinite_halves(&buffer.to_host_vec(stream)?);
                if nonfinite > 0 {
                    bad_tapes.push(json!({"block":block,"tape":label,"nonfinite":nonfinite}));
                }
            }
        }
    }
    advance_base_backward_rng(&mut trainer.rng, attempt);
    trainer.enqueue_numeric_probe_backward(&batch)?;
    let stream = trainer.runtime.stream.as_ref();
    crate::training::optimizer_apply::add_embedding_lookup_grad(
        stream, &trainer.runtime.optimizer, &batch,
        &mut trainer.buffers.backward, &trainer.buffers.next_latent_grads,
    )?;
    let norm = trainer.buffers.grad_clip.clip(stream, &trainer.runtime.optimizer)?.norm;
    let losses = trainer.buffers.backward.losses.to_host_vec(stream)?;
    let loss = losses[..batch.token_count].iter().sum::<f32>() / batch.token_count as f32;
    let updates = trainer.buffers.optimizer_state.step;
    println!(
        "lidas_capture_replay={}",
        json!({"attempt":attempt.get(),"active_depth":depth,"window":input.metadata,
            "training_loss":loss,"training_loss_bits":loss.to_bits(),"nonfinite_tapes":bad_tapes,
            "gradient_finite":norm.is_finite(),"global_gradient_norm":norm,"optimizer_updates":updates})
    );
    assert_eq!(updates, 0);
    Ok(())
}
