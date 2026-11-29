use super::{advance_base_backward_rng, window};
use crate::{AppResult, training::Trainer};
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_N_EMBD, GPT2_SEQ_LEN};
use serde_json::json;
use std::{env, num::NonZeroU32, path::Path};

#[test]
#[ignore = "replay captured Adaptive ReLU2 attempt 8377 on native CUDA without updates"]
fn native_replay_kda_decay_tape_overflow_8377() -> AppResult {
    let checkpoint = env::var("NVFP4_KDA_FAILURE_CHECKPOINT")?;
    let shard = env::var("NVFP4_KDA_FAILURE_SHARD")?;
    let expected_overflow = match env::var("NVFP4_KDA_EXPECT_TAPE_OVERFLOW")?.as_str() {
        "1" => true,
        "0" => false,
        _ => return Err("expected NVFP4_KDA_EXPECT_TAPE_OVERFLOW to be 0 or 1".into()),
    };
    let input = window::load(Path::new(&shard), 12_304_384, GPT2_BATCH_SIZE, GPT2_SEQ_LEN)?;
    let mut trainer = Trainer::from_checkpoint(0x47505432, Path::new(&checkpoint))?;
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
    let decay_begin = 3 * GPT2_N_EMBD;
    let decay_end = 4 * GPT2_N_EMBD;
    let raw_tape = saved.blocks[5].qkv.to_host_vec(stream)?;
    let stride = raw_tape.len() / batch.token_count;
    assert_eq!(stride, 8320);
    let mut nonfinite = 0;
    let mut first_bad = None;
    for (row, values) in raw_tape.chunks_exact(stride).enumerate() {
        for (i, &bits) in values[decay_begin..decay_end].iter().enumerate() {
            if bits & 0x7c00 == 0x7c00 {
                nonfinite += 1;
                first_bad.get_or_insert((row, decay_begin + i, bits));
            }
        }
    }
    let witness_bits = raw_tape[484 * stride + 7116];
    drop(raw_tape);

    advance_base_backward_rng(&mut trainer.rng, NonZeroU32::new(8377).unwrap());
    trainer.enqueue_numeric_probe_backward(&batch)?;
    let stream = trainer.runtime.stream.as_ref();
    crate::training::optimizer_apply::add_embedding_lookup_grad(
        stream,
        &trainer.runtime.optimizer,
        &batch,
        &mut trainer.buffers.backward,
        &trainer.buffers.next_latent_grads,
    )?;
    let norm = trainer
        .buffers
        .grad_clip
        .clip(stream, &trainer.runtime.optimizer)?
        .norm;
    let losses = trainer.buffers.backward.losses.to_host_vec(stream)?;
    let loss = losses[..batch.token_count].iter().sum::<f32>() / batch.token_count as f32;
    let updates = trainer.buffers.optimizer_state.step;
    println!(
        "kda_decay_replay={}",
        json!({"attempt":8377,"block":5,"window":input.metadata,"raw_decay_tape_nonfinite":nonfinite,
            "first_bad":first_bad,"witness_row":484,"witness_channel":7116,"witness_bits":witness_bits,
            "global_gradient_finite":norm.is_finite(),"global_gradient_norm":norm,
            "training_loss":loss,"training_loss_bits":loss.to_bits(),"optimizer_updates":updates})
    );
    assert_eq!(updates, 0);
    assert!(loss.is_finite());
    if expected_overflow {
        assert!(nonfinite > 0 && witness_bits & 0x7fff == 0x7c00);
        assert!(!norm.is_finite());
    } else {
        assert_eq!(nonfinite, 0);
        assert_eq!(witness_bits & 0x7fff, 0x7bff);
        assert!(norm.is_finite() && norm > 0.0);
    }
    Ok(())
}
