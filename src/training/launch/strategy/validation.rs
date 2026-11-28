use std::time::Instant;

use burn::train::{SupervisedTrainingEventProcessor, ValidLoader};

use super::super::super::Trainer;
use super::super::{
    CudaLearningComponents, data_loader::CudaValidationInput, metrics::CudaValidOutput,
};
use super::events::process_valid_step;
use crate::AppResult;

pub(super) fn process_validation(
    trainer: &mut Trainer,
    processor: &mut SupervisedTrainingEventProcessor<CudaLearningComponents>,
    validation: &CudaValidationInput,
    step: usize,
    completed_steps: usize,
    eval_repeats: usize,
    train_elapsed_s: f64,
) -> AppResult<CudaValidOutput> {
    let output = evaluate_validation(
        trainer,
        validation,
        completed_steps,
        eval_repeats,
        train_elapsed_s,
    )?;
    Ok(process_valid_step(processor, step, output))
}

pub(super) fn evaluate_validation(
    trainer: &mut Trainer,
    validation: &CudaValidationInput,
    completed_steps: usize,
    eval_repeats: usize,
    train_elapsed_s: f64,
) -> AppResult<CudaValidOutput> {
    let eval_start = Instant::now();
    trainer.materialize_evaluation_weights()?;
    let mut val_loss_sum = 0.0_f64;
    let mut val_loss_min = f32::INFINITY;
    let mut val_loss_max = f32::NEG_INFINITY;
    for _ in 0..eval_repeats {
        let loss = trainer.eval_loss_windows(&validation.tokens, validation.window_count)?;
        val_loss_sum += f64::from(loss);
        val_loss_min = val_loss_min.min(loss);
        val_loss_max = val_loss_max.max(loss);
    }
    let val_loss = (val_loss_sum / eval_repeats as f64) as f32;
    let val_loss_spread = val_loss_max - val_loss_min;
    let target_token_count = validation.window_count * gpt2_nvfp4::GPT2_SEQ_LEN;
    let val_bits_per_byte = f64::from(val_loss) * target_token_count as f64
        / validation.target_byte_count as f64
        / std::f64::consts::LN_2;
    Ok(CudaValidOutput {
        val_loss,
        val_loss_min,
        val_loss_max,
        val_loss_spread,
        val_bits_per_byte,
        train_elapsed_s,
        eval_elapsed_s: eval_start.elapsed().as_secs_f64(),
        window_count: validation.window_count,
        target_token_count,
        target_byte_count: validation.target_byte_count,
        completed_steps,
    })
}

pub(super) fn validation_input(
    dataloader_valid: ValidLoader<CudaLearningComponents>,
) -> AppResult<CudaValidationInput> {
    match dataloader_valid.iter().next() {
        Some(Ok(input)) => Ok(input),
        Some(Err(err)) => Err(format!("validation dataloader failed: {err}").into()),
        None => Err("validation dataloader produced no windows".into()),
    }
}
