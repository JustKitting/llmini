use std::{collections::BTreeMap, ops::Range, time::Instant};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_MLP_ROUTE_TILE};
use rust_kernels_cuda::hnet_byte_head::BYTE_BOS;
use serde_json::{Value, json};

use super::{
    Trainer, bytes::ByteBatch, hierarchy::HierarchyScratch, launch::RATIO, parameters::OUTER_WIDTH,
    snapshot::Snapshot,
};
use crate::{AppResult, reference_validation, training::reference_eval::answers::Answer};

struct Window<'a> {
    task: &'a str,
    text: &'a [u8],
    input_start: usize,
    scored_start: usize,
    end: usize,
}

impl Window<'_> {
    fn scored_columns(&self) -> Range<usize> {
        self.scored_start - self.input_start..self.end - self.input_start
    }

    fn write(&self, batch: &mut ByteBatch, row: usize) {
        let base = row * batch.stride as usize;
        for (column, position) in (self.input_start..self.end).enumerate() {
            batch.inputs[base + column] = if position == 0 {
                BYTE_BOS
            } else {
                u32::from(self.text[position - 1])
            };
        }
        let scored = self.scored_columns();
        for (column, &byte) in scored.clone().zip(&self.text[self.scored_start..self.end]) {
            batch.targets[base + column] = u32::from(byte);
        }
        batch.lengths[row] = (self.end - self.input_start) as u32;
        batch.scored_targets += scored.len() as u32;
        batch.raw_bytes += scored.len() as u32;
    }
}

fn windows<'a>(
    task: &'a str,
    text: &'a [u8],
    prompt_len: usize,
    context: usize,
    stride: usize,
) -> impl Iterator<Item = Window<'a>> {
    (prompt_len..text.len())
        .step_by(stride)
        .map(move |scored_start| {
            let end = scored_start.saturating_add(stride).min(text.len());
            Window {
                task,
                text,
                input_start: end.saturating_sub(context),
                scored_start,
                end,
            }
        })
}

#[derive(Default)]
struct Score {
    examples: usize,
    bytes: usize,
    nats: f64,
}

impl Score {
    fn bpb(&self) -> f64 {
        self.nats / (self.bytes as f64 * std::f64::consts::LN_2)
    }

    fn report(&self) -> Value {
        json!({
            "examples": self.examples, "answer_bytes": self.bytes, "target_bytes": self.bytes,
            "mean_byte_ce": self.nats / self.bytes as f64, "bits_per_byte": self.bpb(),
        })
    }
}

pub(super) fn score(
    trainer: &mut Trainer,
    snapshot: &Snapshot,
    records: &[Answer],
    context: u32,
) -> AppResult<Value> {
    let stride = context as usize * reference_validation::STRIDE / reference_validation::CONTEXT;
    if stride == 0 {
        return Err("H-Net checkpoint context is too short for answer evaluation".into());
    }
    let texts: Vec<_> = records
        .iter()
        .map(|item| [&item.prompt[..], &item.answer[..]].concat())
        .collect();
    let mut tasks = BTreeMap::<&str, Score>::new();
    let mut spans = Vec::new();
    for (item, text) in records.iter().zip(&texts) {
        tasks.entry(&item.task).or_default().examples += 1;
        spans.extend(windows(
            &item.task,
            text.as_bytes(),
            item.prompt.len(),
            context as usize,
            stride,
        ));
    }
    let launch_stride = spans
        .iter()
        .map(|w| w.end - w.input_start)
        .max()
        .ok_or("the answer set contains no byte targets")?
        .next_multiple_of(GPT2_MLP_ROUTE_TILE);
    let mut scratch = HierarchyScratch::new(
        &trainer.runtime,
        GPT2_BATCH_SIZE as u32,
        u32::try_from(launch_stride)?,
        OUTER_WIDTH as u32,
        snapshot.outer_rms_norm,
    )?;
    let weights = snapshot.weights();
    let start = Instant::now();
    for group in spans.chunks(GPT2_BATCH_SIZE) {
        let mut batch = ByteBatch::empty(GPT2_BATCH_SIZE as u32, launch_stride as u32)?;
        for (row, window) in group.iter().enumerate() {
            window.write(&mut batch, row);
        }
        let scores = trainer.score_hnet_bytes(
            &mut scratch,
            &batch,
            weights.embedding,
            weights.hierarchy(),
            RATIO,
        )?;
        for (row, window) in group.iter().enumerate() {
            let base = row * launch_stride;
            let columns = window.scored_columns();
            let loss = &scores.losses[base + columns.start..base + columns.end];
            if loss.iter().any(|v| !v.is_finite()) {
                return Err(format!("nonfinite H-Net answer loss in task {}", window.task).into());
            }
            let task = tasks
                .get_mut(window.task)
                .expect("answer task was registered");
            task.bytes += loss.len();
            task.nats += loss.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
    }
    let total = tasks.values().fold(Score::default(), |mut total, task| {
        total.examples += task.examples;
        total.bytes += task.bytes;
        total.nats += task.nats;
        total
    });
    if total.bytes != records.iter().map(|item| item.answer.len()).sum::<usize>() {
        return Err("H-Net answer target count differs from the supplied answer bytes".into());
    }
    Ok(json!({
        "teacher_forced": true, "optimizer_updates": trainer.buffers.optimizer_state.step,
        "context_bytes": context, "stride_bytes": stride, "padded_launch_context_bytes": launch_stride,
        "elapsed_s": start.elapsed().as_secs_f64(), "total": total.report(),
        "mean_task_bits_per_byte": tasks.values().map(Score::bpb).sum::<f64>() / tasks.len() as f64,
        "tasks": tasks.iter().map(|(&name, score)| (name, score.report())).collect::<BTreeMap<_, _>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rust_kernels_cuda::hnet_byte_head::BYTE_PADDING_TARGET;

    #[test]
    fn answer_windows_keep_causal_prefix_and_score_every_utf8_byte_once() -> AppResult<()> {
        let prompt = "Question:\n";
        let answer = "é→🙂漢字";
        let text = format!("{prompt}{answer}");
        let mut scored = Vec::new();
        for window in windows("test", text.as_bytes(), prompt.len(), 8, 3) {
            let mut batch = ByteBatch::empty(2, 8)?;
            window.write(&mut batch, 0);
            let count = batch.scored_targets as usize;
            let expected_inputs = &text.as_bytes()[window.input_start - 1..window.end - 1];
            assert!(
                batch.inputs[..batch.lengths[0] as usize]
                    .iter()
                    .copied()
                    .eq(expected_inputs.iter().copied().map(u32::from))
            );
            assert!(
                batch.targets[..window.scored_columns().start]
                    .iter()
                    .all(|&byte| byte == BYTE_PADDING_TARGET)
            );
            assert!(
                batch.targets[8..]
                    .iter()
                    .all(|&byte| byte == BYTE_PADDING_TARGET)
            );
            assert_eq!(batch.lengths[1], 0);
            assert_eq!(count, window.scored_columns().len());
            scored.extend(
                batch.targets[window.scored_columns()]
                    .iter()
                    .map(|&byte| u8::try_from(byte).unwrap()),
            );
        }
        assert_eq!(scored, answer.as_bytes());
        let short = windows("test", b"ab", 1, 8, 3).next().unwrap();
        let mut batch = ByteBatch::empty(1, 8)?;
        short.write(&mut batch, 0);
        assert_eq!(batch.inputs[..2], [BYTE_BOS, u32::from(b'a')]);
        assert_eq!(batch.targets[..2], [BYTE_PADDING_TARGET, u32::from(b'b')]);
        Ok(())
    }
}
