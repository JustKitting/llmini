use super::super::{TokenBatch, training_endpoint};
use super::{
    answers::{encode_answer, load_checkpoint},
    input::Window,
};
use crate::{AppResult, reference_validation};
use burn::serde::Deserialize;
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_MLP_ROUTE_TILE, GPT2_SEQ_LEN};
use llama2_tokenizer::{TOKENIZER_NAME, TrainingTokenizer};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Choices {
    task: String,
    prompt: String,
    choices: Vec<String>,
    correct: usize,
}

struct Candidate {
    window: Window,
    characters: usize,
}

impl Choices {
    fn plan(&self, tokenizer: &TrainingTokenizer) -> AppResult<Vec<Candidate>> {
        if self.task.trim().is_empty()
            || self.choices.len() < 2
            || self.correct >= self.choices.len()
        {
            return Err("expected a task, at least two choices and a valid correct index".into());
        }
        let mut planned = Vec::<Candidate>::with_capacity(self.choices.len());
        for answer in &self.choices {
            if answer.trim().is_empty() {
                return Err("answer choice must be nonempty".into());
            }
            let (ids, lo) = encode_answer(tokenizer, &self.prompt, answer)?;
            let hi = ids.len() - 1;
            if hi > GPT2_SEQ_LEN {
                return Err("prompt and choice exceed the native context".into());
            }
            if let Some(first) = planned.first()
                && (lo != first.window.lo || ids[..=lo] != first.window.ids[..=lo])
            {
                return Err("answer choices must use the same tokenized prompt".into());
            }
            planned.push(Candidate {
                window: Window { ids, lo, hi },
                characters: answer.chars().count(),
            });
        }
        Ok(planned)
    }
}

fn pack_group(group: &[Candidate]) -> (Vec<u16>, usize) {
    let last_target = group.iter().map(|candidate| candidate.window.hi).max().unwrap();
    let seq_len = last_target.next_multiple_of(GPT2_MLP_ROUTE_TILE).min(GPT2_SEQ_LEN);
    let stride = seq_len + 1;
    let mut tokens = vec![0; group.len() * stride];
    for (candidate, row) in group.iter().zip(tokens.chunks_exact_mut(stride)) {
        let ids = &candidate.window.ids;
        row[..ids.len()].copy_from_slice(ids);
    }
    (tokens, seq_len)
}

#[derive(Default)]
struct Accuracy {
    examples: usize,
    correct: usize,
    ties: usize,
}

impl Accuracy {
    fn record(&mut self, predicted: Option<usize>, correct: usize) {
        self.examples += 1;
        self.correct += usize::from(predicted == Some(correct));
        self.ties += usize::from(predicted.is_none());
    }

    fn json(&self) -> Value {
        json!({
            "examples": self.examples,
            "correct": self.correct,
            "ties": self.ties,
            "accuracy": self.correct as f64 / self.examples as f64,
        })
    }
}

fn unique_minimum(scores: &[f64]) -> Option<usize> {
    let mut best = f64::INFINITY;
    let mut predicted = None;
    for (index, &score) in scores.iter().enumerate() {
        if score < best {
            best = score;
            predicted = Some(index);
        } else if score == best {
            predicted = None;
        }
    }
    predicted
}

pub(in crate::training) fn run(
    checkpoint: &Path,
    input: &Path,
    output: Option<&Path>,
    replay_record: Option<&Path>,
) -> AppResult {
    if !checkpoint.is_file() {
        return Err(format!("checkpoint does not exist: {}", checkpoint.display()).into());
    }
    let data = fs::read_to_string(input)?;
    let tokenizer = TrainingTokenizer::from_default_assets()?;
    let mut examples = Vec::new();
    let mut candidates = Vec::new();
    for (line_index, line) in data.lines().enumerate() {
        let at_line =
            |err: &dyn std::fmt::Display| format!("{}:{}: {err}", input.display(), line_index + 1);
        let item: Choices = serde_json::from_str(line).map_err(|err| at_line(&err))?;
        let planned = item.plan(&tokenizer).map_err(|err| at_line(&err))?;
        examples.push((item.task, item.correct, planned.len()));
        candidates.extend(planned);
    }
    if examples.is_empty() {
        return Err("the ranked choice file is empty".into());
    }
    println!(
        "ranked_choice_examples={} ranked_choice_candidates={}",
        examples.len(),
        candidates.len()
    );
    let checkpoint_sha = reference_validation::sha256(checkpoint)?;
    let started = Instant::now();
    let (mut trainer, verified_replay) = load_checkpoint(checkpoint, replay_record)?;
    let mut nll_per_char = Vec::with_capacity(candidates.len());
    let mut evaluated_positions = 0;
    for group in candidates.chunks(GPT2_BATCH_SIZE) {
        let (flat, seq_len) = pack_group(group);
        let batch = TokenBatch::from_flat_windows(&trainer.runtime.stream, &flat, group.len(), seq_len)?;
        let losses = trainer.eval_token_losses(&batch)?;
        evaluated_positions += batch.token_count;
        for (sequence, candidate) in group.iter().enumerate() {
            let base = sequence * seq_len;
            let (lo, hi) = (candidate.window.lo, candidate.window.hi);
            let nats = losses[base + lo..base + hi]
                .iter()
                .map(|&value| f64::from(value))
                .sum::<f64>();
            if !nats.is_finite() {
                return Err(format!("nonfinite loss in choice {}", nll_per_char.len() + 1).into());
            }
            nll_per_char.push(nats / candidate.characters as f64);
        }
    }
    let mut by_task = BTreeMap::<String, Accuracy>::new();
    let mut rows = Vec::with_capacity(examples.len());
    let mut remaining = nll_per_char.as_slice();
    for (line, (task, correct, count)) in examples.into_iter().enumerate() {
        let (scores, rest) = remaining.split_at(count);
        remaining = rest;
        let predicted = unique_minimum(scores);
        by_task
            .entry(task.clone())
            .or_default()
            .record(predicted, correct);
        rows.push(json!({
            "line": line + 1, "task": task, "correct_index": correct,
            "predicted_index": predicted, "choice_nats_per_character": scores,
        }));
    }
    let output = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| checkpoint.with_file_name("ranked_choice_validation.json"));
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let result = json!({
        "status": "completed",
        "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_sha,
        "training":training_endpoint::for_checkpoint(checkpoint, &checkpoint_sha),
        "choice_file": input, "choice_file_sha256": format!("{:x}", Sha256::digest(data.as_bytes())),
        "tokenizer": TOKENIZER_NAME, "context_tokens": GPT2_SEQ_LEN,
        "scoring": "ascending conditional NLL per Unicode character; exact ties counted as incorrect",
        "optimizer_updates": trainer.buffers.optimizer_state.step,
        "evaluated_positions": evaluated_positions,
        "elapsed_s": started.elapsed().as_secs_f64(),
        "tasks": by_task.into_iter().map(|(task, scores)| (task, scores.json())).collect::<BTreeMap<_, _>>(),
        "examples": rows,
        "verified_replay_provenance": verified_replay,
    });
    fs::write(&output, serde_json::to_string_pretty(&result)? + "\n")?;
    println!("ranked_choice_eval_result={}", output.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_only_continuations_with_an_identical_prompt() -> AppResult<()> {
        let tokenizer = TrainingTokenizer::from_default_assets()?;
        let mut item = Choices {
            task: "test".into(),
            prompt: "Complete the label.\nAnswer:\n".into(),
            choices: vec!["café".into(), "trellis".into()],
            correct: 1,
        };
        let candidates = item.plan(&tokenizer)?;
        let first = &candidates[0].window;
        let second = &candidates[1].window;
        assert_eq!(first.ids[..=first.lo], second.ids[..=second.lo]);
        assert_eq!(candidates[0].characters, 4);
        assert!(first.hi > first.lo && second.hi > second.lo);
        let (tokens, seq_len) = pack_group(&candidates);
        assert_eq!(seq_len, GPT2_MLP_ROUTE_TILE.min(GPT2_SEQ_LEN));
        let stride = seq_len + 1;
        assert_eq!(tokens.len(), 2 * stride);
        for (window, row) in [first, second].into_iter().zip(tokens.chunks_exact(stride)) {
            assert_eq!(window.ids.len(), window.hi + 1);
            assert_eq!(&row[..=window.hi], &window.ids);
            assert!(row[window.hi + 1..].iter().all(|&token| token == 0));
        }
        item.correct = 2;
        assert!(item.plan(&tokenizer).is_err());
        item.correct = 1;
        item.prompt = "token ".repeat(GPT2_SEQ_LEN + 1);
        assert!(item.plan(&tokenizer).is_err());
        Ok(())
    }

    #[test]
    fn ties_do_not_credit_the_first_choice() {
        let mut tally = Accuracy::default();
        tally.record(unique_minimum(&[1.0, 1.0, 2.0]), 0);
        tally.record(unique_minimum(&[2.0, 1.0, 1.0, 0.1]), 3);
        let result = tally.json();
        assert_eq!(result["ties"], 1);
        assert_eq!(result["accuracy"], 0.5);
    }
}
