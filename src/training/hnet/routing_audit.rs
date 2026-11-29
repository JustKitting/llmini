use std::{collections::BTreeMap, fs::File, io::Write, path::Path};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_MLP_ROUTE_TILE, GPT2_SEQ_LEN};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{
    OUTER_LAYERS,
    bytes::ByteBatch,
    hierarchy::RouterProbe,
    launch::{RATIO, open},
    snapshot::{OUTER_FILE, Snapshot},
};
use crate::{AppResult, reference_validation, training::runtime::Runtime};

#[derive(Default)]
struct Counts {
    positions: u64,
    boundaries: u64,
}

impl Counts {
    fn add(&mut self, boundary: bool) {
        self.positions += 1;
        self.boundaries += u64::from(boundary);
    }

    fn report(&self) -> serde_json::Value {
        json!({"positions":self.positions, "boundaries":self.boundaries,
            "boundary_rate": (self.positions != 0)
                .then(|| self.boundaries as f64 / self.positions as f64)})
    }
}

fn byte_class(byte: u8, previous: Option<u8>) -> &'static str {
    if byte.is_ascii_whitespace() {
        "ascii_whitespace"
    } else if byte.is_ascii_alphanumeric() {
        if previous.is_some_and(|prev| prev.is_ascii_alphanumeric()) {
            "ascii_alphanumeric_after_alphanumeric"
        } else {
            "ascii_alphanumeric_after_delimiter_or_prompt_start"
        }
    } else if byte.is_ascii_punctuation() {
        "ascii_punctuation"
    } else if byte.is_ascii() {
        "other_ascii"
    } else if byte & 0xc0 == 0x80 {
        "utf8_continuation"
    } else {
        "non_ascii_noncontinuation"
    }
}

#[derive(Default)]
struct RoutingAudit {
    all: Counts,
    scored: Counts,
    classes: BTreeMap<&'static str, Counts>,
}

impl RoutingAudit {
    fn record(&mut self, batch: &ByteBatch, mapping: &[u32], routed_chunks: u32) -> AppResult<()> {
        let stride = batch.stride as usize;
        if mapping.len() != batch.inputs.len() || mapping.len() != batch.lengths.len() * stride {
            return Err("H-Net route map does not match the byte batch".into());
        }
        let before = self.all.boundaries;
        let scored_before = self.scored.positions;
        for (sequence, &length) in batch.lengths.iter().enumerate() {
            let start = sequence * stride;
            let mut previous_chunk = None;
            let mut previous_byte = None;
            for index in start..start + length as usize {
                let chunk = mapping[index];
                if chunk == u32::MAX {
                    return Err("active H-Net position has no routed chunk".into());
                }
                let boundary = previous_chunk != Some(chunk);
                self.all.add(boundary);
                let current = u8::try_from(batch.inputs[index]).ok();
                if u8::try_from(batch.targets[index]).is_ok() {
                    self.scored.add(boundary);
                    let class =
                        current.map_or("sequence_start", |byte| byte_class(byte, previous_byte));
                    self.classes.entry(class).or_default().add(boundary);
                }
                previous_chunk = Some(chunk);
                previous_byte = current;
            }
        }
        if self.all.boundaries - before != u64::from(routed_chunks)
            || self.scored.positions - scored_before != u64::from(batch.raw_bytes)
        {
            return Err("H-Net route map counts disagree with the native batch".into());
        }
        Ok(())
    }
}

pub(in crate::training) fn inspect(run: &Path, holdout: &Path, output: Option<&Path>) -> AppResult {
    let mut documents = open(holdout)?;
    documents.require_document_layout()?;
    let outer = run.join(OUTER_FILE);
    let outer_sha256 = reference_validation::sha256(&outer)?;
    let runtime = Runtime::new()?;
    let snapshot = Snapshot::load(&runtime, &outer, OUTER_LAYERS)?;
    let context = snapshot.byte_context.unwrap_or(GPT2_SEQ_LEN as u32);
    let batch_size = GPT2_BATCH_SIZE as u32;
    let stride =
        (context as usize * reference_validation::STRIDE / reference_validation::CONTEXT) as u32;
    let weights = snapshot.weights();
    let mut probe = RouterProbe::new(
        &runtime,
        batch_size,
        context,
        weights.embedding.scale_k,
        snapshot.outer_rms_norm,
    )?;
    let mut audit = RoutingAudit::default();
    let mut raw_hash = Sha256::new();
    let mut raw = Vec::new();
    let mut batches = 0;
    while let Some(batch) =
        documents.next_holdout_batch(batch_size, context, stride, GPT2_MLP_ROUTE_TILE as u32)?
    {
        probe.with_plan(
            &runtime,
            &batch,
            weights.embedding,
            weights.hierarchy(),
            RATIO,
            |plan| audit.record(&batch, &plan.read_outer_chunk_map()?, plan.routed_chunks()),
        )?;
        raw.clear();
        raw.extend(batch.targets.iter().filter_map(|&id| u8::try_from(id).ok()));
        raw_hash.update(&raw);
        batches += 1;
    }
    if audit.scored.positions == 0 {
        return Err("H-Net routing report requires a nonempty byte holdout".into());
    }
    let text = serde_json::to_string_pretty(&json!({
        "outer_checkpoint": outer, "outer_checkpoint_sha256": outer_sha256,
        "holdout": holdout, "raw_target_sha256": format!("{:x}", raw_hash.finalize()),
        "context_bytes": context, "continuation_stride_bytes": stride, "batches": batches,
        "all_input_positions_including_context": audit.all.report(),
        "input_positions_predicting_scored_raw_targets": audit.scored.report(),
        "scored_input_classes": audit.classes.iter()
            .map(|(&class, counts)| (class, counts.report())).collect::<BTreeMap<_, _>>(),
    }))?;
    if let Some(output) = output {
        let mut file = File::create_new(output)?;
        writeln!(file, "{text}")?;
    }
    println!("{text}");
    Ok(())
}
