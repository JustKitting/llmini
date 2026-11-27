use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};
use llama2_tokenizer::{BOS_TOKEN, EOS_TOKEN, TOKENIZER_NAME, TrainingTokenizer};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{AppResult, Pool, ROW_BYTES, TOKEN_BYTES, contiguous_training_shards};
use crate::reference_validation;

#[path = "../../training/reference_eval/input.rs"]
mod holdout;
#[path = "engram_row_traffic.rs"]
mod row_traffic;

const PAD_HISTORY: u64 =
    (EOS_TOKEN as u64) | ((EOS_TOKEN as u64) << 16) | ((EOS_TOKEN as u64) << 32);
const MASKS: [u64; 3] = [0xffff_ffff, 0xffff_ffff_ffff, u64::MAX];
const MILESTONES: [usize; 4] = [128, 1000, 5000, 10000];

#[derive(Default)]
struct Counts {
    holdout: u32,
    training: u32,
    first_attempt: usize,
}

fn keys<'a>(
    tokens: impl Iterator<Item = u16> + 'a,
    map: &'a [u16],
) -> impl Iterator<Item = u64> + 'a {
    tokens.scan(PAD_HISTORY, move |history, token| {
        let boundary = u32::from(token) == BOS_TOKEN || u32::from(token) == EOS_TOKEN;
        let prefix = if boundary { PAD_HISTORY } else { *history };
        let key = (prefix << 16) | u64::from(map[usize::from(token)]);
        *history = if boundary { PAD_HISTORY } else { key };
        Some(key)
    })
}

pub(crate) fn audit(
    source: &Path,
    documents: &Path,
    steps: usize,
    table_geometry: Option<&Path>,
    output: &Path,
) -> AppResult {
    let geometry = table_geometry.map(row_traffic::load).transpose()?;
    let shards = contiguous_training_shards(source)?;
    let rows = steps
        .checked_mul(GPT2_BATCH_SIZE)
        .ok_or("training row count overflow")?;
    let input_tokens = rows
        .checked_mul(GPT2_SEQ_LEN)
        .ok_or("training token count overflow")?;
    let mut physical_keys = if geometry.is_some() {
        let mut keys = Vec::new();
        keys.try_reserve_exact(input_tokens)?;
        Some(keys)
    } else {
        None
    };
    let map = TrainingTokenizer::from_default_assets()?
        .memory_id_map()?
        .into_iter()
        .map(u16::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let mut map_sha = Sha256::new();
    for &id in &map {
        map_sha.update(u32::from(id).to_le_bytes());
    }

    let mut tables = std::array::from_fn::<_, 3, _>(|_| HashMap::<u64, Counts>::new());
    let mut targets = 0;
    for window in holdout::load(documents)? {
        let tokens = window.ids[..window.hi].iter().copied();
        for key in keys(tokens, &map).skip(window.lo) {
            for (t, mask) in tables.iter_mut().zip(MASKS) {
                t.entry(key & mask).or_default().holdout += 1;
            }
            targets += 1;
        }
    }
    if targets != reference_validation::TARGETS {
        return Err("Engram exposure does not cover the expected holdout targets".into());
    }
    let mut pool = Pool::new(shards.iter().collect());
    let mut row = [0_u8; ROW_BYTES];
    let mut all_windows = Sha256::new();
    for index in 0..rows {
        pool.read_row(&mut row)?;
        all_windows.update(row);
        let attempt = index / GPT2_BATCH_SIZE + 1;
        let tokens = row[..GPT2_SEQ_LEN * TOKEN_BYTES]
            .chunks_exact(TOKEN_BYTES)
            .map(|b| u16::from_ne_bytes([b[0], b[1]]));
        for key in keys(tokens, &map) {
            if let Some(keys) = &mut physical_keys {
                keys.push(key.swap_bytes());
            }
            for (t, mask) in tables.iter_mut().zip(MASKS) {
                if let Some(entry) = t.get_mut(&(key & mask)) {
                    if entry.training == 0 {
                        entry.first_attempt = attempt;
                    }
                    entry.training += 1;
                }
            }
        }
    }

    let orders: Vec<_> = tables
        .iter()
        .enumerate()
        .map(|(i, table)| {
            let mut targets_by_first_step = [0_u64; MILESTONES.len()];
            let mut histogram = [0_u64; 5];
            let mut covered_keys = 0;
            for entry in table.values() {
                let count = u64::from(entry.holdout);
                let bucket = match entry.training {
                    0 => 0,
                    1 => 1,
                    2..=3 => 2,
                    4..=15 => 3,
                    _ => 4,
                };
                histogram[bucket] += count;
                if entry.training != 0 {
                    covered_keys += 1;
                    for (end, total) in MILESTONES.into_iter().zip(&mut targets_by_first_step) {
                        if end <= steps && entry.first_attempt <= end {
                            *total += count;
                        }
                    }
                }
            }
            let exposure: Vec<_> = MILESTONES
                .into_iter()
                .zip(targets_by_first_step)
                .filter(|(end, _)| *end <= steps)
                .map(|(end, seen)| json!({"attempt":end,"holdout_targets_already_seen":seen}))
                .collect();
            json!({
                "order": i + 2,
                "holdout_distinct_keys": table.len(),
                "holdout_distinct_keys_seen_in_training": covered_keys,
                "holdout_targets_by_train_occurrence_count": {
                    "0":histogram[0], "1":histogram[1], "2..3":histogram[2],
                    "4..15":histogram[3], "16+":histogram[4],
                },
                "holdout_targets_seen_fraction": 1.0 - histogram[0] as f64 / targets as f64,
                "prefix_exposure": exposure,
            })
        })
        .collect();
    let mut report = json!({
        "source_manifest": source,
        "source_windows_sha256": format!("{:x}", all_windows.finalize()),
        "training_attempts": steps,
        "training_input_positions": input_tokens,
        "tokenizer": TOKENIZER_NAME,
        "engram_memory_id_map_u32_le_sha256": format!("{:x}", map_sha.finalize()),
        "holdout_document_file": documents,
        "holdout_document_file_sha256": reference_validation::DATA_SHA,
        "holdout_targets": targets,
        "boundary_policy": "Native row start and BOS/EOS reset, exact compressed tuples before table hashing.",
        "orders": orders,
    });
    if let (Some(geometry), Some(mut keys)) = (geometry, physical_keys) {
        // Byte-swapped keys keep each short suffix contiguous in one sort.
        keys.sort_unstable();
        report["table_geometry_sha256"] = json!(geometry.sha256);
        report["physical_row_traffic"] = row_traffic::audit(&geometry, &keys, &tables)?;
    }
    let mut file = BufWriter::new(File::create_new(output)?);
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}
