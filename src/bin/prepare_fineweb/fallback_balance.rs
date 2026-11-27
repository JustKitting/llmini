use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};
use llama2_tokenizer::TOKENIZER_NAME;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{AppResult, Manifest, ROW_BYTES, TOKEN_BYTES, contiguous_training_shards};

const GROUP_BATCHES: usize = 512;
const INPUT_BYTES: usize = GPT2_SEQ_LEN * TOKEN_BYTES;
const LIMIT: usize = GPT2_SEQ_LEN;

fn byte_fallback_count(row: &[u8]) -> usize {
    // Mistral v0.1 stores the 256 byte fallback pieces consecutively.
    row[..INPUT_BYTES]
        .chunks_exact(TOKEN_BYTES)
        .filter(|bytes| (3..=258).contains(&u16::from_ne_bytes([bytes[0], bytes[1]])))
        .count()
}

fn balance_batch(
    batch: usize,
    chunk: std::ops::Range<usize>,
    first_attempt: usize,
    permutation: &mut [usize],
    row_counts: &[usize],
    batch_counts: &mut [usize],
    swaps: &mut Vec<Value>,
) -> AppResult {
    while batch_counts[batch] > LIMIT {
        let source_position = (batch * GPT2_BATCH_SIZE..(batch + 1) * GPT2_BATCH_SIZE)
            .max_by_key(|&position| row_counts[permutation[position]])
            .unwrap();
        let source_count = row_counts[permutation[source_position]];
        // Find the closest batch in this group that can receive the row.
        let donor = (1..chunk.len()).find_map(|distance| {
            [batch.checked_sub(distance), batch.checked_add(distance)]
                .into_iter()
                .flatten()
                .filter(|candidate| chunk.contains(candidate))
                .find_map(|candidate| {
                    let donor_position = (candidate * GPT2_BATCH_SIZE
                        ..(candidate + 1) * GPT2_BATCH_SIZE)
                        .min_by_key(|&position| row_counts[permutation[position]])
                        .unwrap();
                    let donor_count = row_counts[permutation[donor_position]];
                    if donor_count >= source_count {
                        return None;
                    }
                    let moved = source_count - donor_count;
                    (batch_counts[candidate] + moved <= LIMIT).then_some((
                        candidate,
                        donor_position,
                        donor_count,
                        moved,
                    ))
                })
        });
        let (donor, donor_position, donor_count, moved) = donor.ok_or_else(|| {
            format!(
                "no local balancing swap for attempt {}",
                first_attempt + batch
            )
        })?;
        permutation.swap(source_position, donor_position);
        batch_counts[batch] -= moved;
        batch_counts[donor] += moved;
        swaps.push(json!({
            "from_attempt": first_attempt + batch,
            "from_lane": source_position % GPT2_BATCH_SIZE,
            "donor_attempt": first_attempt + donor,
            "donor_lane": donor_position % GPT2_BATCH_SIZE,
            "from_row_byte_tokens": source_count,
            "donor_row_byte_tokens": donor_count,
            "from_batch_after": batch_counts[batch],
            "donor_batch_after": batch_counts[donor],
        }));
    }
    Ok(())
}

pub(crate) fn prepare(source: &Path, steps: usize, output: &Path) -> AppResult {
    if TOKENIZER_NAME != "mistral_v01" {
        return Err("this balance policy requires the Mistral v0.1 training tokenizer".into());
    }
    let shards = contiguous_training_shards(source)?;
    if shards.iter().map(|shard| shard.batches).sum::<usize>() < steps {
        return Err("not enough complete training batches for the requested prefix".into());
    }
    fs::create_dir(output)?;
    let mut packed_paths = Vec::new();
    let mut packed_hashes = BTreeMap::new();
    let mut source_hash = Sha256::new();
    let mut candidate_hash = Sha256::new();
    let mut shard_reports = Vec::new();
    let mut swaps = Vec::new();
    let mut changed_batches = Vec::new();
    let mut original_peak = 0;
    let mut packed_peak = 0;
    let mut moved_rows = 0;
    let mut byte_tokens = 0;
    let mut completed = 0;
    for (index, shard) in shards.iter().enumerate() {
        let batches = shard.batches.min(steps - completed);
        if batches == 0 {
            break;
        }
        let rows = batches * GPT2_BATCH_SIZE;
        let mut bytes = vec![0_u8; rows * INPUT_BYTES + TOKEN_BYTES];
        BufReader::new(File::open(&shard.path)?).read_exact(&mut bytes)?;
        let row =
            |position: usize| &bytes[position * INPUT_BYTES..position * INPUT_BYTES + ROW_BYTES];
        let row_counts: Vec<_> = (0..rows)
            .map(|position| {
                let window = row(position);
                source_hash.update(window);
                byte_fallback_count(window)
            })
            .collect();
        let original_counts: Vec<usize> = row_counts
            .chunks_exact(GPT2_BATCH_SIZE)
            .map(|group| group.iter().sum())
            .collect();
        let mut batch_counts = original_counts.clone();
        let mut permutation: Vec<_> = (0..rows).collect();
        for start in (0..batches).step_by(GROUP_BATCHES) {
            let chunk = start..(start + GROUP_BATCHES).min(batches);
            for batch in chunk.clone() {
                balance_batch(
                    batch,
                    chunk.clone(),
                    completed + 1,
                    &mut permutation,
                    &row_counts,
                    &mut batch_counts,
                    &mut swaps,
                )?;
            }
        }
        original_peak = original_peak.max(*original_counts.iter().max().unwrap());
        packed_peak = packed_peak.max(*batch_counts.iter().max().unwrap());
        byte_tokens += original_counts.iter().sum::<usize>();
        let name = PathBuf::from(format!("part-{index:04}.windows.bin"));
        let path = output.join(&name);
        let mut file = BufWriter::with_capacity(1024 * 1024, File::create_new(&path)?);
        let mut digest = Sha256::new();
        for (batch, group) in permutation.chunks_exact(GPT2_BATCH_SIZE).enumerate() {
            let mut changed_lanes = 0;
            for (lane, &from) in group.iter().enumerate() {
                changed_lanes += usize::from(from != batch * GPT2_BATCH_SIZE + lane);
                let window = row(from);
                file.write_all(window)?;
                digest.update(window);
                candidate_hash.update(window);
            }
            if changed_lanes != 0 {
                moved_rows += changed_lanes;
                changed_batches.push(json!({
                    "attempt": completed + batch + 1,
                    "moved_rows": changed_lanes,
                    "before_byte_tokens": original_counts[batch],
                    "after_byte_tokens": batch_counts[batch],
                }));
            }
        }
        file.flush()?;
        packed_hashes.insert(name.clone(), format!("{:x}", digest.finalize()));
        packed_paths.push(name);
        shard_reports.push(json!({"source":shard.path,"packed":path,"batches":batches}));
        completed += batches;
    }
    let report = json!({
        "source_manifest":source,
        "attempts":completed,
        "batch_size":GPT2_BATCH_SIZE,
        "sequence_length":GPT2_SEQ_LEN,
        "input_tokens":completed * GPT2_BATCH_SIZE * GPT2_SEQ_LEN,
        "batch_group_size":GROUP_BATCHES,
        "batch_byte_fallback_limit":LIMIT,
        "total_byte_fallback_tokens":byte_tokens,
        "original_peak_batch_byte_fallback":original_peak,
        "repacked_peak_batch_byte_fallback":packed_peak,
        "moved_rows":moved_rows,
        "changed_batches":changed_batches,
        "swaps":swaps,
        "source_windows_sha256":format!("{:x}",source_hash.finalize()),
        "candidate_windows_sha256":format!("{:x}",candidate_hash.finalize()),
        "shards":shard_reports,
    });
    let mut evidence = BufWriter::new(File::create_new(output.join("balance.json"))?);
    serde_json::to_writer_pretty(&mut evidence, &report)?;
    evidence.write_all(b"\n")?;
    evidence.flush()?;
    let mut training = BufWriter::new(File::create_new(output.join("training.json"))?);
    serde_json::to_writer_pretty(
        &mut training,
        &Manifest {
            tokenizer: TOKENIZER_NAME.to_owned(),
            shards: packed_paths,
            interleaved_shard_sha256: packed_hashes,
        },
    )?;
    training.write_all(b"\n")?;
    training.flush()?;
    Ok(())
}
