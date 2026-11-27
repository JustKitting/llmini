use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{AppResult, Manifest, Pool, ROW_BYTES, RowOrigin, Shard, TOKEN_BYTES, parent};

const REPETITION_THRESHOLD: usize = 64;
const WINDOWS: &str = "fineweb-repetition.windows.bin";

fn max_trigram_count(row: &[u8; ROW_BYTES], counts: &mut HashMap<u64, usize>) -> usize {
    counts.clear();
    let mut key = 0;
    let mut largest = 0;
    for (position, bytes) in row[..GPT2_SEQ_LEN * TOKEN_BYTES]
        .chunks_exact(TOKEN_BYTES)
        .enumerate()
    {
        let token = u16::from_ne_bytes([bytes[0], bytes[1]]);
        key = (key << 16 | u64::from(token)) & 0x0000_ffff_ffff_ffff;
        if position >= 2 {
            let count = counts.entry(key).or_default();
            *count += 1;
            largest = largest.max(*count);
        }
    }
    largest
}

fn origin_json(origin: RowOrigin<'_>) -> serde_json::Value {
    json!({"shard":origin.shard,"token_offset":origin.token_offset})
}

pub(crate) fn prepare(source: &Path, output: &Path, steps: usize) -> AppResult {
    let root = parent(source).canonicalize()?;
    let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(source)?))?;
    if manifest.tokenizer != llama2_tokenizer::TOKENIZER_NAME {
        return Err(format!(
            "manifest uses tokenizer {}, expected {}",
            manifest.tokenizer,
            llama2_tokenizer::TOKENIZER_NAME,
        )
        .into());
    }
    let mut unique = HashSet::new();
    let shards = manifest
        .shards
        .iter()
        .map(|path| {
            let path = root.join(path);
            if !unique.insert(path.canonicalize()?) {
                return Err(
                    format!("training shard appears more than once: {}", path.display()).into(),
                );
            }
            Shard::read_layout(path)
        })
        .collect::<AppResult<Vec<_>>>()?;
    let rows = steps
        .checked_mul(GPT2_BATCH_SIZE)
        .ok_or("training prefix overflows")?;
    let tokens = rows
        .checked_mul(GPT2_SEQ_LEN)
        .ok_or("training token count overflows")?;
    // A contiguous shard shares one token across rows. Leave the next row
    // unused so donors cannot overlap even the prefix's final target.
    let donor_start = rows.checked_add(1).ok_or("donor row offset overflows")?;
    let mut original = Pool::new(shards.iter().collect());
    let mut donors = Pool::starting_at(shards.iter().collect(), donor_start)?;
    fs::create_dir(output)?;
    let mut windows =
        BufWriter::with_capacity(1024 * 1024, File::create_new(output.join(WINDOWS))?);
    let mut changes = BufWriter::new(File::create_new(output.join("replacements.jsonl"))?);
    let mut candidate_hash = Sha256::new();
    let mut original_hash = Sha256::new();
    let mut counts = HashMap::with_capacity(GPT2_SEQ_LEN);
    let mut row = [0; ROW_BYTES];
    let mut replacements = 0;
    let mut affected_batches = 0;
    let mut donors_rejected = 0;
    for attempt in 1..=steps {
        let mut changed = false;
        for lane in 0..GPT2_BATCH_SIZE {
            let source = original.read_row(&mut row)?;
            original_hash.update(row);
            let peak = max_trigram_count(&row, &mut counts);
            if peak >= REPETITION_THRESHOLD {
                let (donor, donor_peak) = loop {
                    let donor = donors.read_row(&mut row)?;
                    let donor_peak = max_trigram_count(&row, &mut counts);
                    if donor_peak < REPETITION_THRESHOLD {
                        break (donor, donor_peak);
                    }
                    donors_rejected += 1;
                };
                serde_json::to_writer(
                    &mut changes,
                    &json!({
                        "attempt": attempt, "lane": lane,
                        "source": origin_json(source), "source_max_trigram": peak,
                        "donor": origin_json(donor), "donor_max_trigram": donor_peak,
                    }),
                )?;
                changes.write_all(b"\n")?;
                replacements += 1;
                changed = true;
            }
            windows.write_all(&row)?;
            candidate_hash.update(row);
        }
        affected_batches += usize::from(changed);
    }
    windows.flush()?;
    changes.flush()?;
    let mut training = BufWriter::new(File::create_new(output.join("training.json"))?);
    serde_json::to_writer_pretty(
        &mut training,
        &Manifest {
            tokenizer: manifest.tokenizer,
            shards: vec![PathBuf::from(WINDOWS)],
            interleaved_shard_sha256: Default::default(),
        },
    )?;
    training.write_all(b"\n")?;
    training.flush()?;

    let report = json!({
        "source_manifest": source, "steps": steps, "batch_size": GPT2_BATCH_SIZE,
        "sequence_length": GPT2_SEQ_LEN, "input_tokens": tokens,
        "rows": rows, "replaced_rows": replacements, "affected_batches": affected_batches,
        "donor_start_row": donor_start, "donor_rows_rejected": donors_rejected,
        "minimum_repeated_trigram_count": REPETITION_THRESHOLD,
        "source_windows_sha256": format!("{:x}", original_hash.finalize()),
        "candidate_windows_sha256": format!("{:x}", candidate_hash.finalize()),
    });
    let mut summary = BufWriter::new(File::create_new(output.join("repetition.json"))?);
    serde_json::to_writer_pretty(&mut summary, &report)?;
    summary.write_all(b"\n")?;
    summary.flush()?;
    println!("{report}");
    Ok(())
}
