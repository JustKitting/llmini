use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};
use llama2_tokenizer::{BOS_TOKEN, EOS_TOKEN, TOKENIZER_NAME};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::{AppResult, Manifest, Pool, ROW_BYTES, Shard, TOKEN_BYTES, parent};

const PASSAGE_TOKENS: usize = 64;
const PASSAGE_BYTES: usize = PASSAGE_TOKENS * TOKEN_BYTES;
const ROLLING_BASE: u64 = 0x9e3779b185ebca87;
const ANCHOR_BITS: u32 = 6;

#[derive(Default)]
struct Counts {
    documents: usize,
    tokens: usize,
    duplicate_documents: usize,
    duplicate_tokens: usize,
}

#[derive(Default)]
struct Passages {
    first_document: HashMap<[u8; 32], usize>,
    sampled: usize,
    repeated: usize,
    covered_tokens: usize,
}

impl Passages {
    fn observe(&mut self, document: usize, content: &[u8]) {
        if content.len() < PASSAGE_BYTES {
            return;
        }
        let outgoing_factor = ROLLING_BASE.wrapping_pow((PASSAGE_TOKENS - 1) as u32);
        let token = |bytes: &[u8]| u64::from(u16::from_ne_bytes([bytes[0], bytes[1]]));
        let mut rolling = content[..PASSAGE_BYTES]
            .chunks_exact(TOKEN_BYTES)
            .fold(0_u64, |hash, bytes| {
                hash.wrapping_mul(ROLLING_BASE).wrapping_add(token(bytes))
            });
        let mut covered_until = 0;
        for (start, passage) in content
            .windows(PASSAGE_BYTES)
            .step_by(TOKEN_BYTES)
            .enumerate()
        {
            if start > 0 {
                let outgoing = token(&content[(start - 1) * TOKEN_BYTES..]);
                let incoming = token(&passage[PASSAGE_BYTES - TOKEN_BYTES..]);
                rolling = rolling
                    .wrapping_sub(outgoing.wrapping_mul(outgoing_factor))
                    .wrapping_mul(ROLLING_BASE)
                    .wrapping_add(incoming);
            }
            // Sample by content, so shifted copies use the same anchors. Check
            // equality with SHA-256 rather than reusing the sampling hash.
            if rolling >> (u64::BITS - ANCHOR_BITS) != 0 {
                continue;
            }
            self.sampled += 1;
            let key: [u8; 32] = Sha256::digest(passage).into();
            let first = *self.first_document.entry(key).or_insert(document);
            if first != document {
                self.repeated += 1;
                let end = start + PASSAGE_TOKENS;
                self.covered_tokens += end - start.max(covered_until);
                covered_until = end;
            }
        }
    }
}

pub(crate) fn audit(source: &Path, steps: usize, output: &Path) -> AppResult {
    let root = parent(source).canonicalize()?;
    let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(source)?))?;
    if manifest.tokenizer != TOKENIZER_NAME {
        return Err(format!("training manifest must use {TOKENIZER_NAME}").into());
    }
    let mut unique = HashSet::new();
    let mut shards = Vec::new();
    for path in &manifest.shards {
        let path = root.join(path).canonicalize()?;
        if !unique.insert(path.clone()) {
            return Err(format!("repeated input shard {}", path.display()).into());
        }
        let shard = Shard::read_layout(path)?;
        if shard.independent {
            return Err("document auditing requires contiguous training shards".into());
        }
        shards.push(shard);
    }
    let rows = steps
        .checked_mul(GPT2_BATCH_SIZE)
        .ok_or("training row count overflow")?;
    let input_tokens = rows
        .checked_mul(GPT2_SEQ_LEN)
        .ok_or("training token count overflow")?;
    let mut pool = Pool::new(shards.iter().collect());
    let mut row = [0_u8; ROW_BYTES];
    let mut windows = HashSet::<[u8; 32]>::with_capacity(rows);
    let mut duplicate_windows = 0;
    let mut duplicate_rows = HashSet::new();
    let mut copies_per_document = HashMap::<[u8; 32], usize>::new();
    let mut passages = Passages::default();
    let mut document = Vec::new();
    let mut counts = [
        Counts::default(),
        Counts::default(),
        Counts::default(),
        Counts::default(),
    ];
    let mut current_shard = PathBuf::new();
    let mut document_start = 0;
    let mut all_windows = Sha256::new();
    for row_index in 0..rows {
        let origin = pool.read_row(&mut row)?;
        if current_shard != origin.shard {
            current_shard = origin.shard.to_owned();
            document.clear();
        }
        all_windows.update(row);
        let window_key: [u8; 32] = Sha256::digest(row).into();
        if !windows.insert(window_key) {
            duplicate_windows += 1;
        }
        let input = &row[..GPT2_SEQ_LEN * TOKEN_BYTES];
        for (column, bytes) in input.chunks_exact(TOKEN_BYTES).enumerate() {
            let token = u32::from(u16::from_ne_bytes([bytes[0], bytes[1]]));
            let position = row_index * GPT2_SEQ_LEN + column;
            if token == BOS_TOKEN {
                document.clear();
                document_start = position;
                document.extend_from_slice(bytes);
            } else if !document.is_empty() {
                document.extend_from_slice(bytes);
                if token == EOS_TOKEN {
                    let len = document.len() / TOKEN_BYTES;
                    let bucket = match len.saturating_sub(2) {
                        0..=15 => 0,
                        16..=63 => 1,
                        64..=255 => 2,
                        _ => 3,
                    };
                    let bucket = &mut counts[bucket];
                    bucket.documents += 1;
                    bucket.tokens += len;
                    let key: [u8; 32] = Sha256::digest(&document).into();
                    let seen = copies_per_document.entry(key).or_default();
                    if *seen > 0 {
                        bucket.duplicate_documents += 1;
                        bucket.duplicate_tokens += len;
                        duplicate_rows.extend(document_start / GPT2_SEQ_LEN..=row_index);
                    }
                    *seen += 1;
                    passages.observe(
                        document_start,
                        &document[TOKEN_BYTES..document.len() - TOKEN_BYTES],
                    );
                    document.clear();
                }
            }
        }
    }
    let length_buckets: Vec<_> = ["0–15", "16–63", "64–255", "256+"]
        .into_iter()
        .zip(counts.iter())
        .map(|(length, count)| {
            json!({
                "content_token_length": length,
                "documents": count.documents,
                "tokens_including_markers": count.tokens,
                "duplicate_documents": count.duplicate_documents,
                "duplicate_tokens_including_markers": count.duplicate_tokens,
            })
        })
        .collect();
    let report = json!({
        "source_manifest": source,
        "steps": steps,
        "rows": rows,
        "input_tokens": input_tokens,
        "batch_size": GPT2_BATCH_SIZE,
        "sequence_length": GPT2_SEQ_LEN,
        "source_windows_sha256": format!("{:x}", all_windows.finalize()),
        "matching": "SHA-256 of stored documents including BOS/EOS, or training windows including the final target",
        "complete_document_tokens": counts.iter().map(|c| c.tokens).sum::<usize>(),
        "duplicate_document_tokens": counts.iter().map(|c| c.duplicate_tokens).sum::<usize>(),
        "duplicate_document_count": counts.iter().map(|c| c.duplicate_documents).sum::<usize>(),
        "rows_touching_duplicate_documents": duplicate_rows.len(),
        "duplicate_windows": duplicate_windows,
        "largest_document_multiplicity": copies_per_document.into_values().max().unwrap_or(0),
        "length_buckets": length_buckets,
        "sampled_content_passages": {
            "passage_tokens": PASSAGE_TOKENS,
            "anchor_bits": ANCHOR_BITS,
            "anchors": passages.sampled,
            "distinct": passages.first_document.len(),
            "anchors_seen_in_an_earlier_document": passages.repeated,
            "tokens_covered_in_later_documents": passages.covered_tokens,
        },
    });
    let mut file = BufWriter::new(File::create_new(output)?);
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}
