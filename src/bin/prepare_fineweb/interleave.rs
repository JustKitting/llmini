use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

use burn::serde::{Deserialize, Serialize};
use gpt2_nvfp4::{GPT2_BATCH_SIZE, GPT2_SEQ_LEN};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::AppResult;

#[path = "duplicates.rs"]
pub(super) mod duplicates;
#[path = "engram_exposure.rs"]
pub(super) mod engram_exposure;
#[path = "fallback_balance.rs"]
pub(super) mod fallback_balance;
#[path = "repetition.rs"]
pub(super) mod repetition;

const TOKEN_BYTES: usize = size_of::<u16>();
const ROW_BYTES: usize = (GPT2_SEQ_LEN + 1) * TOKEN_BYTES;
const CURATED_ROWS: [usize; 3] = [2, 3, 3];
const ROTATION: usize = 5;

#[derive(Deserialize, Serialize)]
#[serde(crate = "burn::serde")]
struct Manifest {
    tokenizer: String,
    shards: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    interleaved_shard_sha256: BTreeMap<PathBuf, String>,
}

struct Shard {
    path: PathBuf,
    batches: usize,
    independent: bool,
}

impl Shard {
    fn read_layout(path: PathBuf) -> AppResult<Self> {
        let independent = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".windows.bin"));
        let meta = path.metadata()?;
        let len = usize::try_from(meta.len())?;
        let batches = if independent {
            len / (GPT2_BATCH_SIZE * ROW_BYTES)
        } else {
            (len / TOKEN_BYTES).saturating_sub(1) / (GPT2_BATCH_SIZE * GPT2_SEQ_LEN)
        };
        if !meta.is_file()
            || batches == 0
            || !len.is_multiple_of(TOKEN_BYTES)
            || (independent && !len.is_multiple_of(GPT2_BATCH_SIZE * ROW_BYTES))
        {
            return Err(format!("invalid native training shard {}", path.display()).into());
        }
        Ok(Self {
            path,
            batches,
            independent,
        })
    }
}

fn contiguous_training_shards(source: &Path) -> AppResult<Vec<Shard>> {
    let root = parent(source).canonicalize()?;
    let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(source)?))?;
    let tokenizer = llama2_tokenizer::TOKENIZER_NAME;
    if manifest.tokenizer != tokenizer {
        return Err(format!("training manifest must use {tokenizer}").into());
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
            return Err("this audit requires contiguous training shards".into());
        }
        shards.push(shard);
    }
    Ok(shards)
}

#[derive(Clone, Copy)]
struct RowOrigin<'a> {
    shard: &'a Path,
    token_offset: usize,
}

struct ShardReader<'a> {
    file: BufReader<File>,
    origin: RowOrigin<'a>,
    remaining: usize,
    overlap: bool,
    last_target: Option<[u8; TOKEN_BYTES]>,
}

impl<'a> ShardReader<'a> {
    fn open(shard: &'a Shard, skipped_rows: usize) -> AppResult<Self> {
        let stride = GPT2_SEQ_LEN + usize::from(shard.independent);
        let token_offset = skipped_rows * stride;
        let mut file = File::open(&shard.path)?;
        if token_offset != 0 {
            file.seek(SeekFrom::Start(u64::try_from(token_offset * TOKEN_BYTES)?))?;
        }
        Ok(Self {
            file: BufReader::with_capacity(1024 * 1024, file),
            origin: RowOrigin { shard: &shard.path, token_offset },
            remaining: shard.batches * GPT2_BATCH_SIZE - skipped_rows,
            overlap: !shard.independent,
            last_target: None,
        })
    }

    fn read_row(&mut self, row: &mut [u8; ROW_BYTES]) -> AppResult<RowOrigin<'a>> {
        let offset = if let Some(target) = self.last_target {
            row[..TOKEN_BYTES].copy_from_slice(&target);
            TOKEN_BYTES
        } else {
            0
        };
        self.file.read_exact(&mut row[offset..])?;
        if self.overlap {
            self.last_target = Some(row[ROW_BYTES - TOKEN_BYTES..].try_into()?);
        }
        let origin = self.origin;
        self.origin.token_offset += GPT2_SEQ_LEN + usize::from(!self.overlap);
        self.remaining -= 1;
        Ok(origin)
    }
}

struct Pool<'a> {
    shards: std::vec::IntoIter<&'a Shard>,
    current: Option<ShardReader<'a>>,
}

impl<'a> Pool<'a> {
    fn new(shards: Vec<&'a Shard>) -> Self {
        Self {
            shards: shards.into_iter(),
            current: None,
        }
    }

    fn starting_at(shards: Vec<&'a Shard>, mut skipped_rows: usize) -> AppResult<Self> {
        let mut pool = Self::new(shards);
        for shard in pool.shards.by_ref() {
            let count = shard.batches * GPT2_BATCH_SIZE;
            if skipped_rows < count {
                pool.current = Some(ShardReader::open(shard, skipped_rows)?);
                return Ok(pool);
            }
            skipped_rows -= count;
        }
        if skipped_rows > 0 {
            return Err("training prefix is longer than the supplied stream".into());
        }
        Ok(pool)
    }

    fn read_row(&mut self, row: &mut [u8; ROW_BYTES]) -> AppResult<RowOrigin<'a>> {
        if self
            .current
            .as_ref()
            .is_none_or(|shard| shard.remaining == 0)
        {
            let shard = self
                .shards
                .next()
                .ok_or("interleave source pool exhausted")?;
            self.current = Some(ShardReader::open(shard, 0)?);
        }
        self.current.as_mut().unwrap().read_row(row)
    }
}

pub(super) fn prepare(
    source: &Path,
    output: &Path,
    curated_shards: &[NonZeroUsize],
    replacements: &[PathBuf],
) -> AppResult {
    if GPT2_BATCH_SIZE != 8 {
        return Err("the matched 2,3,3 row schedule uses an eight-row batch".into());
    }
    let manifest: Manifest = serde_json::from_reader(BufReader::new(File::open(source)?))?;
    if manifest.tokenizer != llama2_tokenizer::TOKENIZER_NAME {
        return Err(format!(
            "manifest uses tokenizer {}, expected {}",
            manifest.tokenizer,
            llama2_tokenizer::TOKENIZER_NAME,
        )
        .into());
    }
    let mut curated = vec![false; manifest.shards.len()];
    for &index in curated_shards {
        let flag = curated
            .get_mut(index.get() - 1)
            .ok_or("curated shard index is out of range")?;
        if std::mem::replace(flag, true) {
            return Err("curated shard indices must be distinct".into());
        }
    }
    let first = curated
        .iter()
        .position(|&item| item)
        .ok_or("no curated shards")?;
    let end = curated.iter().rposition(|&item| item).unwrap() + 1;
    let source_root = parent(source).canonicalize()?;
    let mut shards: Vec<_> = manifest
        .shards
        .iter()
        .map(|path| Shard::read_layout(source_root.join(path)))
        .collect::<AppResult<_>>()?;
    if !replacements.is_empty() && replacements.len() != curated_shards.len() {
        return Err("provide one replacement for each selected shard".into());
    }
    for (index, path) in curated_shards.iter().zip(replacements) {
        let original = &mut shards[index.get() - 1];
        let replacement = Shard::read_layout(path.canonicalize()?)?;
        if original.batches != replacement.batches {
            return Err(format!(
                "replacement for shard {} has {} batches, expected {}",
                index, replacement.batches, original.batches
            )
            .into());
        }
        *original = replacement;
    }

    let middle = &shards[first..end];
    let middle_batches: usize = middle.iter().map(|shard| shard.batches).sum();
    let curated_batches: usize = middle
        .iter()
        .zip(&curated[first..end])
        .filter_map(|(shard, &flag)| flag.then_some(shard.batches))
        .sum();
    if !middle_batches.is_multiple_of(3) || curated_batches != middle_batches / 3 {
        return Err(
            "the middle region must supply one third curated rows in whole three-batch groups"
                .into(),
        );
    }
    let (curated_pool, fineweb_pool) = middle
        .iter()
        .zip(&curated[first..end])
        .partition::<Vec<_>, _>(|(_, flag)| **flag);
    let mut curated_pool = Pool::new(curated_pool.into_iter().map(|(shard, _)| shard).collect());
    let mut fineweb_pool = Pool::new(fineweb_pool.into_iter().map(|(shard, _)| shard).collect());

    let output_name = output
        .file_name()
        .ok_or("expected a new output directory")?;
    let output = parent(output).canonicalize()?.join(output_name);
    let source_relative = relative_to(&source_root, &output);
    let mut names: Vec<_> = manifest.shards[..first]
        .iter()
        .map(|path| source_relative.join(path))
        .collect();
    fs::create_dir(&output)?;
    let mut row = [0; ROW_BYTES];
    let mut batch = 0;
    let mut interleaved_shard_sha256 = BTreeMap::new();
    for (index, shard) in middle.iter().enumerate() {
        let name = PathBuf::from(format!("interleaved-{:02}.windows.bin", index + 1));
        let mut writer =
            BufWriter::with_capacity(1024 * 1024, File::create_new(output.join(&name))?);
        let mut digest = Sha256::new();
        for _ in 0..shard.batches {
            let count = CURATED_ROWS[batch % CURATED_ROWS.len()];
            let rotate = (batch % GPT2_BATCH_SIZE) * ROTATION % GPT2_BATCH_SIZE;
            for slot in 0..GPT2_BATCH_SIZE {
                let pool = if (slot + GPT2_BATCH_SIZE - rotate) % GPT2_BATCH_SIZE < count {
                    &mut curated_pool
                } else {
                    &mut fineweb_pool
                };
                pool.read_row(&mut row)?;
                writer.write_all(&row)?;
                digest.update(row.as_slice());
            }
            batch += 1;
        }
        writer.flush()?;
        interleaved_shard_sha256.insert(name.clone(), format!("{:x}", digest.finalize()));
        names.push(name);
    }
    names.extend(
        manifest.shards[end..]
            .iter()
            .map(|path| source_relative.join(path)),
    );
    let training_manifest = output.join("training.json");
    let mut file = File::create_new(&training_manifest)?;
    serde_json::to_writer_pretty(
        &mut file,
        &Manifest {
            tokenizer: manifest.tokenizer,
            shards: names,
            interleaved_shard_sha256,
        },
    )?;
    file.write_all(b"\n")?;

    let prefix: usize = shards[..first].iter().map(|shard| shard.batches).sum();
    let curated_rows = curated_batches * GPT2_BATCH_SIZE;
    println!(
        "{}",
        json!({
            "source_manifest": source,
            "replacement_shards": replacements,
            "training_manifest": training_manifest,
            "batch_size": GPT2_BATCH_SIZE,
            "sequence_length": GPT2_SEQ_LEN,
            "first_mixed_attempt": prefix + 1,
            "last_mixed_attempt": prefix + middle_batches,
            "curated_rows": curated_rows,
            "fineweb_rows": middle_batches * GPT2_BATCH_SIZE - curated_rows,
            "curated_input_tokens": curated_rows * GPT2_SEQ_LEN,
        })
    );
    Ok(())
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn relative_to(path: &Path, base: &Path) -> PathBuf {
    let common = base
        .ancestors()
        .find(|ancestor| path.starts_with(ancestor))
        .unwrap();
    let mut relative = PathBuf::new();
    relative.extend(std::iter::repeat_n(
        "..",
        base.strip_prefix(common).unwrap().components().count(),
    ));
    relative.push(path.strip_prefix(common).unwrap());
    relative
}
