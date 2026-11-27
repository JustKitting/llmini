use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

use llama2_tokenizer::{
    BOS_TOKEN, EOS_TOKEN, MODEL_VOCAB_SIZE, TOKENIZER_BYTES, TOKENIZER_NAME, TrainingTokenizer,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{AppResult, byte_reference, hnet_packed_data, reference_validation};

const TOKEN_SHARD: &str = "packed.windows.bin";
const BYTE_SHARD: &str = "packed-training.bytes";
const BYTE_EOS: u16 = 256;
const BYTE_BOS: u16 = 257;

pub(super) fn prepare(
    documents: &Path,
    output: &Path,
    token_context: usize,
    batch: usize,
    steps: usize,
) -> AppResult {
    reference_validation::require_tokenizer()?;
    let rows = u32::try_from(
        batch
            .checked_mul(steps)
            .ok_or("packed row count overflow")?,
    )?;
    let token_window = token_context
        .checked_add(1)
        .ok_or("token window overflow")?;
    let mut input = BufReader::new(File::open(documents)?);
    let mut magic = [0; byte_reference::MAGIC.len()];
    input.read_exact(&mut magic)?;
    if magic != byte_reference::MAGIC {
        return Err("expected original H-Net document frames".into());
    }
    let document_count = read_u32(&mut input)?;
    let tokenizer = TrainingTokenizer::from_default_assets()?;
    let pieces = token_pieces()?;
    fs::create_dir(output)?;
    if let Err(error) = export(
        input,
        document_count,
        &tokenizer,
        &pieces,
        output,
        token_window,
        rows,
    ) {
        for name in [TOKEN_SHARD, BYTE_SHARD, "training.json", "packing.json"] {
            let _ = fs::remove_file(output.join(name));
        }
        let _ = fs::remove_dir(output);
        return Err(error);
    }
    Ok(())
}

fn read_u32(input: &mut impl Read) -> std::io::Result<u32> {
    let mut word = [0; 4];
    input.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

enum Piece {
    Text(String),
    RawByte(u8),
}

fn token_pieces() -> AppResult<Vec<Piece>> {
    let tokenizer: Value = serde_json::from_slice(TOKENIZER_BYTES)?;
    let vocab = tokenizer["model"]["vocab"]
        .as_object()
        .ok_or("missing BPE vocabulary")?;
    let mut lexical = vec![None; MODEL_VOCAB_SIZE];
    for (spelling, token) in vocab {
        let id = usize::try_from(token.as_u64().ok_or("invalid BPE vocabulary ID")?)?;
        let slot = lexical
            .get_mut(id)
            .ok_or("BPE vocabulary ID exceeds its native shape")?;
        if slot.replace(spelling.as_str()).is_some() {
            return Err("duplicate BPE vocabulary ID".into());
        }
    }
    lexical
        .into_iter()
        .map(|spelling| {
            let spelling = spelling.ok_or("missing BPE vocabulary spelling")?;
            if let Some(digits) = spelling
                .strip_prefix("<0x")
                .and_then(|suffix| suffix.strip_suffix('>'))
                && digits.len() == 2
            {
                return Ok(Piece::RawByte(u8::from_str_radix(digits, 16)?));
            }
            Ok(Piece::Text(spelling.to_owned()))
        })
        .collect()
}

impl Piece {
    /// Match the tokenizer spelling against the original bytes. Metaspace may
    /// stand for an ASCII space or the literal glyph in a source document.
    fn consume<'a>(&self, tail: &'a [u8], document_start: bool) -> AppResult<&'a [u8]> {
        const METASPACE: &[u8] = "▁".as_bytes();
        let mut remaining = tail;
        match self {
            Self::RawByte(byte) => {
                remaining = tail
                    .strip_prefix(&[*byte])
                    .ok_or("BPE byte fallback differs from source")?;
            }
            Self::Text(text) => {
                for (index, run) in text.split('▁').enumerate() {
                    if index > 0 {
                        if let Some(suffix) = remaining.strip_prefix(b" ") {
                            remaining = suffix;
                        } else if let Some(suffix) = remaining.strip_prefix(METASPACE) {
                            remaining = suffix;
                        } else if !(document_start && index == 1 && text.starts_with('▁')) {
                            return Err("BPE metaspace differs from source".into());
                        }
                    }
                    remaining = remaining
                        .strip_prefix(run.as_bytes())
                        .ok_or("BPE spelling differs from source")?;
                }
            }
        }
        Ok(&tail[..tail.len() - remaining.len()])
    }
}

fn export(
    mut input: impl Read,
    document_count: u32,
    tokenizer: &TrainingTokenizer,
    pieces: &[Piece],
    output: &Path,
    token_window: usize,
    rows: u32,
) -> AppResult {
    let mut pack = AlignedRows::new(output, token_window, rows)?;
    let mut text = Vec::new();
    let mut visited = 0;
    for document in 0..document_count {
        let size = read_u32(&mut input)? as usize;
        let mut eos = [0];
        input.read_exact(&mut eos)?;
        if eos != [1] {
            return Err(format!("training frame {} has no document ending", document + 1).into());
        }
        text.resize(size, 0);
        input.read_exact(&mut text)?;
        let raw = std::str::from_utf8(&text)?;
        let tokens = tokenizer.encode_ordinary(raw)?;
        pack.push(BOS_TOKEN as u16, [BYTE_BOS])?;
        let mut tail = raw.as_bytes();
        for (index, id) in tokens.into_iter().enumerate() {
            let piece = pieces[id as usize]
                .consume(tail, index == 0)
                .map_err(|error| {
                    format!("document {} token {index} id {id}: {error}", document + 1)
                })?;
            pack.push(id as u16, piece.iter().copied().map(u16::from))?;
            tail = &tail[piece.len()..];
        }
        if !tail.is_empty() {
            return Err(format!("BPE spans omit bytes from document {}", document + 1).into());
        }
        pack.push(EOS_TOKEN as u16, [BYTE_EOS])?;
        visited = document + 1;
        if pack.written == rows {
            break;
        }
    }
    if pack.written != rows {
        return Err(format!("source supplied {} of {rows} aligned rows", pack.written).into());
    }
    pack.finish(output, visited)
}

struct AlignedRows {
    token_out: BufWriter<File>,
    byte_out: BufWriter<File>,
    token_window: usize,
    requested: u32,
    written: u32,
    tokens: Vec<u8>,
    bytes: Vec<u16>,
    context: usize,
    max_inputs: usize,
    raw_targets: u64,
    raw_hash: Sha256,
}

impl AlignedRows {
    fn new(output: &Path, token_window: usize, requested: u32) -> AppResult<Self> {
        let token_out =
            BufWriter::with_capacity(1024 * 1024, File::create_new(output.join(TOKEN_SHARD))?);
        let mut byte_out =
            BufWriter::with_capacity(1024 * 1024, File::create_new(output.join(BYTE_SHARD))?);
        byte_out.write_all(hnet_packed_data::MAGIC)?;
        byte_out.write_all(&requested.to_le_bytes())?;
        byte_out.write_all(&0_u32.to_le_bytes())?;
        Ok(Self {
            token_out,
            byte_out,
            token_window,
            requested,
            written: 0,
            tokens: Vec::new(),
            bytes: Vec::new(),
            context: 0,
            max_inputs: 0,
            raw_targets: 0,
            raw_hash: Sha256::new(),
        })
    }

    fn push(&mut self, token: u16, symbols: impl IntoIterator<Item = u16>) -> AppResult {
        if self.written == self.requested {
            return Ok(());
        }
        let start = self.bytes.len();
        self.bytes.extend(symbols);
        if self.tokens.is_empty() {
            self.set_context();
        }
        self.tokens.extend_from_slice(&token.to_ne_bytes());
        if self.tokens.len() / 2 == self.token_window {
            self.write_row()?;
            self.bytes.drain(..start);
            self.tokens.clear();
            self.tokens.extend_from_slice(&token.to_ne_bytes());
            self.set_context();
        }
        Ok(())
    }

    fn set_context(&mut self) {
        if self.bytes.is_empty() {
            // The synthetic leading-metaspaced token can cover zero source bytes.
            self.bytes.push(BYTE_BOS);
        }
        self.context = self.bytes.len();
    }

    fn write_row(&mut self) -> AppResult {
        if self.bytes.len() <= self.context {
            return Err("aligned row has no byte targets".into());
        }
        self.token_out.write_all(&self.tokens)?;
        self.byte_out
            .write_all(&u32::try_from(self.bytes.len())?.to_le_bytes())?;
        self.byte_out
            .write_all(&u32::try_from(self.context)?.to_le_bytes())?;
        for symbol in &self.bytes {
            self.byte_out.write_all(&symbol.to_le_bytes())?;
        }
        for &symbol in &self.bytes[self.context..] {
            if let Ok(byte) = u8::try_from(symbol) {
                self.raw_hash.update([byte]);
                self.raw_targets += 1;
            }
        }
        self.max_inputs = self.max_inputs.max(self.bytes.len() - 1);
        self.written += 1;
        Ok(())
    }

    fn finish(mut self, output: &Path, documents: u32) -> AppResult {
        self.token_out.flush()?;
        self.byte_out
            .seek(SeekFrom::Start(hnet_packed_data::MAGIC.len() as u64 + 4))?;
        self.byte_out
            .write_all(&u32::try_from(self.max_inputs)?.to_le_bytes())?;
        self.byte_out.flush()?;
        let native = File::create_new(output.join("training.json"))?;
        serde_json::to_writer_pretty(
            native,
            &json!({
                "tokenizer": TOKENIZER_NAME,
                "shards": [TOKEN_SHARD],
            }),
        )?;
        let result = File::create_new(output.join("packing.json"))?;
        let accounting = json!({
            "rows": self.written,
            "bpe_context": self.token_window - 1,
            "source_documents_visited": documents,
            "raw_target_bytes": self.raw_targets,
            "raw_target_sha256": format!("{:x}", self.raw_hash.finalize()),
            "minimum_byte_context": self.max_inputs,
            "byte_shard": BYTE_SHARD,
            "bpe_manifest": "training.json",
        });
        serde_json::to_writer_pretty(result, &accounting)?;
        println!("{accounting}");
        Ok(())
    }
}
