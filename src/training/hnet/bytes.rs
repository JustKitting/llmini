use std::io::{self, Read};

use crate::hnet_packed_data;

use rust_kernels_cuda::hnet_byte_head::{BYTE_BOS, BYTE_EOS, BYTE_PADDING_TARGET};

pub(super) const MAGIC: &[u8] = b"NVFP4_REFERENCE_BYTES_V1\n";

/// Stream framed raw bytes without materializing a full document or corpus.
/// Each batch row belongs to one document, including rows cut at the context limit.
pub(super) struct ByteDocuments<R> {
    input: R,
    records: u32,
    packed_max_inputs: Option<u32>,
    current: Option<Document>,
    scratch: Vec<u8>,
    context: Vec<u32>,
    exhausted: bool,
}

struct Document {
    bytes: u32,
    eos: bool,
    previous: u32,
}

#[derive(burn::serde::Deserialize, burn::serde::Serialize)]
#[serde(crate = "burn::serde")]
pub(super) struct ByteBatch {
    pub inputs: Vec<u32>,
    pub targets: Vec<u32>,
    pub lengths: Vec<u32>,
    pub stride: u32,
    pub scored_targets: u32,
    pub raw_bytes: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub document_spans: Vec<[u32; 2]>,
}

impl ByteBatch {
    pub fn active_inputs(&self) -> u32 {
        if self.document_spans.is_empty() {
            self.lengths.iter().sum()
        } else {
            self.document_spans
                .iter()
                .map(|&[begin, end]| end - begin)
                .sum()
        }
    }

    /// Insert masked alignment gaps within each physical row. The original
    /// input/target pairs and their order, including replay context, survive.
    pub fn align_document_spans(&mut self, alignment: u32) -> io::Result<()> {
        let chunk = gpt2_nvfp4::KDA_CHUNK_SIZE as u32;
        if !self.document_spans.is_empty() || !alignment.is_multiple_of(chunk) || alignment == 0 {
            return Err(invalid_data("invalid packed H-Net document alignment"));
        }
        let mut positions = Vec::new();
        for (row, length) in self.lengths.iter_mut().enumerate() {
            if *length == 0 {
                continue;
            }
            let first = row * self.stride as usize;
            let mut placements = Vec::new();
            let mut source = 0u32;
            let mut offset = 0u32;
            for end in (1..*length)
                .filter(|&column| self.inputs[first + column as usize] == BYTE_BOS)
                .chain(std::iter::once(*length))
            {
                let start = offset
                    .checked_next_multiple_of(chunk)
                    .ok_or_else(|| invalid_data("aligned H-Net document start overflows"))?;
                offset = start
                    .checked_add(end - source)
                    .filter(|&end| end <= self.stride)
                    .ok_or_else(|| {
                        invalid_data("aligned H-Net documents exceed the outer byte context")
                    })?;
                placements.push((source, end, start));
                positions.push((row as u32, start, offset));
                source = end;
            }
            for &(start, end, destination) in placements.iter().rev() {
                for values in [&mut self.inputs, &mut self.targets] {
                    values.copy_within(
                        first + start as usize..first + end as usize,
                        first + destination as usize,
                    );
                }
            }
            let mut previous_end = first;
            for (start, end, destination) in placements {
                let destination = first + destination as usize;
                self.inputs[previous_end..destination].fill(BYTE_BOS);
                self.targets[previous_end..destination].fill(BYTE_PADDING_TARGET);
                previous_end = destination + (end - start) as usize;
            }
            *length = offset;
        }
        self.compact_stride(alignment)?;
        self.document_spans = positions
            .into_iter()
            .map(|(row, first, end)| [row * self.stride + first, row * self.stride + end])
            .collect();
        Ok(())
    }

    fn compact_stride(&mut self, alignment: u32) -> io::Result<()> {
        let active = self
            .lengths
            .iter()
            .copied()
            .max()
            .and_then(|length| length.checked_next_multiple_of(alignment))
            .filter(|&active| active > 0 && active <= self.stride)
            .ok_or_else(|| invalid_data("H-Net batch has an invalid aligned stride"))?;
        if active < self.stride {
            let stride = self.stride as usize;
            let width = active as usize;
            for values in [&mut self.inputs, &mut self.targets] {
                for row in 1..self.lengths.len() {
                    let start = row * stride;
                    values.copy_within(start..start + width, row * width);
                }
                values.truncate(self.lengths.len() * width);
            }
            self.stride = active;
        }
        Ok(())
    }

    pub fn empty(batch: u32, stride: u32) -> io::Result<Self> {
        let rows = batch
            .checked_mul(stride)
            .filter(|&rows| rows > 0)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "incorrect byte batch shape")
            })? as usize;
        Ok(Self {
            inputs: vec![BYTE_BOS; rows],
            targets: vec![BYTE_PADDING_TARGET; rows],
            lengths: vec![0; batch as usize],
            stride,
            scored_targets: 0,
            raw_bytes: 0,
            document_spans: Vec::new(),
        })
    }
}

impl<R: Read> ByteDocuments<R> {
    pub fn new(mut input: R) -> io::Result<Self> {
        let mut magic = [0; MAGIC.len()];
        input.read_exact(&mut magic)?;
        let packed = magic == hnet_packed_data::MAGIC;
        if !packed && magic != MAGIC {
            return Err(invalid_data("incorrect byte data header"));
        }
        let records = read_u32(&mut input)?;
        let packed_max_inputs = if packed {
            let inputs = read_u32(&mut input)?;
            if records == 0 || inputs == 0 {
                return Err(invalid_data("empty packed byte data"));
            }
            Some(inputs)
        } else {
            None
        };
        Ok(Self {
            input,
            records,
            packed_max_inputs,
            current: None,
            scratch: Vec::new(),
            context: Vec::new(),
            exhausted: false,
        })
    }

    pub fn next_batch(&mut self, batch: u32, stride: u32) -> io::Result<Option<ByteBatch>> {
        self.read_batch(batch, stride, stride)
    }

    pub fn next_training_batch(
        &mut self,
        batch: u32,
        stride: u32,
        alignment: u32,
        document_boundaries: bool,
    ) -> io::Result<Option<ByteBatch>> {
        let mut result = self.next_batch(batch, stride)?;
        if let (Some(_), Some(batch)) = (self.packed_max_inputs, &mut result) {
            if document_boundaries {
                batch.align_document_spans(alignment)?;
            } else {
                batch.compact_stride(alignment)?;
            }
        }
        Ok(result)
    }

    pub fn training_stride(&self, document_stride: u32, alignment: u32) -> io::Result<u32> {
        match self.packed_max_inputs {
            Some(maximum) => maximum
                .checked_next_multiple_of(alignment)
                .ok_or_else(|| invalid_data("packed H-Net byte context overflows")),
            None => Ok(document_stride),
        }
    }

    /// Replay the same document's recent inputs as context for new targets.
    /// Context-only inputs remain visible and masked from the loss. Compact
    /// the launch shape after recording the continuation context.
    pub fn next_holdout_batch(
        &mut self,
        batch: u32,
        context: u32,
        continuation_stride: u32,
        alignment: u32,
    ) -> io::Result<Option<ByteBatch>> {
        self.require_document_layout()?;
        let mut result = self.read_batch(batch, context, continuation_stride)?;
        if let Some(batch) = &mut result {
            batch.compact_stride(alignment)?;
        }
        Ok(result)
    }

    pub fn require_document_layout(&self) -> io::Result<()> {
        if self.packed_max_inputs.is_some() {
            return Err(invalid_data(
                "H-Net holdout requires individual document frames",
            ));
        }
        Ok(())
    }

    fn read_batch(
        &mut self,
        batch: u32,
        context: u32,
        continuation_stride: u32,
    ) -> io::Result<Option<ByteBatch>> {
        if batch == 0 || !(1..=context).contains(&continuation_stride) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "incorrect byte batch shape",
            ));
        }
        if let Some(maximum) = self.packed_max_inputs {
            if maximum > context {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "packed H-Net data requires a byte context of at least {maximum}, configured {context}"
                    ),
                ));
            }
            if !self.records.is_multiple_of(batch) {
                return Err(invalid_data("packed H-Net data requires complete batches"));
            }
        }
        let mut result = ByteBatch::empty(batch, context)?;
        if let Some(maximum) = self.packed_max_inputs {
            if self.records == 0 {
                self.finish()?;
                return Ok(None);
            }
            self.read_packed(&mut result, maximum)?;
            return Ok(Some(result));
        }
        let context = context as usize;
        let continuation_stride = continuation_stride as usize;
        if continuation_stride == context {
            self.context.clear();
        }
        for (sequence, length) in result.lengths.iter_mut().enumerate() {
            if !self.advance_document()? {
                break;
            }
            let doc = self
                .current
                .as_mut()
                .expect("advanced to a nonempty document window");
            let limit = if self.context.is_empty() {
                context
            } else {
                continuation_stride
            };
            let byte_count = (doc.bytes as usize).min(limit);
            let include_eos = doc.bytes as usize == byte_count && doc.eos && byte_count < limit;
            let new_targets = byte_count + usize::from(include_eos);
            let replay = self.context.len().min(context - new_targets);
            let first = sequence * context;
            let start = first + replay;
            result.inputs[first..start]
                .copy_from_slice(&self.context[self.context.len() - replay..]);
            self.scratch.resize(byte_count, 0);
            self.input.read_exact(&mut self.scratch)?;
            for (position, &byte) in self.scratch.iter().enumerate() {
                result.inputs[start + position] = doc.previous;
                result.targets[start + position] = u32::from(byte);
                doc.previous = u32::from(byte);
            }
            doc.bytes -= byte_count as u32;
            result.raw_bytes += byte_count as u32;
            if include_eos {
                result.inputs[start + byte_count] = doc.previous;
                result.targets[start + byte_count] = BYTE_EOS;
                doc.eos = false;
            }
            let visible = replay + new_targets;
            *length = visible as u32;
            result.scored_targets += new_targets as u32;
            self.context.clear();
            if doc.bytes == 0 && !doc.eos {
                self.current = None;
            } else if continuation_stride < context {
                let end = first + visible;
                let keep = visible.min(context - 1);
                self.context
                    .extend_from_slice(&result.inputs[end - keep..end]);
            }
        }
        Ok((result.scored_targets > 0).then_some(result))
    }

    fn read_packed(&mut self, batch: &mut ByteBatch, maximum: u32) -> io::Result<()> {
        for (row, length) in batch.lengths.iter_mut().enumerate() {
            let symbols = read_u32(&mut self.input)?;
            let prefix = read_u32(&mut self.input)?;
            let inputs = symbols
                .checked_sub(1)
                .filter(|&count| count <= maximum)
                .ok_or_else(|| invalid_data("packed row exceeds its declared byte context"))?;
            if !(1..symbols).contains(&prefix) {
                return Err(invalid_data("packed row has an invalid context prefix"));
            }
            let size = usize::try_from(u64::from(symbols) * 2)
                .map_err(|_| invalid_data("packed byte row is too large"))?;
            self.scratch.resize(size, 0);
            self.input.read_exact(&mut self.scratch)?;
            let mut decoded = self
                .scratch
                .chunks_exact(2)
                .map(|word| u32::from(u16::from_le_bytes([word[0], word[1]])));
            let mut previous = decoded.next().expect("validated packed symbol count");
            let first = row * batch.stride as usize;
            let mut scored = 0;
            for (column, symbol) in decoded.enumerate() {
                if previous > BYTE_BOS || symbol > BYTE_BOS {
                    return Err(invalid_data("packed row contains an invalid byte symbol"));
                }
                batch.inputs[first + column] = previous;
                if column + 1 >= prefix as usize && symbol != BYTE_BOS {
                    batch.targets[first + column] = symbol;
                    batch.raw_bytes += u32::from(symbol < BYTE_EOS);
                    scored += 1;
                }
                previous = symbol;
            }
            if scored == 0 {
                return Err(invalid_data("packed row has no scored targets"));
            }
            *length = inputs;
            batch.scored_targets += scored;
            self.records -= 1;
        }
        Ok(())
    }

    fn advance_document(&mut self) -> io::Result<bool> {
        if self.current.is_some() {
            return Ok(true);
        }
        while self.records > 0 {
            let mut count = [0; 4];
            let mut closed = [0];
            self.input.read_exact(&mut count)?;
            self.input.read_exact(&mut closed)?;
            self.records -= 1;
            if closed[0] > 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "incorrect byte document ending flag",
                ));
            }
            let bytes = u32::from_le_bytes(count);
            let eos = closed[0] == 1;
            if bytes > 0 || eos {
                self.current = Some(Document {
                    bytes,
                    eos,
                    previous: BYTE_BOS,
                });
                return Ok(true);
            }
        }
        self.finish()?;
        Ok(false)
    }

    fn finish(&mut self) -> io::Result<()> {
        if !self.exhausted {
            if self.input.read(&mut [0])? != 0 {
                return Err(invalid_data("bytes after final byte record"));
            }
            self.exhausted = true;
        }
        Ok(())
    }
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_u32(input: &mut impl Read) -> io::Result<u32> {
    let mut word = [0; 4];
    input.read_exact(&mut word)?;
    Ok(u32::from_le_bytes(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "uses the archived 20,000-attempt packed FineWeb corpus"]
    fn packed_hnet_training_corpus_preserves_exact_input_target_pairs() -> io::Result<()> {
        use std::{fs::File, io::BufReader};

        let input = std::env::var_os("HNET_PACKED_TRAINING_BYTES")
            .expect("set HNET_PACKED_TRAINING_BYTES to packed-training.bytes");
        let mut original = ByteDocuments::new(BufReader::new(File::open(&input)?))?;
        let mut segmented = ByteDocuments::new(BufReader::new(File::open(&input)?))?;
        let alignment = gpt2_nvfp4::GPT2_MLP_ROUTE_TILE as u32;
        let capacity = original.training_stride(gpt2_nvfp4::GPT2_SEQ_LEN as u32, alignment)?;
        let mut attempts = 0;
        let mut bytes = 0u64;
        let mut targets = 0u64;
        let mut documents = 0;
        let mut peak_stride = 0;
        while let Some(reference) = original.next_training_batch(8, capacity, alignment, false)? {
            let packed = segmented
                .next_training_batch(8, capacity, alignment, true)?
                .unwrap();
            let spans = &packed.document_spans;
            for (raw_values, packed_values) in [
                (&reference.inputs, &packed.inputs),
                (&reference.targets, &packed.targets),
            ] {
                let expected = reference
                    .lengths
                    .iter()
                    .enumerate()
                    .flat_map(|(row, &len)| {
                        let start = row * reference.stride as usize;
                        &raw_values[start..start + len as usize]
                    });
                let actual = spans
                    .iter()
                    .flat_map(|&[start, end]| &packed_values[start as usize..end as usize]);
                assert!(
                    expected.eq(actual),
                    "outer document layout changed a pair at attempt {}",
                    attempts + 1
                );
            }
            let mut previous = 0;
            for &[start, end] in spans {
                assert!(start.is_multiple_of(gpt2_nvfp4::KDA_CHUNK_SIZE as u32));
                assert!(start >= previous);
                assert!(
                    packed.targets[previous as usize..start as usize]
                        .iter()
                        .all(|&x| x == BYTE_PADDING_TARGET)
                );
                previous = end;
            }
            assert!(
                packed.targets[previous as usize..]
                    .iter()
                    .all(|&x| x == BYTE_PADDING_TARGET)
            );
            assert_eq!(packed.active_inputs(), reference.active_inputs());
            assert_eq!(packed.raw_bytes, reference.raw_bytes);
            assert_eq!(packed.scored_targets, reference.scored_targets);
            attempts += 1;
            bytes += u64::from(packed.raw_bytes);
            targets += u64::from(packed.scored_targets);
            documents += spans.len();
            peak_stride = peak_stride.max(packed.stride);
        }
        assert!(
            segmented
                .next_training_batch(8, capacity, alignment, true)?
                .is_none()
        );
        assert_eq!(attempts, 20_000);
        assert_eq!(bytes, 1_328_126_815);
        println!(
            "packed_attempts={attempts} raw_bytes={bytes} target_symbols={targets} document_spans={documents} peak_stride={peak_stride}"
        );
        Ok(())
    }

    #[test]
    fn packed_training_trims_only_trailing_padding_from_each_row() -> io::Result<()> {
        let mut framed = hnet_packed_data::MAGIC.to_vec();
        framed.extend(4_u32.to_le_bytes());
        framed.extend(8_u32.to_le_bytes());
        for (symbols, prefix) in [
            (&[BYTE_BOS, 1, 2, 3, BYTE_EOS][..], 2_u32),
            (&[30, 31, 32][..], 1),
            (&[BYTE_BOS, 4, 5, 6, 7, 8, 9, 10, BYTE_EOS][..], 1),
            (&[40, 41, 42, 43, 44, 45][..], 3),
        ] {
            framed.extend((symbols.len() as u32).to_le_bytes());
            framed.extend(prefix.to_le_bytes());
            for &symbol in symbols {
                framed.extend((symbol as u16).to_le_bytes());
            }
        }
        let mut fixed = ByteDocuments::new(framed.as_slice())?;
        let mut compact = ByteDocuments::new(framed.as_slice())?;
        for stride in [4, 8] {
            let full = fixed.next_batch(2, 8)?.unwrap();
            let short = compact.next_training_batch(2, 8, 2, false)?.unwrap();
            assert_eq!(short.stride, stride);
            assert_eq!(short.lengths, full.lengths);
            assert_eq!(short.scored_targets, full.scored_targets);
            assert_eq!(short.raw_bytes, full.raw_bytes);
            for (full, short) in [
                (&full.inputs, &short.inputs),
                (&full.targets, &short.targets),
            ] {
                assert_eq!(short.len(), 2 * stride as usize);
                for (padded, retained) in full
                    .chunks_exact(8)
                    .zip(short.chunks_exact(stride as usize))
                {
                    assert_eq!(&padded[..stride as usize], retained);
                }
            }
        }
        assert!(compact.next_training_batch(2, 8, 2, false)?.is_none());
        Ok(())
    }

    #[test]
    fn hnet_byte_batches_score_every_byte_and_keep_document_boundaries() -> io::Result<()> {
        let mut source = MAGIC.to_vec();
        source.extend(3_u32.to_le_bytes());
        for (data, eos) in [
            (&[0xc3, 0xa9, 0][..], true),
            (&[][..], true),
            (&[0xff, 0x0a][..], false),
        ] {
            source.extend((data.len() as u32).to_le_bytes());
            source.push(u8::from(eos));
            source.extend(data);
        }
        let mut docs = ByteDocuments::new(source.as_slice())?;
        let first = docs.next_batch(2, 3)?.unwrap();
        assert_eq!(first.inputs, [BYTE_BOS, 0xc3, 0xa9, 0, BYTE_BOS, BYTE_BOS]);
        assert_eq!(
            first.targets,
            [
                0xc3,
                0xa9,
                0,
                BYTE_EOS,
                BYTE_PADDING_TARGET,
                BYTE_PADDING_TARGET
            ]
        );
        assert_eq!(first.lengths, [3, 1]);
        assert_eq!((first.raw_bytes, first.scored_targets), (3, 4));
        let second = docs.next_batch(2, 3)?.unwrap();
        assert_eq!(
            second.inputs,
            [BYTE_BOS, BYTE_BOS, BYTE_BOS, BYTE_BOS, 0xff, BYTE_BOS]
        );
        assert_eq!(
            second.targets,
            [
                BYTE_EOS,
                BYTE_PADDING_TARGET,
                BYTE_PADDING_TARGET,
                0xff,
                0x0a,
                BYTE_PADDING_TARGET
            ]
        );
        assert_eq!(second.lengths, [1, 2]);
        assert_eq!((second.raw_bytes, second.scored_targets), (2, 3));
        assert!(docs.next_batch(2, 3)?.is_none());
        Ok(())
    }

    #[test]
    fn hnet_holdout_windows_replay_context_and_score_new_targets_once() -> io::Result<()> {
        let mut source = MAGIC.to_vec();
        source.extend(3_u32.to_le_bytes());
        for (bytes, eos) in [
            (&[10, 11, 12, 13, 14, 15, 16, 17][..], true),
            (&[20, 21, 22, 23][..], true),
            (&[0xff, 31, 32][..], false),
        ] {
            source.extend((bytes.len() as u32).to_le_bytes());
            source.push(u8::from(eos));
            source.extend(bytes);
        }
        let mut documents = ByteDocuments::new(source.as_slice())?;
        let mut compact = ByteDocuments::new(source.as_slice())?;
        let pad = BYTE_PADDING_TARGET;
        let expected = [
            (
                [BYTE_BOS, 10, 11, 12, 11, 12, 13, 14],
                [10, 11, 12, 13, pad, pad, 14, 15],
                [4, 4],
                6,
                6,
            ),
            (
                [13, 14, 15, 16, 14, 15, 16, 17],
                [pad, pad, 16, 17, pad, pad, pad, BYTE_EOS],
                [4, 4],
                2,
                3,
            ),
            (
                [BYTE_BOS, 20, 21, 22, 20, 21, 22, 23],
                [20, 21, 22, 23, pad, pad, pad, BYTE_EOS],
                [4, 4],
                4,
                5,
            ),
            (
                [
                    BYTE_BOS, 0xff, 31, BYTE_BOS, BYTE_BOS, BYTE_BOS, BYTE_BOS, BYTE_BOS,
                ],
                [0xff, 31, 32, pad, pad, pad, pad, pad],
                [3, 0],
                3,
                3,
            ),
        ];
        for (inputs, targets, lengths, bytes, scored) in expected {
            let batch = documents.next_holdout_batch(2, 4, 2, 4)?.unwrap();
            assert_eq!(batch.inputs, inputs);
            assert_eq!(batch.targets, targets);
            assert_eq!(batch.lengths, lengths);
            assert_eq!((batch.raw_bytes, batch.scored_targets), (bytes, scored));
            let short = compact.next_holdout_batch(2, 4, 2, 1)?.unwrap();
            let stride = lengths.iter().copied().max().unwrap() as usize;
            assert_eq!(short.stride as usize, stride);
            assert_eq!(short.lengths, lengths);
            assert_eq!((short.raw_bytes, short.scored_targets), (bytes, scored));
            for (full, trimmed) in [
                (inputs.as_slice(), &short.inputs),
                (targets.as_slice(), &short.targets),
            ] {
                for (padded_row, compact_row) in
                    full.chunks_exact(4).zip(trimmed.chunks_exact(stride))
                {
                    assert_eq!(&padded_row[..stride], compact_row);
                }
            }
        }
        assert!(documents.next_holdout_batch(2, 4, 2, 4)?.is_none());
        assert!(compact.next_holdout_batch(2, 4, 2, 1)?.is_none());
        Ok(())
    }
}
