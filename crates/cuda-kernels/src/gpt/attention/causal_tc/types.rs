use cuda_core::{CudaStream, DeviceBuffer, DriverError};

use crate::attention::CausalAttentionParams;
use crate::f16_tc_matmul::F16TcMatmulModule;
use crate::kda_launch::KDA_HEAD_DIM;
use crate::nvfp4::Nvfp4DeviceTensor;

const INVALID_RANGE: DriverError = DriverError(1);

/// A complete, ordered partition of the physical batch into independent KDA
/// recurrences. Ranges are half-open and expressed in flattened 64-token chunks.
pub struct KdaSequenceRanges {
    chunks: DeviceBuffer<u32>,
    batch: u32,
    sequence: u32,
}

impl KdaSequenceRanges {
    /// Partition native chunks at every aligned document start, including the
    /// padding between documents in the preceding recurrence.
    pub fn from_document_spans(
        stream: &CudaStream,
        batch: u32,
        sequence: u32,
        spans: &[[u32; 2]],
    ) -> Result<Self, DriverError> {
        let rows = batch
            .checked_mul(sequence)
            .filter(|&size| size > 0)
            .ok_or(INVALID_RANGE)?;
        if !sequence.is_multiple_of(KDA_HEAD_DIM) {
            return Err(INVALID_RANGE);
        }
        let mut ranges = Vec::with_capacity(spans.len() + batch as usize);
        let mut previous_end = 0;
        let mut spans = spans.iter().peekable();
        for row in 0..batch {
            let row_start = row * sequence;
            let row_end = row_start + sequence;
            let mut begin = row_start;
            while let Some(&&[start, end]) = spans.peek() {
                if start >= row_end {
                    break;
                }
                if start < begin
                    || start < previous_end
                    || !start.is_multiple_of(KDA_HEAD_DIM)
                    || end <= start
                    || end > row_end
                {
                    return Err(INVALID_RANGE);
                }
                if start > begin {
                    ranges.push([begin / KDA_HEAD_DIM, start / KDA_HEAD_DIM]);
                }
                begin = start;
                previous_end = end;
                spans.next();
            }
            ranges.push([begin / KDA_HEAD_DIM, row_end / KDA_HEAD_DIM]);
        }
        if spans.next().is_some() || previous_end > rows {
            return Err(INVALID_RANGE);
        }
        Self::from_host(stream, batch, sequence, &ranges)
    }

    pub fn from_host(
        stream: &CudaStream,
        batch: u32,
        sequence: u32,
        ranges: &[[u32; 2]],
    ) -> Result<Self, DriverError> {
        if batch == 0 || sequence == 0 || !sequence.is_multiple_of(KDA_HEAD_DIM) {
            return Err(INVALID_RANGE);
        }
        let row_chunks = sequence / KDA_HEAD_DIM;
        let total_chunks = batch.checked_mul(row_chunks).ok_or(INVALID_RANGE)?;
        let mut next = 0;
        for &[begin, end] in ranges {
            if begin != next
                || end <= begin
                || end > total_chunks
                || begin / row_chunks != (end - 1) / row_chunks
            {
                return Err(INVALID_RANGE);
            }
            next = end;
        }
        if next != total_chunks {
            return Err(INVALID_RANGE);
        }
        let chunks = DeviceBuffer::from_host(stream, ranges.as_flattened())?;
        stream.synchronize()?;
        Ok(Self {
            chunks,
            batch,
            sequence,
        })
    }

    pub(crate) fn dispatch(
        &self,
        batch: u32,
        sequence: u32,
        heads: u32,
    ) -> Result<(u32, &DeviceBuffer<u32>), DriverError> {
        if self.batch != batch || self.sequence != sequence || heads == 0 {
            return Err(INVALID_RANGE);
        }
        let ranges = u32::try_from(self.chunks.len() / 2).map_err(|_| INVALID_RANGE)?;
        let blocks = ranges.checked_mul(heads).ok_or(INVALID_RANGE)?;
        Ok((blocks, &self.chunks))
    }
}

pub struct CausalAttentionTcScratch<'a> {
    pub q: &'a mut DeviceBuffer<f32>,
    pub k: &'a mut DeviceBuffer<f32>,
    pub v: &'a mut DeviceBuffer<f32>,
    pub scores: &'a mut DeviceBuffer<f32>,
    pub probs: &'a mut DeviceBuffer<f32>,
    pub probs_half: &'a mut DeviceBuffer<u16>,
    pub compact_out: &'a mut DeviceBuffer<f32>,
    pub chunk_states: &'a mut DeviceBuffer<u16>,
}

pub struct CausalAttentionTcArgs<'a, 'scratch, 'out> {
    pub stream: &'a CudaStream,
    pub tc_module: &'a F16TcMatmulModule,
    pub qkv: &'a DeviceBuffer<f32>,
    pub qk_scale: Nvfp4DeviceTensor<'a>,
    pub out: &'out mut DeviceBuffer<f32>,
    pub qkv_f16: Option<&'out mut DeviceBuffer<u16>>,
    pub attention_out_f16: Option<&'out mut DeviceBuffer<u16>>,
    pub forward_probs_f16: Option<&'out mut DeviceBuffer<u16>>,
    pub kda_v_new: Option<&'out mut DeviceBuffer<u16>>,
    pub kda_akk_inv: Option<&'out mut DeviceBuffer<u16>>,
    pub kda_w: Option<&'out mut DeviceBuffer<u16>>,
    pub kda_aqk: Option<&'out mut DeviceBuffer<u16>>,
    pub log_sum_exp: &'out mut DeviceBuffer<f32>,
    pub scratch: CausalAttentionTcScratch<'scratch>,
    pub row_count: u32,
    pub seq_len: u32,
    pub batch_size: u32,
    pub embedding_dim: u32,
    pub qkv_dim: u32,
    pub head_count: u32,
    pub head_dim: u32,
    pub attention_window: u32,
    pub partial_key_offset: bool,
    pub selective_attention: bool,
    pub stable_mask_gamma: f32,
}

impl CausalAttentionTcArgs<'_, '_, '_> {
    pub(super) fn params(&self) -> CausalAttentionParams {
        CausalAttentionParams::new(
            self.row_count,
            self.seq_len,
            self.batch_size,
            self.embedding_dim,
            self.qkv_dim,
            self.head_count,
            self.head_dim,
        )
        .with_attention_window(self.attention_window)
        .with_partial_key_offset(self.partial_key_offset)
        .with_stable_mask_gamma(self.stable_mask_gamma)
    }
}

impl<'a> CausalAttentionTcScratch<'a> {
    pub fn reborrow(&mut self) -> CausalAttentionTcScratch<'_> {
        CausalAttentionTcScratch {
            q: self.q,
            k: self.k,
            v: self.v,
            scores: self.scores,
            probs: self.probs,
            probs_half: self.probs_half,
            compact_out: self.compact_out,
            chunk_states: self.chunk_states,
        }
    }
}
