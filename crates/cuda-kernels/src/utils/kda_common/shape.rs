use cuda_device::thread;

use crate::attention::CausalAttentionParams;

pub(crate) const KDA_MAX_HEAD_DIM: usize = 64;
pub(crate) const KDA_STATE_ELEMS: usize = KDA_MAX_HEAD_DIM * KDA_MAX_HEAD_DIM;
pub(crate) const KDA_DENOM_EPS: f32 = 1.0e-6;

#[inline(always)]
pub(crate) fn kda_tc_shape(params: &CausalAttentionParams) -> bool {
    params.head_dim == KDA_MAX_HEAD_DIM as u32 && params.chunk_size == KDA_MAX_HEAD_DIM as u32
}

#[inline(always)]
pub(crate) fn compact_elems(params: &CausalAttentionParams) -> u32 {
    params.batch_size * params.head_count * params.seq_len * params.head_dim
}

#[inline(always)]
pub(crate) fn batch_head(params: &CausalAttentionParams) -> u32 {
    params.batch_size * params.head_count
}

#[inline(always)]
pub(crate) fn chunk_count(params: &CausalAttentionParams) -> u32 {
    params.seq_len.div_ceil(params.chunk_size)
}

/// Maps a recurrence CTA to one head and one contiguous chunk range.
/// Segmented ranges are pairs of flattened (row, chunk) indices.
#[inline(always)]
pub(crate) fn recurrence_range(
    params: &CausalAttentionParams,
    chunks: u32,
    ranges: Option<&[u32]>,
) -> Option<(u32, u32, u32)> {
    let block = thread::blockIdx_x();
    if let Some(ranges) = ranges {
        let index = (block / params.head_count) as usize * 2;
        if index + 1 >= ranges.len() {
            return None;
        }
        let begin = ranges[index];
        let end = ranges[index + 1];
        let row = begin / chunks;
        let offset = row * chunks;
        if row >= params.batch_size || end <= begin || end - offset > chunks {
            return None;
        }
        let head = block % params.head_count;
        Some((row * params.head_count + head, begin - offset, end - offset))
    } else if block < batch_head(params) {
        Some((block, 0, chunks))
    } else {
        None
    }
}

#[inline(always)]
pub(crate) fn chunk_end_token(chunk: u32, params: &CausalAttentionParams) -> u32 {
    params.seq_len.min((chunk + 1) * params.chunk_size) - 1
}

#[inline(always)]
pub(crate) fn chunk_matrix_elems(params: &CausalAttentionParams) -> u32 {
    params.chunk_size * params.chunk_size
}

#[inline(always)]
pub(crate) fn state_elems(params: &CausalAttentionParams) -> u32 {
    params.head_dim * params.head_dim
}

#[inline(always)]
pub(crate) fn linear_thread_index(threads_per_block: u32, total: u32) -> Option<u32> {
    let index = thread::blockIdx_x() * threads_per_block + thread::threadIdx_x();
    if index < total { Some(index) } else { None }
}
