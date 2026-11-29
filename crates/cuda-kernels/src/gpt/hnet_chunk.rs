//! H-Net causal selection, smoothing and expansion (arXiv:2507.07955, §2.2).
use cuda_device::{DisjointSlice, cuda_module, kernel, thread, warp};

use crate::f16_tc_matmul::convert::{cvt_f32_f16, cvt_rn_f16_f32};
use crate::nvfp4::nvfp4_vector_value;
use crate::position::document_position;
use crate::warp_reduce::warp_sum_f32;

pub(crate) const INVALID: u32 = u32::MAX;
const EMA_MIN_PROBABILITY: f32 = 1.0e-4;
const EMA_MAX_PROBABILITY: f32 = 1.0 - EMA_MIN_PROBABILITY;

#[inline(always)]
fn inner_valid(layout: &[u32], row: u32, stride: u32, map_stride: u32) -> bool {
    let sequence = row / stride;
    let position = row % stride;
    if map_stride == 0 {
        position < layout[sequence as usize]
    } else {
        layout[(sequence * map_stride + position) as usize] != INVALID
    }
}

#[inline(always)]
fn ema_probability(raw: f32) -> (f32, bool) {
    let bounded = if raw < EMA_MIN_PROBABILITY {
        EMA_MIN_PROBABILITY
    } else if raw > EMA_MAX_PROBABILITY {
        EMA_MAX_PROBABILITY
    } else {
        raw
    };
    (bounded, bounded == raw)
}

#[inline(always)]
fn causal_layout(
    valid: u32,
    mut probability: impl FnMut(u32) -> f32,
    mut write: impl FnMut(u32, u32, bool),
) -> u32 {
    let mut count = 0;
    for row in 0..valid {
        // Force sequence starts. At a tie, the released router's argmax
        // chooses the first class (continuation).
        let boundary = row == 0 || probability(row) > 0.5;
        if boundary {
            count += 1;
        }
        write(row, count - 1, boundary);
    }
    count
}

#[cuda_module]
pub mod kernels {
    use super::*;

    #[kernel]
    pub fn hnet_decoder_input_kernel(
        smoothed: &[u16],
        row_to_chunk: &[u32],
        projected_skip: &[f32],
        bias_bytes: &[u8],
        bias_scales: &[u8],
        bias_global: &[f32],
        mut input: DisjointSlice<f32>,
        values: u32,
        outer_stride: u32,
        inner_stride: u32,
        width: u32,
    ) {
        let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if i < values {
            let row = i / width;
            let chunk = row_to_chunk[row as usize];
            let column = i % width;
            let i = i as usize;
            let value = if chunk != INVALID {
                let sequence = row / outer_stride;
                let restored = ((sequence * inner_stride + chunk) * width + column) as usize;
                let bias =
                    nvfp4_vector_value(bias_bytes, bias_scales, bias_global[0], column as usize);
                cvt_f32_f16(smoothed[restored]) + (projected_skip[i] + bias)
            } else {
                0.0
            };
            unsafe { *input.get_unchecked_mut(i) = value };
        }
    }

    #[kernel]
    pub fn hnet_decoder_input_adjoint_kernel(
        row_to_chunk: &[u32],
        mut gradient: DisjointSlice<f32>,
        values: u32,
        width: u32,
    ) {
        let i = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        let row = i / width;
        if i < values && row_to_chunk[row as usize] == INVALID {
            unsafe { *gradient.get_unchecked_mut(i as usize) = 0.0 };
        }
    }

    #[kernel]
    pub fn hnet_inner_to_residual_kernel(
        represented: &[u16],
        learned_padding: &[u16],
        layout: &[u32],
        mut residual: DisjointSlice<f32>,
        values: u32,
        stride: u32,
        outer_width: u32,
        inner_width: u32,
        map_stride: u32,
    ) {
        let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if index < values {
            let row = index / inner_width;
            let column = index % inner_width;
            let valid = inner_valid(layout, row, stride, map_stride);
            let value = if valid {
                let bits = if column < outer_width {
                    represented[(row * outer_width + column) as usize]
                } else {
                    learned_padding[(column - outer_width) as usize]
                };
                cvt_f32_f16(bits)
            } else {
                0.0
            };
            unsafe { *residual.get_unchecked_mut(index as usize) = value };
        }
    }

    #[kernel]
    pub fn hnet_residual_to_inner_kernel(
        residual: &[f32],
        layout: &[u32],
        mut represented: DisjointSlice<u16>,
        values: u32,
        stride: u32,
        outer_width: u32,
        inner_width: u32,
        map_stride: u32,
    ) {
        let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if index < values {
            let row = index / outer_width;
            let column = index % outer_width;
            let valid = inner_valid(layout, row, stride, map_stride);
            let value = if valid {
                cvt_rn_f16_f32(residual[(row * inner_width + column) as usize])
            } else {
                0
            };
            unsafe { *represented.get_unchecked_mut(index as usize) = value };
        }
    }

    #[kernel]
    pub fn hnet_widen_output_adjoint_kernel(
        d_represented: &[f32],
        layout: &[u32],
        mut d_residual: DisjointSlice<f32>,
        values: u32,
        stride: u32,
        outer_width: u32,
        inner_width: u32,
        map_stride: u32,
    ) {
        let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if index < values {
            let row = index / inner_width;
            let column = index % inner_width;
            let valid = inner_valid(layout, row, stride, map_stride);
            let value = if valid && column < outer_width {
                d_represented[(row * outer_width + column) as usize]
            } else {
                0.0
            };
            unsafe { *d_residual.get_unchecked_mut(index as usize) = value };
        }
    }

    #[kernel]
    pub fn hnet_split_input_adjoint_kernel(
        d_residual: &[f32],
        layout: &[u32],
        mut d_represented: DisjointSlice<f32>,
        values: u32,
        stride: u32,
        outer_width: u32,
        inner_width: u32,
        map_stride: u32,
    ) {
        let index = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if index < values {
            let row = index / outer_width;
            let column = index % outer_width;
            let valid = inner_valid(layout, row, stride, map_stride);
            let value = if valid {
                d_residual[(row * inner_width + column) as usize]
            } else {
                0.0
            };
            unsafe { *d_represented.get_unchecked_mut(index as usize) = value };
        }
    }

    #[kernel]
    pub fn hnet_padding_adjoint_kernel(
        d_residual: &[f32],
        layout: &[u32],
        mut d_padding: DisjointSlice<f32>,
        batch: u32,
        stride: u32,
        outer_width: u32,
        inner_width: u32,
        map_stride: u32,
    ) {
        let column = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if column >= inner_width - outer_width {
            return;
        }
        let mut gradient = 0.0;
        for sequence in 0..batch {
            let offset = (sequence * stride * inner_width + outer_width + column) as usize;
            let rows = if map_stride == 0 {
                layout[sequence as usize]
            } else {
                stride
            };
            for row in 0..rows {
                if map_stride == 0 || layout[(sequence * map_stride + row) as usize] != INVALID {
                    gradient += d_residual[offset + (row * inner_width) as usize];
                }
            }
        }
        unsafe { *d_padding.get_unchecked_mut(column as usize) = gradient };
    }

    /// Probabilities and indices have layout [batch, outer_stride]. The count
    /// is the actual inner length, including rows whose final chunk is partial.
    #[kernel]
    pub fn hnet_causal_layout_kernel(
        probability: &[u16],
        lengths: &[u32],
        mut row_to_chunk: DisjointSlice<u32>,
        mut chunk_to_row: DisjointSlice<u32>,
        mut counts: DisjointSlice<u32>,
        batch: u32,
        outer_stride: u32,
    ) {
        let sequence = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if sequence >= batch {
            return;
        }
        let valid = lengths[sequence as usize].min(outer_stride);
        let offset = sequence as usize * outer_stride as usize;
        let count = causal_layout(
            valid,
            |row| cvt_f32_f16(probability[offset + row as usize]),
            |row, chunk, boundary| unsafe {
                *row_to_chunk.get_unchecked_mut(offset + row as usize) = chunk;
                if boundary {
                    *chunk_to_row.get_unchecked_mut(offset + chunk as usize) = row;
                }
            },
        );
        unsafe {
            *counts.get_unchecked_mut(sequence as usize) = count;
            for row in valid..outer_stride {
                *row_to_chunk.get_unchecked_mut(offset + row as usize) = INVALID;
            }
            for chunk in count..outer_stride {
                *chunk_to_row.get_unchecked_mut(offset + chunk as usize) = INVALID;
            }
        }
    }

    /// Pack hard routes in the same physical batch row, with one independently
    /// aligned span of routed slots per document. Active inner spans omit padding.
    #[kernel]
    pub fn hnet_document_layout_kernel(
        probability: &[u16],
        outer_spans: &[u32],
        mut row_to_chunk: DisjointSlice<u32>,
        mut chunk_to_row: DisjointSlice<u32>,
        mut inner_spans: DisjointSlice<u32>,
        mut row_counts: DisjointSlice<u32>,
        mut selected_counts: DisjointSlice<u32>,
        batch: u32,
        outer_stride: u32,
        inner_map_stride: u32,
        alignment: u32,
    ) {
        let row = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        if row >= batch {
            return;
        }
        let start = (row * outer_stride) as usize;
        let end = start + outer_stride as usize;
        let map = (row * inner_map_stride) as usize;
        // Write holes and the tail as we visit them. Each physical row has a
        // single writer, and each descriptor belongs to that same writer.
        let mut outer_next = start;
        let mut inner_next = 0u32;
        let mut selected = 0u32;
        for entry in 0..outer_spans.len() / 2 {
            let lo = outer_spans[entry * 2] as usize;
            if lo < start {
                continue;
            }
            if lo >= end {
                break;
            }
            let hi = outer_spans[entry * 2 + 1] as usize;
            for gap in outer_next..lo {
                unsafe { *row_to_chunk.get_unchecked_mut(gap) = INVALID };
            }
            let first = inner_next;
            let count = causal_layout(
                (hi - lo) as u32,
                |pos| cvt_f32_f16(probability[lo + pos as usize]),
                |pos, chunk, boundary| unsafe {
                    let chunk = first + chunk;
                    let outer = lo + pos as usize;
                    *row_to_chunk.get_unchecked_mut(outer) = chunk;
                    if boundary {
                        *chunk_to_row.get_unchecked_mut(map + chunk as usize) =
                            (outer - start) as u32;
                    }
                },
            );
            let active_end = first + count;
            inner_next = active_end.next_multiple_of(alignment);
            for gap in active_end..inner_next {
                unsafe { *chunk_to_row.get_unchecked_mut(map + gap as usize) = INVALID };
            }
            unsafe {
                *inner_spans.get_unchecked_mut(entry * 2) = first;
                *inner_spans.get_unchecked_mut(entry * 2 + 1) = active_end;
            }
            selected += count;
            outer_next = hi;
        }
        for gap in outer_next..end {
            unsafe { *row_to_chunk.get_unchecked_mut(gap) = INVALID };
        }
        for gap in map + inner_next as usize..map + inner_map_stride as usize {
            unsafe { *chunk_to_row.get_unchecked_mut(gap) = INVALID };
        }
        unsafe {
            *row_counts.get_unchecked_mut(row as usize) = inner_next;
            *selected_counts.get_unchecked_mut(row as usize) = selected;
        }
    }

    /// Gather selected encoder rows without re-encoding their FP16 values.
    /// inner_stride is the maximum of the returned counts for this batch.
    #[kernel]
    pub fn hnet_gather_chunk_kernel(
        encoded: &[u16],
        chunk_to_row: &[u32],
        mut chunks: DisjointSlice<u16>,
        batch: u32,
        outer_stride: u32,
        inner_stride: u32,
        inner_map_stride: u32,
        features: u32,
    ) {
        let idx = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let inner_stride = inner_stride as usize;
        let outer_stride = outer_stride as usize;
        let features = features as usize;
        if idx >= batch as usize * inner_stride * features {
            return;
        }
        let sequence = idx / (inner_stride * features);
        let chunk = idx / features % inner_stride;
        let row = chunk_to_row[sequence * inner_map_stride as usize + chunk];
        let value = if row == INVALID {
            0
        } else {
            encoded[(sequence * outer_stride + row as usize) * features + idx % features]
        };
        unsafe { *chunks.get_unchecked_mut(idx) = value };
    }

    /// Transpose of the gather. Each selected outer row owns one chunk;
    /// the remaining outer rows receive their gradient from the residual path.
    #[kernel]
    pub fn hnet_gather_chunk_backward_kernel(
        d_chunks: &[f32],
        row_to_chunk: &[u32],
        chunk_to_row: &[u32],
        mut d_encoder: DisjointSlice<f32>,
        batch: u32,
        outer_stride: u32,
        inner_stride: u32,
        inner_map_stride: u32,
        features: u32,
    ) {
        let idx = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let outer_stride = outer_stride as usize;
        let features = features as usize;
        if idx >= batch as usize * outer_stride * features {
            return;
        }
        let row = idx / features;
        let sequence = row / outer_stride;
        let chunk = row_to_chunk[row];
        let gradient = if chunk != INVALID
            && chunk_to_row[sequence * inner_map_stride as usize + chunk as usize] as usize
                == row % outer_stride
        {
            d_chunks
                [(sequence * inner_stride as usize + chunk as usize) * features + idx % features]
        } else {
            0.0
        };
        unsafe { *d_encoder.get_unchecked_mut(idx) = gradient };
    }

    /// Smooth the inner model outputs using the selected boundary probabilities.
    /// Store the represented FP16 state at every hop, as for the outer tape.
    #[kernel]
    pub fn hnet_smooth_chunk_kernel(
        inner: &[u16],
        probability: &[u16],
        chunk_to_row: &[u32],
        counts: &[u32],
        mut smoothed: DisjointSlice<u16>,
        batch: u32,
        outer_stride: u32,
        inner_stride: u32,
        features: u32,
    ) {
        let idx = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let features = features as usize;
        if idx >= batch as usize * features {
            return;
        }
        let sequence = idx / features;
        let inner_stride = inner_stride as usize;
        let inner_offset = sequence * inner_stride * features + idx % features;
        let outer_offset = sequence * outer_stride as usize;
        let valid = counts[sequence] as usize;
        let mut previous = 0;
        for chunk in 0..valid {
            let index = inner_offset + chunk * features;
            let row = chunk_to_row[outer_offset + chunk] as usize;
            let (p, _) = ema_probability(cvt_f32_f16(probability[outer_offset + row]));
            let next =
                cvt_rn_f16_f32(p * cvt_f32_f16(inner[index]) + (1.0 - p) * cvt_f32_f16(previous));
            unsafe { *smoothed.get_unchecked_mut(index) = next };
            previous = next;
        }
        for chunk in valid..inner_stride {
            unsafe { *smoothed.get_unchecked_mut(inner_offset + chunk * features) = 0 };
        }
    }

    #[kernel]
    pub fn hnet_smooth_documents_kernel(
        inner: &[u16],
        probability: &[u16],
        chunk_to_row: &[u32],
        outer_spans: &[u32],
        inner_spans: &[u32],
        mut smoothed: DisjointSlice<u16>,
        outer_stride: u32,
        inner_stride: u32,
        inner_map_stride: u32,
        features: u32,
    ) {
        let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let width = features as usize;
        let entry = (i / width) * 2;
        if entry >= inner_spans.len() {
            return;
        }
        let stride = outer_stride as usize;
        let sequence = outer_spans[entry] as usize / stride;
        let outer = sequence * stride;
        let map = sequence * inner_map_stride as usize;
        let inner_base = sequence * inner_stride as usize * width + i % width;
        let mut previous = 0;
        for chunk in inner_spans[entry] as usize..inner_spans[entry + 1] as usize {
            let index = inner_base + chunk * width;
            let row = chunk_to_row[map + chunk] as usize;
            let (p, _) = ema_probability(cvt_f32_f16(probability[outer + row]));
            let value =
                cvt_rn_f16_f32(p * cvt_f32_f16(inner[index]) + (1.0 - p) * cvt_f32_f16(previous));
            unsafe { *smoothed.get_unchecked_mut(index) = value };
            previous = value;
        }
    }

    /// Backpropagate repeat and EMA. Each lane owns one feature and visits
    /// each outer row once. The local EMA adjoint is reused by the router.
    #[kernel]
    pub fn hnet_smooth_chunk_backward_kernel(
        d_decoder_input: &[f32],
        probability: &[u16],
        chunk_to_row: &[u32],
        counts: &[u32],
        lengths: &[u32],
        mut d_smoothed: DisjointSlice<f32>,
        mut d_inner: DisjointSlice<f32>,
        batch: u32,
        outer_stride: u32,
        inner_stride: u32,
        features: u32,
    ) {
        let idx = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let features = features as usize;
        if idx >= batch as usize * features {
            return;
        }
        let sequence = idx / features;
        let inner_stride = inner_stride as usize;
        let inner_offset = sequence * inner_stride * features + idx % features;
        let outer_offset = sequence * outer_stride as usize;
        let valid = counts[sequence] as usize;
        let mut end = lengths[sequence].min(outer_stride) as usize;
        let mut carry = 0.0;
        for chunk in (0..valid).rev() {
            let row = chunk_to_row[outer_offset + chunk] as usize;
            let mut adjoint = carry;
            for pos in row..end {
                adjoint += d_decoder_input[(outer_offset + pos) * features + idx % features];
            }
            let (p, _) = ema_probability(cvt_f32_f16(probability[outer_offset + row]));
            let index = inner_offset + chunk * features;
            unsafe {
                *d_smoothed.get_unchecked_mut(index) = adjoint;
                *d_inner.get_unchecked_mut(index) = p * adjoint;
            }
            carry = (1.0 - p) * adjoint;
            end = row;
        }
        for chunk in valid..inner_stride {
            let index = inner_offset + chunk * features;
            unsafe {
                *d_smoothed.get_unchecked_mut(index) = 0.0;
                *d_inner.get_unchecked_mut(index) = 0.0;
            }
        }
    }

    #[kernel]
    pub fn hnet_smooth_documents_backward_kernel(
        d_decoder_input: &[f32],
        probability: &[u16],
        chunk_to_row: &[u32],
        outer_spans: &[u32],
        inner_spans: &[u32],
        mut d_smoothed: DisjointSlice<f32>,
        mut d_inner: DisjointSlice<f32>,
        outer_stride: u32,
        inner_stride: u32,
        inner_map_stride: u32,
        features: u32,
    ) {
        let i = (thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x()) as usize;
        let width = features as usize;
        let entry = (i / width) * 2;
        if entry >= inner_spans.len() {
            return;
        }
        let stride = outer_stride as usize;
        let sequence = outer_spans[entry] as usize / stride;
        let outer = sequence * stride;
        let map = sequence * inner_map_stride as usize;
        let inner_base = sequence * inner_stride as usize * width + i % width;
        let mut end = outer_spans[entry + 1] as usize - outer;
        let mut carry = 0.0;
        for chunk in (inner_spans[entry] as usize..inner_spans[entry + 1] as usize).rev() {
            let row = chunk_to_row[map + chunk] as usize;
            let mut adjoint = carry;
            for pos in row..end {
                adjoint += d_decoder_input[(outer + pos) * width + i % width];
            }
            let (p, _) = ema_probability(cvt_f32_f16(probability[outer + row]));
            let index = inner_base + chunk * width;
            unsafe {
                *d_smoothed.get_unchecked_mut(index) = adjoint;
                *d_inner.get_unchecked_mut(index) = p * adjoint;
            }
            carry = (1.0 - p) * adjoint;
            end = row;
        }
    }

    /// Probability VJP from both confidence STE and the represented EMA.
    /// Launch with a whole number of warps per block, one warp per outer row.
    #[kernel]
    pub fn hnet_lift_probability_backward_kernel(
        d_decoder_input: &[f32],
        inner: &[u16],
        smoothed: &[u16],
        d_smoothed: &[f32],
        probability: &[u16],
        row_to_chunk: &[u32],
        chunk_to_row: &[u32],
        layout: &[u32],
        mut d_probability: DisjointSlice<f32>,
        batch: u32,
        outer_stride: u32,
        inner_stride: u32,
        inner_map_stride: u32,
        features: u32,
        segmented: bool,
    ) {
        let thread = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        let lane = warp::lane_id() as usize;
        let row = (thread / 32) as usize;
        let outer_stride = outer_stride as usize;
        if row >= batch as usize * outer_stride {
            return;
        }
        let chunk = row_to_chunk[row];
        let position = row % outer_stride;
        let mut adjoint = 0.0;
        if position != 0
            && chunk != INVALID
            && (!segmented || document_position(layout, row as u32) != 0)
        {
            let sequence = row / outer_stride;
            let chunk = chunk as usize;
            let is_boundary =
                chunk_to_row[sequence * inner_map_stride as usize + chunk] as usize == position;
            let (_, ema_accepts_adjoint) = ema_probability(cvt_f32_f16(probability[row]));
            let features = features as usize;
            let chunk_offset = (sequence * inner_stride as usize + chunk) * features;
            let direction = if is_boundary { 1.0 } else { -1.0 };
            for feature in (lane..features).step_by(32) {
                let index = chunk_offset + feature;
                adjoint += direction
                    * d_decoder_input[row * features + feature]
                    * cvt_f32_f16(smoothed[index]);
                // Only the EMA uses a clamped probability. The confidence
                // straight-through gradient still uses the raw probability.
                if is_boundary && ema_accepts_adjoint {
                    let previous = cvt_f32_f16(smoothed[index - features]);
                    adjoint += d_smoothed[index] * (cvt_f32_f16(inner[index]) - previous);
                }
            }
        }
        let adjoint = warp_sum_f32(adjoint);
        if lane == 0 {
            unsafe { *d_probability.get_unchecked_mut(row) = adjoint };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_clamps_only_the_ema_and_zeros_its_saturated_probability_adjoint() {
        assert_eq!(ema_probability(1.0), (1.0 - 1.0e-4, false));
        assert_eq!(ema_probability(0.0), (1.0e-4, false));
        assert_eq!(ema_probability(0.75), (0.75, true));
        assert_eq!(
            ema_probability(EMA_MAX_PROBABILITY),
            (EMA_MAX_PROBABILITY, true)
        );
        assert_eq!(
            ema_probability(EMA_MIN_PROBABILITY),
            (EMA_MIN_PROBABILITY, true)
        );
    }

    fn mapping(p: &[f32]) -> (Vec<u32>, Vec<u32>) {
        let mut selection = Vec::new();
        let mut lift = Vec::new();
        let count = causal_layout(
            p.len() as u32,
            |row| p[row as usize],
            |row, chunk, boundary| {
                lift.push(chunk);
                if boundary {
                    selection.push(row);
                }
            },
        );
        assert_eq!(selection.len(), count as usize);
        (selection, lift)
    }

    #[test]
    fn causal_selection_forces_first_and_continues_at_threshold_ties() {
        let p = [0.0, 0.4, 0.5, 0.5 + 1.0 / 2048.0, 0.9];
        assert_eq!(mapping(&p), (vec![0, 3, 4], vec![0, 0, 0, 1, 2]));
        assert_eq!(mapping(&[]), (vec![], vec![]));
        assert_eq!(mapping(&[0.2]), (vec![0], vec![0]));
    }

    #[test]
    fn later_probabilities_cannot_change_an_earlier_row() {
        let p = [0.0, 0.51, 0.1, 0.1, 0.51, 0.2];
        let (full, lift) = mapping(&p);
        for prefix in 0..=p.len() {
            let (selected, prefix_lift) = mapping(&p[..prefix]);
            assert_eq!(prefix_lift, lift[..prefix]);
            assert_eq!(
                selected,
                full.iter()
                    .copied()
                    .take_while(|&row| (row as usize) < prefix)
                    .collect::<Vec<_>>()
            );
        }
    }
}
