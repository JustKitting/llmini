use super::cta_tile::{CTA_M, CTA_N};

/// A query tile needs the visible key tiles and one boundary tile.
pub fn windowed_score_columns(sequence: u32, window: u32) -> u32 {
    sequence.min(window + CTA_N)
}

#[inline(always)]
pub(crate) fn windowed_score_first_key(query: u32, window: u32) -> u32 {
    (query / CTA_M * CTA_M).saturating_sub(window)
}

#[inline(always)]
pub(crate) fn windowed_matrix_index(
    batch_head: u32, sequence: u32, band_window: u32, query: u32, key: u32,
) -> usize {
    let row = batch_head as usize * sequence as usize + query as usize;
    if band_window == 0 {
        return row * sequence as usize + key as usize;
    }
    let columns = windowed_score_columns(sequence, band_window);
    let first = windowed_score_first_key(query, band_window);
    row * columns as usize + (key - first) as usize
}

/// A full-sized buffer retains the established dense layout. A shorter one
/// must contain the complete causal band, including its boundary tile.
pub(crate) fn matrix_band(batch_head: u32, sequence: u32, window: u32, len: usize) -> u32 {
    let rows = batch_head as usize * sequence as usize;
    if len >= rows * sequence as usize {
        return 0;
    }
    assert!(window < sequence);
    assert!(len >= rows * windowed_score_columns(sequence, window) as usize);
    window
}
