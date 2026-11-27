use super::cta_tile::{CTA_M, CTA_N};

/// A query tile needs the visible key tiles and one boundary tile.
pub fn windowed_score_columns(sequence: u32, window: u32) -> u32 {
    sequence.min(window + CTA_N)
}

#[inline(always)]
pub(crate) fn windowed_score_first_key(query: u32, window: u32) -> u32 {
    (query / CTA_M * CTA_M).saturating_sub(window)
}
