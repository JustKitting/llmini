use crate::position::{DocumentLayout, PAD_POSITION};
use cuda_core::DeviceCopy;

pub(crate) const CAUSAL_ATTENTION_MAX_THREADS_PER_BLOCK: u32 = 128;
pub(crate) const CAUSAL_MAX_WARPS_PER_BLOCK: u32 = CAUSAL_ATTENTION_MAX_THREADS_PER_BLOCK / 32;
const CAUSAL_CHUNK_SIZE: u32 = 64;
const CAUSAL_DECAY_SCALE: f32 = 0.01;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CausalAttentionParams {
    pub row_count: u32,
    pub seq_len: u32,
    pub batch_size: u32,
    pub embedding_dim: u32,
    pub qkv_dim: u32,
    pub head_count: u32,
    pub head_dim: u32,
    pub attention_window: u32,
    pub(crate) packed_scores: u32,
    pub(crate) probability_band: u32,
    pub partial_key_offset: u32,
    pub scale: f32,
    pub stable_mask_gamma: f32,
    pub chunk_size: u32,
    pub decay_scale: f32,
    pub(crate) documents: DocumentLayout,
}

unsafe impl DeviceCopy for CausalAttentionParams {}

impl CausalAttentionParams {
    pub(crate) fn new(
        row_count: u32,
        seq_len: u32,
        batch_size: u32,
        embedding_dim: u32,
        qkv_dim: u32,
        head_count: u32,
        head_dim: u32,
    ) -> Self {
        Self {
            documents: DocumentLayout::default(),
            row_count,
            seq_len,
            batch_size,
            embedding_dim,
            qkv_dim,
            head_count,
            head_dim,
            attention_window: seq_len,
            packed_scores: 0,
            probability_band: 0,
            partial_key_offset: 0,
            scale: 1.0 / (head_dim as f32).sqrt(),
            stable_mask_gamma: 0.0,
            chunk_size: CAUSAL_CHUNK_SIZE,
            decay_scale: CAUSAL_DECAY_SCALE,
        }
    }

    pub(crate) fn with_attention_window(mut self, attention_window: u32) -> Self {
        assert!(
            attention_window > 0 && attention_window <= self.seq_len,
            "attention window must be in 1..=seq_len"
        );
        self.attention_window = attention_window;
        self
    }

    pub(crate) fn with_partial_key_offset(mut self, enabled: bool) -> Self {
        if enabled {
            assert!(
                self.head_dim.is_multiple_of(4),
                "partial key offset requires head_dim divisible by four"
            );
        }
        self.partial_key_offset = u32::from(enabled);
        self
    }

    pub(crate) fn with_stable_mask_gamma(mut self, gamma: f32) -> Self {
        assert!(
            gamma.is_finite() && gamma >= 0.0,
            "StableMask gamma must be finite and non-negative"
        );
        self.stable_mask_gamma = gamma;
        self
    }

    #[inline(always)]
    pub(crate) fn qk_score_index(&self, batch: u32, head: u32, query: u32, key: u32) -> usize {
        let band = if self.packed_scores == 0 {
            0
        } else {
            self.attention_window
        };
        crate::f16_tc_matmul::score_band::windowed_matrix_index(
            batch * self.head_count + head,
            self.seq_len,
            band,
            query,
            key,
        )
    }

    #[inline(always)]
    pub(crate) fn probability_index(&self, batch_head: u32, query: u32, key: u32) -> usize {
        crate::f16_tc_matmul::score_band::windowed_matrix_index(
            batch_head,
            self.seq_len,
            self.probability_band,
            query,
            key,
        )
    }

    #[inline(always)]
    pub(crate) fn key_offset_dim(&self, dim: u32) -> bool {
        if self.partial_key_offset == 0 {
            return false;
        }
        crate::position::key_offset_dim(dim, self.head_dim)
    }

    #[inline(always)]
    pub(crate) fn key_source_token(&self, token: u32, position: u32, dim: u32) -> u32 {
        if position > 0 && self.key_offset_dim(dim) {
            token - 1
        } else {
            token
        }
    }

    #[inline(always)]
    pub(crate) fn first_visible_key(&self, query: u32) -> u32 {
        let key_count = query + 1;
        if key_count > self.attention_window {
            key_count - self.attention_window
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn key_is_visible(&self, query: u32, key: u32) -> bool {
        key <= query && key >= self.first_visible_key(query)
    }

    #[inline(always)]
    pub(crate) fn document_row(&self, batch: u32, token: u32) -> (u32, u32) {
        self.documents.row(batch, token, self.seq_len)
    }

    #[inline(always)]
    pub(crate) fn document_key_is_visible(&self, batch: u32, query: u32, key: u32) -> bool {
        if !self.key_is_visible(query, key) {
            return false;
        }
        let (position, _) = self.document_row(batch, query);
        position != PAD_POSITION && query - key <= position
    }
}

#[cfg(test)]
mod tests {
    use super::CausalAttentionParams;

    fn params(window: u32) -> CausalAttentionParams {
        CausalAttentionParams::new(16, 16, 1, 64, 192, 1, 64).with_attention_window(window)
    }

    #[test]
    fn window_keeps_only_the_trailing_causal_keys() {
        let params = params(8);
        assert_eq!(params.first_visible_key(3), 0);
        assert_eq!(params.first_visible_key(7), 0);
        assert_eq!(params.first_visible_key(8), 1);
        assert_eq!(params.first_visible_key(15), 8);
        assert!(params.key_is_visible(15, 8));
        assert!(params.key_is_visible(15, 15));
        assert!(!params.key_is_visible(15, 7));
        assert!(!params.key_is_visible(15, 16));
    }

    #[test]
    fn partial_key_offset_shifts_only_the_middle_and_final_quarters() {
        let params = params(16).with_partial_key_offset(true);
        for dim in 0..64 {
            let shifted = if crate::position::STATIONARY_ROPE {
                dim >= 32
            } else {
                (16..32).contains(&dim) || (48..64).contains(&dim)
            };
            assert_eq!(params.key_offset_dim(dim), shifted, "dim={dim}");
            assert_eq!(
                params.key_source_token(0, 0, dim),
                0,
                "the first token must remain in-sequence"
            );
            assert_eq!(
                params.key_source_token(7, 7, dim),
                if shifted { 6 } else { 7 },
                "dim={dim}"
            );
        }
    }
}

#[path = "causal/kernels.rs"]
pub mod kernels;
#[path = "causal/launcher.rs"]
mod launcher;
pub use launcher::CausalAttentionArgs;
