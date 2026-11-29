//! LIDAS and MIDAS layer ancestry with Prop-1 timing.

use crate::config::KIMI_FULL_ATTENTION_PERIOD as GROWTH;

const FULL_DEPTH_TAIL_PERCENT: u128 = 15;

/// Active stack layout shared by training, evaluation and checkpoint replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerLayout {
    pub depth: usize,
    pub inherit_block_policy: bool,
}

impl LayerLayout {
    pub const fn grown(depth: usize) -> Self {
        Self {
            depth,
            inherit_block_policy: true,
        }
    }

    /// Each insertion moves blocks by one original four-layer period.
    pub const fn source_slot(self, slot: usize) -> usize {
        if self.inherit_block_policy {
            slot % GROWTH
        } else {
            slot
        }
    }
}

impl From<usize> for LayerLayout {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            inherit_block_policy: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GrowthPlan {
    proportional_attempts: usize,
    stages: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrowthMethod {
    Lidas,
    Midas,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GrowthTransition {
    previous_depth: usize,
    insert_at: usize,
}

impl GrowthPlan {
    pub fn new(final_depth: usize, total_attempts: usize) -> Option<Self> {
        if final_depth < GROWTH || !final_depth.is_multiple_of(GROWTH) {
            return None;
        }
        let stages = final_depth / GROWTH;
        let weights = stages.checked_mul(stages + 1)? / 2;
        // Reserve the final training block for the complete model.
        // Very short runs still visit every stage.
        let tail = ((total_attempts as u128 * FULL_DEPTH_TAIL_PERCENT) / 100) as usize;
        let proportional_attempts = (total_attempts - tail).max(weights);
        // Guarantee at least one attempt at every depth.
        (total_attempts >= weights).then_some(Self {
            proportional_attempts,
            stages,
        })
    }

    /// Depth for the next batch, indexed by already attempted batches. Skipped
    /// updates consume a batch but do not reset or advance the optimizer clock.
    pub fn depth(&self, completed_attempts: usize) -> usize {
        let stages = (1..self.stages)
            .find(|&stage| completed_attempts < self.stage_end(stage))
            .unwrap_or(self.stages);
        stages * GROWTH
    }

    fn stage_end(&self, stage: usize) -> usize {
        let prefix = stage as u128 * (stage as u128 + 1) / 2;
        let total = self.stages as u128 * (self.stages as u128 + 1) / 2;
        (self.proportional_attempts as u128 * prefix / total) as usize
    }
}

impl GrowthTransition {
    pub fn new(previous_depth: usize, next_depth: usize, method: GrowthMethod) -> Option<Self> {
        if previous_depth < GROWTH
            || !previous_depth.is_multiple_of(GROWTH)
            || previous_depth.checked_add(GROWTH)? != next_depth
        {
            return None;
        }
        let insert_at = match method {
            GrowthMethod::Lidas => next_depth / 2,
            // Insert after the middle complete block (the earlier middle block at even depth).
            GrowthMethod::Midas => (previous_depth / GROWTH).div_ceil(2) * GROWTH,
        };
        Some(Self {
            previous_depth,
            insert_at,
        })
    }

    pub fn depth(self) -> usize {
        self.previous_depth + GROWTH
    }

    /// Yields source and destination slots in safe in-place copy order. The
    /// existing suffix must move before the new copies overwrite those slots.
    pub fn copies(self) -> impl Iterator<Item = (usize, usize)> {
        (self.insert_at..self.depth())
            .rev()
            .map(|destination| (destination - GROWTH, destination))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uses_full_attention;

    #[test]
    fn experiment_budgets_reserve_the_full_depth_tail() {
        for (attempts, transitions, expected_applications) in [
            (15_000, [1_275, 3_825, 7_650], 189_000),
            (20_000, [1_700, 5_100, 10_200], 252_000),
        ] {
            let plan = GrowthPlan::new(16, attempts).unwrap();
            assert_eq!(plan.depth(0), 4);
            for (index, attempt) in transitions.into_iter().enumerate() {
                let old_depth = (index + 1) * 4;
                assert_eq!(plan.depth(attempt - 1), old_depth);
                assert_eq!(plan.depth(attempt), old_depth + 4);
            }
            assert_eq!(plan.depth(attempts), 16);
            let applications: usize = (0..attempts).map(|attempt| plan.depth(attempt)).sum();
            assert_eq!(applications, expected_applications);
        }
    }

    #[test]
    fn copied_blocks_keep_their_source_policy_at_each_stage() {
        let mut slots: Vec<_> = (0..GROWTH).collect();
        for depth in (GROWTH * 2..=GROWTH * 4).step_by(GROWTH) {
            let transition = GrowthTransition::new(slots.len(), depth, GrowthMethod::Lidas).unwrap();
            slots.resize(depth, usize::MAX);
            for (source, destination) in transition.copies() {
                slots[destination] = slots[source];
            }
            let layout = LayerLayout::grown(depth);
            for (slot, &source) in slots.iter().enumerate() {
                assert_eq!(layout.source_slot(slot), source);
                assert_eq!(uses_full_attention(slot), uses_full_attention(source));
            }
        }
        let grown = LayerLayout::grown(GROWTH * 4).source_slot(GROWTH);
        let fixed = LayerLayout::from(GROWTH * 4).source_slot(GROWTH);
        assert_eq!(grown, 0);
        assert_eq!(fixed, GROWTH);
        assert_eq!(crate::layer_norm_scale(grown), crate::layer_norm_scale(0));
        assert!(!crate::uses_block_topk_mlp(grown));
        assert!(crate::uses_block_topk_mlp(fixed));
    }

    #[test]
    fn in_place_insertion_preserves_the_suffix_and_the_attention_kind() {
        for (method, old, expected) in [
            (GrowthMethod::Lidas, 4, vec![0, 1, 2, 3, 0, 1, 2, 3]),
            (GrowthMethod::Lidas, 8, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]),
            (GrowthMethod::Lidas, 12, vec![0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]),
            (GrowthMethod::Midas, 4, vec![0, 1, 2, 3, 0, 1, 2, 3]),
            (GrowthMethod::Midas, 8, vec![0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]),
            (GrowthMethod::Midas, 12, vec![0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]),
        ] {
            let mut slots: Vec<_> = (0..old).collect();
            slots.resize(old + GROWTH, usize::MAX);
            let insertion = GrowthTransition::new(old, slots.len(), method).unwrap();
            for (source, destination) in insertion.copies() {
                assert_eq!(
                    uses_full_attention(source),
                    uses_full_attention(destination)
                );
                slots[destination] = slots[source];
            }
            assert_eq!(slots, expected);
        }
    }
}
