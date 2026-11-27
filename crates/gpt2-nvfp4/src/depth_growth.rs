//! LIDAS layer ancestry and Prop-1 timing for the four-layer hybrid cadence.

use crate::config::KIMI_FULL_ATTENTION_PERIOD as GROWTH;

const FULL_DEPTH_TAIL_PERCENT: u128 = 15;

/// Active stack layout shared by training, evaluation and checkpoint replay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LayerLayout {
    pub depth: usize,
    pub inherit_block_policy: bool,
    pub value_residual_lineage: bool,
}

impl LayerLayout {
    pub const fn grown(depth: usize) -> Self {
        Self {
            depth,
            inherit_block_policy: true,
            value_residual_lineage: false,
        }
    }

    pub const fn grown_with_value_residual_lineage(depth: usize) -> Self {
        Self {
            value_residual_lineage: true,
            ..Self::grown(depth)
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

    pub fn mixes_value_residual(self, slot: usize) -> bool {
        if !self.value_residual_lineage {
            return crate::config::uses_value_residual_at_depth(slot, self.depth);
        }
        slot < self.depth && self.grown_value_mixers()[slot]
    }

    fn grown_value_mixers(self) -> [bool; crate::GPT2_N_LAYER] {
        let mut mixers = [false; crate::GPT2_N_LAYER];
        for (slot, mix) in mixers[..GROWTH].iter_mut().enumerate() {
            *mix = crate::config::uses_value_residual_at_depth(slot, GROWTH);
        }
        for depth in (2 * GROWTH..=self.depth).step_by(GROWTH) {
            let previous = depth - GROWTH;
            let transition = GrowthTransition::new(previous, depth).expect("valid growth stage");
            for (source, destination) in transition.copies() {
                mixers[destination] = mixers[source];
            }

            // Surviving layers keep their connections. Spend the added mixer
            // budget on the new block, retaining inherited connections first.
            let mut remaining = 3 * depth / 8 - 3 * previous / 8;
            let inserted = &mut mixers[transition.insert_at..transition.insert_at + GROWTH];
            for mix in inserted.iter_mut().rev().filter(|mix| **mix) {
                *mix = remaining > 0;
                remaining -= usize::from(*mix);
            }
            for mix in inserted
                .iter_mut()
                .rev()
                .filter(|mix| !**mix)
                .take(remaining)
            {
                *mix = true;
            }
        }
        mixers
    }
}

impl From<usize> for LayerLayout {
    fn from(depth: usize) -> Self {
        Self {
            depth,
            inherit_block_policy: false,
            value_residual_lineage: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GrowthPlan {
    proportional_attempts: usize,
    stages: usize,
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
    pub fn new(previous_depth: usize, next_depth: usize) -> Option<Self> {
        if previous_depth < GROWTH
            || !previous_depth.is_multiple_of(GROWTH)
            || previous_depth.checked_add(GROWTH)? != next_depth
        {
            return None;
        }
        let insert_at = (previous_depth + GROWTH) / 2;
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
    fn value_residual_growth_preserves_surviving_connections_and_the_mixer_budget() {
        let mut previous = LayerLayout::grown_with_value_residual_lineage(GROWTH);
        for depth in (GROWTH..=crate::GPT2_N_LAYER).step_by(GROWTH) {
            let current = LayerLayout::grown_with_value_residual_lineage(depth);
            let active = (0..depth)
                .filter(|&slot| current.mixes_value_residual(slot))
                .collect::<Vec<_>>();
            assert_eq!(active.len(), 3 * depth / 8);
            assert_ne!(active.first(), Some(&0));
            assert_eq!(active.last(), Some(&(depth - 1)));
            if let Some(transition) = GrowthTransition::new(previous.depth, depth) {
                for old in 0..previous.depth {
                    let new = old + usize::from(old >= transition.insert_at) * GROWTH;
                    assert_eq!(
                        current.mixes_value_residual(new),
                        previous.mixes_value_residual(old)
                    );
                }
            }
            match depth {
                4 => assert_eq!(active, [3]),
                8 => assert_eq!(active, [3, 6, 7]),
                12 => assert_eq!(active, [3, 7, 10, 11]),
                16 => assert_eq!(active, [3, 7, 10, 11, 14, 15]),
                _ => {}
            }
            previous = current;
        }
    }

    #[test]
    fn twenty_thousand_attempts_reserve_the_full_depth_tail() {
        let plan = GrowthPlan::new(16, 20_000).unwrap();
        for (attempt, depth) in [
            (0, 4),
            (1_699, 4),
            (1_700, 8),
            (5_099, 8),
            (5_100, 12),
            (10_199, 12),
            (10_200, 16),
            (17_000, 16),
            (20_000, 16),
        ] {
            assert_eq!(plan.depth(attempt), depth);
        }
        let applications: usize = (0..20_000).map(|attempt| plan.depth(attempt)).sum();
        assert_eq!(applications, 252_000);
    }

    #[test]
    fn copied_blocks_keep_their_source_policy_at_each_stage() {
        let mut slots: Vec<_> = (0..GROWTH).collect();
        for depth in (GROWTH * 2..=GROWTH * 4).step_by(GROWTH) {
            let transition = GrowthTransition::new(slots.len(), depth).unwrap();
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
        for (old, expected) in [
            (4, vec![0, 1, 2, 3, 0, 1, 2, 3]),
            (8, vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]),
            (12, vec![0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]),
        ] {
            let mut slots: Vec<_> = (0..old).collect();
            slots.resize(old + GROWTH, usize::MAX);
            let insertion = GrowthTransition::new(old, slots.len()).unwrap();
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
