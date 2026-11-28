use super::{input::Window, reference};
use serde_json::{Value, json};

// One-based prediction positions from Kapl et al., arXiv:2610.31421, Eq. 3.
const EARLY: (usize, usize) = (40, 60);
const LATE: (usize, usize) = (490, 510);
const POSITION_BIN: usize = 128;
const POSITION_BINS: usize = reference::CONTEXT / POSITION_BIN;
const _: () = assert!(reference::CONTEXT.is_multiple_of(POSITION_BIN));

#[derive(Default)]
pub(super) struct ContextLoss {
    documents: usize,
    early_nats: f64,
    late_nats: f64,
    position_nats: [f64; POSITION_BINS],
}

impl ContextLoss {
    pub(super) fn record(&mut self, window: &Window, losses: &[f32]) {
        if window.lo != 0 || window.hi != reference::CONTEXT {
            return;
        }
        let sum = |(first, last): (usize, usize)| {
            losses[first - 1..last]
                .iter()
                .map(|&loss| f64::from(loss))
                .sum::<f64>()
        };
        self.documents += 1;
        self.early_nats += sum(EARLY);
        self.late_nats += sum(LATE);
        for (total, positions) in self
            .position_nats
            .iter_mut()
            .zip(losses[..reference::CONTEXT].chunks_exact(POSITION_BIN))
        {
            *total += positions.iter().map(|&loss| f64::from(loss)).sum::<f64>();
        }
    }

    pub(super) fn report(&self) -> Option<Value> {
        if self.documents == 0 {
            return None;
        }
        let mean = |nats, (first, last): (usize, usize)| {
            nats / (self.documents * (last - first + 1)) as f64
        };
        let early = mean(self.early_nats, EARLY);
        let late = mean(self.late_nats, LATE);
        let position_bins: Vec<_> = self
            .position_nats
            .iter()
            .enumerate()
            .map(|(index, &nats)| {
                let pos = index * POSITION_BIN;
                json!({
                    "first_position": pos + 1,
                    "last_position": pos + POSITION_BIN,
                    "target_tokens": self.documents * POSITION_BIN,
                    "loss_sum_nats": nats,
                    "mean_nll": mean(nats, (pos + 1, pos + POSITION_BIN)),
                })
            })
            .collect();
        Some(json!({
            "documents": self.documents,
            "context_tokens": reference::CONTEXT,
            "early_positions_inclusive": EARLY,
            "late_positions_inclusive": LATE,
            "early_mean_nll": early,
            "late_mean_nll": late,
            "icl_score_nats": early - late,
            "position_bins": position_bins,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_both_position_ranges_on_the_same_full_document_prefixes() {
        let mut score = ContextLoss::default();
        let mut window = Window {
            ids: Vec::new(),
            lo: 0,
            hi: reference::CONTEXT - 1,
        };
        let mut losses = vec![99.0; reference::CONTEXT];
        score.record(&window, &losses);
        window.lo = reference::CONTEXT - reference::STRIDE;
        window.hi = reference::CONTEXT;
        score.record(&window, &losses);
        assert!(score.report().is_none());

        window.lo = 0;
        for scale in [1.0, 3.0] {
            losses.fill(scale);
            losses[39..60].fill(2.0 * scale);
            losses[1024..1152].fill(4.0 * scale);
            score.record(&window, &losses);
        }
        let result = score.report().unwrap();
        assert_eq!(result["documents"], 2);
        assert_eq!(result["early_mean_nll"], 4.0);
        assert_eq!(result["late_mean_nll"], 2.0);
        assert_eq!(result["icl_score_nats"], 2.0);
        let bins = result["position_bins"].as_array().unwrap();
        assert_eq!(bins.len(), 16);
        assert_eq!(bins[0]["target_tokens"], 256);
        assert_eq!(bins[0]["loss_sum_nats"], 596.0);
        assert_eq!(bins[8]["first_position"], 1025);
        assert_eq!(bins[8]["last_position"], 1152);
        assert_eq!(bins[8]["mean_nll"], 8.0);
        assert_eq!(bins[15]["last_position"], 2048);
        assert_eq!(
            bins.iter()
                .map(|bin| bin["target_tokens"].as_u64().unwrap())
                .sum::<u64>(),
            4096
        );
    }
}
