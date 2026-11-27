use super::{input::Window, reference};
use serde_json::{Value, json};

// One-based prediction positions from Kapl et al., arXiv:2610.31421, Eq. 3.
const EARLY: (usize, usize) = (40, 60);
const LATE: (usize, usize) = (490, 510);

#[derive(Default)]
pub(super) struct ContextLoss {
    documents: usize,
    early_nats: f64,
    late_nats: f64,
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
        Some(json!({
            "documents": self.documents,
            "context_tokens": reference::CONTEXT,
            "early_positions_inclusive": EARLY,
            "late_positions_inclusive": LATE,
            "early_mean_nll": early,
            "late_mean_nll": late,
            "icl_score_nats": early - late,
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
            losses[39..60].fill(2.0 * scale);
            losses[489..510].fill(scale);
            score.record(&window, &losses);
        }
        let result = score.report().unwrap();
        assert_eq!(result["documents"], 2);
        assert_eq!(result["early_mean_nll"], 4.0);
        assert_eq!(result["late_mean_nll"], 2.0);
        assert_eq!(result["icl_score_nats"], 2.0);
    }
}
