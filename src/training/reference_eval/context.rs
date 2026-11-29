use super::{input::Window, reference};
use serde_json::{Value, json};

// One-based prediction positions from Kapl et al., arXiv:2610.31421, Eq. 3.
const EARLY: (usize, usize) = (40, 60);
const LATE: (usize, usize) = (490, 510);
const POSITION_BINS: usize = reference::CONTEXT.ilog2() as usize;

// Appendix B.2 groups positions 1–2, 3–4, 5–8, through the context limit.
fn position_bounds(bin: usize) -> (usize, usize) {
    let last = 2 << bin;
    let first = if bin == 0 { 1 } else { last / 2 + 1 };
    (first, last)
}

#[derive(Default)]
pub(super) struct ContextLoss {
    documents: usize,
    early_nats: f64,
    late_nats: f64,
    bin_nats: [f64; POSITION_BINS],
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
        for (bin, nats) in self.bin_nats.iter_mut().enumerate() {
            *nats += sum(position_bounds(bin));
        }
    }

    pub(super) fn report(&self) -> Option<Value> {
        if self.documents == 0 {
            return None;
        }
        let targets = |(first, last): (usize, usize)| self.documents * (last - first + 1);
        let mean = |nats, positions| nats / targets(positions) as f64;
        let early = mean(self.early_nats, EARLY);
        let late = mean(self.late_nats, LATE);
        let prefix_tokens = self.documents * reference::CONTEXT;
        let position_bins: Vec<_> = self
            .bin_nats
            .iter()
            .enumerate()
            .map(|(bin, &nats)| {
                let positions = position_bounds(bin);
                json!({
                    "positions_inclusive": positions,
                    "targets": targets(positions),
                    "mean_nll": mean(nats, positions),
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
            "scored_prefix_tokens": prefix_tokens,
            "prefix_mean_nll": self.bin_nats.iter().sum::<f64>() / prefix_tokens as f64,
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
            losses[..2].fill(8.0 * scale);
            losses[2..4].fill(4.0 * scale);
            losses[39..60].fill(2.0 * scale);
            losses[1024..].fill(0.25 * scale);
            score.record(&window, &losses);
        }
        let result = score.report().unwrap();
        assert_eq!(result["documents"], 2);
        assert_eq!(result["early_mean_nll"], 4.0);
        assert_eq!(result["late_mean_nll"], 2.0);
        assert_eq!(result["icl_score_nats"], 2.0);
        assert_eq!(result["scored_prefix_tokens"], 4096);
        assert_eq!(result["prefix_mean_nll"], 5284.0 / 4096.0);
        let bins = result["position_bins"].as_array().unwrap();
        assert_eq!(bins.len(), 11);
        assert_eq!(
            bins[0],
            json!({"positions_inclusive":[1,2],"targets":4,"mean_nll":16.0})
        );
        assert_eq!(
            bins[1],
            json!({"positions_inclusive":[3,4],"targets":4,"mean_nll":8.0})
        );
        assert_eq!(
            bins[10],
            json!({"positions_inclusive":[1025,2048],"targets":2048,"mean_nll":0.5})
        );
        assert_eq!(
            bins.iter()
                .map(|bin| bin["targets"].as_u64().unwrap())
                .sum::<u64>(),
            4096
        );
    }
}
