use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    thread,
};

use burn::serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{AppResult, Counts, MASKS};

pub(super) struct Geometry {
    designs: Vec<Design>,
    pub(super) sha256: String,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Design {
    slurm_job: u32,
    modules: Vec<Module>,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Module {
    block: usize,
    heads_per_order: usize,
    primes: Vec<u32>,
    multipliers: Vec<u64>,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    visits: u32,
    keys: u32,
}

#[derive(Default)]
struct Exposure {
    positions: u64,
    nonempty: u64,
    exact_share_sum: f64,
}

pub(super) fn load(path: &Path) -> AppResult<Geometry> {
    let bytes = fs::read(path)?;
    let designs: Vec<Design> = serde_json::from_slice(&bytes)?;
    if designs.is_empty()
        || designs.iter().any(|design| {
            design.modules.is_empty()
                || design.modules.iter().any(|m| {
                    m.heads_per_order == 0
                        || !(2..=4).contains(&m.multipliers.len())
                        || m.primes.len() != m.heads_per_order * (m.multipliers.len() - 1)
                        || m.primes.iter().any(|p| !(2..=1_000_000).contains(p))
                })
        })
    {
        return Err("invalid native Engram row geometry".into());
    }
    Ok(Geometry {
        designs,
        sha256: format!("{:x}", Sha256::digest(&bytes)),
    })
}

fn hash(mut key: u64, multipliers: &[u64]) -> u64 {
    let mut mixed = 0;
    for &m in multipliers {
        mixed ^= (key & 0xffff).wrapping_mul(m);
        key >>= 16;
    }
    mixed
}

pub(super) fn audit(
    geometry: &Geometry,
    sorted_keys: &[u64],
    holdout: &[HashMap<u64, Counts>; 3],
) -> AppResult<Value> {
    thread::scope(|scope| {
        let workers: Vec<_> = holdout
            .iter()
            .enumerate()
            .map(|(i, keys)| scope.spawn(move || audit_order(geometry, sorted_keys, keys, i + 2)))
            .collect();
        let mut reports = Vec::new();
        for worker in workers {
            reports.extend(
                worker
                    .join()
                    .map_err(|_| "Engram row audit worker failed")?,
            );
        }
        Ok(json!(reports))
    })
}

fn audit_order(
    geometry: &Geometry,
    sorted_keys: &[u64],
    holdout: &HashMap<u64, Counts>,
    order: usize,
) -> Vec<Value> {
    // Several arms share exactly the same physical table. Count each distinct
    // set of coefficients and prime size once and retain all arm labels.
    let mut groups = BTreeMap::<&[u64], BTreeMap<u32, Vec<Slot>>>::new();
    for design in &geometry.designs {
        for module in &design.modules {
            if module.multipliers.len() < order {
                continue;
            }
            let from = (order - 2) * module.heads_per_order;
            let primes = &module.primes[from..from + module.heads_per_order];
            let heads = groups.entry(&module.multipliers[..order]).or_default();
            for &prime in primes {
                heads
                    .entry(prime)
                    .or_insert_with(|| vec![Slot::default(); prime as usize]);
            }
        }
    }
    let shift = (4 - order) * 16;
    let mask = MASKS[order - 2];
    for group in sorted_keys.chunk_by(|a, b| a >> shift == b >> shift) {
        let key = group[0].swap_bytes() & mask;
        let count = group.len() as u32;
        for (multipliers, heads) in &mut groups {
            let mixed = hash(key, multipliers);
            for (&prime, rows) in heads.iter_mut() {
                let row = &mut rows[(mixed % u64::from(prime)) as usize];
                row.visits += count;
                row.keys += 1;
            }
        }
    }

    let mut grouped_reports = BTreeMap::new();
    for (multipliers, heads) in groups {
        let mut report = BTreeMap::new();
        for (prime, rows) in heads {
            let used_rows = rows.iter().filter(|row| row.visits > 0).count();
            let aliased = rows
                .iter()
                .filter(|row| row.keys > 1)
                .map(|row| u64::from(row.visits))
                .sum::<u64>();
            let mut exposure: [Exposure; 4] = std::array::from_fn(|_| Exposure::default());
            for (&key, counts) in holdout {
                let address = hash(key, multipliers) % u64::from(prime);
                let visits = rows[address as usize].visits;
                let bucket = match counts.training {
                    0 => 0,
                    1..=3 => 1,
                    4..=15 => 2,
                    _ => 3,
                };
                let point = &mut exposure[bucket];
                point.positions += u64::from(counts.holdout);
                if visits != 0 {
                    point.nonempty += u64::from(counts.holdout);
                    point.exact_share_sum +=
                        f64::from(counts.holdout) * f64::from(counts.training) / f64::from(visits);
                }
            }
            let exposure: Vec<_> = ["0", "1..3", "4..15", "16+"]
                .into_iter()
                .zip(exposure)
                .map(|(occurrences, e)| {
                    json!({
                        "exact_training_occurrences":occurrences,
                        "holdout_targets":e.positions,
                        "holdout_targets_with_nonempty_slot":e.nonempty,
                        "mean_same_key_share_of_row_visits": (e.positions != 0)
                            .then(|| e.exact_share_sum / e.positions as f64),
                    })
                })
                .collect();
            report.insert(
                prime,
                json!({
                    "prime_rows": prime,
                    "used_rows": used_rows,
                    "train_positions_into_aliased_slots": aliased,
                    "holdout_by_exact_occurrence_count": exposure,
                }),
            );
        }
        grouped_reports.insert(multipliers, report);
    }
    let mut reports = Vec::new();
    for design in &geometry.designs {
        for module in &design.modules {
            if module.multipliers.len() < order {
                continue;
            }
            let from = (order - 2) * module.heads_per_order;
            let primes = &module.primes[from..from + module.heads_per_order];
            let heads = &grouped_reports[&module.multipliers[..order]];
            for (head, prime) in primes.iter().enumerate() {
                let mut row = heads[prime].clone();
                row["slurm_job"] = json!(design.slurm_job);
                row["block"] = json!(module.block);
                row["order"] = json!(order);
                row["head"] = json!(head);
                reports.push(row);
            }
        }
    }
    reports
}
