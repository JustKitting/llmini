//! Capacity changes preserve the graph and serialize the actual prime sizes.
use super::{Config, HEAD_DIM, HEADS, LAYERS, is_prime};
use crate::AppResult;

#[derive(Clone, Copy, Default)]
pub(crate) struct MultistreamOptions {
    pub requested_values: Option<usize>,
    pub four_grams: bool,
    pub retain_bigram_capacity: bool,
    pub second_layer: Option<usize>,
}

impl MultistreamOptions {
    pub fn configs(self) -> AppResult<[Config; LAYERS.len()]> {
        let second_layer = self.second_layer.unwrap_or(LAYERS[1]);
        if !valid_multistream_layers(LAYERS[0], second_layer) {
            return Err(format!(
                "the second Engram insertion must be after block {} and before the readout",
                LAYERS[0],
            )
            .into());
        }
        let mut configs =
            Config::multistream_with_ngram_budget(self.requested_values, self.four_grams)?;
        if self.retain_bigram_capacity {
            if !self.four_grams {
                return Err("retaining the bigram capacity requires four-gram Engram".into());
            }
            let original = Config::multistream_with_table_budget(self.requested_values)?;
            retain_bigram_capacity(&mut configs, &original)?;
        }
        // Keep the existing table geometry and hash coefficients for a
        // position-only comparison.
        configs[1].layer = second_layer;
        Ok(configs)
    }
}

pub(crate) fn valid_multistream_layers(first: usize, second: usize) -> bool {
    first == LAYERS[0] && second > first && second < gpt2_nvfp4::GPT2_N_LAYER
}

impl Config {
    pub fn multistream_with_table_budget(
        requested: Option<usize>,
    ) -> AppResult<[Self; LAYERS.len()]> {
        let mut configs = std::array::from_fn(Self::reference_multistream);
        let default = configs.iter().map(Self::table_len).sum::<usize>();
        let requested = requested.unwrap_or(default);
        if !(default..=2_000_000_000).contains(&requested) {
            return Err(format!(
                "Engram table budget must be between {default} and 2000000000 lookup values"
            )
            .into());
        }
        if requested == default {
            return Ok(configs);
        }
        let values_per_capacity = LAYERS.len() * 2 * HEADS * HEAD_DIM;
        let mut prime = (requested / values_per_capacity) as u32;
        for config in &mut configs {
            for slot in &mut config.primes {
                loop {
                    prime += 1;
                    if prime > 1_000_000 {
                        return Err("Engram table budget exceeds checkpoint prime limits".into());
                    }
                    if is_prime(prime) {
                        break;
                    }
                }
                *slot = prime;
            }
        }
        let actual = configs.iter().map(Self::table_len).sum::<usize>();
        if actual < requested || actual - requested >= 1_000_000 {
            return Err("Engram table budget cannot satisfy the prime rounding bound".into());
        }
        Ok(configs)
    }

    pub fn multistream_with_ngram_budget(
        requested: Option<usize>,
        four_grams: bool,
    ) -> AppResult<[Self; LAYERS.len()]> {
        let mut configs = Self::multistream_with_table_budget(requested)?;
        if !four_grams {
            return Ok(configs);
        }

        let target_rows = configs.iter().map(Self::table_len).sum::<usize>() / HEAD_DIM;
        let primes = distinct_prime_heads(target_rows, LAYERS.len() * 3 * HEADS, &[])?;
        for (config, heads) in configs.iter_mut().zip(primes.chunks_exact(3 * HEADS)) {
            config.version = 5;
            config.primes = heads.to_vec();
            let mut rng = gpt2_nvfp4::Gpt2Rng::new(10007 * config.layer as u64 + 4);
            let bound = (i64::MAX as u64 / llama2_tokenizer::MODEL_VOCAB_SIZE as u64) / 2;
            let draw = (u64::from(rng.next_u32()) << 32) | u64::from(rng.next_u32());
            config.multipliers.push((draw % bound) * 2 + 1);
            config.convolution_dilation = config.max_ngram() as u32;
        }
        Ok(configs)
    }
}

fn retain_bigram_capacity(
    configs: &mut [Config; LAYERS.len()],
    original: &[Config; LAYERS.len()],
) -> AppResult {
    let mut used = original
        .iter()
        .flat_map(|config| config.primes[..HEADS].iter().copied())
        .collect::<Vec<_>>();
    for (config, old) in configs.iter_mut().zip(original) {
        let rows = config.table_len() / HEAD_DIM;
        let bigrams = &old.primes[..HEADS];
        let bigram_rows = bigrams.iter().map(|&prime| prime as usize).sum::<usize>();
        let remainder = rows - bigram_rows;
        // Give trigrams two thirds of the remaining rows, rounded down to
        // an even count so both groups can be filled by eight odd primes.
        let trigram_rows = 2 * (remainder / 3);
        let trigrams = distinct_prime_heads(trigram_rows, HEADS, &used)?;
        used.extend_from_slice(&trigrams);
        let four_grams = distinct_prime_heads(remainder - trigram_rows, HEADS, &used)?;
        used.extend_from_slice(&four_grams);
        config.primes = bigrams
            .iter()
            .copied()
            .chain(trigrams)
            .chain(four_grams)
            .collect();
    }
    Ok(())
}

fn distinct_prime_heads(target_rows: usize, heads: usize, excluded: &[u32]) -> AppResult<Vec<u32>> {
    const MAX_PRIME: u32 = 1_000_000;
    let available = |p| !excluded.contains(&p) && is_prime(p);
    let center = (target_rows / heads) as u32;
    // Find nearby distinct primes on both sides of the mean. Reserve two
    // heads to match the existing table size after prime rounding.
    let per_side = heads / 2 - 1;
    let mut primes = (128..center)
        .rev()
        .filter(|&p| available(p))
        .take(per_side)
        .chain((center..=MAX_PRIME).filter(|&p| available(p)).take(per_side))
        .collect::<Vec<_>>();
    if primes.len() != heads - 2 {
        return Err("could not distribute the four-gram table budget across all heads".into());
    }
    let pair_sum = (target_rows as u32)
        .checked_sub(primes.iter().sum::<u32>())
        .ok_or("could not balance the four-gram prime sizes")?;
    let first = pair_sum.saturating_sub(MAX_PRIME).max(128);
    for low in (first..pair_sum.div_ceil(2).min(MAX_PRIME)).rev() {
        let high = pair_sum - low;
        if available(low) && available(high) && !primes.contains(&low) && !primes.contains(&high) {
            primes.extend([low, high]);
            primes.sort_unstable();
            return Ok(primes);
        }
    }
    Err(format!("could not assign {target_rows} rows to {heads} distinct Engram prime tables").into())
}
