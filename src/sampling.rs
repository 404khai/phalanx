//! Seeded sampling of decoder logits.

use std::collections::HashSet;

/// Sampling parameters. A zero temperature selects the highest logit.
#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    /// Softmax temperature, or zero for greedy decoding.
    pub temperature: f32,
    /// Maximum candidates; zero disables this filter.
    pub top_k: usize,
    /// Smallest probability mass retained, in (0, 1].
    pub top_p: f32,
    /// Penalty applied once per distinct previously seen token.
    pub repetition_penalty: f32,
    /// Seed for the deterministic random stream.
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

/// Invalid sampler configuration or unusable logits.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SamplingError {
    /// A parameter is outside its supported range.
    #[error("invalid sampling configuration: {0}")]
    InvalidConfig(&'static str),
    /// All logits were NaN or negative infinity.
    #[error("no sampleable logits")]
    NoCandidates,
    /// Vocabulary cannot be indexed by u32 token IDs.
    #[error("vocabulary exceeds u32 token IDs")]
    VocabularyTooLarge,
}

/// Deterministic sampler with its own random stream.
#[derive(Debug, Clone)]
pub struct Sampler {
    config: SamplerConfig,
    state: u64,
}

impl Sampler {
    /// Validate parameters and create a sampler.
    ///
    /// # Errors
    /// Returns an error when any parameter is invalid.
    pub fn new(config: SamplerConfig) -> Result<Self, SamplingError> {
        if !config.temperature.is_finite() || config.temperature < 0.0 {
            return Err(SamplingError::InvalidConfig(
                "temperature must be finite and nonnegative",
            ));
        }
        if !(config.top_p.is_finite() && 0.0 < config.top_p && config.top_p <= 1.0) {
            return Err(SamplingError::InvalidConfig("top_p must be in (0, 1]"));
        }
        if !config.repetition_penalty.is_finite() || config.repetition_penalty <= 0.0 {
            return Err(SamplingError::InvalidConfig(
                "repetition penalty must be finite and positive",
            ));
        }
        Ok(Self {
            state: config.seed,
            config,
        })
    }

    /// Sample a token, applying the penalty to distinct IDs in `history`.
    ///
    /// NaNs and negative infinities are excluded. Positive infinities share
    /// probability equally; ties are ordered by ascending token ID.
    ///
    /// # Errors
    /// Returns an error for empty/unusable logits or an oversized vocabulary.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> Result<u32, SamplingError> {
        if logits.len().saturating_sub(1) > u32::MAX as usize {
            return Err(SamplingError::VocabularyTooLarge);
        }
        let seen: HashSet<u32> = history.iter().copied().collect();
        let mut candidates: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                if v.is_nan() || v == f32::NEG_INFINITY {
                    return None;
                }
                let id = u32::try_from(i).ok()?;
                let mut value = f64::from(v);
                if seen.contains(&id) {
                    let penalty = f64::from(self.config.repetition_penalty);
                    value = if value < 0.0 {
                        value * penalty
                    } else {
                        value / penalty
                    };
                }
                Some((id, value))
            })
            .collect();
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let Some(&first) = candidates.first() else {
            return Err(SamplingError::NoCandidates);
        };
        if self.config.temperature == 0.0 {
            return Ok(first.0);
        }
        if self.config.top_k > 0 {
            candidates.truncate(self.config.top_k);
        }
        let max = candidates[0].1;
        let mut weights: Vec<f64> = candidates
            .iter()
            .map(|&(_, value)| {
                if max == f64::INFINITY {
                    f64::from(value == f64::INFINITY)
                } else {
                    ((value - max) / f64::from(self.config.temperature)).exp()
                }
            })
            .collect();
        let total: f64 = weights.iter().sum();
        let mut cumulative = 0.0;
        let mut keep = weights.len();
        for (i, weight) in weights.iter().enumerate() {
            cumulative += weight;
            if cumulative >= f64::from(self.config.top_p) * total {
                keep = i + 1;
                break;
            }
        }
        candidates.truncate(keep);
        weights.truncate(keep);
        let total: f64 = weights.iter().sum();
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        #[allow(clippy::cast_precision_loss)]
        let mut draw = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0) * total;
        for (candidate, weight) in candidates.iter().zip(weights) {
            if draw < weight {
                return Ok(candidate.0);
            }
            draw -= weight;
        }
        Ok(candidates[keep - 1].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filtering_and_determinism() {
        let config = SamplerConfig {
            seed: 7,
            top_k: 2,
            top_p: 0.9,
            ..SamplerConfig::default()
        };
        let (mut a, mut b) = (Sampler::new(config).unwrap(), Sampler::new(config).unwrap());
        for _ in 0..100 {
            let id = a
                .sample(&[f32::NAN, f32::NEG_INFINITY, 3.0, 2.0, 0.0], &[])
                .unwrap();
            assert!((2..=3).contains(&id));
            assert_eq!(
                id,
                b.sample(&[f32::NAN, f32::NEG_INFINITY, 3.0, 2.0, 0.0], &[])
                    .unwrap()
            );
        }
        assert_eq!(
            a.sample(&[f32::NAN, f32::NEG_INFINITY], &[]),
            Err(SamplingError::NoCandidates)
        );
        let mut greedy = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..config
        })
        .unwrap();
        assert_eq!(greedy.sample(&[2.0, 1.5], &[0, 0]).unwrap(), 1);
        assert_eq!(
            greedy.sample(&[f32::INFINITY, f32::INFINITY], &[]).unwrap(),
            0
        );
    }

    #[test]
    fn nucleus_penalties_and_infinities() {
        let mut nucleus = Sampler::new(SamplerConfig {
            top_p: 0.5,
            ..SamplerConfig::default()
        })
        .unwrap();
        for _ in 0..50 {
            assert_eq!(nucleus.sample(&[2.0, 1.0, 0.0], &[]).unwrap(), 0);
            assert_eq!(
                nucleus
                    .sample(&[f32::NEG_INFINITY, f32::INFINITY, 2.0], &[])
                    .unwrap(),
                1
            );
        }
        let mut greedy = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplerConfig::default()
        })
        .unwrap();
        assert_eq!(greedy.sample(&[-1.0, -1.5], &[0]).unwrap(), 1);
        assert_eq!(greedy.sample(&[], &[]), Err(SamplingError::NoCandidates));
    }

    #[test]
    fn rejects_invalid_parameters() {
        for temperature in [-1.0, f32::NAN, f32::INFINITY] {
            assert!(
                Sampler::new(SamplerConfig {
                    temperature,
                    ..SamplerConfig::default()
                })
                .is_err()
            );
        }
        for top_p in [0.0, 1.1, f32::NAN] {
            assert!(
                Sampler::new(SamplerConfig {
                    top_p,
                    ..SamplerConfig::default()
                })
                .is_err()
            );
        }
        for repetition_penalty in [0.0, -1.0, f32::NAN] {
            assert!(
                Sampler::new(SamplerConfig {
                    repetition_penalty,
                    ..SamplerConfig::default()
                })
                .is_err()
            );
        }
    }
}
