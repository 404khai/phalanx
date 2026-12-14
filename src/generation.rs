//! Incremental, single-sequence generation.

use crate::{EncodeOptions, KvCache, LlamaModel, PhalanxError, Sampler, Tokenizer};

/// Controls the length and stop conditions of a generation.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of sampled tokens, including a stop token.
    pub max_new_tokens: usize,
    /// Additional token IDs that terminate generation without being displayed.
    pub stop_tokens: Vec<u32>,
    /// Text sequences that terminate generation and are omitted from output.
    pub stop_strings: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            stop_tokens: Vec::new(),
            stop_strings: Vec::new(),
        }
    }
}

/// Why generation finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// The model's EOS token was sampled.
    Eos,
    /// A custom stop token was sampled.
    Token(u32),
    /// A custom stop string was found.
    Text(String),
    /// The configured generation limit was reached.
    Limit,
}

/// An emitted token and the newly available UTF-8 text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationStep {
    /// Sampled token ID.
    pub token: u32,
    /// Newly available text, possibly empty for partial UTF-8 or stop prefixes.
    pub text: String,
    /// Present on the final step.
    pub stop_reason: Option<StopReason>,
}

/// Generation setup or execution failure.
#[derive(Debug, thiserror::Error)]
pub enum GenerationError {
    /// The context cannot hold the requested input.
    #[error("context overflow: {current} cached tokens + {requested} requested exceeds {capacity}")]
    ContextOverflow {
        /// Current cache length.
        current: usize,
        /// Number of tokens to append.
        requested: usize,
        /// Cache capacity.
        capacity: usize,
    },
    /// The encoded prompt was empty.
    #[error("prompt must encode to at least one token")]
    EmptyPrompt,
    /// Empty stop strings cannot be used.
    #[error("stop strings must not be empty")]
    EmptyStopString,
    /// Model, tokenizer, or cache failure.
    #[error(transparent)]
    Runtime(#[from] PhalanxError),
}

/// Owns cache and sampler state while borrowing a model and tokenizer.
pub struct GenerationSession<'a> {
    model: &'a LlamaModel,
    tokenizer: &'a Tokenizer,
    sampler: Sampler,
    config: GenerationConfig,
    cache: KvCache,
    history: Vec<u32>,
    generated: Vec<u32>,
    logits: Vec<f32>,
    emitted: usize,
    done: bool,
}

impl<'a> GenerationSession<'a> {
    /// Encode and prefill a prompt, ready for incremental sampling.
    ///
    /// # Errors
    /// Returns an error for an invalid prompt, stop sequence, model, or cache.
    pub fn new(
        model: &'a LlamaModel,
        tokenizer: &'a Tokenizer,
        sampler: Sampler,
        prompt: &str,
        config: GenerationConfig,
    ) -> Result<Self, GenerationError> {
        if config.stop_strings.iter().any(String::is_empty) {
            return Err(GenerationError::EmptyStopString);
        }
        let history = tokenizer.encode(prompt, EncodeOptions::default())?;
        if history.is_empty() {
            return Err(GenerationError::EmptyPrompt);
        }
        let mut cache = KvCache::from_config(model.config(), 1)?;
        let capacity = model.config().context_length as usize;
        if history.len() > capacity {
            return Err(GenerationError::ContextOverflow {
                current: 0,
                requested: history.len(),
                capacity,
            });
        }
        let output = model.forward_cached(&history, 1, history.len(), &mut cache)?;
        let vocab = output.shape().as_slice()[2];
        let logits = output.as_slice()[output.as_slice().len() - vocab..].to_vec();
        Ok(Self {
            model,
            tokenizer,
            sampler,
            config,
            cache,
            history,
            generated: Vec::new(),
            logits,
            emitted: 0,
            done: false,
        })
    }

    /// Sample the next token; returns `None` after stopping or at a zero limit.
    ///
    /// # Errors
    /// Returns a typed overflow, model, tokenizer, or sampling error.
    pub fn next_token(&mut self) -> Result<Option<GenerationStep>, GenerationError> {
        let result = self.advance();
        if result.is_err() {
            self.done = true;
        }
        result
    }

    fn advance(&mut self) -> Result<Option<GenerationStep>, GenerationError> {
        if self.done || self.generated.len() >= self.config.max_new_tokens {
            self.done = true;
            return Ok(None);
        }
        if let Some(&last) = self.generated.last() {
            let capacity = self.model.config().context_length as usize;
            if self.cache.seq_len() >= capacity {
                self.done = true;
                return Err(GenerationError::ContextOverflow {
                    current: self.cache.seq_len(),
                    requested: 1,
                    capacity,
                });
            }
            let output = self.model.forward_cached(&[last], 1, 1, &mut self.cache)?;
            self.logits = output.as_slice().to_vec();
        }
        let token = self
            .sampler
            .sample(&self.logits, &self.history)
            .map_err(PhalanxError::from)?;
        self.history.push(token);
        self.generated.push(token);
        let reason = if self.tokenizer.special().eos == Some(token) {
            Some(StopReason::Eos)
        } else if self.config.stop_tokens.contains(&token) {
            Some(StopReason::Token(token))
        } else if self.generated.len() == self.config.max_new_tokens {
            Some(StopReason::Limit)
        } else {
            None
        };
        let (text, reason) = decode_step(
            self.tokenizer,
            &self.generated,
            &self.config.stop_strings,
            self.emitted,
            reason,
        )?;
        self.emitted += text.len();
        self.done = reason.is_some();
        Ok(Some(GenerationStep {
            token,
            text,
            stop_reason: reason,
        }))
    }
}

fn decode_step(
    tokenizer: &Tokenizer,
    generated: &[u32],
    stop_strings: &[String],
    emitted: usize,
    mut reason: Option<StopReason>,
) -> Result<(String, Option<StopReason>), GenerationError> {
    let display_len = if matches!(reason, Some(StopReason::Eos | StopReason::Token(_))) {
        generated.len() - 1
    } else {
        generated.len()
    };
    let decoded = match tokenizer.decode(&generated[..display_len]) {
        Ok(text) => text,
        Err(err)
            if reason.is_none()
                && matches!(
                    err,
                    PhalanxError::Tokenizer(crate::TokenizerError::InvalidUtf8 { .. })
                ) =>
        {
            return Ok((String::new(), None));
        }
        Err(err) => return Err(err.into()),
    };
    let mut end = decoded.len();
    if let Some((pos, stop)) = stop_strings
        .iter()
        .filter_map(|s| decoded.find(s).map(|pos| (pos, s)))
        .min_by_key(|(pos, _)| *pos)
    {
        end = pos;
        reason = Some(StopReason::Text(stop.clone()));
    } else if reason.is_none() {
        for stop in stop_strings {
            for (i, _) in stop.char_indices().skip(1) {
                if decoded.ends_with(&stop[..i]) {
                    end = end.min(decoded.len() - i);
                }
            }
        }
    }
    let text = decoded[emitted..end].to_owned();
    Ok((text, reason))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SpecialTokens, TokenizerModel, Vocabulary};

    #[test]
    fn buffers_utf8_and_stop_prefixes() {
        let vocab = Vocabulary::new(
            ["<0xC3>", "<0xA9>", "x", "y"]
                .iter()
                .map(ToString::to_string)
                .collect(),
            None,
            None,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_parts(
            TokenizerModel::Llama,
            vocab,
            SpecialTokens::default(),
            vec![],
        );
        let stops = vec!["éxy".to_owned()];
        assert_eq!(
            decode_step(&tokenizer, &[0], &stops, 0, None).unwrap().0,
            ""
        );
        assert_eq!(
            decode_step(&tokenizer, &[0, 1], &stops, 0, None).unwrap().0,
            ""
        );
        assert_eq!(
            decode_step(&tokenizer, &[0, 1, 2], &stops, 0, None)
                .unwrap()
                .0,
            ""
        );
        let (text, reason) = decode_step(&tokenizer, &[0, 1, 2, 3], &stops, 0, None).unwrap();
        assert_eq!(text, "");
        assert_eq!(reason, Some(StopReason::Text("éxy".into())));
        assert_eq!(
            decode_step(&tokenizer, &[0, 1], &[], 0, None).unwrap().0,
            "é"
        );
        assert!(decode_step(&tokenizer, &[0], &[], 0, Some(StopReason::Limit)).is_err());
    }
}
