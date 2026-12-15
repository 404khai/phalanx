//! Weight-bound Llama decoder.

use crate::cache::CacheError;
use crate::layers::{
    EmbeddingTable, LayersError, OUTPUT_NORM_WEIGHT, RmsNorm, Rope, TransformerBlock, load_linear,
};
use crate::weights::{LinearWeight, WeightsError};
use crate::{KvCache, ModelConfig, PhalanxError, Result, Tensor, WeightSet};

/// GGUF language-model head name; omitted for tied embeddings.
pub const OUTPUT_WEIGHT: &str = "output.weight";

/// Decoder-only Llama model producing unnormalized vocabulary logits.
#[derive(Debug)]
pub struct LlamaModel {
    config: ModelConfig,
    embeddings: EmbeddingTable,
    blocks: Vec<TransformerBlock>,
    output_norm: RmsNorm,
    output: LinearWeight,
    rope: Rope,
}

impl LlamaModel {
    /// Parse the model configuration and bind all weights.
    ///
    /// # Errors
    /// Returns configuration, weight, or unsupported `RoPE` errors.
    pub fn from_weights(weights: &WeightSet) -> Result<Self> {
        let config = ModelConfig::from_gguf(weights.gguf())?;
        let embeddings = EmbeddingTable::from_weights(weights, &config)?;
        let output = match weights.tensor(OUTPUT_WEIGHT) {
            Ok(_) => load_linear(
                weights,
                OUTPUT_WEIGHT,
                embeddings.vocab_size(),
                embeddings.embedding_length(),
            )?,
            Err(PhalanxError::Weights(WeightsError::TensorNotFound { .. })) => {
                LinearWeight::Dense(embeddings.weight().clone())
            }
            Err(err) => return Err(err),
        };
        let blocks = (0..config.block_count)
            .map(|i| TransformerBlock::from_weights(weights, i as usize, &config))
            .collect::<Result<Vec<_>>>()?;
        let output_norm = RmsNorm::from_weights(weights, OUTPUT_NORM_WEIGHT, &config)?;
        let rope = Rope::from_config(&config)?;
        Ok(Self {
            config,
            embeddings,
            blocks,
            output_norm,
            output,
            rope,
        })
    }

    /// Model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Language-model head, dense or quantized.
    #[must_use]
    pub const fn output_weight(&self) -> &LinearWeight {
        &self.output
    }

    fn embed(&self, tokens: &[u32], batch: usize, seq: usize) -> Result<Tensor> {
        if batch == 0 || seq == 0 || batch.checked_mul(seq) != Some(tokens.len()) {
            return Err(LayersError::InvalidActivationShape {
                op: "llama",
                reason: format!(
                    "expected nonempty [batch, seq] matching {} token IDs, got [{batch}, {seq}]",
                    tokens.len()
                ),
            }
            .into());
        }
        self.embeddings.forward(tokens)?.into_shape([
            batch,
            seq,
            self.embeddings.embedding_length(),
        ])
    }

    fn logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let shape = hidden.shape().as_slice();
        let normalized = self.output_norm.forward(hidden)?;
        self.output.project(&normalized)?.into_shape([
            shape[0],
            shape[1],
            self.embeddings.vocab_size(),
        ])
    }

    /// Compute `[batch, seq, vocab]` logits for row-major token IDs.
    ///
    /// # Errors
    /// Returns an error for invalid tokens, shape, context length, or layer execution.
    pub fn forward(&self, tokens: &[u32], batch: usize, seq: usize) -> Result<Tensor> {
        let mut hidden = self.embed(tokens, batch, seq)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden, Some(&self.rope), 0)?;
        }
        self.logits(&hidden)
    }

    /// Compute logits for new row-major tokens, advancing all cache layers.
    ///
    /// # Errors
    /// Returns an error on invalid input or cache; cache lengths are restored on failure.
    pub fn forward_cached(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        self.forward_cached_with_scratch(
            tokens,
            batch,
            seq,
            cache,
            &mut crate::generation::DecodeScratch::default(),
        )
    }

    /// Compute cached logits while reusing attention scratch buffers.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::forward_cached`].
    pub fn forward_cached_with_scratch(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        cache: &mut KvCache,
        scratch: &mut crate::generation::DecodeScratch,
    ) -> Result<Tensor> {
        self.forward_cached_impl(tokens, batch, seq, cache, scratch, false)
    }

    /// Prefill the cache and compute logits only for each batch item's last token.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::forward_cached`].
    pub fn forward_cached_last(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        self.forward_cached_impl(
            tokens,
            batch,
            seq,
            cache,
            &mut crate::generation::DecodeScratch::default(),
            true,
        )
    }

    fn forward_cached_impl(
        &self,
        tokens: &[u32],
        batch: usize,
        seq: usize,
        cache: &mut KvCache,
        scratch: &mut crate::generation::DecodeScratch,
        last_only: bool,
    ) -> Result<Tensor> {
        let mut hidden = self.embed(tokens, batch, seq)?;
        let old_len = cache.seq_len();
        if cache.num_layers() != self.blocks.len() {
            return Err(CacheError::InvalidConfig {
                reason: "cache layer count differs from model".into(),
            }
            .into());
        }
        for i in 0..self.blocks.len() {
            let layer = cache.layer(i)?;
            if layer.seq_len() != old_len {
                return Err(CacheError::InvalidConfig {
                    reason: "cache layers have different sequence lengths".into(),
                }
                .into());
            }
            layer.check_capacity(seq)?;
        }
        let result = (|| {
            for (i, block) in self.blocks.iter().enumerate() {
                hidden = block.forward_cached_with_scratch(
                    &hidden,
                    Some(&self.rope),
                    cache.layer_mut(i)?,
                    scratch,
                )?;
            }
            if last_only {
                let dim = self.embeddings.embedding_length();
                let mut last = Vec::with_capacity(batch * dim);
                for b in 0..batch {
                    let start = (b * seq + seq - 1) * dim;
                    last.extend_from_slice(&hidden.as_slice()[start..start + dim]);
                }
                hidden = Tensor::from_vec(last, crate::Shape::new([batch, 1, dim])?)?;
            }
            self.logits(&hidden)
        })();
        if result.is_err() {
            cache.truncate(old_len)?;
        }
        result
    }
}
