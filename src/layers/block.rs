//! Pre-normalized transformer block with residual connections.

use super::{
    Attention, LayersError, RmsNorm, Rope, SwiGlu, attn_norm_weight_name, ffn_norm_weight_name,
};
use crate::{LayerKvCache, ModelConfig, Result, Tensor, WeightSet};

/// Attention and feed-forward sublayers with pre-normalization and residuals.
#[derive(Debug)]
pub struct TransformerBlock {
    attention_norm: RmsNorm,
    attention: Attention,
    ffn_norm: RmsNorm,
    ffn: SwiGlu,
}

impl TransformerBlock {
    /// Load one block's weights.
    ///
    /// # Errors
    /// Returns an error for missing or incompatible weights.
    pub fn from_weights(weights: &WeightSet, layer: usize, config: &ModelConfig) -> Result<Self> {
        Self::from_parts(
            RmsNorm::from_weights(weights, &attn_norm_weight_name(layer), config)?,
            Attention::from_weights(weights, layer, config)?,
            RmsNorm::from_weights(weights, &ffn_norm_weight_name(layer), config)?,
            SwiGlu::from_weights(weights, layer, config)?,
        )
    }

    /// Assemble a block from independently constructed layers.
    ///
    /// # Errors
    /// Returns an error if hidden dimensions disagree.
    pub fn from_parts(
        attention_norm: RmsNorm,
        attention: Attention,
        ffn_norm: RmsNorm,
        ffn: SwiGlu,
    ) -> Result<Self> {
        let hidden = attention.hidden_size();
        if attention_norm.hidden_size() != hidden
            || ffn_norm.hidden_size() != hidden
            || ffn.hidden_size() != hidden
        {
            return Err(LayersError::ConfigMismatch {
                name: "transformer block".into(),
                reason: "layer hidden dimensions differ".into(),
            }
            .into());
        }
        Ok(Self {
            attention_norm,
            attention,
            ffn_norm,
            ffn,
        })
    }

    /// Apply the block to a complete causal sequence at the given position.
    ///
    /// # Errors
    /// Returns shape, position, or tensor errors.
    pub fn forward(
        &self,
        input: &Tensor,
        rope: Option<&Rope>,
        position_offset: usize,
    ) -> Result<Tensor> {
        let attn =
            self.attention
                .forward(&self.attention_norm.forward(input)?, rope, position_offset)?;
        let hidden = input.add(&attn)?;
        hidden.add(&self.ffn.forward(&self.ffn_norm.forward(&hidden)?)?)
    }

    /// Apply the block to new tokens and append their keys and values.
    ///
    /// # Errors
    /// Returns shape, cache, position, or tensor errors; cache length is restored on failure.
    pub fn forward_cached(
        &self,
        input: &Tensor,
        rope: Option<&Rope>,
        cache: &mut LayerKvCache,
    ) -> Result<Tensor> {
        self.forward_cached_with_scratch(
            input,
            rope,
            cache,
            &mut crate::generation::DecodeScratch::default(),
        )
    }

    pub(crate) fn forward_cached_with_scratch(
        &self,
        input: &Tensor,
        rope: Option<&Rope>,
        cache: &mut LayerKvCache,
        scratch: &mut crate::generation::DecodeScratch,
    ) -> Result<Tensor> {
        let old_len = cache.seq_len();
        let result = (|| {
            let attn = self.attention.forward_cached_with_scratch(
                &self.attention_norm.forward(input)?,
                rope,
                cache,
                scratch,
            )?;
            let hidden = input.add(&attn)?;
            hidden.add(&self.ffn.forward(&self.ffn_norm.forward(&hidden)?)?)
        })();
        if result.is_err() {
            cache.truncate(old_len)?;
        }
        result
    }
}
