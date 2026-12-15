//! Decoder layer kernels and weight-bound tables.
//!
//! Phase 7–10: embedding, `RoPE`, `RMSNorm`, `SwiGlu`. Phase 11 adds [`Attention`].
//!
//! # Module map
//!
//! - `embedding` — [`EmbeddingTable`] gather from `token_embd.weight`
//! - `rope` — rotary positional embeddings for Q/K
//! - `rmsnorm` — Llama-style `RMSNorm` (γ ⊙ x / RMS(x))
//! - `swiglu` — Llama-style `SwiGLU` feed-forward
//! - `attention` — causal multi-head / grouped-query attention
//! - `error` — [`LayersError`]

mod attention;
mod block;
mod embedding;
mod error;
mod rmsnorm;
mod rope;
mod swiglu;

pub(crate) use attention::load_linear;
pub use attention::{
    ATTN_K_WEIGHT_SUFFIX, ATTN_OUTPUT_WEIGHT_SUFFIX, ATTN_Q_WEIGHT_SUFFIX, ATTN_V_WEIGHT_SUFFIX,
    ATTN_WEIGHT_PREFIX, Attention, attn_k_weight_name, attn_output_weight_name, attn_q_weight_name,
    attn_v_weight_name,
};
pub use block::TransformerBlock;
pub use embedding::{EmbeddingTable, TOKEN_EMBD_WEIGHT};
pub use error::LayersError;
pub use rmsnorm::{
    ATTN_NORM_WEIGHT_PREFIX, ATTN_NORM_WEIGHT_SUFFIX, FFN_NORM_WEIGHT_SUFFIX, OUTPUT_NORM_WEIGHT,
    RmsNorm, attn_norm_weight_name, ffn_norm_weight_name,
};
pub use rope::Rope;
pub use swiglu::{
    FFN_DOWN_WEIGHT_SUFFIX, FFN_GATE_WEIGHT_SUFFIX, FFN_UP_WEIGHT_SUFFIX, FFN_WEIGHT_PREFIX,
    SwiGlu, ffn_down_weight_name, ffn_gate_weight_name, ffn_up_weight_name,
};

#[cfg(test)]
mod test_support {
    use crate::gguf::test_support::GgufBuilder;
    use crate::gguf::{DEFAULT_ALIGNMENT, GgmlType, TensorInfo, align_offset};
    use crate::model::{Architecture, AttentionConfig, ModelConfig, RopeConfig};
    use crate::weights::WeightSet;

    pub fn config() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            name: None,
            vocab_size: None,
            context_length: 128,
            embedding_length: 4,
            feed_forward_length: 6,
            block_count: 4,
            attention: AttentionConfig {
                head_count: 2,
                head_count_kv: 1,
                key_length: 2,
                value_length: 2,
            },
            rope: RopeConfig {
                dimension_count: 2,
                freq_base: 10_000.0,
                scaling: None,
            },
            rms_norm_eps: 1e-5,
        }
    }

    pub fn weights(tensors: &[(&str, &[u64], &[f32])]) -> WeightSet {
        let mut builder = GgufBuilder::new();
        let mut payload = Vec::new();
        for &(name, dims, values) in tensors {
            let offset = align_offset(payload.len() as u64, DEFAULT_ALIGNMENT);
            payload.resize(usize::try_from(offset).unwrap(), 0);
            builder = builder.tensor(TensorInfo {
                name: name.into(),
                dimensions: dims.into(),
                ggml_type: GgmlType::F32,
                offset,
            });
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut bytes = builder.build();
        let data_offset = align_offset(bytes.len() as u64, DEFAULT_ALIGNMENT);
        bytes.resize(usize::try_from(data_offset).unwrap(), 0);
        bytes.extend_from_slice(&payload);
        WeightSet::from_bytes(bytes).unwrap()
    }
}
