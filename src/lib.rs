//! # Phalanx Runtime
//!
//! A high-performance, educational inference runtime for decoder-only
//! language models, beginning with GGUF-format weights.
//!
//! Phase 12 adds [`cache::KvCache`] / [`cache::LayerKvCache`] and
//! [`layers::Attention::forward_cached`] for incremental autoregressive decode.
//!
//! # Crate layout
//!
//! - [`errors`] — typed [`errors::PhalanxError`] for library APIs
//! - [`tensor`] — shapes, f32 storage, element-wise ops, matmul
//! - [`gguf`] — GGUF container parse
//! - [`tokenizer`] — vocab, special tokens, encode / decode
//! - [`weights`] — mmap + quant metadata + dense materialization
//! - [`model`] — architecture + transformer config
//! - [`layers`] — embedding, `RoPE`, `RMSNorm`, `SwiGLU`, attention
//! - [`cache`] — pre-allocated per-layer KV cache for incremental decode
//! - [`utils`] — cross-cutting helpers (logging today; more later)

#![doc(html_root_url = "https://docs.rs/phalanx/0.1.0")]

pub mod cache;
pub mod errors;
pub mod generation;
pub mod gguf;
pub mod layers;
pub mod model;
pub mod sampling;
pub mod tensor;
pub mod tokenizer;
pub mod utils;
pub mod weights;

pub use cache::{CacheError, KvCache, LayerKvCache};
pub use errors::{PhalanxError, Result};
pub use generation::{
    GenerationConfig, GenerationError, GenerationSession, GenerationStep, StopReason,
};
pub use gguf::{GgmlType, GgufError, GgufFile, GgufHeader, MetadataValue, TensorInfo};
pub use layers::{
    Attention, EmbeddingTable, LayersError, OUTPUT_NORM_WEIGHT, RmsNorm, Rope, SwiGlu,
    TOKEN_EMBD_WEIGHT, TransformerBlock, attn_k_weight_name, attn_norm_weight_name,
    attn_output_weight_name, attn_q_weight_name, attn_v_weight_name, ffn_down_weight_name,
    ffn_gate_weight_name, ffn_norm_weight_name, ffn_up_weight_name,
};
pub use model::{
    Architecture, AttentionConfig, LlamaModel, ModelConfig, ModelError, OUTPUT_WEIGHT, RopeConfig,
    RopeScaling,
};
pub use sampling::{Sampler, SamplerConfig, SamplingError};
pub use tensor::{DType, Shape, Tensor, TensorError};
pub use tokenizer::{
    DecodeOptions, EncodeOptions, SpecialTokens, Tokenizer, TokenizerError, TokenizerModel,
    Vocabulary,
};
#[cfg(feature = "cli")]
pub use utils::{LogConfig, init_logging};
pub use weights::{
    LinearWeight, QuantMeta, QuantizedMatrix, WeightSet, WeightStorage, WeightTensor, WeightsError,
};

/// Library version string, matching `Cargo.toml`.
///
/// Exposed so the CLI and future introspection APIs can report a single
/// source of truth without re-parsing package metadata at runtime.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Human-readable runtime name used in banners and logs.
pub const RUNTIME_NAME: &str = "Phalanx Runtime";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_semver_like() {
        // Keep the public constant honest: packaging mistakes should fail CI.
        assert_ne!(VERSION, "");
        assert!(VERSION.contains('.'));
    }

    #[test]
    fn runtime_name_is_stable() {
        assert_eq!(RUNTIME_NAME, "Phalanx Runtime");
    }
}
