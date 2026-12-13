//! KV cache for incremental autoregressive transformer decoding.
//!
//! Phase 12 introduces [`KvCache`] (per-model multi-layer container) and
//! [`LayerKvCache`] (single-layer pre-allocated K/V buffers), matching Odyssey
//! Spec v1.0.0 logical shape `(B, H_kv, T, d)`.
//!
//! # Module map
//!
//! - [`kv`] — [`LayerKvCache`] and [`KvCache`]
//! - [`error`] — [`CacheError`]

mod error;
mod kv;

pub use error::CacheError;
pub use kv::{KvCache, LayerKvCache};
