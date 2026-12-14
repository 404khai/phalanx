//! Typed failures for the KV cache subsystem.
//!
//! Nested under [`crate::PhalanxError::Cache`] so callers can match cache
//! overflows, layout mismatches, and invalid layer indices programmatically.

use thiserror::Error;

/// Errors returned when constructing, indexing, or appending to a KV cache.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CacheError {
    /// Invalid cache dimensions or hyperparameters (e.g. zero batch/heads/capacity).
    #[error("invalid KV cache configuration: {reason}")]
    InvalidConfig {
        /// Human-readable explanation.
        reason: String,
    },

    /// Backing K/V buffer allocation failed (out of memory).
    #[error("KV cache allocation failed for {bytes} bytes")]
    AllocationFailed {
        /// Requested buffer size in bytes.
        bytes: usize,
    },

    /// Requested transformer layer index is out of bounds.
    #[error("KV cache layer index {layer} out of range (num_layers = {num_layers})")]
    LayerOutOfRange {
        /// Requested layer index.
        layer: usize,
        /// Configured layer count.
        num_layers: usize,
    },

    /// Appending new tokens would exceed `max_seq_len` (`context_length`).
    ///
    /// Odyssey Spec v1.0.0 requires overflow to be a hard error (no silent
    /// eviction or sliding-window wraparound).
    #[error(
        "KV cache capacity exceeded: current len {current_len} + append {append_len} > max_seq_len {max_seq_len}"
    )]
    CapacityExceeded {
        /// Tokens currently cached before the append.
        current_len: usize,
        /// Tokens attempting to append.
        append_len: usize,
        /// Maximum sequence length allocated in the cache.
        max_seq_len: usize,
    },

    /// Truncate target exceeds the currently populated cache length.
    #[error("cannot truncate KV cache to {requested_len} (current len = {current_len})")]
    InvalidTruncate {
        /// Requested target length.
        requested_len: usize,
        /// Current populated length.
        current_len: usize,
    },

    /// Appended K or V tensor has an incompatible shape.
    #[error("KV cache tensor shape mismatch: expected {expected}, got {actual:?}")]
    ShapeMismatch {
        /// Description of expected logical shape.
        expected: String,
        /// Actual tensor shape.
        actual: Vec<usize>,
    },

    /// Input batch size disagrees with the cache's allocated batch size.
    #[error("KV cache batch size mismatch: expected {expected}, got {actual}")]
    BatchMismatch {
        /// Cache batch size.
        expected: usize,
        /// Input activation batch size.
        actual: usize,
    },

    /// Attention head layout (`num_kv_heads` / `head_dim`) disagrees with the cache.
    #[error("KV cache head layout mismatch: {reason}")]
    HeadLayoutMismatch {
        /// Human-readable explanation.
        reason: String,
    },
}
