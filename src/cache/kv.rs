//! Pre-allocated KV cache for incremental autoregressive decoding.
//!
//! # Specification (Odyssey Spec v1.0.0)
//!
//! Logical per-layer cache shape:
//!
//! ```text
//! cache_k[layer]: (B, H_kv, T, d)
//! cache_v[layer]: (B, H_kv, T, d)
//! ```
//!
//! where `T <= context_length`. Overflow is a hard error
//! ([`CacheError::CapacityExceeded`]).
//!
//! # Physical layout
//!
//! Each layer pre-allocates contiguous `[B, H_kv, max_seq_len, d]` `f32`
//! buffers for K and V once at construction. Appending `S` new tokens writes
//! `S * d` contiguous elements per `(batch, kv_head)` slot at offset `seq_len`
//! with zero heap reallocations during decode, and exposes contiguous
//! `&[f32]` slices for zero-copy attention reads.

use tracing::debug;

use super::error::CacheError;
use crate::errors::Result;
use crate::model::ModelConfig;
use crate::tensor::{Shape, Tensor};

/// Single-layer KV cache storing rotated keys and values.
///
/// Logical shape is `[batch_size, num_kv_heads, seq_len, head_dim]`, backed by
/// pre-allocated `[batch_size, num_kv_heads, max_seq_len, head_dim]` buffers.
///
/// ```
/// use phalanx::LayerKvCache;
///
/// let cache = LayerKvCache::new(1, 2, 16, 4)?;
/// assert_eq!(cache.num_kv_heads(), 2);
/// # Ok::<(), phalanx::PhalanxError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LayerKvCache {
    batch_size: usize,
    num_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
    seq_len: usize,
    /// Pre-allocated keys: `[B, H_kv, max_seq_len, d]`.
    k_buf: Vec<f32>,
    /// Pre-allocated values: `[B, H_kv, max_seq_len, d]`.
    v_buf: Vec<f32>,
}

impl LayerKvCache {
    /// Allocate an empty single-layer KV cache with fixed capacity.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidConfig`] if any dimension is zero or the
    /// buffer size overflows `usize`.
    pub fn new(
        batch_size: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if batch_size == 0 || num_kv_heads == 0 || max_seq_len == 0 || head_dim == 0 {
            return Err(CacheError::InvalidConfig {
                reason: format!(
                    "all dimensions must be > 0 (batch_size={batch_size}, num_kv_heads={num_kv_heads}, max_seq_len={max_seq_len}, head_dim={head_dim})"
                ),
            }
            .into());
        }

        let total_elems = batch_size
            .checked_mul(num_kv_heads)
            .and_then(|v| v.checked_mul(max_seq_len))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| CacheError::InvalidConfig {
                reason: "KV cache element count overflowed usize".into(),
            })?;

        Ok(Self {
            batch_size,
            num_kv_heads,
            max_seq_len,
            head_dim,
            seq_len: 0,
            k_buf: try_alloc_zeroed(total_elems)?,
            v_buf: try_alloc_zeroed(total_elems)?,
        })
    }

    /// Configured batch size `B`.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Configured KV head count `H_kv`.
    #[must_use]
    pub const fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Maximum sequence length (`context_length` capacity).
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Per-head dimension `d`.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Number of cached token positions currently populated (`0..=max_seq_len`).
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Remaining token capacity (`max_seq_len - seq_len`).
    #[must_use]
    pub const fn remaining_capacity(&self) -> usize {
        self.max_seq_len - self.seq_len
    }

    /// `true` when no positions have been cached yet.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Total allocated buffer bytes for K and V combined.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        (self.k_buf.len() + self.v_buf.len()) * std::mem::size_of::<f32>()
    }

    /// Reset cached length to `0` without deallocating backing storage.
    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    /// Shrink the populated sequence length to `new_len` (e.g. prefix reuse or
    /// rollback).
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidTruncate`] if `new_len > self.seq_len()`.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.seq_len {
            return Err(CacheError::InvalidTruncate {
                requested_len: new_len,
                current_len: self.seq_len,
            }
            .into());
        }
        self.seq_len = new_len;
        Ok(())
    }

    /// Check whether `append_len` new tokens fit within `max_seq_len`.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::CapacityExceeded`] if `seq_len + append_len > max_seq_len`.
    pub fn check_capacity(&self, append_len: usize) -> Result<()> {
        let new_len = self
            .seq_len
            .checked_add(append_len)
            .ok_or(CacheError::CapacityExceeded {
                current_len: self.seq_len,
                append_len,
                max_seq_len: self.max_seq_len,
            })?;
        if new_len > self.max_seq_len {
            return Err(CacheError::CapacityExceeded {
                current_len: self.seq_len,
                append_len,
                max_seq_len: self.max_seq_len,
            }
            .into());
        }
        Ok(())
    }

    /// Append K and V tensors of logical shape `[B, H_kv, S, d]`.
    ///
    /// Returns the new total `seq_len` after appending.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::ShapeMismatch`] if shapes do not match
    /// `[batch_size, num_kv_heads, S, head_dim]` or disagree between K and V,
    /// or [`CacheError::CapacityExceeded`] if `seq_len + S > max_seq_len`.
    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<usize> {
        let k_shape = k.shape().as_slice();
        let v_shape = v.shape().as_slice();

        if k_shape.len() != 4
            || k_shape[0] != self.batch_size
            || k_shape[1] != self.num_kv_heads
            || k_shape[3] != self.head_dim
        {
            return Err(CacheError::ShapeMismatch {
                expected: format!(
                    "[{}, {}, S, {}]",
                    self.batch_size, self.num_kv_heads, self.head_dim
                ),
                actual: k_shape.to_vec(),
            }
            .into());
        }
        if v_shape != k_shape {
            return Err(CacheError::ShapeMismatch {
                expected: format!("{k_shape:?}"),
                actual: v_shape.to_vec(),
            }
            .into());
        }

        let append_len = k_shape[2];
        self.append_raw(k.as_slice(), v.as_slice(), append_len)
    }

    /// Append pre-shaped flat `[B, H_kv, append_len, d]` buffers directly.
    ///
    /// Used internally by [`crate::layers::Attention::forward_cached`] to avoid
    /// intermediate tensor allocations.
    pub(crate) fn append_raw(&mut self, k: &[f32], v: &[f32], append_len: usize) -> Result<usize> {
        self.check_capacity(append_len)?;
        let expected_len = self.batch_size * self.num_kv_heads * append_len * self.head_dim;
        if k.len() != expected_len || v.len() != expected_len {
            return Err(CacheError::ShapeMismatch {
                expected: format!(
                    "[{}, {}, {append_len}, {}] ({expected_len} elements)",
                    self.batch_size, self.num_kv_heads, self.head_dim
                ),
                actual: vec![k.len(), v.len()],
            }
            .into());
        }

        if append_len == 0 {
            return Ok(self.seq_len);
        }

        let src_stride = append_len * self.head_dim;
        let dst_stride = self.max_seq_len * self.head_dim;
        let dst_offset = self.seq_len * self.head_dim;

        for bh in 0..(self.batch_size * self.num_kv_heads) {
            let src_start = bh * src_stride;
            let dst_start = bh * dst_stride + dst_offset;
            self.k_buf[dst_start..dst_start + src_stride]
                .copy_from_slice(&k[src_start..src_start + src_stride]);
            self.v_buf[dst_start..dst_start + src_stride]
                .copy_from_slice(&v[src_start..src_start + src_stride]);
        }

        self.seq_len += append_len;
        Ok(self.seq_len)
    }

    /// Contiguous slice of cached keys for `(batch, kv_head)` of length
    /// `seq_len * head_dim` (row-major `[seq_len, head_dim]`).
    ///
    /// Returns `None` if `batch >= batch_size` or `kv_head >= num_kv_heads`.
    #[must_use]
    pub fn k_head_slice(&self, batch: usize, kv_head: usize) -> Option<&[f32]> {
        if batch >= self.batch_size || kv_head >= self.num_kv_heads {
            return None;
        }
        let bh = batch * self.num_kv_heads + kv_head;
        let start = bh * self.max_seq_len * self.head_dim;
        let len = self.seq_len * self.head_dim;
        Some(&self.k_buf[start..start + len])
    }

    /// Contiguous slice of cached values for `(batch, kv_head)` of length
    /// `seq_len * head_dim` (row-major `[seq_len, head_dim]`).
    ///
    /// Returns `None` if `batch >= batch_size` or `kv_head >= num_kv_heads`.
    #[must_use]
    pub fn v_head_slice(&self, batch: usize, kv_head: usize) -> Option<&[f32]> {
        if batch >= self.batch_size || kv_head >= self.num_kv_heads {
            return None;
        }
        let bh = batch * self.num_kv_heads + kv_head;
        let start = bh * self.max_seq_len * self.head_dim;
        let len = self.seq_len * self.head_dim;
        Some(&self.v_buf[start..start + len])
    }

    /// Materialize the logical cached keys tensor `[B, H_kv, seq_len, d]`.
    ///
    /// # Errors
    ///
    /// Propagates any [`crate::tensor::TensorError`] (infallible for valid
    /// cache invariants).
    pub fn keys_tensor(&self) -> Result<Tensor> {
        self.materialize(&self.k_buf)
    }

    /// Materialize the logical cached values tensor `[B, H_kv, seq_len, d]`.
    ///
    /// # Errors
    ///
    /// Propagates any [`crate::tensor::TensorError`] (infallible for valid
    /// cache invariants).
    pub fn values_tensor(&self) -> Result<Tensor> {
        self.materialize(&self.v_buf)
    }

    fn materialize(&self, buf: &[f32]) -> Result<Tensor> {
        let shape = Shape::new([
            self.batch_size,
            self.num_kv_heads,
            self.seq_len,
            self.head_dim,
        ])?;
        let active = self.seq_len * self.head_dim;
        let stride = self.max_seq_len * self.head_dim;
        let mut out = Vec::with_capacity(self.batch_size * self.num_kv_heads * active);
        for bh in 0..(self.batch_size * self.num_kv_heads) {
            let start = bh * stride;
            out.extend_from_slice(&buf[start..start + active]);
        }
        Tensor::from_vec(out, shape)
    }
}

/// Multi-layer KV cache owning one [`LayerKvCache`] per transformer block.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
    batch_size: usize,
    num_kv_heads: usize,
    max_seq_len: usize,
    head_dim: usize,
}

impl KvCache {
    /// Allocate an empty KV cache for `num_layers` transformer blocks.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidConfig`] if `num_layers == 0` or any layer
    /// dimension is invalid.
    pub fn new(
        num_layers: usize,
        batch_size: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if num_layers == 0 {
            return Err(CacheError::InvalidConfig {
                reason: "num_layers must be > 0".into(),
            }
            .into());
        }

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(LayerKvCache::new(
                batch_size,
                num_kv_heads,
                max_seq_len,
                head_dim,
            )?);
        }

        debug!(
            num_layers,
            batch_size, num_kv_heads, max_seq_len, head_dim, "allocated KvCache"
        );

        Ok(Self {
            layers,
            batch_size,
            num_kv_heads,
            max_seq_len,
            head_dim,
        })
    }

    /// Allocate a KV cache sized to `config.context_length` for `batch_size`.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidConfig`] if dimensions are invalid or
    /// overflow `usize`.
    pub fn from_config(config: &ModelConfig, batch_size: usize) -> Result<Self> {
        let max_seq_len = usize_from_u32(config.context_length, "context_length")?;
        Self::from_config_with_max_seq_len(config, batch_size, max_seq_len)
    }

    /// Allocate a KV cache from `config` with an explicit `max_seq_len` cap
    /// (`1..=config.context_length`).
    ///
    /// Useful for interactive or test runs that do not need to pre-allocate
    /// the full `context_length` window.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidConfig`] if `max_seq_len == 0` or exceeds
    /// `config.context_length`.
    pub fn from_config_with_max_seq_len(
        config: &ModelConfig,
        batch_size: usize,
        max_seq_len: usize,
    ) -> Result<Self> {
        let context_length = usize_from_u32(config.context_length, "context_length")?;
        if max_seq_len > context_length {
            return Err(CacheError::InvalidConfig {
                reason: format!(
                    "max_seq_len ({max_seq_len}) exceeds model context_length ({context_length})"
                ),
            }
            .into());
        }
        let num_layers = usize_from_u32(config.block_count, "block_count")?;
        let num_kv_heads = usize_from_u32(config.attention.head_count_kv, "head_count_kv")?;
        let head_dim = usize_from_u32(config.head_dim(), "head_dim")?;
        Self::new(num_layers, batch_size, num_kv_heads, max_seq_len, head_dim)
    }

    /// Number of transformer layers in this cache.
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Configured batch size `B`.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Configured KV head count `H_kv`.
    #[must_use]
    pub const fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Maximum cached sequence length.
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Per-head dimension `d`.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Cached sequence length reported by layer `0`.
    ///
    /// In normal lockstep decoding all layers advance together.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, LayerKvCache::seq_len)
    }

    /// Total allocated bytes across all layers (K + V).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::memory_bytes).sum()
    }

    /// Borrow a single layer's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::LayerOutOfRange`] if `layer >= self.num_layers()`.
    pub fn layer(&self, layer: usize) -> Result<&LayerKvCache> {
        self.layers.get(layer).ok_or_else(|| {
            CacheError::LayerOutOfRange {
                layer,
                num_layers: self.layers.len(),
            }
            .into()
        })
    }

    /// Mutably borrow a single layer's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::LayerOutOfRange`] if `layer >= self.num_layers()`.
    pub fn layer_mut(&mut self, layer: usize) -> Result<&mut LayerKvCache> {
        let num_layers = self.layers.len();
        self.layers
            .get_mut(layer)
            .ok_or_else(|| CacheError::LayerOutOfRange { layer, num_layers }.into())
    }

    /// Append `[B, H_kv, S, d]` K and V tensors to `layer`.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::LayerOutOfRange`], [`CacheError::ShapeMismatch`],
    /// or [`CacheError::CapacityExceeded`].
    pub fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<usize> {
        self.layer_mut(layer)?.append(k, v)
    }

    /// Clear all layers to `seq_len == 0` without deallocating storage.
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    /// Truncate all layers to `new_len`.
    ///
    /// Validates every layer before mutating any layer so the cache stays
    /// consistent on error.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::InvalidTruncate`] if any layer has
    /// `seq_len < new_len`.
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        for layer in &self.layers {
            if new_len > layer.seq_len() {
                return Err(CacheError::InvalidTruncate {
                    requested_len: new_len,
                    current_len: layer.seq_len(),
                }
                .into());
            }
        }
        for layer in &mut self.layers {
            layer.truncate(new_len)?;
        }
        Ok(())
    }
}

fn try_alloc_zeroed(elems: usize) -> Result<Vec<f32>> {
    let bytes = elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| CacheError::InvalidConfig {
            reason: "KV cache byte size overflowed usize".into(),
        })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(elems)
        .map_err(|_| CacheError::AllocationFailed { bytes })?;
    buf.resize(elems, 0.0);
    Ok(buf)
}

fn usize_from_u32(value: u32, name: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        CacheError::InvalidConfig {
            reason: format!("{name} ({value}) does not fit in usize"),
        }
        .into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhalanxError;
    use crate::model::{Architecture, AttentionConfig, RopeConfig};

    fn sample_config() -> ModelConfig {
        ModelConfig::from_parts(ModelConfig {
            architecture: Architecture::Llama,
            name: Some("toy".into()),
            vocab_size: Some(128),
            context_length: 32,
            embedding_length: 16,
            feed_forward_length: 32,
            block_count: 2,
            attention: AttentionConfig {
                head_count: 4,
                head_count_kv: 2,
                key_length: 4,
                value_length: 4,
            },
            rope: RopeConfig {
                dimension_count: 4,
                freq_base: 10_000.0,
                scaling: None,
            },
            rms_norm_eps: 1e-5,
        })
        .unwrap()
    }

    #[test]
    fn layer_cache_append_and_materialize_round_trip() {
        let mut cache = LayerKvCache::new(1, 2, 8, 4).unwrap();
        assert!(cache.is_empty());
        assert_eq!(cache.remaining_capacity(), 8);

        #[allow(clippy::cast_precision_loss)]
        let k0 = Tensor::from_vec(
            (0..2 * 3 * 4).map(|i| i as f32).collect(),
            Shape::new([1, 2, 3, 4]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let v0 = Tensor::from_vec(
            (0..2 * 3 * 4).map(|i| -(i as f32)).collect(),
            Shape::new([1, 2, 3, 4]).unwrap(),
        )
        .unwrap();

        let len = cache.append(&k0, &v0).unwrap();
        assert_eq!(len, 3);
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.remaining_capacity(), 5);
        assert_eq!(cache.keys_tensor().unwrap(), k0);
        assert_eq!(cache.values_tensor().unwrap(), v0);

        // Append one more decode token.
        let k1 = Tensor::from_vec(
            vec![100.0, 101.0, 102.0, 103.0, 200.0, 201.0, 202.0, 203.0],
            Shape::new([1, 2, 1, 4]).unwrap(),
        )
        .unwrap();
        let v1 = Tensor::from_vec(
            vec![
                -100.0, -101.0, -102.0, -103.0, -200.0, -201.0, -202.0, -203.0,
            ],
            Shape::new([1, 2, 1, 4]).unwrap(),
        )
        .unwrap();
        let len = cache.append(&k1, &v1).unwrap();
        assert_eq!(len, 4);

        let keys = cache.keys_tensor().unwrap();
        assert_eq!(keys.shape().as_slice(), &[1, 2, 4, 4]);
        // Head 0, pos 3 should be [100, 101, 102, 103]
        assert_eq!(
            &cache.k_head_slice(0, 0).unwrap()[3 * 4..4 * 4],
            &[100.0, 101.0, 102.0, 103.0]
        );
        // Head 1, pos 3 should be [200, 201, 202, 203]
        assert_eq!(
            &cache.k_head_slice(0, 1).unwrap()[3 * 4..4 * 4],
            &[200.0, 201.0, 202.0, 203.0]
        );
    }

    #[test]
    fn overflow_is_hard_error_and_leaves_cache_unchanged() {
        let mut cache = LayerKvCache::new(1, 2, 4, 4).unwrap();
        let k = Tensor::ones([1, 2, 3, 4]).unwrap();
        let v = Tensor::ones([1, 2, 3, 4]).unwrap();
        assert_eq!(cache.append(&k, &v).unwrap(), 3);

        let k2 = Tensor::ones([1, 2, 2, 4]).unwrap();
        let v2 = Tensor::ones([1, 2, 2, 4]).unwrap();
        let err = cache.append(&k2, &v2).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::CapacityExceeded {
                current_len: 3,
                append_len: 2,
                max_seq_len: 4
            })
        ));
        // Unchanged on error.
        assert_eq!(cache.seq_len(), 3);
    }

    #[test]
    fn rejects_shape_mismatch_and_zero_dims() {
        let err = LayerKvCache::new(0, 2, 4, 4).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::InvalidConfig { .. })
        ));

        let mut cache = LayerKvCache::new(1, 2, 8, 4).unwrap();
        let bad_k = Tensor::ones([1, 3, 1, 4]).unwrap();
        let v = Tensor::ones([1, 2, 1, 4]).unwrap();
        let err = cache.append(&bad_k, &v).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::ShapeMismatch { .. })
        ));

        let ok_k = Tensor::ones([1, 2, 2, 4]).unwrap();
        let err = cache.append(&ok_k, &v).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn clear_and_truncate_preserve_allocated_capacity() {
        let mut cache = LayerKvCache::new(2, 2, 6, 4).unwrap();
        let bytes_before = cache.memory_bytes();
        let k = Tensor::ones([2, 2, 4, 4]).unwrap();
        let v = Tensor::ones([2, 2, 4, 4]).unwrap();
        cache.append(&k, &v).unwrap();
        assert_eq!(cache.seq_len(), 4);

        cache.truncate(2).unwrap();
        assert_eq!(cache.seq_len(), 2);
        assert_eq!(
            cache.keys_tensor().unwrap().shape().as_slice(),
            &[2, 2, 2, 4]
        );

        let err = cache.truncate(3).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::InvalidTruncate {
                requested_len: 3,
                current_len: 2
            })
        ));

        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.memory_bytes(), bytes_before);
    }

    #[test]
    fn kv_cache_from_config_and_layer_bounds() {
        let cfg = sample_config();
        let mut cache = KvCache::from_config(&cfg, 1).unwrap();
        assert_eq!(cache.num_layers(), 2);
        assert_eq!(cache.num_kv_heads(), 2);
        assert_eq!(cache.max_seq_len(), 32);
        assert_eq!(cache.head_dim(), 4);
        // 2 layers * 2 (K+V) * 1 * 2 * 32 * 4 * 4 bytes = 4096 bytes
        assert_eq!(cache.memory_bytes(), 2 * 2 * 2 * 32 * 4 * 4);

        let err = cache.layer(2).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::LayerOutOfRange {
                layer: 2,
                num_layers: 2
            })
        ));

        let k = Tensor::ones([1, 2, 3, 4]).unwrap();
        let v = Tensor::ones([1, 2, 3, 4]).unwrap();
        cache.append(0, &k, &v).unwrap();
        cache.append(1, &k, &v).unwrap();
        assert_eq!(cache.seq_len(), 3);
        cache.truncate(1).unwrap();
        assert_eq!(cache.layer(0).unwrap().seq_len(), 1);
        assert_eq!(cache.layer(1).unwrap().seq_len(), 1);
        cache.clear();
        assert_eq!(cache.seq_len(), 0);
    }

    #[test]
    fn from_config_with_capped_max_seq_len() {
        let cfg = sample_config();
        let cache = KvCache::from_config_with_max_seq_len(&cfg, 1, 16).unwrap();
        assert_eq!(cache.max_seq_len(), 16);

        let err = KvCache::from_config_with_max_seq_len(&cfg, 1, 64).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn allocation_failure_returns_error_instead_of_aborting() {
        // Requesting ~1 EiB of floats must fail fallibly rather than aborting.
        let err = LayerKvCache::new(1, 1, 1 << 40, 1 << 18).unwrap_err();
        assert!(matches!(
            err,
            PhalanxError::Cache(CacheError::AllocationFailed { .. })
        ));
    }
}
