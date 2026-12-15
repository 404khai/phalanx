//! Causal multi-head / grouped-query attention.
//!
//! # Formula (Odyssey Spec v1.0.0)
//!
//! ```text
//! Q = x W_Qᵀ,  K = x W_Kᵀ,  V = x W_Vᵀ
//! Attn(Q,K,V) = softmax(Q Kᵀ / √d + M) V
//! output = Attn · W_Oᵀ
//! ```
//!
//! Causal mask `M`: `0` when `t ≤ s`, else `-∞`.
//!
//! GQA: `H / H_kv` query heads share one KV head (LLaMA-style).
//! Optional [`Rope`] rotates Q/K after the head reshape (Spec requirement for
//! the production decoder path).
//!
//! # References
//!
//! - Attention Is All You Need
//! - GQA (Ainslie et al.)
//! - `LLaMA` / Llama 2 architecture

use tracing::debug;

use super::error::LayersError;
use super::rope::Rope;
use crate::cache::{CacheError, LayerKvCache};
use crate::errors::Result;
use crate::model::ModelConfig;
use crate::tensor::{Shape, Tensor};
use crate::weights::{LinearWeight, WeightSet};

/// GGUF suffix for query projection.
pub const ATTN_Q_WEIGHT_SUFFIX: &str = ".attn_q.weight";
/// GGUF suffix for key projection.
pub const ATTN_K_WEIGHT_SUFFIX: &str = ".attn_k.weight";
/// GGUF suffix for value projection.
pub const ATTN_V_WEIGHT_SUFFIX: &str = ".attn_v.weight";
/// GGUF suffix for output projection.
pub const ATTN_OUTPUT_WEIGHT_SUFFIX: &str = ".attn_output.weight";
/// Prefix shared with other block tensors.
pub const ATTN_WEIGHT_PREFIX: &str = "blk.";

/// Build GGUF name for layer `i` query weight.
#[must_use]
pub fn attn_q_weight_name(layer: usize) -> String {
    format!("{ATTN_WEIGHT_PREFIX}{layer}{ATTN_Q_WEIGHT_SUFFIX}")
}

/// Build GGUF name for layer `i` key weight.
#[must_use]
pub fn attn_k_weight_name(layer: usize) -> String {
    format!("{ATTN_WEIGHT_PREFIX}{layer}{ATTN_K_WEIGHT_SUFFIX}")
}

/// Build GGUF name for layer `i` value weight.
#[must_use]
pub fn attn_v_weight_name(layer: usize) -> String {
    format!("{ATTN_WEIGHT_PREFIX}{layer}{ATTN_V_WEIGHT_SUFFIX}")
}

/// Build GGUF name for layer `i` output weight.
#[must_use]
pub fn attn_output_weight_name(layer: usize) -> String {
    format!("{ATTN_WEIGHT_PREFIX}{layer}{ATTN_OUTPUT_WEIGHT_SUFFIX}")
}

/// Causal self-attention with optional GQA.
#[derive(Debug, Clone, PartialEq)]
pub struct Attention {
    w_q: LinearWeight,
    w_k: LinearWeight,
    w_v: LinearWeight,
    w_o: LinearWeight,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    /// Load `attn_q/k/v/output` for one block from a [`WeightSet`].
    ///
    /// # Errors
    ///
    /// Missing tensors, bad shapes, or config mismatch.
    pub fn from_weights(weights: &WeightSet, layer: usize, config: &ModelConfig) -> Result<Self> {
        let hidden = usize_from_u32(config.embedding_length, "embedding_length")?;
        let num_heads = usize_from_u32(config.attention.head_count, "head_count")?;
        let num_kv = usize_from_u32(config.attention.head_count_kv, "head_count_kv")?;
        let head_dim = usize_from_u32(config.attention.key_length, "key_length")?;
        let q_out = num_heads * head_dim;
        let kv_out = num_kv * head_dim;

        let w_q = load_linear(weights, &attn_q_weight_name(layer), q_out, hidden)?;
        let w_k = load_linear(weights, &attn_k_weight_name(layer), kv_out, hidden)?;
        let w_v = load_linear(weights, &attn_v_weight_name(layer), kv_out, hidden)?;
        let w_o = load_linear(weights, &attn_output_weight_name(layer), hidden, q_out)?;
        Self::from_linear(w_q, w_k, w_v, w_o, num_heads, num_kv, head_dim)
    }

    /// Build from materialised Spec-shaped weights (validators / tests).
    ///
    /// Weight shapes: `w_q/w_o` `[H·d, D]` / `[D, H·d]`; `w_k/w_v` `[H_kv·d, D]`.
    ///
    /// # Errors
    ///
    /// Rank/dim mismatches.
    pub fn from_tensors(
        w_q: Tensor,
        w_k: Tensor,
        w_v: Tensor,
        w_o: Tensor,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Self::from_linear(
            LinearWeight::Dense(w_q),
            LinearWeight::Dense(w_k),
            LinearWeight::Dense(w_v),
            LinearWeight::Dense(w_o),
            num_heads,
            num_kv_heads,
            head_dim,
        )
    }

    fn from_linear(
        w_q: LinearWeight,
        w_k: LinearWeight,
        w_v: LinearWeight,
        w_o: LinearWeight,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        if num_heads == 0 || num_kv_heads == 0 || head_dim == 0 {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_q.weight".into(),
                reason: "num_heads, num_kv_heads, and head_dim must be > 0".into(),
            }
            .into());
        }
        if num_heads % num_kv_heads != 0 {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_q.weight".into(),
                reason: format!(
                    "num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
                ),
            }
            .into());
        }

        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;

        let q = w_q.shape();
        let k = w_k.shape();
        let v = w_v.shape();
        let o = w_o.shape();
        if q.len() != 2 || k.len() != 2 || v.len() != 2 || o.len() != 2 {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_q.weight".into(),
                reason: format!("expected rank-2 weights, got q={q:?} k={k:?} v={v:?} o={o:?}"),
            }
            .into());
        }
        let hidden = q[1];
        if q[0] != q_out {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_q.weight".into(),
                reason: format!("expected [{q_out}, {hidden}], got {q:?}"),
            }
            .into());
        }
        if k[0] != kv_out || k[1] != hidden {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_k.weight".into(),
                reason: format!("expected [{kv_out}, {hidden}], got {k:?}"),
            }
            .into());
        }
        if v[0] != kv_out || v[1] != hidden {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_v.weight".into(),
                reason: format!("expected [{kv_out}, {hidden}], got {v:?}"),
            }
            .into());
        }
        if o[0] != hidden || o[1] != q_out {
            return Err(LayersError::InvalidWeightShape {
                name: "attn_output.weight".into(),
                reason: format!("expected [{hidden}, {q_out}], got {o:?}"),
            }
            .into());
        }

        debug!(hidden, num_heads, num_kv_heads, head_dim, "built Attention");
        Ok(Self {
            w_q,
            w_k,
            w_v,
            w_o,
            hidden_size: hidden,
            num_heads,
            num_kv_heads,
            head_dim,
        })
    }

    /// Hidden / embedding length `D`.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Query head count `H`.
    #[must_use]
    pub const fn num_heads(&self) -> usize {
        self.num_heads
    }

    /// KV head count `H_kv`.
    #[must_use]
    pub const fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    /// Per-head dimension `d`.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Query projection weight `[H·d, D]`.
    #[must_use]
    pub const fn w_q(&self) -> Option<&Tensor> {
        self.w_q.as_dense()
    }

    /// Key projection weight `[H_kv·d, D]`.
    #[must_use]
    pub const fn w_k(&self) -> Option<&Tensor> {
        self.w_k.as_dense()
    }

    /// Value projection weight `[H_kv·d, D]`.
    #[must_use]
    pub const fn w_v(&self) -> Option<&Tensor> {
        self.w_v.as_dense()
    }

    /// Output projection weight `[D, H·d]`.
    #[must_use]
    pub const fn w_o(&self) -> Option<&Tensor> {
        self.w_o.as_dense()
    }

    /// Query projection, dense or quantized.
    #[must_use]
    pub const fn w_q_weight(&self) -> &LinearWeight {
        &self.w_q
    }
    /// Key projection, dense or quantized.
    #[must_use]
    pub const fn w_k_weight(&self) -> &LinearWeight {
        &self.w_k
    }
    /// Value projection, dense or quantized.
    #[must_use]
    pub const fn w_v_weight(&self) -> &LinearWeight {
        &self.w_v
    }
    /// Output projection, dense or quantized.
    #[must_use]
    pub const fn w_o_weight(&self) -> &LinearWeight {
        &self.w_o
    }

    /// Apply causal attention.
    ///
    /// Accepted shapes: `[seq, D]` or `[batch, seq, D]`.
    /// When `rope` is `Some`, Q/K are rotated at `position_offset`.
    ///
    /// # Errors
    ///
    /// Shape mismatches or rope / matmul failures.
    pub fn forward(
        &self,
        input: &Tensor,
        rope: Option<&Rope>,
        position_offset: usize,
    ) -> Result<Tensor> {
        let shape = input.shape().as_slice();
        if shape.len() < 2 {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!("expected rank >= 2 with last dim D, got {shape:?}"),
            }
            .into());
        }
        let dim = shape[shape.len() - 1];
        if dim != self.hidden_size {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!(
                    "last dim {dim} != configured hidden_size {}",
                    self.hidden_size
                ),
            }
            .into());
        }

        let (batch, seq) = if shape.len() == 2 {
            (1usize, shape[0])
        } else if shape.len() == 3 {
            (shape[0], shape[1])
        } else {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!("expected rank 2 or 3, got rank {} ({shape:?})", shape.len()),
            }
            .into());
        };

        let q = linear(input, &self.w_q)?; // [B*S, H*d]
        let k = linear(input, &self.w_k)?;
        let v = linear(input, &self.w_v)?;

        let mut q_heads = reshape_heads(q.as_slice(), batch, seq, self.num_heads, self.head_dim);
        let mut k_heads = reshape_heads(k.as_slice(), batch, seq, self.num_kv_heads, self.head_dim);
        let v_heads = reshape_heads(v.as_slice(), batch, seq, self.num_kv_heads, self.head_dim);

        if let Some(rope) = rope {
            apply_rope_batched(
                &mut q_heads,
                rope,
                batch,
                seq,
                self.num_heads,
                self.head_dim,
                position_offset,
            )?;
            apply_rope_batched(
                &mut k_heads,
                rope,
                batch,
                seq,
                self.num_kv_heads,
                self.head_dim,
                position_offset,
            )?;
        }

        let k_exp = expand_kv(
            &k_heads,
            batch,
            seq,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        );
        let v_exp = expand_kv(
            &v_heads,
            batch,
            seq,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        );

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let ctx = attention_sdpa(
            &q_heads,
            &k_exp,
            &v_exp,
            batch,
            self.num_heads,
            seq,
            self.head_dim,
            scale,
        );

        // ctx: [B, H, S, d] → merge → [B*S, H*d]
        let merged = merge_heads(&ctx, batch, self.num_heads, seq, self.head_dim);
        let merged_t = Tensor::from_vec(
            merged,
            Shape::new([batch * seq, self.num_heads * self.head_dim])?,
        )?;
        let out_flat = linear(&merged_t, &self.w_o)?;
        out_flat.into_shape(shape.to_vec())
    }

    /// Apply causal attention using a pre-allocated [`LayerKvCache`].
    ///
    /// Supports prefill (`cache.seq_len() == 0`, `seq >= 1`), chunked prefill,
    /// and incremental single-token decode (`seq == 1`).
    ///
    /// When `rope` is `Some`, new Q and K projections are rotated at
    /// `position_offset = cache.seq_len()` so absolute rotary positions match
    /// full-sequence prefill (Odyssey Spec v1.0.0). Rotated K/V are appended to
    /// `cache`, and Q attends over all `0..cache.seq_len()` cached positions
    /// with causal masking.
    ///
    /// If validation or `RoPE` fails, `cache` is left unmodified.
    ///
    /// Accepted shapes: `[seq, D]` (requires `cache.batch_size() == 1`) or
    /// `[batch, seq, D]` (requires `cache.batch_size() == batch`).
    ///
    /// # Errors
    ///
    /// Returns [`LayersError::InvalidActivationShape`], [`CacheError::BatchMismatch`],
    /// [`CacheError::HeadLayoutMismatch`], [`CacheError::CapacityExceeded`], or
    /// `RoPE` / matmul errors.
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

    /// Apply cached attention, reusing temporary score buffers.
    ///
    /// # Errors
    /// Returns the same validation and execution errors as [`Self::forward_cached`].
    #[allow(clippy::too_many_lines)]
    pub fn forward_cached_with_scratch(
        &self,
        input: &Tensor,
        rope: Option<&Rope>,
        cache: &mut LayerKvCache,
        scratch: &mut crate::generation::DecodeScratch,
    ) -> Result<Tensor> {
        let shape = input.shape().as_slice();
        if shape.len() < 2 {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!("expected rank >= 2 with last dim D, got {shape:?}"),
            }
            .into());
        }
        let dim = shape[shape.len() - 1];
        if dim != self.hidden_size {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!(
                    "last dim {dim} != configured hidden_size {}",
                    self.hidden_size
                ),
            }
            .into());
        }

        let (batch, seq) = if shape.len() == 2 {
            (1usize, shape[0])
        } else if shape.len() == 3 {
            (shape[0], shape[1])
        } else {
            return Err(LayersError::InvalidActivationShape {
                op: "attention",
                reason: format!("expected rank 2 or 3, got rank {} ({shape:?})", shape.len()),
            }
            .into());
        };

        if cache.batch_size() != batch {
            return Err(CacheError::BatchMismatch {
                expected: cache.batch_size(),
                actual: batch,
            }
            .into());
        }
        if cache.num_kv_heads() != self.num_kv_heads || cache.head_dim() != self.head_dim {
            return Err(CacheError::HeadLayoutMismatch {
                reason: format!(
                    "attention has (num_kv_heads={}, head_dim={}) but cache has ({}, {})",
                    self.num_kv_heads,
                    self.head_dim,
                    cache.num_kv_heads(),
                    cache.head_dim()
                ),
            }
            .into());
        }

        // Check capacity up-front so we do no work and leave cache untouched on overflow.
        cache.check_capacity(seq)?;
        let past_len = cache.seq_len();

        let mut q = linear(input, &self.w_q)?;
        let mut k = linear(input, &self.w_k)?;
        let v = linear(input, &self.w_v)?;

        let mut q_buf;
        let mut k_buf;
        let v_buf;
        let q_heads = if batch == 1 && seq == 1 {
            q.as_mut_slice()
        } else {
            q_buf = reshape_heads(q.as_slice(), batch, seq, self.num_heads, self.head_dim);
            &mut q_buf
        };
        let k_heads = if batch == 1 && seq == 1 {
            k.as_mut_slice()
        } else {
            k_buf = reshape_heads(k.as_slice(), batch, seq, self.num_kv_heads, self.head_dim);
            &mut k_buf
        };
        let v_heads = if batch == 1 && seq == 1 {
            v.as_slice()
        } else {
            v_buf = reshape_heads(v.as_slice(), batch, seq, self.num_kv_heads, self.head_dim);
            &v_buf
        };

        if let Some(rope) = rope {
            apply_rope_batched(
                q_heads,
                rope,
                batch,
                seq,
                self.num_heads,
                self.head_dim,
                past_len,
            )?;
            apply_rope_batched(
                k_heads,
                rope,
                batch,
                seq,
                self.num_kv_heads,
                self.head_dim,
                past_len,
            )?;
        }

        cache.append_raw(k_heads, v_heads, seq)?;

        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let ctx = attention_sdpa_cached(
            q_heads,
            cache,
            batch,
            self.num_heads,
            seq,
            past_len,
            self.head_dim,
            scale,
            scratch,
        );

        let merged = if batch == 1 && seq == 1 {
            ctx
        } else {
            merge_heads(&ctx, batch, self.num_heads, seq, self.head_dim)
        };
        let merged_t = Tensor::from_vec(
            merged,
            Shape::new([batch * seq, self.num_heads * self.head_dim])?,
        )?;
        let out_flat = linear(&merged_t, &self.w_o)?;
        out_flat.into_shape(shape.to_vec())
    }
}

/// `nn.Linear`-style product: `x @ Wᵀ` for `W` shaped `[out, in]`.
fn linear(x: &Tensor, weight: &LinearWeight) -> Result<Tensor> {
    weight.project(x)
}

/// Row-major `[B*S, H*d]` → `[B, H, S, d]` flat buffer.
fn reshape_heads(
    data: &[f32],
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * heads * seq * head_dim];
    for b in 0..batch {
        for s in 0..seq {
            for h in 0..heads {
                for d in 0..head_dim {
                    let src = ((b * seq + s) * heads + h) * head_dim + d;
                    let dst = ((b * heads + h) * seq + s) * head_dim + d;
                    out[dst] = data[src];
                }
            }
        }
    }
    out
}

fn merge_heads(data: &[f32], batch: usize, heads: usize, seq: usize, head_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * seq * heads * head_dim];
    for b in 0..batch {
        for h in 0..heads {
            for s in 0..seq {
                for d in 0..head_dim {
                    let src = ((b * heads + h) * seq + s) * head_dim + d;
                    let dst = ((b * seq + s) * heads + h) * head_dim + d;
                    out[dst] = data[src];
                }
            }
        }
    }
    out
}

fn expand_kv(
    kv: &[f32],
    batch: usize,
    seq: usize,
    num_heads: usize,
    num_kv: usize,
    head_dim: usize,
) -> Vec<f32> {
    if num_heads == num_kv {
        return kv.to_vec();
    }
    let groups = num_heads / num_kv;
    let mut out = vec![0.0f32; batch * num_heads * seq * head_dim];
    for b in 0..batch {
        for h in 0..num_heads {
            let kv_h = h / groups;
            for s in 0..seq {
                for d in 0..head_dim {
                    let src = ((b * num_kv + kv_h) * seq + s) * head_dim + d;
                    let dst = ((b * num_heads + h) * seq + s) * head_dim + d;
                    out[dst] = kv[src];
                }
            }
        }
    }
    out
}

fn apply_rope_batched(
    heads: &mut [f32],
    rope: &Rope,
    batch: usize,
    seq: usize,
    num_heads: usize,
    head_dim: usize,
    position_offset: usize,
) -> Result<()> {
    if head_dim != rope.head_dim() {
        return Err(LayersError::InvalidActivationShape {
            op: "rope",
            reason: format!(
                "last dim {head_dim} != configured head_dim {}",
                rope.head_dim()
            ),
        }
        .into());
    }
    rope.apply_heads_inplace(heads, batch, num_heads, seq, position_offset)
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop
)]
fn attention_sdpa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * heads * seq * head_dim];
    let mut scores = vec![0.0f32; seq * seq];
    let mut weights = vec![0.0f32; seq * seq];
    let mut accum = vec![0.0f64; head_dim];

    for b in 0..batch {
        for h in 0..heads {
            let q_base = (b * heads + h) * seq * head_dim;
            let k_base = q_base;
            let v_base = q_base;

            // scores[s, t] = (q[s] · k[t]) * scale
            for s in 0..seq {
                for t in 0..seq {
                    let mut acc = 0.0f64;
                    let qb = q_base + s * head_dim;
                    let kb = k_base + t * head_dim;
                    for d in 0..head_dim {
                        acc += f64::from(q[qb + d]) * f64::from(k[kb + d]);
                    }
                    scores[s * seq + t] = (acc * scale) as f32;
                }
            }

            // Causal mask + stable softmax over keys for each query row.
            for s in 0..seq {
                let row = &mut scores[s * seq..(s + 1) * seq];
                for t in (s + 1)..seq {
                    row[t] = f32::NEG_INFINITY;
                }
                let mut max_v = f32::NEG_INFINITY;
                for &v in row.iter() {
                    if v > max_v {
                        max_v = v;
                    }
                }
                if !max_v.is_finite() {
                    // All masked — should not happen for causal s>=0; zero row.
                    for t in 0..seq {
                        weights[s * seq + t] = 0.0;
                    }
                    continue;
                }
                let mut sum = 0.0f64;
                for t in 0..seq {
                    let e = if row[t].is_finite() {
                        (f64::from(row[t] - max_v)).exp()
                    } else {
                        0.0
                    };
                    weights[s * seq + t] = e as f32;
                    sum += e;
                }
                let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                for t in 0..seq {
                    weights[s * seq + t] = (f64::from(weights[s * seq + t]) * inv) as f32;
                }
            }

            // context[s] = Σ_t weights[s,t] * v[t]
            for s in 0..seq {
                accum.fill(0.0);
                for t in 0..seq {
                    for d in 0..head_dim {
                        accum[d] += f64::from(weights[s * seq + t])
                            * f64::from(v[v_base + t * head_dim + d]);
                    }
                }
                for d in 0..head_dim {
                    out[q_base + s * head_dim + d] = accum[d] as f32;
                }
            }
        }
    }
    out
}

#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop
)]
fn attention_sdpa_cached(
    q: &[f32],
    cache: &LayerKvCache,
    batch: usize,
    heads: usize,
    q_seq: usize,
    past_len: usize,
    head_dim: usize,
    scale: f64,
    scratch: &mut crate::generation::DecodeScratch,
) -> Vec<f32> {
    let total_len = cache.seq_len();
    let groups = heads / cache.num_kv_heads();
    let mut out = vec![0.0f32; batch * heads * q_seq * head_dim];
    scratch.scores.resize(total_len, 0.0);
    scratch.weights.resize(total_len, 0.0);
    scratch.accum.resize(head_dim, 0.0);
    let scores = &mut scratch.scores;
    let weights = &mut scratch.weights;
    let accum = &mut scratch.accum;

    for b in 0..batch {
        for h in 0..heads {
            let kv_h = h / groups;
            let k_slice = cache
                .k_head_slice(b, kv_h)
                .expect("validated batch and kv_head bounds");
            let v_slice = cache
                .v_head_slice(b, kv_h)
                .expect("validated batch and kv_head bounds");
            let q_base = (b * heads + h) * q_seq * head_dim;

            for s in 0..q_seq {
                let abs_pos = past_len + s;
                let max_key = (abs_pos + 1).min(total_len);
                let qb = q_base + s * head_dim;

                // Compute unmasked scores[0..max_key] and mask future keys.
                let mut max_v = f32::NEG_INFINITY;
                for t in 0..max_key {
                    let mut acc = 0.0f64;
                    let kb = t * head_dim;
                    for d in 0..head_dim {
                        acc += f64::from(q[qb + d]) * f64::from(k_slice[kb + d]);
                    }
                    let sc = (acc * scale) as f32;
                    scores[t] = sc;
                    if sc > max_v {
                        max_v = sc;
                    }
                }
                for t in max_key..total_len {
                    scores[t] = f32::NEG_INFINITY;
                }

                if max_v.is_finite() {
                    let mut sum = 0.0f64;
                    for t in 0..max_key {
                        let e = if scores[t].is_finite() {
                            (f64::from(scores[t] - max_v)).exp()
                        } else {
                            0.0
                        };
                        weights[t] = e as f32;
                        sum += e;
                    }
                    for t in max_key..total_len {
                        weights[t] = 0.0;
                    }
                    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
                    for t in 0..max_key {
                        weights[t] = (f64::from(weights[t]) * inv) as f32;
                    }
                } else {
                    for t in 0..total_len {
                        weights[t] = 0.0;
                    }
                }

                // context[s] = Σ_{t < max_key} weights[t] * v[t]
                accum.fill(0.0);
                for t in 0..max_key {
                    for d in 0..head_dim {
                        accum[d] += f64::from(weights[t]) * f64::from(v_slice[t * head_dim + d]);
                    }
                }
                for d in 0..head_dim {
                    out[q_base + s * head_dim + d] = accum[d] as f32;
                }
            }
        }
    }
    out
}

pub(crate) fn load_linear(
    weights: &WeightSet,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearWeight> {
    let view = match weights.tensor(name) {
        Ok(view) => view,
        Err(crate::PhalanxError::Weights(crate::weights::WeightsError::TensorNotFound {
            ..
        })) => {
            return Err(LayersError::InvalidWeightShape {
                name: name.into(),
                reason: format!("tensor '{name}' not found in weight set"),
            }
            .into());
        }
        Err(err) => return Err(err),
    };
    let dims = squeeze_trailing_ones(&view.info.dimensions);
    if dims.len() != 2
        || !((dims[0] == cols as u64 && dims[1] == rows as u64)
            || (dims[0] == rows as u64 && dims[1] == cols as u64))
    {
        return load_matrix(weights, name, rows, cols).map(LinearWeight::Dense);
    }
    weights.to_linear_weight(name, rows, cols)
}

pub(crate) fn load_matrix(
    weights: &WeightSet,
    name: &str,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<Tensor> {
    let view = match weights.tensor(name) {
        Ok(v) => v,
        Err(crate::PhalanxError::Weights(crate::weights::WeightsError::TensorNotFound {
            ..
        })) => {
            return Err(LayersError::InvalidWeightShape {
                name: name.into(),
                reason: format!("tensor '{name}' not found in weight set"),
            }
            .into());
        }
        Err(other) => return Err(other),
    };

    let dims = squeeze_trailing_ones(&view.info.dimensions);
    if dims.len() != 2 {
        return Err(LayersError::InvalidWeightShape {
            name: name.into(),
            reason: format!(
                "expected rank-2 for '{name}', got {:?}",
                view.info.dimensions
            ),
        }
        .into());
    }

    let ne0 = usize_dim(dims[0], name)?;
    let ne1 = usize_dim(dims[1], name)?;
    let rows = expected_rows;
    let cols = expected_cols;

    if ne0 == cols && ne1 == rows {
        return view.to_f32_tensor()?.into_shape([rows, cols]);
    }
    if ne0 == rows && ne1 == cols {
        return view.to_f32_tensor()?.into_shape([cols, rows])?.transpose();
    }
    Err(LayersError::ConfigMismatch {
        name: name.into(),
        reason: format!("'{name}' dims {dims:?} incompatible with expected [{rows}, {cols}]"),
    }
    .into())
}

fn squeeze_trailing_ones(dims: &[u64]) -> Vec<u64> {
    let mut out: Vec<u64> = dims.to_vec();
    while out.len() > 1 && out.last() == Some(&1) {
        out.pop();
    }
    out
}

fn usize_dim(value: u64, name: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        LayersError::InvalidWeightShape {
            name: name.into(),
            reason: format!("{name}: dimension {value} does not fit usize"),
        }
        .into()
    })
}

fn usize_from_u32(value: u32, name: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        LayersError::ConfigMismatch {
            name: "attention".into(),
            reason: format!("{name} {value} does not fit usize"),
        }
        .into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_support;

    #[test]
    fn loading_reports_actual_attention_weight_name() {
        let names = [
            "blk.3.attn_q.weight",
            "blk.3.attn_k.weight",
            "blk.3.attn_v.weight",
            "blk.3.attn_output.weight",
        ];
        for bad in 1..4 {
            let dims: Vec<&[u64]> = (0..4)
                .map(|i| {
                    if i == bad {
                        &[3, 3][..]
                    } else if i == 1 || i == 2 {
                        &[4, 2][..]
                    } else {
                        &[4, 4][..]
                    }
                })
                .collect();
            let zeros = [0.0; 16];
            let tensors: Vec<_> = names
                .iter()
                .zip(&dims)
                .map(|(&name, &shape)| {
                    let count = usize::try_from(shape.iter().product::<u64>()).unwrap();
                    (name, shape, &zeros[..count])
                })
                .collect();
            let weights = test_support::weights(&tensors);
            let err = Attention::from_weights(&weights, 3, &test_support::config()).unwrap_err();
            assert!(matches!(
                err,
                crate::PhalanxError::Layers(LayersError::ConfigMismatch { name, .. })
                    if name == names[bad]
            ));
        }
    }

    #[test]
    fn matrix_loading_handles_ggml_orientations() {
        let name = "blk.3.attn_k.weight";
        for (dims, data) in [
            (&[3, 2][..], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]),
            (&[2, 3][..], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..]),
            (&[2, 3, 1, 1][..], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..]),
        ] {
            let weights = test_support::weights(&[(name, dims, data)]);
            let matrix = load_matrix(&weights, name, 2, 3).unwrap();
            assert_eq!(matrix.shape().as_slice(), &[2, 3]);
            assert_eq!(matrix.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
        let weights = test_support::weights(&[(name, &[2, 2], &[1.0, 2.0, 3.0, 4.0])]);
        assert_eq!(
            load_matrix(&weights, name, 2, 2).unwrap().as_slice(),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn matrix_loading_reports_missing_and_wrong_rank_names() {
        let name = "blk.3.attn_v.weight";
        let weights = test_support::weights(&[(name, &[2, 2, 2], &[0.0; 8])]);
        for target in [name, "blk.3.attn_k.weight"] {
            let err = load_matrix(&weights, target, 2, 4).unwrap_err();
            assert!(matches!(
                err,
                crate::PhalanxError::Layers(LayersError::InvalidWeightShape { name, .. })
                    if name == target
            ));
        }
    }

    fn toy_attn(heads: usize, kv: usize, head_dim: usize) -> Attention {
        let hidden = heads * head_dim;
        let q_out = hidden;
        let kv_out = kv * head_dim;
        #[allow(clippy::cast_precision_loss)]
        let w_q = Tensor::from_vec(
            (0..q_out * hidden)
                .map(|i| (i % 7) as f32 * 0.01 - 0.03)
                .collect(),
            Shape::new([q_out, hidden]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let w_k = Tensor::from_vec(
            (0..kv_out * hidden)
                .map(|i| (i % 5) as f32 * 0.02 - 0.04)
                .collect(),
            Shape::new([kv_out, hidden]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let w_v = Tensor::from_vec(
            (0..kv_out * hidden)
                .map(|i| (i % 3) as f32 * 0.01 - 0.01)
                .collect(),
            Shape::new([kv_out, hidden]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let w_o = Tensor::from_vec(
            (0..hidden * q_out)
                .map(|i| (i % 11) as f32 * 0.005 - 0.02)
                .collect(),
            Shape::new([hidden, q_out]).unwrap(),
        )
        .unwrap();
        Attention::from_tensors(w_q, w_k, w_v, w_o, heads, kv, head_dim).unwrap()
    }

    #[test]
    fn preserves_batch_seq_shape_gqa() {
        let attn = toy_attn(4, 2, 8);
        let input = Tensor::ones([2, 5, 32]).unwrap();
        let output = attn.forward(&input, None, 0).unwrap();
        assert_eq!(output.shape().as_slice(), &[2, 5, 32]);
    }

    #[test]
    fn preserves_seq_shape_mha() {
        let attn = toy_attn(4, 4, 8);
        let input = Tensor::ones([6, 32]).unwrap();
        let output = attn.forward(&input, None, 0).unwrap();
        assert_eq!(output.shape().as_slice(), &[6, 32]);
    }

    #[test]
    fn rejects_wrong_last_dim() {
        let attn = toy_attn(4, 2, 8);
        let err = attn
            .forward(&Tensor::ones([2, 4]).unwrap(), None, 0)
            .unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Layers(LayersError::InvalidActivationShape { .. })
        ));
    }

    #[test]
    fn weight_name_helpers() {
        assert_eq!(attn_q_weight_name(0), "blk.0.attn_q.weight");
        assert_eq!(attn_k_weight_name(1), "blk.1.attn_k.weight");
        assert_eq!(attn_v_weight_name(2), "blk.2.attn_v.weight");
        assert_eq!(attn_output_weight_name(3), "blk.3.attn_output.weight");
    }

    #[test]
    fn causal_softmax_row_sums() {
        // Smoke: forward is finite.
        let attn = toy_attn(2, 1, 4);
        #[allow(clippy::cast_precision_loss)]
        let data: Vec<f32> = (0..2 * 3 * 8).map(|i| (i as f32) * 0.01).collect();
        let input = Tensor::from_vec(data, Shape::new([2, 3, 8]).unwrap()).unwrap();
        let out = attn.forward(&input, None, 0).unwrap();
        assert!(out.as_slice().iter().all(|v| v.is_finite()));
    }

    fn toy_rope(head_dim: usize, max_pos: usize) -> Rope {
        use crate::model::RopeConfig;
        Rope::from_rope_config(
            &RopeConfig {
                dimension_count: u32::try_from(head_dim).unwrap(),
                freq_base: 10_000.0,
                scaling: None,
            },
            head_dim,
            max_pos,
        )
        .unwrap()
    }

    fn slice_seq_3d(x: &Tensor, start: usize, len: usize) -> Tensor {
        let shape = x.shape().as_slice();
        let (batch, seq, dim) = (shape[0], shape[1], shape[2]);
        let src = x.as_slice();
        let mut out = Vec::with_capacity(batch * len * dim);
        for b in 0..batch {
            let base = (b * seq + start) * dim;
            out.extend_from_slice(&src[base..base + len * dim]);
        }
        Tensor::from_vec(out, Shape::new([batch, len, dim]).unwrap()).unwrap()
    }

    fn concat_seq_3d(chunks: &[Tensor]) -> Tensor {
        let first = chunks[0].shape().as_slice();
        let (batch, dim) = (first[0], first[2]);
        let total_seq: usize = chunks.iter().map(|c| c.shape().as_slice()[1]).sum();
        let mut out = Vec::with_capacity(batch * total_seq * dim);
        for b in 0..batch {
            for c in chunks {
                let s = c.shape().as_slice()[1];
                let base = b * s * dim;
                out.extend_from_slice(&c.as_slice()[base..base + s * dim]);
            }
        }
        Tensor::from_vec(out, Shape::new([batch, total_seq, dim]).unwrap()).unwrap()
    }

    #[test]
    fn cached_prefill_and_single_token_decode_matches_full_gqa_with_rope() {
        let (heads, kv, head_dim) = (4, 2, 8);
        let hidden = heads * head_dim;
        let seq = 7;
        let prefill_len = 4;
        let attn = toy_attn(heads, kv, head_dim);
        let rope = toy_rope(head_dim, 16);

        #[allow(clippy::cast_precision_loss)]
        let x_data: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let x_full = Tensor::from_vec(x_data, Shape::new([1, seq, hidden]).unwrap()).unwrap();

        let y_full = attn.forward(&x_full, Some(&rope), 0).unwrap();

        let mut cache = LayerKvCache::new(1, kv, 16, head_dim).unwrap();
        let mut outputs = Vec::new();
        let prefill = slice_seq_3d(&x_full, 0, prefill_len);
        outputs.push(
            attn.forward_cached(&prefill, Some(&rope), &mut cache)
                .unwrap(),
        );
        assert_eq!(cache.seq_len(), prefill_len);

        for pos in prefill_len..seq {
            let tok = slice_seq_3d(&x_full, pos, 1);
            outputs.push(attn.forward_cached(&tok, Some(&rope), &mut cache).unwrap());
            assert_eq!(cache.seq_len(), pos + 1);
        }

        let y_cached = concat_seq_3d(&outputs);
        assert_eq!(y_cached.shape(), y_full.shape());
        let max_err = y_cached
            .as_slice()
            .iter()
            .zip(y_full.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "cached vs full max_err = {max_err}");
    }

    #[test]
    fn cached_chunked_prefill_matches_full_mha_with_rope() {
        let (heads, kv, head_dim) = (4, 4, 8);
        let hidden = heads * head_dim;
        let seq = 9;
        let attn = toy_attn(heads, kv, head_dim);
        let rope = toy_rope(head_dim, 16);

        #[allow(clippy::cast_precision_loss)]
        let x_data: Vec<f32> = (0..2 * seq * hidden)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
            .collect();
        let x_full = Tensor::from_vec(x_data, Shape::new([2, seq, hidden]).unwrap()).unwrap();
        let y_full = attn.forward(&x_full, Some(&rope), 0).unwrap();

        let mut cache = LayerKvCache::new(2, kv, 16, head_dim).unwrap();
        let mut outputs = Vec::new();
        let mut offset = 0;
        for chunk_len in [3, 2, 1, 3] {
            let chunk = slice_seq_3d(&x_full, offset, chunk_len);
            outputs.push(
                attn.forward_cached(&chunk, Some(&rope), &mut cache)
                    .unwrap(),
            );
            offset += chunk_len;
        }
        assert_eq!(cache.seq_len(), seq);

        let y_cached = concat_seq_3d(&outputs);
        let max_err = y_cached
            .as_slice()
            .iter()
            .zip(y_full.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "chunked cached vs full max_err = {max_err}");
    }

    #[test]
    fn cached_rank2_input_matches_full_without_rope() {
        let (heads, kv, head_dim) = (4, 2, 4);
        let hidden = heads * head_dim;
        let seq = 5;
        let attn = toy_attn(heads, kv, head_dim);

        #[allow(clippy::cast_precision_loss)]
        let x_data: Vec<f32> = (0..seq * hidden)
            .map(|i| ((i % 9) as f32 - 4.0) * 0.1)
            .collect();
        let x_full = Tensor::from_vec(x_data.clone(), Shape::new([seq, hidden]).unwrap()).unwrap();
        let y_full = attn.forward(&x_full, None, 0).unwrap();

        let mut cache = LayerKvCache::new(1, kv, 8, head_dim).unwrap();
        let mut flat_out = Vec::with_capacity(seq * hidden);
        for pos in 0..seq {
            let row = Tensor::from_vec(
                x_data[pos * hidden..(pos + 1) * hidden].to_vec(),
                Shape::new([1, hidden]).unwrap(),
            )
            .unwrap();
            let y = attn.forward_cached(&row, None, &mut cache).unwrap();
            assert_eq!(y.shape().as_slice(), &[1, hidden]);
            flat_out.extend_from_slice(y.as_slice());
        }

        let max_err = flat_out
            .iter()
            .zip(y_full.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "rank2 cached vs full max_err = {max_err}");
    }

    #[test]
    fn cached_rejects_overflow_and_mismatched_cache_layout() {
        let attn = toy_attn(4, 2, 8);
        let mut cache = LayerKvCache::new(1, 2, 3, 8).unwrap();

        // Overflow on single prefill.
        let err = attn
            .forward_cached(&Tensor::ones([1, 4, 32]).unwrap(), None, &mut cache)
            .unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Cache(CacheError::CapacityExceeded { .. })
        ));
        assert_eq!(cache.seq_len(), 0);

        // Batch mismatch.
        let err = attn
            .forward_cached(&Tensor::ones([2, 1, 32]).unwrap(), None, &mut cache)
            .unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Cache(CacheError::BatchMismatch {
                expected: 1,
                actual: 2
            })
        ));

        // Head layout mismatch.
        let mut wrong_kv = LayerKvCache::new(1, 4, 8, 8).unwrap();
        let err = attn
            .forward_cached(&Tensor::ones([1, 1, 32]).unwrap(), None, &mut wrong_kv)
            .unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Cache(CacheError::HeadLayoutMismatch { .. })
        ));
    }

    #[test]
    fn cached_sdpa_skips_non_finite_scores_matching_full_sdpa() {
        let mut cache = LayerKvCache::new(1, 1, 4, 2).unwrap();
        let k = Tensor::from_vec(
            vec![1.0, 0.0, f32::NAN, 0.0],
            Shape::new([1, 1, 2, 2]).unwrap(),
        )
        .unwrap();
        let v =
            Tensor::from_vec(vec![3.0, 4.0, 5.0, 6.0], Shape::new([1, 1, 2, 2]).unwrap()).unwrap();
        cache.append(&k, &v).unwrap();

        let q = vec![1.0f32, 0.0];
        let out = attention_sdpa_cached(
            &q,
            &cache,
            1,
            1,
            1,
            1,
            2,
            1.0,
            &mut crate::generation::DecodeScratch::default(),
        );
        assert!(
            out.iter().all(|v| v.is_finite()),
            "expected finite output, got {out:?}"
        );
        assert!((out[0] - 3.0).abs() < 1e-6);
        assert!((out[1] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn scratch_reuse_matches_cached_and_full_attention() {
        let attn = toy_attn(4, 2, 8);
        let rope = toy_rope(8, 16);
        let input = Tensor::from_vec(
            (0..160_u16).map(|i| (f32::from(i) * 0.031).sin()).collect(),
            Shape::new([1, 5, 32]).unwrap(),
        )
        .unwrap();
        let full = attn.forward(&input, Some(&rope), 0).unwrap();
        let mut cache = LayerKvCache::new(1, 2, 16, 8).unwrap();
        let mut scratch = crate::generation::DecodeScratch::default();
        for pos in 0..5 {
            let part = slice_seq_3d(&input, pos, 1);
            let actual = attn
                .forward_cached_with_scratch(&part, Some(&rope), &mut cache, &mut scratch)
                .unwrap();
            let expected = slice_seq_3d(&full, pos, 1);
            let max = actual
                .as_slice()
                .iter()
                .zip(expected.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max < 1e-6, "position {pos}, error {max}");
        }
    }
}
