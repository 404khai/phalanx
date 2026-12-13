# KV Cache

Pre-allocated per-layer key/value cache for incremental autoregressive decoding.

**Spec:** [Odyssey `spec/kv_cache.md`](../../odyssey/spec/kv_cache.md)  
**Phase:** 12  
**Validator binary:** `cargo run --bin validate_kv_cache`

---

## Purpose

Causal self-attention at decode step \(t\) only depends on past keys and values \(K_{0:t}, V_{0:t}\). Caching rotated K/V projections turns per-token decode from \(O(t^2)\) full recomputation into \(O(t)\) incremental attention against cached tensors.

---

## Logical & Physical Layout

| Tensor | Logical shape | Physical buffer |
| --- | --- | --- |
| `cache_k[layer]` | `(B, H_kv, T, d)` | `[B, H_kv, max_seq_len, d]` `f32` |
| `cache_v[layer]` | `(B, H_kv, T, d)` | `[B, H_kv, max_seq_len, d]` `f32` |

- `T <= max_seq_len <= context_length`. Overflow returns `CacheError::CapacityExceeded` (hard error per Spec v1.0.0; no silent eviction).
- Buffers are allocated once at cache creation — zero heap reallocations during decode.
- `Attention::forward_cached` reads K/V directly from contiguous per-`(batch, kv_head)` slices without expanding GQA heads into a temporary copy.

---

## Prefill & Decode Flow

```mermaid
sequenceDiagram
    participant P as Prefill (0..S)
    participant C as LayerKvCache
    participant D as Decode (S, S+1, ...)
    P->>C: Project Q,K,V -> RoPE(pos=0) -> append K,V
    P->>P: Causal SDPA over 0..S
    D->>C: Project Q,K,V -> RoPE(pos=T) -> append K,V
    D->>D: Attend Q_new to cached 0..T+1
```

RoPE positions always use `position_offset = cache.seq_len()` before appending, matching full-sequence prefill indices.

---

## API

```rust
use phalanx::{Attention, KvCache, ModelConfig, Rope};

let mut cache = KvCache::from_config(&config, /*batch_size*/ 1)?;

// Prefill
let y_prefill = attn.forward_cached(&prompt_x, Some(&rope), cache.layer_mut(0)?)?;

// Incremental single-token decode
let y_step = attn.forward_cached(&next_x, Some(&rope), cache.layer_mut(0)?)?;
```

To cap memory for short runs, use `KvCache::from_config_with_max_seq_len(&config, batch_size, max_seq_len)`. `clear()` resets `seq_len` to `0` without deallocating; `truncate(new_len)` rewinds for prefix reuse or rollback.

---

## Tradeoffs

| Choice | Pros | Cons |
| --- | --- | --- |
| **Pre-allocated `[B, H_kv, max_seq_len, d]` (chosen)** | Zero decode reallocs; contiguous per-head slices; simple Spec parity | Reserves full `max_seq_len` upfront (mitigated by `from_config_with_max_seq_len`) |
| Dynamic `Vec` growth per step | Minimal initial RAM | Reallocates and copies on every decode step |
| Paged / block-table KV cache | High batching utilization | Deferred past Spec v1.0.0 |
