# Architecture — Phase 12

This document tracks architectural intent as Phalanx grows. Update it every
phase; the README embeds a summary diagram for quick reading.

## Goals

- **Correctness first** — wrong logits are worse than slow logits.
- **Readable systems code** — senior engineers should navigate without tribal knowledge.
- **Incremental completeness** — each phase ships a compiling, tested slice.
- **Educational clarity** — diagrams and notes explain *why*, not only *what*.
- **Odyssey parity** — Rule 6: claim Spec compliance only after `validate_*` PASSes.

## Phase 12 component map

```mermaid
flowchart TB
    main["main.rs"]
    lib["lib.rs"]
    errors["errors::PhalanxError"]
    gguf["gguf::GgufFile"]
    tok["tokenizer::Tokenizer"]
    weights["weights::WeightSet"]
    model["model::ModelConfig"]
    emb["layers::EmbeddingTable"]
    rope["layers::Rope"]
    rms["layers::RmsNorm"]
    ffn["layers::SwiGlu"]
    attn["layers::Attention"]
    cache["cache::KvCache"]
    tensor["tensor::Tensor"]

    main --> lib
    lib --> errors
    lib --> gguf
    lib --> tok
    lib --> weights
    lib --> model
    lib --> emb
    lib --> rope
    lib --> rms
    lib --> ffn
    lib --> attn
    lib --> cache
    lib --> tensor
    tok --> gguf
    weights --> gguf
    model --> gguf
    emb --> weights
    emb --> model
    rope --> model
    rms --> model
    rms --> weights
    ffn --> model
    ffn --> weights
    attn --> model
    attn --> weights
    attn --> cache
    cache --> model
    emb --> tensor
    rope --> tensor
    rms --> tensor
    ffn --> tensor
    attn --> tensor
    cache --> tensor
```

### Responsibilities

| Component | Responsibility | Non-goals |
|---|---|---|
| `cache::KvCache` | Pre-allocated per-layer K/V buffers | Paged / quantized KV |
| `layers::Attention` | Causal GQA/MHA + RoPE + cached decode | FlashAttention |
| `layers::SwiGlu` | Gated FFN forward | Residuals |
| `layers::RmsNorm` | γ ⊙ x / RMS(x) | Residuals |
| `layers::TransformerBlock` | Pre-norm attention and FFN residuals | Generation |
| `model::LlamaModel` | Embedding, blocks, final norm and vocabulary projection | Sampling |
| `layers::Rope` | Cos/sin cache + Q/K rotate | Standalone score kernel |
| `layers::EmbeddingTable` | Token gather | Positions |
| `weights` | mmap / materialize | Inference scheduling |

The decoder applies `h = x + attention(attn_norm(x))`, followed by
`y = h + ffn(ffn_norm(h))`. The output head uses `output.weight` when
present and otherwise ties to `token_embd.weight`. Full and cached calls take
row-major token IDs with explicit batch and sequence dimensions and return
`[batch, seq, vocab]` logits. Cached calls advance all layers in lockstep
and restore their lengths if execution fails.

## SwiGLU pipeline

```mermaid
flowchart LR
    X["x (…, D)"] --> Gate["gate = SiLU(x W1ᵀ)"]
    X --> Up["up = x W3ᵀ"]
    Gate --> Had["gate ⊙ up"]
    Up --> Had
    Had --> Down["y = hid W2ᵀ"]
```

## Boundary rules

1. **Library never depends on CLI concerns.**
2. **Typed errors stay in the library.**
3. **No empty domain modules.**
4. **`unsafe` only in `weights::storage`** for `memmap2::map`, with safety docs.
5. **Tokenizer reads only metadata** — weights module owns file bytes.
6. **Quantized payloads stay as `&[u8]`** until a kernel needs dequant.
7. **Layers read shapes from `ModelConfig`**, not raw metadata maps.
8. **ggml dimension order is reinterpreted explicitly** at layer boundaries.
9. **RoPE does not touch V** — only Q/K (applied inside `Attention::forward`).
10. **RMSNorm is not LayerNorm** — no mean centering.
11. **SwiGLU is not GeLU MLP** — Spec activation key must remain `swiglu`.
12. **Cross-impl validators** are part of the public contract.

## Module ownership

| Module | Owns | Introduced |
|---|---|---|
| `tensor` | Contiguous buffers, shapes, ops | Phase 2 |
| `gguf` | Header, metadata, tensor info | Phase 3 |
| `tokenizer` | Vocab, specials, encode/decode | Phase 4 |
| `weights` | mmap, quant meta, materialize | Phase 5 |
| `model` | Architecture + hyperparameters | Phase 6 |
| `layers` | Embedding + RoPE + RMSNorm + SwiGLU + Attention | Phase 7–11 |
| `cache` | Pre-allocated per-layer KV cache | **Phase 12** |

## Tradeoffs recorded

### Float64 matmul accumulators

| Option | Pros | Cons |
|---|---|---|
| **f64 Σ then f32 store (chosen)** | Closer to PyTorch; Spec parity | Slightly slower reference kernel |
| Pure f32 ijk | Faster | Larger max abs error vs Odyssey |

### SwiGLU abs tolerance `1e-3`

Documented component exception to the default `1e-6` (mean error remains ≪ `1e-6`).

## Evolution policy

When a phase adds a subsystem:

1. Add the module with real types and tests.
2. Update Mermaid diagrams here and in the README.
3. Record the tradeoff that drove the design.
4. Extend `PhalanxError` with a typed nested error.
5. Add `validate_<component>` and land a PASS report before flipping Spec compliance.
