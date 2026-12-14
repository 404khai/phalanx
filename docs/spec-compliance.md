# Spec Compliance

**Runtime role:** Reference inference implementation for Odyssey  
**Target specification:** [Odyssey Spec `1.0.0`](../../odyssey/spec/README.md)  
**Declared support:** `supported_odyssey_spec = ["1.0.0"]`

This matrix is the roadmap to full Odyssey compatibility. It does **not** authorize divergence from Spec shapes or names.

---

## Compliance Matrix

| Spec area | Status | Runtime location | Notes |
| --- | --- | --- | --- |
| Architecture metadata load | ✓ Partial | `model::ModelConfig` | Llama GGUF keys; Odyssey KV not yet required |
| Tensor shape invariants | ✓ Partial | `ModelConfig::validate` | Head/GQA/RoPE checks |
| Tokenizer API parity | ✓ Partial | `tokenizer::Tokenizer` | GGUF and `odyssey-bpe` directory loaders; save and inspect not implemented |
| Weight naming (GGUF map) | ✓ Partial | `token_embd` + norm γ names | Embedding + RMSNorm γ bound |
| Embedding gather | ✓ | `layers::EmbeddingTable` | Matches Spec `(V,D)` logical table |
| RoPE | ✓ | `layers::Rope` | θ, partial rotary, linear scaling; **validated vs Odyssey** |
| RMSNorm | ✓ | `layers::RmsNorm` | Spec formula; **validated vs Odyssey** (`validate_rmsnorm`) |
| SwiGLU FFN | ✓ | `layers::SwiGlu` | Spec formula; **validated vs Odyssey** (`validate_swiglu`, tol `1e-3`) |
| Attention (causal / GQA) | ✓ | `layers::Attention` | Spec GQA/MHA; **validated vs Odyssey** (`validate_attention`, tol `1e-3`) |
| Residual pre-norm block | ✓ | `TransformerBlock` | Formula tested; Odyssey comparison pending |
| Final norm + LM head | ✓ | `LlamaModel` | Uses `output.weight`, or tied token embeddings when absent |
| KV cache | ✓ Partial | `cache::KvCache` | Pre-allocated `(B, H_kv, T, d)` + `Attention::forward_cached`; self-parity verified, Odyssey `validate_kv_cache.py` pending |
| Sampling | ✗ | — | Phase 14 |
| Full decoder forward | ✓ | `LlamaModel` | Full/cached self-parity tested; Odyssey comparison pending |
| Spec version negotiation | ✓ Partial | `GgufFile::validate_odyssey_version` | Optional metadata checked when loading model config or tokenizer; only `1.0.0` accepted |
| Numeric parity tests vs Odyssey | ✓ Partial | `validate_rope` / `validate_rmsnorm` | Shared suite: `../validation/` |

Legend: ✓ done · ✗ not done · Partial = present but not full Spec surface.

---

## Diagram

```mermaid
flowchart TD
    Spec[Odyssey Spec 1.0.0]
    Done[Done: Emb + RoPE + RMSNorm + FFN + Attn + KV + Decoder]
    Next[Next: Sampling and generation]
    Spec --> Done --> Next
```

---

## Non-Goals for This Document

- Implementing missing layers (tracked by runtime phases)
- Changing Odyssey Spec unilaterally

When a layer lands, flip its row to ✓ and link the module + doc.
