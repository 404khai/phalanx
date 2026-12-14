# Odyssey Spec Compliance

This is an implementation and evidence matrix for the
[Odyssey Spec 1.0.0](https://github.com/404khai/odyssey/tree/main/spec).
It is not a declaration of full compatibility or a stable release.

| Area | Status | Implementation and evidence / limitations |
| --- | --- | --- |
| Architecture metadata and shapes | Partial | `ModelConfig` validates Llama GGUF keys; optional Odyssey spec version metadata must be `1.0.0` when present. |
| Tokenizer | Partial | `Tokenizer` loads GGUF and `odyssey-bpe` directories, including Odyssey byte-level BPE; save and inspect are not implemented. |
| Weight loading | Partial | GGUF F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K materialize to dense `f32`; other types are not generally supported. |
| Embedding | Implemented | `EmbeddingTable` gathers from the logical `[vocab, embedding]` table. |
| RoPE, RMSNorm, SwiGLU, attention | Implemented | `Rope`, `RmsNorm`, `SwiGlu`, `Attention`; corresponding validation binaries exist. RoPE supports linear scaling, not YaRN/NTK. |
| Phase 12 KV cache | Partial | `KvCache`/`LayerKvCache` and `Attention::forward_cached` support prefill and incremental decode. Local full/cached parity is tested; cross-runtime cached parity remains pending. |
| Phase 13 decoder | Partial | `TransformerBlock` and `LlamaModel` implement pre-norm residual blocks, final norm and tied or untied output head. Full and cached logits are tested locally; cross-runtime decoder parity remains pending. |
| Sampling and generation | Checkout-dependent | Consult the source and tests for the current implementation and coverage. |
| Inference CLI | Checkout-dependent | Consult the source and, where available, the binary's help for current commands. |

See [`tests/decoder.rs`](../tests/decoder.rs) for decoder self-parity and
[`validation/`](../validation/) for the cross-implementation validation
protocol. A validator's presence alone does not establish parity for every
model or configuration.
