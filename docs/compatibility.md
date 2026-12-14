# Compatibility with Odyssey

**Phalanx Runtime** is an educational reference inference runtime developed
alongside the **Odyssey** model family.

Normative contract: [`odyssey/spec/`](../../odyssey/spec/README.md) **v1.0.0**.

---

## Target Specification

| Odyssey Spec | Phalanx | Notes |
| --- | --- | --- |
| `1.0.0` | Partial implementation | See [spec-compliance.md](spec-compliance.md); full compatibility has not been established. |

---

## Rules

1. **Metadata over inference** — never guess `num_layers`, heads, or RoPE params.
2. **Frozen GGUF names** — [gguf_mapping.md](../../odyssey/spec/gguf_mapping.md).
3. **Math parity** — RoPE / RMSNorm / SwiGLU / attention match Spec equations.
4. **Tokenizer parity** — long-term: identical `encode`/`decode` on `odyssey-bpe` artifacts.
5. **Errors are loud** — missing weights and shape mismatches fail typed.

---

## Version Skew

When `odyssey.spec.version` metadata is present, model configuration and
tokenizer loading accept only `1.0.0`. Metadata is optional, and accepting a
version does not establish full model compatibility.

---

## Related Docs

- [architecture_mapping.md](architecture_mapping.md) — component crosswalk
- [spec-compliance.md](spec-compliance.md) — checklist
- Odyssey [runtime_contract.md](../../odyssey/spec/runtime_contract.md)
