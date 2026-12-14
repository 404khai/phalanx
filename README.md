# Phalanx Runtime

Phalanx is an educational, CPU reference inference runtime for decoder-only
transformers using GGUF weights. It is developed alongside
[Odyssey](https://github.com/404khai/odyssey); see the
[spec compliance matrix](docs/spec-compliance.md) for verified and pending work.

**Status:** 0.1.0 is an unreleased initial development version, not a stable
release. Phases 12–13 implement a KV cache and Llama-style decoder library API.
Sampling, generation, and CLI capabilities depend on the checkout; consult the
source and, where available, the binary's help for the current interface.

## What's implemented

- GGUF metadata and tensor directory parsing; memory-mapped or owned weights.
- Materialization to `f32` for F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K.
  Computation uses dense `f32`; there are no quantized compute kernels.
- GGUF vocabulary and greedy/BPE tokenizer paths, plus an `odyssey-bpe`
  directory loader. Full tokenizer parity is not established.
- Embeddings, RoPE (unscaled or linear scaling), RMSNorm, SwiGLU, causal
  attention with MHA/GQA, and a preallocated contiguous `f32` KV cache.
- `TransformerBlock` and `LlamaModel` full and cached forward passes, producing
  logits; an absent output head uses tied token embeddings.

Unsupported GGML types and model variants can return errors. This is a
reference implementation, not an optimized production runtime; cross-runtime
decoder and cached parity remain to be established. See
[compatibility](docs/compatibility.md) and the
[compliance matrix](docs/spec-compliance.md) for details.

## Run an example

Rust 1.85 or newer is required. This example constructs a tiny synthetic block
and checks that full and incremental cached outputs agree; no model is needed:

```sh
cargo run --example cached_block
```

To run a supported GGUF model through the library, construct a `WeightSet` with
`WeightSet::open_mmap`, then `LlamaModel::from_weights`. `forward` takes row-major
token IDs plus batch and sequence dimensions and returns `[batch, seq, vocab]`
logits. `forward_cached` additionally takes a `KvCache::from_config` cache and
advances it for each chunk. See [`tests/decoder.rs`](tests/decoder.rs) for
complete synthetic usage.

## Development

```sh
cargo fmt --check
cargo lint
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --all-targets --examples
cargo +1.85.0 check --locked --all-targets
cargo bench --no-run
```

Run `cargo bench --bench tensor_ops` for tensor kernels or
`cargo bench --bench inference` for synthetic quantized dequantization,
attention, and full/cached-prefill decoder baselines. The latter benchmarks
dequantization separately; attention and decoder execute with dense `f32`
weights. Sizes and setup are named in the benchmark; results are not
representative of production model throughput.

More details: [architecture](docs/architecture.md), [GGUF](docs/gguf.md),
[weights](docs/weights.md), [tokenizer](docs/tokenizer.md),
[attention](docs/attention.md), and [KV cache](docs/kv-cache.md).
