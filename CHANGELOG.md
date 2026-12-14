# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Added a self-contained cached block example and synthetic dequantization,
  attention, and decoder benchmarks.
- Updated the release and spec-compliance documentation.

## [0.1.0] - 2026-12-14

Initial stable release.

### Added

- CPU reference tensors and GGUF metadata, tensor directory and weight loading.
- F32, F16, BF16, Q4_0, Q8_0, Q4_K and Q6_K weight materialization to `f32`.
- GGUF vocabulary, greedy/BPE tokenization, Odyssey tokenizer directory loading,
  optional spec version validation, model configuration, and
  embedding, RoPE, RMSNorm, SwiGLU and causal MHA/GQA attention layers.
- Phase 12 preallocated KV cache with cached attention, and phase 13
  pre-norm transformer blocks and `LlamaModel` full and cached logits.
- Layer and decoder validation binaries, tests, and tensor microbenchmarks.

### Limitations

- Computation uses dense `f32` weights. Consult the source for the current
  sampling, generation and CLI capabilities.
