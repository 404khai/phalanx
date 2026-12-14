# Weights — Educational Notes (Phase 5)

Phase 5 connects the GGUF **directory** (Phase 3) to the **bytes on disk**.

## Why mmap

| Approach | Pros | Cons |
|---|---|---|
| **`mmap` whole file (chosen)** | No multi-GB anonymous copy; OS demand-paging | Needs a reviewed `unsafe` call into `memmap2` |
| `read()` into `Vec<u8>` | Pure safe Rust | Impractical for large checkpoints |
| Map only `tensor_data` | Slightly smaller map | More offset bookkeeping |

Phalanx keeps a single read-only map of the entire GGUF file. Tensor views are
slices `&map[absolute_offset .. absolute_offset + nbytes]`.

## Quantization metadata

Most GGUF weights are **block quantized**: a fixed number of elements share a
scale. The loader stores:

- `block_size` — elements per block (`32` for Q4_0/Q8_0, `256` for Q4_K, …)
- `type_size` — bytes per block (`18` for Q4_0, `144` for Q4_K, …)

```text
nbytes = (numel / block_size) * type_size
```

`numel` must be a multiple of `block_size` or the file is rejected.

Dense types (`f32`, `f16`, …) use `block_size = 1`.

## What materializes today

| On-disk type | `to_f32_tensor()` |
|---|---|
| `f32` | ✅ copy / reinterpret LE floats |
| `f16` | ✅ expand via `half` |
| `bf16` | ✅ expand little-endian bfloat16 |
| `Q4_0` / `Q8_0` | ✅ dequantize 32-element blocks |
| `Q4_K` / `Q6_K` | ✅ dequantize 256-element superblocks |
| Other types | ❌ `DequantNotImplemented` |

The quantized layouts follow ggml: `Q4_0` packs the first and second 16
values into the low and high nibbles, respectively; `Q8_0` stores signed
bytes. `Q4_K` uses eight packed 6-bit scales and minima, while `Q6_K` uses
packed low/high bits and sixteen signed scales. Block multipliers are
little-endian f16.
Materialization checks the element count and exact payload size before decoding,
and allocates an f32 copy. Views remain available through `WeightTensor::data`.

## API sketch

```rust
use phalanx::WeightSet;

let weights = WeightSet::open_mmap("model.gguf")?;
let view = weights.tensor("token_embd.weight")?;
println!("{} bytes, quant={:?}", view.data.len(), view.quant);

// let t = view.to_f32_tensor()?;
```

## Safety note

`weights::storage` is the only module allowed to contain `unsafe`, solely to
call `memmap2::MmapOptions::map`. Model files must not be truncated or
rewritten while a [`WeightSet`](../src/weights/set.rs) is alive.
