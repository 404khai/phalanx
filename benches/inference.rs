//! Synthetic dequantization, attention, and full decoder baselines.
#![allow(missing_docs)]

use std::hint::black_box;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use phalanx::{
    Attention, GgmlType, KvCache, LlamaModel, QuantMeta, Tensor, TensorInfo, WeightSet,
    WeightTensor,
};

fn bench_dequant(c: &mut Criterion) {
    let mut group = c.benchmark_group("dequant_65536_elements");
    for (name, kind, block_elements, block_bytes) in [
        ("q4_0", GgmlType::Q4_0, 32, 18),
        ("q8_0", GgmlType::Q8_0, 32, 34),
        ("q4_k", GgmlType::Q4K, 256, 144),
        ("q6_k", GgmlType::Q6K, 256, 210),
    ] {
        let info = TensorInfo {
            name: name.into(),
            dimensions: vec![65_536],
            ggml_type: kind,
            offset: 0,
        };
        let data = vec![0x11; 65_536 / block_elements * block_bytes];
        let tensor = WeightTensor {
            info: &info,
            quant: QuantMeta::for_type(kind).unwrap(),
            absolute_offset: 0,
            data: &data,
        };
        group.bench_with_input(BenchmarkId::from_parameter(name), &tensor, |b, tensor| {
            b.iter(|| black_box(tensor).to_f32_tensor().unwrap());
        });
    }
    group.finish();
}

fn bench_attention(c: &mut Criterion) {
    let weight = || Tensor::full([32, 32], 0.02).unwrap();
    let attention =
        Attention::from_tensors(weight(), weight(), weight(), weight(), 4, 4, 8).unwrap();
    let input = Tensor::full([1, 16, 32], 0.5).unwrap();
    c.bench_function("attention_f32_b1_s16_d32_h4", |b| {
        b.iter(|| attention.forward(black_box(&input), None, 0).unwrap());
    });
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn align(out: &mut Vec<u8>) {
    out.resize(out.len().next_multiple_of(32), 0);
}

fn decoder_fixture() -> LlamaModel {
    let mut tensors = vec![
        ("token_embd.weight".to_owned(), vec![4_u64, 5]),
        ("output_norm.weight".to_owned(), vec![4]),
    ];
    for (name, dims) in [
        ("attn_norm.weight", vec![4]),
        ("ffn_norm.weight", vec![4]),
        ("attn_q.weight", vec![4, 4]),
        ("attn_k.weight", vec![4, 2]),
        ("attn_v.weight", vec![4, 2]),
        ("attn_output.weight", vec![4, 4]),
        ("ffn_gate.weight", vec![4, 6]),
        ("ffn_up.weight", vec![4, 6]),
        ("ffn_down.weight", vec![6, 4]),
    ] {
        tensors.push((format!("blk.0.{name}"), dims));
    }
    let metadata = [
        ("llama.context_length", 8_u32),
        ("llama.embedding_length", 4),
        ("llama.feed_forward_length", 6),
        ("llama.block_count", 1),
        ("llama.attention.head_count", 2),
        ("llama.attention.head_count_kv", 1),
        ("llama.rope.dimension_count", 2),
        ("llama.vocab_size", 5),
    ];
    let mut header = b"GGUF".to_vec();
    header.extend_from_slice(&3_u32.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&((metadata.len() + 2) as u64).to_le_bytes());
    write_string(&mut header, "general.architecture");
    header.extend_from_slice(&8_u32.to_le_bytes());
    write_string(&mut header, "llama");
    for (key, value) in metadata {
        write_string(&mut header, key);
        header.extend_from_slice(&4_u32.to_le_bytes());
        header.extend_from_slice(&value.to_le_bytes());
    }
    write_string(&mut header, "llama.attention.layer_norm_rms_epsilon");
    header.extend_from_slice(&6_u32.to_le_bytes());
    header.extend_from_slice(&1e-5_f32.to_le_bytes());
    let mut payload = Vec::new();
    for (name, dims) in tensors {
        align(&mut payload);
        write_string(&mut header, &name);
        header.extend_from_slice(&u32::try_from(dims.len()).unwrap().to_le_bytes());
        for dim in &dims {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        header.extend_from_slice(&0_u32.to_le_bytes());
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        let value: f32 = if dims.len() == 1 { 1.0 } else { 0.1 };
        for _ in 0..dims.iter().product::<u64>() {
            payload.extend_from_slice(&value.to_le_bytes());
        }
    }
    align(&mut header);
    header.extend_from_slice(&payload);
    LlamaModel::from_weights(&WeightSet::from_bytes(header).unwrap()).unwrap()
}

fn bench_decoder(c: &mut Criterion) {
    let model = decoder_fixture();
    let tokens = [0, 1, 2, 3];
    c.bench_function("decoder_f32_b1_s4_d4_l1_full", |b| {
        b.iter(|| model.forward(black_box(&tokens), 1, 4).unwrap());
    });
    c.bench_function("decoder_f32_b1_s4_d4_l1_cached_prefill", |b| {
        b.iter_batched(
            || KvCache::from_config(model.config(), 1).unwrap(),
            |mut cache| {
                model
                    .forward_cached(black_box(&tokens), 1, 4, &mut cache)
                    .unwrap()
            },
            BatchSize::SmallInput,
        );
    });
}

criterion_group!(benches, bench_dequant, bench_attention, bench_decoder);
criterion_main!(benches);
