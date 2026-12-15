//! Direct quantized matvec versus dense materialization and a contiguous dot.
#![allow(missing_docs)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use phalanx::{
    Shape, Tensor,
    gguf::{GgmlType, TensorInfo},
    weights::{QuantMeta, QuantizedMatrix, WeightTensor},
};
use std::hint::black_box;

fn benchmark(c: &mut Criterion) {
    let (rows, cols) = (4096, 4096);
    let x: Vec<f32> = (0..cols).map(|i| ((i % 31) as f32 - 15.0) / 31.0).collect();
    let input = Tensor::from_vec(x.clone(), Shape::new([1, cols]).unwrap()).unwrap();
    let mut group = c.benchmark_group("quant_matvec_4096");
    for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4K, GgmlType::Q6K] {
        let meta = QuantMeta::for_type(kind).unwrap();
        let block_bytes = meta.type_size as usize;
        let mut data = vec![0x11; rows * cols / meta.block_size as usize * block_bytes];
        for block in data.chunks_exact_mut(block_bytes) {
            let offset = if kind == GgmlType::Q6K { 208 } else { 0 };
            block[offset..offset + 2].copy_from_slice(&half::f16::from_f32(0.03125).to_le_bytes());
            if kind == GgmlType::Q4K {
                block[2..4].copy_from_slice(&half::f16::from_f32(0.015_625).to_le_bytes());
            }
        }
        let info = TensorInfo {
            name: "bench".into(),
            dimensions: vec![cols as u64, rows as u64],
            ggml_type: kind,
            offset: 0,
        };
        let view = WeightTensor {
            info: &info,
            quant: meta,
            absolute_offset: 0,
            data: &data,
        };
        let matrix = QuantizedMatrix::new(rows, cols, kind, data.clone()).unwrap();
        let dense = view
            .to_f32_tensor()
            .unwrap()
            .into_shape([rows, cols])
            .unwrap();
        let mut out = vec![0.0; rows];
        group.bench_with_input(
            BenchmarkId::new("dense_matmul_nt", format!("{kind:?}")),
            &kind,
            |b, _| {
                b.iter(|| black_box(&input).matmul_nt(black_box(&dense)).unwrap());
            },
        );
        group.bench_with_input(
            BenchmarkId::new("direct", format!("{kind:?}")),
            &kind,
            |b, _| {
                b.iter(|| {
                    matrix
                        .matvec_into(black_box(&x), black_box(&mut out))
                        .unwrap();
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("dequant_plus_f64_dot", format!("{kind:?}")),
            &kind,
            |b, _| {
                b.iter(|| {
                    let dense = black_box(&view).to_f32_tensor().unwrap();
                    for (row, dst) in dense.as_slice().chunks_exact(cols).zip(&mut out) {
                        *dst = row
                            .iter()
                            .zip(&x)
                            .map(|(&a, &v)| f64::from(a) * f64::from(v))
                            .sum::<f64>() as f32;
                    }
                    black_box(&out);
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, benchmark);
criterion_main!(benches);
