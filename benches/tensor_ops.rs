//! Microbenchmarks for Phase 2 reference kernels.
//!
//! These establish a baseline before SIMD / threading work in later phases.
//! Run with `cargo bench --bench tensor_ops`.

// Criterion macros expand helpers without doc comments; this file is not a public API.
#![allow(missing_docs)]

use criterion::{Criterion, criterion_group, criterion_main};
use phalanx::{RmsNorm, Shape, SwiGlu, Tensor};

fn bench_elemwise_add(c: &mut Criterion) {
    let n = 1_024 * 1_024; // ~1M elements — stress bandwidth more than ALU
    let a = Tensor::full([n], 1.0).expect("alloc");
    let b = Tensor::full([n], 2.0).expect("alloc");

    c.bench_function("tensor_add_1m", |bencher| {
        bencher.iter(|| a.add(&b).expect("add"));
    });
}

fn bench_matmul(c: &mut Criterion) {
    // 256³ mul-adds: large enough to see trends, small enough for CI laptop runs.
    let n = 256usize;
    let a = Tensor::full([n, n], 1.0).expect("alloc");
    let b = Tensor::full([n, n], 1.0).expect("alloc");

    c.bench_function("tensor_matmul_256", |bencher| {
        bencher.iter(|| a.matmul(&b).expect("matmul"));
    });
}

fn bench_transpose(c: &mut Criterion) {
    let rows = 512usize;
    let cols = 512usize;
    let data = vec![1.0f32; rows * cols];
    let t = Tensor::from_vec(data, Shape::new([rows, cols]).expect("shape")).expect("tensor");

    c.bench_function("tensor_transpose_512", |bencher| {
        bencher.iter(|| t.transpose().expect("transpose"));
    });
}

fn bench_new_kernels(c: &mut Criterion) {
    let weights = Tensor::full([4096, 4096], 0.001).unwrap();
    for m in [1, 64] {
        let input = Tensor::full([m, 4096], 0.01).unwrap();
        c.bench_function(&format!("matmul_nt_{m}x4096x4096"), |b| {
            b.iter(|| input.matmul_nt(&weights).unwrap());
        });
    }
    let norm = RmsNorm::ones(4096, 1e-6).unwrap();
    let input = Tensor::full([64, 4096], 0.01).unwrap();
    c.bench_function("rmsnorm_64x4096", |b| {
        b.iter(|| norm.forward(&input).unwrap());
    });
    let gate = Tensor::full([2816, 1024], 0.001).unwrap();
    let up = Tensor::full([2816, 1024], 0.001).unwrap();
    let down = Tensor::full([1024, 2816], 0.001).unwrap();
    let ffn = SwiGlu::from_tensors(gate, up, down).unwrap();
    let input = Tensor::full([1, 1024], 0.01).unwrap();
    c.bench_function("swiglu_1x1024x2816", |b| {
        b.iter(|| ffn.forward(&input).unwrap());
    });
}

criterion_group!(
    benches,
    bench_elemwise_add,
    bench_matmul,
    bench_transpose,
    bench_new_kernels
);
criterion_main!(benches);
