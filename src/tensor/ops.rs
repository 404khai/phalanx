//! Elementary tensor kernels used by later transformer layers.
//!
//! References for the linear-algebra building blocks:
//! - Golub & Van Loan, *Matrix Computations* (matmul structure)
//! - `NumPy` broadcasting rules (explicitly **not** implemented yet)

use super::dense::Tensor;
use super::error::TensorError;
use super::shape::Shape;
use crate::errors::Result;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const MC: usize = 64;
const KC: usize = 256;
const NC: usize = 64;

fn matmul_rows(lhs: &[f32], rhs: &[f32], out: &mut [f32], k: usize, n: usize) {
    if n == 0 {
        return;
    }
    for (lhs_block, out_block) in lhs.chunks(MC * k).zip(out.chunks_mut(MC * n)) {
        let mut sums = vec![0.0f64; out_block.len()];
        for kk in (0..k).step_by(KC) {
            for jj in (0..n).step_by(NC) {
                let end = (jj + NC).min(n);
                for (a, c) in lhs_block.chunks(k).zip(sums.chunks_mut(n)) {
                    for t in kk..(kk + KC).min(k) {
                        let a = f64::from(a[t]);
                        let b = &rhs[t * n + jj..t * n + end];
                        let dst = &mut c[jj..end];
                        let mut blocks = dst.chunks_exact_mut(8);
                        let mut weights = b.chunks_exact(8);
                        for (d, w) in blocks.by_ref().zip(weights.by_ref()) {
                            for x in 0..8 {
                                d[x] += a * f64::from(w[x]);
                            }
                        }
                        for (d, w) in blocks.into_remainder().iter_mut().zip(weights.remainder()) {
                            *d += a * f64::from(*w);
                        }
                    }
                }
            }
        }
        for (dst, sum) in out_block.iter_mut().zip(sums) {
            #[allow(clippy::cast_possible_truncation)]
            {
                *dst = sum as f32;
            }
        }
    }
}

fn dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut sums = [0.0f64; 8];
    let mut a = lhs.chunks_exact(8);
    let mut b = rhs.chunks_exact(8);
    for (x, y) in a.by_ref().zip(b.by_ref()) {
        for i in 0..8 {
            sums[i] += f64::from(x[i]) * f64::from(y[i]);
        }
    }
    let mut sum: f64 = sums.iter().sum();
    for (x, y) in a.remainder().iter().zip(b.remainder()) {
        sum += f64::from(*x) * f64::from(*y);
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        sum as f32
    }
}

/// Writes a row-major product with a transposed right operand into `out`.
pub(crate) fn matmul_nt_into(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    assert_eq!(lhs.len(), m * k);
    assert_eq!(rhs.len(), n * k);
    assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(feature = "parallel")]
    if m == 1 && n.saturating_mul(k) >= 65_536 {
        out.par_iter_mut().enumerate().for_each(|(j, value)| {
            *value = dot(lhs, &rhs[j * k..(j + 1) * k]);
        });
        return;
    }
    #[cfg(feature = "parallel")]
    if m > 1 && m.saturating_mul(n).saturating_mul(k) >= 65_536 {
        out.par_chunks_mut(4 * n)
            .enumerate()
            .for_each(|(block, panel)| {
                for jj in (0..n).step_by(NC) {
                    for (row_index, row) in panel.chunks_mut(n).enumerate() {
                        let input_row = block * 4 + row_index;
                        for (offset, value) in row[jj..(jj + NC).min(n)].iter_mut().enumerate() {
                            let output_col = jj + offset;
                            *value = dot(
                                &lhs[input_row * k..(input_row + 1) * k],
                                &rhs[output_col * k..(output_col + 1) * k],
                            );
                        }
                    }
                }
            });
        return;
    }
    for ii in (0..m).step_by(MC) {
        for jj in (0..n).step_by(NC) {
            for i in ii..(ii + MC).min(m) {
                for j in jj..(jj + NC).min(n) {
                    out[i * n + j] = dot(&lhs[i * k..(i + 1) * k], &rhs[j * k..(j + 1) * k]);
                }
            }
        }
    }
}

impl Tensor {
    /// Element-wise addition; shapes must match exactly.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] when shapes differ.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary_elemwise(rhs, |a, b| a + b)
    }

    /// Element-wise subtraction; shapes must match exactly.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] when shapes differ.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary_elemwise(rhs, |a, b| a - b)
    }

    /// Element-wise multiplication; shapes must match exactly.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] when shapes differ.
    pub fn mul(&self, rhs: &Self) -> Result<Self> {
        self.binary_elemwise(rhs, |a, b| a * b)
    }

    /// Element-wise division; shapes must match exactly.
    ///
    /// Division by zero follows IEEE-754 (`±inf` / `NaN`) rather than erroring,
    /// matching `NumPy` / GPU kernel defaults.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::ShapeMismatch`] when shapes differ.
    pub fn div(&self, rhs: &Self) -> Result<Self> {
        self.binary_elemwise(rhs, |a, b| a / b)
    }

    /// Multiply every element by `scalar`.
    #[must_use]
    pub fn scale(&self, scalar: f32) -> Self {
        let data = self.as_slice().iter().map(|x| x * scalar).collect();
        // Length equals `shape.numel()` by construction — skip re-validation.
        Self::new_contiguous(data, self.shape().clone())
    }

    /// In-place scale — avoids an allocation on hot activation paths.
    pub fn scale_inplace(&mut self, scalar: f32) {
        for x in self.as_mut_slice() {
            *x *= scalar;
        }
    }

    /// Dense matrix product for rank-2 tensors: `[M, K] × [K, N] → [M, N]`.
    ///
    /// # Errors
    ///
    /// - [`TensorError::RankMismatch`] if either operand is not rank 2
    /// - [`TensorError::MatMulIncompatible`] if inner dimensions differ
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::RankMismatch {
                expected: 2,
                got: self.rank(),
            }
            .into());
        }
        if rhs.rank() != 2 {
            return Err(TensorError::RankMismatch {
                expected: 2,
                got: rhs.rank(),
            }
            .into());
        }

        let m = self.shape()[0];
        let k = self.shape()[1];
        let k_rhs = rhs.shape()[0];
        let n = rhs.shape()[1];

        if k != k_rhs {
            return Err(TensorError::MatMulIncompatible {
                lhs: self.shape().to_string(),
                rhs: rhs.shape().to_string(),
            }
            .into());
        }

        let left = self.as_slice();
        let right = rhs.as_slice();
        let mut out = vec![0.0f32; m * n];

        if k != 0 && n != 0 {
            #[cfg(feature = "parallel")]
            if m >= 16 && m.saturating_mul(n).saturating_mul(k) >= 65_536 {
                out.par_chunks_mut(MC * n)
                    .enumerate()
                    .for_each(|(block, dst)| {
                        let start = block * MC * k;
                        matmul_rows(&left[start..start + dst.len() / n * k], right, dst, k, n);
                    });
            } else {
                matmul_rows(left, right, &mut out, k, n);
            }
            #[cfg(not(feature = "parallel"))]
            matmul_rows(left, right, &mut out, k, n);
        }

        Self::from_vec(out, Shape::new([m, n])?)
    }

    /// Multiplies `[M, K]` by the transpose of `[N, K]` without copying it.
    ///
    /// # Errors
    ///
    /// Returns an error if either tensor is not rank 2 or their inner dimensions differ.
    pub fn matmul_nt(&self, rhs: &Self) -> Result<Self> {
        for rank in [self.rank(), rhs.rank()] {
            if rank != 2 {
                return Err(TensorError::RankMismatch {
                    expected: 2,
                    got: rank,
                }
                .into());
            }
        }
        let (m, k, n) = (self.shape()[0], self.shape()[1], rhs.shape()[0]);
        if k != rhs.shape()[1] {
            return Err(TensorError::MatMulIncompatible {
                lhs: self.shape().to_string(),
                rhs: rhs.shape().to_string(),
            }
            .into());
        }
        let mut out = vec![0.0; m * n];
        Self::matmul_nt_into(self.as_slice(), rhs.as_slice(), &mut out, m, k, n);
        Self::from_vec(out, Shape::new([m, n])?)
    }

    /// Writes a product with a transposed right operand into an existing buffer.
    pub(crate) fn matmul_nt_into(
        lhs: &[f32],
        rhs: &[f32],
        out: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
    ) {
        matmul_nt_into(lhs, rhs, out, m, k, n);
    }

    /// Materialize the transpose of a rank-2 tensor (`[M, N] → [N, M]`).
    ///
    /// Copies into a new contiguous buffer so the contiguity invariant holds.
    /// A future strided view could avoid the copy for read-only paths.
    ///
    /// # Errors
    ///
    /// Returns [`TensorError::RankMismatch`] when rank ≠ 2.
    pub fn transpose(&self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::RankMismatch {
                expected: 2,
                got: self.rank(),
            }
            .into());
        }

        let rows = self.shape()[0];
        let cols = self.shape()[1];
        let src = self.as_slice();
        let mut out = vec![0.0f32; rows * cols];

        for ii in (0..rows).step_by(32) {
            for jj in (0..cols).step_by(32) {
                for i in ii..(ii + 32).min(rows) {
                    for j in jj..(jj + 32).min(cols) {
                        out[j * rows + i] = src[i * cols + j];
                    }
                }
            }
        }

        Self::from_vec(out, Shape::new([cols, rows])?)
    }

    /// Sum of all elements (useful for tests and reductions scaffolding).
    #[must_use]
    pub fn sum(&self) -> f32 {
        self.as_slice().iter().copied().sum()
    }

    fn binary_elemwise(&self, rhs: &Self, op: impl Fn(f32, f32) -> f32) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(TensorError::ShapeMismatch {
                expected: self.shape().to_string(),
                got: rhs.shape().to_string(),
            }
            .into());
        }

        let data = self
            .as_slice()
            .iter()
            .zip(rhs.as_slice().iter())
            .map(|(&a, &b)| op(a, b))
            .collect();

        Self::from_vec(data, self.shape().clone())
    }
}

#[cfg(test)]
fn matmul_reference_f64(lhs: &[f32], rhs: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f64;
            for t in 0..k {
                sum += f64::from(lhs[i * k + t]) * f64::from(rhs[t * n + j]);
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                out[i * n + j] = sum as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} ≉ {b}");
    }

    #[test]
    fn kernels_match_f64_reference_on_irregular_shapes() {
        for (m, k, n) in [(1, 7, 13), (17, 65, 33), (64, 256, 128), (1, 4096, 1024)] {
            #[allow(clippy::cast_precision_loss)]
            let lhs: Vec<f32> = (0..m * k).map(|i| 0.01 + (i % 17) as f32 * 0.001).collect();
            #[allow(clippy::cast_precision_loss)]
            let rhs: Vec<f32> = (0..k * n).map(|i| 0.01 + (i % 23) as f32 * 0.001).collect();
            let expected = matmul_reference_f64(&lhs, &rhs, m, k, n);
            let a = Tensor::from_vec(lhs, Shape::new([m, k]).unwrap()).unwrap();
            let b = Tensor::from_vec(rhs, Shape::new([k, n]).unwrap()).unwrap();
            let actual = a.matmul(&b).unwrap();
            let actual_nt = a.matmul_nt(&b.transpose().unwrap()).unwrap();
            for (want, (got, got_nt)) in expected
                .iter()
                .zip(actual.as_slice().iter().zip(actual_nt.as_slice()))
            {
                for v in [got, got_nt] {
                    let abs = (v - want).abs();
                    assert!(
                        abs <= 1e-4 && abs / want.abs() <= 1e-4,
                        "got {v}, expected {want}, abs {abs}"
                    );
                }
            }
        }
    }

    #[test]
    fn matmul_empty_and_shape_validation() {
        for (m, k, n) in [(0, 3, 4), (2, 0, 4), (2, 3, 0)] {
            let a = Tensor::zeros([m, k]).unwrap();
            let b = Tensor::zeros([n, k]).unwrap();
            assert_eq!(
                a.matmul_nt(&b).unwrap(),
                a.matmul(&b.transpose().unwrap()).unwrap()
            );
        }
        assert!(
            Tensor::zeros([2])
                .unwrap()
                .matmul_nt(&Tensor::zeros([2, 2]).unwrap())
                .is_err()
        );
        assert!(
            Tensor::zeros([2, 3])
                .unwrap()
                .matmul_nt(&Tensor::zeros([4, 2]).unwrap())
                .is_err()
        );
    }

    #[test]
    fn signed_products_and_reused_nt_output_match_reference() {
        let (m, k, n) = (17, 65, 33);
        #[allow(clippy::cast_precision_loss)]
        let lhs: Vec<_> = (0..m * k)
            .map(|i| (i % 13) as f32 * 0.03125 - 0.125)
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let rhs: Vec<_> = (0..k * n)
            .map(|i| (i % 11) as f32 * 0.03125 - 0.125)
            .collect();
        let expected = matmul_reference_f64(&lhs, &rhs, m, k, n);
        let left = Tensor::from_vec(lhs, Shape::new([m, k]).unwrap()).unwrap();
        let right = Tensor::from_vec(rhs, Shape::new([k, n]).unwrap()).unwrap();
        let bt = right.transpose().unwrap();
        let actual = left.matmul(&right).unwrap();
        let mut reused = vec![42.0; m * n];
        Tensor::matmul_nt_into(left.as_slice(), bt.as_slice(), &mut reused, m, k, n);
        for ((&want, &got), &nt) in expected.iter().zip(actual.as_slice()).zip(&reused) {
            for value in [got, nt] {
                let error = (value - want).abs();
                assert!(error <= 1e-4);
                if want != 0.0 {
                    assert!(error / want.abs() <= 1e-4);
                }
            }
        }
    }

    #[test]
    fn cancellation_preserves_small_terms_in_both_matmul_paths() {
        let k = 4096;
        let tiny = 2.0_f32.powi(-24);
        let mut weight_row = vec![tiny; k];
        weight_row[0] = 1.0;
        weight_row[k - 1] = -1.0;
        let expected = 4094.0 * tiny;
        for (m, n) in [(1, 1), (1, 16), (16, 1), (16, 16)] {
            let lhs = Tensor::ones([m, k]).unwrap();
            let rhs_nt =
                Tensor::from_vec(weight_row.repeat(n), Shape::new([n, k]).unwrap()).unwrap();
            let rhs = rhs_nt.transpose().unwrap();
            let standard = lhs.matmul(&rhs).unwrap();
            let transposed = lhs.matmul_nt(&rhs_nt).unwrap();
            let mut reused = vec![f32::NAN; m * n];
            Tensor::matmul_nt_into(lhs.as_slice(), rhs_nt.as_slice(), &mut reused, m, k, n);
            for ((&ordinary, &nt), &slice) in standard
                .as_slice()
                .iter()
                .zip(transposed.as_slice())
                .zip(&reused)
            {
                assert!(
                    (ordinary - expected).abs() <= 1e-9
                        && (nt - expected).abs() <= 1e-9
                        && (slice - expected).abs() <= 1e-9,
                    "{m}x{k}x{n}: matmul={ordinary}, nt={nt}, slice={slice}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn elementwise_add_mul() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new([2, 2]).unwrap()).unwrap();
        let b =
            Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], Shape::new([2, 2]).unwrap()).unwrap();

        let sum = a.add(&b).unwrap();
        assert_eq!(sum.as_slice(), &[11.0, 22.0, 33.0, 44.0]);

        let prod = a.mul(&b).unwrap();
        assert_eq!(prod.as_slice(), &[10.0, 40.0, 90.0, 160.0]);
    }

    #[test]
    fn shape_mismatch_is_typed() {
        let a = Tensor::zeros([2, 2]).unwrap();
        let b = Tensor::zeros([2, 3]).unwrap();
        let err = a.add(&b).unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Tensor(TensorError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn matmul_2x3_times_3x2() {
        // [[1, 2, 3], [4, 5, 6]] × [[7, 8], [9, 10], [11, 12]]
        let a = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            Shape::new([2, 3]).unwrap(),
        )
        .unwrap();
        let b = Tensor::from_vec(
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            Shape::new([3, 2]).unwrap(),
        )
        .unwrap();

        let c = a.matmul(&b).unwrap();
        assert_eq!(c.shape().as_slice(), &[2, 2]);
        // Row0: 1*7+2*9+3*11 = 58, 1*8+2*10+3*12 = 64
        // Row1: 4*7+5*9+6*11 = 139, 4*8+5*10+6*12 = 154
        approx_eq(c.get(&[0, 0]).unwrap(), 58.0);
        approx_eq(c.get(&[0, 1]).unwrap(), 64.0);
        approx_eq(c.get(&[1, 0]).unwrap(), 139.0);
        approx_eq(c.get(&[1, 1]).unwrap(), 154.0);
    }

    #[test]
    fn matmul_rejects_inner_mismatch() {
        let a = Tensor::zeros([2, 3]).unwrap();
        let b = Tensor::zeros([4, 2]).unwrap();
        let err = a.matmul(&b).unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Tensor(TensorError::MatMulIncompatible { .. })
        ));
    }

    #[test]
    fn transpose_swaps_axes_and_values() {
        let a = Tensor::from_vec(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            Shape::new([2, 3]).unwrap(),
        )
        .unwrap();
        let t = a.transpose().unwrap();
        assert_eq!(t.shape().as_slice(), &[3, 2]);
        assert_eq!(t.as_slice(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn scale_and_sum() {
        let a = Tensor::from_vec(vec![1.0, 2.0, 3.0], Shape::new([3]).unwrap()).unwrap();
        let scaled = a.scale(2.0);
        assert_eq!(scaled.as_slice(), &[2.0, 4.0, 6.0]);
        approx_eq(scaled.sum(), 12.0);
    }
}
