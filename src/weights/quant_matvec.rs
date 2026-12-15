//! Direct row-major quantized matrix multiplication.

use std::{ops::Range, sync::Arc};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    QuantMeta, WeightStorage, WeightsError,
    dequant::{fp16, scale_min},
};
use crate::{
    errors::Result,
    gguf::GgmlType,
    tensor::{Tensor, TensorError},
};

#[derive(Debug, Clone)]
enum QuantizedStorage {
    MappedSlice {
        storage: Arc<WeightStorage>,
        range: Range<usize>,
    },
    Owned(Vec<u8>),
}

/// A row-major matrix backed by ggml quantized blocks.
#[derive(Debug, Clone)]
pub struct QuantizedMatrix {
    rows: usize,
    cols: usize,
    ggml_type: GgmlType,
    row_bytes: usize,
    storage: QuantizedStorage,
}

/// A linear layer's dense or directly executable quantized weights.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearWeight {
    /// Row-major dense weights.
    Dense(Tensor),
    /// Row-major packed weights.
    Quantized(QuantizedMatrix),
}

impl PartialEq for QuantizedMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && self.ggml_type == other.ggml_type
            && self.bytes() == other.bytes()
    }
}

impl LinearWeight {
    /// Returns the dense tensor, if this weight is not quantized.
    #[must_use]
    pub const fn as_dense(&self) -> Option<&Tensor> {
        match self {
            Self::Dense(tensor) => Some(tensor),
            Self::Quantized(_) => None,
        }
    }

    pub(crate) fn shape(&self) -> Vec<usize> {
        match self {
            Self::Dense(tensor) => tensor.shape().as_slice().to_vec(),
            Self::Quantized(matrix) => vec![matrix.rows(), matrix.cols()],
        }
    }

    pub(crate) fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (n, k) = match self {
            Self::Dense(weight) => (weight.shape().as_slice()[0], weight.shape().as_slice()[1]),
            Self::Quantized(weight) => (weight.rows(), weight.cols()),
        };
        let dims = x.shape().as_slice();
        if dims.last() != Some(&k) {
            return Err(TensorError::ShapeMismatch {
                expected: format!("last dimension {k}"),
                got: format!("{dims:?}"),
            }
            .into());
        }
        let m = dims[..dims.len() - 1].iter().product();
        let mut out = vec![0.0; m * n];
        match self {
            Self::Dense(weight) => {
                Tensor::matmul_nt_into(x.as_slice(), weight.as_slice(), &mut out, m, k, n);
            }
            Self::Quantized(weight) => weight.matmul_into(x.as_slice(), m, &mut out)?,
        }
        Tensor::from_vec(out, crate::tensor::Shape::new([m, n])?)
    }
}

impl QuantizedMatrix {
    /// Construct from owned packed row-major blocks.
    ///
    /// # Errors
    /// Rejects unsupported types, invalid dimensions, and invalid payload sizes.
    pub fn new(rows: usize, cols: usize, ggml_type: GgmlType, data: Vec<u8>) -> Result<Self> {
        Self::build(rows, cols, ggml_type, QuantizedStorage::Owned(data))
    }

    pub(super) fn from_storage(
        rows: usize,
        cols: usize,
        ggml_type: GgmlType,
        storage: Arc<WeightStorage>,
        range: Range<usize>,
    ) -> Result<Self> {
        if storage.as_slice().get(range.clone()).is_none() {
            return Err(TensorError::InvalidShape {
                reason: "quantized storage range out of bounds".into(),
            }
            .into());
        }
        Self::build(
            rows,
            cols,
            ggml_type,
            QuantizedStorage::MappedSlice { storage, range },
        )
    }

    fn build(
        rows: usize,
        cols: usize,
        ggml_type: GgmlType,
        storage: QuantizedStorage,
    ) -> Result<Self> {
        if !matches!(
            ggml_type,
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q6K
        ) {
            return Err(WeightsError::DequantNotImplemented {
                name: "<matrix>".into(),
                ggml_type,
            }
            .into());
        }
        if rows == 0 || cols == 0 {
            return Err(WeightsError::InvalidElementCount {
                name: "<matrix>".into(),
            }
            .into());
        }
        let meta = QuantMeta::for_type(ggml_type)?;
        let row_bytes = usize::try_from(meta.nbytes(
            u64::try_from(cols).map_err(|_| WeightsError::InvalidElementCount {
                name: "<matrix>".into(),
            })?,
            "<matrix>",
        )?)
        .map_err(|_| WeightsError::InvalidElementCount {
            name: "<matrix>".into(),
        })?;
        let expected =
            rows.checked_mul(row_bytes)
                .ok_or_else(|| WeightsError::InvalidElementCount {
                    name: "<matrix>".into(),
                })?;
        let len = match &storage {
            QuantizedStorage::Owned(data) => data.len(),
            QuantizedStorage::MappedSlice { range, .. } => range.len(),
        };
        if len != expected {
            return Err(WeightsError::InvalidQuantPayload {
                name: "<matrix>".into(),
                ggml_type,
                got: len,
                expected: expected as u64,
            }
            .into());
        }
        Ok(Self {
            rows,
            cols,
            ggml_type,
            row_bytes,
            storage,
        })
    }

    /// Number of output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }
    /// Number of input columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }
    /// Original ggml element type.
    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }
    /// Number of packed bytes per row.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    fn bytes(&self) -> &[u8] {
        match &self.storage {
            QuantizedStorage::Owned(data) => data,
            QuantizedStorage::MappedSlice { storage, range } => &storage.as_slice()[range.clone()],
        }
    }

    /// Multiply one input row, without materializing dense weights.
    ///
    /// # Errors
    /// Returns an error if either slice has an incompatible length.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(TensorError::ShapeMismatch {
                expected: format!("input {}, output {}", self.cols, self.rows),
                got: format!("input {}, output {}", x.len(), out.len()),
            }
            .into());
        }
        #[cfg(feature = "parallel")]
        if self.rows >= 64 && self.rows.saturating_mul(self.cols) >= 65_536 {
            self.bytes()
                .par_chunks_exact(self.row_bytes)
                .zip(out.par_iter_mut())
                .for_each(|(row, dst)| *dst = dot_row(self.ggml_type, row, x));
            return Ok(());
        }
        for (row, dst) in self.bytes().chunks_exact(self.row_bytes).zip(out) {
            *dst = dot_row(self.ggml_type, row, x);
        }
        Ok(())
    }

    /// Multiply `m` row-major input vectors into an `m × rows` output.
    ///
    /// # Errors
    /// Returns an error for overflow or incompatible slice lengths.
    pub fn matmul_into(&self, x: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
        if m.checked_mul(self.cols) != Some(x.len()) || m.checked_mul(self.rows) != Some(out.len())
        {
            return Err(TensorError::ShapeMismatch {
                expected: format!("{m} rows of {} inputs and {} outputs", self.cols, self.rows),
                got: format!("{} inputs and {} outputs", x.len(), out.len()),
            }
            .into());
        }
        for (input, output) in x
            .chunks_exact(self.cols)
            .zip(out.chunks_exact_mut(self.rows))
        {
            self.matvec_into(input, output)?;
        }
        Ok(())
    }
}

#[allow(clippy::cast_possible_truncation)]
fn dot_row(kind: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    let (block_bytes, block_len) = match kind {
        GgmlType::Q8_0 => (34, 32),
        GgmlType::Q4_0 => (18, 32),
        GgmlType::Q4K => (144, 256),
        GgmlType::Q6K => (210, 256),
        _ => unreachable!(),
    };
    let mut total = 0.0_f64;
    for (block, input) in row.chunks_exact(block_bytes).zip(x.chunks_exact(block_len)) {
        match kind {
            GgmlType::Q8_0 => {
                let d = fp16(block);
                let sum: f64 = block[2..]
                    .iter()
                    .zip(input)
                    .map(|(&q, &v)| f64::from(v) * f64::from(i8::from_ne_bytes([q])))
                    .sum();
                total += f64::from(d) * sum;
            }
            GgmlType::Q4_0 => {
                let mut sum = 0.0_f64;
                for (i, &q) in block[2..].iter().enumerate() {
                    sum += f64::from(input[i]) * f64::from(i16::from(q & 15) - 8);
                    sum += f64::from(input[i + 16]) * f64::from(i16::from(q >> 4) - 8);
                }
                total += f64::from(fp16(block)) * sum;
            }
            GgmlType::Q4K => {
                let d = fp16(block);
                let dmin = fp16(&block[2..]);
                for group in 0..8 {
                    let (scale, min) = scale_min(&block[4..16], group);
                    let ds = d * f32::from(scale);
                    let dm = dmin * f32::from(min);
                    let qs = &block[16 + (group / 2) * 32..][..32];
                    let mut table = [0.0; 16];
                    for (q, value) in table.iter_mut().enumerate() {
                        *value = ds * f32::from(u8::try_from(q).expect("nibble")) - dm;
                    }
                    let mut sums = [0.0_f64; 8];
                    for (qs, xs) in qs
                        .chunks_exact(8)
                        .zip(input[group * 32..][..32].chunks_exact(8))
                    {
                        for i in 0..8 {
                            let q = if group % 2 == 0 {
                                qs[i] & 15
                            } else {
                                qs[i] >> 4
                            };
                            sums[i] += f64::from(table[usize::from(q)]) * f64::from(xs[i]);
                        }
                    }
                    total += sums.iter().sum::<f64>();
                }
            }
            GgmlType::Q6K => {
                let d = fp16(&block[208..]);
                for half in 0..2 {
                    let ql = &block[half * 64..][..64];
                    let qh = &block[128 + half * 32..][..32];
                    let scales = &block[192 + half * 8..][..8];
                    for group in 0..4 {
                        for sub in 0..2 {
                            let scale = i8::from_ne_bytes([scales[group * 2 + sub]]);
                            let ds = d * f32::from(scale);
                            let low = &ql[(group % 2) * 32 + sub * 16..][..16];
                            let high = &qh[sub * 16..][..16];
                            let input = &input[half * 128 + group * 32 + sub * 16..][..16];
                            for ((&low, &high), &v) in low.iter().zip(high).zip(input) {
                                let low = if group < 2 { low & 15 } else { low >> 4 };
                                let q = i16::from(low | (((high >> (group * 2)) & 3) << 4)) - 32;
                                total += f64::from(ds * f32::from(q)) * f64::from(v);
                            }
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    total as f32
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    use super::*;
    use crate::{gguf::TensorInfo, weights::WeightTensor};

    #[test]
    fn direct_matches_dense_reference_for_all_formats_and_batches() {
        for kind in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4K, GgmlType::Q6K] {
            let (rows, cols, m) = (3, 512, 2);
            let meta = QuantMeta::for_type(kind).unwrap();
            let len = rows * cols / meta.block_size as usize * meta.type_size as usize;
            let mut backing = vec![0; len + 1];
            for (i, b) in backing[1..].iter_mut().enumerate() {
                *b = ((i * 37 + 11) % 256) as u8;
            }
            for (i, block) in backing[1..]
                .chunks_exact_mut(meta.type_size as usize)
                .enumerate()
            {
                let scale = [0.0_f32, -0.125, 0.03125][i % 3];
                let bytes = half::f16::from_f32(scale).to_le_bytes();
                let offset = if kind == GgmlType::Q6K { 208 } else { 0 };
                block[offset..offset + 2].copy_from_slice(&bytes);
                if kind == GgmlType::Q4K {
                    block[2..4].copy_from_slice(&half::f16::from_f32(-0.015_625).to_le_bytes());
                }
            }
            let info = TensorInfo {
                name: "test".into(),
                dimensions: vec![cols as u64, rows as u64],
                ggml_type: kind,
                offset: 0,
            };
            let view = WeightTensor {
                info: &info,
                quant: meta,
                absolute_offset: 0,
                data: &backing[1..],
            };
            let dense = view.to_f32_tensor().unwrap();
            let matrix = view.to_quantized_matrix(rows, cols).unwrap();
            let input: Vec<f32> = (0..m * cols)
                .map(|i| ((i * 17 % 101) as f32 - 50.0) / 100.0)
                .collect();
            let mut out = vec![0.0; m * rows];
            matrix.matmul_into(&input, m, &mut out).unwrap();
            for batch in 0..m {
                for row in 0..rows {
                    let expected = dense.as_slice()[row * cols..][..cols]
                        .iter()
                        .zip(&input[batch * cols..][..cols])
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>();
                    let actual = f64::from(out[batch * rows + row]);
                    let abs = (actual - expected).abs();
                    assert!(
                        abs <= 1e-4 && abs / expected.abs().max(1e-12) <= 1e-4,
                        "{kind:?} {batch} {row}: {actual} vs {expected}, abs {abs}"
                    );
                }
            }
            assert!(
                matrix
                    .matvec_into(&input[..cols - 1], &mut out[..rows])
                    .is_err()
            );
            assert!(matrix.matmul_into(&input, usize::MAX, &mut out).is_err());
            assert!(QuantizedMatrix::new(rows, cols - 1, kind, backing[1..].to_vec()).is_err());
            assert!(QuantizedMatrix::new(rows, cols, kind, backing[1..len].to_vec()).is_err());
        }
    }

    #[test]
    fn transposed_quantized_weights_fall_back_to_dense() {
        let info = TensorInfo {
            name: "transposed".into(),
            dimensions: vec![2, 32],
            ggml_type: GgmlType::Q8_0,
            offset: 0,
        };
        let mut bytes = vec![0; 68];
        for block in bytes.chunks_exact_mut(34) {
            block[..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            for (i, q) in block[2..].iter_mut().enumerate() {
                *q = u8::try_from(i).unwrap();
            }
        }
        let view = WeightTensor {
            info: &info,
            quant: QuantMeta::for_type(GgmlType::Q8_0).unwrap(),
            absolute_offset: 0,
            data: &bytes,
        };
        assert!(view.to_quantized_matrix(2, 32).is_err());
        match view.to_linear_weight(2, 32).unwrap() {
            LinearWeight::Dense(t) => {
                assert_eq!(t.shape().as_slice(), &[2, 32]);
                assert_eq!(t.as_slice()[..4], [0.0, 2.0, 4.0, 6.0]);
                assert_eq!(t.as_slice()[32..36], [1.0, 3.0, 5.0, 7.0]);
            }
            LinearWeight::Quantized(_) => panic!("expected dense fallback"),
        }
    }

    #[test]
    fn large_row_dispatch_matches_serial_reference() {
        let (rows, cols) = (128, 1024);
        let mut data = vec![0_u8; rows * cols / 32 * 34];
        for (i, block) in data.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
            for (j, byte) in block[2..].iter_mut().enumerate() {
                *byte = u8::try_from((i + j) % 127).unwrap();
            }
        }
        let matrix = QuantizedMatrix::new(rows, cols, GgmlType::Q8_0, data).unwrap();
        let input: Vec<f32> = (0..cols).map(|i| (i % 17) as f32 / 17.0).collect();
        let mut out = vec![0.0; rows];
        matrix.matvec_into(&input, &mut out).unwrap();
        for (row, actual) in matrix.bytes().chunks_exact(matrix.row_bytes()).zip(out) {
            assert_eq!(actual, dot_row(GgmlType::Q8_0, row, &input));
        }
    }
}
