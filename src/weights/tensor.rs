//! A single weight tensor view into mapped (or owned) GGUF bytes.

use half::f16;

use super::dequant;
use super::error::WeightsError;
use super::quant::QuantMeta;
use super::quant_matvec::{LinearWeight, QuantizedMatrix};
use crate::errors::Result;
use crate::gguf::{GgmlType, TensorInfo};
use crate::tensor::{Shape, Tensor};

/// Borrowed view of one tensor's on-disk payload.
#[derive(Debug, Clone, Copy)]
pub struct WeightTensor<'a> {
    /// Directory record from the GGUF header.
    pub info: &'a TensorInfo,
    /// Quantization / dense layout metadata.
    pub quant: QuantMeta,
    /// Absolute file offset of the first payload byte.
    pub absolute_offset: u64,
    /// Raw payload bytes (block-packed for quantized types).
    pub data: &'a [u8],
}

impl WeightTensor<'_> {
    /// Construct a quantized matrix by copying this borrowed view.
    ///
    /// # Errors
    /// Returns an error for unsupported types, dimensions, or payloads.
    pub fn to_quantized_matrix(&self, rows: usize, cols: usize) -> Result<QuantizedMatrix> {
        if !matrix_dimensions_match(&self.info.dimensions, cols, rows) {
            return Err(crate::tensor::TensorError::ShapeMismatch {
                expected: format!("[{cols}, {rows}]"),
                got: format!("{:?}", self.info.dimensions),
            }
            .into());
        }
        QuantizedMatrix::new(rows, cols, self.ggml_type(), self.data.to_vec())
    }

    /// Load a row-major linear weight, retaining supported quantized payloads.
    ///
    /// # Errors
    /// Returns an error for incompatible dimensions or invalid payloads.
    pub fn to_linear_weight(&self, rows: usize, cols: usize) -> Result<LinearWeight> {
        let dims = self.info.dimensions.as_slice();
        if matrix_dimensions_match(dims, cols, rows) {
            if matches!(
                self.ggml_type(),
                GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q6K
            ) && cols
                % usize::try_from(QuantMeta::for_type(self.ggml_type())?.block_size).map_err(
                    |_| WeightsError::InvalidElementCount {
                        name: self.name().into(),
                    },
                )?
                == 0
            {
                return Ok(LinearWeight::Quantized(
                    self.to_quantized_matrix(rows, cols)?,
                ));
            }
            return Ok(LinearWeight::Dense(
                self.to_f32_tensor()?.into_shape([rows, cols])?,
            ));
        }
        if matrix_dimensions_match(dims, rows, cols) {
            return Ok(LinearWeight::Dense(
                self.to_f32_tensor()?
                    .into_shape([cols, rows])?
                    .transpose()?,
            ));
        }
        Err(crate::tensor::TensorError::ShapeMismatch {
            expected: format!("[{cols}, {rows}] or [{rows}, {cols}]"),
            got: format!("{dims:?}"),
        }
        .into())
    }
    /// Tensor name shortcut.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.info.name
    }

    /// Element type shortcut.
    #[must_use]
    pub fn ggml_type(&self) -> GgmlType {
        self.info.ggml_type
    }

    /// Materialize supported dense and quantized weights into a runtime [`Tensor`].
    /// Other types return [`WeightsError::DequantNotImplemented`].
    ///
    /// # Errors
    ///
    /// Returns shape, length, or dequant errors.
    pub fn to_f32_tensor(&self) -> Result<Tensor> {
        let dims = self
            .info
            .dimensions
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| WeightsError::InvalidElementCount {
                name: self.info.name.clone(),
            })?;
        dims.iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or_else(|| WeightsError::InvalidElementCount {
                name: self.info.name.clone(),
            })?;
        let shape = Shape::new(dims)?;

        match self.info.ggml_type {
            GgmlType::F32 => self.decode_f32(shape),
            GgmlType::F16 => self.decode_f16(shape),
            GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q6K => {
                dequant::decode(self.info.ggml_type, &self.info.name, self.data, shape)
            }
            other => Err(WeightsError::DequantNotImplemented {
                name: self.info.name.clone(),
                ggml_type: other,
            }
            .into()),
        }
    }

    fn decode_f32(&self, shape: Shape) -> Result<Tensor> {
        if self.data.len() % 4 != 0 {
            return Err(WeightsError::InvalidFloatPayload {
                name: self.info.name.clone(),
                got: self.data.len(),
            }
            .into());
        }
        let expected =
            shape
                .numel()
                .checked_mul(4)
                .ok_or_else(|| WeightsError::InvalidElementCount {
                    name: self.info.name.clone(),
                })?;
        if self.data.len() != expected {
            return Err(WeightsError::InvalidFloatPayload {
                name: self.info.name.clone(),
                got: self.data.len(),
            }
            .into());
        }

        let mut values = Vec::with_capacity(shape.numel());
        for chunk in self.data.chunks_exact(4) {
            let bytes: [u8; 4] =
                chunk
                    .try_into()
                    .map_err(|_| WeightsError::InvalidFloatPayload {
                        name: self.info.name.clone(),
                        got: self.data.len(),
                    })?;
            values.push(f32::from_le_bytes(bytes));
        }
        Tensor::from_vec(values, shape)
    }

    fn decode_f16(&self, shape: Shape) -> Result<Tensor> {
        if self.data.len() % 2 != 0 {
            return Err(WeightsError::InvalidFloatPayload {
                name: self.info.name.clone(),
                got: self.data.len(),
            }
            .into());
        }
        let expected =
            shape
                .numel()
                .checked_mul(2)
                .ok_or_else(|| WeightsError::InvalidElementCount {
                    name: self.info.name.clone(),
                })?;
        if self.data.len() != expected {
            return Err(WeightsError::InvalidFloatPayload {
                name: self.info.name.clone(),
                got: self.data.len(),
            }
            .into());
        }

        let mut values = Vec::with_capacity(shape.numel());
        for chunk in self.data.chunks_exact(2) {
            let bytes: [u8; 2] =
                chunk
                    .try_into()
                    .map_err(|_| WeightsError::InvalidFloatPayload {
                        name: self.info.name.clone(),
                        got: self.data.len(),
                    })?;
            values.push(f16::from_le_bytes(bytes).to_f32());
        }
        Tensor::from_vec(values, shape)
    }
}

pub(super) fn matrix_dimensions_match(dims: &[u64], first: usize, second: usize) -> bool {
    dims.len() >= 2
        && dims[0] == first as u64
        && dims[1] == second as u64
        && dims[2..].iter().all(|&dim| dim == 1)
}
