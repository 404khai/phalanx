//! LLaMA-style `SwiGLU` feed-forward network (`FFN`).
//!
//! # Formula (Odyssey Spec v1.0.0)
//!
//! ```text
//! Swish(z) = z · σ(z)
//! FFN(x)   = (Swish(x W1ᵀ) ⊙ (x W3ᵀ)) W2ᵀ
//! ```
//!
//! | Weight | Role | Shape | GGUF |
//! |--------|------|-------|------|
//! | `w1`   | Gate | `(I, D)` | `ffn_gate` |
//! | `w3`   | Up   | `(I, D)` | `ffn_up` |
//! | `w2`   | Down | `(D, I)` | `ffn_down` |
//!
//! No biases. Advertising `swiglu` while running ReLU/GeLU is **non-compliant**.

use tracing::debug;

use super::error::LayersError;
use super::load_linear;
use crate::errors::Result;
use crate::model::ModelConfig;
use crate::tensor::Tensor;
use crate::weights::{LinearWeight, WeightSet};

/// GGUF suffix for gate projection (`w1`).
pub const FFN_GATE_WEIGHT_SUFFIX: &str = ".ffn_gate.weight";
/// GGUF suffix for up projection (`w3`).
pub const FFN_UP_WEIGHT_SUFFIX: &str = ".ffn_up.weight";
/// GGUF suffix for down projection (`w2`).
pub const FFN_DOWN_WEIGHT_SUFFIX: &str = ".ffn_down.weight";
/// Prefix shared with other block tensors.
pub const FFN_WEIGHT_PREFIX: &str = "blk.";

/// Build GGUF name for layer `i` gate weight.
#[must_use]
pub fn ffn_gate_weight_name(layer: usize) -> String {
    format!("{FFN_WEIGHT_PREFIX}{layer}{FFN_GATE_WEIGHT_SUFFIX}")
}

/// Build GGUF name for layer `i` up weight.
#[must_use]
pub fn ffn_up_weight_name(layer: usize) -> String {
    format!("{FFN_WEIGHT_PREFIX}{layer}{FFN_UP_WEIGHT_SUFFIX}")
}

/// Build GGUF name for layer `i` down weight.
#[must_use]
pub fn ffn_down_weight_name(layer: usize) -> String {
    format!("{FFN_WEIGHT_PREFIX}{layer}{FFN_DOWN_WEIGHT_SUFFIX}")
}

/// `SwiGLU` feed-forward: gate × up → down.
#[derive(Debug, Clone, PartialEq)]
pub struct SwiGlu {
    /// Gate projection `w1`, shape `[intermediate, hidden]`.
    w_gate: LinearWeight,
    /// Up projection `w3`, shape `[intermediate, hidden]`.
    w_up: LinearWeight,
    /// Down projection `w2`, shape `[hidden, intermediate]`.
    w_down: LinearWeight,
    hidden_size: usize,
    intermediate_size: usize,
}

impl SwiGlu {
    /// Load `ffn_gate` / `ffn_up` / `ffn_down` for one block from a [`WeightSet`].
    ///
    /// # Errors
    ///
    /// Missing tensors, bad shapes, or config mismatch.
    pub fn from_weights(weights: &WeightSet, layer: usize, config: &ModelConfig) -> Result<Self> {
        let gate = load_linear(
            weights,
            &ffn_gate_weight_name(layer),
            config.feed_forward_length as usize,
            config.embedding_length as usize,
        )?;
        let up = load_linear(
            weights,
            &ffn_up_weight_name(layer),
            config.feed_forward_length as usize,
            config.embedding_length as usize,
        )?;
        let down = load_linear(
            weights,
            &ffn_down_weight_name(layer),
            config.embedding_length as usize,
            config.feed_forward_length as usize,
        )?;
        Self::from_linear(gate, up, down)
    }

    /// Build from already materialised Spec-shaped weights (validators / tests).
    ///
    /// # Errors
    ///
    /// Rank/dim mismatches between the three matrices.
    pub fn from_tensors(w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> Result<Self> {
        Self::from_linear(
            LinearWeight::Dense(w_gate),
            LinearWeight::Dense(w_up),
            LinearWeight::Dense(w_down),
        )
    }

    fn from_linear(w_gate: LinearWeight, w_up: LinearWeight, w_down: LinearWeight) -> Result<Self> {
        let g = w_gate.shape();
        let u = w_up.shape();
        let d = w_down.shape();
        if g.len() != 2 || u.len() != 2 || d.len() != 2 {
            return Err(LayersError::InvalidWeightShape {
                name: "ffn_gate.weight".into(),
                reason: format!("expected rank-2 weights, got gate={g:?} up={u:?} down={d:?}"),
            }
            .into());
        }
        if g != u {
            return Err(LayersError::InvalidWeightShape {
                name: "ffn_gate.weight".into(),
                reason: format!("gate shape {g:?} != up shape {u:?}"),
            }
            .into());
        }
        let intermediate = g[0];
        let hidden = g[1];
        if intermediate == 0 || hidden == 0 {
            return Err(LayersError::InvalidWeightShape {
                name: "ffn_gate.weight".into(),
                reason: "hidden and intermediate sizes must be > 0".into(),
            }
            .into());
        }
        if d[0] != hidden || d[1] != intermediate {
            return Err(LayersError::InvalidWeightShape {
                name: "ffn_down.weight".into(),
                reason: format!("down expected [{hidden}, {intermediate}], got {d:?}"),
            }
            .into());
        }

        debug!(hidden, intermediate, "built SwiGlu");
        Ok(Self {
            w_gate,
            w_up,
            w_down,
            hidden_size: hidden,
            intermediate_size: intermediate,
        })
    }

    /// Hidden / embedding length `D`.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Intermediate / FFN width `I`.
    #[must_use]
    pub const fn intermediate_size(&self) -> usize {
        self.intermediate_size
    }

    /// Gate weight `w1` (`[I, D]`).
    #[must_use]
    pub const fn w_gate(&self) -> Option<&Tensor> {
        self.w_gate.as_dense()
    }

    /// Up weight `w3` (`[I, D]`).
    #[must_use]
    pub const fn w_up(&self) -> Option<&Tensor> {
        self.w_up.as_dense()
    }

    /// Down weight `w2` (`[D, I]`).
    #[must_use]
    pub const fn w_down(&self) -> Option<&Tensor> {
        self.w_down.as_dense()
    }

    /// Gate projection, dense or quantized.
    #[must_use]
    pub const fn w_gate_weight(&self) -> &LinearWeight {
        &self.w_gate
    }
    /// Up projection, dense or quantized.
    #[must_use]
    pub const fn w_up_weight(&self) -> &LinearWeight {
        &self.w_up
    }
    /// Down projection, dense or quantized.
    #[must_use]
    pub const fn w_down_weight(&self) -> &LinearWeight {
        &self.w_down
    }

    /// Apply `SwiGLU` FFN.
    ///
    /// Accepted shapes: any rank ≥ 2 whose last dim equals `hidden_size`
    /// (typically `[seq, D]` or `[batch, seq, D]`).
    ///
    /// # Errors
    ///
    /// Shape mismatches or matmul failures.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let shape = input.shape().as_slice();
        if shape.len() < 2 {
            return Err(LayersError::InvalidActivationShape {
                op: "swiglu",
                reason: format!("expected rank >= 2 with last dim D, got {shape:?}"),
            }
            .into());
        }
        let dim = shape[shape.len() - 1];
        if dim != self.hidden_size {
            return Err(LayersError::InvalidActivationShape {
                op: "swiglu",
                reason: format!(
                    "last dim {dim} != configured hidden_size {}",
                    self.hidden_size
                ),
            }
            .into());
        }

        let rows: usize = shape[..shape.len() - 1].iter().product();
        let flat = input.reshape([rows, self.hidden_size])?;

        let mut gate = self.w_gate.project(&flat)?;
        let up = self.w_up.project(&flat)?;
        silu_mul_inplace(&mut gate, &up);
        let out_flat = self.w_down.project(&gate)?;

        out_flat.into_shape(shape.to_vec())
    }
}

fn silu_mul_inplace(gate: &mut Tensor, up: &Tensor) {
    for (g, &u) in gate.as_mut_slice().iter_mut().zip(up.as_slice()) {
        *g = (*g * (1.0 / (1.0 + (-*g).exp()))) * u;
    }
}

/// `SiLU` / `Swish`: `x · σ(x)` with `σ(x) = 1 / (1 + e^{-x})`.
#[cfg(test)]
fn silu(x: &Tensor) -> Result<Tensor> {
    let data: Vec<f32> = x
        .as_slice()
        .iter()
        .map(|&v| v * (1.0 / (1.0 + (-v).exp())))
        .collect();
    Tensor::from_vec(data, x.shape().clone())
}

#[cfg(test)]
fn load_matrix(
    weights: &WeightSet,
    name: &str,
    expected_rows: u32,
    expected_cols: u32,
) -> Result<Tensor> {
    let view = match weights.tensor(name) {
        Ok(v) => v,
        Err(crate::PhalanxError::Weights(crate::weights::WeightsError::TensorNotFound {
            ..
        })) => {
            return Err(LayersError::InvalidWeightShape {
                name: name.into(),
                reason: format!("tensor '{name}' not found in weight set"),
            }
            .into());
        }
        Err(other) => return Err(other),
    };

    let dims = squeeze_trailing_ones(&view.info.dimensions);
    if dims.len() != 2 {
        return Err(LayersError::InvalidWeightShape {
            name: name.into(),
            reason: format!(
                "expected rank-2 for '{name}', got {:?}",
                view.info.dimensions
            ),
        }
        .into());
    }

    // ggml stores ne[0] as innermost → bytes are row-major [ne1, ne0] = [rows, cols]
    // when ne0=cols (in_features) and ne1=rows (out_features), matching Spec (out, in).
    let ne0 = usize_dim(dims[0], name)?;
    let ne1 = usize_dim(dims[1], name)?;
    let rows = usize::try_from(expected_rows).map_err(|_| LayersError::ConfigMismatch {
        name: name.into(),
        reason: format!("expected_rows {expected_rows} does not fit usize"),
    })?;
    let cols = usize::try_from(expected_cols).map_err(|_| LayersError::ConfigMismatch {
        name: name.into(),
        reason: format!("expected_cols {expected_cols} does not fit usize"),
    })?;

    // GGUF Llama FFN: dimensions reported as [n_embd, n_ff] for gate/up (ne0=D, ne1=I)
    // → reinterpret as [I, D]. Down is [n_ff, n_embd] → [D, I].
    if ne0 == cols && ne1 == rows {
        return view.to_f32_tensor()?.into_shape([rows, cols]);
    }
    if ne0 == rows && ne1 == cols {
        return view.to_f32_tensor()?.into_shape([cols, rows])?.transpose();
    }
    Err(LayersError::ConfigMismatch {
        name: name.into(),
        reason: format!("'{name}' dims {dims:?} incompatible with expected [{rows}, {cols}]"),
    }
    .into())
}

#[cfg(test)]
fn squeeze_trailing_ones(dims: &[u64]) -> Vec<u64> {
    let mut out: Vec<u64> = dims.to_vec();
    while out.len() > 1 && out.last() == Some(&1) {
        out.pop();
    }
    out
}

#[cfg(test)]
fn usize_dim(value: u64, name: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        LayersError::InvalidWeightShape {
            name: name.into(),
            reason: format!("{name}: dimension {value} does not fit usize"),
        }
        .into()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::test_support;
    use crate::tensor::Shape;

    #[test]
    fn loading_reports_actual_ffn_weight_name() {
        let names = [
            "blk.3.ffn_gate.weight",
            "blk.3.ffn_up.weight",
            "blk.3.ffn_down.weight",
        ];
        for bad in 1..3 {
            let dims: Vec<&[u64]> = (0..3)
                .map(|i| {
                    if i == bad {
                        &[3, 3][..]
                    } else if i == 2 {
                        &[6, 4][..]
                    } else {
                        &[4, 6][..]
                    }
                })
                .collect();
            let zeros = [0.0; 24];
            let tensors: Vec<_> = names
                .iter()
                .zip(&dims)
                .map(|(&name, &shape)| {
                    let count = usize::try_from(shape.iter().product::<u64>()).unwrap();
                    (name, shape, &zeros[..count])
                })
                .collect();
            let weights = test_support::weights(&tensors);
            let err = SwiGlu::from_weights(&weights, 3, &test_support::config()).unwrap_err();
            assert!(matches!(
                err,
                crate::PhalanxError::Layers(LayersError::ConfigMismatch { name, .. })
                    if name == names[bad]
            ));
        }
    }

    #[test]
    fn matrix_loading_handles_ggml_orientations() {
        let name = "blk.3.ffn_up.weight";
        for (dims, data) in [
            (&[3, 2][..], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0][..]),
            (&[2, 3][..], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..]),
            (&[2, 3, 1, 1][..], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0][..]),
        ] {
            let weights = test_support::weights(&[(name, dims, data)]);
            let matrix = load_matrix(&weights, name, 2, 3).unwrap();
            assert_eq!(matrix.shape().as_slice(), &[2, 3]);
            assert_eq!(matrix.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
        let weights = test_support::weights(&[(name, &[2, 2], &[1.0, 2.0, 3.0, 4.0])]);
        assert_eq!(
            load_matrix(&weights, name, 2, 2).unwrap().as_slice(),
            &[1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn matrix_loading_reports_missing_and_wrong_rank_names() {
        let name = "blk.3.ffn_down.weight";
        let weights = test_support::weights(&[(name, &[2, 2, 2], &[0.0; 8])]);
        for target in [name, "blk.3.ffn_up.weight"] {
            let err = load_matrix(&weights, target, 2, 4).unwrap_err();
            assert!(matches!(
                err,
                crate::PhalanxError::Layers(LayersError::InvalidWeightShape { name, .. })
                    if name == target
            ));
        }
    }

    fn toy_weights(hidden: usize, intermediate: usize) -> (Tensor, Tensor, Tensor) {
        #[allow(clippy::cast_precision_loss)]
        let gate = Tensor::from_vec(
            (0..intermediate * hidden)
                .map(|i| (i % 7) as f32 * 0.01 - 0.03)
                .collect(),
            Shape::new([intermediate, hidden]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let up = Tensor::from_vec(
            (0..intermediate * hidden)
                .map(|i| (i % 5) as f32 * 0.02 - 0.04)
                .collect(),
            Shape::new([intermediate, hidden]).unwrap(),
        )
        .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let down = Tensor::from_vec(
            (0..hidden * intermediate)
                .map(|i| (i % 3) as f32 * 0.01 - 0.01)
                .collect(),
            Shape::new([hidden, intermediate]).unwrap(),
        )
        .unwrap();
        (gate, up, down)
    }

    #[test]
    fn preserves_batch_seq_shape() {
        let (gate, up, down) = toy_weights(8, 16);
        let ffn = SwiGlu::from_tensors(gate, up, down).unwrap();
        let input = Tensor::ones([2, 4, 8]).unwrap();
        let output = ffn.forward(&input).unwrap();
        assert_eq!(output.shape().as_slice(), &[2, 4, 8]);
    }

    #[test]
    fn silu_matches_formula() {
        let input = Tensor::from_vec(vec![-2.0, 0.0, 1.0], Shape::new([1, 3]).unwrap()).unwrap();
        let output = silu(&input).unwrap();
        let expected: Vec<f32> = input
            .as_slice()
            .iter()
            .map(|&v| v / (1.0 + (-v).exp()))
            .collect();
        for (got, want) in output.as_slice().iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn fused_silu_multiply_matches_unfused() {
        let mut gate = Tensor::from_vec(
            vec![-20.0, -2.0, 0.0, 1.0, 20.0],
            Shape::new([1, 5]).unwrap(),
        )
        .unwrap();
        let up =
            Tensor::from_vec(vec![2.0, -3.0, 0.0, 0.25, 4.0], Shape::new([1, 5]).unwrap()).unwrap();
        let expected = silu(&gate).unwrap().mul(&up).unwrap();
        silu_mul_inplace(&mut gate, &up);
        for (&got, &want) in gate.as_slice().iter().zip(expected.as_slice()) {
            assert!((got - want).abs() <= 1e-5);
        }
    }

    #[test]
    fn forward_matches_unfused_transposed_projections() {
        let (gate, up, down) = toy_weights(8, 16);
        let ffn = SwiGlu::from_tensors(gate.clone(), up.clone(), down.clone()).unwrap();
        #[allow(clippy::cast_precision_loss)]
        let values = (0..17 * 8).map(|i| (i % 13) as f32 * 0.2 - 1.0).collect();
        let input = Tensor::from_vec(values, Shape::new([17, 8]).unwrap()).unwrap();
        let gate_out = input.matmul(&gate.transpose().unwrap()).unwrap();
        let up_out = input.matmul(&up.transpose().unwrap()).unwrap();
        let expected = silu(&gate_out)
            .unwrap()
            .mul(&up_out)
            .unwrap()
            .matmul(&down.transpose().unwrap())
            .unwrap();
        let actual = ffn.forward(&input).unwrap();
        for (&got, &want) in actual.as_slice().iter().zip(expected.as_slice()) {
            assert!((got - want).abs() <= 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn rejects_wrong_last_dim() {
        let (gate, up, down) = toy_weights(8, 16);
        let ffn = SwiGlu::from_tensors(gate, up, down).unwrap();
        let err = ffn.forward(&Tensor::ones([2, 4]).unwrap()).unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Layers(LayersError::InvalidActivationShape { .. })
        ));
    }

    #[test]
    fn weight_name_helpers() {
        assert_eq!(ffn_gate_weight_name(0), "blk.0.ffn_gate.weight");
        assert_eq!(ffn_up_weight_name(2), "blk.2.ffn_up.weight");
        assert_eq!(ffn_down_weight_name(1), "blk.1.ffn_down.weight");
    }
}
