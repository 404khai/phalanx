//! Cross-implementation KV-cache validator binary.
//!
//! Reads a work directory with:
//!
//! - `manifest.json` — shapes, head layout, optional `RoPE` flag, and `prefill_len`
//! - `x_in.bin`, `w_q.bin`, `w_k.bin`, `w_v.bin`, `w_o.bin` — row-major f32 LE
//!
//! Executes prefill (`0..prefill_len`) followed by single-token incremental
//! decode (`prefill_len..seq`) through [`Attention::forward_cached`] and writes
//! `y_out.bin` and `phalanx_result.json`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use phalanx::model::RopeConfig;
use phalanx::{Attention, LayerKvCache, Rope, Shape, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
struct Manifest {
    shape: Vec<usize>,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    #[serde(default)]
    apply_rope: bool,
    #[serde(default = "default_theta")]
    rope_theta: f32,
    #[serde(default)]
    prefill_len: Option<usize>,
}

fn default_theta() -> f32 {
    10_000.0
}

#[derive(Debug, Serialize)]
struct PhalanxResult {
    status: String,
    shape: Vec<usize>,
    prefill_len: usize,
    cached_seq_len: usize,
    self_parity_max_err: f32,
    y_out: String,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("validate_kv_cache error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .context("usage: validate_kv_cache <work_dir>")?;

    let manifest: Manifest = serde_json::from_str(
        &fs::read_to_string(dir.join("manifest.json")).context("read manifest.json")?,
    )
    .context("parse manifest.json")?;

    let (batch, seq) = match manifest.shape.as_slice() {
        [s, _] => (1usize, *s),
        [b, s, _] => (*b, *s),
        other => bail!("expected rank-2 or rank-3 shape, got {other:?}"),
    };
    let prefill_len = manifest.prefill_len.unwrap_or(seq / 2).min(seq);

    let q_out = manifest.num_heads * manifest.head_dim;
    let kv_out = manifest.num_kv_heads * manifest.head_dim;
    let hidden = manifest.hidden_size;

    let w_q = read_tensor(&dir.join("w_q.bin"), &[q_out, hidden])?;
    let w_k = read_tensor(&dir.join("w_k.bin"), &[kv_out, hidden])?;
    let w_v = read_tensor(&dir.join("w_v.bin"), &[kv_out, hidden])?;
    let w_o = read_tensor(&dir.join("w_o.bin"), &[hidden, q_out])?;

    let attn = Attention::from_tensors(
        w_q,
        w_k,
        w_v,
        w_o,
        manifest.num_heads,
        manifest.num_kv_heads,
        manifest.head_dim,
    )
    .context("build Attention")?;

    let x_in = read_tensor(&dir.join("x_in.bin"), &manifest.shape)?;
    let x_3d = x_in.reshape([batch, seq, hidden])?;

    let rope = if manifest.apply_rope {
        Some(
            Rope::from_rope_config(
                &RopeConfig {
                    dimension_count: u32::try_from(manifest.head_dim)
                        .context("head_dim does not fit u32")?,
                    freq_base: manifest.rope_theta,
                    scaling: None,
                },
                manifest.head_dim,
                seq.max(64),
            )
            .context("build Rope")?,
        )
    } else {
        None
    };

    let mut cache = LayerKvCache::new(batch, manifest.num_kv_heads, seq.max(1), manifest.head_dim)
        .context("allocate LayerKvCache")?;
    let mut chunks = Vec::new();

    if prefill_len > 0 {
        let prefill = slice_seq_3d(&x_3d, 0, prefill_len)?;
        chunks.push(
            attn.forward_cached(&prefill, rope.as_ref(), &mut cache)
                .context("prefill forward_cached")?,
        );
    }
    for pos in prefill_len..seq {
        let step = slice_seq_3d(&x_3d, pos, 1)?;
        chunks.push(
            attn.forward_cached(&step, rope.as_ref(), &mut cache)
                .context("decode forward_cached")?,
        );
    }

    let y_cached = concat_seq_3d(&chunks, batch, hidden)?.into_shape(manifest.shape.clone())?;
    let y_full = attn
        .forward(&x_in, rope.as_ref(), 0)
        .context("reference full attention forward")?;
    let self_parity_max_err = compute_max_abs_err(y_cached.as_slice(), y_full.as_slice())?;

    write_f32_bin(&dir.join("y_out.bin"), y_cached.as_slice())?;

    let result = PhalanxResult {
        status: "ok".into(),
        shape: manifest.shape,
        prefill_len,
        cached_seq_len: cache.seq_len(),
        self_parity_max_err,
        y_out: "y_out.bin".into(),
    };
    fs::write(
        dir.join("phalanx_result.json"),
        serde_json::to_string_pretty(&result)? + "\n",
    )?;
    println!(
        "phalanx validate_kv_cache: wrote y_out.bin (self_parity_max_err={self_parity_max_err:.3e})"
    );
    Ok(())
}

fn slice_seq_3d(x: &Tensor, start: usize, len: usize) -> Result<Tensor> {
    let shape = x.shape().as_slice();
    let (batch, seq, dim) = (shape[0], shape[1], shape[2]);
    let src = x.as_slice();
    let mut out = Vec::with_capacity(batch * len * dim);
    for b in 0..batch {
        let base = (b * seq + start) * dim;
        out.extend_from_slice(&src[base..base + len * dim]);
    }
    Ok(Tensor::from_vec(out, Shape::new([batch, len, dim])?)?)
}

fn concat_seq_3d(chunks: &[Tensor], batch: usize, dim: usize) -> Result<Tensor> {
    let total_seq: usize = chunks.iter().map(|c| c.shape().as_slice()[1]).sum();
    let mut out = Vec::with_capacity(batch * total_seq * dim);
    for b in 0..batch {
        for c in chunks {
            let s = c.shape().as_slice()[1];
            let base = b * s * dim;
            out.extend_from_slice(&c.as_slice()[base..base + s * dim]);
        }
    }
    Ok(Tensor::from_vec(out, Shape::new([batch, total_seq, dim])?)?)
}

fn read_tensor(path: &Path, shape: &[usize]) -> Result<Tensor> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if bytes.len() % 4 != 0 {
        bail!(
            "{} length {} not multiple of 4",
            path.display(),
            bytes.len()
        );
    }
    let mut data = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let expected: usize = shape.iter().product();
    if data.len() != expected {
        bail!(
            "{} has {} f32 values, expected {} for shape {:?}",
            path.display(),
            data.len(),
            expected,
            shape
        );
    }
    Ok(Tensor::from_vec(data, Shape::new(shape.to_vec())?)?)
}

fn compute_max_abs_err(cached: &[f32], full: &[f32]) -> Result<f32> {
    if cached.len() != full.len() {
        bail!(
            "output length mismatch: cached={} vs full={}",
            cached.len(),
            full.len()
        );
    }
    let mut max_err = 0.0f32;
    for (idx, (&a, &b)) in cached.iter().zip(full).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            bail!("non-finite attention output at index {idx}: cached={a}, full={b}");
        }
        max_err = max_err.max((a - b).abs());
    }
    Ok(max_err)
}

fn write_f32_bin(path: &Path, data: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::compute_max_abs_err;

    #[test]
    fn rejects_nan_instead_of_reporting_zero_error() {
        let err = compute_max_abs_err(&[1.0, f32::NAN], &[1.0, 2.0]).unwrap_err();
        assert!(err.to_string().contains("non-finite"));
    }

    #[test]
    fn computes_max_abs_diff_for_finite_slices() {
        let err = compute_max_abs_err(&[1.0, 2.5], &[1.0, 2.0]).unwrap();
        assert!((err - 0.5).abs() < 1e-6);
    }
}
