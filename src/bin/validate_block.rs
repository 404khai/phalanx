//! Odyssey decoder block validation contract.

use anyhow::{Context, Result, bail};
use phalanx::{Attention, RmsNorm, Rope, RopeConfig, Shape, SwiGlu, Tensor, TransformerBlock};
use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Manifest {
    shape: Vec<usize>,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    apply_rope: bool,
    rope_theta: f32,
    position_offset: usize,
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("usage: validate_block <work_dir>")?,
    );
    let m: Manifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    if m.shape.len() != 3 || m.shape[2] != m.hidden_size {
        bail!("shape must be [batch, seq, hidden_size]");
    }
    let d = m.hidden_size;
    let q = m
        .num_heads
        .checked_mul(m.head_dim)
        .context("query dimension overflow")?;
    let kv = m
        .num_kv_heads
        .checked_mul(m.head_dim)
        .context("KV dimension overflow")?;
    let attn = Attention::from_tensors(
        read(&dir, "w_q", &[q, d])?,
        read(&dir, "w_k", &[kv, d])?,
        read(&dir, "w_v", &[kv, d])?,
        read(&dir, "w_o", &[d, q])?,
        m.num_heads,
        m.num_kv_heads,
        m.head_dim,
    )?;
    let ffn = SwiGlu::from_tensors(
        read(&dir, "w_gate", &[m.intermediate_size, d])?,
        read(&dir, "w_up", &[m.intermediate_size, d])?,
        read(&dir, "w_down", &[d, m.intermediate_size])?,
    )?;
    let block = TransformerBlock::from_parts(
        RmsNorm::from_tensor(read(&dir, "attn_norm", &[d])?, m.rms_norm_eps)?,
        attn,
        RmsNorm::from_tensor(read(&dir, "ffn_norm", &[d])?, m.rms_norm_eps)?,
        ffn,
    )?;
    let rope = if m.apply_rope {
        Some(Rope::from_rope_config(
            &RopeConfig {
                dimension_count: u32::try_from(m.head_dim)?,
                freq_base: m.rope_theta,
                scaling: None,
            },
            m.head_dim,
            m.position_offset
                .checked_add(m.shape[1])
                .context("position overflow")?
                .max(64),
        )?)
    } else {
        None
    };
    let output = block.forward(
        &read(&dir, "x_in", &m.shape)?,
        rope.as_ref(),
        m.position_offset,
    )?;
    let bytes: Vec<u8> = output
        .as_slice()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(dir.join("y_out.bin"), bytes)?;
    Ok(())
}

fn read(dir: &Path, name: &str, shape: &[usize]) -> Result<Tensor> {
    let bytes = fs::read(dir.join(format!("{name}.bin")))?;
    if bytes.len() % 4 != 0 {
        bail!("{name} byte length is not a multiple of 4");
    }
    let data = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(Tensor::from_vec(data, Shape::new(shape.to_vec())?)?)
}
