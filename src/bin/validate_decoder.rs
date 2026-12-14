//! Validate a GGUF decoder against token IDs in a manifest.

use anyhow::{Context, Result};
use phalanx::{KvCache, LlamaModel, WeightSet};
use serde::Deserialize;
use std::{fs, path::PathBuf};

#[derive(Deserialize)]
struct Manifest {
    model: PathBuf,
    tokens: Vec<u32>,
    batch: usize,
    seq: usize,
    #[serde(default)]
    cached: bool,
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args()
            .nth(1)
            .context("usage: validate_decoder <work_dir>")?,
    );
    let m: Manifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let path = if m.model.is_absolute() {
        m.model
    } else {
        dir.join(m.model)
    };
    let weights = WeightSet::open_mmap(path)?;
    let model = LlamaModel::from_weights(&weights)?;
    let output = if m.cached {
        model.forward_cached(
            &m.tokens,
            m.batch,
            m.seq,
            &mut KvCache::from_config(model.config(), m.batch)?,
        )?
    } else {
        model.forward(&m.tokens, m.batch, m.seq)?
    };
    let bytes: Vec<u8> = output
        .as_slice()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    fs::write(dir.join("logits.bin"), bytes)?;
    Ok(())
}
