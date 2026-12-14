//! Cross-implementation embedding lookup validator.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use phalanx::{EmbeddingTable, Shape, Tensor};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Manifest {
    vocab_size: usize,
    hidden_size: usize,
    batch: usize,
    seq: usize,
}

#[derive(Serialize)]
struct PhalanxResult {
    status: &'static str,
    shape: [usize; 3],
    y_out: &'static str,
}

fn run() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .context("usage: validate_embeddings <work_dir>")?;
    validate(&dir)
}

fn validate(dir: &Path) -> Result<()> {
    let manifest: Manifest =
        serde_json::from_slice(&fs::read(dir.join("manifest.json")).context("read manifest.json")?)
            .context("parse manifest.json")?;
    let bytes = fs::read(dir.join("weight.bin")).context("read weight.bin")?;
    let expected = manifest
        .vocab_size
        .checked_mul(manifest.hidden_size)
        .and_then(|n| n.checked_mul(4))
        .context("weight shape overflow")?;
    if bytes.len() != expected {
        bail!(
            "weight.bin length {} does not match expected {expected}",
            bytes.len()
        );
    }
    let values = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let table = EmbeddingTable::from_tensor(Tensor::from_vec(
        values,
        Shape::new([manifest.vocab_size, manifest.hidden_size])?,
    )?)?;
    let count = manifest
        .batch
        .checked_mul(manifest.seq)
        .context("ID shape overflow")?;
    if manifest.batch == 0 || manifest.seq == 0 {
        bail!("batch and seq must be positive");
    }
    let ids = fs::read(dir.join("ids.bin")).context("read ids.bin")?;
    if ids.len() != count.checked_mul(8).context("ID byte length overflow")? {
        bail!("ids.bin length does not match batch and seq");
    }
    let token_ids = ids
        .chunks_exact(8)
        .map(|chunk| {
            let raw = i64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"));
            u32::try_from(raw).context("token ID must fit u32")
        })
        .collect::<Result<Vec<_>>>()?;
    let output = table.forward(&token_ids)?;
    let mut bytes = Vec::with_capacity(output.as_slice().len() * 4);
    for value in output.as_slice() {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(dir.join("y_out.bin"), bytes)?;
    let result = PhalanxResult {
        status: "ok",
        shape: [manifest.batch, manifest.seq, manifest.hidden_size],
        y_out: "y_out.bin",
    };
    fs::write(
        dir.join("phalanx_result.json"),
        serde_json::to_string_pretty(&result)? + "\n",
    )?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("validate_embeddings error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_manifest_rows_and_rejects_bad_ids() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/embedding-validator-test");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("manifest.json"),
            r#"{"vocab_size":2,"hidden_size":2,"batch":1,"seq":2}"#,
        )
        .unwrap();
        let bytes: Vec<u8> = [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        fs::write(dir.join("weight.bin"), bytes).unwrap();
        let ids: Vec<u8> = [1_i64, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(dir.join("ids.bin"), ids).unwrap();
        validate(&dir).unwrap();
        let expected: Vec<u8> = [3.0_f32, 4.0, 1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(fs::read(dir.join("y_out.bin")).unwrap(), expected);
        fs::write(
            dir.join("ids.bin"),
            [2_i64, -1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(validate(&dir).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
