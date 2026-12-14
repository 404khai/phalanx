//! Cross-implementation Odyssey tokenizer validator.

use std::{fs, path::PathBuf, process::ExitCode};

use anyhow::{Context, Result};
use phalanx::{DecodeOptions, EncodeOptions, Tokenizer};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[allow(clippy::struct_excessive_bools)]
struct Case {
    text: String,
    normalize: bool,
    allow_special_tokens: bool,
    add_bos: bool,
    add_eos: bool,
}

#[derive(Serialize)]
struct Output {
    ids: Vec<u32>,
    decoded: String,
}

fn run() -> Result<()> {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .context("usage: validate_tokenizer <work_dir>")?;
    let tokenizer = Tokenizer::from_odyssey_dir(dir.join("model"))?;
    let cases: Vec<Case> = serde_json::from_slice(&fs::read(dir.join("cases.json"))?)?;
    let outputs = cases
        .into_iter()
        .map(|case| {
            let ids = tokenizer.encode_with_special_tokens(
                &case.text,
                EncodeOptions {
                    add_bos: case.add_bos,
                    add_eos: case.add_eos,
                },
                case.normalize,
                case.allow_special_tokens,
            )?;
            let decoded = tokenizer.decode_with_options(
                &ids,
                DecodeOptions {
                    skip_special: false,
                    skip_control: false,
                },
            )?;
            Ok(Output { ids, decoded })
        })
        .collect::<Result<Vec<_>>>()?;
    fs::write(
        dir.join("tokenizer_out.json"),
        serde_json::to_string_pretty(&outputs)? + "\n",
    )?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("validate_tokenizer error: {err:#}");
            ExitCode::FAILURE
        }
    }
}
