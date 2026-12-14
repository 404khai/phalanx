//! Odyssey byte-level BPE artifact and normalization support.

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

use super::encode::{MergeRule, byte_to_char};
use super::error::TokenizerError;
use super::special::SpecialTokens;
use super::vocab::{TokenType, Vocabulary};
use crate::errors::Result;
use crate::gguf::{GgufFile, MetadataValue};

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
pub(super) struct Normalization {
    form: String,
    lowercase: bool,
    strip: bool,
    collapse_whitespace: bool,
    preserve_newlines: bool,
}

impl Default for Normalization {
    fn default() -> Self {
        Self {
            form: "NFKC".into(),
            lowercase: false,
            strip: true,
            collapse_whitespace: true,
            preserve_newlines: true,
        }
    }
}

impl Normalization {
    fn validate(&self) -> Result<()> {
        if !matches!(
            self.form.to_uppercase().as_str(),
            "" | "NONE" | "NFC" | "NFD" | "NFKC" | "NFKD"
        ) {
            return Err(invalid(format!(
                "unsupported normalization form {:?}",
                self.form
            )));
        }
        Ok(())
    }

    pub(super) fn apply(&self, text: &str) -> String {
        let text: String = match self.form.to_uppercase().as_str() {
            "NFC" => text.nfc().collect(),
            "NFD" => text.nfd().collect(),
            "NFKC" => text.nfkc().collect(),
            "NFKD" => text.nfkd().collect(),
            _ => text.to_owned(),
        };
        let text = if self.lowercase {
            text.to_lowercase()
        } else {
            text
        };
        let mut out = String::new();
        let mut spaces = false;
        let mut newlines = 0;
        for ch in text.chars() {
            if self.collapse_whitespace && python_whitespace(ch) {
                if self.preserve_newlines && ch == '\n' {
                    spaces = false;
                    newlines += 1;
                    if newlines <= 2 {
                        out.push('\n');
                    }
                } else if !spaces {
                    out.push(' ');
                    spaces = true;
                    newlines = 0;
                }
            } else {
                out.push(ch);
                spaces = false;
                newlines = 0;
            }
        }
        if self.strip {
            out.trim_matches(python_whitespace).to_owned()
        } else {
            out
        }
    }

    pub(super) fn from_gguf(file: &GgufFile) -> Result<Option<Self>> {
        let Some(encoding) = file.get("odyssey.tokenizer.byte_encoding") else {
            return Ok(None);
        };
        if encoding.as_str() != Some("gpt2") {
            return Err(invalid("unsupported Odyssey byte encoding".into()));
        }
        let mut norm = Self::default();
        if let Some(value) = file.get("odyssey.tokenizer.normalization.form") {
            value
                .as_str()
                .ok_or_else(|| invalid("invalid normalization form".into()))?
                .clone_into(&mut norm.form);
        }
        for (key, target) in [
            (
                "odyssey.tokenizer.normalization.lowercase",
                &mut norm.lowercase,
            ),
            ("odyssey.tokenizer.normalization.strip", &mut norm.strip),
            (
                "odyssey.tokenizer.normalization.collapse_whitespace",
                &mut norm.collapse_whitespace,
            ),
            (
                "odyssey.tokenizer.normalization.preserve_newlines",
                &mut norm.preserve_newlines,
            ),
        ] {
            if let Some(value) = file.get(key) {
                let MetadataValue::Bool(value) = value else {
                    return Err(invalid(format!("{key} must be boolean")));
                };
                *target = *value;
            }
        }
        norm.validate()?;
        Ok(Some(norm))
    }
}

fn python_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

#[derive(Deserialize)]
#[serde(default)]
struct Config {
    algorithm: String,
    byte_level: bool,
    lowercase: bool,
    pad_id: u32,
    bos_id: u32,
    eos_id: u32,
    unk_id: u32,
    special_tokens: Vec<String>,
    normalization: Normalization,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            algorithm: "bpe".into(),
            byte_level: true,
            lowercase: false,
            pad_id: 0,
            bos_id: 1,
            eos_id: 2,
            unk_id: 3,
            special_tokens: Vec::new(),
            normalization: Normalization::default(),
        }
    }
}

pub(super) fn load(
    dir: &Path,
) -> Result<(Vocabulary, SpecialTokens, Vec<MergeRule>, Normalization)> {
    let parse = |name: &str| -> Result<String> { Ok(std::fs::read_to_string(dir.join(name))?) };
    let metadata_path = dir.join("metadata.json");
    if metadata_path.exists() {
        let metadata: serde_json::Value =
            serde_json::from_str(&parse("metadata.json")?).map_err(|e| invalid(e.to_string()))?;
        if metadata.get("format").and_then(serde_json::Value::as_str) != Some("odyssey-bpe")
            || metadata.get("version").and_then(serde_json::Value::as_u64) != Some(1)
        {
            return Err(invalid(
                "unsupported Odyssey artifact format or version".into(),
            ));
        }
    }
    let config: Config =
        serde_json::from_str(&parse("config.json")?).map_err(|e| invalid(e.to_string()))?;
    if config.algorithm != "bpe" || !config.byte_level {
        return Err(invalid(
            "only byte-level BPE artifacts are supported".into(),
        ));
    }
    let mut norm = config.normalization;
    norm.lowercase = config.lowercase;
    norm.validate()?;
    let vocab: HashMap<String, usize> =
        serde_json::from_str(&parse("vocab.json")?).map_err(|e| invalid(e.to_string()))?;
    let mut pieces = vec![None; vocab.len()];
    let mut types = vec![TokenType::Normal; vocab.len()];
    for (surface, id) in vocab {
        if id >= pieces.len() || pieces[id].is_some() {
            return Err(invalid(
                "vocabulary IDs must be unique and contiguous".into(),
            ));
        }
        let is_special = config.special_tokens.iter().any(|s| s == &surface);
        let piece = if is_special {
            types[id] = TokenType::Control;
            surface
        } else {
            surface
                .chars()
                .map(|ch| {
                    u8::try_from(u32::from(ch))
                        .map(byte_to_char)
                        .map_err(|_| invalid("vocabulary key is not Latin-1".into()))
                })
                .collect::<Result<String>>()?
        };
        pieces[id] = Some(piece);
    }
    let pieces = pieces
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| invalid("vocabulary IDs must be contiguous".into()))?;
    let special = SpecialTokens {
        bos: Some(config.bos_id),
        eos: Some(config.eos_id),
        unknown: Some(config.unk_id),
        padding: Some(config.pad_id),
        separator: None,
    };
    for id in [config.bos_id, config.eos_id, config.unk_id, config.pad_id] {
        if id as usize >= pieces.len() {
            return Err(invalid("special token ID out of range".into()));
        }
    }
    let mut merges = Vec::new();
    for line in parse("merges.txt")?.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let left = fields
            .next()
            .ok_or_else(|| invalid("missing merge".into()))?;
        let right = fields
            .next()
            .ok_or_else(|| invalid("missing merge".into()))?;
        merges.push(MergeRule {
            left: hex_piece(left)?,
            right: hex_piece(right)?,
        });
    }
    Ok((
        Vocabulary::new(pieces, None, Some(types))?,
        special,
        merges,
        norm,
    ))
}

fn hex_piece(hex: &str) -> Result<String> {
    if hex.is_empty() || hex.len() % 2 != 0 || !hex.is_ascii() {
        return Err(invalid("invalid merge hex".into()));
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16)
                .map(byte_to_char)
                .map_err(|_| invalid("invalid merge hex".into()))
        })
        .collect()
}

fn invalid(reason: String) -> crate::PhalanxError {
    TokenizerError::InvalidArtifact { reason }.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{EncodeOptions, Tokenizer};

    #[test]
    fn loads_directory_and_merges_binary_pieces() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/odyssey-tokenizer-test");
        std::fs::create_dir_all(&dir).unwrap();
        let mut vocab = HashMap::new();
        for (id, token) in ["<pad>", "<bos>", "<eos>", "<unk>"].iter().enumerate() {
            vocab.insert((*token).to_owned(), id);
        }
        for byte in 0..=u8::MAX {
            vocab.insert(char::from(byte).to_string(), usize::from(byte) + 4);
        }
        vocab.insert(" a".to_owned(), 260);
        std::fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
        std::fs::write(
            dir.join("merges.txt"),
            "#odyssey-bpe-merges v1 hex-freq\n20 61 2\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"special_tokens":["<pad>","<bos>","<eos>","<unk>"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("metadata.json"),
            r#"{"format":"odyssey-bpe","version":1}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_odyssey_dir(&dir).unwrap();
        let ids = tok
            .encode(
                "Ａ  a💡",
                EncodeOptions {
                    add_bos: false,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(ids, [69, 260, 244, 163, 150, 165]);
        assert_eq!(tok.decode(&ids).unwrap(), "A a💡");
        let special_ids = tok
            .encode(
                "<bos>é<eos>",
                EncodeOptions {
                    add_bos: false,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(special_ids, [1, 199, 173, 2]);
        let literal_ids = tok
            .encode_with_special_tokens(
                "<bos>",
                EncodeOptions {
                    add_bos: false,
                    add_eos: false,
                },
                true,
                false,
            )
            .unwrap();
        assert_ne!(literal_ids, [1]);
        assert_eq!(tok.decode(&literal_ids).unwrap(), "<bos>");
        std::fs::write(
            dir.join("metadata.json"),
            r#"{"format":"odyssey-bpe","version":2}"#,
        )
        .unwrap();
        assert!(Tokenizer::from_odyssey_dir(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
