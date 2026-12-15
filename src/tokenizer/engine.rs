//! Tokenizer facade: load from GGUF, encode text, decode token ids.
//!
//! # Pipeline
//!
//! ```text
//! GgufFile metadata ──► Vocabulary + SpecialTokens + merges
//!                              │
//!                     encode ◄─┴─► decode
//! ```

use tracing::debug;

use super::decode::{DecodeOptions, piece_to_bytes};
use super::encode::{MergeRule, char_to_byte, encode_bpe, encode_greedy};
use super::error::TokenizerError;
use super::keys;
use super::odyssey::Normalization;
use super::special::SpecialTokens;
use super::vocab::{TokenType, Vocabulary};
use crate::errors::Result;
use crate::gguf::{GgufFile, MetadataValue};

/// Tokenizer family declared by `tokenizer.ggml.model`.
///
/// ```
/// use phalanx::TokenizerModel;
///
/// assert!(TokenizerModel::parse("gpt2").prefers_bpe());
/// assert_eq!(TokenizerModel::parse("unknown"), TokenizerModel::Unknown);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenizerModel {
    /// Llama-style `SentencePiece` pieces + scores.
    Llama,
    /// Replit `SentencePiece` variant.
    Replit,
    /// GPT-2 / GPT-NeoX BPE with merge rules.
    Gpt2,
    /// RWKV tokenizer.
    Rwkv,
    /// Unrecognised model string — still usable if tokens are present.
    Unknown,
}

impl TokenizerModel {
    /// Parse the GGUF model name string.
    #[must_use]
    pub fn parse(name: &str) -> Self {
        match name {
            "llama" => Self::Llama,
            "replit" => Self::Replit,
            "gpt2" => Self::Gpt2,
            "rwkv" => Self::Rwkv,
            _ => Self::Unknown,
        }
    }

    /// Prefer BPE merges when this family typically ships them.
    #[must_use]
    pub const fn prefers_bpe(self) -> bool {
        matches!(self, Self::Gpt2)
    }
}

/// Options for [`Tokenizer::encode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Prepend the BOS id when the model declares one.
    pub add_bos: bool,
    /// Append the EOS id when the model declares one.
    pub add_eos: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            // Prefill normally starts with BOS for decoder-only Llama-family models.
            add_bos: true,
            add_eos: false,
        }
    }
}

/// Loaded tokenizer ready for encode / decode.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    model: TokenizerModel,
    vocab: Vocabulary,
    special: SpecialTokens,
    merges: Vec<MergeRule>,
    added_tokens: Vec<String>,
    normalization: Option<Normalization>,
}

impl Tokenizer {
    /// Load tokenizer tables from an already-parsed [`GgufFile`].
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError`] when required keys are missing or malformed.
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        file.validate_odyssey_version()?;
        let model_name = required_str(file, keys::MODEL)?;
        let model = TokenizerModel::parse(model_name);
        let normalization = Normalization::from_gguf(file)?;

        let tokens = required_string_array(file, keys::TOKENS)?;
        let scores = optional_f32_array(file, keys::SCORES, tokens.len())?;
        let raw_types = optional_i32_array(file, keys::TOKEN_TYPE, tokens.len())?;
        let token_types =
            raw_types.map(|values| values.into_iter().map(TokenType::from_i32).collect());

        let vocab = Vocabulary::new(tokens, scores, token_types)?;
        let special = load_special_tokens(file, vocab.len())?;

        let merges = match file.get(keys::MERGES) {
            None => Vec::new(),
            Some(value) => string_array(value, keys::MERGES)?
                .into_iter()
                .filter_map(|line| MergeRule::parse(&line))
                .collect(),
        };

        let added_tokens = match file.get(keys::ADDED_TOKENS) {
            None => Vec::new(),
            Some(value) => string_array(value, keys::ADDED_TOKENS)?,
        };

        debug!(
            model = ?model,
            vocab_size = vocab.len(),
            merges = merges.len(),
            "loaded tokenizer from GGUF metadata"
        );

        Ok(Self {
            model,
            vocab,
            special,
            merges,
            added_tokens,
            normalization,
        })
    }

    /// Load an Odyssey byte-level BPE tokenizer directory.
    ///
    /// # Errors
    ///
    /// Returns an error for missing or malformed artifacts.
    pub fn from_odyssey_dir(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let (vocab, special, merges, normalization) = super::odyssey::load(path.as_ref())?;
        Ok(Self {
            model: TokenizerModel::Gpt2,
            vocab,
            special,
            merges,
            added_tokens: Vec::new(),
            normalization: Some(normalization),
        })
    }

    /// Construct from pre-built parts (unit tests and non-GGUF loaders).
    #[must_use]
    pub fn from_parts(
        model: TokenizerModel,
        vocab: Vocabulary,
        special: SpecialTokens,
        merges: Vec<MergeRule>,
    ) -> Self {
        Self {
            model,
            vocab,
            special,
            merges,
            added_tokens: Vec::new(),
            normalization: None,
        }
    }

    /// Tokenizer family.
    #[must_use]
    pub fn model(&self) -> TokenizerModel {
        self.model
    }

    /// Borrow the vocabulary.
    #[must_use]
    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    /// Borrow special token ids.
    #[must_use]
    pub fn special(&self) -> &SpecialTokens {
        &self.special
    }

    /// BPE merge rules (empty for pure SentencePiece-style files).
    #[must_use]
    pub fn merges(&self) -> &[MergeRule] {
        &self.merges
    }

    /// Added-token strings from metadata, if any.
    #[must_use]
    pub fn added_tokens(&self) -> &[String] {
        &self.added_tokens
    }

    /// Encode `text` into token ids.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::EncodeFailure`] when a span cannot be mapped.
    pub fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<u32>> {
        self.encode_with_normalization(text, options, true)
    }

    /// Encode with optional Odyssey text normalization.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::EncodeFailure`] when a span cannot be mapped.
    pub fn encode_with_normalization(
        &self,
        text: &str,
        options: EncodeOptions,
        normalize: bool,
    ) -> Result<Vec<u32>> {
        self.encode_with_special_tokens(text, options, normalize, true)
    }

    /// Encode with explicit normalization and inline special-token handling.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::EncodeFailure`] when a span cannot be mapped.
    pub fn encode_with_special_tokens(
        &self,
        text: &str,
        options: EncodeOptions,
        normalize: bool,
        allow_special_tokens: bool,
    ) -> Result<Vec<u32>> {
        let normalized = self
            .normalization
            .as_ref()
            .filter(|_| normalize)
            .map(|n| n.apply(text));
        let text = normalized.as_deref().unwrap_or(text);
        let mut ids = if self.normalization.is_some() && allow_special_tokens {
            let specials: Vec<_> = self
                .vocab
                .tokens()
                .iter()
                .enumerate()
                .filter_map(|(index, piece)| {
                    let id = u32::try_from(index).ok()?;
                    matches!(
                        self.vocab.token_type(id),
                        TokenType::Control | TokenType::Unknown
                    )
                    .then_some((piece.as_str(), id))
                    .filter(|(piece, _)| !piece.is_empty())
                })
                .collect();
            let mut ids = Vec::new();
            let mut remaining = text;
            loop {
                let next = specials
                    .iter()
                    .filter_map(|&(piece, id)| remaining.find(piece).map(|pos| (pos, piece, id)))
                    .min_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.len().cmp(&a.1.len())));
                let Some((pos, piece, id)) = next else {
                    ids.extend(encode_bpe(&self.vocab, &self.merges, remaining, true)?);
                    break;
                };
                ids.extend(encode_bpe(
                    &self.vocab,
                    &self.merges,
                    &remaining[..pos],
                    true,
                )?);
                ids.push(id);
                remaining = &remaining[pos + piece.len()..];
            }
            ids
        } else if self.model == TokenizerModel::Gpt2 || !self.merges.is_empty() {
            encode_bpe(
                &self.vocab,
                &self.merges,
                text,
                self.model == TokenizerModel::Gpt2,
            )?
        } else {
            encode_greedy(&self.vocab, text)?
        };

        if let Some(bos) = self.special.bos.filter(|_| options.add_bos) {
            ids.insert(0, bos);
        }
        if let Some(eos) = self.special.eos.filter(|_| options.add_eos) {
            ids.push(eos);
        }

        Ok(ids)
    }

    /// Decode token ids with default display options (skip specials/control).
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownTokenId`] for out-of-range ids.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.decode_with_options(ids, DecodeOptions::default())
    }

    /// Decode token ids with explicit options.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownTokenId`] for out-of-range ids, or
    /// invalid UTF-8 if byte pieces concatenate into a partial sequence
    /// (lossy replacement is intentionally avoided — callers see the error).
    pub fn decode_with_options(&self, ids: &[u32], options: DecodeOptions) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_token_bytes(id, options, &mut bytes)?;
        }

        String::from_utf8(bytes).map_err(|err| {
            TokenizerError::InvalidUtf8 {
                reason: err.to_string(),
            }
            .into()
        })
    }

    /// Append the decoded bytes of one token using the same rules as batch decoding.
    ///
    /// # Errors
    /// Returns an error for an unknown token or invalid byte alphabet.
    pub fn decode_token_bytes(
        &self,
        id: u32,
        options: DecodeOptions,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if options.skip_special && self.special.contains(id) {
            return Ok(());
        }
        let token_type = self.vocab.token_type(id);
        if options.skip_control && token_type.is_skippable_on_decode() {
            return Ok(());
        }
        let piece = self.vocab.piece(id)?;
        if self.model == TokenizerModel::Gpt2
            && !self.special.contains(id)
            && !token_type.is_skippable_on_decode()
        {
            for ch in piece.chars() {
                out.push(
                    char_to_byte(ch).ok_or_else(|| TokenizerError::InvalidArtifact {
                        reason: format!("invalid byte alphabet character {ch:?}"),
                    })?,
                );
            }
        } else if self.model == TokenizerModel::Gpt2 {
            out.extend_from_slice(piece.as_bytes());
        } else {
            out.extend_from_slice(&piece_to_bytes(piece));
        }
        Ok(())
    }

    /// Decode a single id to its vocabulary piece (no ▁ rewriting).
    ///
    /// Useful for debugging and logits inspection UIs.
    ///
    /// # Errors
    ///
    /// Returns [`TokenizerError::UnknownTokenId`] when out of range.
    pub fn id_to_piece(&self, id: u32) -> Result<&str> {
        self.vocab.piece(id)
    }
}

fn load_special_tokens(file: &GgufFile, vocab_size: usize) -> Result<SpecialTokens> {
    Ok(SpecialTokens {
        bos: optional_token_id(file, keys::BOS_TOKEN_ID, "bos", vocab_size)?,
        eos: optional_token_id(file, keys::EOS_TOKEN_ID, "eos", vocab_size)?,
        unknown: optional_token_id(file, keys::UNKNOWN_TOKEN_ID, "unknown", vocab_size)?,
        separator: optional_token_id(file, keys::SEPARATOR_TOKEN_ID, "separator", vocab_size)?,
        padding: optional_token_id(file, keys::PADDING_TOKEN_ID, "padding", vocab_size)?,
    })
}

fn optional_token_id(
    file: &GgufFile,
    key: &'static str,
    name: &'static str,
    vocab_size: usize,
) -> Result<Option<u32>> {
    let Some(value) = file.get(key) else {
        return Ok(None);
    };
    let id = match value {
        MetadataValue::U32(v) => *v,
        MetadataValue::I32(v) => u32::try_from(*v).map_err(|_| TokenizerError::InvalidType {
            key,
            reason: format!("negative special token id {v}"),
        })?,
        other => {
            return Err(TokenizerError::InvalidType {
                key,
                reason: format!("expected u32/i32, got {:?}", other.value_type()),
            }
            .into());
        }
    };
    if usize::try_from(id).unwrap_or(usize::MAX) >= vocab_size {
        return Err(TokenizerError::InvalidSpecialToken {
            name,
            id,
            vocab_size,
        }
        .into());
    }
    Ok(Some(id))
}

fn required_str<'a>(file: &'a GgufFile, key: &'static str) -> Result<&'a str> {
    let value = file.get(key).ok_or(TokenizerError::MissingKey { key })?;
    value.as_str().ok_or_else(|| {
        TokenizerError::InvalidType {
            key,
            reason: format!("expected string, got {:?}", value.value_type()),
        }
        .into()
    })
}

fn required_string_array(file: &GgufFile, key: &'static str) -> Result<Vec<String>> {
    let value = file.get(key).ok_or(TokenizerError::MissingKey { key })?;
    string_array(value, key)
}

fn string_array(value: &MetadataValue, key: &'static str) -> Result<Vec<String>> {
    let array = value
        .as_array()
        .ok_or_else(|| TokenizerError::InvalidType {
            key,
            reason: format!("expected array, got {:?}", value.value_type()),
        })?;
    let mut out = Vec::with_capacity(array.values.len());
    for (i, element) in array.values.iter().enumerate() {
        let s = element
            .as_str()
            .ok_or_else(|| TokenizerError::InvalidType {
                key,
                reason: format!("element {i} is not a string ({:?})", element.value_type()),
            })?;
        out.push(s.to_owned());
    }
    Ok(out)
}

fn optional_f32_array(
    file: &GgufFile,
    key: &'static str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(value) = file.get(key) else {
        return Ok(None);
    };
    let array = value
        .as_array()
        .ok_or_else(|| TokenizerError::InvalidType {
            key,
            reason: format!("expected array, got {:?}", value.value_type()),
        })?;
    if array.values.len() != expected_len {
        return Err(TokenizerError::LengthMismatch {
            key,
            expected: expected_len,
            got: array.values.len(),
        }
        .into());
    }
    let mut out = Vec::with_capacity(array.values.len());
    for (i, element) in array.values.iter().enumerate() {
        let v = element
            .as_f32()
            .ok_or_else(|| TokenizerError::InvalidType {
                key,
                reason: format!("element {i} is not f32 ({:?})", element.value_type()),
            })?;
        out.push(v);
    }
    Ok(Some(out))
}

fn optional_i32_array(
    file: &GgufFile,
    key: &'static str,
    expected_len: usize,
) -> Result<Option<Vec<i32>>> {
    let Some(value) = file.get(key) else {
        return Ok(None);
    };
    let array = value
        .as_array()
        .ok_or_else(|| TokenizerError::InvalidType {
            key,
            reason: format!("expected array, got {:?}", value.value_type()),
        })?;
    if array.values.len() != expected_len {
        return Err(TokenizerError::LengthMismatch {
            key,
            expected: expected_len,
            got: array.values.len(),
        }
        .into());
    }
    let mut out = Vec::with_capacity(array.values.len());
    for (i, element) in array.values.iter().enumerate() {
        let v = element
            .as_i32()
            .ok_or_else(|| TokenizerError::InvalidType {
                key,
                reason: format!("element {i} is not i32 ({:?})", element.value_type()),
            })?;
        out.push(v);
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::gguf::test_support::GgufBuilder;

    #[test]
    fn from_gguf_loads_specials_and_round_trips() {
        let bytes = GgufBuilder::new()
            .architecture("llama")
            .meta_string(keys::MODEL, "llama")
            .meta_array_string(keys::TOKENS, &["<bos>", "<eos>", "▁Hello", "▁world", "!"])
            .meta_array_i32(keys::TOKEN_TYPE, &[3, 3, 1, 1, 1])
            .meta_u32(keys::BOS_TOKEN_ID, 0)
            .meta_u32(keys::EOS_TOKEN_ID, 1)
            .build();

        let file = GgufFile::from_bytes(&bytes).unwrap();
        let tok = Tokenizer::from_gguf(&file).unwrap();

        assert_eq!(tok.model(), TokenizerModel::Llama);
        assert_eq!(tok.special().bos, Some(0));
        assert_eq!(tok.special().eos, Some(1));
        assert_eq!(tok.vocab().len(), 5);

        let ids = tok
            .encode(
                "Hello world!",
                EncodeOptions {
                    add_bos: true,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(ids, vec![0, 2, 3, 4]);
        assert_eq!(tok.decode(&ids).unwrap(), " Hello world!");
    }

    #[test]
    fn greedy_round_trip_hello_world() {
        let vocab = Vocabulary::new(
            vec![
                "<bos>".into(),
                "<eos>".into(),
                "▁Hello".into(),
                "▁world".into(),
                "!".into(),
            ],
            None,
            Some(vec![
                TokenType::Control,
                TokenType::Control,
                TokenType::Normal,
                TokenType::Normal,
                TokenType::Normal,
            ]),
        )
        .unwrap();

        let tok = Tokenizer::from_parts(
            TokenizerModel::Llama,
            vocab,
            SpecialTokens {
                bos: Some(0),
                eos: Some(1),
                ..SpecialTokens::default()
            },
            Vec::new(),
        );

        let ids = tok
            .encode(
                "Hello world!",
                EncodeOptions {
                    add_bos: true,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(ids, vec![0, 2, 3, 4]);
        assert_eq!(tok.decode(&ids).unwrap(), " Hello world!");
    }

    #[test]
    fn bpe_merges_characters() {
        let vocab = Vocabulary::new(
            vec![
                "t".into(),
                "h".into(),
                "th".into(),
                "e".into(),
                "the".into(),
            ],
            None,
            None,
        )
        .unwrap();
        let merges = vec![
            MergeRule {
                left: "t".into(),
                right: "h".into(),
            },
            MergeRule {
                left: "th".into(),
                right: "e".into(),
            },
        ];
        let tok = Tokenizer::from_parts(
            TokenizerModel::Gpt2,
            vocab,
            SpecialTokens::default(),
            merges,
        );

        let ids = tok
            .encode(
                "the",
                EncodeOptions {
                    add_bos: false,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(ids, vec![4]);
        assert_eq!(tok.decode(&ids).unwrap(), "the");
    }

    #[test]
    fn missing_tokens_key_errors() {
        let bytes = GgufBuilder::new().meta_string(keys::MODEL, "llama").build();
        let file = GgufFile::from_bytes(&bytes).unwrap();
        let err = Tokenizer::from_gguf(&file).unwrap_err();
        assert!(matches!(
            err,
            crate::PhalanxError::Tokenizer(TokenizerError::MissingKey { key: keys::TOKENS })
        ));
    }

    #[test]
    fn greedy_fallback_encodes_all_utf8_bytes() {
        let vocab = Vocabulary::new(
            [
                "▁", "<0xF0>", "<0x9F>", "<0x92>", "<0xA1>", "<0xC3>", "<0xA9>", "<0xE6>",
                "<0xBC>", "<0xA2>",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            None,
            None,
        )
        .unwrap();
        let tok = Tokenizer::from_parts(
            TokenizerModel::Llama,
            vocab,
            SpecialTokens::default(),
            vec![],
        );
        let ids = tok
            .encode(
                "💡",
                EncodeOptions {
                    add_bos: false,
                    add_eos: false,
                },
            )
            .unwrap();
        assert_eq!(ids, [1, 2, 3, 4]);
        assert_eq!(tok.decode(&ids).unwrap(), "💡");
        for text in ["é", "漢", "💡", " é", " 漢", " 💡", "é漢💡"] {
            let ids = tok
                .encode(
                    text,
                    EncodeOptions {
                        add_bos: false,
                        add_eos: false,
                    },
                )
                .unwrap();
            assert_eq!(tok.decode(&ids).unwrap(), text);
        }
        assert!(tok.decode(&[1]).is_err());
    }

    #[test]
    fn odyssey_gguf_bytes_and_normalization() {
        let tokens: Vec<String> = (0..=u8::MAX)
            .map(|b| super::super::encode::byte_to_char(b).to_string())
            .chain(["Ġa".to_owned()])
            .collect();
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let bytes = GgufBuilder::new()
            .meta_string(keys::MODEL, "gpt2")
            .meta_string("odyssey.spec.version", "1.0.0")
            .meta_string("odyssey.tokenizer.byte_encoding", "gpt2")
            .meta_array_string(keys::TOKENS, &refs)
            .meta_array_string(keys::MERGES, &["Ġ a"])
            .build();
        let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(&bytes).unwrap()).unwrap();
        let opts = EncodeOptions {
            add_bos: false,
            add_eos: false,
        };
        let ids = tok.encode("  Ａ  a\n\n\n💡 ", opts).unwrap();
        assert_eq!(ids, [65, 256, 10, 10, 240, 159, 146, 161]);
        assert_eq!(tok.decode(&ids).unwrap(), "A a\n\n💡");
        let raw = tok.encode_with_normalization(" é ", opts, false).unwrap();
        assert_eq!(tok.decode(&raw).unwrap(), " é ");
    }

    #[test]
    fn odyssey_gguf_encodes_inline_specials_longest_first() {
        let tokens: Vec<String> = ["<user>", "<user>long", "<unk>"]
            .into_iter()
            .map(str::to_owned)
            .chain((0..=u8::MAX).map(|b| super::super::encode::byte_to_char(b).to_string()))
            .collect();
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let mut types = vec![3, 3, 2];
        types.extend(vec![1; 256]);
        let bytes = GgufBuilder::new()
            .meta_string(keys::MODEL, "gpt2")
            .meta_string("odyssey.tokenizer.byte_encoding", "gpt2")
            .meta_array_string(keys::TOKENS, &refs)
            .meta_array_i32(keys::TOKEN_TYPE, &types)
            .build();
        let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(&bytes).unwrap()).unwrap();
        let opts = EncodeOptions {
            add_bos: false,
            add_eos: false,
        };
        assert_eq!(
            tok.encode_with_normalization("a<user>long<user>💡", opts, false)
                .unwrap(),
            [100, 1, 0, 243, 162, 149, 164]
        );
    }

    #[test]
    fn rejects_unsupported_odyssey_version() {
        let bytes = GgufBuilder::new()
            .meta_string("odyssey.spec.version", "2.0.0")
            .build();
        let file = GgufFile::from_bytes(&bytes).unwrap();
        assert!(file.validate_odyssey_version().is_err());
    }
}
