//! End-to-end decoder tests using a synthetic GGUF.

use phalanx::{
    Attention, KvCache, LlamaModel, RmsNorm, Shape, SwiGlu, Tensor, TransformerBlock, WeightSet,
};
use std::{fs, path::PathBuf, process::Command};

fn string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}
fn u32le(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}
fn align(out: &mut Vec<u8>) {
    out.resize(out.len().next_multiple_of(32), 0);
}

fn fixture(tied: bool, malformed_head: bool) -> WeightSet {
    WeightSet::from_bytes(fixture_bytes(tied, malformed_head)).unwrap()
}

fn fixture_bytes(tied: bool, malformed_head: bool) -> Vec<u8> {
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let values = |n: usize, seed: usize| {
        (0..n)
            .map(|i| (f32::from(u8::try_from((i * 7 + seed * 3) % 19).unwrap()) - 9.0) * 0.025)
            .collect()
    };
    tensors.push(("token_embd.weight".into(), vec![4, 5], values(20, 1)));
    tensors.push((
        "output_norm.weight".into(),
        vec![4],
        vec![1.0, 0.9, 1.1, 1.2],
    ));
    if !tied {
        let vocab = if malformed_head { 6 } else { 5 };
        tensors.push((
            "output.weight".into(),
            vec![4, vocab],
            values(4 * usize::try_from(vocab).unwrap(), 9),
        ));
    }
    for layer in 0..2 {
        for (name, dims) in [
            ("attn_norm.weight", vec![4]),
            ("ffn_norm.weight", vec![4]),
            ("attn_q.weight", vec![4, 4]),
            ("attn_k.weight", vec![4, 2]),
            ("attn_v.weight", vec![4, 2]),
            ("attn_output.weight", vec![4, 4]),
            ("ffn_gate.weight", vec![4, 6]),
            ("ffn_up.weight", vec![4, 6]),
            ("ffn_down.weight", vec![6, 4]),
        ] {
            let n = usize::try_from(dims.iter().product::<u64>()).unwrap();
            let data = if dims.len() == 1 {
                vec![1.0; n]
            } else {
                values(n, layer + n)
            };
            tensors.push((format!("blk.{layer}.{name}"), dims, data));
        }
    }
    let metadata = [
        ("llama.context_length", 8),
        ("llama.embedding_length", 4),
        ("llama.feed_forward_length", 6),
        ("llama.block_count", 2),
        ("llama.attention.head_count", 2),
        ("llama.attention.head_count_kv", 1),
        ("llama.rope.dimension_count", 2),
        ("llama.vocab_size", 5),
    ];
    let mut header = b"GGUF".to_vec();
    u32le(&mut header, 3);
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&((metadata.len() + 2) as u64).to_le_bytes());
    string(&mut header, "general.architecture");
    u32le(&mut header, 8);
    string(&mut header, "llama");
    for (key, value) in metadata {
        string(&mut header, key);
        u32le(&mut header, 4);
        u32le(&mut header, value);
    }
    string(&mut header, "llama.attention.layer_norm_rms_epsilon");
    u32le(&mut header, 6);
    header.extend_from_slice(&1e-5f32.to_le_bytes());
    let mut payload = Vec::new();
    for (name, dims, data) in tensors {
        align(&mut payload);
        string(&mut header, &name);
        u32le(&mut header, u32::try_from(dims.len()).unwrap());
        for dim in dims {
            header.extend_from_slice(&dim.to_le_bytes());
        }
        u32le(&mut header, 0);
        header.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        for v in data {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }
    align(&mut header);
    header.extend_from_slice(&payload);
    header
}

fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-5, "{x} != {y}");
    }
}

#[test]
fn validate_decoder_binary_emits_full_and_cached_logits() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join(format!("decoder-validator-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let tokens = [0, 1, 2, 4, 3, 2];
    for tied in [true, false] {
        let bytes = fixture_bytes(tied, false);
        fs::write(dir.join("model.gguf"), &bytes).unwrap();
        let model = LlamaModel::from_weights(&WeightSet::from_bytes(bytes).unwrap()).unwrap();
        for cached in [false, true] {
            let manifest = serde_json::json!({
                "model": "model.gguf",
                "tokens": tokens,
                "batch": 2,
                "seq": 3,
                "cached": cached
            });
            fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            let output_path = dir.join("logits.bin");
            if output_path.exists() {
                fs::remove_file(&output_path).unwrap();
            }
            let status = Command::new(env!("CARGO_BIN_EXE_validate_decoder"))
                .arg(&dir)
                .status()
                .unwrap();
            assert!(status.success());
            let bytes = fs::read(output_path).unwrap();
            assert_eq!(bytes.len(), 2 * 3 * 5 * 4);
            let actual: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let expected = if cached {
                let mut cache = KvCache::from_config(model.config(), 2).unwrap();
                model.forward_cached(&tokens, 2, 3, &mut cache).unwrap()
            } else {
                model.forward(&tokens, 2, 3).unwrap()
            };
            close(&actual, expected.as_slice());
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn full_prefill_and_incremental_cache_match_for_tied_and_untied_heads() {
    for tied in [true, false] {
        let model = LlamaModel::from_weights(&fixture(tied, false)).unwrap();
        let tokens = [0, 1, 2, 3, 4, 3, 2, 1];
        let full = model.forward(&tokens, 2, 4).unwrap();
        assert_eq!(full.shape().as_slice(), &[2, 4, 5]);
        let mut cache = KvCache::from_config(model.config(), 2).unwrap();
        let prefill = model
            .forward_cached(&[0, 1, 4, 3], 2, 2, &mut cache)
            .unwrap();
        for b in 0..2 {
            close(
                &prefill.as_slice()[b * 10..b * 10 + 10],
                &full.as_slice()[b * 20..b * 20 + 10],
            );
        }
        for t in 2..4 {
            let step = model
                .forward_cached(&[tokens[t], tokens[4 + t]], 2, 1, &mut cache)
                .unwrap();
            for b in 0..2 {
                close(
                    &step.as_slice()[b * 5..b * 5 + 5],
                    &full.as_slice()[b * 20 + t * 5..b * 20 + t * 5 + 5],
                );
            }
        }
        assert_eq!(cache.seq_len(), 4);
        assert!(model.forward_cached(&[99, 1], 2, 1, &mut cache).is_err());
        assert_eq!(cache.seq_len(), 4);
    }
}

#[test]
fn rejects_bad_output_head_and_inconsistent_cache() {
    assert!(LlamaModel::from_weights(&fixture(false, true)).is_err());
    let model = LlamaModel::from_weights(&fixture(true, false)).unwrap();
    let mut cache = KvCache::from_config(model.config(), 1).unwrap();
    let k = phalanx::Tensor::zeros([1, 1, 1, 2]).unwrap();
    cache.append(1, &k, &k).unwrap();
    assert!(model.forward_cached(&[1], 1, 1, &mut cache).is_err());
    assert_eq!(cache.layer(0).unwrap().seq_len(), 0);
    assert_eq!(cache.layer(1).unwrap().seq_len(), 1);
    let mut oversized = KvCache::new(2, 1, 1, 9, 2).unwrap();
    model.forward_cached(&[0; 8], 1, 8, &mut oversized).unwrap();
    assert!(model.forward_cached(&[0], 1, 1, &mut oversized).is_err());
    assert_eq!(oversized.layer(0).unwrap().seq_len(), 8);
    assert_eq!(oversized.layer(1).unwrap().seq_len(), 8);
}

#[test]
fn block_matches_explicit_pre_norm_residual_formula() {
    let identity =
        || Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], Shape::new([2, 2]).unwrap()).unwrap();
    let block = TransformerBlock::from_parts(
        RmsNorm::ones(2, 1e-5).unwrap(),
        Attention::from_tensors(identity(), identity(), identity(), identity(), 1, 1, 2).unwrap(),
        RmsNorm::ones(2, 1e-5).unwrap(),
        SwiGlu::from_tensors(identity(), identity(), identity()).unwrap(),
    )
    .unwrap();
    let input = Tensor::from_vec(vec![1.0, 2.0], Shape::new([1, 1, 2]).unwrap()).unwrap();
    let scale = (2.5_f32 + 1e-5).sqrt();
    let hidden = [1.0 + 1.0 / scale, 2.0 + 2.0 / scale];
    let scale2 = (hidden[0] * hidden[0] * 0.5 + hidden[1] * hidden[1] * 0.5 + 1e-5).sqrt();
    let expected: Vec<f32> = hidden
        .iter()
        .map(|x| {
            let v = x / scale2;
            x + v * v / (1.0 + (-v).exp())
        })
        .collect();
    close(
        block.forward(&input, None, 0).unwrap().as_slice(),
        &expected,
    );
}
