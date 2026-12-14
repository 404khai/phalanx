//! Command-line GGUF inspection and generation.

use anyhow::Result;
use clap::{Parser, Subcommand};
use phalanx::{
    GenerationConfig, GenerationSession, GgufFile, LlamaModel, Sampler, SamplerConfig, Tokenizer,
    WeightSet,
};
use std::{
    collections::BTreeMap,
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a GGUF header and tensor directory without loading weights.
    Inspect { model: PathBuf },
    /// Generate text from a GGUF model.
    Generate {
        model: PathBuf,
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long, default_value_t = 1.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 1.0)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        stop: Vec<String>,
        #[arg(long)]
        stop_token: Vec<u32>,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(io::stderr)
        .init();
    match Cli::parse().command {
        Command::Inspect { model } => inspect(&GgufFile::from_path(model)?),
        Command::Generate {
            model,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seed,
            stop,
            stop_token,
        } => {
            let sampler = Sampler::new(SamplerConfig {
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                seed,
            })?;
            let weights = WeightSet::open_mmap(model)?;
            let tokenizer = Tokenizer::from_gguf(weights.gguf())?;
            let model = LlamaModel::from_weights(&weights)?;
            let config = GenerationConfig {
                max_new_tokens: max_tokens,
                stop_tokens: stop_token,
                stop_strings: stop,
            };
            let prefill_start = Instant::now();
            let mut session = GenerationSession::new(&model, &tokenizer, sampler, &prompt, config)?;
            let prefill = prefill_start.elapsed();
            let generation_start = Instant::now();
            let mut tokens = 0usize;
            let mut stdout = io::stdout().lock();
            while let Some(step) = session.next_token()? {
                tokens += 1;
                write!(stdout, "{}", step.text)?;
                stdout.flush()?;
            }
            let elapsed = generation_start.elapsed();
            let seconds = elapsed.as_secs_f64();
            #[allow(clippy::cast_precision_loss)]
            let rate = if seconds > 0.0 {
                tokens as f64 / seconds
            } else {
                0.0
            };
            eprintln!(
                "Prefill: {:.3}s; generation: {:.3}s; {tokens} tokens, {rate:.2} tok/s",
                prefill.as_secs_f64(),
                seconds
            );
        }
    }
    Ok(())
}

fn inspect(file: &GgufFile) {
    println!(
        "GGUF v{}: {} tensors, {} metadata entries",
        file.header.version, file.header.tensor_count, file.header.metadata_kv_count
    );
    let architecture = file.architecture().unwrap_or("unknown");
    println!("Architecture: {architecture}");
    if let Some(name) = file.name() {
        println!("Name: {name}");
    }
    for suffix in [
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "block_count",
        "attention.head_count",
        "attention.head_count_kv",
        "rope.dimension_count",
    ] {
        let key = format!("{architecture}.{suffix}");
        if let Some(value) = file.get(&key).and_then(phalanx::MetadataValue::as_u64) {
            println!("{suffix}: {value}");
        }
    }
    let tokenizer_model = file
        .get("tokenizer.ggml.model")
        .and_then(phalanx::MetadataValue::as_str)
        .unwrap_or("unknown");
    let tokens = file
        .get("tokenizer.ggml.tokens")
        .and_then(phalanx::MetadataValue::as_array)
        .map_or(0, |array| array.values.len());
    let merges = file
        .get("tokenizer.ggml.merges")
        .and_then(phalanx::MetadataValue::as_array)
        .map_or(0, |array| array.values.len());
    println!("Tokenizer: {tokenizer_model}, {tokens} tokens, {merges} merges");
    let mut types = BTreeMap::new();
    for tensor in &file.tensors {
        *types
            .entry(format!("{:?}", tensor.ggml_type))
            .or_insert(0usize) += 1;
    }
    println!("Tensor types: {types:?}");
    println!("Tensors (name | dimensions | type):");
    for tensor in &file.tensors {
        println!(
            "{} | {:?} | {:?}",
            tensor.name, tensor.dimensions, tensor.ggml_type
        );
    }
}
