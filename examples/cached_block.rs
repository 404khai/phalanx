//! Run a tiny synthetic transformer block with and without a KV cache.

use phalanx::{Attention, LayerKvCache, Result, RmsNorm, Shape, SwiGlu, Tensor, TransformerBlock};

fn main() -> Result<()> {
    let identity = || Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], Shape::new([2, 2])?);
    let block = TransformerBlock::from_parts(
        RmsNorm::ones(2, 1e-5)?,
        Attention::from_tensors(identity()?, identity()?, identity()?, identity()?, 1, 1, 2)?,
        RmsNorm::ones(2, 1e-5)?,
        SwiGlu::from_tensors(identity()?, identity()?, identity()?)?,
    )?;
    let prompt = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], Shape::new([1, 2, 2])?)?;
    let full = block.forward(&prompt, None, 0)?;
    let mut cache = LayerKvCache::new(1, 1, 2, 2)?;
    let first = Tensor::from_vec(vec![1.0, 2.0], Shape::new([1, 1, 2])?)?;
    let second = Tensor::from_vec(vec![3.0, 4.0], Shape::new([1, 1, 2])?)?;
    let first_output = block.forward_cached(&first, None, &mut cache)?;
    let second_output = block.forward_cached(&second, None, &mut cache)?;
    let cached: Vec<_> = first_output
        .as_slice()
        .iter()
        .chain(second_output.as_slice())
        .copied()
        .collect();
    assert!(
        full.as_slice()
            .iter()
            .zip(&cached)
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
    println!("Full and cached block outputs agree: {cached:?}");
    Ok(())
}
