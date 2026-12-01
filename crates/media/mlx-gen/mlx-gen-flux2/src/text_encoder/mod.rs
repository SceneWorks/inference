//! FLUX.2's **Qwen3** / **Mistral3** text encoder, backed by the shared [`mlx_llm::CausalLm`]
//! decoder and [`mlx_llm::TapPolicy`] (`TapCombine::ConcatLastDim`, `FinalNormPolicy::None`), plus
//! full KV-cached decode for FLUX.2-dev caption upsampling.
//!
//! Covers both FLUX.2 text encoders: klein's **Qwen3-8B** (`[9, 18, 27]` concat, per-head q/k
//! RMSNorm) and dev's **Mistral3-24B** (`[10, 20, 30]` concat, no q/k norm, optional generation
//! head for caption upsampling).

pub mod encoder;
pub mod generate;

pub use encoder::{Qwen3TextEncoder, Qwen3TextEncoderConfig};
pub use generate::UpsampleSampling;
pub(crate) use mlx_gen::weights::join;

use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use crate::config::Flux2Quant;

pub(crate) fn lin(w: &Weights, key: &str, quant: Option<Flux2Quant>) -> Result<AdaptableLinear> {
    if let Some(native) =
        mlx_gen::quant::native_lin(w, key.strip_suffix(".weight").unwrap_or(key), false)?
    {
        return Ok(native);
    }
    if let Some(q) = quant {
        let base = key.strip_suffix(".weight").unwrap_or(key);
        if let Some(scales) = w.get(&format!("{base}.scales")) {
            return Ok(AdaptableLinear::from_quantized_parts(
                w.require(key)?.clone(),
                scales.clone(),
                w.require(&format!("{base}.biases"))?.clone(),
                None,
                q.group_size,
                q.bits,
            ));
        }
    }
    Ok(AdaptableLinear::dense(w.require(key)?.clone(), None))
}
