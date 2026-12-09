//! Ideogram 4 adapter (LoRA) consumption. The model-specific piece is the key→module map (the
//! `AdaptableHost for Ideogram4Transformer` + the per-block attention / feed-forward / modulation
//! hosts in `transformer/`, the Rust analog of the fork's LoRA mapping); per-file LoRA/LoKr
//! dispatch, prefix detection (`diffusion_model.` / `transformer.` / bare), stacking, and the
//! strict no-silent-drop policy are the shared core seam (sc-2534), exactly as FLUX.2 (sc-2646),
//! Qwen (sc-2528), and Z-Image (sc-2602) use it.
//!
//! The first consumer is the **ostris TurboTime** few-step LoRA (issue #488): a single rank-128
//! adapter over the per-layer `attention.qkv`/`o`, `feed_forward.w{1,2,3}`, and `adaln_modulation`
//! modules, applied at scale 1.0 onto the conditional DiT to drive the CFG-free single-DiT turbo
//! path. LoRA targets the **transformer only** (the Qwen3-VL text encoder and the FLUX.2 VAE are
//! not adapter targets).

use mlx_gen::adapters::loader::{apply_adapters_strict, ApplyReport};
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::Result;

/// Apply every adapter in `specs` onto an Ideogram 4 transformer `host` (stacked, mixed LoRA/LoKr),
/// via the core [`apply_adapters_strict`] — errors, never silently drops, on an unmatched target.
/// The core `Adapter::residual` runs in the natural dtype (f32 — Ideogram's DiT activations are
/// f32), so this is dtype-invariant for the crate. Used both for the model-defining TurboTime LoRA
/// (turbo load) and any user Ideogram LoRA.
pub fn apply_ideogram_adapters(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    apply_adapters_strict(host, specs, "ideogram_4")
}

use gen_core_family::ideogram_4_6::adapters as dev;
use mlx_gen::gen_core::{self, weightsmeta::SafetensorsTensorHeader};
use mlx_gen::safetensors_stream::SafetensorsStreamReader;
use mlx_gen::Error;
use mlx_rs::{Array, Dtype};

struct Source {
    #[cfg(feature = "model-inference-proof")]
    path: std::path::PathBuf,
    reader: std::sync::Mutex<SafetensorsStreamReader>,
    projections: Vec<dev::Projection>,
    strength: f32,
}
pub(crate) struct DevAdapters(Vec<Source>);

/// Read the metadata and factor bytes through the same open handle. An ordinary CLI
/// adapter path has no independent base assignment, so it must carry its own exact stamp.
pub(crate) fn dev_adapters(specs: &[AdapterSpec]) -> Result<DevAdapters> {
    let mut factors = Vec::new();
    for spec in specs {
        if !spec.scale.is_finite()
            || spec.kind != gen_core::AdapterKind::Lora
            || spec.pass_scales.is_some()
            || spec.moe_expert.is_some()
        {
            return Err(Error::Unsupported(
                "Ideogram Dev requires a finite, plain transformer LoRA strength".into(),
            ));
        }
        let mut reader = SafetensorsStreamReader::open(&spec.path)?;
        let metadata = reader.metadata_map().clone();
        let headers: Vec<_> = reader
            .iter()
            .map(|(_, info)| SafetensorsTensorHeader {
                name: info.name.clone(),
                dtype: info.dtype,
                shape: info.shape.clone(),
                data_bytes: info.data_bytes,
            })
            .collect();
        let projections = dev::inspect(&metadata, &headers, None, |name| {
            Ok(reader
                .read_array(name)?
                .as_dtype(Dtype::Float32)
                .map_err(|e| gen_core::Error::Msg(e.to_string()))?
                .item::<f32>())
        })?;
        factors.push(Source {
            #[cfg(feature = "model-inference-proof")]
            path: spec.path.clone(),
            reader: std::sync::Mutex::new(reader),
            projections,
            strength: spec.scale,
        });
    }
    Ok(DevAdapters(factors))
}
impl DevAdapters {
    pub(crate) fn install(&self, host: &mut impl AdaptableHost) -> Result<()> {
        for source in &self.0 {
            let mut reader = source
                .reader
                .lock()
                .map_err(|_| Error::Msg("Dev adapter file lock poisoned".into()))?;
            for p in &source.projections {
                let mut read = |factor: &str| -> Result<Array> {
                    let plain = format!("{}.{factor}.weight", p.target.path);
                    let prefixed = format!("transformer.{plain}");
                    let key = if reader.contains(&prefixed) {
                        &prefixed
                    } else {
                        &plain
                    };
                    Ok(reader.read_array(key)?.as_dtype(Dtype::Float32)?.t())
                };
                let parts: Vec<_> = p.target.path.split('.').collect();
                let slot = host.adaptable_mut(&parts).ok_or_else(|| {
                    Error::Msg(format!("missing Dev LoRA target {}", p.target.path))
                })?;
                let scale = source.strength * p.scale;
                if !scale.is_finite() {
                    return Err(Error::Msg("nonfinite Dev adapter scale".into()));
                }
                slot.push_peft_lora_fp32(read("lora_A")?, read("lora_B")?, scale);
            }
            #[cfg(feature = "model-inference-proof")]
            gen_core::model_input_proof::record_reader_paths(
                "mlx-gen-ideogram::DevAdapters::install",
                gen_core::model_input_proof::InputRole::ArtifactInput,
                std::slice::from_ref(&source.path),
            );
        }
        Ok(())
    }
}
