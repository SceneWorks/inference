//! Real-weight loading from a converted Ideogram 4 MLX snapshot (produced by
//! `tools/convert_ideogram4_to_mlx.py`):
//! ```text
//!   <root>/text_encoder/model.safetensors   (Qwen3-VL, `language_model.*` + unused `visual.*`)
//!   <root>/transformer/model.safetensors    (E3)
//!   <root>/unconditional_transformer/...     (E3)
//!   <root>/vae/model.safetensors             (E4)
//! ```
//! The converted `text_encoder` keys map directly onto the encoder under the `"language_model"`
//! prefix — no remap. The `visual.*` vision-tower tensors are present but unused for T2I.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gen_core_family::ideogram_4_6::artifacts::{
    bind_bf16_file, bind_runtime_pack, AffineComponent, AffineTier, RuntimeAffinePack,
    AFFINE_PACK_COMPONENT, LICENSE_FILE,
};
use gen_core_family::ideogram_4_6::MODEL_ID;
use mlx_gen::codecs::kl2d::{AutoencoderKl2d, Kl2dComputeDtype, Kl2dConfig};
use mlx_gen::gen_core::safetensors_shards::{
    resolve_indexed_safetensors_shards, snapshot_shard_roots, ResolvedShardPath,
};
use mlx_gen::gen_core::weight_plan::{
    execute_weight_lifecycle_for_selected_paths, CompiledWeightPlan, NoopLifecycleHooks,
    WeightPlan, WeightPlanBackend,
};
use mlx_gen::gen_core::{control, PinnedWeightsFile};
use mlx_gen::tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, LoadSpec, Precision, Quant, Result, WeightsSource};

use mlx_gen_flux2::Flux2Vae;

use crate::config::{Ideogram4DitConfig, Ideogram4TextEncoderConfig};
use crate::text_encoder::Ideogram4TextEncoder;
use crate::transformer::Ideogram4Transformer;

fn prepare_text_weights(mut w: Weights) -> Result<Weights> {
    let packed: std::collections::HashSet<String> = w
        .keys()
        .filter_map(|key| key.strip_suffix(".scales").map(str::to_owned))
        .collect();
    w.cast_matching(mlx_rs::Dtype::Bfloat16, |key| {
        key.starts_with("language_model.")
            && key.ends_with(".weight")
            && !key.contains("norm")
            && !packed.contains(key.strip_suffix(".weight").unwrap_or(key))
    })?;
    w.cast_matching(mlx_rs::Dtype::Float32, |key| {
        key.starts_with("language_model.") && key.ends_with("norm.weight")
    })?;
    Ok(w)
}

/// The exact component files for one native Dev load. Packed text and DiT may come from a
/// derivative snapshot. The tokenizer and VAE always come from the canonical source.
pub(crate) struct DevSnapshot {
    root: PathBuf,
    tokenizer: PathBuf,
    tokenizer_pin: Option<PinnedWeightsFile>,
    agreement_pin: Option<PinnedWeightsFile>,
    pub text: ComponentSource,
    pub transformer: ComponentSource,
    pub vae: ComponentSource,
}

impl DevSnapshot {
    #[cfg(test)]
    pub(crate) fn resolve(root: &Path) -> Result<Self> {
        let roots = snapshot_shard_roots(root)?;
        let snapshot = &roots[0];
        let text = AffineComponent::TextEncoder;
        let transformer = AffineComponent::Transformer;
        Self::with_sources(
            &roots,
            ComponentSource::dev(snapshot, text.id(), text.stem(), &roots)?,
            ComponentSource::dev(snapshot, transformer.id(), transformer.stem(), &roots)?,
            ComponentSource::dev(snapshot, "vae", "diffusion_pytorch_model", &roots)?,
        )
    }

    fn with_sources(
        roots: &[PathBuf],
        text: ComponentSource,
        transformer: ComponentSource,
        vae: ComponentSource,
    ) -> Result<Self> {
        let snapshot = &roots[0];
        let tokenizer_dir = component_dir(snapshot, "tokenizer")?;
        Ok(Self {
            root: snapshot.clone(),
            tokenizer: authorized_file(&tokenizer_dir.join("tokenizer.json"), roots)?,
            tokenizer_pin: None,
            agreement_pin: None,
            text,
            transformer,
            vae,
        })
    }

    pub(crate) fn from_spec(spec: &LoadSpec) -> Result<Self> {
        let WeightsSource::Dir(root) = &spec.weights else {
            return Err(Error::Msg(format!(
                "{MODEL_ID} requires a canonical BF16 snapshot directory"
            )));
        };
        if spec.precision != Precision::Bf16 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID} requires BF16 compute precision"
            )));
        }
        let Some(quant) = spec.quantize else {
            control::reject_unknown_components(spec, &[], MODEL_ID)?;
            let roots = snapshot_shard_roots(root)?;
            let snapshot = &roots[0];
            let text = AffineComponent::TextEncoder;
            let transformer = AffineComponent::Transformer;
            let index = bind_bf16_file(
                spec,
                root,
                "transformer/diffusion_pytorch_model.safetensors.index.json",
            )?;
            let mut snapshot = Self::with_sources(
                &roots,
                ComponentSource::single_dev(
                    component_dir(snapshot, text.id())?,
                    text.stem(),
                    &roots,
                )?,
                index.read_unchanged(|_| {
                    ComponentSource::dev(snapshot, transformer.id(), transformer.stem(), &roots)
                })?,
                ComponentSource::single_dev(
                    component_dir(snapshot, "vae")?,
                    "diffusion_pytorch_model",
                    &roots,
                )?,
            )?;
            snapshot
                .text
                .bind_dense(spec, root, &["text_encoder/config.json"])?;
            snapshot.transformer.bind_dense(
                spec,
                root,
                &[
                    "transformer/config.json",
                    "transformer/diffusion_pytorch_model.safetensors.index.json",
                ],
            )?;
            snapshot.vae.bind_dense(spec, root, &["vae/config.json"])?;
            snapshot.bind_companion(spec, root)?;
            if !snapshot.is_dense_bf16() {
                return Err(Error::Msg(format!(
                    "{MODEL_ID} BF16 requires the dense BF16 transformer and text encoder"
                )));
            }
            return Ok(snapshot);
        };
        let tier = AffineTier::from_quant(quant).ok_or_else(|| {
            Error::Unsupported(format!(
                "{MODEL_ID}: {} is unavailable on MLX. Select BF16 or a native Q4/Q8 pack.",
                quant.key()
            ))
        })?;
        let text = AffineComponent::TextEncoder;
        let transformer = AffineComponent::Transformer;
        control::reject_unknown_components(
            spec,
            &[text.id(), transformer.id(), AFFINE_PACK_COMPONENT],
            MODEL_ID,
        )?;
        let source_dir = |component: AffineComponent| -> Result<&Path> {
            let WeightsSource::Dir(path) =
                control::require_component(spec, component.id(), MODEL_ID, tier.label())?
            else {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: {} needs a component directory",
                    component.id()
                )));
            };
            Ok(path)
        };
        let dit_dir = source_dir(transformer)?;
        let text_dir = source_dir(text)?;
        let pack = bind_runtime_pack(spec, dit_dir, text_dir, tier)?;
        let roots = snapshot_shard_roots(root)?;
        let mut snapshot = Self::with_sources(
            &roots,
            ComponentSource::affine(&pack, text_dir, quant, &pack.text_encoder_shards)?,
            ComponentSource::affine(&pack, dit_dir, quant, &pack.transformer_shards)?,
            ComponentSource::single_dev(
                component_dir(&roots[0], "vae")?,
                "diffusion_pytorch_model",
                &roots,
            )?,
        )?;
        snapshot.vae.bind_dense(spec, root, &["vae/config.json"])?;
        snapshot.bind_companion(spec, root)?;
        Ok(snapshot)
    }

    fn bind_companion(&mut self, spec: &LoadSpec, root: &Path) -> Result<()> {
        self.agreement_pin = Some(bind_bf16_file(spec, root, LICENSE_FILE)?);
        self.tokenizer_pin = Some(bind_bf16_file(spec, root, "tokenizer/tokenizer.json")?);
        Ok(())
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// The exact base files authorized by the loader, in their declared lexical locations.
    pub(crate) fn admission_files(&self) -> Result<Vec<PathBuf>> {
        self.verify_components()?;
        let mut paths = self
            .tokenizer_pin
            .iter()
            .chain(&self.agreement_pin)
            .chain(self.text.pins())
            .chain(self.transformer.pins())
            .chain(self.vae.pins())
            .map(|pin| pin.loader_path().to_path_buf())
            .collect::<Vec<_>>();
        paths.sort_unstable();
        paths.dedup();
        Ok(paths)
    }

    /// Magic Prompt adapts the original BF16 Qwen model. Text conditioning may use an
    /// explicitly installed affine pack from another component root.
    pub(crate) fn magic_prompt_text(&self, spec: &LoadSpec) -> Result<ComponentSource> {
        let roots = snapshot_shard_roots(&self.root)?;
        if roots[0] != self.root {
            return Err(Error::Msg(
                "Ideogram 4.6 snapshot changed after resolution".into(),
            ));
        }
        let mut source = ComponentSource::single_dev(
            component_dir(&self.root, "text_encoder")?,
            "model",
            &roots,
        )?;
        source.bind_dense(spec, self.root(), &["text_encoder/config.json"])?;
        Ok(source)
    }

    pub(crate) fn load_tokenizer(&self) -> Result<TextTokenizer> {
        if let Some(pin) = &self.tokenizer_pin {
            return pin.read_unchanged(load_tokenizer_file);
        }
        if std::fs::canonicalize(&self.tokenizer)? != self.tokenizer {
            return Err(Error::Msg(
                "Ideogram 4.6 tokenizer changed after snapshot resolution".into(),
            ));
        }
        load_tokenizer_file(&self.tokenizer)
    }

    pub(crate) fn verify_components(&self) -> Result<()> {
        self.text.verify()?;
        self.transformer.verify()?;
        self.vae.verify()?;
        if let Some(pin) = &self.tokenizer_pin {
            pin.verify_unchanged()?;
        }
        if let Some(pin) = &self.agreement_pin {
            pin.verify_unchanged()?;
        }
        Ok(())
    }

    pub(crate) fn footprint(&self) -> Result<mlx_gen::PerComponentBytes> {
        Ok(mlx_gen::PerComponentBytes {
            text_encoder: self.text.file_bytes()?,
            dit: self.transformer.file_bytes()?,
            vae: self.vae.file_bytes()?,
        })
    }

    /// Bind the dense memory calibration identity only to selected BF16 assets.
    pub(crate) fn is_dense_bf16(&self) -> bool {
        self.text.has_only_bf16_tensors() && self.transformer.has_only_bf16_tensors()
    }
}

#[derive(Clone)]
pub(crate) enum ComponentSource {
    Legacy(WeightsSource),
    Dev {
        dir: PathBuf,
        shards: Arc<[ResolvedShardPath]>,
        affine: Option<Arc<AffineSource>>,
        dense: Option<Arc<DenseSource>>,
    },
}

#[derive(Clone)]
pub(crate) struct AffineSource {
    tier: Quant,
    config: serde_json::Value,
    pins: Arc<[PinnedWeightsFile]>,
}

#[derive(Clone)]
pub(crate) struct DenseSource {
    config: serde_json::Value,
    pins: Arc<[PinnedWeightsFile]>,
}

fn read_pinned_config(pin: &PinnedWeightsFile) -> Result<serde_json::Value> {
    Ok(pin.read_unchanged(|path| {
        let bytes = std::fs::read(path)?;
        serde_json::from_slice(&bytes)
            .map_err(|error| mlx_gen::gen_core::Error::Msg(error.to_string()))
    })?)
}

impl ComponentSource {
    fn dev(snapshot: &Path, component: &str, stem: &str, roots: &[PathBuf]) -> Result<Self> {
        let dir = component_dir(snapshot, component)?;
        let index_name = format!("{stem}.safetensors.index.json");
        match resolve_indexed_safetensors_shards(&dir, &index_name, roots)? {
            Some(shards) => Ok(Self::Dev {
                dir,
                shards: shards.into(),
                affine: None,
                dense: None,
            }),
            None => Self::single_dev(dir, stem, roots),
        }
    }

    fn single_dev(dir: PathBuf, stem: &str, roots: &[PathBuf]) -> Result<Self> {
        let loader_path = dir.join(format!("{stem}.safetensors"));
        let canonical_path = authorized_file(&loader_path, roots)?;
        Ok(Self::Dev {
            dir,
            shards: Arc::from([ResolvedShardPath {
                loader_path,
                canonical_path,
            }]),
            affine: None,
            dense: None,
        })
    }

    fn affine(
        pack: &RuntimeAffinePack,
        path: &Path,
        quant: Quant,
        shards: &[ResolvedShardPath],
    ) -> Result<Self> {
        let path = std::path::absolute(path)?;
        let dir = std::fs::canonicalize(&path)?;
        let config = pack.pins.get(&path.join("config.json")).ok_or_else(|| {
            Error::Msg(format!("{MODEL_ID}: selected component config has no seal"))
        })?;
        let pins = pack.pins.values().cloned().collect::<Vec<_>>();
        Ok(Self::Dev {
            dir,
            shards: shards.into(),
            affine: Some(Arc::new(AffineSource {
                tier: quant,
                config: read_pinned_config(config)?,
                pins: pins.into(),
            })),
            dense: None,
        })
    }

    fn bind_dense(&mut self, spec: &LoadSpec, root: &Path, metadata: &[&str]) -> Result<()> {
        let Self::Dev {
            dir, shards, dense, ..
        } = self
        else {
            unreachable!("only Dev components bind")
        };
        let canonical_root = std::fs::canonicalize(root)?;
        let mut pins = Vec::new();
        for relative in metadata {
            pins.push(bind_bf16_file(spec, root, relative)?);
        }
        let config = read_pinned_config(&pins[0])?;
        for file in shards.iter() {
            let base = file
                .loader_path
                .strip_prefix(&canonical_root)
                .map_err(|_| {
                    Error::Msg(format!(
                        "{MODEL_ID}: component {} escapes its snapshot",
                        dir.display()
                    ))
                })?;
            let relative = base.to_string_lossy().replace('\\', "/");
            let pin = bind_bf16_file(spec, root, &relative)?;
            if pin.canonical_target_path() != file.canonical_path {
                return Err(Error::Msg(format!(
                    "{MODEL_ID}: selected shard moved while sealing"
                )));
            }
            pins.push(pin);
        }
        *dense = Some(Arc::new(DenseSource {
            config,
            pins: pins.into(),
        }));
        Ok(())
    }

    fn config(&self) -> Option<&serde_json::Value> {
        match self {
            Self::Dev {
                affine: Some(source),
                ..
            } => Some(&source.config),
            Self::Dev {
                dense: Some(source),
                ..
            } => Some(&source.config),
            _ => None,
        }
    }

    fn pins(&self) -> &[PinnedWeightsFile] {
        match self {
            Self::Dev {
                affine: Some(source),
                ..
            } => &source.pins,
            Self::Dev {
                dense: Some(source),
                ..
            } => &source.pins,
            _ => &[],
        }
    }

    fn verify(&self) -> Result<()> {
        if let Self::Dev { dir, shards, .. } = self {
            checked_loader_paths(dir, shards)?;
            for pin in self.pins() {
                pin.verify_unchanged()?;
            }
        }
        Ok(())
    }

    fn is_dev(&self) -> bool {
        matches!(self, Self::Dev { .. })
    }

    pub(crate) fn open(&self) -> Result<Weights> {
        self.open_cancelable(&mlx_gen::CancelFlag::new())
    }

    pub(crate) fn open_cancelable(&self, cancel: &mlx_gen::CancelFlag) -> Result<Weights> {
        match self {
            Self::Legacy(WeightsSource::Dir(dir)) => Weights::from_dir_cancelable(dir, cancel),
            Self::Legacy(WeightsSource::File(file)) => Weights::from_file_cancelable(file, cancel),
            Self::Dev { dir, shards, .. } => {
                self.verify()?;
                let paths = checked_loader_paths(dir, shards)?;
                let weights = Weights::from_paths_cancelable(&paths, dir, cancel);
                self.verify()?;
                weights
            }
        }
    }

    pub(crate) fn file_bytes(&self) -> Result<u64> {
        let Self::Dev { shards, .. } = self else {
            return Err(Error::Msg(
                "Ideogram 4.6 snapshot resolution requires Dev weights".into(),
            ));
        };
        self.verify()?;
        shards.iter().try_fold(0u64, |bytes, shard| {
            Ok(bytes.saturating_add(std::fs::metadata(&shard.canonical_path)?.len()))
        })
    }

    fn has_only_bf16_tensors(&self) -> bool {
        let Self::Dev { dir, shards, .. } = self else {
            return false;
        };
        if checked_loader_paths(dir, shards).is_err() {
            return false;
        }
        use mlx_gen::gen_core::weightsmeta::{safetensors_path_tensor_headers, Dtype};
        shards.iter().all(|shard| {
            safetensors_path_tensor_headers(&shard.canonical_path).is_ok_and(|tensors| {
                !tensors.is_empty() && tensors.iter().all(|tensor| tensor.dtype == Dtype::BF16)
            })
        })
    }
}

fn component_dir(snapshot: &Path, component: &str) -> Result<PathBuf> {
    let path = snapshot.join(component);
    let dir = std::fs::canonicalize(&path)?;
    if !dir.starts_with(snapshot) || !dir.is_dir() {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 component {} must stay inside its snapshot directory",
            path.display(),
        )));
    }
    Ok(dir)
}

fn authorized_file(path: &Path, roots: &[PathBuf]) -> Result<PathBuf> {
    let canonical = std::fs::canonicalize(path)?;
    if !roots.iter().any(|root| canonical.starts_with(root)) || !canonical.is_file() {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 input {} is outside the authorized snapshot files",
            path.display(),
        )));
    }
    Ok(canonical)
}

fn checked_loader_paths(dir: &Path, shards: &[ResolvedShardPath]) -> Result<Vec<PathBuf>> {
    if std::fs::canonicalize(dir)? != dir {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 component {} changed after snapshot resolution",
            dir.display(),
        )));
    }
    // MLX opens the extension-bearing path for a Hugging Face blob. Check that
    // it still leads to the file originally selected before every reopen.
    shards
        .iter()
        .map(|shard| {
            if std::fs::canonicalize(&shard.loader_path)? != shard.canonical_path {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 shard {} changed after snapshot resolution",
                    shard.loader_path.display(),
                )));
            }
            Ok(shard.loader_path.clone())
        })
        .collect()
}

/// Qwen3-VL pad token id (`<|endoftext|>`). Ideogram's `_tokenize` never pads — the pipeline
/// left-pads the packed sequence itself — so this only satisfies the shared config.
const PAD_TOKEN_ID: i32 = 151643;

/// Load the Qwen3-VL text encoder from the converted `text_encoder` component.
pub fn load_text_encoder(root: &Path) -> Result<Ideogram4TextEncoder> {
    load_text_encoder_component(&ComponentSource::Legacy(WeightsSource::Dir(
        root.join("text_encoder"),
    )))
}

pub(crate) fn load_text_encoder_component(
    source: &ComponentSource,
) -> Result<Ideogram4TextEncoder> {
    load_text_encoder_cancelable(source, &mlx_gen::CancelFlag::new())
}

pub(crate) fn load_text_encoder_cancelable(
    source: &ComponentSource,
    cancel: &mlx_gen::CancelFlag,
) -> Result<Ideogram4TextEncoder> {
    let ideogram_46 = source.is_dev();
    let plan = crate::weight_plan::ideogram_text_encoder_plan_for(ideogram_46);
    load_component(source, &plan, "text_encoder", cancel, |w| {
        let precision = if ideogram_46 {
            mlx_llm::core_llm::ComputePrecision::BF16
        } else {
            mlx_llm::core_llm::ComputePrecision::F32
        };
        let w = if ideogram_46 {
            w
        } else {
            prepare_text_weights(w)?
        };
        let encoder = Ideogram4TextEncoder::from_weights_with_precision(
            &w,
            "language_model",
            &Ideogram4TextEncoderConfig::qwen3_vl_8b(),
            precision,
        )?;
        // Materialize the tape before the first Metal forward; cold reads can hit its watchdog.
        w.materialize_accessed_cancelable(cancel)?;
        Ok(encoder)
    })
}

/// Load the conditional DiT (`transformer` component). Keys are top-level (empty prefix).
pub fn load_transformer(root: &Path) -> Result<Ideogram4Transformer> {
    load_transformer_with(root, false)
}

/// Load the conditional DiT (`transformer` component), optionally deferring `layers.{i}` to
/// window-by-window block streaming through [`mlx_gen::block_stack::MlxBlockStack`] (OPT-10).
pub(crate) fn load_transformer_with(root: &Path, streamed: bool) -> Result<Ideogram4Transformer> {
    let source = ComponentSource::Legacy(WeightsSource::Dir(root.join("transformer")));
    load_dit_component(
        &source,
        "transformer",
        streamed,
        &mlx_gen::CancelFlag::new(),
    )
}

/// Load the unconditional DiT (`unconditional_transformer` component) — the asymmetric-CFG
/// negative branch. Same architecture, separately trained weights.
pub fn load_unconditional_transformer(root: &Path) -> Result<Ideogram4Transformer> {
    load_unconditional_transformer_with(root, false)
}

/// Load the unconditional DiT (`unconditional_transformer` component), optionally deferring
/// `layers.{i}` to window-by-window block streaming (OPT-10).
pub(crate) fn load_unconditional_transformer_with(
    root: &Path,
    streamed: bool,
) -> Result<Ideogram4Transformer> {
    let source =
        ComponentSource::Legacy(WeightsSource::Dir(root.join("unconditional_transformer")));
    load_dit_component(
        &source,
        "unconditional_transformer",
        streamed,
        &mlx_gen::CancelFlag::new(),
    )
}

pub(crate) fn load_46_transformer(
    source: &ComponentSource,
    streamed: bool,
) -> Result<Ideogram4Transformer> {
    load_46_transformer_cancelable(source, streamed, &mlx_gen::CancelFlag::new())
}

pub(crate) fn load_46_transformer_cancelable(
    source: &ComponentSource,
    streamed: bool,
    cancel: &mlx_gen::CancelFlag,
) -> Result<Ideogram4Transformer> {
    load_dit_component(source, "transformer", streamed, cancel)
}

fn load_dit_component(
    source: &ComponentSource,
    component_id: &str,
    streamed: bool,
    cancel: &mlx_gen::CancelFlag,
) -> Result<Ideogram4Transformer> {
    let ideogram_46 = source.is_dev();
    let plan = crate::weight_plan::ideogram_transformer_plan_for(component_id, ideogram_46);
    load_component(source, &plan, component_id, cancel, |w| {
        let dit = Ideogram4Transformer::from_layout(
            &w,
            streamed.then(|| source.clone()),
            "",
            &Ideogram4DitConfig::v4(),
            ideogram_46,
        )?;
        // Deferred mode accesses only the small trunk; its DiT layer windows stay lazy.
        w.materialize_accessed_cancelable(cancel)?;
        Ok(dit)
    })
}

/// Load the VAE (`vae` component) as a `Flux2Vae` — Ideogram's `AutoencoderKLFlux2` weights map
/// directly onto the FLUX.2 VAE (same architecture; `encoder.*`/`decoder.*`/`quant_conv`/`bn.*`,
/// conv weights transposed `[O,I,H,W]→[O,H,W,I]` at construction).
pub fn load_vae(root: &Path) -> Result<Flux2Vae> {
    let source = ComponentSource::Legacy(WeightsSource::Dir(root.join("vae")));
    load_vae_with(&source, &mlx_gen::CancelFlag::new(), Flux2Vae::from_weights)
}

pub(crate) fn load_46_vae(source: &ComponentSource) -> Result<AutoencoderKl2d> {
    load_46_vae_cancelable(source, &mlx_gen::CancelFlag::new())
}

pub(crate) fn load_46_vae_cancelable(
    source: &ComponentSource,
    cancel: &mlx_gen::CancelFlag,
) -> Result<AutoencoderKl2d> {
    load_vae_with(source, cancel, |weights| {
        // Official Dev checkpoints store Flux2's BatchNorm buffers, while the reference
        // release uses explicit patch-major shift/scale constants outside the VAE.
        let mut config = Kl2dConfig::flux2(true, [128, 256, 512, 512]);
        config.compute_dtype = Kl2dComputeDtype::WeightDtypeOutputF32;
        config.batch_norm_stats = false;
        config.normalization = None;
        config.latent_space = None;
        AutoencoderKl2d::from_weights(weights, config)
    })
}

fn load_vae_with<V>(
    source: &ComponentSource,
    cancel: &mlx_gen::CancelFlag,
    build: impl FnOnce(&Weights) -> Result<V>,
) -> Result<V> {
    let plan = crate::weight_plan::ideogram_vae_plan();
    load_component(source, &plan, "vae", cancel, |w| {
        let vae = build(&w)?;
        w.materialize_accessed_cancelable(cancel)?;
        Ok(vae)
    })
}

/// Run the same lifecycle for converted 4.0 directories and exact 4.6 component file sets.
fn load_component<T>(
    component: &ComponentSource,
    plan: &WeightPlan,
    component_id: &str,
    cancel: &mlx_gen::CancelFlag,
    bind: impl FnOnce(Weights) -> Result<T>,
) -> Result<T> {
    cancel.check_or(|| Error::Canceled)?;
    let mut hooks = NoopLifecycleHooks;
    let bind = |_: &CompiledWeightPlan, weights| bind(weights);
    match component {
        ComponentSource::Dev {
            dir,
            shards,
            affine,
            ..
        } => {
            component.verify()?;
            let paths = checked_loader_paths(dir, shards)?;
            execute_weight_lifecycle_for_selected_paths(
                WeightPlanBackend::Mlx,
                plan,
                component_id,
                dir,
                &paths,
                component.config(),
                affine.as_ref().map(|source| source.tier),
                None,
                cancel,
                &mut hooks,
                |_| component.open_cancelable(cancel),
                |_, weights| Ok(weights),
                |_, weights| Ok(weights),
                |_, weights| Ok(weights),
                bind,
                |_, model| Ok(model),
                |model, _| Ok(model),
            )
        }
        ComponentSource::Legacy(source) => mlx_gen::weight_plan::execute_mlx_weight_lifecycle(
            plan,
            component_id,
            source,
            None,
            None,
            cancel,
            &mut hooks,
            |_| component.open_cancelable(cancel),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            |_, weights| Ok(weights),
            bind,
            |_, model| Ok(model),
            |model, _| Ok(model),
        ),
    }
}

/// Load the Qwen3-VL tokenizer with Ideogram 4's tokenization policy. The reference `_tokenize`
/// wraps the prompt in a single user turn (`apply_chat_template(..., add_generation_prompt=True)`,
/// which collapses to [`ChatTemplate::QwenInstruct`]) and encodes with `add_special_tokens=False`
/// and no padding — the pipeline packs/left-pads the sequence later. `max_length` is unused by the
/// `encode_chat_ids` path (no truncation); the 2048 guard lives in
/// [`crate::pipeline::Ideogram4Pipeline::tokenize`].
pub fn load_tokenizer(root: &Path) -> Result<TextTokenizer> {
    load_tokenizer_file(&root.join("tokenizer/tokenizer.json"))
}

fn load_tokenizer_file(path: &Path) -> Result<TextTokenizer> {
    TextTokenizer::from_file(
        path,
        TokenizerConfig {
            max_length: 2048,
            pad_token_id: PAD_TOKEN_ID,
            chat_template: ChatTemplate::QwenInstruct,
            pad_to_max_length: false,
        },
    )
    .map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_inventory_retains_selected_base_and_pack_files() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().canonicalize().unwrap();
        let companion = root.join("companion");
        let pack = root.join("pack");
        let pin = |root: &Path, name: &str| {
            let path = root.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"fixture").unwrap();
            PinnedWeightsFile::pin(&path).unwrap()
        };
        let tokenizer = pin(&companion, "tokenizer/tokenizer.json");
        let agreement = pin(&companion, LICENSE_FILE);
        let mut pack_pins = ["Notice", LICENSE_FILE, "ideogram-affine-pack.json"]
            .map(|name| pin(&pack, name))
            .to_vec();
        let mut component = |name: &str| {
            for file in ["config.json", "weights.safetensors.index.json"] {
                pack_pins.push(pin(&pack, &format!("q4/{name}/{file}")));
            }
            let member = pin(&pack, &format!("q4/{name}/weights.safetensors"));
            pack_pins.push(member.clone());
            member
        };
        let text = component("text_encoder");
        let dit = component("transformer");
        let affine = Arc::new(AffineSource {
            tier: Quant::Q4,
            config: serde_json::Value::Null,
            pins: pack_pins.clone().into(),
        });
        let source = |member: &PinnedWeightsFile, affine, dense| ComponentSource::Dev {
            dir: member.loader_path().parent().unwrap().to_path_buf(),
            shards: Arc::from([ResolvedShardPath {
                loader_path: member.loader_path().to_path_buf(),
                canonical_path: member.canonical_target_path().to_path_buf(),
            }]),
            affine,
            dense,
        };
        let vae = pin(&companion, "vae/diffusion_pytorch_model.safetensors");
        let vae_config = pin(&companion, "vae/config.json");
        let snapshot = DevSnapshot {
            root: companion.clone(),
            tokenizer: tokenizer.loader_path().to_path_buf(),
            tokenizer_pin: Some(tokenizer.clone()),
            agreement_pin: Some(agreement.clone()),
            text: source(&text, Some(affine.clone()), None),
            transformer: source(&dit, Some(affine), None),
            vae: source(
                &vae,
                None,
                Some(Arc::new(DenseSource {
                    config: serde_json::Value::Null,
                    pins: Arc::from([vae.clone(), vae_config.clone()]),
                })),
            ),
        };
        // An unrelated late-bound Magic input is not part of the render inventory.
        pin(&companion, "magic_prompt_lora/tokenizer.json");
        let mut expected = pack_pins
            .iter()
            .chain([&tokenizer, &agreement, &vae, &vae_config])
            .map(|pin| pin.loader_path().to_path_buf())
            .collect::<Vec<_>>();
        expected.sort_unstable();
        let paths = snapshot.admission_files().unwrap();
        assert_eq!(paths, expected);
        let mut spec = LoadSpec::new(WeightsSource::Dir(companion))
            .with_component(AFFINE_PACK_COMPONENT, WeightsSource::Dir(pack));
        spec.prepare_with_file_pins(
            paths
                .iter()
                .map(|path| PinnedWeightsFile::pin(path).unwrap()),
        )
        .unwrap();
        std::fs::write(vae_config.loader_path(), b"replaced").unwrap();
        assert!(snapshot.admission_files().is_err());
    }

    #[test]
    fn dev_affine_requires_explicit_matching_components() {
        let snapshot = tempfile::tempdir().unwrap();
        let source = WeightsSource::Dir(snapshot.path().into());
        let absent = LoadSpec::new(source.clone()).with_quant(Quant::Q4);
        // The DiT is resolved before the text encoder (it anchors the runtime pack root), and
        // each affine component must be staged explicitly.
        let error = DevSnapshot::from_spec(&absent).err().unwrap().to_string();
        assert!(error.contains("component 'transformer'"), "{error}");
        let dit_only = absent.clone().with_component(
            "transformer",
            WeightsSource::Dir(snapshot.path().join("transformer")),
        );
        let error = DevSnapshot::from_spec(&dit_only).err().unwrap().to_string();
        assert!(error.contains("component 'text_encoder'"), "{error}");

        let non_affine = LoadSpec::new(source.clone()).with_quant(Quant::Fp8Rowwise);
        let error = DevSnapshot::from_spec(&non_affine)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("unavailable on MLX"), "{error}");

        let text = snapshot.path().join("text_encoder");
        std::fs::create_dir(&text).unwrap();
        std::fs::write(
            text.join("config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let wrong = absent.with_component("text_encoder", WeightsSource::Dir(text.clone()));
        let error = DevSnapshot::from_spec(&wrong).err().unwrap().to_string();
        assert!(error.contains("transformer"), "{error}");
        let error = DevSnapshot::from_spec(
            &LoadSpec::new(source).with_component("text_encoder", WeightsSource::Dir(text.clone())),
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            error.contains("does not recognize the component"),
            "{error}"
        );

        std::os::unix::fs::symlink("/outside-snapshot", text.join("quantize_config.json")).unwrap();
        let error = DevSnapshot::from_spec(&wrong).err().unwrap().to_string();
        assert!(error.contains("transformer"), "{error}");
    }

    #[test]
    fn dev_index_loads_only_declared_shards() {
        let snapshot = tempfile::tempdir().unwrap();
        let dir = snapshot.path().join("transformer");
        std::fs::create_dir(&dir).unwrap();
        for (name, value) in [("first", 11u16), ("second", 22u16)] {
            let header =
                format!(r#"{{"{name}":{{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}}}"#);
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend_from_slice(&value.to_le_bytes());
            std::fs::write(dir.join(format!("{name}.safetensors")), file).unwrap();
        }
        std::fs::write(dir.join("unrelated.safetensors"), b"unrelated").unwrap();
        let index = dir.join("diffusion_pytorch_model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"first":"first.safetensors","second":"second.safetensors"}}"#,
        )
        .unwrap();
        let roots = snapshot_shard_roots(snapshot.path()).unwrap();
        let selected =
            ComponentSource::dev(&roots[0], "transformer", "diffusion_pytorch_model", &roots)
                .unwrap();

        // Reopened block windows keep the original selection even if the index changes.
        std::fs::write(
            &index,
            r#"{"weight_map":{"first":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(
            ComponentSource::dev(&roots[0], "transformer", "diffusion_pytorch_model", &roots)
                .is_err()
        );
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let weights = selected.open().unwrap();
            assert_eq!(weights.keys().count(), 2);
            for key in ["first", "second"] {
                assert_eq!(
                    weights.require(key).unwrap().dtype(),
                    mlx_rs::Dtype::Bfloat16
                );
            }
        });
        let first = dir.join("first.safetensors");
        std::fs::remove_file(&first).unwrap();
        std::os::unix::fs::symlink(dir.join("unrelated.safetensors"), &first).unwrap();
        assert!(
            selected.open().is_err(),
            "reopening must reject a retargeted weight"
        );
    }

    #[test]
    fn dev_snapshot_rejects_escaping_components_and_tokenizer_and_accepts_its_hf_blobs() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let repo = temp.path().join("models--ideogram-ai--fixture");
        let snapshot = repo.join("snapshots/revision");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for (component, filename) in [
            ("tokenizer", "tokenizer.json"),
            ("text_encoder", "model.safetensors"),
            ("transformer", "diffusion_pytorch_model.safetensors"),
            ("vae", "diffusion_pytorch_model.safetensors"),
        ] {
            let dir = snapshot.join(component);
            let blob = blobs.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&blob, b"x").unwrap();
            symlink(blob, dir.join(filename)).unwrap();
        }
        std::fs::write(snapshot.join("vae/unrelated.safetensors"), b"unrelated").unwrap();
        let resolved = DevSnapshot::resolve(&snapshot).unwrap();
        let footprint = resolved.footprint().unwrap();
        assert_eq!(
            (footprint.text_encoder, footprint.dit, footprint.vae),
            (1, 1, 1)
        );

        let tokenizer = snapshot.join("tokenizer/tokenizer.json");
        let outside = temp.path().join("outside");
        std::fs::write(&outside, b"untrusted").unwrap();
        std::fs::remove_file(&tokenizer).unwrap();
        symlink(&outside, &tokenizer).unwrap();
        assert!(DevSnapshot::resolve(&snapshot).is_err());
        std::fs::remove_file(&tokenizer).unwrap();
        symlink(blobs.join("tokenizer"), &tokenizer).unwrap();

        let transformer = snapshot.join("transformer");
        let relocated = temp.path().join("relocated");
        std::fs::rename(&transformer, &relocated).unwrap();
        symlink(&relocated, &transformer).unwrap();
        assert!(DevSnapshot::resolve(&snapshot).is_err());
        // A previously selected component is also forbidden after its directory is retargeted.
        assert!(resolved.transformer.open().is_err());
    }
}
