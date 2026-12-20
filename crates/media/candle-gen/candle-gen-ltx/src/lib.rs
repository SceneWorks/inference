//! # candle-gen-ltx
//!
//! The **LTX-2.3 (distilled 22B)** text-to-video provider for [`candle-gen`](candle_gen) — the candle
//! (Windows/CUDA) sibling of `mlx-gen-ltx`. LTX has **no** `candle-transformers` reference: the
//! `AVTransformer3DModel` video DiT ([`transformer`]), the `CausalVideoAutoencoder` temporal VAE
//! ([`vae`], on a from-scratch [`conv3d`]), the **Gemma-3-12B** text encoder ([`gemma`]) +
//! per-token-RMS aggregation + 8-layer learnable-register connector ([`text_encoder`], [`connector`])
//! are all ported here. The distilled rectified-flow denoise runs through the unified
//! `candle_gen::run_av_curated_sampler` over the fixed `STAGE1_SIGMAS`
//! schedule (epic 7114), so no per-crate scheduler module is needed.
//!
//! **video+audio (sc-3698 / sc-5495):** [`LtxGenerator::generate`] runs Gemma-3-12B → video +
//! audio text projections → connectors → the 48-layer dual-modal `AvDiT` (split
//! 3-D RoPE, per-head gated attention, adaLN-single, bidirectional cross-modal attention) joint
//! denoise → the temporal VAE decoder (frames) **plus** the `AudioDecoder`
//! → `LtxVocoder` → a synchronized 48 kHz stereo `AudioTrack`. Registered under
//! `"ltx_2_3_distilled"`; two-stage distilled denoise (no CFG). Reference I2V, FLF/keyframes,
//! extend/bridge IC-LoRA clips, and masked replace-person controls share the VAE encoder and per-token
//! timestep path. The learned 2-stage latent upsampler runs between half-resolution stage one and
//! full-resolution stage two; prompt-enhance and fp8/on-the-fly quant remain deferred. LTX AudioVideo
//! projection adapters are supported on both dense and packed tiers.
//!
//! **Dtypes:** the DiT, connector, text projection, and Gemma encoder run **bf16** (the checkpoint's
//! native dtype; 22B+12B does not fit f32 on a single 96 GB GPU); the VAE runs **f32**; attention and
//! norms upcast to f32. `backend = "candle"`, `mac_only = false`.
//!
//! **Weights:** `spec.weights` points at an LTX-2.3 snapshot dir (the
//! `ltx-2.3-22b-distilled.safetensors` single-file checkpoint bundling DiT + VAE + projection +
//! connector). The Gemma-3-12B encoder + its `tokenizer.json` live in a separate snapshot, provisioned
//! by the caller through the **`LoadSpec::text_encoder`** slot (or co-located at `<root>/text_encoder`).
//! As of sc-13749 there is no environment side-channel or HF-cache scan — an absent encoder is a
//! load-time, actionable error naming the slot (epic 13657; the candle sibling of sc-13664).
//!
//! **LTX-2.5 (sc-18767):** the `CausalDiffusionVAE` video decoder — five stages of 3-D
//! neighborhood attention + SwiGLU feeding an eight-block single-step diffusion stage — is
//! [`diff_vae`], the candle twin of `mlx_gen_ltx::diff_vae`. It reads the released
//! `vae/ltx-2.5-video-vae-bf16.safetensors` **verbatim** (no conversion: every tensor it wants is
//! already a PyTorch `[out, in]` matrix), implements the neighborhood-attention operator itself
//! rather than taking a NATTEN/CUTLASS dependency, and is asserted against the *same* committed
//! goldens the MLX port uses. The conv decoder ([`vae`]) is untouched and still the selectable
//! decode path for a conv-VAE checkpoint.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
mod advanced_quant;
pub mod audio_vae;
pub mod bundle;
pub mod conditioning;
pub mod config;
pub mod connector;
mod continuity;
pub mod conv3d;
pub mod dev_sampler;
pub mod dfr;
pub mod diff_vae;
pub mod drivers;
pub mod duration_head;
pub mod gemma;
pub mod gemma4_te;
pub mod image_crf;
pub mod memory_strategy;
pub mod memory_strategy_2_5;
pub mod params;
pub mod pipeline;
pub mod quant;
pub mod quant_eval;
#[cfg(feature = "terminal-quant-measurement")]
pub mod quant_measurement;
pub mod residency;
pub mod rope;
pub mod text_encoder;
pub mod tier;
pub mod tokenizer;
pub mod training;
mod training_clip;
pub mod transformer;
pub mod upsampler;
pub mod vae;
pub mod vocoder;
pub mod weight_plan;
mod windows;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
#[cfg(test)]
use candle_gen::gen_core::AdapterKind;
use candle_gen::gen_core::{
    self, AdapterSpec, AudioTrack, Capabilities, Conditioning, ConditioningKind, GenerationOutput,
    GenerationRequest, Generator, Image, LoadSpec, Modality, ModelDescriptor, PerComponentBytes,
    Progress, Quant, StepSupport, WeightsSource,
};
use candle_gen::{run_av_curated_sampler, AvLatents, CandleError, Result as CResult};
use gen_core::ltx_continuity::{LtxCarryGeometry, LtxCarryStage};
#[cfg(test)]
use gen_core_ltx::ltx_checkpoint::LtxBundleBuilder;
use gen_core_ltx::ltx_checkpoint::{LtxBundle, LtxCheckpointLayout, LtxComponent};
use gen_core_ltx::ltx_continuity::{requested_continuity, LtxCarryPlan, LtxCarryPublication};

use audio_vae::AudioDecoder;
use config::{
    compute_audio_frames, AudioVaeConfig, AvConfig, ConnectorConfig, GemmaConfig, VocoderConfig,
    DEFAULT_FPS, DEFAULT_FRAMES, MODEL_ID, NATIVE_STEPS, STAGE1_SIGMAS, STAGE2_SIGMAS,
    TEXT_MAX_LENGTH,
};
use dev_sampler::{ExecutionPlan, TransformerVariant};
use diff_vae::{DiffVaeMode, NaDiffusionDecoder, NaDiffusionDecoderConfig};
use duration_head::DurationHead;
use gemma4_te::Ltx25TextEncoder;
use quant_eval::{Ltx25GpuGeneration, Ltx25QuantAdmission, Ltx25QuantMode};
use residency::LtxBlockStream;
use text_encoder::LtxTextEncoder;
use tokenizer::{ensure_single_leading_bos_u32, gemma_bos_id, Ltx25Tokenizer};
use transformer::{AvDiT, LtxNagText};
use upsampler::LatentUpsampler;
use vae::LtxVideoVae;
/// Provider-facing LTX geometry, derived from the decoder implementation.
pub const VAE_TILING: candle_gen::gen_core::tiling::VaeTiling = LtxVideoVae::VAE_TILING;
use vocoder::LtxVocoder;

const DIT_DTYPE: DType = DType::BF16;
const VAE_DTYPE: DType = DType::F32;

/// The supported DiffVAE execution recipe.  Its selector still chooses untiled versus tiled from
/// the live budget; this is the upstream semantic mode the ordinary provider supplies to it.
const DEFAULT_DIFFVAE_MODE: DiffVaeMode = DiffVaeMode::ChunkedEager;

/// Public provider id for the split-component Gemma-4 LTX-2.5 distilled route.
pub const MODEL_25_ID: &str = "ltx_2_5_distilled";

static STAGED_TEXT_ENCODER_DROPS: AtomicU64 = AtomicU64::new(0);

/// Number of completed staged-residency text-encoder drops performed before `AvDiT` allocation
/// across Candle LTX-2.3 and LTX-2.5 runs (`SW-7441`, `OPT-14`).
pub fn staged_text_encoder_drops() -> u64 {
    STAGED_TEXT_ENCODER_DROPS.load(Ordering::Relaxed)
}

/// Reset the staged text-encoder drop counter prior to a bounded-memory observation.
pub fn reset_staged_text_encoder_drops() {
    STAGED_TEXT_ENCODER_DROPS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod vae_tiling_assignment_tests {
    #[test]
    fn provider_id_resolves_to_the_concrete_decoder_geometry() {
        assert_eq!(
            super::VAE_TILING,
            candle_gen::gen_core::tiling::VaeTiling::LTX
        );
        assert_eq!(super::VAE_TILING, super::LtxVideoVae::VAE_TILING);
        assert_eq!(super::vae_tiling(super::MODEL_ID), Some(super::VAE_TILING));
        assert_eq!(super::vae_tiling("ltx_2_3"), None);
    }
}
/// The request width/height multiple `validate` enforces (= `2×config::SPATIAL_SCALE` = 64): both
/// LTX backends run stage one on the half-resolution VAE grid and stage two on the final grid.
/// Exposed as the pinned-engine stride SceneWorks ties `requiresDimensionsMultipleOf` to.
pub const SIZE_MULTIPLE: u32 = (config::SPATIAL_SCALE * 2) as u32;

#[derive(Clone)]
struct Components {
    te: Arc<TextEncoder>,
    avdit: Arc<AvDiT>,
    vae: Arc<LtxVideoVae>,
    /// The selected alternate decoder.  Its latent input is exactly the conv VAE's DiT-normalized
    /// space, so conditioning and the learned upsamplers remain shared while final decode changes.
    diffusion_decoder: Option<Arc<NaDiffusionDecoder>>,
    duration_head: Option<Arc<DurationHead>>,
    upsampler: Arc<LatentUpsampler>,
    temporal_upsampler: Option<Arc<LatentUpsampler>>,
    /// Audio decode chain — `None` on the packed MLX tier path (sc-9545), which is **video-only**: the
    /// tier's audio-VAE + vocoder ship in a different key layout (channels-last convs, no `decoder.`/
    /// `vocoder.` prefix) that is a separate ingestion slice (follow-up), and the sc-9417 render AC is a
    /// video render. The audio latent stream still runs through the joint AvDiT (cross-modal coupling
    /// keeps the video coherent); only the audio VAE→vocoder decode is skipped.
    audio: Option<AudioChain>,
    tokenizer: Arc<PromptTokenizer>,
}

enum TextEncoder {
    Gemma3(Box<LtxTextEncoder>),
    Gemma4(Box<Ltx25TextEncoder>),
}

impl TextEncoder {
    fn encode_both(&self, input_ids: &Tensor, mask01: &[u32]) -> CResult<(Tensor, Tensor)> {
        match self {
            Self::Gemma3(te) => Ok(__model_proof_output!(
                te.encode_both(input_ids, mask01),
                pair
            )?),
            Self::Gemma4(te) => Ok(te.encode_both(input_ids, mask01)?),
        }
    }
}

enum PromptTokenizer {
    Gemma3(tokenizers::Tokenizer),
    Gemma4(Ltx25Tokenizer),
}

#[derive(Clone)]
struct AudioChain {
    decoder: Arc<AudioDecoder>,
    vocoder: Arc<LtxVocoder>,
    sample_rate: u32,
}

struct EncodedKeyframe {
    latent: Tensor,
    frame_idx: usize,
    strength: f32,
}

struct EncodedClip {
    latent: Tensor,
    /// Output-frame coordinate consumed by the appended-token RoPE path.
    frame_offset: i32,
    strength: f32,
}

struct Pipeline {
    av_cfg: AvConfig,
    gemma_cfg: GemmaConfig,
    conn_cfg: ConnectorConfig,
    audio_conn_cfg: ConnectorConfig,
    audio_vae_cfg: AudioVaeConfig,
    vocoder_cfg: VocoderConfig,
    root: PathBuf,
    device: Device,
    /// Gemma-encoder path from `LoadSpec::text_encoder` (sc-8827); see [`Pipeline::gemma_dir`].
    gemma_override: Option<PathBuf>,
    upsampler_override: Option<PathBuf>,
    /// `Some` makes this the split LTX-2.5 route.  All config is read before weights are materialised.
    split_bundle: Option<LtxBundle>,
    /// Exact transformer identity read from the split safetensors metadata.  Dense LTX-2.3 is
    /// always the historical distilled route; split LTX-2.5 must provide this explicitly.
    transformer_variant: TransformerVariant,
    quant_mode: Ltx25QuantMode,
    use_diffusion_decoder: bool,
    decoded_ic_lora: Option<gen_core::PinnedWeightsFile>,
    /// Denoise transitions the last render guided with NAG, for the execution receipt.
    nag_guided_steps: std::sync::atomic::AtomicU32,
}

fn ltx25_video_component(use_diffusion_decoder: bool) -> LtxComponent {
    if use_diffusion_decoder {
        LtxComponent::DiffusionVideoVae
    } else {
        LtxComponent::ConvVideoVae
    }
}

/// Converted tiers split the causal video encoder from the selected decoder. Raw upstream bundles
/// keep the encoder beside that decoder, so the selected component remains the compatibility
/// fallback. DiffVAE conversions have used both explicit and shared encoder names; neither may be
/// confused with the diffusion decoder itself when a real encoder half is present.
pub(crate) fn ltx25_encoder_path(root: &Path, component: LtxComponent, fallback: &Path) -> PathBuf {
    let candidates: &[&str] = match component {
        LtxComponent::ConvVideoVae => &["vae_encoder.safetensors"],
        LtxComponent::DiffusionVideoVae => &[
            "diffusion_vae_encoder.safetensors",
            "vae_encoder.safetensors",
        ],
        _ => return fallback.to_path_buf(),
    };
    candidates
        .iter()
        .map(|name| root.join(name))
        .find(|path| path.is_file())
        .unwrap_or_else(|| fallback.to_path_buf())
}

impl Pipeline {
    /// The NAG negative text of `req` when NAG is active: its video context, encoded by `encode`
    /// (the same Gemma + connector pass as the positive prompt). The dev checkpoint's fixed
    /// CFG + STG guider cannot run NAG; validation refuses it first, and this refuses again so no
    /// path can render it unguided.
    fn encode_nag_text(
        &self,
        req: &GenerationRequest,
        encode: impl FnOnce(&str) -> CResult<Tensor>,
    ) -> CResult<Option<LtxNagText>> {
        self.nag_guided_steps
            .store(0, std::sync::atomic::Ordering::Relaxed);
        let Some(config) = req.active_nag() else {
            return Ok(None);
        };
        if self.transformer_variant.is_dev() {
            return Err(CandleError::Unsupported(LTX_DEV_NAG_REFUSAL.into()));
        }
        Ok(Some(LtxNagText::new(
            encode(&config.negative_prompt)?,
            config.clone(),
        )))
    }

    /// Publish the guided transitions of a finished denoise for the execution receipt.
    fn record_nag_receipt(&self, nag: Option<&LtxNagText>) {
        if let Some(nag) = nag {
            self.nag_guided_steps
                .store(nag.guided_steps(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Denoise transitions the last render guided with NAG.
    fn nag_guided_steps(&self) -> u32 {
        self.nag_guided_steps
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn selected_decode_cap(&self, request: &GenerationRequest) -> CResult<Option<(u32, u32)>> {
        if self.split_bundle.is_some() {
            memory_strategy_2_5::selected_decode_cap(request, self.use_diffusion_decoder)
                .map_err(|error| CandleError::Msg(error.to_string()))
        } else {
            memory_strategy::selected_decode_cap(request)
        }
    }

    fn load(
        root: &Path,
        device: &Device,
        gemma_override: Option<PathBuf>,
        upsampler_override: Option<PathBuf>,
    ) -> Self {
        Self {
            av_cfg: AvConfig::ltx_2_3(),
            gemma_cfg: GemmaConfig::gemma_3_12b(),
            conn_cfg: ConnectorConfig::ltx_2_3(),
            audio_conn_cfg: ConnectorConfig::ltx_2_3_audio(),
            audio_vae_cfg: AudioVaeConfig::ltx_2_3(),
            vocoder_cfg: VocoderConfig::ltx_2_3(),
            root: root.to_path_buf(),
            device: device.clone(),
            gemma_override,
            upsampler_override,
            split_bundle: None,
            transformer_variant: TransformerVariant::Distilled,
            quant_mode: Ltx25QuantMode::Bf16,
            use_diffusion_decoder: false,
            decoded_ic_lora: None,
            nag_guided_steps: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn load_split(
        bundle: LtxBundle,
        device: &Device,
        use_diffusion_decoder: bool,
        quant_mode: Ltx25QuantMode,
        transformer_variant: TransformerVariant,
    ) -> gen_core::Result<Self> {
        // Re-bind the selected precision when materialization begins. This is deliberately not just
        // a load-time descriptor check: replacing a staged component between construction and the
        // lazy request load must refuse rather than render its bf16/q4 numerics under another label.
        quant_mode.validate_bundle_source(&bundle)?;
        let av_cfg = AvConfig::from_bundle(&bundle)?;
        let conn_cfg = ConnectorConfig::from_bundle(&bundle)?;
        let audio_conn_cfg = ConnectorConfig::audio_from_bundle(&bundle)?;
        let audio_vae_cfg = AudioVaeConfig::from_bundle(&bundle)?;
        let vocoder_cfg = VocoderConfig::from_bundle(&bundle)?;
        // Make the selected decoder's declaration a load-path fact, rather than a descriptor claim.
        let selected = if use_diffusion_decoder {
            LtxComponent::DiffusionVideoVae
        } else {
            LtxComponent::ConvVideoVae
        };
        let declaration = config::VideoVaeDeclaration::from_bundle(&bundle, selected)?;
        if declaration.is_diffusion() != use_diffusion_decoder {
            return Err(gen_core::Error::Msg(
                "ltx_2_5: selected video decoder declaration disagrees with its component".into(),
            ));
        }
        Ok(Self {
            av_cfg,
            gemma_cfg: GemmaConfig::gemma_3_12b(),
            conn_cfg,
            audio_conn_cfg,
            audio_vae_cfg,
            vocoder_cfg,
            root: bundle
                .require(LtxComponent::Transformer)?
                .path()
                .parent()
                .unwrap_or(Path::new("."))
                .to_path_buf(),
            device: device.clone(),
            gemma_override: None,
            upsampler_override: None,
            split_bundle: Some(bundle),
            transformer_variant,
            quant_mode,
            use_diffusion_decoder,
            decoded_ic_lora: None,
            nag_guided_steps: std::sync::atomic::AtomicU32::new(0),
        })
    }

    /// The single full **dense bf16** LTX-2.3 checkpoint in `root` — the 22B model bundling DiT + VAE +
    /// audio-VAE + vocoder + projection (not a LoRA / upscaler / fp8 variant). Handles both the base
    /// `Lightricks/LTX-2.3` (`ltx-2.3-22b-distilled*.safetensors`) and full-model fine-tunes whose file
    /// is named differently (e.g. the eros merge's `10Eros_v1_bf16.safetensors`, sc-5495): the snapshot
    /// may carry several `.safetensors` (bf16 + fp8 variants), so prefer `distilled`, then a `bf16`
    /// dense file, then the largest remaining — fp8/mixed are skipped (candle loads the bf16 weights).
    fn ltx_checkpoint(&self) -> CResult<PathBuf> {
        ltx_checkpoint_in(&self.root)
    }

    /// The Gemma-3-12B encoder snapshot dir. A `LoadSpec::text_encoder` path (sc-8827) wins; else the
    /// co-located `<root>/text_encoder` (sc-13749 — no environment / HF-cache scan any more).
    fn gemma_dir(&self) -> CResult<PathBuf> {
        gemma_dir_for(&self.root, self.gemma_override.as_deref())
    }

    fn upsampler_file(&self) -> CResult<PathBuf> {
        if let Some(path) = &self.upsampler_override {
            return canonical_upsampler_file(path);
        }
        canonical_upsampler_file(&self.root)
    }

    fn safetensors_in(dir: &Path) -> CResult<Vec<PathBuf>> {
        // Shared sorted-`.safetensors` resolver (sc-8999 / F-019).
        candle_gen::sorted_safetensors(dir, "ltx")
    }

    fn build_ltx23_avdit(
        &self,
        dit_root: candle_gen::candle_nn::VarBuilder<'static>,
        adapters: &[AdapterSpec],
        execution: memory_strategy_2_5::TransformerExecution,
    ) -> CResult<AvDiT> {
        let mut avdit = if execution.is_streamed() {
            let stream = LtxBlockStream::new(dit_root.clone(), self.av_cfg.clone(), adapters)?;
            AvDiT::new_block_streamed(dit_root, &self.av_cfg, stream)?
        } else {
            AvDiT::new(dit_root, &self.av_cfg)?
        };
        if let Some(pin) = &self.decoded_ic_lora {
            avdit.ic_lora_effect = Some(adapters::install_ic_lora(&mut avdit, adapters, pin)?);
        } else {
            adapters::install_ltx_adapters(&mut avdit, adapters)?;
        }
        if let Some(chunk) = execution.attention_chunk_size {
            avdit.set_attention_budget(chunk as usize);
        }
        if let Some(window) = execution.transformer_window_size {
            avdit.set_transformer_window(window as usize)?;
        }
        Ok(avdit)
    }

    fn sync_device(&self) -> CResult<()> {
        let exec = candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone());
        gen_core::exec_policy::ExecPolicy::synchronize(&exec)
            .map_err(|error| CandleError::Msg(error.to_string()))
    }

    fn load_components(
        &self,
        adapters: &[AdapterSpec],
        with_vae_encoder: bool,
        muted_carry: bool,
        execution: memory_strategy_2_5::TransformerExecution,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<Components> {
        if self.split_bundle.is_some() {
            return self.load_components_split(adapters, with_vae_encoder, execution, cancel);
        }
        // sc-9545: a packed MLX split-tier subdir (`.../q4` or `.../q8`) is ingested through the
        // remapping VarBuilders in `tier` so the sc-9417 packed-detect seam fires on the real tier
        // weights with no dense staging; the single-bundle dense checkpoint keeps the legacy path below.
        if let Some(paths) = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref()) {
            return self.load_components_tier(&paths, adapters, with_vae_encoder, execution);
        }

        let ltx_file = self.ltx_checkpoint()?;
        let gemma_dir = self.gemma_dir()?;
        let gemma_files = Self::safetensors_in(&gemma_dir)?;

        // Two builders over the single LTX file: bf16 (DiT + projection + connector), f32 (VAE).
        let ltx_files = [ltx_file];
        let vb_bf16 = candle_gen::mmap_var_builder(&ltx_files, DIT_DTYPE, &self.device)?;
        let vb_f32 = candle_gen::mmap_var_builder(&ltx_files, VAE_DTYPE, &self.device)?;
        let upsampler_file = self.upsampler_file()?;
        let gemma_vb = candle_gen::mmap_var_builder(&gemma_files, DIT_DTYPE, &self.device)?
            .pp("language_model.model");

        let dit_vb = vb_bf16.pp("model.diffusion_model");
        let avdit = self.build_ltx23_avdit(dit_vb.clone(), adapters, execution)?;
        let te = LtxTextEncoder::new_av(
            gemma_vb,
            vb_bf16.clone(),
            dit_vb,
            &self.gemma_cfg,
            &self.conn_cfg,
            &self.audio_conn_cfg,
        )?;
        let vae = if with_vae_encoder {
            LtxVideoVae::new_with_encoder(
                vb_f32.pp("vae"),
                vb_f32.pp("vae"),
                config::LATENT_CHANNELS,
                4,
            )?
        } else {
            LtxVideoVae::new(vb_f32.pp("vae"), config::LATENT_CHANNELS, 4)?
        };
        // Loaded through the path constructor, so a stamped checkpoint's declared config is
        // cross-checked against the structure the weights imply instead of the rank silently
        // winning.
        let upsampler = LatentUpsampler::from_checkpoint(&upsampler_file, VAE_DTYPE, &self.device)?;
        // The audio VAE decoder + vocoder run f32 (post-sampling quality islands).
        let audio = if muted_carry {
            None
        } else {
            Some(self.load_audio_chain(vb_f32.clone(), vb_f32)?)
        };

        let tok_path = gemma_dir.join("tokenizer.json");
        let tokenizer = candle_gen::gen_core::__model_input_reader!(
            tokenizers::Tokenizer::from_file(&tok_path),
            "candle-gen-ltx::Pipeline::load_components/tokenizer",
            Tokenizer,
            &tok_path,
            |actual_path| tokenizers::Tokenizer::from_file(actual_path)
        )
        .map_err(|e| CandleError::Msg(format!("ltx: load gemma tokenizer: {e}")))?;

        Ok(Components {
            te: Arc::new(TextEncoder::Gemma3(Box::new(te))),
            avdit: Arc::new(avdit),
            vae: Arc::new(vae),
            diffusion_decoder: None,
            duration_head: None,
            upsampler: Arc::new(upsampler),
            temporal_upsampler: None,
            audio,
            tokenizer: Arc::new(PromptTokenizer::Gemma3(tokenizer)),
        })
    }

    /// Materialise the actual split LTX-2.5 component files.  This deliberately shares the 2.3
    /// renderer rather than creating a provider-local sampler: both decoder choices consume the
    /// same DiT-normalized latent and use the same learned spatial upsampler.
    fn load_components_split(
        &self,
        adapters: &[AdapterSpec],
        with_vae_encoder: bool,
        execution: memory_strategy_2_5::TransformerExecution,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<Components> {
        let bundle = self.split_bundle.as_ref().expect("split route has bundle");
        let transformer = bundle
            .require(LtxComponent::Transformer)
            .map_err(|e| CandleError::Msg(e.to_string()))?
            .path();
        let connector = transformer.with_file_name("connector.safetensors");
        // A SceneWorks-converted tier declares the complete split layout in `split_model.json`.
        // Validate it before mmap and use inverse converter bridges for every sanitized component.
        // Upstream/Comfy bundles have no tier manifest and retain their released namespaces.
        let converted_tier = tier::Ltx25Tier::detect(&self.root)?;
        if let Some(tier) = &converted_tier {
            tier.validate()?;
        }
        let diff_vae_quant = converted_tier.as_ref().and_then(tier::Ltx25Tier::quant);
        let video_component = ltx25_video_component(self.use_diffusion_decoder);
        let video = bundle
            .require(video_component)
            .map_err(|e| CandleError::Msg(e.to_string()))?
            .path();
        let audio = bundle
            .require(LtxComponent::AudioVae)
            .map_err(|e| CandleError::Msg(e.to_string()))?
            .path();
        // Converted tiers split the connector/projection out of the transformer and sanitize the
        // transformer's namespace. Raw upstream bundles keep all three surfaces in the transformer
        // file with released names. Keep their builders separate: applying the transformer remap to
        // a connector would incorrectly rewrite its native `to_out.0` / `ff.net.*` keys.
        let (projection_vb, connector_vb, dit_vb) = if converted_tier.is_some() {
            if !connector.is_file() {
                return Err(CandleError::Msg(format!(
                    "ltx_2_5: converted tier is missing connector.safetensors beside {}",
                    transformer.display()
                )));
            }
            let transformer_vb = tier::ltx25_transformer_vb(transformer, DIT_DTYPE, &self.device)?;
            let connector_all = tier::ltx25_connector_vb(&connector, DIT_DTYPE, &self.device)?;
            (
                connector_all.clone(),
                connector_all.pp("model.diffusion_model"),
                transformer_vb.pp("model.diffusion_model"),
            )
        } else {
            let dit_all = candle_gen::mmap_var_builder(
                &[transformer.to_path_buf()],
                DIT_DTYPE,
                &self.device,
            )?;
            let dit_root = dit_all.pp("model.diffusion_model");
            (dit_all, dit_root.clone(), dit_root)
        };
        let advanced_source = if matches!(
            self.quant_mode,
            Ltx25QuantMode::Int8ConvRot | Ltx25QuantMode::Nvfp4
        ) {
            Some(advanced_quant::AdvancedQuantSource::open(
                transformer,
                self.quant_mode,
                &self.device,
            )?)
        } else {
            None
        };
        let mut avdit = if execution.is_streamed() {
            let stream = LtxBlockStream::new_with_advanced(
                dit_vb.clone(),
                self.av_cfg.clone(),
                adapters,
                advanced_source.clone(),
            )?;
            advanced_quant::with_advanced_source(advanced_source, || {
                AvDiT::new_block_streamed(dit_vb.clone(), &self.av_cfg, stream)
            })?
        } else {
            advanced_quant::with_advanced_source(advanced_source, || {
                AvDiT::new(dit_vb.clone(), &self.av_cfg)
            })?
        };
        if self.transformer_variant.is_dev() {
            // Resident blocks own their tensors. The streamed path retains its own builder.
            drop(dit_vb);
            adapters::install_ltx25_dev_adapters(&mut avdit, adapters, cancel)?;
        } else {
            adapters::install_ltx25_adapters(&mut avdit, adapters)?;
        }
        if let Some(chunk) = execution.attention_chunk_size {
            avdit.set_attention_budget(chunk as usize);
        }
        if let Some(window) = execution.transformer_window_size {
            avdit.set_transformer_window(window as usize)?;
        }
        let te = Ltx25TextEncoder::from_bundle_av(
            bundle,
            projection_vb,
            connector_vb,
            &self.av_cfg,
            &self.conn_cfg,
            &self.audio_conn_cfg,
        )?;
        let video_vb =
            candle_gen::mmap_var_builder(&[video.to_path_buf()], VAE_DTYPE, &self.device)?;
        let encoder_path = ltx25_encoder_path(&self.root, video_component, video);
        let converted_diff_vb = if converted_tier.is_some() && self.use_diffusion_decoder {
            Some(tier::ltx25_diff_vae_vb(video, VAE_DTYPE, &self.device)?)
        } else {
            None
        };
        let vae = if converted_tier.is_some() {
            if self.use_diffusion_decoder {
                if with_vae_encoder {
                    let encoder_vb =
                        tier::ltx25_vae_encoder_vb(&encoder_path, VAE_DTYPE, &self.device)?;
                    LtxVideoVae::new_encoder_only(encoder_vb.pp("vae"), config::LATENT_CHANNELS, 4)?
                } else {
                    let stats_vb = converted_diff_vb
                        .as_ref()
                        .expect("converted DiffVAE builders")
                        .1
                        .clone();
                    LtxVideoVae::new_statistics_only(stats_vb, config::LATENT_CHANNELS, 4)?
                }
            } else {
                let decoder_vb =
                    tier::ltx25_vae_decoder_vb(video, VAE_DTYPE, &self.device)?.pp("vae");
                if with_vae_encoder {
                    let encoder_vb =
                        tier::ltx25_vae_encoder_vb(&encoder_path, VAE_DTYPE, &self.device)?
                            .pp("vae");
                    LtxVideoVae::new_with_encoder(
                        decoder_vb,
                        encoder_vb,
                        config::LATENT_CHANNELS,
                        4,
                    )?
                } else {
                    LtxVideoVae::new(decoder_vb, config::LATENT_CHANNELS, 4)?
                }
            }
        } else if self.use_diffusion_decoder {
            if with_vae_encoder {
                let encoder_vb = if encoder_path == video {
                    video_vb.clone()
                } else {
                    candle_gen::mmap_var_builder(&[encoder_path], VAE_DTYPE, &self.device)?
                };
                LtxVideoVae::new_encoder_only(encoder_vb, config::LATENT_CHANNELS, 4)?
            } else {
                LtxVideoVae::new_statistics_only(video_vb.clone(), config::LATENT_CHANNELS, 4)?
            }
        } else if with_vae_encoder {
            let encoder_vb = if encoder_path == video {
                video_vb.clone()
            } else {
                candle_gen::mmap_var_builder(&[encoder_path], VAE_DTYPE, &self.device)?
            };
            LtxVideoVae::new_with_encoder(video_vb.clone(), encoder_vb, config::LATENT_CHANNELS, 4)?
        } else {
            LtxVideoVae::new(video_vb.clone(), config::LATENT_CHANNELS, 4)?
        };
        let upsampler = LatentUpsampler::from_checkpoint(
            bundle
                .require(LtxComponent::SpatialUpsampler)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path(),
            VAE_DTYPE,
            &self.device,
        )?;
        let (audio_vb, vocoder_vb) = if converted_tier.is_some() {
            let vocoder_path = audio.with_file_name("vocoder.safetensors");
            if !vocoder_path.is_file() {
                return Err(CandleError::Msg(format!(
                    "ltx_2_5: converted tier is missing vocoder.safetensors beside {}",
                    audio.display()
                )));
            }
            (
                tier::converted_audio_vae_vb(audio, VAE_DTYPE, &self.device)?,
                tier::converted_vocoder_vb(&vocoder_path, VAE_DTYPE, &self.device)?,
            )
        } else {
            let audio_vb =
                candle_gen::mmap_var_builder(&[audio.to_path_buf()], VAE_DTYPE, &self.device)?;
            (audio_vb.clone(), audio_vb)
        };
        let audio_decoder = AudioDecoder::load(&audio_vb.pp("audio_vae"), &self.audio_vae_cfg)?;
        let vocoder = LtxVocoder::load(vocoder_vb, &self.device, &self.vocoder_cfg)?;
        let diffusion_decoder = if self.use_diffusion_decoder {
            let component = bundle
                .require(LtxComponent::DiffusionVideoVae)
                .map_err(|e| CandleError::Msg(e.to_string()))?;
            let cfg = NaDiffusionDecoderConfig::from_embedded_vae(
                component
                    .config()
                    .map_err(|e| CandleError::Msg(e.to_string()))?,
            )?;
            let (body_vb, stats_vb) = if let Some((body_vb, stats_vb)) = converted_diff_vb {
                (body_vb, stats_vb)
            } else {
                let diff_vb = candle_gen::mmap_var_builder(
                    &[component.path().to_path_buf()],
                    VAE_DTYPE,
                    &self.device,
                )?;
                (diff_vb.pp("decoder"), diff_vb)
            };
            Some(Arc::new(NaDiffusionDecoder::load_quantized(
                body_vb,
                stats_vb,
                &cfg,
                diff_vae_quant,
            )?))
        } else {
            None
        };
        let duration_weights = candle_gen::Weights::from_file(
            bundle
                .require(LtxComponent::DurationHead)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path(),
            &self.device,
            DType::F32,
        )?;
        let duration_head = Some(Arc::new(DurationHead::from_weights(
            &duration_weights,
            &self.device,
        )?));
        let temporal_upsampler = Some(Arc::new(LatentUpsampler::from_checkpoint(
            bundle
                .require(LtxComponent::TemporalUpsampler)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path(),
            VAE_DTYPE,
            &self.device,
        )?));
        let tokenizer = Ltx25Tokenizer::from_packed_te_file(
            bundle
                .require(LtxComponent::TextEncoder)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path(),
        )?;
        Ok(Components {
            te: Arc::new(TextEncoder::Gemma4(Box::new(te))),
            avdit: Arc::new(avdit),
            vae: Arc::new(vae),
            diffusion_decoder,
            duration_head,
            upsampler: Arc::new(upsampler),
            temporal_upsampler,
            audio: Some(AudioChain {
                decoder: Arc::new(audio_decoder),
                vocoder: Arc::new(vocoder),
                sample_rate: self.vocoder_cfg.final_sample_rate() as u32,
            }),
            tokenizer: Arc::new(PromptTokenizer::Gemma4(tokenizer)),
        })
    }

    /// Load the DiT (packed) + connectors/text-projection (dense) + video VAE (dense) + Gemma TE
    /// straight from the split MLX packed tier (sc-9545). The DiT builder applies the crate→tier key
    /// remap so [`crate::quant::qlinear`]'s packed-detect fires on the real `.scales` siblings; the
    /// group_size is read + validated from `quantize_config.json` (AC). **Video-only**: the tier's
    /// audio-VAE + vocoder are a separate ingestion slice (channels-last, differently-prefixed) tracked
    /// as a follow-up — the audio latent stream still flows through the joint AvDiT, only its final
    /// VAE→vocoder decode is skipped.
    fn load_components_tier(
        &self,
        paths: &tier::TierPaths,
        adapters: &[AdapterSpec],
        with_vae_encoder: bool,
        execution: memory_strategy_2_5::TransformerExecution,
    ) -> CResult<Components> {
        // Read + validate the tier's group_size (AC): errors loudly if a tier ever ships a group the
        // packed loaders don't repack at, rather than mis-aligning the MLX→GGML repack.
        let _group = paths.validate_group_size()?;

        let dit_vb = paths.dit_vb(DIT_DTYPE, &self.device)?;
        let conn_vb = paths.connector_vb(DIT_DTYPE, &self.device)?;
        let vae_vb = paths.vae_vb(VAE_DTYPE, &self.device)?;
        // Explicit component sources take precedence even for a split tier;
        // otherwise the canonical co-located tier file is used.
        let upsampler_file = if self.upsampler_override.is_some() {
            self.upsampler_file()?
        } else {
            paths.upsampler_file()?
        };
        let gemma_vb = paths.gemma_vb(DIT_DTYPE, &self.device)?;

        // The DiT loader roots at `model.diffusion_model.` (the remap strips it); the connector loader
        // is handed a `model.diffusion_model.`-prefixed builder too (the remap strips it), and the text
        // projection sits at the connector-file root (also reached through that builder).
        let dit_root = dit_vb.pp("model.diffusion_model");
        let conn_root = conn_vb.pp("model.diffusion_model");
        let avdit = self.build_ltx23_avdit(dit_root, adapters, execution)?;
        let te = LtxTextEncoder::new_av(
            gemma_vb,
            conn_root.clone(),
            conn_root,
            &self.gemma_cfg,
            &self.conn_cfg,
            &self.audio_conn_cfg,
        )?;
        let vae = if with_vae_encoder {
            LtxVideoVae::new_with_encoder(
                vae_vb.pp("vae"),
                paths.vae_encoder_vb(VAE_DTYPE, &self.device)?.pp("vae"),
                config::LATENT_CHANNELS,
                4,
            )?
        } else {
            LtxVideoVae::new(vae_vb.pp("vae"), config::LATENT_CHANNELS, 4)?
        };
        // Path constructor, same reason as the unified route above.
        let upsampler = LatentUpsampler::from_checkpoint(&upsampler_file, VAE_DTYPE, &self.device)?;

        let tok_path = paths.tokenizer_path();
        let tokenizer = candle_gen::gen_core::__model_input_reader!(
            tokenizers::Tokenizer::from_file(&tok_path),
            "candle-gen-ltx::Pipeline::load_components_tier/tokenizer",
            Tokenizer,
            &tok_path,
            |actual_path| tokenizers::Tokenizer::from_file(actual_path)
        )
        .map_err(|e| CandleError::Msg(format!("ltx tier: load gemma tokenizer: {e}")))?;

        Ok(Components {
            te: Arc::new(TextEncoder::Gemma3(Box::new(te))),
            avdit: Arc::new(avdit),
            vae: Arc::new(vae),
            diffusion_decoder: None,
            duration_head: None,
            upsampler: Arc::new(upsampler),
            temporal_upsampler: None,
            audio: None,
            tokenizer: Arc::new(PromptTokenizer::Gemma3(tokenizer)),
        })
    }

    /// Phase 1 (staged residency): load ONLY the Gemma text encoder, tokenizer, and (for split
    /// LTX-2.5) `DurationHead` without allocating `AvDiT` or decoders.
    fn load_phase1_text_encoder(
        &self,
    ) -> CResult<(TextEncoder, PromptTokenizer, Option<DurationHead>)> {
        if let Some(bundle) = &self.split_bundle {
            let transformer = bundle
                .require(LtxComponent::Transformer)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let connector = transformer.with_file_name("connector.safetensors");
            let converted_tier = tier::Ltx25Tier::detect(&self.root)?;
            if let Some(tier) = &converted_tier {
                tier.validate()?;
            }
            let (projection_vb, connector_vb) = if converted_tier.is_some() {
                if !connector.is_file() {
                    return Err(CandleError::Msg(format!(
                        "ltx_2_5: converted tier is missing connector.safetensors beside {}",
                        transformer.display()
                    )));
                }
                let connector_all = tier::ltx25_connector_vb(&connector, DIT_DTYPE, &self.device)?;
                (
                    connector_all.clone(),
                    connector_all.pp("model.diffusion_model"),
                )
            } else {
                let dit_all = candle_gen::mmap_var_builder(
                    &[transformer.to_path_buf()],
                    DIT_DTYPE,
                    &self.device,
                )?;
                let dit_root = dit_all.pp("model.diffusion_model");
                (dit_all, dit_root)
            };
            let te = Ltx25TextEncoder::from_bundle_av(
                bundle,
                projection_vb,
                connector_vb,
                &self.av_cfg,
                &self.conn_cfg,
                &self.audio_conn_cfg,
            )?;
            let duration_weights = candle_gen::Weights::from_file(
                bundle
                    .require(LtxComponent::DurationHead)
                    .map_err(|e| CandleError::Msg(e.to_string()))?
                    .path(),
                &self.device,
                DType::F32,
            )?;
            let duration_head = DurationHead::from_weights(&duration_weights, &self.device)?;
            let tokenizer = Ltx25Tokenizer::from_packed_te_file(
                bundle
                    .require(LtxComponent::TextEncoder)
                    .map_err(|e| CandleError::Msg(e.to_string()))?
                    .path(),
            )?;
            return Ok((
                TextEncoder::Gemma4(Box::new(te)),
                PromptTokenizer::Gemma4(tokenizer),
                Some(duration_head),
            ));
        }

        if let Some(paths) = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref()) {
            let _group = paths.validate_group_size()?;
            let conn_vb = paths.connector_vb(DIT_DTYPE, &self.device)?;
            let gemma_vb = paths.gemma_vb(DIT_DTYPE, &self.device)?;
            let conn_root = conn_vb.pp("model.diffusion_model");
            let te = LtxTextEncoder::new_av(
                gemma_vb,
                conn_root.clone(),
                conn_root,
                &self.gemma_cfg,
                &self.conn_cfg,
                &self.audio_conn_cfg,
            )?;
            let tok_path = paths.tokenizer_path();
            let tokenizer = candle_gen::gen_core::__model_input_reader!(
                tokenizers::Tokenizer::from_file(&tok_path),
                "candle-gen-ltx::Pipeline::load_phase1_text_encoder/tier_tokenizer",
                Tokenizer,
                &tok_path,
                |actual_path| tokenizers::Tokenizer::from_file(actual_path)
            )
            .map_err(|e| CandleError::Msg(format!("ltx tier: load gemma tokenizer: {e}")))?;
            return Ok((
                TextEncoder::Gemma3(Box::new(te)),
                PromptTokenizer::Gemma3(tokenizer),
                None,
            ));
        }

        let ltx_file = self.ltx_checkpoint()?;
        let gemma_dir = self.gemma_dir()?;
        let gemma_files = Self::safetensors_in(&gemma_dir)?;
        let vb_bf16 = candle_gen::mmap_var_builder(&[ltx_file], DIT_DTYPE, &self.device)?;
        let gemma_vb = candle_gen::mmap_var_builder(&gemma_files, DIT_DTYPE, &self.device)?
            .pp("language_model.model");
        let dit_vb = vb_bf16.pp("model.diffusion_model");
        let te = LtxTextEncoder::new_av(
            gemma_vb,
            vb_bf16.clone(),
            dit_vb,
            &self.gemma_cfg,
            &self.conn_cfg,
            &self.audio_conn_cfg,
        )?;
        let tok_path = gemma_dir.join("tokenizer.json");
        let tokenizer = candle_gen::gen_core::__model_input_reader!(
            tokenizers::Tokenizer::from_file(&tok_path),
            "candle-gen-ltx::Pipeline::load_phase1_text_encoder/tokenizer",
            Tokenizer,
            &tok_path,
            |actual_path| tokenizers::Tokenizer::from_file(actual_path)
        )
        .map_err(|e| CandleError::Msg(format!("ltx: load gemma tokenizer: {e}")))?;
        Ok((
            TextEncoder::Gemma3(Box::new(te)),
            PromptTokenizer::Gemma3(tokenizer),
            None,
        ))
    }

    /// Phase 1b (staged residency): load ONLY the causal video VAE encoder when the request carries
    /// image/keyframe/clip conditioning.
    fn load_phase1_vae_encoder(&self) -> CResult<LtxVideoVae> {
        if let Some(bundle) = &self.split_bundle {
            let converted_tier = tier::Ltx25Tier::detect(&self.root)?;
            if let Some(tier) = &converted_tier {
                tier.validate()?;
            }
            let video_component = ltx25_video_component(self.use_diffusion_decoder);
            let video = bundle
                .require(video_component)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let encoder_path = ltx25_encoder_path(&self.root, video_component, video);
            return if converted_tier.is_some() {
                let encoder_vb =
                    tier::ltx25_vae_encoder_vb(&encoder_path, VAE_DTYPE, &self.device)?;
                Ok(LtxVideoVae::new_encoder_only(
                    encoder_vb.pp("vae"),
                    config::LATENT_CHANNELS,
                    4,
                )?)
            } else {
                let encoder_vb =
                    candle_gen::mmap_var_builder(&[encoder_path], VAE_DTYPE, &self.device)?;
                Ok(LtxVideoVae::new_encoder_only(
                    encoder_vb,
                    config::LATENT_CHANNELS,
                    4,
                )?)
            };
        }

        if let Some(paths) = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref()) {
            let encoder_vb = paths.vae_encoder_vb(VAE_DTYPE, &self.device)?.pp("vae");
            return Ok(LtxVideoVae::new_encoder_only(
                encoder_vb,
                config::LATENT_CHANNELS,
                4,
            )?);
        }

        let ltx_file = self.ltx_checkpoint()?;
        let vb_f32 = candle_gen::mmap_var_builder(&[ltx_file], VAE_DTYPE, &self.device)?;
        Ok(LtxVideoVae::new_encoder_only(
            vb_f32.pp("vae"),
            config::LATENT_CHANNELS,
            4,
        )?)
    }

    /// Phase 2 (staged residency): load `AvDiT` (resident or block-streamed), learned upsamplers,
    /// and the tiny per-channel VAE statistics surface (no Gemma TE, no full VAE encoder/decoder).
    fn load_phase2_denoiser(
        &self,
        adapters: &[AdapterSpec],
        execution: memory_strategy_2_5::TransformerExecution,
        cancel: &gen_core::CancelFlag,
    ) -> CResult<(AvDiT, LatentUpsampler, Option<LatentUpsampler>, LtxVideoVae)> {
        if let Some(bundle) = &self.split_bundle {
            let transformer = bundle
                .require(LtxComponent::Transformer)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let converted_tier = tier::Ltx25Tier::detect(&self.root)?;
            if let Some(tier) = &converted_tier {
                tier.validate()?;
            }
            let dit_vb = if converted_tier.is_some() {
                tier::ltx25_transformer_vb(transformer, DIT_DTYPE, &self.device)?
                    .pp("model.diffusion_model")
            } else {
                candle_gen::mmap_var_builder(&[transformer.to_path_buf()], DIT_DTYPE, &self.device)?
                    .pp("model.diffusion_model")
            };
            let advanced_source = if matches!(
                self.quant_mode,
                Ltx25QuantMode::Int8ConvRot | Ltx25QuantMode::Nvfp4
            ) {
                Some(advanced_quant::AdvancedQuantSource::open(
                    transformer,
                    self.quant_mode,
                    &self.device,
                )?)
            } else {
                None
            };
            let mut avdit = if execution.is_streamed() {
                let stream = LtxBlockStream::new_with_advanced(
                    dit_vb.clone(),
                    self.av_cfg.clone(),
                    adapters,
                    advanced_source.clone(),
                )?;
                advanced_quant::with_advanced_source(advanced_source, || {
                    AvDiT::new_block_streamed(dit_vb.clone(), &self.av_cfg, stream)
                })?
            } else {
                advanced_quant::with_advanced_source(advanced_source, || {
                    AvDiT::new(dit_vb.clone(), &self.av_cfg)
                })?
            };
            if self.transformer_variant.is_dev() {
                drop(dit_vb);
                adapters::install_ltx25_dev_adapters(&mut avdit, adapters, cancel)?;
            } else {
                adapters::install_ltx25_adapters(&mut avdit, adapters)?;
            }
            if let Some(chunk) = execution.attention_chunk_size {
                avdit.set_attention_budget(chunk as usize);
            }
            if let Some(window) = execution.transformer_window_size {
                avdit.set_transformer_window(window as usize)?;
            }
            let upsampler = LatentUpsampler::from_checkpoint(
                bundle
                    .require(LtxComponent::SpatialUpsampler)
                    .map_err(|e| CandleError::Msg(e.to_string()))?
                    .path(),
                VAE_DTYPE,
                &self.device,
            )?;
            let temporal_upsampler = Some(LatentUpsampler::from_checkpoint(
                bundle
                    .require(LtxComponent::TemporalUpsampler)
                    .map_err(|e| CandleError::Msg(e.to_string()))?
                    .path(),
                VAE_DTYPE,
                &self.device,
            )?);
            let video_component = ltx25_video_component(self.use_diffusion_decoder);
            let video = bundle
                .require(video_component)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let stats_vae = if converted_tier.is_some() {
                if self.use_diffusion_decoder {
                    let (_, stats_vb) = tier::ltx25_diff_vae_vb(video, VAE_DTYPE, &self.device)?;
                    LtxVideoVae::new_statistics_only(stats_vb, config::LATENT_CHANNELS, 4)?
                } else {
                    let decoder_vb =
                        tier::ltx25_vae_decoder_vb(video, VAE_DTYPE, &self.device)?.pp("vae");
                    LtxVideoVae::new_statistics_only(decoder_vb, config::LATENT_CHANNELS, 4)?
                }
            } else {
                let video_vb =
                    candle_gen::mmap_var_builder(&[video.to_path_buf()], VAE_DTYPE, &self.device)?;
                LtxVideoVae::new_statistics_only(video_vb, config::LATENT_CHANNELS, 4)?
            };
            return Ok((avdit, upsampler, temporal_upsampler, stats_vae));
        }

        if let Some(paths) = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref()) {
            let _group = paths.validate_group_size()?;
            let dit_vb = paths.dit_vb(DIT_DTYPE, &self.device)?;
            let vae_vb = paths.vae_vb(VAE_DTYPE, &self.device)?;
            let upsampler_file = if self.upsampler_override.is_some() {
                self.upsampler_file()?
            } else {
                paths.upsampler_file()?
            };
            let avdit =
                self.build_ltx23_avdit(dit_vb.pp("model.diffusion_model"), adapters, execution)?;
            let upsampler =
                LatentUpsampler::from_checkpoint(&upsampler_file, VAE_DTYPE, &self.device)?;
            let stats_vae =
                LtxVideoVae::new_statistics_only(vae_vb.pp("vae"), config::LATENT_CHANNELS, 4)?;
            return Ok((avdit, upsampler, None, stats_vae));
        }

        let ltx_file = self.ltx_checkpoint()?;
        let vb_bf16 =
            candle_gen::mmap_var_builder(std::slice::from_ref(&ltx_file), DIT_DTYPE, &self.device)?;
        let vb_f32 = candle_gen::mmap_var_builder(&[ltx_file], VAE_DTYPE, &self.device)?;
        let upsampler_file = self.upsampler_file()?;
        let avdit =
            self.build_ltx23_avdit(vb_bf16.pp("model.diffusion_model"), adapters, execution)?;
        let upsampler = LatentUpsampler::from_checkpoint(&upsampler_file, VAE_DTYPE, &self.device)?;
        let stats_vae =
            LtxVideoVae::new_statistics_only(vb_f32.pp("vae"), config::LATENT_CHANNELS, 4)?;
        Ok((avdit, upsampler, None, stats_vae))
    }

    /// Phase 3 (staged residency): load ONLY the video decoder (conv VAE or DiffVAE) and optional
    /// audio decode chain after `AvDiT` has been dropped.
    fn load_phase3_decoders(
        &self,
        carry_audio: Option<bool>,
    ) -> CResult<(
        Option<LtxVideoVae>,
        Option<NaDiffusionDecoder>,
        Option<AudioChain>,
    )> {
        if let Some(bundle) = &self.split_bundle {
            let converted_tier = tier::Ltx25Tier::detect(&self.root)?;
            if let Some(tier) = &converted_tier {
                tier.validate()?;
            }
            let diff_vae_quant = converted_tier.as_ref().and_then(tier::Ltx25Tier::quant);
            let video_component = ltx25_video_component(self.use_diffusion_decoder);
            let video = bundle
                .require(video_component)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let audio = bundle
                .require(LtxComponent::AudioVae)
                .map_err(|e| CandleError::Msg(e.to_string()))?
                .path();
            let (vae, diffusion_decoder) = if self.use_diffusion_decoder {
                let component = bundle
                    .require(LtxComponent::DiffusionVideoVae)
                    .map_err(|e| CandleError::Msg(e.to_string()))?;
                let cfg = NaDiffusionDecoderConfig::from_embedded_vae(
                    component
                        .config()
                        .map_err(|e| CandleError::Msg(e.to_string()))?,
                )?;
                let (body_vb, stats_vb) = if converted_tier.is_some() {
                    tier::ltx25_diff_vae_vb(video, VAE_DTYPE, &self.device)?
                } else {
                    let diff_vb = candle_gen::mmap_var_builder(
                        &[component.path().to_path_buf()],
                        VAE_DTYPE,
                        &self.device,
                    )?;
                    (diff_vb.pp("decoder"), diff_vb)
                };
                (
                    None,
                    Some(NaDiffusionDecoder::load_quantized(
                        body_vb,
                        stats_vb,
                        &cfg,
                        diff_vae_quant,
                    )?),
                )
            } else {
                let decoder_vb = if converted_tier.is_some() {
                    tier::ltx25_vae_decoder_vb(video, VAE_DTYPE, &self.device)?.pp("vae")
                } else {
                    candle_gen::mmap_var_builder(&[video.to_path_buf()], VAE_DTYPE, &self.device)?
                };
                (
                    Some(LtxVideoVae::new(decoder_vb, config::LATENT_CHANNELS, 4)?),
                    None,
                )
            };
            let (audio_vb, vocoder_vb) = if converted_tier.is_some() {
                let vocoder_path = audio.with_file_name("vocoder.safetensors");
                if !vocoder_path.is_file() {
                    return Err(CandleError::Msg(format!(
                        "ltx_2_5: converted tier is missing vocoder.safetensors beside {}",
                        audio.display()
                    )));
                }
                (
                    tier::converted_audio_vae_vb(audio, VAE_DTYPE, &self.device)?,
                    tier::converted_vocoder_vb(&vocoder_path, VAE_DTYPE, &self.device)?,
                )
            } else {
                let audio_vb =
                    candle_gen::mmap_var_builder(&[audio.to_path_buf()], VAE_DTYPE, &self.device)?;
                (audio_vb.clone(), audio_vb)
            };
            let audio_decoder = AudioDecoder::load(&audio_vb.pp("audio_vae"), &self.audio_vae_cfg)?;
            let vocoder = LtxVocoder::load(vocoder_vb, &self.device, &self.vocoder_cfg)?;
            return Ok((
                vae,
                diffusion_decoder,
                Some(AudioChain {
                    decoder: Arc::new(audio_decoder),
                    vocoder: Arc::new(vocoder),
                    sample_rate: self.vocoder_cfg.final_sample_rate() as u32,
                }),
            ));
        }

        if let Some(paths) = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref()) {
            let vae_vb = paths.vae_vb(VAE_DTYPE, &self.device)?;
            let vae = LtxVideoVae::new(vae_vb.pp("vae"), config::LATENT_CHANNELS, 4)?;
            let audio = if carry_audio == Some(true) {
                Some(self.load_tier_audio(&paths)?)
            } else {
                None
            };
            return Ok((Some(vae), None, audio));
        }

        let ltx_file = self.ltx_checkpoint()?;
        let vb_f32 = candle_gen::mmap_var_builder(&[ltx_file], VAE_DTYPE, &self.device)?;
        let vae = LtxVideoVae::new(vb_f32.pp("vae"), config::LATENT_CHANNELS, 4)?;
        let audio = if carry_audio == Some(false) {
            None
        } else {
            Some(self.load_audio_chain(vb_f32.clone(), vb_f32)?)
        };
        Ok((Some(vae), None, audio))
    }

    fn load_tier_audio(&self, paths: &tier::TierPaths) -> CResult<AudioChain> {
        let (audio, vocoder) = paths.audio_files()?;
        self.load_audio_chain(
            tier::converted_audio_vae_vb(&audio, VAE_DTYPE, &self.device)?,
            tier::converted_vocoder_vb(&vocoder, VAE_DTYPE, &self.device)?,
        )
    }

    fn load_audio_chain(
        &self,
        audio: candle_gen::candle_nn::VarBuilder<'static>,
        vocoder: candle_gen::candle_nn::VarBuilder<'static>,
    ) -> CResult<AudioChain> {
        let decoder = AudioDecoder::load(&audio.pp("audio_vae"), &self.audio_vae_cfg)?;
        let vocoder = LtxVocoder::load(vocoder, &self.device, &self.vocoder_cfg)?;
        Ok(AudioChain {
            decoder: Arc::new(decoder),
            vocoder: Arc::new(vocoder),
            sample_rate: self.vocoder_cfg.final_sample_rate() as u32,
        })
    }

    /// Tokenize `prompt` with the Gemma tokenizer (exactly one leading BOS, right-truncate then
    /// **left-pad** to `TEXT_MAX_LENGTH`), returning `(input_ids [1, 256] u32, mask01 [256])`.
    ///
    /// Gemma-3's `tokenizer.json` post-processor already supplies the `<bos>`, so the
    /// [`ensure_single_leading_bos_u32`] call is normally a no-op — it is the explicit guard against
    /// the two ways this goes wrong (no BOS from a post-processor-less tokenizer, a duplicate one
    /// from an unconditional prepend), and it is the same policy the 2.5 path runs (sc-18762).
    fn tokenize(&self, tok: &PromptTokenizer, prompt: &str) -> CResult<(Tensor, Vec<u32>)> {
        if let PromptTokenizer::Gemma4(tok) = tok {
            return tok.encode(prompt, TEXT_MAX_LENGTH, &self.device);
        }
        let PromptTokenizer::Gemma3(tok) = tok else {
            unreachable!("Gemma tokenizer variants covered");
        };
        let bos_id = gemma_bos_id(tok)?;
        let enc = tok
            .encode(prompt, true)
            .map_err(|e| CandleError::Msg(format!("ltx: tokenize: {e}")))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        let max = TEXT_MAX_LENGTH;
        if ids.len() > max {
            ids.truncate(max);
        }
        ensure_single_leading_bos_u32(&mut ids, bos_id, max);
        let nv = ids.len();
        let pad = max - nv;
        let mut padded = vec![0u32; pad];
        padded.extend_from_slice(&ids);
        let mut mask = vec![0u32; pad];
        mask.extend(std::iter::repeat_n(1u32, nv));
        let input_ids = Tensor::from_vec(padded, (1, max), &self.device)?;
        Ok((input_ids, mask))
    }

    fn latent_index(raw: i32, latent_frames: usize, label: &str) -> CResult<usize> {
        let resolved = if raw < 0 {
            latent_frames as i32 + raw
        } else {
            raw
        };
        if resolved < 0 || resolved >= latent_frames as i32 {
            return Err(CandleError::Msg(format!(
                "ltx: {label} latent frame index {raw} is out of bounds for {latent_frames} frames"
            )));
        }
        Ok(resolved as usize)
    }

    /// Re-compresses the image first at the checkpoint's resolved `default_image_crf` (sc-18759
    /// — the resolved execution family uses CRF 33 (2.3) or CRF 18 (2.5))
    /// before the existing normalize/layout in `conditioning::preprocess_conditioning_image`.
    fn encode_image(
        &self,
        req: &GenerationRequest,
        vae: &LtxVideoVae,
        image: &Image,
        width: u32,
        height: u32,
    ) -> CResult<Tensor> {
        let version = if self.split_bundle.is_some() {
            "2.5.0"
        } else {
            config::CHECKPOINT_MODEL_VERSION
        };
        let codec = req
            .extensions
            .ltx
            .as_ref()
            .and_then(|ltx| ltx.image_recompression.as_ref());
        let video = image_crf::condition_image_for_checkpoint(
            image,
            width,
            height,
            version,
            None,
            &self.device,
            &mut |image, crf| -> CResult<Image> {
                Ok(gen_core_ltx::image_crf::recompress(
                    image,
                    crf,
                    codec,
                    &req.cancel,
                )?)
            },
        )?;
        Ok(vae.encode(&video)?)
    }

    /// Resolve and VAE-encode replace-latent inputs: a `Reference` is I2V at frame zero; the
    /// replace_person `MultiReference` carrier is an ordered 1–4 contact sheet at frame zero; and
    /// explicit keyframes cover FLF and arbitrary latent-frame placement.
    fn build_keyframes(
        &self,
        req: &GenerationRequest,
        vae: &LtxVideoVae,
        latent_frames: usize,
        width: u32,
        height: u32,
    ) -> CResult<Vec<EncodedKeyframe>> {
        let mut out = Vec::new();
        let mut reference_seen = false;
        for entry in &req.conditioning {
            match entry {
                Conditioning::Reference { image, strength } => {
                    if reference_seen {
                        return Err(CandleError::Msg(
                            "ltx: multiple Reference images are not supported; use Keyframe entries"
                                .into(),
                        ));
                    }
                    reference_seen = true;
                    out.push(EncodedKeyframe {
                        latent: self.encode_image(req, vae, image, width, height)?,
                        frame_idx: 0,
                        strength: strength.or(req.strength).unwrap_or(1.0),
                    });
                }
                Conditioning::Keyframe {
                    image,
                    frame_idx,
                    strength,
                } => out.push(EncodedKeyframe {
                    latent: self.encode_image(req, vae, image, width, height)?,
                    frame_idx: Self::latent_index(*frame_idx, latent_frames, "keyframe")?,
                    strength: *strength,
                }),
                Conditioning::MultiReference { images } => {
                    // SC-20776: the LTX IC-LoRA has one image-latent identity carrier. Compose
                    // all ordered references before encoding so the public 1–4 surface does not
                    // collapse to the first character on Candle.
                    let composite = conditioning::compose_ordered_character_references(
                        images, req.width, req.height,
                    )
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                    out.push(EncodedKeyframe {
                        latent: self.encode_image(req, vae, &composite, width, height)?,
                        frame_idx: 0,
                        strength: 1.0,
                    });
                }
                _ => {}
            }
        }
        Ok(out)
    }

    /// Resolve and VAE-encode IC-LoRA clips for extend/bridge and masked replace-person control.
    fn build_clips(
        &self,
        req: &GenerationRequest,
        vae: &LtxVideoVae,
        latent_frames: usize,
        width: u32,
        height: u32,
    ) -> CResult<Vec<EncodedClip>> {
        let mut out = Vec::new();
        for clip in req.video_clips() {
            let idx = Self::latent_index(clip.frame_idx, latent_frames, "clip")?;
            let video = conditioning::preprocess_conditioning_clip(
                clip.frames,
                width,
                height,
                &self.device,
            )?;
            out.push(EncodedClip {
                latent: vae.encode(&video)?,
                frame_offset: conditioning::latent_frame_to_output_offset(idx)?,
                strength: clip.strength,
            });
        }
        if let Some(control) = req.control_clip() {
            if control.frames.len() != control.mask.len() {
                return Err(CandleError::Msg(format!(
                    "ltx: replace-person frame count {} does not match mask count {}",
                    control.frames.len(),
                    control.mask.len()
                )));
            }
            let idx = Self::latent_index(control.start_frame, latent_frames, "replace-person")?;
            let masked = control
                .frames
                .iter()
                .zip(control.mask)
                .map(|(frame, mask)| {
                    conditioning::apply_replacement_mask(frame, mask, control.masking_strength)
                })
                .collect::<candle_gen::candle_core::Result<Vec<_>>>()?;
            let video =
                conditioning::preprocess_conditioning_clip(&masked, width, height, &self.device)?;
            out.push(EncodedClip {
                latent: vae.encode(&video)?,
                frame_offset: conditioning::latent_frame_to_output_offset(idx)?,
                strength: control.masking_strength,
            });
        }
        Ok(out)
    }

    fn encode_dfr_keyframes(
        &self,
        req: &GenerationRequest,
        vae: &LtxVideoVae,
        geometry_t: usize,
    ) -> CResult<Vec<dfr::DfrStageKeyframe>> {
        let stage1 = self.build_keyframes(req, vae, geometry_t, req.width / 2, req.height / 2)?;
        let stage2 = self.build_keyframes(req, vae, geometry_t, req.width, req.height)?;
        if stage1.len() != stage2.len()
            || stage1
                .iter()
                .zip(&stage2)
                .any(|(left, right)| left.frame_idx != right.frame_idx)
        {
            return Err(CandleError::Msg(
                "ltx_2_5_distilled: DFR keyframe encodes disagree between stages".into(),
            ));
        }
        Ok(stage1
            .into_iter()
            .zip(stage2)
            .map(|(low, full)| dfr::DfrStageKeyframe {
                stage1: low.latent,
                stage2: full.latent,
                frame_idx: low.frame_idx,
                strength: low.strength,
            })
            .collect())
    }

    fn resolve_dfr_canvas(
        req: &GenerationRequest,
        frames: u32,
    ) -> CResult<(i64, Vec<i64>, pipeline::TwoStageGeometry)> {
        let (canvas_frames, keyframe_positions) =
            dfr_canvas_layout(req, frames).map_err(|e| CandleError::Msg(e.to_string()))?;
        let geometry = pipeline::two_stage_geometry(canvas_frames as u32, req.width, req.height);
        Ok((canvas_frames, keyframe_positions, geometry))
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_dfr_latents(
        &self,
        req: &GenerationRequest,
        avdit: &AvDiT,
        stats_vae: &LtxVideoVae,
        upsampler: &LatentUpsampler,
        temporal_upsampler: Option<&LatentUpsampler>,
        frames: u32,
        fps: u32,
        seed: u64,
        canvas_frames: i64,
        keyframe_positions: &[i64],
        geometry: pipeline::TwoStageGeometry,
        image_keyframes: &[dfr::DfrStageKeyframe],
        video_ctx: &Tensor,
        audio_ctx: &Tensor,
        negative_context: Option<(&Tensor, &Tensor)>,
        nag: Option<&LtxNagText>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<dfr::DfrOutput> {
        let audio_frames = compute_audio_frames(canvas_frames as usize, fps as f64).max(1);
        let audio_grid = rope::create_audio_position_grid(audio_frames, &self.device)?;
        let temporal = temporal_upsampler.ok_or_else(|| {
            CandleError::Msg("ltx_2_5_distilled: DFR requires the temporal latent upsampler".into())
        })?;
        let parts = dfr::DfrComponents {
            dit: avdit,
            vae: stats_vae,
            spatial_upsampler: upsampler,
            temporal_upsampler: Some(temporal),
            video_ctx,
            audio_ctx,
            negative_video_ctx: negative_context.map(|(video, _)| video),
            negative_audio_ctx: negative_context.map(|(_, audio)| audio),
            nag,
            transformer_variant: self.transformer_variant,
            audio_grid: &audio_grid,
            audio_frames,
        };
        let dfr_req = dfr::DfrRequest {
            canvas_frames,
            requested_frames: frames as i64,
            keyframe_positions,
            geometry,
            fps: fps as f32,
            seed,
            temporal_upsample_rounds: req
                .extensions
                .ltx
                .as_ref()
                .and_then(|ltx| ltx.temporal_upsample_rounds)
                .unwrap_or(0),
            detailing_downscale: None,
            video_keyframes: image_keyframes,
        };
        dfr::generate_dfr_av_latents(&parts, &dfr_req, &req.cancel, on_progress)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_av_outputs(
        &self,
        req: &GenerationRequest,
        seed: u64,
        vlat: &Tensor,
        alat: &Tensor,
        vae: Option<&LtxVideoVae>,
        diffusion_decoder: Option<&NaDiffusionDecoder>,
        audio: Option<&AudioChain>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, Option<AudioTrack>)> {
        on_progress(Progress::Decoding);
        // sc-7076 — memory-bounded + catchable VAE decode (budgeted tiling), replacing the single-pass
        // full-video decode that OOMs the worker on large/long outputs.
        let decoded = match diffusion_decoder {
            // The explicit `diffusion_video_vae` LoadSpec component is an alternate decoder, not a
            // second denoise route.  It consumes the same final normalized latent as the conv VAE.
            Some(decoder) => {
                decoder.decode_budgeted_seeded(vlat, seed.wrapping_add(4), DEFAULT_DIFFVAE_MODE)?
            }
            None => {
                let vae = vae.ok_or_else(|| {
                    CandleError::Msg("ltx: video VAE decoder unavailable for decode".into())
                })?;
                match self.selected_decode_cap(req)? {
                    Some((edge, overlap)) => {
                        vae.decode_budgeted_with_spatial_cap(vlat, edge, overlap)?
                    }
                    None => vae.decode_budgeted(vlat)?,
                }
            }
        };
        #[cfg(feature = "model-inference-proof")]
        __model_proof_device!(&decoded);
        let images = pipeline::frames_to_images(&decoded)?;
        // Audio decode only when the audio chain is loaded (the dense bundle); the packed MLX tier is
        // video-only (sc-9545) — its audio VAE/vocoder are a separate ingestion slice.
        let audio = match audio {
            Some(chain) => Some(pipeline::decode_audio_track(
                &chain.decoder,
                &chain.vocoder,
                alat,
                chain.sample_rate,
            )?),
            None => None,
        };
        Ok((images, audio))
    }

    /// The split LTX-2.5 DFR execution branch.  It deliberately consumes the ordinary provider's
    /// already-materialised Gemma contexts, VAE conditioning latents, DiT, and learned upsamplers;
    /// there is no second loader or helper-only sampler path.
    #[allow(clippy::too_many_arguments)]
    fn render_dfr(
        &self,
        req: &GenerationRequest,
        comps: &Components,
        frames: u32,
        fps: u32,
        seed: u64,
        video_ctx: &Tensor,
        audio_ctx: &Tensor,
        negative_context: Option<(&Tensor, &Tensor)>,
        nag: Option<&LtxNagText>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32, Option<AudioTrack>)> {
        let (canvas_frames, keyframe_positions, geometry) = Self::resolve_dfr_canvas(req, frames)?;
        let image_keyframes = self.encode_dfr_keyframes(req, &comps.vae, geometry.t)?;
        let output = self.denoise_dfr_latents(
            req,
            &comps.avdit,
            &comps.vae,
            &comps.upsampler,
            comps.temporal_upsampler.as_deref(),
            frames,
            fps,
            seed,
            canvas_frames,
            &keyframe_positions,
            geometry,
            &image_keyframes,
            video_ctx,
            audio_ctx,
            negative_context,
            nag,
            on_progress,
        )?;
        let (images, audio) = self.decode_av_outputs(
            req,
            seed,
            &output.video_latent,
            &output.audio_latent,
            Some(&comps.vae),
            comps.diffusion_decoder.as_deref(),
            comps.audio.as_ref(),
            on_progress,
        )?;
        Ok((images, output.playback_fps.round() as u32, audio))
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_two_stage_latents(
        &self,
        req: &GenerationRequest,
        avdit: &AvDiT,
        stats_vae: &LtxVideoVae,
        upsampler: &LatentUpsampler,
        frames: u32,
        fps: u32,
        seed: u64,
        video_ctx: &Tensor,
        audio_ctx: &Tensor,
        negative_context: Option<(&Tensor, &Tensor)>,
        nag: Option<&LtxNagText>,
        keyframes: &[EncodedKeyframe],
        stage2_keyframes: &[EncodedKeyframe],
        clips: &[EncodedClip],
        mut carry: Option<&mut continuity::CarryRender>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Tensor, Tensor)> {
        let mut orchestration = pipeline::TwoStageOrchestration::new(seed);
        let geometry = pipeline::two_stage_geometry(frames, req.width, req.height);
        let (t_lat, h_lat, w_lat) = (geometry.t, geometry.h1, geometry.w1);
        let plan = carry.as_ref().map(|carry| &carry.plan);
        let af = plan.map_or_else(
            || compute_audio_frames(frames as usize, fps as f64).max(1),
            LtxCarryPlan::audio_frames,
        );
        let video_start = plan.map_or(0, |plan| {
            plan.start_frame() as usize / config::TEMPORAL_SCALE
        });
        let audio_start = plan.map_or(0, |plan| plan.audio_start_latent() as usize);
        let video_grid = rope::create_position_grid_at(
            t_lat,
            h_lat,
            w_lat,
            fps as f32,
            video_start,
            &self.device,
        )?;
        let audio_grid = rope::create_audio_position_grid_at(af, audio_start, &self.device)?;

        let stage1_carry = plan
            .map(|plan| {
                continuity::NativeCarryStage::new(
                    plan,
                    LtxCarryStage::Stage1,
                    h_lat,
                    w_lat,
                    &self.device,
                )
            })
            .transpose()?;
        let stage1_has_keys = !keyframes.is_empty()
            || stage1_carry
                .as_ref()
                .is_some_and(continuity::NativeCarryStage::has_video_conditioning);
        let (stage_seeds, stage1_scales) =
            orchestration.stage1_setup(stage1_has_keys, !clips.is_empty());
        let vnoise =
            pipeline::create_noise(stage_seeds.video_stage1, t_lat, h_lat, w_lat, &self.device)?;
        let anoise = pipeline::create_audio_noise(stage_seeds.audio_stage1, af, &self.device)?;
        let conditioned = stage1_has_keys || !clips.is_empty();
        if conditioned
            && !matches!(
                req.sampler.as_deref(),
                None | Some("euler") | Some("rectified-flow")
            )
        {
            return Err(CandleError::Msg(
                "ltx: image/keyframe/clip conditioning uses the native distilled Euler sampler; \
                 choose `euler`/`rectified-flow` or leave sampler unset"
                    .into(),
            ));
        }

        let stage1_plan = ExecutionPlan::for_variant(self.transformer_variant);
        let stage1_steps = stage1_plan.transitions() as u32;
        let total_steps = stage1_steps + STAGE2_SIGMAS.len() as u32 - 1;
        let mut stage1_fold = pipeline::StageProgressFold::new(0, stage1_steps, total_steps);
        let mut stage1_progress = |event: Progress| {
            if let Some(event) = stage1_fold.fold(event) {
                on_progress(event);
            }
        };
        let (vlat, alat) = if self.transformer_variant.is_dev() {
            if nag.is_some() {
                return Err(CandleError::Unsupported(LTX_DEV_NAG_REFUSAL.into()));
            }
            let mut state = if keyframes.is_empty() {
                conditioning::VideoTokenState::base(&vnoise, &video_grid)?
            } else {
                let zeros = Tensor::zeros_like(&vnoise)?;
                let borrowed = keyframes
                    .iter()
                    .map(|keyframe| conditioning::Keyframe {
                        latent: &keyframe.latent,
                        frame_idx: keyframe.frame_idx,
                        strength: keyframe.strength,
                    })
                    .collect::<Vec<_>>();
                let i2v = conditioning::apply_keyframes(&zeros, &borrowed)?
                    .noised(&vnoise, stage1_plan.sigmas[0])?;
                conditioning::VideoTokenState::from_i2v(&i2v, &video_grid)?
            };
            for clip in clips {
                state = conditioning::append_keyframe_clip(
                    &state,
                    &clip.latent,
                    clip.frame_offset,
                    clip.strength,
                    fps as f32,
                )?;
            }
            let (negative_video_ctx, negative_audio_ctx) = negative_context.ok_or_else(|| {
                CandleError::Msg(
                    "ltx_2_5: dev transformer is missing its negative-text conditioning".into(),
                )
            })?;
            let mut stage1_forward = || Ok(());
            let stage1_stg_blocks: Vec<usize> = stage1_plan
                .stg_blocks
                .iter()
                .map(|&block| block as usize)
                .collect();
            let (state, audio) = pipeline::denoise_av_dev_conditioned_with_scales(
                avdit,
                &state,
                &anoise,
                video_ctx,
                audio_ctx,
                negative_video_ctx,
                negative_audio_ctx,
                af,
                &audio_grid,
                &stage1_plan.sigmas,
                &stage1_stg_blocks,
                crate::params::LTX_2_5_PARAMS.video_guider,
                crate::params::LTX_2_5_PARAMS.audio_guider,
                &stage1_scales,
                &req.cancel,
                &mut stage1_forward,
                &mut stage1_progress,
            )?;
            let generated = state.latent.narrow(1, 0, state.target_tokens)?;
            (
                pipeline::unflatten_latent(&generated, t_lat, h_lat, w_lat)?,
                audio,
            )
        } else if conditioned {
            let mut state = if !stage1_has_keys {
                conditioning::VideoTokenState::base(&vnoise, &video_grid)?
            } else {
                let zeros = Tensor::zeros_like(&vnoise)?;
                let borrowed = keyframes
                    .iter()
                    .map(|keyframe| conditioning::Keyframe {
                        latent: &keyframe.latent,
                        frame_idx: keyframe.frame_idx,
                        strength: keyframe.strength,
                    })
                    .chain(
                        stage1_carry
                            .iter()
                            .flat_map(continuity::NativeCarryStage::video_keyframes),
                    )
                    .collect::<Vec<_>>();
                let i2v = conditioning::apply_keyframes(&zeros, &borrowed)?
                    .noised(&vnoise, STAGE1_SIGMAS[0])?;
                conditioning::VideoTokenState::from_i2v(&i2v, &video_grid)?
            };
            for clip in clips {
                state = conditioning::append_keyframe_clip_at(
                    &state,
                    &clip.latent,
                    clip.frame_offset,
                    clip.strength,
                    fps as f32,
                    video_start,
                )?;
            }
            if let Some(effect) = avdit.ic_lora_effect {
                candle_gen::execution::policy(
                    "ltx_decoded_guide",
                    serde_json::json!({
                        "appended_video_tokens": state.latent.dim(1)? - state.target_tokens,
                        "ic_lora_applied_projections": effect.projections,
                        "ic_lora_applied_strength": effect.max_abs_stage_one_strength,
                    }),
                );
            }
            let mut stage1_forward = || Ok(());
            let (state, audio) = pipeline::denoise_av_conditioned_with_scales(
                avdit,
                &state,
                &anoise,
                video_ctx,
                audio_ctx,
                af,
                &audio_grid,
                &STAGE1_SIGMAS,
                &stage1_scales,
                stage1_carry.as_ref(),
                &req.cancel,
                &mut stage1_forward,
                &mut stage1_progress,
                nag,
            )?;
            let generated = state.latent.narrow(1, 0, state.target_tokens)?;
            (
                pipeline::unflatten_latent(&generated, t_lat, h_lat, w_lat)?,
                audio,
            )
        } else {
            let stage1_video_request = pipeline::flatten_latent(&vnoise)?;
            let stage1_audio_request = pipeline::flatten_audio_latent(&anoise)?;
            let stage1_rope = avdit.prepare_rope(
                &stage1_video_request,
                &stage1_audio_request,
                &video_grid,
                &audio_grid,
            )?;
            let out = run_av_curated_sampler(
                req.sampler.as_deref(),
                &STAGE1_SIGMAS[..],
                AvLatents {
                    video: vnoise,
                    audio: anoise,
                },
                seed,
                &req.cancel,
                &mut stage1_progress,
                |av, sigma| -> CResult<AvLatents> {
                    let vflat = pipeline::flatten_latent(&av.video)?;
                    let aflat = pipeline::flatten_audio_latent(&av.audio)?;
                    let (vvel, avel) = avdit.forward_prepared(
                        &vflat,
                        &aflat,
                        sigma as f64,
                        video_ctx,
                        audio_ctx,
                        &video_grid,
                        &audio_grid,
                        &stage1_rope,
                        &stage1_scales,
                        nag,
                    )?;
                    Ok(AvLatents {
                        video: pipeline::unflatten_latent(
                            &vvel.to_dtype(DType::F32)?,
                            t_lat,
                            h_lat,
                            w_lat,
                        )?,
                        audio: pipeline::unflatten_audio_latent(&avel.to_dtype(DType::F32)?, af)?,
                    })
                },
            )?;
            if let Some(text) = nag {
                text.record_steps(STAGE1_SIGMAS.len() - 1);
            }
            (out.video, out.audio)
        };

        if let Some(carry) = carry.as_deref_mut() {
            carry.observe_stage(
                LtxCarryStage::Stage1,
                stage1_steps,
                &vlat,
                &alat,
                &video_grid,
                &audio_grid,
                stage1_carry.as_ref(),
            )?;
        }
        drop(stage1_carry);
        drop(video_grid);
        candle_gen::residency::check_cancel(&req.cancel)?;
        let v_renoise_tr = pipeline::stage2_stream_renoise_transition(
            candle_gen::driver::StreamId::Video,
            "stage1_to_stage2_video_renoise",
        )?;
        let a_renoise_tr = pipeline::stage2_stream_renoise_transition(
            candle_gen::driver::StreamId::Audio,
            "stage1_to_stage2_audio_renoise",
        )?;
        let upsampled = orchestration
            .learned_upsample(|| pipeline::upsample_stage2_video(vlat, stats_vae, upsampler))?;
        let stage2_video_noise = pipeline::create_noise(
            stage_seeds.video_stage2,
            geometry.t,
            geometry.h2,
            geometry.w2,
            &self.device,
        )?;
        let stage2_audio_noise =
            pipeline::create_audio_noise(stage_seeds.audio_stage2, af, &self.device)?;
        let stage2_grid = rope::create_position_grid_at(
            geometry.t,
            geometry.h2,
            geometry.w2,
            fps as f32,
            video_start,
            &self.device,
        )?;
        let (stage2_initial, stage2_scales) =
            orchestration.stage2_renoise(STAGE2_SIGMAS[0], || {
                let candle_gen::gen_core::BoundaryState::XSigma(video) =
                    drivers::apply_candle_stream_transition(
                        candle_gen::driver::StreamId::Video,
                        &v_renoise_tr,
                        candle_gen::gen_core::BoundaryState::CleanEstimate {
                            latent: upsampled.clone(),
                            source: candle_gen::gen_core::EstimateSource::EndpointEvaluation,
                        },
                        |clean| {
                            Ok(pipeline::renoise(
                                &clean,
                                &stage2_video_noise,
                                STAGE2_SIGMAS[0],
                            )?)
                        },
                    )?
                else {
                    unreachable!();
                };
                let candle_gen::gen_core::BoundaryState::XSigma(audio) =
                    drivers::apply_candle_stream_transition(
                        candle_gen::driver::StreamId::Audio,
                        &a_renoise_tr,
                        candle_gen::gen_core::BoundaryState::CleanEstimate {
                            latent: alat,
                            source: candle_gen::gen_core::EstimateSource::EndpointEvaluation,
                        },
                        |clean| {
                            Ok(pipeline::renoise(
                                &clean,
                                &stage2_audio_noise,
                                STAGE2_SIGMAS[0],
                            )?)
                        },
                    )?
                else {
                    unreachable!();
                };
                Ok(AvLatents { video, audio })
            })?;
        let mut stage2_fold = pipeline::StageProgressFold::new(stage1_steps, 3, total_steps);
        let mut stage2_progress = |event: Progress| {
            if let Some(event) = stage2_fold.fold(event) {
                on_progress(event);
            }
        };
        let stage2_carry = carry
            .as_ref()
            .map(|carry| {
                continuity::NativeCarryStage::new(
                    &carry.plan,
                    LtxCarryStage::Stage2,
                    geometry.h2,
                    geometry.w2,
                    &self.device,
                )
            })
            .transpose()?;
        let stage2_has_keys = !stage2_keyframes.is_empty()
            || stage2_carry
                .as_ref()
                .is_some_and(continuity::NativeCarryStage::has_video_conditioning);
        let stage2 = if !stage2_has_keys {
            let stage2_video_request = pipeline::flatten_latent(&stage2_initial.video)?;
            let stage2_audio_request = pipeline::flatten_audio_latent(&stage2_initial.audio)?;
            let stage2_rope = avdit.prepare_rope(
                &stage2_video_request,
                &stage2_audio_request,
                &stage2_grid,
                &audio_grid,
            )?;
            run_av_curated_sampler(
                req.sampler.as_deref(),
                &STAGE2_SIGMAS,
                stage2_initial,
                stage_seeds.video_stage2,
                &req.cancel,
                &mut stage2_progress,
                |av, sigma| -> CResult<AvLatents> {
                    orchestration.stage2_forward(|| {
                        let vflat = pipeline::flatten_latent(&av.video)?;
                        let aflat = pipeline::flatten_audio_latent(&av.audio)?;
                        let (vvel, avel) = avdit.forward_prepared(
                            &vflat,
                            &aflat,
                            sigma as f64,
                            video_ctx,
                            audio_ctx,
                            &stage2_grid,
                            &audio_grid,
                            &stage2_rope,
                            &stage2_scales,
                            nag,
                        )?;
                        Ok(AvLatents {
                            video: pipeline::unflatten_latent(
                                &vvel.to_dtype(DType::F32)?,
                                geometry.t,
                                geometry.h2,
                                geometry.w2,
                            )?,
                            audio: pipeline::unflatten_audio_latent(
                                &avel.to_dtype(DType::F32)?,
                                af,
                            )?,
                        })
                    })
                },
            )
            .inspect(|_| {
                if let Some(text) = nag {
                    text.record_steps(STAGE2_SIGMAS.len() - 1);
                }
            })?
        } else {
            let borrowed = stage2_keyframes
                .iter()
                .map(|keyframe| conditioning::Keyframe {
                    latent: &keyframe.latent,
                    frame_idx: keyframe.frame_idx,
                    strength: keyframe.strength,
                })
                .chain(
                    stage2_carry
                        .iter()
                        .flat_map(continuity::NativeCarryStage::video_keyframes),
                )
                .collect::<Vec<_>>();
            let conditioned = orchestration.stage2_keyframes(|| {
                Ok(conditioning::apply_keyframes(&upsampled, &borrowed)?
                    .noised(&stage2_video_noise, STAGE2_SIGMAS[0])?)
            })?;
            let state = conditioning::VideoTokenState::from_i2v(&conditioned, &stage2_grid)?;
            let mut stage2_forward = || {
                orchestration
                    .stage2_forward(|| Ok(()))
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))
            };
            let (state, audio) = pipeline::denoise_av_conditioned_with_scales(
                avdit,
                &state,
                &stage2_initial.audio,
                video_ctx,
                audio_ctx,
                af,
                &audio_grid,
                &STAGE2_SIGMAS,
                &stage2_scales,
                stage2_carry.as_ref(),
                &req.cancel,
                &mut stage2_forward,
                &mut stage2_progress,
                nag,
            )?;
            let generated = state.latent.narrow(1, 0, state.target_tokens)?;
            AvLatents {
                video: pipeline::unflatten_latent(
                    &generated,
                    geometry.t,
                    geometry.h2,
                    geometry.w2,
                )?,
                audio,
            }
        };
        if let Some(carry) = carry {
            carry.observe_stage(
                LtxCarryStage::Stage2,
                (STAGE2_SIGMAS.len() - 1) as u32,
                &stage2.video,
                &stage2.audio,
                &stage2_grid,
                &audio_grid,
                stage2_carry.as_ref(),
            )?;
        }
        Ok((stage2.video, stage2.audio))
    }

    fn render(
        &self,
        req: &GenerationRequest,
        comps: &Components,
        carry: Option<&mut continuity::CarryRender>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32, Option<AudioTrack>)> {
        candle_gen::execution::policy(
            "ltx_pipeline",
            serde_json::json!({
                "transformer": format!("{:?}", self.transformer_variant),
                "diffusion_decoder": comps.diffusion_decoder.is_some(),
                "attention_budget": comps.avdit.attention_budget(),
                "block_plan": format!("{:?}", comps.avdit.block_plan()),
                "staged_residency": false
            }),
        );
        let fps = req.fps.unwrap_or(DEFAULT_FPS);
        let seed = carry.as_ref().map_or_else(
            || req.seed.unwrap_or_else(gen_core::default_seed),
            |carry| carry.seed,
        );
        // Text encode → video (1,256,4096) + audio (1,256,2048) contexts (one Gemma pass).
        let (input_ids, mask01) = self.tokenize(&comps.tokenizer, &req.prompt)?;
        let (video_ctx, audio_ctx, negative_context, nag) =
            candle_gen::gen_core::with_prompt_encoding(
                on_progress,
                || -> std::result::Result<_, candle_gen::CandleError> {
                    let (video_ctx, audio_ctx) = comps.te.encode_both(&input_ids, &mask01)?;
                    let negative_context = if self.transformer_variant.is_dev() {
                        let negative_prompt = req.negative_prompt.as_deref().unwrap_or("");
                        let (negative_ids, negative_mask) =
                            self.tokenize(&comps.tokenizer, negative_prompt)?;
                        Some(comps.te.encode_both(&negative_ids, &negative_mask)?)
                    } else {
                        None
                    };
                    let nag = self.encode_nag_text(req, |prompt| {
                        let (ids, mask) = self.tokenize(&comps.tokenizer, prompt)?;
                        Ok(comps.te.encode_both(&ids, &mask)?.0)
                    })?;
                    Ok((video_ctx, audio_ctx, negative_context, nag))
                },
            )?;
        let mut predict = || -> gen_core::Result<f32> {
            let head = comps.duration_head.as_ref().ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "ltx_2_5_distilled: auto_duration requires the DurationHead component".into(),
                )
            })?;
            head.predict_seconds(Some(&video_ctx), Some(&audio_ctx))
                .map_err(|e| gen_core::Error::Msg(e.to_string()))
        };
        let ltx = req.extensions.ltx.as_ref();
        let frames = gen_core_ltx::duration_head::resolve_request_num_frames(
            req.frames,
            ltx.and_then(|ext| ext.auto_duration),
            fps as f32,
            config::TEMPORAL_SCALE as u32,
            &mut predict,
        )?
        .unwrap_or(DEFAULT_FRAMES);
        let family = if self.split_bundle.is_some() {
            gen_core_ltx::LtxModelFamily::Ltx25
        } else {
            gen_core_ltx::LtxModelFamily::Ltx23
        };
        let _render_plan = drivers::render_plan_for_request(
            family,
            self.transformer_variant,
            req,
            frames,
            fps as f32,
            comps.temporal_upsampler.is_some(),
        )?;
        if request_uses_dfr(req) {
            let output = self.render_dfr(
                req,
                comps,
                frames,
                fps,
                seed,
                &video_ctx,
                &audio_ctx,
                negative_context
                    .as_ref()
                    .map(|(video, audio)| (video, audio)),
                nag.as_ref(),
                on_progress,
            )?;
            self.record_nag_receipt(nag.as_ref());
            return Ok(output);
        }

        let geometry = pipeline::two_stage_geometry(frames, req.width, req.height);
        let keyframes =
            self.build_keyframes(req, &comps.vae, geometry.t, req.width / 2, req.height / 2)?;
        let stage2_keyframes =
            self.build_keyframes(req, &comps.vae, geometry.t, req.width, req.height)?;
        let clips = self.build_clips(req, &comps.vae, geometry.t, req.width / 2, req.height / 2)?;
        let carry_audio = carry.as_ref().map(|carry| carry.plan.audio_enabled());
        let (vlat, alat) = self.denoise_two_stage_latents(
            req,
            &comps.avdit,
            &comps.vae,
            &comps.upsampler,
            frames,
            fps,
            seed,
            &video_ctx,
            &audio_ctx,
            negative_context
                .as_ref()
                .map(|(video, audio)| (video, audio)),
            nag.as_ref(),
            &keyframes,
            &stage2_keyframes,
            &clips,
            carry,
            on_progress,
        )?;
        candle_gen::residency::check_cancel(&req.cancel)?;
        let tier_audio = if carry_audio == Some(true) && comps.audio.is_none() {
            let tier = tier::TierPaths::detect(&self.root, self.gemma_override.as_deref())
                .ok_or_else(|| {
                    CandleError::Msg("ltx: cannot find packed continuity audio decoder".into())
                })?;
            Some(self.load_tier_audio(&tier)?)
        } else {
            None
        };
        let audio_chain = if carry_audio == Some(false) {
            None
        } else {
            comps.audio.as_ref().or(tier_audio.as_ref())
        };
        self.record_nag_receipt(nag.as_ref());
        let (images, audio) = self.decode_av_outputs(
            req,
            seed,
            &vlat,
            &alat,
            Some(&comps.vae),
            comps.diffusion_decoder.as_deref(),
            audio_chain,
            on_progress,
        )?;
        Ok((images, fps, audio))
    }

    /// Staged-residency execution for Candle LTX-2.3 and LTX-2.5 (`SW-7441`, `OPT-14`):
    /// Phase 1 loads ONLY Gemma TE (+ optional `DurationHead`) -> encodes prompt -> drops Gemma TE
    /// and synchronizes BEFORE `AvDiT` is allocated (and runs VAE encoder-only if conditioned,
    /// dropping it before Phase 2). Phase 2 loads `AvDiT` (resident or block-streamed) + upsamplers
    /// and tiny VAE stats -> denoises -> drops `AvDiT` and synchronizes. Phase 3 loads decoders ->
    /// decodes video/audio -> drops decoders.
    fn render_staged(
        &self,
        req: &GenerationRequest,
        adapters: &[AdapterSpec],
        execution: memory_strategy_2_5::TransformerExecution,
        carry: Option<&mut continuity::CarryRender>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<(Vec<Image>, u32, Option<AudioTrack>)> {
        let fps = req.fps.unwrap_or(DEFAULT_FPS);
        let seed = carry.as_ref().map_or_else(
            || req.seed.unwrap_or_else(gen_core::default_seed),
            |carry| carry.seed,
        );

        // Phase 1a: Gemma text encoder ONLY -> encode -> explicit drop + sync BEFORE DiT load.
        let (video_ctx, audio_ctx, negative_context, nag, frames) = {
            candle_gen::residency::check_cancel(&req.cancel)?;
            let (te, tokenizer, duration_head) = self.load_phase1_text_encoder()?;
            candle_gen::residency::check_cancel(&req.cancel)?;
            let (input_ids, mask01) = self.tokenize(&tokenizer, &req.prompt)?;
            let (video_ctx, audio_ctx, negative_context, nag) =
                candle_gen::gen_core::with_prompt_encoding(
                    on_progress,
                    || -> std::result::Result<_, candle_gen::CandleError> {
                        let (video_ctx, audio_ctx) = te.encode_both(&input_ids, &mask01)?;
                        let negative_context = if self.transformer_variant.is_dev() {
                            let negative_prompt = req.negative_prompt.as_deref().unwrap_or("");
                            let (negative_ids, negative_mask) =
                                self.tokenize(&tokenizer, negative_prompt)?;
                            Some(te.encode_both(&negative_ids, &negative_mask)?)
                        } else {
                            None
                        };
                        let nag = self.encode_nag_text(req, |prompt| {
                            let (ids, mask) = self.tokenize(&tokenizer, prompt)?;
                            Ok(te.encode_both(&ids, &mask)?.0)
                        })?;
                        Ok((video_ctx, audio_ctx, negative_context, nag))
                    },
                )?;
            let mut predict = || -> gen_core::Result<f32> {
                let head = duration_head.as_ref().ok_or_else(|| {
                    gen_core::Error::Unsupported(
                        "ltx_2_5_distilled: auto_duration requires the DurationHead component"
                            .into(),
                    )
                })?;
                head.predict_seconds(Some(&video_ctx), Some(&audio_ctx))
                    .map_err(|e| gen_core::Error::Msg(e.to_string()))
            };
            let ltx = req.extensions.ltx.as_ref();
            let frames = gen_core_ltx::duration_head::resolve_request_num_frames(
                req.frames,
                ltx.and_then(|ext| ext.auto_duration),
                fps as f32,
                config::TEMPORAL_SCALE as u32,
                &mut predict,
            )?
            .unwrap_or(DEFAULT_FRAMES);
            drop(duration_head);
            drop(tokenizer);
            drop(te);
            self.sync_device()?;
            STAGED_TEXT_ENCODER_DROPS.fetch_add(1, Ordering::Relaxed);
            (video_ctx, audio_ctx, negative_context, nag, frames)
        };

        let family = if self.split_bundle.is_some() {
            gen_core_ltx::LtxModelFamily::Ltx25
        } else {
            gen_core_ltx::LtxModelFamily::Ltx23
        };
        let _render_plan = drivers::render_plan_for_request(
            family,
            self.transformer_variant,
            req,
            frames,
            fps as f32,
            self.split_bundle.is_some(),
        )?;
        let uses_dfr = request_uses_dfr(req);

        // Phase 1b: optional conditioning VAE encoder ONLY -> encode -> explicit drop + sync.
        let (dfr_canvas, dfr_keyframes, keyframes, stage2_keyframes, clips) = if uses_dfr {
            let (canvas_frames, keyframe_positions, geometry) =
                Self::resolve_dfr_canvas(req, frames)?;
            let image_keyframes = if needs_ltx_vae_encoder(req) {
                candle_gen::residency::check_cancel(&req.cancel)?;
                let encoder_vae = self.load_phase1_vae_encoder()?;
                candle_gen::residency::check_cancel(&req.cancel)?;
                let encoded = self.encode_dfr_keyframes(req, &encoder_vae, geometry.t)?;
                drop(encoder_vae);
                self.sync_device()?;
                encoded
            } else {
                Vec::new()
            };
            (
                Some((canvas_frames, keyframe_positions, geometry)),
                image_keyframes,
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else if needs_ltx_vae_encoder(req) {
            let geometry = pipeline::two_stage_geometry(frames, req.width, req.height);
            candle_gen::residency::check_cancel(&req.cancel)?;
            let encoder_vae = self.load_phase1_vae_encoder()?;
            candle_gen::residency::check_cancel(&req.cancel)?;
            let keyframes =
                self.build_keyframes(req, &encoder_vae, geometry.t, req.width / 2, req.height / 2)?;
            let stage2_keyframes =
                self.build_keyframes(req, &encoder_vae, geometry.t, req.width, req.height)?;
            let clips =
                self.build_clips(req, &encoder_vae, geometry.t, req.width / 2, req.height / 2)?;
            drop(encoder_vae);
            self.sync_device()?;
            (None, Vec::new(), keyframes, stage2_keyframes, clips)
        } else {
            (None, Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let carry_audio = carry.as_ref().map(|carry| carry.plan.audio_enabled());
        // Phase 2: AvDiT (resident or block-streamed) + upsamplers + stats-only VAE -> denoise ->
        // explicit drop (including Phase-1 conditioning tensors) + sync BEFORE video/audio decoders load.
        let (vlat, alat, out_fps) = {
            candle_gen::residency::check_cancel(&req.cancel)?;
            let (avdit, upsampler, temporal_upsampler, stats_vae) =
                self.load_phase2_denoiser(adapters, execution, &req.cancel)?;
            candle_gen::residency::check_cancel(&req.cancel)?;
            candle_gen::execution::policy(
                "ltx_pipeline",
                serde_json::json!({
                    "transformer": format!("{:?}", self.transformer_variant),
                    "diffusion_decoder": self.use_diffusion_decoder,
                    "attention_budget": avdit.attention_budget(),
                    "block_plan": format!("{:?}", avdit.block_plan()),
                    "staged_residency": true
                }),
            );
            let result = if let Some((canvas_frames, keyframe_positions, geometry)) = dfr_canvas {
                let output = self.denoise_dfr_latents(
                    req,
                    &avdit,
                    &stats_vae,
                    &upsampler,
                    temporal_upsampler.as_ref(),
                    frames,
                    fps,
                    seed,
                    canvas_frames,
                    &keyframe_positions,
                    geometry,
                    &dfr_keyframes,
                    &video_ctx,
                    &audio_ctx,
                    negative_context
                        .as_ref()
                        .map(|(video, audio)| (video, audio)),
                    nag.as_ref(),
                    on_progress,
                )?;
                (
                    output.video_latent,
                    output.audio_latent,
                    output.playback_fps.round() as u32,
                )
            } else {
                let (vlat, alat) = self.denoise_two_stage_latents(
                    req,
                    &avdit,
                    &stats_vae,
                    &upsampler,
                    frames,
                    fps,
                    seed,
                    &video_ctx,
                    &audio_ctx,
                    negative_context
                        .as_ref()
                        .map(|(video, audio)| (video, audio)),
                    nag.as_ref(),
                    &keyframes,
                    &stage2_keyframes,
                    &clips,
                    carry,
                    on_progress,
                )?;
                (vlat, alat, fps)
            };
            self.record_nag_receipt(nag.as_ref());
            drop(video_ctx);
            drop(audio_ctx);
            drop(negative_context);
            drop(nag);
            drop(dfr_keyframes);
            drop(keyframes);
            drop(stage2_keyframes);
            drop(clips);
            drop(stats_vae);
            drop(temporal_upsampler);
            drop(upsampler);
            drop(avdit);
            self.sync_device()?;
            result
        };

        // Phase 3: Video + audio decoders ONLY -> decode -> explicit drop + sync.
        candle_gen::residency::check_cancel(&req.cancel)?;
        let (vae, diffusion_decoder, audio_chain) = self.load_phase3_decoders(carry_audio)?;
        candle_gen::residency::check_cancel(&req.cancel)?;
        let (images, audio) = self.decode_av_outputs(
            req,
            seed,
            &vlat,
            &alat,
            vae.as_ref(),
            diffusion_decoder.as_ref(),
            audio_chain.as_ref(),
            on_progress,
        )?;
        drop(audio_chain);
        drop(diffusion_decoder);
        drop(vae);
        self.sync_device()?;
        Ok((images, out_fps, audio))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct LtxComponentsKey {
    with_vae_encoder: bool,
    decoded_adapter: Option<[u8; 32]>,
    carry_weights: Option<[u8; 32]>,
    muted_carry: bool,
    execution: memory_strategy_2_5::TransformerExecution,
}

pub struct LtxGenerator {
    descriptor: ModelDescriptor,
    load_spec: LoadSpec,
    carry_weights: Mutex<Option<std::sync::Arc<gen_core_ltx::ltx_continuity::LtxCarryWeightSeal>>>,
    root: PathBuf,
    device: Device,
    /// Optional Gemma-encoder snapshot dir from `LoadSpec::text_encoder` (sc-8827); wins over the
    /// co-located `<root>/text_encoder` fallback in [`Pipeline::gemma_dir`] (sc-13749 — no env / cache).
    gemma_override: Option<PathBuf>,
    upsampler_override: Option<PathBuf>,
    adapters: Vec<AdapterSpec>,
    offload_policy: gen_core::OffloadPolicy,
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    memory_tier: Option<gen_core::MemoryNumericTier>,
    components: Mutex<Option<(LtxComponentsKey, Components)>>,
}

type PendingCarry<T> = (T, Option<LtxCarryPublication>);

fn publish_carry<T>(
    req: &GenerationRequest,
    (output, publication): PendingCarry<T>,
) -> gen_core::Result<T> {
    if let Some(publication) = publication {
        candle_gen::residency::check_cancel(&req.cancel)?;
        // The sink is a consumer callback. Once it has committed, this attempt has succeeded.
        candle_gen::execution::outside_attempt(|| publication.commit());
    }
    Ok(output)
}

fn capture_ltx_execution(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    on_progress: &mut dyn FnMut(Progress),
    selected_adapter_count: usize,
    run: impl FnOnce(
        &mut dyn FnMut(Progress),
    ) -> gen_core::Result<PendingCarry<gen_core::GenerationReport>>,
) -> gen_core::Result<PendingCarry<gen_core::generator::CompletedGeneration>> {
    let mut publication = None;
    let completed =
        candle_gen::execution::capture_generation(descriptor, req, on_progress, |on_progress| {
            // The lazy component installers do not retain a byte-bound record of the applied
            // targets and per-pass strengths. A selected stack alone cannot prove what ran.
            candle_gen::execution::unobserved_adapters(
                selected_adapter_count,
                "candle-gen-ltx/src/lib.rs",
            );
            let (report, pending) = run(on_progress)?;
            publication = pending;
            Ok(report)
        })?;
    Ok((completed, publication))
}

impl LtxGenerator {
    fn components(
        &self,
        pipe: &Pipeline,
        key: LtxComponentsKey,
        cancel: &gen_core::CancelFlag,
    ) -> gen_core::Result<Components> {
        let mut slot = candle_gen::lock_recover(&self.components);
        if slot
            .as_ref()
            .is_none_or(|(cached_key, _)| *cached_key != key)
        {
            // Switching request modes must not retain both VAE variants or loader styles at once.
            if slot.take().is_some() {
                pipe.sync_device()?;
            }
            let loaded = pipe.load_components(
                &self.adapters,
                key.with_vae_encoder,
                key.muted_carry,
                key.execution,
                cancel,
            )?;
            *slot = Some((key, loaded));
        }
        Ok(slot.as_ref().expect("component cache populated").1.clone())
    }
}

fn needs_ltx_vae_encoder(req: &GenerationRequest) -> bool {
    !req.conditioning.is_empty()
}

/// Whether `req` takes the DFR branch: a generated-keyframe count or a temporal round.
fn request_uses_dfr(req: &GenerationRequest) -> bool {
    let ltx = req.extensions.ltx.as_ref();
    ltx.and_then(|ext| ext.num_generated_keyframes)
        .is_some_and(|count| count > 0)
        || ltx
            .and_then(|ext| ext.temporal_upsample_rounds)
            .is_some_and(|rounds| rounds > 0)
}

/// The DFR canvas this provider renders for `frames`: the padded segment canvas and its seam
/// positions, plus the evenly spaced generated-keyframe slots of a count request, sorted and
/// deduplicated. The render path and the NAG price both read it.
fn dfr_canvas_layout(req: &GenerationRequest, frames: u32) -> gen_core::Result<(i64, Vec<i64>)> {
    let (canvas_frames, _, mut keyframe_positions) =
        gen_core_ltx::ltx_dfr::resolve_canvas(frames as i64, config::TEMPORAL_SCALE as i64)?;
    if let Some(count) = req
        .extensions
        .ltx
        .as_ref()
        .and_then(|ltx| ltx.num_generated_keyframes)
        .filter(|count| *count > 0)
    {
        keyframe_positions.extend(gen_core_ltx::ltx_dfr::evenly_spaced_keyframe_positions(
            count,
            canvas_frames,
        ));
        keyframe_positions.sort_unstable();
        keyframe_positions.dedup();
    }
    Ok((canvas_frames, keyframe_positions))
}

/// Extra live bytes `req`'s active NAG adds to this provider's render (SW-7522), from the
/// geometry its render path runs: the frames it resolves (`DEFAULT_FRAMES` when omitted, the
/// `auto_duration` bound), the render plan it builds and its own DFR canvas ([`dfr_canvas_layout`]).
fn ltx_nag_workspace_bytes(
    capabilities: &Capabilities,
    family: gen_core_ltx::LtxModelFamily,
    variant: TransformerVariant,
    has_temporal_upsampler: bool,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    let route = gen_core_ltx::nag::LtxNagRoute {
        family,
        variant: match variant {
            TransformerVariant::Distilled => gen_core_ltx::LtxVariant::Distilled,
            TransformerVariant::Dev => gen_core_ltx::LtxVariant::Dev,
        },
        domain: gen_core_ltx::MemoryBudgetDomainKey::DeviceVram,
        fps: req.fps.unwrap_or(DEFAULT_FPS) as f32,
        omitted_frames: DEFAULT_FRAMES,
        has_temporal_upsampler,
    };
    gen_core_ltx::nag::ltx_request_nag_workspace_bytes(capabilities, route, req, |frames| {
        if !request_uses_dfr(req) {
            return Ok(None);
        }
        let (canvas_frames, keyframe_positions) = dfr_canvas_layout(req, frames)?;
        Ok(Some(gen_core_ltx::nag::LtxDfrCanvas {
            canvas_frames: u32::try_from(canvas_frames).map_err(|_| {
                gen_core::Error::Msg(format!("ltx dfr: canvas of {canvas_frames} frames"))
            })?,
            keyframe_positions,
        }))
    })
}

pub(crate) use gen_core_ltx::nag::LTX_DEV_NAG_REFUSAL;

/// The NAG receipt of a finished LTX render that guided `steps` denoise transitions.
fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    steps: u32,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps)))
}

fn validate_ltx_request(
    model_id: &str,
    caps: &Capabilities,
    family: gen_core_ltx::LtxModelFamily,
    variant: TransformerVariant,
    has_temporal_upsampler: bool,
    req: &GenerationRequest,
) -> gen_core::Result<Option<LtxCarryPlan>> {
    // DFR knobs (sc-18789): the 2.3 checkpoint has no learned keyframe-slot marker
    // (`use_keyframes_abs_pos_embedding: false`); refuse up front like the reference's
    // `assert_generated_keyframes_supported`, typed as `Unsupported` (the mlx twin refuses the
    // same way).
    //
    // These run BEFORE the shared floor on purpose (sc-18778) — see the matching comment in
    // `mlx-gen-ltx`'s `validate_request`. The floor refuses the same knobs from this
    // descriptor's (defaulted-off) `supports_generated_keyframes` /
    // `max_temporal_upsample_rounds`; going first only preserves the message that names the
    // checkpoint generation which does support them.
    // The dev guider's refusal names the reason, ahead of the floor's generic capability refusal.
    if variant.is_dev() && req.active_nag().is_some() {
        return Err(gen_core::Error::Unsupported(LTX_DEV_NAG_REFUSAL.into()));
    }
    if family == gen_core_ltx::LtxModelFamily::Ltx23 {
        let ltx = req.extensions.ltx.as_ref();
        if ltx
            .and_then(|ext| ext.num_generated_keyframes)
            .is_some_and(|n| n > 0)
        {
            return Err(gen_core::Error::Unsupported(
                "ltx: num_generated_keyframes requires a generated-keyframe checkpoint \
                 (use_keyframes_abs_pos_embedding, LTX >= 2.5)"
                    .into(),
            ));
        }
        if ltx
            .and_then(|ext| ext.temporal_upsample_rounds)
            .is_some_and(|r| r > 0)
        {
            return Err(gen_core::Error::Unsupported(
                "ltx: temporal_upsample_rounds requires the LTX-2.5 DFR pipeline (generated \
                 keyframe slots + the temporal latent upsampler)"
                    .into(),
            ));
        }
    }
    caps.validate_request(model_id, req)?;
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{model_id}: prompt must not be empty"
        )));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{model_id}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if let Some(f) = req.frames {
        if f == 0 || f % config::TEMPORAL_SCALE as u32 != 1 {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: frames must satisfy frames % {} == 1 (got {f})",
                config::TEMPORAL_SCALE
            )));
        }
    }
    let check_strength = |label: &str, strength: f32| -> gen_core::Result<()> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: {label} strength must be finite and in [0,1] (got {strength})"
            )));
        }
        Ok(())
    };
    if let Some(strength) = req.strength {
        check_strength("image", strength)?;
    }
    for entry in &req.conditioning {
        match entry {
            Conditioning::Reference {
                strength: Some(strength),
                ..
            } => check_strength("reference", *strength)?,
            Conditioning::Keyframe { strength, .. } => check_strength("keyframe", *strength)?,
            Conditioning::VideoClip {
                frames, strength, ..
            } => {
                check_strength("clip", *strength)?;
                if frames.is_empty() || (frames.len() - 1) % config::TEMPORAL_SCALE != 0 {
                    return Err(gen_core::Error::Msg(format!(
                        "{model_id}: conditioning clip frame count must equal 1 + k*{} (got {})",
                        config::TEMPORAL_SCALE,
                        frames.len()
                    )));
                }
            }
            Conditioning::ControlClip {
                frames,
                mask,
                masking_strength,
                ..
            } => {
                check_strength("replace-person masking", *masking_strength)?;
                if frames.len() != mask.len() {
                    return Err(gen_core::Error::Msg(format!(
                        "{model_id}: replace-person frame count {} does not match mask count {}",
                        frames.len(),
                        mask.len()
                    )));
                }
                if frames.is_empty() || (frames.len() - 1) % config::TEMPORAL_SCALE != 0 {
                    return Err(gen_core::Error::Msg(format!(
                        "{model_id}: replace-person clip frame count must equal 1 + k*{} (got {})",
                        config::TEMPORAL_SCALE,
                        frames.len()
                    )));
                }
            }
            _ => {}
        }
    }
    if !req.conditioning.is_empty()
        && !matches!(
            req.sampler.as_deref(),
            None | Some("euler") | Some("rectified-flow")
        )
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{model_id} conditioned video uses native distilled Euler; choose euler/rectified-flow or leave sampler unset"
        )));
    }
    // Bound the AvDiT denoise sequence length (F-131, sc-11234). The checks above bound only the
    // frame *shape*, never its magnitude, so a huge frame count (e.g. `frames: 2001`, which
    // satisfies `% 8 == 1`) at a large resolution produced ~400k latent tokens and OOM'd deep in
    // the 22B denoise loop rather than failing catchably here. The video latent token count
    // `t_lat · h_lat · w_lat` is the memory driver (self-attn working set + per-token q/k/v across
    // 48 layers); cap it against the GPU envelope. Uses the effective frame count (the render
    // default when `None`) and the already-validated (mult-of-32) width/height.
    let eff_frames = req.frames.unwrap_or(DEFAULT_FRAMES);
    let (t_lat, h_lat, w_lat) = pipeline::latent_dims(eff_frames, req.width, req.height);
    let resolve_idx = |raw: i32, label: &str| -> gen_core::Result<()> {
        let resolved = if raw < 0 { t_lat as i32 + raw } else { raw };
        if resolved < 0 || resolved >= t_lat as i32 {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: {label} latent frame index {raw} is out of bounds for {t_lat} frames"
            )));
        }
        Ok(())
    };
    let mut reference_count = 0usize;
    let mut multi_references: Option<&[Image]> = None;
    let mut control_clip_count = 0usize;
    let mut appended_frames = 0usize;
    for entry in &req.conditioning {
        match entry {
            Conditioning::Reference { .. } => reference_count += 1,
            Conditioning::MultiReference { images } => {
                if multi_references.replace(images.as_slice()).is_some() {
                    return Err(gen_core::Error::Msg(format!(
                        "{model_id}: replace_person accepts exactly one ordered MultiReference carrier"
                    )));
                }
            }
            Conditioning::Keyframe { frame_idx, .. } => resolve_idx(*frame_idx, "keyframe")?,
            Conditioning::VideoClip {
                frames, frame_idx, ..
            } => {
                resolve_idx(*frame_idx, "clip")?;
                appended_frames += (frames.len() - 1) / config::TEMPORAL_SCALE + 1;
            }
            Conditioning::ControlClip {
                frames,
                start_frame,
                ..
            } => {
                control_clip_count += 1;
                resolve_idx(*start_frame, "replace-person")?;
                appended_frames += (frames.len() - 1) / config::TEMPORAL_SCALE + 1;
            }
            _ => {}
        }
    }
    if reference_count > 1 {
        return Err(gen_core::Error::Msg(format!(
            "{model_id}: multiple Reference images are not supported; use Keyframe entries"
        )));
    }
    if control_clip_count > 1 {
        return Err(gen_core::Error::Msg(format!(
            "{model_id}: exactly one ControlClip can be applied per request"
        )));
    }
    let replace_person = control_clip_count == 1 || multi_references.is_some();
    if replace_person {
        if control_clip_count != 1 {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: replace_person requires exactly one ControlClip"
            )));
        }
        let Some(images) = multi_references else {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: replace_person requires exactly one ordered MultiReference carrier"
            )));
        };
        if reference_count != 0
            || req.conditioning.iter().any(|entry| {
                matches!(
                    entry,
                    Conditioning::Keyframe { .. } | Conditioning::VideoClip { .. }
                )
            })
        {
            return Err(gen_core::Error::Msg(format!(
                "{model_id}: replace_person cannot be mixed with Reference, Keyframe, or VideoClip conditioning"
            )));
        }
        conditioning::compose_ordered_character_references(images, req.width, req.height)
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        if let Some(control) = req.control_clip() {
            if control.start_frame != 0 {
                return Err(gen_core::Error::Msg(format!(
                    "{model_id}: replace_person ControlClip must start at latent frame 0 (got {})",
                    control.start_frame
                )));
            }
        }
    }
    let tokens = (t_lat + appended_frames) * h_lat * w_lat;
    let max_tokens = config::max_latent_tokens();
    if tokens > max_tokens {
        return Err(gen_core::Error::Msg(format!(
            "{model_id}: request too large — {eff_frames} frames at {}x{} is {tokens} latent tokens, \
             over the {max_tokens}-token cap (the 22B AvDiT denoise loop would exceed the GPU \
             memory envelope). Reduce the frame count or resolution, or raise \
             LTX_MAX_LATENT_TOKENS for a larger-VRAM device.",
            req.width, req.height
        )));
    }
    drivers::render_plan_for_request(
        family,
        variant,
        req,
        eff_frames,
        req.fps.unwrap_or(DEFAULT_FPS) as f32,
        has_temporal_upsampler,
    )
    .map_err(gen_core::Error::from)?;
    // `req.steps` (sc-9027 / F-043) is enforced by the shared floor above, from
    // `Capabilities::supported_steps` — NOT by an `if` here. It used to be one, and that is
    // exactly how the two lanes drifted: candle refused `steps: 30` while mlx never read the
    // field (sc-19502). One declaration, one enforcement site, both lanes.
    LtxCarryPlan::build(
        req,
        family,
        match variant {
            TransformerVariant::Distilled => gen_core_ltx::LtxVariant::Distilled,
            TransformerVariant::Dev => gen_core_ltx::LtxVariant::Dev,
        },
        LtxCarryGeometry {
            width: req.width,
            height: req.height,
            frames: eff_frames as usize,
            fps: req.fps.unwrap_or(DEFAULT_FPS),
        },
    )
}

impl Generator for LtxGenerator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn supports_video_windows(&self) -> bool {
        true
    }

    fn generate_video_windows(
        &self,
        req: &GenerationRequest,
        job: &gen_core::video_windows::VideoWindowRequest,
        sink: &mut dyn gen_core::video_windows::VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::video_windows::VideoWindowRun> {
        windows::with_window_execution(|| self.render_windows(req, job, sink, on_progress))
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        self.validate_request(req).map(|_| ())
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        ltx_nag_workspace_bytes(
            &self.descriptor.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx23,
            TransformerVariant::Distilled,
            false,
            req,
        )
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        publish_carry(req, self.generate_report_pending(req, on_progress)?)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        publish_carry(req, self.generate_execution_pending(req, on_progress)?)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        if let Some(execution) = execution {
            execution.validate_admitted_request(req)?;
            if requested_continuity(req).is_some() {
                let plan = self.validate_request(req)?.expect("nonempty native carry");
                let demand = self.carry_memory_demand(req, &plan, req.memory)?;
                // The prepared peak already contains the carry increment. Keep that
                // floor when repricing the current request without adding it twice.
                let demand = memory_strategy::carry::CarryDemand {
                    device_peak: demand.device_peak.max(execution.predicted_peak_bytes),
                    ..demand
                };
                memory_strategy::carry::check_admitted(demand, execution.budget, 0)?;
            } else if execution.mode.as_key() == memory_strategy::carry::MODE {
                return Err(gen_core::Error::Unsupported(
                    "ltx: prepared continuity execution lost its native request".into(),
                ));
            }
        }
        self.generate_with_execution_report(req, on_progress)
    }

    fn generate_video_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::VideoRenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        let mut publication = None;
        let completed = plan.run_with_execution(
            req,
            self.memory_strategy_contract(),
            execution,
            observer,
            |_| {
                self.validate_video_plan(plan, req)?;
                let (completed, pending) = self.generate_execution_pending(req, on_progress)?;
                publication = pending;
                Ok(completed)
            },
        )?;
        publish_carry(req, (completed, publication))
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let (result, _) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        });
        let ((output, _), publication) = result?;
        publish_carry(req, (output, publication))
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return if context.selection.strategy == gen_core::MemoryStrategy::Resident {
                gen_core::MemorySafetyDecision::Accept
            } else {
                gen_core::MemorySafetyDecision::Reject {
                    reason: format!(
                        "{MODEL_ID}: loaded route has no calibrated q4 I2V memory contract"
                    ),
                }
            };
        };
        memory_strategy::safety_check_for_tier(contract, tier, context)
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let plan = if requested_continuity(request).is_some() {
            self.validate_request(request)?
        } else {
            None
        };
        let mut adjusted;
        let context = if let Some(plan) = plan {
            let g = plan.geometry();
            if (
                context.geometry.width,
                context.geometry.height,
                context.geometry.frames,
            ) != (g.width, g.height, g.frames as u32)
                || context.geometry.batch != 1
            {
                return Err(gen_core::Error::Unsupported(
                    "ltx: the admitted memory geometry differs from native continuity".into(),
                ));
            }
            let memory = self
                .memory_strategy
                .as_ref()
                .and_then(|contract| contract.generation_memory(&context.selection))
                .or(request.memory);
            let demand = self.carry_memory_demand(request, &plan, memory)?;
            adjusted = context.clone();
            adjusted.predicted_peak_bytes = memory_strategy::carry::check_admitted(
                demand,
                context.budget,
                context.predicted_peak_bytes,
            )?;
            &adjusted
        } else {
            if context.mode.as_key() == memory_strategy::carry::MODE {
                return Err(gen_core::Error::Unsupported(
                    "ltx: continuity memory mode requires a native continuity request".into(),
                ));
            }
            context
        };
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return Ok(None);
        };
        memory_strategy::prepare_execution(
            contract,
            tier,
            self.device.clone(),
            context,
            Some(request),
        )
    }
}

impl LtxGenerator {
    fn validate_request(&self, req: &GenerationRequest) -> gen_core::Result<Option<LtxCarryPlan>> {
        let plan = validate_ltx_request(
            MODEL_ID,
            &self.descriptor.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx23,
            TransformerVariant::Distilled,
            false,
            req,
        )?;
        memory_strategy_2_5::transformer_execution_for_provider(
            MODEL_ID,
            req,
            self.memory_strategy.as_ref(),
            false,
        )?;
        Ok(plan)
    }

    fn carry_memory_demand(
        &self,
        request: &GenerationRequest,
        plan: &LtxCarryPlan,
        memory: Option<gen_core::GenerationMemory>,
    ) -> gen_core::Result<memory_strategy::carry::CarryDemand> {
        let controls = GenerationRequest {
            memory,
            ..Default::default()
        };
        let execution = memory_strategy_2_5::transformer_execution_for_provider(
            MODEL_ID,
            &controls,
            self.memory_strategy.as_ref(),
            false,
        )?;
        let staged = self.offload_policy == gen_core::OffloadPolicy::Sequential
            || memory.is_some_and(|memory| memory.stage_residency);
        let pipe = Pipeline::load(
            &self.root,
            &self.device,
            self.gemma_override.clone(),
            self.upsampler_override.clone(),
        );
        memory_strategy::carry::price(
            &pipe,
            request,
            plan,
            execution,
            staged,
            pipe.selected_decode_cap(&controls)?,
            &self.adapters,
        )
    }

    fn admit_live_carry(
        &self,
        request: &GenerationRequest,
        plan: &LtxCarryPlan,
    ) -> gen_core::Result<()> {
        let demand = self.carry_memory_demand(request, plan, request.memory)?;
        if let Err(error) = memory_strategy::carry::check_live(demand, &self.device) {
            // An unrelated resident request can be evicted before allocating carry state.
            // Re-read live availability after returning its actual buffers to the device.
            if candle_gen::lock_recover(&self.components).take().is_none() {
                return Err(error);
            }
            let policy = candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone());
            gen_core::exec_policy::ExecPolicy::synchronize(&policy)
                .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
            memory_strategy::carry::check_live(demand, &self.device)?;
        }
        Ok(())
    }

    fn begin_carry(
        &self,
        pipe: &Pipeline,
        plan: LtxCarryPlan,
        cancel: &gen_core::CancelFlag,
        seed: Option<u64>,
    ) -> gen_core::Result<continuity::CarryRender> {
        let weights = self.continuity_weight_seal(pipe, plan.audio_enabled(), cancel)?;
        continuity::CarryRender::new(plan, weights, seed.unwrap_or_else(gen_core::default_seed))
    }

    fn continuity_weight_seal(
        &self,
        pipe: &Pipeline,
        audio_enabled: bool,
        cancel: &gen_core::CancelFlag,
    ) -> gen_core::Result<Arc<gen_core_ltx::ltx_continuity::LtxCarryWeightSeal>> {
        let mut cached = candle_gen::lock_recover(&self.carry_weights);
        let tier = tier::TierPaths::detect(&pipe.root, pipe.gemma_override.as_deref());
        if audio_enabled {
            if let Some(tier) = &tier {
                tier.audio_files()?;
            }
        }
        let weights = if let Some(weights) = cached.as_ref() {
            weights.verify_unchanged()?;
            Arc::clone(weights)
        } else {
            // Source digests come from the exact resolvers used by the component readers.
            let (primary, gemma, tokenizer, upsampler) = if let Some(tier) = tier {
                let upsampler = if pipe.upsampler_override.is_some() {
                    pipe.upsampler_file()?
                } else {
                    tier.upsampler_file()?
                };
                (
                    tier.tier_dir.clone(),
                    tier.gemma_dir.clone(),
                    tier.tokenizer_path(),
                    upsampler,
                )
            } else {
                let gemma = pipe.gemma_dir()?;
                (
                    pipe.ltx_checkpoint()?,
                    gemma.clone(),
                    gemma.join("tokenizer.json"),
                    pipe.upsampler_file()?,
                )
            };
            let seal = gen_core_ltx::ltx_continuity::seal_weights_with_cancel(
                &self.load_spec,
                &[
                    ("checkpoint", &primary),
                    ("gemma", &gemma),
                    ("tokenizer", &tokenizer),
                    ("spatial_upsampler", &upsampler),
                ],
                cancel,
            )?;
            let weights = Arc::new(seal);
            *cached = Some(Arc::clone(&weights));
            weights
        };
        candle_gen::residency::check_cancel(cancel)?;
        Ok(weights)
    }

    fn generate_report_pending(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<PendingCarry<gen_core::GenerationReport>> {
        let (result, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        });
        let ((output, nag_steps), publication) = result?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.step_cache = step_cache;
        report.nag = nag_execution_report(&self.descriptor, req, nag_steps)?;
        Ok((report, publication))
    }

    fn generate_execution_pending(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<PendingCarry<gen_core::generator::CompletedGeneration>> {
        capture_ltx_execution(
            self.descriptor(),
            req,
            on_progress,
            self.adapters.len(),
            |on_progress| self.generate_report_pending(req, on_progress),
        )
    }

    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<PendingCarry<(GenerationOutput, u32)>> {
        let plan = self.validate_request(req)?;
        candle_gen::residency::check_cancel(&req.cancel)?;
        if let Some(plan) = plan.as_ref() {
            self.admit_live_carry(req, plan)?;
        }
        let decoded_adapter = gen_core_ltx::clip_adapter::seal_clip_adapter_with_spec(
            req,
            &self.adapters,
            &self.load_spec,
        )?;
        let adapter_digest = decoded_adapter
            .as_ref()
            .map(|pin| pin.require_content_sha256().copied())
            .transpose()?;
        let mut pipe = Pipeline::load(
            &self.root,
            &self.device,
            self.gemma_override.clone(),
            self.upsampler_override.clone(),
        );
        pipe.decoded_ic_lora = decoded_adapter.clone();
        let mut carry = plan
            .map(|plan| self.begin_carry(&pipe, plan, &req.cancel, req.seed))
            .transpose()?;

        let execution = memory_strategy_2_5::transformer_execution_for_provider(
            MODEL_ID,
            req,
            self.memory_strategy.as_ref(),
            false,
        )?;
        let stage_residency = self.offload_policy == gen_core::OffloadPolicy::Sequential
            || req.memory.as_ref().is_some_and(|m| m.stage_residency);
        let (frames, fps, mut audio) = if stage_residency {
            // Release any previously cached resident components before staged execution.
            if candle_gen::lock_recover(&self.components).take().is_some() {
                pipe.sync_device()?;
            }
            pipe.render_staged(req, &self.adapters, execution, carry.as_mut(), on_progress)?
        } else {
            let key = LtxComponentsKey {
                with_vae_encoder: needs_ltx_vae_encoder(req),
                decoded_adapter: adapter_digest,
                carry_weights: carry.as_ref().map(|carry| carry.weights.digest()),
                muted_carry: carry
                    .as_ref()
                    .is_some_and(|carry| !carry.plan.audio_enabled()),
                execution,
            };
            let components = self.components(&pipe, key, &req.cancel)?;
            if let Some(pin) = &decoded_adapter {
                pin.ensure_unchanged()?;
            }
            pipe.render(req, &components, carry.as_mut(), on_progress)?
        };
        if let Some(pin) = decoded_adapter {
            pin.ensure_unchanged()?;
        }
        let publication = if let Some(carry) = carry {
            candle_gen::residency::check_cancel(&req.cancel)?;
            let publication = carry.finish(&frames, &mut audio)?;
            candle_gen::residency::check_cancel(&req.cancel)?;
            publication
        } else {
            None
        };
        Ok((
            (
                GenerationOutput::Video { frames, fps, audio },
                pipe.nag_guided_steps(),
            ),
            publication,
        ))
    }
}

/// LTX-2.3 distilled video descriptor — two-stage rectified-flow (no CFG / negative prompt;
/// guidance is distilled in) with image/keyframe/ordered-replace-person/IC-LoRA clip conditioning. The denoise step count is
/// FIXED at [`NATIVE_STEPS`] (the baked
/// `STAGE1_SIGMAS` schedule); stage two always runs its fixed three-step `STAGE2_SIGMAS` refinement.
/// An explicit non-native `req.steps` is rejected in `validate` rather than silently ignored (sc-9027 /
/// F-043). Synchronized audio is produced (sc-5495, the joint video+audio streams); on-the-fly quant
/// remains deferred. AudioVideo projection adapters are supported through the shared additive adapter core.
/// Primary typed route declaration for Candle LTX-2.3 distilled (`SW-6979`, `REG-1`).
pub(crate) fn route_ltx_2_3() -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(descriptor, load)
        .with_footprint(component_footprint)
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_memory_runtime_facts(memory_strategy::runtime_facts)
        .with_memory_load_validation(memory_strategy::validate_load);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(memory_strategy::memory_execution());
    }

    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "ltx",
        backend: "candle",
        modality: Modality::Video,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "gemma3",
                    Some(TEXT_MAX_LENGTH as u32),
                )],
                encoder_contract: None,
                max_prompt_tokens: None,
                supports_caption_overflow_policy: false,
                // sc-18764 / R2: this crate has no `enhance` module on either checkpoint generation.
                supports_prompt_enhancement: false,
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::MultiReference,
                    ConditioningKind::Keyframe,
                    ConditioningKind::VideoClip,
                    ConditioningKind::ControlClip,
                ],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::menu_with_aliases(
                    candle_gen::curated_sampler_names(),
                    &["rectified-flow"],
                ),
                schedulers: vec![],
                guidance_methods: vec![],
                supports_guidance: false,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_driver(
                gen_core::FamilyDriverSpec::new(drivers::ltx_driver_support("candle_ltx_2_3"))
                    .with_nag(gen_core_ltx::nag::ltx_distilled_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("ltx_video_vae"),
                output_latent_space: Some(&candle_gen::gen_core::LTX_VIDEO_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: None,
                supports_diffusion_decoder: false,
                tiling_law: Some(&candle_gen::codecs::LTX_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["ltx_spatial_upsampler"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "ltx23-candle",
                "transformer",
                gen_core::adapter_routing::families::ltx_candle_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                supports_sequential_offload: true,
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["gemma3"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["ltx_av_dit"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Upsample,
                        ["ltx_spatial_upsampler"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["ltx_video_vae", "ltx_audio_vae", "ltx_vocoder"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::ltx_2_3_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            supported_family_extensions: vec![gen_core::FamilyExtensionKind::LtxContinuity],
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: SIZE_MULTIPLE,
            max_size: 1280,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: StepSupport::Exact(vec![NATIVE_STEPS]),
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(NATIVE_STEPS),
            guidance: None,
            sampler: Some("euler"),
            schedule: None,
            shift: None,
            strength: None,
            dimensions: Some((768, 512)),
            ..Default::default()
        },
        bindings,
    }
}

/// Primary typed route declaration for Candle LTX-2.5 split Gemma-4 bundle (`SW-6979`, `REG-1`).
pub(crate) fn route_ltx_2_5_for_variant(
    transformer_variant: TransformerVariant,
) -> gen_core::RouteRecord {
    let mut route = route_ltx_2_3();
    route.route_id = MODEL_25_ID;
    route
        .structure
        .supported_family_extensions
        .retain(|kind| *kind != gen_core::FamilyExtensionKind::LtxContinuity);
    route.structure.text_encoders.encoders = vec![gen_core::TextEncoderDeclaration::new(
        "gemma4",
        Some(TEXT_MAX_LENGTH as u32),
    )];
    route.structure.residency.lifetime_graph[0].components = vec!["gemma4"];
    route.structure.text_encoders.supports_prompt_enhancement = false;
    route.structure.adapters =
        gen_core::AdapterSurface::lora_only(gen_core::AdapterInstallPolicy::ForwardResidual)
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "ltx25-candle",
                "transformer",
                gen_core::adapter_routing::families::ltx_candle_alias_table(),
                true,
            ));
    route.structure.video = gen_core::VideoSurface {
        supports_auto_duration: true,
        supports_generated_keyframes: true,
    };
    route.structure.upsamplers.max_temporal_upsample_rounds = 2;
    route.structure.latent_codec.supports_diffusion_decoder = true;
    route.structure.latent_codec.tiling_law = Some(&candle_gen::codecs::LTX_DIFF_VAE_TILING_LAW);
    let driver = gen_core::FamilyDriverSpec::new(drivers::ltx_driver_support("candle_ltx_2_5"));
    // The distilled checkpoint has no CFG, so NAG is its only text guidance. The dev checkpoint's
    // fixed CFG + STG + modality guider cannot be turned off by a request: no NAG capability.
    route.structure.denoiser = gen_core::ModelBinding::family_driver(match transformer_variant {
        TransformerVariant::Distilled => {
            driver.with_nag(gen_core_ltx::nag::ltx_distilled_nag_capability())
        }
        TransformerVariant::Dev => driver,
    });
    route.structure.weight_plan.supported_quants = &[Quant::Q4, Quant::Q8];
    route.structure.weight_plan.plan = Some(crate::weight_plan::ltx_2_5_weight_plan());
    match transformer_variant {
        TransformerVariant::Distilled => {
            route.limits.supported_steps = StepSupport::Exact(vec![NATIVE_STEPS]);
            route.structure.conditioning.supports_negative_prompt = false;
            route.defaults.steps = Some(NATIVE_STEPS);
        }
        TransformerVariant::Dev => {
            route.limits.supported_steps = StepSupport::Exact(vec![30]);
            route.structure.conditioning.supports_negative_prompt = true;
            route.structure.sampling.samplers.clear();
            route.defaults.steps = Some(30);
            route.defaults.sampler = None;
        }
    }
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(descriptor_25, load_25)
        .with_footprint(memory_strategy_2_5::component_footprint)
        .with_snapshot_architecture(memory_strategy_2_5::snapshot_architecture_facts)
        .with_memory_runtime_facts(memory_strategy_2_5::runtime_facts)
        .with_checkpoint_variants(LTX_25_CHECKPOINT_VARIANTS);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(memory_strategy_2_5::LTX_2_5_DISTILLED_MEMORY_REGISTRATION)
            .with_memory_execution_registration(
                memory_strategy_2_5::ltx_2_5_distilled_memory_execution(),
            );
    }
    route.bindings = bindings;
    route.structure.memory_contract = Some(memory_strategy_2_5::memory_contract_spec());
    route
}

/// Both split-transformer checkpoints the LTX-2.5 route loads (SW-7523). The loader binds the
/// variant from the transformer's `variant` identity and returns that variant's descriptor, so the
/// export carries each one's capability surface: a consumer refuses NAG on `dev` (whose fixed
/// CFG + STG guider declares no NAG capability) before enqueue, from data rather than a model id.
const LTX_25_CHECKPOINT_VARIANTS: gen_core::RouteCheckpointVariants =
    gen_core::RouteCheckpointVariants {
        axis: gen_core_ltx::LTX_TRANSFORMER_VARIANT_AXIS,
        default: TransformerVariant::Distilled.id(),
        variants: &[
            gen_core::RouteCheckpointVariant {
                id: TransformerVariant::Distilled.id(),
                descriptor: descriptor_25,
            },
            gen_core::RouteCheckpointVariant {
                id: TransformerVariant::Dev.id(),
                descriptor: descriptor_25_dev,
            },
        ],
    };

/// Primary typed route declaration for Candle LTX-2.5 distilled (`SW-6979`, `REG-1`).
pub(crate) fn route_ltx_2_5() -> gen_core::RouteRecord {
    route_ltx_2_5_for_variant(TransformerVariant::Distilled)
}

/// Stable identity + advertised capabilities for LTX-2.3, computed from `route_ltx_2_3`.
pub fn descriptor() -> ModelDescriptor {
    route_ltx_2_3().compute_descriptor()
}

/// The ordinary Candle provider descriptor for LTX-2.5's split Gemma-4 bundle, computed from
/// `route_ltx_2_5`.
pub fn descriptor_25() -> ModelDescriptor {
    route_ltx_2_5().compute_descriptor()
}

/// The descriptor returned by an ordinary split-provider load after the transformer's safetensors
/// identity has been parsed.
fn descriptor_25_for_variant(transformer_variant: TransformerVariant) -> ModelDescriptor {
    route_ltx_2_5_for_variant(transformer_variant).compute_descriptor()
}

/// The descriptor of an LTX-2.5 split load whose transformer is the dev checkpoint.
fn descriptor_25_dev() -> ModelDescriptor {
    descriptor_25_for_variant(TransformerVariant::Dev)
}

/// The single full **dense bf16** LTX-2.3 checkpoint in `root` — the 22B model bundling DiT + VAE +
/// audio-VAE + vocoder + projection (not a LoRA / upscaler / fp8 variant). Handles both the base
/// `Lightricks/LTX-2.3` (`ltx-2.3-22b-distilled*.safetensors`) and full-model fine-tunes whose file is
/// named differently (e.g. the eros merge's `10Eros_v1_bf16.safetensors`, sc-5495): the snapshot may
/// carry several `.safetensors` (bf16 + fp8 variants), so prefer `distilled`, then a `bf16` dense file,
/// then the largest remaining — fp8/mixed are skipped (candle loads the bf16 weights).
///
/// **The single source of truth for which file the dense path loads** — [`Pipeline::ltx_checkpoint`]
/// mmaps it and [`component_footprint`] sizes it (sc-12397). Keeping the selection in one free function
/// is the whole point: the hosted `Lightricks/LTX-2.3` snapshot is ~146 GiB on disk against a ONE-file
/// load, so a consumer that sums the directory would over-predict by ~7x and refuse LTX on every GPU in
/// existence. Only this crate knows which file wins.
fn ltx_checkpoint_in(root: &Path) -> CResult<PathBuf> {
    let lname = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    let mut cands: Vec<PathBuf> = std::fs::read_dir(root)
        .map_err(|e| CandleError::Msg(format!("ltx: read snapshot dir: {e}")))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let name = lname(p);
            name.ends_with(".safetensors")
                && !name.contains("lora")
                && !name.contains("upscaler")
                && !name.contains("upsampler")
                && !name.contains("fp8")
                && !name.contains("mixed")
        })
        .collect();
    cands.sort();
    if cands.is_empty() {
        return Err(CandleError::Msg(format!(
            "ltx: no dense LTX-2.3 `.safetensors` checkpoint in {} (expected e.g. \
             `ltx-2.3-22b-distilled.safetensors` or a `*_bf16.safetensors` full-model fine-tune)",
            root.display()
        )));
    }
    if let Some(p) = cands.iter().find(|p| lname(p).contains("distilled")) {
        return Ok(p.clone());
    }
    if let Some(p) = cands.iter().find(|p| lname(p).contains("bf16")) {
        return Ok(p.clone());
    }
    // No name hint — the full dense model dwarfs any aux file, so take the largest.
    Ok(cands
        .into_iter()
        .max_by_key(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .expect("cands non-empty"))
}

/// Published filenames for the learned x2 LTX refinement checkpoint. The
/// converter stages the upstream name; the short name is the package-local
/// canonical form. A directory carrying both is ambiguous and rejected rather
/// than choosing one by incidental listing order.
const UPSAMPLER_FILENAMES: [&str; 2] = [
    "upsampler.safetensors",
    "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
];

/// Resolve the published learned refinement component. A `File` source is
/// exact; a directory source and ordinary snapshot accept either published
/// filename but fail closed when both are staged.
pub(crate) fn canonical_upsampler_file(path: &Path) -> CResult<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let matches = UPSAMPLER_FILENAMES
        .iter()
        .map(|name| path.join(name))
        .filter(|candidate| candidate.is_file())
        .collect::<Vec<_>>();
    match matches.as_slice() {
        [single] => Ok(single.clone()),
        [] => Err(CandleError::Msg(format!(
            "ltx requires the learned spatial upscaler — provide LoadSpec::components[\"spatial_upscaler\"] \
             as one of {} in a directory (looked in {})",
            UPSAMPLER_FILENAMES.join(", "),
            path.display()
        ))),
        _ => Err(CandleError::Msg(format!(
            "ltx spatial upscaler directory {} is ambiguous: found multiple published files ({})",
            path.display(),
            matches
                .iter()
                .map(|candidate| candidate.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))),
    }
}

fn spec_upsampler_file(spec: &LoadSpec, root: &Path) -> CResult<PathBuf> {
    match spec
        .components
        .get(gen_core::LTX_SPATIAL_UPSCALER_COMPONENT)
    {
        Some(WeightsSource::File(path)) | Some(WeightsSource::Dir(path)) => {
            canonical_upsampler_file(path)
        }
        None => canonical_upsampler_file(root),
    }
}

/// The Gemma-3-12B encoder snapshot dir for a `root` + the `LoadSpec::text_encoder` path (sc-8827):
/// the caller-supplied path wins; else the co-located `<root>/text_encoder`. Both are **passed-in**
/// paths (the override rides the spec; `root` is `LoadSpec::weights`) — as of sc-13749 there is no
/// environment side-channel and no HF-cache scan (epic 13657, the candle sibling of sc-13664): an
/// absent encoder is a load-time, actionable error naming the slot.
///
/// Shared by [`Pipeline::gemma_dir`] and [`component_footprint`] so the gate sizes the encoder the load
/// will actually read. Note this is the DENSE path's precedence; the packed tier resolves its Gemma via
/// [`tier::TierPaths::detect`] (the spec path, else the tier's sibling `gemma/`) — also passed-in paths
/// only. [`component_footprint`] mirrors that split rather than assuming one rule.
fn gemma_dir_for(root: &Path, gemma_override: Option<&Path>) -> CResult<PathBuf> {
    if let Some(p) = gemma_override {
        if !p.is_dir() {
            return Err(CandleError::Msg(format!(
                "ltx: LoadSpec text_encoder path is not a directory: {}",
                p.display()
            )));
        }
        return Ok(p.to_path_buf());
    }
    let colocated = root.join("text_encoder");
    if colocated.is_dir() {
        return Ok(colocated);
    }
    Err(CandleError::Msg(format!(
        "ltx requires the Gemma-3-12B text encoder — set LoadSpec::text_encoder to a \
         google/gemma-3-12b-it snapshot dir (or co-locate it at <root>/text_encoder, i.e. {}). It is \
         no longer auto-discovered from an environment variable or the HF cache.",
        colocated.display()
    )))
}

/// The snapshot root a `spec` loads from — a `Dir` as-is, a `File`'s parent (LTX is the one video
/// provider that accepts a single-file source). Mirrors [`load`].
fn spec_root(spec: &LoadSpec) -> PathBuf {
    match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(p) => p
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| p.clone()),
    }
}

/// The provider-owned per-component on-disk footprint (sc-12397, epic 1788) — the size of the exact
/// files a load will mmap, NOT a directory sum.
///
/// Lets a pre-load fit gate size an LTX job honestly. The consumer (`sceneworks-worker`'s candle video
/// VRAM gate) cannot compute this itself, and the gap is not marginal:
///  * **dense** — [`ltx_checkpoint_in`] picks ONE root file out of a snapshot that also ships
///    `fp8`/`mixed`/lora/upscaler siblings. Hosted `Lightricks/LTX-2.3` is ~146 GiB on disk against that
///    single-file load, so a directory sum refuses LTX on every GPU that exists.
///  * **packed tier** — the load reads 5 files (`transformer` + `connector` + `vae_decoder` +
///    `vae_encoder` + learned `upsampler`); the encoder is required by every advertised
///    video-conditioning lane and the upsampler by every render.
///
/// Mapping onto [`PerComponentBytes`]' three slots: `text_encoder` = the Gemma-3-12B encoder (a
/// SEPARATE ~24 GB snapshot that is not under the weights root — omitting it would under-count by more
/// than the DiT). `dit` = the transformer, plus the connector on the tier path. `vae` = the tier's
/// `vae_decoder`; on the dense path it is **0** because the VAE is bundled inside the one checkpoint
/// already counted in `dit` — the slots are a partition of the load, never double-counted.
///
/// A component that cannot be resolved contributes `0` rather than erroring: the footprint is a pre-load
/// ADMISSION signal, and reporting no signal (⇒ the caller admits) is safer than refusing a job over an
/// unreadable path. `load_components` reports the real error moments later. In particular a dense
/// snapshot with no resolvable checkpoint, or an absent Gemma dir (no `LoadSpec::text_encoder` and no
/// `<root>/text_encoder` — not an error at gate time), simply reads 0.
pub(crate) fn component_footprint(spec: &LoadSpec) -> gen_core::Result<PerComponentBytes> {
    let root = spec_root(spec);
    let gemma_override = spec.text_encoder.as_ref().map(|src| match src {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.clone(),
    });
    // The tier path resolves Gemma through `TierPaths` (spec path, else the sibling `gemma/`); the dense
    // path through `gemma_dir_for` (spec path, else `<root>/text_encoder`). Follow whichever applies.
    if let Some(paths) = tier::TierPaths::detect(&root, gemma_override.as_deref()) {
        let tier_file = |name: &str| gen_core::safetensors_path_bytes(paths.tier_dir.join(name));
        return Ok(PerComponentBytes {
            text_encoder: gen_core::safetensors_path_bytes(&paths.gemma_dir),
            dit: tier_file("transformer.safetensors")
                + tier_file("connector.safetensors")
                + spec_upsampler_file(spec, &paths.tier_dir)
                    .map(gen_core::safetensors_path_bytes)
                    .unwrap_or(0),
            vae: tier_file("vae_decoder.safetensors")
                + tier_file("vae_encoder.safetensors")
                + tier_file("audio_vae.safetensors")
                + tier_file("vocoder.safetensors"),
        });
    }
    Ok(PerComponentBytes {
        text_encoder: gemma_dir_for(&root, gemma_override.as_deref())
            .map(gen_core::safetensors_path_bytes)
            .unwrap_or(0),
        // The one dense checkpoint bundles DiT + VAE + audio-VAE + vocoder + projection.
        dit: ltx_checkpoint_in(&root)
            .map(gen_core::safetensors_path_bytes)
            .unwrap_or(0)
            + spec_upsampler_file(spec, &root)
                .map(gen_core::safetensors_path_bytes)
                .unwrap_or(0),
        vae: 0,
    })
}

/// Construct a lazy candle LTX-2.3 generator. `spec.weights` is an LTX-2.3 snapshot dir (the
/// `ltx-2.3-22b-distilled.safetensors` checkpoint); the Gemma encoder is provisioned by the caller via
/// the `LoadSpec::text_encoder` slot (or co-located at `<root>/text_encoder`) — no env / HF-cache scan
/// (sc-13749). LoRA and stamped/third-party LoKr adapters apply to the AudioVideo projection surface;
/// on-the-fly quantization remains unsupported. Request-side image/keyframe/clip conditioning uses the VAE
/// encoder bundled in the dense checkpoint or the packed tier's `vae_encoder.safetensors`.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(p) => p
            .parent()
            .map(|d| d.to_path_buf())
            .unwrap_or_else(|| p.clone()),
    };
    // Named-component contract (sc-13658/sc-13749): `spatial_upscaler` is the sole optional LTX
    // `LoadSpec::components` key; its Gemma TE rides the typed `text_encoder` slot, and there is no
    // uncensored/amoral enhancer variant (the mlx-only `uncensored_enhancer`). Unknown component keys
    // are rejected up front as `Unsupported`.
    gen_core::reject_unknown_components(
        spec,
        &[gen_core::LTX_SPATIAL_UPSCALER_COMPONENT],
        MODEL_ID,
    )?;
    // Layout gate (sc-18757): which LTX generation this checkpoint holds is decided by its declared
    // `model_version` — NOT by which files are present and NOT by their names. This engine implements
    // the LTX-2.3 all-in-one component set; an LTX-2.5 split bundle carries a different DiT, a Gemma 4
    // text encoder and a diffusion VAE, so it is refused here, by version, with the version named.
    // Without this gate a 2.5 tree fell through to `ltx_checkpoint_in`, which picks a file by NAME and
    // would have handed the 2.5 transformer to the 2.3 loader. `crate::bundle` resolves the split
    // layout for the engine that implements it.
    let layout_probe = match &spec.weights {
        WeightsSource::File(p) => p.clone(),
        WeightsSource::Dir(_) => root.clone(),
    };
    let declared_version = bundle::declared_model_version(&layout_probe)?;
    if gen_core_ltx::ltx_checkpoint::layout_for_declared_version(declared_version.as_deref())
        == LtxCheckpointLayout::Split
    {
        return Err(gen_core::Error::Unsupported(format!(
            "ltx_2_3_distilled: {} declares model_version {:?}, which ships as a split-component \
             bundle (per-component transformer / text encoder / video VAE / audio VAE / duration \
             head / latent upsamplers, each with its own config). This engine loads the all-in-one \
             LTX-2.3 layout only.",
            layout_probe.display(),
            declared_version.unwrap_or_default(),
        )));
    }
    if let Some(quant) = spec.quantize {
        if !matches!(quant, Quant::Q4 | Quant::Q8) {
            return Err(gen_core::Error::Unsupported(
                "candle ltx supports only pre-packed q4/q8 tiers".into(),
            ));
        }
        let paths = tier::TierPaths::detect(&root, None).ok_or_else(|| {
            gen_core::Error::Unsupported(
                "candle ltx quantization requires a pre-packed tier".into(),
            )
        })?;
        let packed = paths.packed_config()?;
        if packed.bits != quant.bits() || packed.group_size as usize != quant::GROUP_SIZE {
            return Err(gen_core::Error::Unsupported(
                "candle ltx requested quantization disagrees with the packed tier".into(),
            ));
        }
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle ltx video conditioning is request-side and does not consume ControlNet/IP-Adapter weight slots"
                .into(),
        ));
    }
    // sc-8827/sc-13749: the Gemma encoder location rides the spec (`LoadSpec::text_encoder`); `None`
    // falls back to the co-located `<root>/text_encoder` in `gemma_dir` (no env / HF-cache scan).
    let gemma_override = spec.text_encoder.as_ref().map(|src| match src {
        WeightsSource::Dir(p) | WeightsSource::File(p) => p.clone(),
    });
    let upsampler_override = spec
        .components
        .get(gen_core::LTX_SPATIAL_UPSCALER_COMPONENT)
        .map(|src| match src {
            WeightsSource::Dir(p) | WeightsSource::File(p) => p.clone(),
        });
    #[cfg(feature = "cuda")]
    let (memory_strategy, memory_tier) = match memory_strategy::contract_for_loaded(spec)? {
        Some((contract, tier)) => (Some(contract), Some(tier)),
        None => (None, None),
    };
    #[cfg(not(feature = "cuda"))]
    let (memory_strategy, memory_tier) = (None, None);
    let device = candle_gen::default_device()?;
    Ok(Box::new(LtxGenerator {
        descriptor: descriptor(),
        load_spec: spec.clone(),
        carry_weights: Mutex::new(None),
        root,
        device,
        gemma_override,
        upsampler_override,
        adapters: spec.adapters.clone(),
        offload_policy: spec.offload_policy,
        memory_strategy,
        memory_tier,
        components: Mutex::new(None),
    }))
}

/// Lazy LTX-2.5 split-bundle provider.  Metadata/configuration is resolved at ordinary catalog
/// load time; multi-gigabyte tensors remain request-scoped in the existing LTX renderer.
pub struct Ltx25Generator {
    descriptor: ModelDescriptor,
    bundle: LtxBundle,
    device: Device,
    use_diffusion_decoder: bool,
    /// Bound from split-transformer metadata or the exact promoted production identity, then
    /// re-threaded through the request-local pipeline materializer.
    transformer_variant: TransformerVariant,
    /// Exact selected source mode; retained by the ordinary provider so a later load cannot
    /// silently report q4/bf16 after a distinct selector was requested.
    quant_mode: Ltx25QuantMode,
    /// Selected LoRA stack retained through the lazy provider boundary and installed while the
    /// request-scoped split transformer is materialised.
    adapters: Vec<AdapterSpec>,
    offload_policy: gen_core::OffloadPolicy,
    /// Exact loaded-route declaration and numeric tier. CUDA installs these from the same
    /// `LoadSpec` that selected the component bundle; non-CUDA builds expose no executable ladder.
    memory_strategy: Option<gen_core::MemoryProviderContract>,
    memory_tier: Option<gen_core::MemoryNumericTier>,
    /// Request-local transformer controls are part of the cache identity. Reusing components from
    /// a prior resident/windowed request would otherwise truthfully validate a rung and then run the
    /// wrong loader.
    components: Mutex<Option<(LtxComponentsKey, Components)>>,
}

/// Load the split LTX-2.5 route through the standard generator registry.  The selected decoder is
/// intentional: staging `diffusion_video_vae` selects DiffVAE; otherwise the conv decoder is used.
pub fn load_25(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let quant_mode = Ltx25QuantMode::from_load_spec(spec)?;
    let device = candle_gen::default_device()?;
    let gpu = Ltx25GpuGeneration::from_device(&device)?;
    // Preserve the cheap fail-closed boundary: while no reviewed receipt exists, advanced modes are
    // refused before even resolving a bundle. Once a receipt is deliberately compiled in, the full
    // variant + live runtime identity comparison below becomes mandatory.
    if quant_eval::ACCEPTED_MEASUREMENT_RECEIPTS.is_empty() {
        if let Ltx25QuantAdmission::Refused { reason } = quant_eval::admit(
            quant_mode,
            gpu,
            TransformerVariant::Distilled,
            None,
            quant_eval::ACCEPTED_MEASUREMENT_RECEIPTS.as_slice(),
        ) {
            return Err(gen_core::Error::Unsupported(reason));
        }
    }
    if matches!(
        quant_mode,
        Ltx25QuantMode::Int8ConvRot | Ltx25QuantMode::Nvfp4
    ) {
        let mut matches = Vec::new();
        let mut errors = Vec::new();
        for accepted in quant_eval::ACCEPTED_MEASUREMENT_RECEIPTS
            .iter()
            .filter(|accepted| {
                accepted.receipt.mode == quant_mode && accepted.receipt.gpu_generation == gpu
            })
        {
            let candidate = (|| {
                let staged = quant_eval::stage_public_runtime_spec(spec, &accepted.runtime)?;
                let resolved = bundle::resolve_split_bundle(&staged)?;
                let variant = TransformerVariant::from_bundle_with_binding(
                    &resolved,
                    accepted.receipt.transformer_variant,
                )
                .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
                bundle::assert_bf16_text_encoder(&resolved)?;
                let bound =
                    quant_eval::bind_public_runtime_spec(&staged, &resolved, &accepted.runtime)?;
                Ok::<_, gen_core::Error>((accepted, bound, resolved, variant))
            })();
            match candidate {
                Ok(candidate) => matches.push(candidate),
                Err(error) => errors.push(error.to_string()),
            }
        }
        if matches.len() != 1 {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_25_ID}: advanced public runtime must match exactly one reviewed variant/bundle/text-encoder binding; matches={} errors={errors:?}",
                matches.len()
            )));
        }
        let (accepted, bound_spec, resolved, transformer_variant) = matches.remove(0);
        let runtime_identity = quant_eval::runtime_identity_from_bundle(
            &bound_spec,
            &resolved,
            quant_mode,
            transformer_variant,
            &accepted.runtime,
        )?;
        match quant_eval::admit(
            quant_mode,
            gpu,
            transformer_variant,
            Some(&runtime_identity),
            quant_eval::ACCEPTED_MEASUREMENT_RECEIPTS.as_slice(),
        ) {
            Ltx25QuantAdmission::Admitted => {}
            Ltx25QuantAdmission::Refused { reason } => {
                return Err(gen_core::Error::Unsupported(reason));
            }
        }
        return load_25_selected(&bound_spec, quant_mode, transformer_variant, device);
    }

    let resolved = bundle::resolve_split_bundle(spec)?;
    let transformer_variant = TransformerVariant::from_bundle(&resolved)
        .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    match quant_eval::admit(
        quant_mode,
        gpu,
        transformer_variant,
        None,
        quant_eval::ACCEPTED_MEASUREMENT_RECEIPTS.as_slice(),
    ) {
        Ltx25QuantAdmission::Admitted => {}
        Ltx25QuantAdmission::Refused { reason } => {
            return Err(gen_core::Error::Unsupported(reason));
        }
    }
    load_25_selected(spec, quant_mode, transformer_variant, device)
}

/// The only admission bypass in this crate. It is compiled solely for the terminal controller,
/// verifies the immutable case against the physically bound GPU, and is never registered in the
/// catalog. This lets the campaign produce the evidence that production admission requires without
/// turning the evidence tool into an ordinary generator route.
#[cfg(feature = "terminal-quant-measurement")]
fn load_25_for_terminal_measurement(
    spec: &LoadSpec,
    case: &quant_eval::Ltx25QuantMeasurementCase,
) -> gen_core::Result<Box<dyn Generator>> {
    let device = candle_gen::default_device()?;
    let observed_gpu = Ltx25GpuGeneration::from_device(&device)?;
    if observed_gpu != case.gpu {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_25_ID}: terminal case {} requires {}, but the bound device is {}",
            case.id,
            case.gpu.id(),
            observed_gpu.id(),
        )));
    }
    let resolved = bundle::resolve_split_bundle(spec)?;
    let observed_variant =
        TransformerVariant::from_bundle_with_binding(&resolved, case.transformer_variant)
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    if observed_variant != case.transformer_variant {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_25_ID}: terminal case {} requires transformer variant {}, bundle declares {}",
            case.id,
            case.transformer_variant.id(),
            observed_variant.id()
        )));
    }
    if matches!(
        case.mode,
        Ltx25QuantMode::Int8ConvRot | Ltx25QuantMode::Nvfp4
    ) {
        bundle::assert_bf16_text_encoder(&resolved)?;
    }
    load_25_selected(spec, case.mode, observed_variant, device)
}

fn load_25_selected(
    spec: &LoadSpec,
    quant_mode: Ltx25QuantMode,
    transformer_variant: TransformerVariant,
    device: Device,
) -> gen_core::Result<Box<dyn Generator>> {
    let known = bundle::split_component_ids();
    gen_core::reject_unknown_components(spec, &known, MODEL_25_ID)?;
    let resolved = bundle::resolve_split_bundle(spec)?;
    if resolved.layout() != LtxCheckpointLayout::Split {
        return Err(gen_core::Error::Msg(format!(
            "ltx_2_5_distilled: expected an LTX-2.5 split-component bundle, got {}",
            resolved.layout().id()
        )));
    }
    let transformer_variant =
        TransformerVariant::from_bundle_with_binding(&resolved, transformer_variant)
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    bundle::assert_gemma_version(&resolved)?;
    let use_diffusion_decoder = spec
        .components
        .contains_key(LtxComponent::DiffusionVideoVae.id());
    // Validate every production component/config now.  The actual constructors are deliberately
    // deferred until generation so normal provider/catalog construction is weights-free.
    let pipe = Pipeline::load_split(
        resolved.clone(),
        &Device::Cpu,
        use_diffusion_decoder,
        quant_mode,
        transformer_variant,
    )?;
    resolved.require(LtxComponent::DurationHead)?;
    resolved.require(LtxComponent::TemporalUpsampler)?;
    drop(pipe);
    #[cfg(feature = "cuda")]
    let (memory_strategy, memory_tier) = {
        let (contract, tier) = memory_strategy_2_5::contract_for_loaded(spec, &resolved)?;
        (Some(contract), Some(tier))
    };
    #[cfg(not(feature = "cuda"))]
    let (memory_strategy, memory_tier) = (None, None);
    Ok(Box::new(Ltx25Generator {
        descriptor: descriptor_25_for_variant(transformer_variant),
        bundle: resolved,
        device,
        use_diffusion_decoder,
        transformer_variant,
        quant_mode,
        adapters: spec.adapters.clone(),
        offload_policy: spec.offload_policy,
        memory_strategy,
        memory_tier,
        components: Mutex::new(None),
    }))
}

impl Generator for Ltx25Generator {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_ltx_request(
            MODEL_25_ID,
            &self.descriptor.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx25,
            self.transformer_variant,
            self.descriptor.capabilities.max_temporal_upsample_rounds > 0,
            req,
        )?;
        memory_strategy_2_5::transformer_execution(
            req,
            self.memory_strategy.as_ref(),
            self.use_diffusion_decoder,
        )?;
        Ok(())
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        ltx_nag_workspace_bytes(
            &self.descriptor.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx25,
            self.transformer_variant,
            self.descriptor.capabilities.max_temporal_upsample_rounds > 0,
            req,
        )
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let (out, step_cache) = candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        });
        let (out, nag_steps) = out?;
        let mut report = gen_core::GenerationReport::from_output(out);
        report.step_cache = step_cache;
        report.nag = nag_execution_report(&self.descriptor, req, nag_steps)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        capture_ltx_execution(
            self.descriptor(),
            req,
            on_progress,
            self.adapters.len(),
            |on_progress| {
                self.generate_with_report(req, on_progress)
                    .map(|report| (report, None))
            },
        )
        .map(|(completed, _)| completed)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        candle_gen::step_cache::with_step_cache(req.step_cache, || {
            self.generate_inner(req, on_progress)
        })
        .0
        .map(|(out, _)| out)
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return if context.selection.strategy == gen_core::MemoryStrategy::Resident {
                gen_core::MemorySafetyDecision::Accept
            } else {
                gen_core::MemorySafetyDecision::Reject {
                    reason: format!(
                        "{MODEL_25_ID}: loaded route has no CUDA memory-strategy contract"
                    ),
                }
            };
        };
        let overlay = gen_core::adapter_stack_identity(&self.adapters);
        memory_strategy_2_5::safety_check(contract, tier, overlay.as_deref(), context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let (Some(contract), Some(tier)) = (self.memory_strategy.as_ref(), self.memory_tier) else {
            return Ok(None);
        };
        let overlay = gen_core::adapter_stack_identity(&self.adapters);
        memory_strategy_2_5::prepare_execution(
            contract,
            tier,
            overlay.as_deref(),
            self.device.clone(),
            context,
        )
    }
}

impl Ltx25Generator {
    fn generate_inner(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<(GenerationOutput, u32)> {
        self.validate(req)?;
        let pipe = Pipeline::load_split(
            self.bundle.clone(),
            &self.device,
            self.use_diffusion_decoder,
            self.quant_mode,
            self.transformer_variant,
        )?;
        let execution = memory_strategy_2_5::transformer_execution(
            req,
            self.memory_strategy.as_ref(),
            self.use_diffusion_decoder,
        )?;
        let stage_residency = self.offload_policy == gen_core::OffloadPolicy::Sequential
            || req.memory.as_ref().is_some_and(|m| m.stage_residency);
        let (frames, fps, audio) = if stage_residency {
            // Release any previously cached resident components before staged execution so Gemma-4
            // TE and AvDiT never coexist in device memory.
            if candle_gen::lock_recover(&self.components).take().is_some() {
                pipe.sync_device()?;
            }
            pipe.render_staged(req, &self.adapters, execution, None, on_progress)?
        } else {
            let mut slot = candle_gen::lock_recover(&self.components);
            let key = LtxComponentsKey {
                with_vae_encoder: needs_ltx_vae_encoder(req),
                decoded_adapter: None,
                carry_weights: None,
                muted_carry: false,
                execution,
            };
            if slot
                .as_ref()
                .is_none_or(|(cached_key, _)| *cached_key != key)
            {
                if self.transformer_variant.is_dev() {
                    candle_gen::residency::check_cancel(&req.cancel)?;
                }
                if slot.take().is_some() {
                    pipe.sync_device()?;
                }
                let components = pipe.load_components_split(
                    &self.adapters,
                    key.with_vae_encoder,
                    execution,
                    &req.cancel,
                )?;
                if self.transformer_variant.is_dev() {
                    candle_gen::residency::check_cancel(&req.cancel)?;
                }
                *slot = Some((key, components));
            }
            let components = slot.as_ref().expect("split components populated").1.clone();
            drop(slot);
            pipe.render(req, &components, None, on_progress)?
        };
        Ok((
            GenerationOutput::Video { frames, fps, audio },
            pipe.nag_guided_steps(),
        ))
    }
}

/// Add the Candle LTX generator and trainer to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_ltx_2_3())
        .register_route(route_ltx_2_5())
        .register_trainer(training::TRAINER_REGISTRATION)
        .register_trainer(training::TRAINER_REGISTRATION_25)
}

/// Register the weights-free Candle/CUDA LTX-2.3 q4 I2V and LTX-2.5 BF16/Q4 memory surfaces
/// without requiring CUDA or weights.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::memory_execution())
        .register_memory_strategy(memory_strategy_2_5::LTX_2_5_DISTILLED_MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy_2_5::ltx_2_5_distilled_memory_execution())
}

/// Build the complete explicit Candle LTX provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 2);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
    }
}

/// Resolve the load-bearing VAE geometry for a Candle LTX generator id.
pub fn vae_tiling(provider_id: &str) -> Option<candle_gen::gen_core::tiling::VaeTiling> {
    (provider_id == MODEL_ID || provider_id == MODEL_25_ID).then_some(VAE_TILING)
}

/// Resolve the provider-owned conservative VAE decode working-set peak for an LTX generator id.
pub fn conservative_video_decode_memory_profile(
    provider_id: &str,
    width: u32,
    height: u32,
    frames: u32,
) -> Option<candle_gen::VideoDecodeMemoryProfile> {
    vae_tiling(provider_id)?;
    vae::conservative_video_decode_memory_profile(width, height, frames)
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let generators: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        let trainers: Vec<String> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(generators, ["ltx_2_3_distilled", "ltx_2_5_distilled"]);
        assert_eq!(trainers, ["ltx_2_3", "ltx_2_5_distilled"]);
    }

    #[test]
    fn weights_free_catalog_reaches_both_memory_registrations_and_behaviors() {
        let mut r23 = super::route_ltx_2_3();
        r23.bindings.memory = Default::default();
        let mut r25 = super::route_ltx_2_5();
        r25.bindings.memory = Default::default();
        let registry = super::register_memory_contract_surfaces(
            candle_gen::gen_core::ProviderRegistryBuilder::new()
                .register_route(r23)
                .register_route(r25),
        )
        .build()
        .unwrap();
        let memory_ids: Vec<_> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        let execution_ids: Vec<_> = registry
            .memory_execution_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        let surface_ids: std::collections::BTreeSet<_> = registry
            .memory_contract_surfaces()
            .expect("route-derived LTX surfaces build")
            .into_iter()
            .map(|surface| surface.contract.provider_id)
            .collect();
        assert_eq!(memory_ids, [super::MODEL_ID, super::MODEL_25_ID]);
        for id in &memory_ids {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "expected route '{id}' to derive memory contract"
            );
        }
        assert_eq!(execution_ids, [super::MODEL_ID, super::MODEL_25_ID]);
        assert_eq!(
            surface_ids,
            [super::MODEL_ID.to_owned(), super::MODEL_25_ID.to_owned()]
                .into_iter()
                .collect()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use candle_gen::gen_core::generator::ExecutionIdentity;

    struct ReportFixture(ModelDescriptor);

    impl Generator for ReportFixture {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }

        fn validate(&self, _req: &GenerationRequest) -> gen_core::Result<()> {
            Ok(())
        }

        fn generate(
            &self,
            _req: &GenerationRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<GenerationOutput> {
            // A completed video-shaped output with observations, without model execution.
            candle_gen::execution::rng_scheme("ltx-report-fixture");
            candle_gen::execution::draw("initial_noise", 7, 0);
            candle_gen::execution::without_schedule("distilled", "single-step", "flow");
            candle_gen::execution::policy("decoder", serde_json::json!("mock"));
            candle_gen::execution::runtime(&Device::Cpu, DType::F32);
            Ok(GenerationOutput::Video {
                frames: vec![Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                fps: 1,
                audio: None,
            })
        }
    }

    #[test]
    fn both_ltx_report_routes_refuse_unobserved_adapters_but_allow_clean_attempts() {
        for descriptor in [descriptor(), descriptor_25()] {
            let fixture = ReportFixture(descriptor);
            let request = GenerationRequest::default();
            let run = |count| {
                capture_ltx_execution(
                    fixture.descriptor(),
                    &request,
                    &mut |_| {},
                    count,
                    |progress| {
                        fixture
                            .generate_with_report(&request, progress)
                            .map(|report| (report, None))
                    },
                )
            };
            let (clean, _) = run(0).unwrap();
            assert!(matches!(
                clean.execution,
                ExecutionIdentity::Resolved { .. }
            ));
            for count in [1, 2] {
                let (adapted, _) = run(count).unwrap();
                let ExecutionIdentity::Unavailable { reason } = adapted.execution else {
                    panic!("selected adapters must refuse a completed resolved identity")
                };
                assert_eq!(reason.code, "candle_execution_observation_incomplete");
                assert!(reason
                    .missing_facts
                    .iter()
                    .any(|fact| fact.contains(&format!(
                        "selected adapter count {count} cannot attest the applied stack"
                    ))));
            }
        }
    }

    fn pending_fixture(
        sink: gen_core::ltx_continuity::LtxCarrySink,
        cancel: gen_core::CancelFlag,
    ) -> (GenerationRequest, LtxCarryPublication) {
        use gen_core::ltx_continuity::{LtxCarryCapture, LtxCarryStageBuffers, LtxContinuity};
        let geometry = LtxCarryGeometry {
            width: 64,
            height: 64,
            frames: 1,
            fps: 24,
        };
        let mut req = GenerationRequest {
            width: geometry.width,
            height: geometry.height,
            frames: Some(geometry.frames as u32),
            fps: Some(geometry.fps),
            video_mode: Some("no_audio".into()),
            cancel,
            ..Default::default()
        };
        req.extensions.ltx_mut().continuity = Some(LtxContinuity {
            capture: Some(LtxCarryCapture {
                tail_frames: 1,
                head_frames: None,
                sink,
            }),
            ..Default::default()
        });
        let plan = LtxCarryPlan::build(
            &req,
            gen_core_ltx::LtxModelFamily::Ltx23,
            gen_core_ltx::LtxVariant::Distilled,
            geometry,
        )
        .unwrap()
        .unwrap();
        let stages = LtxCarryStage::ALL.map(|stage| {
            let n = geometry.video_plane_values(stage).unwrap();
            LtxCarryStageBuffers {
                video_tail: vec![1.0; n],
                scene: Arc::new(vec![1.0; n]),
                ..Default::default()
            }
        });
        (req, plan.prepare_capture([7; 32], 17, stages).unwrap())
    }

    #[test]
    fn carry_is_discarded_when_canceled_before_publication() {
        use gen_core::ltx_continuity::LtxCarrySink;
        for cancel_during_capture in [true, false] {
            let fixture = ReportFixture(descriptor());
            let sink = LtxCarrySink::new(|_| panic!("a canceled attempt must not publish"));
            let (req, publication) = pending_fixture(sink, gen_core::CancelFlag::default());
            let captured =
                capture_ltx_execution(fixture.descriptor(), &req, &mut |_| {}, 0, |progress| {
                    let report = fixture.generate_with_report(&req, progress)?;
                    if cancel_during_capture {
                        req.cancel.cancel();
                    }
                    Ok((report, Some(publication)))
                });
            if !cancel_during_capture {
                assert!(captured.is_ok(), "the cancellation follows report capture");
                req.cancel.cancel();
            }
            let result = captured.and_then(|completed| publish_carry(&req, completed));
            assert!(matches!(result, Err(gen_core::Error::Canceled)));
        }
    }

    #[test]
    fn carry_sink_cancellation_does_not_undo_a_completed_report() {
        use gen_core::ltx_continuity::LtxCarrySink;
        use std::sync::atomic::AtomicUsize;

        let fixture = ReportFixture(descriptor());
        let calls = Arc::new(AtomicUsize::new(0));
        let cancel = gen_core::CancelFlag::default();
        let sink = {
            let calls = Arc::clone(&calls);
            let cancel = cancel.clone();
            LtxCarrySink::new(move |state| {
                assert_eq!(state.metadata().sampling.seed, 17);
                calls.fetch_add(1, Ordering::Relaxed);
                cancel.cancel();
            })
        };
        let (req, publication) = pending_fixture(sink, cancel);
        let captured =
            capture_ltx_execution(fixture.descriptor(), &req, &mut |_| {}, 0, |progress| {
                Ok((
                    fixture.generate_with_report(&req, progress)?,
                    Some(publication),
                ))
            })
            .expect("execution report completes before publication");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let completed = publish_carry(&req, captured).expect("publication is the last boundary");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(req.cancel.is_cancelled());
        assert!(matches!(
            completed.generation.output,
            Some(GenerationOutput::Video { .. })
        ));
    }

    fn function_body<'a>(source: &'a str, name: &str) -> &'a str {
        let start = source
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("lib.rs no longer defines `{name}`"));
        let open = source[start..]
            .find('{')
            .map(|offset| start + offset)
            .expect("function has an opening brace");
        let mut depth = 0usize;
        for (offset, ch) in source[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &source[start..=open + offset];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced braces while slicing `{name}`")
    }

    #[test]
    fn ltx25_ordinary_provider_validation_enforces_declared_geometry_and_closed_axes() {
        let generator = Ltx25Generator {
            descriptor: descriptor_25(),
            // Validation is deliberately independent of tensor construction; this is the ordinary
            // provider object the catalog returns after its split-bundle load gate.
            bundle: LtxBundleBuilder::new()
                .build()
                .expect("empty validation-only bundle"),
            device: Device::Cpu,
            use_diffusion_decoder: false,
            transformer_variant: TransformerVariant::Distilled,
            quant_mode: Ltx25QuantMode::Bf16,
            adapters: Vec::new(),
            offload_policy: gen_core::OffloadPolicy::Resident,
            memory_strategy: None,
            memory_tier: None,
            components: Mutex::new(None),
        };
        let request = GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            ..Default::default()
        };
        Generator::validate(&generator, &request).expect("64px / 1+8*k must pass");

        let mut bad_width = request.clone();
        bad_width.width = 672; // divisible by 32 but not the two-stage 64px provider stride.
        assert!(Generator::validate(&generator, &bad_width)
            .unwrap_err()
            .to_string()
            .contains("multiples of 64"));

        let mut bad_frames = request.clone();
        bad_frames.frames = Some(16);
        assert!(Generator::validate(&generator, &bad_frames)
            .unwrap_err()
            .to_string()
            .contains("frames"));

        let mut dfr = request.clone();
        dfr.extensions.ltx_mut().num_generated_keyframes = Some(1);
        Generator::validate(&generator, &dfr).expect("declared generated-keyframe axis must pass");
        let mut temporal = request;
        temporal.extensions.ltx_mut().temporal_upsample_rounds = Some(2);
        Generator::validate(&generator, &temporal).expect("declared temporal-DFR axis must pass");

        assert!(generator.descriptor.capabilities.supports_diffusion_decoder);
        assert_eq!(
            generator.descriptor.capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8],
            "both released packed tiers are catalog surface; unmeasured nvfp4 stays out"
        );
    }

    fn weights_free_ltx25_generator(variant: TransformerVariant) -> Ltx25Generator {
        Ltx25Generator {
            descriptor: descriptor_25_for_variant(variant),
            bundle: LtxBundleBuilder::new()
                .build()
                .expect("empty validation-only bundle"),
            device: Device::Cpu,
            use_diffusion_decoder: false,
            transformer_variant: variant,
            quant_mode: Ltx25QuantMode::Bf16,
            adapters: Vec::new(),
            offload_policy: gen_core::OffloadPolicy::Resident,
            memory_strategy: None,
            memory_tier: None,
            components: Mutex::new(None),
        }
    }

    #[test]
    fn distilled_routes_declare_nag_and_the_dev_guider_refuses_it_typed() {
        let nag_request = |phi: f32| GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "static, blurry".into(),
                    phi,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let on = nag_request(4.0);
        let expected = Some(gen_core_ltx::nag::ltx_distilled_nag_capability());
        // LTX-2.3 and LTX-2.5 distilled: CFG-free, NAG declared, admitted and receipted.
        for descriptor in [descriptor(), descriptor_25()] {
            assert_eq!(descriptor.capabilities.nag, expected);
            assert!(descriptor.capabilities.resolve_nag(&on).unwrap().is_some());
            assert_eq!(
                nag_execution_report(&descriptor, &on, 11)
                    .unwrap()
                    .unwrap()
                    .active_steps,
                11
            );
            // phi 0 is the exact bypass: no receipt; a render that guided nothing has none either.
            assert!(nag_execution_report(&descriptor, &nag_request(0.0), 11)
                .unwrap()
                .is_none());
            assert!(nag_execution_report(&descriptor, &on, 0).unwrap().is_none());
            // CFG stays refused (the route reads no guidance), with or without NAG.
            let cfg = GenerationRequest {
                guidance: Some(3.0),
                ..on.clone()
            };
            assert!(descriptor
                .capabilities
                .validate_request(MODEL_25_ID, &cfg)
                .is_err());
            // PAG cannot run alongside NAG.
            let mut pag = on.clone();
            pag.features.pag = Some(gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(descriptor.capabilities.resolve_nag(&pag).is_err());
        }
        let distilled = weights_free_ltx25_generator(TransformerVariant::Distilled);
        distilled.validate(&on).unwrap();
        distilled.validate(&nag_request(0.0)).unwrap();

        // LTX-2.5 dev: no capability, and a typed refusal naming the fixed guider.
        let dev = weights_free_ltx25_generator(TransformerVariant::Dev);
        assert_eq!(dev.descriptor.capabilities.nag, None);
        let dev_on = GenerationRequest {
            steps: Some(30),
            ..on.clone()
        };
        match dev.validate(&dev_on) {
            Err(gen_core::Error::Unsupported(message)) => {
                assert_eq!(message, LTX_DEV_NAG_REFUSAL)
            }
            other => panic!("dev NAG must refuse typed, got {other:?}"),
        }
        // A bypassed NAG block is not a NAG request: the dev route still accepts it.
        dev.validate(&GenerationRequest {
            steps: Some(30),
            ..nag_request(0.0)
        })
        .unwrap();
    }

    /// SW-7523: the exported LTX-2.5 route declares, per transformer checkpoint, the capability
    /// surface the loaded provider serves, so a consumer refuses NAG on `dev` before enqueue.
    #[test]
    fn ltx25_export_declares_nag_per_transformer_variant() {
        let route = route_ltx_2_5();
        assert!(
            gen_core::route_record_conformance_errors(&route).is_empty(),
            "{:?}",
            gen_core::route_record_conformance_errors(&route)
        );
        let exported = gen_core::export::ExportedRouteV2::from_route_record(&route, None, false);
        let variants = exported
            .checkpoint_variants
            .as_ref()
            .expect("the LTX-2.5 route exports its transformer variants");
        assert_eq!(variants.axis, gen_core_ltx::LTX_TRANSFORMER_VARIANT_AXIS);
        assert_eq!(variants.axis, "transformer_variant");
        assert_eq!(variants.default, "distilled");
        assert_eq!(
            variants.variants.keys().collect::<Vec<_>>(),
            ["dev", "distilled"]
        );
        let distilled = &variants.variants["distilled"].capabilities;
        let dev = &variants.variants["dev"].capabilities;
        assert_eq!(
            distilled.nag,
            Some(gen_core_ltx::nag::ltx_distilled_nag_capability())
        );
        assert_eq!(dev.nag, None);
        // Each variant's surface is exactly what its loaded provider advertises.
        for variant in [TransformerVariant::Distilled, TransformerVariant::Dev] {
            assert_eq!(
                variants.variants[variant.id()].capabilities,
                gen_core::export::ExportedCapabilitiesV2::from_capabilities(
                    &weights_free_ltx25_generator(variant)
                        .descriptor()
                        .capabilities
                )
            );
        }
        // The default variant is the route-level surface; LTX-2.3 has one checkpoint identity.
        assert_eq!(distilled, &exported.capabilities);
        assert!(gen_core::export::ExportedRouteV2::from_route_record(
            &route_ltx_2_3(),
            None,
            false
        )
        .checkpoint_variants
        .is_none());
    }

    fn nag_price_request(frames: Option<u32>, phi: f32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "static, blurry".into(),
                    phi,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The 2.5 distilled route's NAG price, through the same pure function its override calls.
    fn nag_price_25(req: &GenerationRequest) -> gen_core::Result<Option<u64>> {
        let descriptor = descriptor_25();
        ltx_nag_workspace_bytes(
            &descriptor.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx25,
            TransformerVariant::Distilled,
            descriptor.capabilities.max_temporal_upsample_rounds > 0,
            req,
        )
    }

    #[test]
    fn nag_price_covers_the_default_clip_and_the_auto_duration_bound() {
        // Omitted frames render DEFAULT_FRAMES on both routes; the shared default would refuse.
        let omitted = nag_price_request(None, 4.0);
        let explicit = nag_price_request(Some(DEFAULT_FRAMES), 4.0);
        let d23 = descriptor();
        let price_23 = |req: &GenerationRequest| {
            ltx_nag_workspace_bytes(
                &d23.capabilities,
                gen_core_ltx::LtxModelFamily::Ltx23,
                TransformerVariant::Distilled,
                false,
                req,
            )
        };
        let priced = price_23(&omitted).unwrap().expect("active NAG is priced");
        assert_eq!(Some(priced), price_23(&explicit).unwrap());
        assert_eq!(
            nag_price_25(&omitted).unwrap(),
            nag_price_25(&explicit).unwrap()
        );
        assert!(gen_core::nag_request_workspace_bytes(
            &d23.capabilities,
            &omitted,
            gen_core::NagRequestShape::of(&omitted)
        )
        .is_err());
        // The override is what the trait dispatches to.
        let generator = weights_free_ltx25_generator(TransformerVariant::Distilled);
        assert_eq!(
            Generator::request_nag_workspace_bytes(&generator, &omitted).unwrap(),
            nag_price_25(&explicit).unwrap()
        );

        // auto_duration prices the frames of its max_seconds bound.
        let range = gen_core::duration_head::AutoDurationRange {
            min_seconds: 1.0,
            max_seconds: 6.0,
        };
        let mut auto = nag_price_request(None, 4.0);
        auto.extensions.ltx_mut().auto_duration = Some(range);
        let bound = gen_core_ltx::duration_head::resolve_auto_duration_frames(
            range.max_seconds,
            DEFAULT_FPS as f32,
            range,
            config::TEMPORAL_SCALE as u32,
        )
        .unwrap()
        .min(gen_core_ltx::LTX_MAX_FRAMES);
        assert!(bound > DEFAULT_FRAMES);
        let mut at_bound = auto.clone();
        at_bound.frames = Some(bound);
        assert_eq!(
            nag_price_25(&auto).unwrap(),
            nag_price_25(&at_bound).unwrap()
        );
        assert!(nag_price_25(&auto).unwrap() > nag_price_25(&explicit).unwrap());
    }

    #[test]
    fn nag_price_reads_the_dfr_canvas_slots_and_ic_lora_clips_this_provider_runs() {
        let plain = nag_price_25(&nag_price_request(Some(153), 4.0))
            .unwrap()
            .unwrap();
        // A temporal-round request renders the padded 161-frame canvas, its seam slots and the
        // round-one tiles.
        let mut temporal = nag_price_request(Some(153), 4.0);
        temporal.extensions.ltx_mut().temporal_upsample_rounds = Some(1);
        let (canvas, positions) = dfr_canvas_layout(&temporal, 153).unwrap();
        assert_eq!(canvas, 161);
        assert!(nag_price_25(&temporal).unwrap().unwrap() > plain);
        // This provider pads the canvas for a count-only request too (the plan keeps 153).
        let mut keyframes = nag_price_request(Some(153), 4.0);
        keyframes.extensions.ltx_mut().num_generated_keyframes = Some(1);
        let (canvas, count_positions) = dfr_canvas_layout(&keyframes, 153).unwrap();
        assert_eq!(canvas, 161);
        assert_eq!(count_positions.len(), positions.len() + 1);
        let forwards = gen_core_ltx::nag::ltx_nag_forwards(
            &gen_core_ltx::nag::LTX_NAG_WORKSPACE,
            &keyframes,
            153,
            Some(&gen_core_ltx::nag::LtxDfrCanvas {
                canvas_frames: 161,
                keyframe_positions: count_positions.clone(),
            }),
        )
        .unwrap();
        assert_eq!(
            forwards[1].target_token_frames,
            21 + count_positions.len() as u64
        );
        let keyframe_price = nag_price_25(&keyframes).unwrap().unwrap();
        assert!(keyframe_price > plain);

        // A replace-person control clip rides stage one at half resolution as shared rows: 8
        // latent frames beside a 9-frame request's 2 outgrow stage two.
        let img = Image {
            width: 32,
            height: 32,
            pixels: vec![127; 32 * 32 * 3],
        };
        let short = nag_price_request(Some(9), 4.0);
        let mut control = short.clone();
        control.conditioning = vec![
            Conditioning::ControlClip {
                frames: vec![img.clone(); 57],
                mask: vec![img.clone(); 57],
                masking_strength: 1.0,
                start_frame: 0,
                mode: gen_core::ReplacementMode::FaceOnly,
            },
            Conditioning::MultiReference {
                images: vec![img.clone()],
            },
        ];
        assert!(nag_price_25(&control).unwrap().unwrap() > nag_price_25(&short).unwrap().unwrap());
    }

    #[test]
    fn nag_price_is_none_when_inactive_and_refuses_dev_and_off_grid_frames() {
        assert_eq!(nag_price_25(&nag_price_request(None, 0.0)).unwrap(), None);
        assert_eq!(
            nag_price_25(&GenerationRequest {
                features: Default::default(),
                ..nag_price_request(Some(49), 4.0)
            })
            .unwrap(),
            None
        );
        let dev = descriptor_25_for_variant(TransformerVariant::Dev);
        match ltx_nag_workspace_bytes(
            &dev.capabilities,
            gen_core_ltx::LtxModelFamily::Ltx25,
            TransformerVariant::Dev,
            true,
            &nag_price_request(Some(49), 4.0),
        ) {
            Err(gen_core::Error::Unsupported(message)) => {
                assert_eq!(message, LTX_DEV_NAG_REFUSAL)
            }
            other => panic!("dev NAG must refuse typed, got {other:?}"),
        }
        match nag_price_25(&nag_price_request(Some(50), 4.0)) {
            Err(gen_core::Error::Msg(message)) => {
                assert!(message.contains("frames % 8 == 1"), "{message}")
            }
            other => panic!("off-grid frames must return the plan's error, got {other:?}"),
        }
    }

    #[test]
    fn validate_enforces_render_plan_and_conditioning_across_both_generators_weights_free() {
        let img = Image {
            width: 32,
            height: 32,
            pixels: vec![127; 32 * 32 * 3],
        };
        let control = Conditioning::ControlClip {
            frames: vec![img.clone()],
            mask: vec![img.clone()],
            masking_strength: 1.0,
            start_frame: 0,
            mode: gen_core::ReplacementMode::FaceOnly,
        };
        let ltx23 = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        let base_23 = GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames: Some(49),
            ..Default::default()
        };
        assert!(ltx23
            .validate(&GenerationRequest {
                sampler: Some("heun".into()),
                ..base_23.clone()
            })
            .is_ok());
        for invalid_23 in [
            GenerationRequest {
                sampler: Some("heun".into()),
                conditioning: vec![Conditioning::Reference {
                    image: img.clone(),
                    strength: Some(1.0),
                }],
                ..base_23.clone()
            },
            GenerationRequest {
                sampler: Some("heun".into()),
                conditioning: vec![Conditioning::Keyframe {
                    image: img.clone(),
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base_23.clone()
            },
            GenerationRequest {
                sampler: Some("heun".into()),
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![img.clone()],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base_23.clone()
            },
            GenerationRequest {
                width: 64,
                height: 64,
                frames: Some(1033),
                ..base_23
            },
        ] {
            assert!(
                ltx23.validate(&invalid_23).is_err(),
                "2.3 pre-load validate must refuse {invalid_23:?}"
            );
        }

        let distilled = weights_free_ltx25_generator(TransformerVariant::Distilled);
        let base_25 = GenerationRequest {
            prompt: "a quiet moonlit harbor".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            ..Default::default()
        };
        for invalid_25 in [
            GenerationRequest {
                sampler: Some("heun".into()),
                conditioning: vec![Conditioning::Reference {
                    image: img.clone(),
                    strength: Some(1.0),
                }],
                ..base_25.clone()
            },
            GenerationRequest {
                sampler: Some("heun".into()),
                extensions: candle_gen::gen_core::FamilyExtensions {
                    ltx: Some(candle_gen::gen_core::LtxExtension {
                        num_generated_keyframes: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..base_25.clone()
            },
            GenerationRequest {
                sampler: Some("heun".into()),
                extensions: candle_gen::gen_core::FamilyExtensions {
                    ltx: Some(candle_gen::gen_core::LtxExtension {
                        temporal_upsample_rounds: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![img.clone()],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                extensions: candle_gen::gen_core::FamilyExtensions {
                    ltx: Some(candle_gen::gen_core::LtxExtension {
                        num_generated_keyframes: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..base_25.clone()
            },
            GenerationRequest {
                frames: Some(1),
                extensions: candle_gen::gen_core::FamilyExtensions {
                    ltx: Some(candle_gen::gen_core::LtxExtension {
                        num_generated_keyframes: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..base_25.clone()
            },
            GenerationRequest {
                frames: Some(1),
                extensions: candle_gen::gen_core::FamilyExtensions {
                    ltx: Some(candle_gen::gen_core::LtxExtension {
                        temporal_upsample_rounds: Some(1),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![Conditioning::Keyframe {
                    image: img.clone(),
                    frame_idx: 99,
                    strength: 1.0,
                }],
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![Conditioning::Keyframe {
                    image: img.clone(),
                    frame_idx: 0,
                    strength: 1.5,
                }],
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![img.clone(), img.clone()],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![control.clone()],
                ..base_25.clone()
            },
            GenerationRequest {
                conditioning: vec![
                    Conditioning::ControlClip {
                        frames: vec![img.clone()],
                        mask: vec![img.clone()],
                        masking_strength: 1.0,
                        start_frame: 1,
                        mode: gen_core::ReplacementMode::FaceOnly,
                    },
                    Conditioning::MultiReference {
                        images: vec![img.clone()],
                    },
                ],
                ..base_25.clone()
            },
            GenerationRequest {
                width: 1280,
                height: 1280,
                frames: Some(2001),
                ..base_25.clone()
            },
        ] {
            assert!(
                Generator::validate(&distilled, &invalid_25).is_err(),
                "2.5 distilled pre-load validate must refuse {invalid_25:?}"
            );
        }

        // Omitted frames fall back to DEFAULT_FRAMES (49) pre-load for auto-duration + DFR, while
        // curated non-Euler samplers are still refused pre-load.
        let auto_dfr = GenerationRequest {
            frames: None,
            extensions: candle_gen::gen_core::FamilyExtensions {
                ltx: Some(candle_gen::gen_core::LtxExtension {
                    auto_duration: Some(gen_core::duration_head::AutoDurationRange {
                        min_seconds: 1.0,
                        max_seconds: 2.0,
                    }),
                    num_generated_keyframes: Some(1),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..base_25.clone()
        };
        assert!(Generator::validate(&distilled, &auto_dfr).is_ok());
        assert!(Generator::validate(
            &distilled,
            &GenerationRequest {
                sampler: Some("heun".into()),
                ..auto_dfr
            }
        )
        .is_err());

        let dev = weights_free_ltx25_generator(TransformerVariant::Dev);
        assert!(Generator::validate(
            &dev,
            &GenerationRequest {
                steps: Some(30),
                negative_prompt: Some("blurry".into()),
                ..base_25.clone()
            }
        )
        .is_ok());
        assert!(Generator::validate(
            &dev,
            &GenerationRequest {
                sampler: Some("heun".into()),
                steps: Some(30),
                ..base_25.clone()
            }
        )
        .is_err());
        assert!(Generator::validate(
            &dev,
            &GenerationRequest {
                steps: Some(NATIVE_STEPS),
                ..base_25
            }
        )
        .is_err());
    }

    #[test]
    fn ltx25_descriptor_advertises_both_released_packed_tiers() {
        // Both 2.3 and 2.5 load the released q4/q8 packed tiers.
        assert_eq!(
            descriptor().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8]
        );
        for descriptor in [
            descriptor_25(),
            descriptor_25_for_variant(TransformerVariant::Distilled),
            descriptor_25_for_variant(TransformerVariant::Dev),
        ] {
            assert_eq!(
                descriptor.capabilities.supported_quants,
                &[Quant::Q4, Quant::Q8],
                "LTX-2.5 advertises no tier exclusion on candle"
            );
            // NVFP4 is a materially different operator that is still fail-closed; advertising it
            // here would be a declaration the loader refuses.
            assert!(!descriptor
                .capabilities
                .supported_quants
                .contains(&Quant::Nvfp4));
        }
    }

    #[test]
    fn ltx25_loaded_variant_changes_the_ordinary_provider_request_surface() {
        let distilled = descriptor_25_for_variant(TransformerVariant::Distilled);
        assert_eq!(
            distilled.capabilities.supported_steps,
            StepSupport::Exact(vec![NATIVE_STEPS])
        );
        assert!(!distilled.capabilities.supports_negative_prompt);

        let dev = descriptor_25_for_variant(TransformerVariant::Dev);
        assert_eq!(
            dev.capabilities.supported_steps,
            StepSupport::Exact(vec![30])
        );
        assert!(dev.capabilities.supports_negative_prompt);
        assert!(dev.capabilities.samplers.is_empty());

        let request = GenerationRequest {
            prompt: "a red kite over the sea".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            steps: Some(30),
            negative_prompt: Some("blurred motion".into()),
            ..Default::default()
        };
        assert!(dev
            .capabilities
            .validate_request(MODEL_25_ID, &request)
            .is_ok());
        assert!(distilled
            .capabilities
            .validate_request(MODEL_25_ID, &request)
            .is_err());
    }

    #[test]
    fn ltx25_catalog_route_reaches_the_quant_policy_before_bundle_loading() {
        // This is intentionally an ordinary registry load, not a selector helper. The nonexistent
        // root proves the advanced-quant policy is reached at the provider boundary before file
        // discovery could accidentally select a different precision. NVFP4 carries that witness now
        // that q8 is a released tier (sc-18791); it is the remaining LoadSpec-selectable advanced
        // operator and stays fail-closed.
        let load = |quant| {
            crate::provider_registry().expect("provider registry").load(
                MODEL_25_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent/ltx25".into())).with_quant(quant),
            )
        };
        let error = match load(Quant::Nvfp4) {
            Ok(_) => panic!("unmeasured NVFP4 must fail closed"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("nvfp4"), "got: {error}");
        assert!(
            error.contains("terminal measurement case")
                || error.contains("not catalog-adopted")
                || error.contains("requires exact consumer Blackwell"),
            "quant policy must run before missing-bundle discovery, got: {error}"
        );

        // The promoted packed tiers clear that same policy and only then meet file discovery, so
        // the advertised q8 route is reachable rather than merely declared.
        for quant in [Quant::Q4, Quant::Q8] {
            let error = match load(quant) {
                Ok(_) => panic!("a nonexistent bundle cannot load"),
                Err(error) => error.to_string(),
            };
            assert!(
                !error.contains("not catalog-adopted")
                    && !error.contains("terminal measurement case")
                    && !error.contains("terminal comparison source"),
                "{quant:?} must pass the quant policy and fail on discovery, got: {error}"
            );
        }
    }

    #[test]
    fn ltx25_provider_path_cannot_bypass_duration_or_dfr_execution() {
        // Mutation-sensitive production-path witness: deleting either call site makes the ordinary
        // `Ltx25Generator::generate → Pipeline::render` path fail, rather than leaving a helper test
        // green while a request silently ignores its advanced axis.
        let source = include_str!("lib.rs");
        let provider = source
            .split("impl Generator for Ltx25Generator")
            .nth(1)
            .expect("LTX-2.5 provider implementation exists");
        assert!(provider.contains("pipe.render(req, &components, None, on_progress)"));
        assert!(provider.contains("pipe.render_staged("));
        let renderer = source
            .split("fn render(")
            .nth(1)
            .expect("ordinary renderer exists");
        assert!(renderer.contains("resolve_request_num_frames("));
        assert!(renderer.contains("self.render_dfr("));
        assert!(renderer.contains("self.denoise_two_stage_latents("));
        assert!(renderer.contains("negative_context"));
        let denoise = function_body(source, "denoise_two_stage_latents");
        assert!(denoise.contains("denoise_av_dev_conditioned_with_scales("));
        assert!(source.contains("dfr::generate_dfr_av_latents("));
    }

    #[test]
    fn ltx25_memory_selection_reaches_the_exact_split_loader_and_cache_identity() {
        // Rung 4 is output-preserving, so output comparison cannot catch an accidentally resident
        // loader. Pin the ordinary provider's construction seam and cache identity as a
        // mutation-sensitive companion to `AvDiT::is_block_streamed`'s behavioral tests.
        let source = include_str!("lib.rs");
        let loader = function_body(source, "load_components_split");
        assert!(loader.contains("LtxBlockStream::new_with_advanced("));
        assert!(loader.contains("AvDiT::new_block_streamed("));
        assert!(loader.contains("AvDiT::new("));
        assert!(loader.contains("avdit.set_attention_budget("));
        assert!(loader.contains("avdit.set_transformer_window("));

        let provider = source
            .split("impl Generator for Ltx25Generator")
            .nth(1)
            .expect("LTX-2.5 provider implementation exists");
        assert!(provider.contains("memory_strategy_2_5::transformer_execution("));
        assert!(provider.contains("let key = LtxComponentsKey"));
        assert!(provider.contains("pipe.load_components_split("));
        assert!(provider.contains("pipe.render_staged("));
        assert!(provider.contains("memory_strategy_2_5::safety_check("));
        assert!(provider.contains("memory_strategy_2_5::prepare_execution("));
    }

    #[test]
    fn ltx25_converted_loader_selects_the_real_encoder_and_does_not_force_conv_for_diffvae() {
        let directory = tempfile::tempdir().unwrap();
        let decoder = directory.path().join("vae_decoder.safetensors");
        let encoder = directory.path().join("vae_encoder.safetensors");
        std::fs::write(&decoder, b"decoder").unwrap();
        std::fs::write(&encoder, b"encoder").unwrap();
        assert_eq!(
            ltx25_encoder_path(directory.path(), LtxComponent::ConvVideoVae, &decoder),
            encoder
        );

        let source = include_str!("lib.rs");
        let loader = function_body(source, "load_components_split");
        assert!(loader.contains("ltx25_video_component(self.use_diffusion_decoder)"));
        assert!(loader.contains("ltx25_encoder_path(&self.root, video_component, video)"));
        assert!(loader.contains("transformer.with_file_name(\"connector.safetensors\")"));
        assert!(loader.contains("Ltx25Tier::detect(&self.root)"));
        assert!(loader.contains("tier::ltx25_transformer_vb("));
        assert!(loader.contains("tier::ltx25_connector_vb("));
        assert!(loader.contains("tier::ltx25_vae_encoder_vb("));
        assert!(loader.contains("tier::converted_audio_vae_vb("));
        assert!(loader.contains("tier::converted_vocoder_vb("));
        assert!(loader.contains("LtxVideoVae::new_encoder_only("));
        assert!(loader.contains("LtxVideoVae::new_statistics_only("));
        assert!(loader.contains(".and_then(tier::Ltx25Tier::quant)"));
        assert!(loader.contains("NaDiffusionDecoder::load_quantized("));
        assert!(loader.contains("diff_vae_quant,"));
        assert!(!loader.contains("NaDiffusionDecoder::load(body_vb, stats_vb, &cfg)"));
        assert!(
            !loader.contains(".require(LtxComponent::ConvVideoVae)"),
            "an explicit DiffVAE selection must not require an unrelated conv decoder"
        );
    }

    #[test]
    fn ltx25_conv_decode_selection_reaches_normal_and_dfr_production_routes() {
        let source = include_str!("lib.rs");
        for name in ["render_dfr", "render", "render_staged"] {
            let body = function_body(source, name);
            assert!(
                body.contains("self.decode_av_outputs("),
                "{name} bypasses shared AV decode path"
            );
        }
        let decode_body = function_body(source, "decode_av_outputs");
        assert!(
            decode_body.contains("self.selected_decode_cap(req)?"),
            "decode_av_outputs bypasses request-selected LTX conv decode geometry"
        );
        assert!(decode_body.contains("decode_budgeted_with_spatial_cap("));
    }

    #[test]
    fn ltx25_diffvae_provider_paths_execute_the_budgeted_seeded_decoder() {
        // The normal render, DFR render, and staged render all delegate to `decode_av_outputs`.
        // Assert every entry point delegates there and that the shared decoder executes the
        // budgeted seeded DiffVAE path.
        let source = include_str!("lib.rs");
        for name in ["render_dfr", "render", "render_staged"] {
            let body = function_body(source, name);
            assert!(
                body.contains("self.decode_av_outputs("),
                "{name} bypasses shared AV decode path:\n{body}"
            );
        }
        let decode_body = function_body(source, "decode_av_outputs");
        assert!(
            decode_body.contains("decoder.decode_budgeted_seeded("),
            "decode_av_outputs bypasses the DiffVAE budgeted decode:\n{decode_body}"
        );
        assert!(
            decode_body.contains("DEFAULT_DIFFVAE_MODE"),
            "decode_av_outputs no longer passes the declared DiffVAE mode:\n{decode_body}"
        );
        assert!(
            !decode_body.contains("decoder.decode_seeded("),
            "decode_av_outputs retained an unbounded DiffVAE seeded decode:\n{decode_body}"
        );
    }

    #[test]
    fn ltx25_provider_path_cannot_bypass_selected_quant_mode() {
        // Mutation-sensitive companion to the real registry-load witness above: a future refactor
        // cannot remove the materialization-time binding and accidentally load bf16 components
        // after an advanced selection has passed the policy gate.
        let source = include_str!("lib.rs");
        let loader = source
            .split("pub fn load_25")
            .nth(1)
            .expect("LTX-2.5 registry loader exists");
        assert!(loader.contains("Ltx25QuantMode::from_load_spec(spec)"));
        assert!(loader.contains("quant_eval::admit("));
        assert!(loader.contains("runtime_identity_from_bundle("));
        let split_loader = source
            .split("fn load_split(")
            .nth(1)
            .expect("split materializer exists");
        assert!(split_loader.contains("quant_mode.validate_bundle_source(&bundle)"));
    }

    #[test]
    fn missing_spatial_upscaler_is_actionable() {
        let root = tempfile::tempdir().unwrap();
        let error = canonical_upsampler_file(root.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("spatial_upscaler"), "got: {error}");
        assert!(error.contains("upsampler.safetensors"), "got: {error}");
    }

    #[test]
    fn directory_component_accepts_the_official_published_upscaler_filename() {
        let root = tempfile::tempdir().unwrap();
        let staged = tempfile::tempdir().unwrap();
        let published = staged
            .path()
            .join("ltx-2.3-spatial-upscaler-x2-1.1.safetensors");
        std::fs::File::create(&published).unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf())).with_component(
            gen_core::LTX_SPATIAL_UPSCALER_COMPONENT,
            WeightsSource::Dir(staged.path().to_path_buf()),
        );
        assert_eq!(spec_upsampler_file(&spec, root.path()).unwrap(), published);
    }

    #[test]
    fn directory_component_rejects_ambiguous_published_upscalers() {
        let staged = tempfile::tempdir().unwrap();
        for name in UPSAMPLER_FILENAMES {
            std::fs::File::create(staged.path().join(name)).unwrap();
        }
        let error = canonical_upsampler_file(staged.path())
            .unwrap_err()
            .to_string();
        assert!(error.contains("ambiguous"), "got: {error}");
    }

    #[test]
    fn registers_and_resolves_as_candle_video() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("ltx is registered");
        assert_eq!(g.descriptor().id, MODEL_ID);
        assert_eq!(g.descriptor().family, "ltx");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Video);
    }

    #[test]
    fn ltx23_window_proof_matches_the_lazy_candle_descriptor() {
        let root = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()));
        let generator = load(&spec).expect("lazy LTX-2.3 provider without weight files");
        let descriptor = generator.descriptor();
        assert_eq!(descriptor.id, "ltx_2_3_distilled");
        assert_eq!(descriptor.backend, "candle");
        assert!(generator.supports_video_windows());
        #[cfg(feature = "model-inference-proof")]
        gen_core_ltx::ltx_windows_proof::assert_windows_provider("candle-cuda", generator.as_ref());
    }

    #[test]
    fn descriptor_declares_selectable_staged_residency() {
        for caps in [descriptor().capabilities, descriptor_25().capabilities] {
            assert!(!caps.unconditionally_engages_staged_residency);
            assert!(caps.supports_sequential_offload);
            assert_eq!(
                caps.staged_residency_availability(),
                candle_gen::gen_core::StagedResidencyAvailability::Selectable
            );
        }
    }

    #[test]
    fn gemma_dir_uses_spec_text_encoder_and_ignores_env() {
        // sc-8827/sc-13749: `LoadSpec::text_encoder` drives the Gemma-encoder location. An existing dir
        // is returned as-is; a nonexistent override errors with the spec-side message. The
        // `$LTX_GEMMA_DIR` env side-channel was DELETED — this also pins that it is no longer consulted.
        let real_tmp = tempfile::tempdir().unwrap();
        let real = real_tmp.path().to_path_buf();
        let pipe = Pipeline::load(
            Path::new("/nonexistent/root"),
            &Device::Cpu,
            Some(real.clone()),
            None,
        );
        assert_eq!(pipe.gemma_dir().unwrap(), real);

        // A nonexistent override errors with the spec-side (not env) message.
        let bad = Pipeline::load(
            Path::new("/nonexistent/root"),
            &Device::Cpu,
            Some(PathBuf::from("/nonexistent/ltx_gemma")),
            None,
        );
        let err = bad.gemma_dir().unwrap_err().to_string();
        assert!(err.contains("LoadSpec text_encoder"), "got: {err}");

        // Negative env guard (sc-13749): even with `$LTX_GEMMA_DIR` pointing at a REAL dir, a spec with
        // no text_encoder and no co-located `<root>/text_encoder` must ERROR — the env is never read.
        // (Tests run single-threaded here, `RUST_TEST_THREADS=1`, so mutating the process env is safe.)
        std::env::set_var("LTX_GEMMA_DIR", &real);
        let no_te = Pipeline::load(Path::new("/nonexistent/root"), &Device::Cpu, None, None);
        let err = no_te.gemma_dir().unwrap_err().to_string();
        assert!(
            err.contains("LoadSpec::text_encoder"),
            "env must be ignored, got: {err}"
        );
        assert!(
            !err.contains("LTX_GEMMA_DIR"),
            "error must not name the removed env var: {err}"
        );
        std::env::remove_var("LTX_GEMMA_DIR");
    }

    /// sc-13749 load gate: with no `LoadSpec::text_encoder` AND no co-located `<root>/text_encoder`, the
    /// Gemma encoder is absent → a load-time actionable error **naming the slot** (not a silent env /
    /// HF-cache fallback). A co-located `<root>/text_encoder` is still honored: it is a passed-in path
    /// (the weights root is `LoadSpec::weights`), the candle sibling of the tier's `gemma/` convention.
    #[test]
    fn gemma_dir_requires_slot_or_colocated() {
        // Absent everywhere → actionable error naming the slot, never the removed env var.
        let none = Pipeline::load(Path::new("/nonexistent/root"), &Device::Cpu, None, None);
        let err = none.gemma_dir().unwrap_err().to_string();
        assert!(err.contains("LoadSpec::text_encoder"), "got: {err}");
        assert!(
            !err.contains("LTX_GEMMA_DIR"),
            "must not name the removed env var: {err}"
        );

        // A co-located `<root>/text_encoder` (a passed-in path via the weights root) is honored.
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let te = root.join("text_encoder");
        std::fs::create_dir_all(&te).unwrap();
        let pipe = Pipeline::load(&root, &Device::Cpu, None, None);
        assert_eq!(pipe.gemma_dir().unwrap(), te);
    }

    /// sc-13749 load gate: `spatial_upscaler` is the only LTX named component; Gemma still rides the
    /// typed `text_encoder` slot and the uncensored/amoral enhancer remains mlx-only. Unknown component
    /// keys are rejected at load with a typed `Unsupported` error; a no-component spec still loads when
    /// either published learned-upscaler filename is co-located (lazy weight resolution).
    #[test]
    fn load_rejects_unknown_component() {
        let bogus = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_component(
            "uncensored_enhancer",
            WeightsSource::Dir("/nope/amoral".into()),
        );
        assert!(matches!(
            crate::load(&bogus).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
        let ok = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        assert!(crate::load(&ok).is_ok());
    }

    #[test]
    fn descriptor_and_lazy_load_advertise_lora_and_lokr() {
        assert!(descriptor().capabilities.supports_lora);
        assert!(descriptor().capabilities.supports_lokr);

        let lora = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_adapters(vec![
            AdapterSpec::new(
                PathBuf::from("/nonexistent/adapter.safetensors"),
                1.0,
                AdapterKind::Lora,
            ),
        ]);
        assert!(
            crate::load(&lora).is_ok(),
            "LTX load is lazy and must accept a LoRA spec"
        );

        let lokr = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_adapters(vec![
            AdapterSpec::new(
                PathBuf::from("/nonexistent/adapter.safetensors"),
                1.0,
                AdapterKind::Lokr,
            ),
        ]);
        assert!(
            crate::load(&lokr).is_ok(),
            "LTX load is lazy and must admit a stamped LoKr for component-time validation"
        );
    }

    #[test]
    fn ltx_checkpoint_selects_base_distilled_and_eros_bf16() {
        // Helper: a temp dir seeded with `files`, then `ltx_checkpoint()`'s chosen file name.
        let pick = |files: &[&str]| -> String {
            let dir_tmp = tempfile::tempdir().unwrap();
            let dir = dir_tmp.path().to_path_buf();
            for f in files {
                std::fs::write(dir.join(f), b"x").unwrap();
            }
            let pipe = Pipeline::load(&dir, &Device::Cpu, None, None);
            let got = pipe.ltx_checkpoint().unwrap();
            let name = got.file_name().unwrap().to_str().unwrap().to_owned();
            name
        };
        // Base `Lightricks/LTX-2.3`: the distilled file wins over dev / lora / upscaler.
        assert_eq!(
            pick(&[
                "ltx-2.3-22b-dev.safetensors",
                "ltx-2.3-22b-distilled.safetensors",
                "ltx-2.3-22b-distilled-lora-384.safetensors",
                "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            ],),
            "ltx-2.3-22b-distilled.safetensors"
        );
        // Eros merge: the dense `_bf16` file wins; the fp8 / mixed variants are skipped.
        assert_eq!(
            pick(&[
                "10Eros_v1_bf16.safetensors",
                "10Eros_v1-fp8mixed_learned.safetensors",
                "10Eros_v1_fp8_transformer.safetensors",
            ],),
            "10Eros_v1_bf16.safetensors"
        );
    }

    #[test]
    fn descriptor_surface() {
        let d = descriptor();
        assert!(!d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.mac_only);
        assert_eq!(
            d.capabilities.conditioning,
            [
                ConditioningKind::Reference,
                ConditioningKind::MultiReference,
                ConditioningKind::Keyframe,
                ConditioningKind::VideoClip,
                ConditioningKind::ControlClip,
            ]
        );
        // sc-7125: curated sampler menu + the legacy `rectified-flow` alias; NO scheduler axis (3b).
        assert!(d.capabilities.samplers.contains(&"rectified-flow"));
        assert!(d.capabilities.samplers.contains(&"euler"));
        assert!(d.capabilities.samplers.contains(&"dpmpp_2m"));
        assert!(d.capabilities.schedulers.is_empty());
    }

    #[test]
    fn validate_admits_i2v_flf_extend_bridge_and_replace_person() {
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        let image = Image {
            width: 32,
            height: 32,
            pixels: vec![127; 32 * 32 * 3],
        };
        let mask = Image {
            width: 32,
            height: 32,
            pixels: vec![255; 32 * 32 * 3],
        };
        let base = GenerationRequest {
            prompt: "a person crosses the room".into(),
            width: 704,
            height: 512,
            frames: Some(49),
            ..Default::default()
        };
        for conditioning in [
            vec![Conditioning::Reference {
                image: image.clone(),
                strength: Some(0.8),
            }],
            vec![
                Conditioning::Keyframe {
                    image: image.clone(),
                    frame_idx: 0,
                    strength: 1.0,
                },
                Conditioning::Keyframe {
                    image: image.clone(),
                    frame_idx: -1,
                    strength: 1.0,
                },
            ],
            vec![
                Conditioning::VideoClip {
                    frames: vec![image.clone()],
                    frame_idx: 0,
                    strength: 1.0,
                },
                Conditioning::VideoClip {
                    frames: vec![image.clone()],
                    frame_idx: -1,
                    strength: 0.75,
                },
            ],
            vec![
                Conditioning::ControlClip {
                    frames: vec![image.clone()],
                    mask: vec![mask.clone()],
                    masking_strength: 0.9,
                    start_frame: 0,
                    mode: gen_core::ReplacementMode::FaceOnly,
                },
                Conditioning::MultiReference {
                    images: vec![image.clone(), image.clone(), image.clone(), image.clone()],
                },
            ],
        ] {
            assert!(generator
                .validate(&GenerationRequest {
                    conditioning,
                    ..base.clone()
                })
                .is_ok());
        }
        for reference_count in 1..=4 {
            assert!(
                generator
                    .validate(&GenerationRequest {
                        conditioning: vec![
                            Conditioning::ControlClip {
                                frames: vec![image.clone()],
                                mask: vec![mask.clone()],
                                masking_strength: 0.9,
                                start_frame: 0,
                                mode: gen_core::ReplacementMode::FaceOnly,
                            },
                            Conditioning::MultiReference {
                                images: vec![image.clone(); reference_count],
                            },
                        ],
                        ..base.clone()
                    })
                    .is_ok(),
                "{reference_count} ordered references must be admitted"
            );
        }
    }

    #[test]
    fn validate_rejects_malformed_conditioning_without_loading_weights() {
        let generator = crate::provider_registry()
            .unwrap()
            .load(
                MODEL_ID,
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into())),
            )
            .unwrap();
        let image = Image {
            width: 32,
            height: 32,
            pixels: vec![127; 32 * 32 * 3],
        };
        let control = Conditioning::ControlClip {
            frames: vec![image.clone()],
            mask: vec![image.clone()],
            masking_strength: 1.0,
            start_frame: 0,
            mode: gen_core::ReplacementMode::FaceOnly,
        };
        let base = GenerationRequest {
            prompt: "x".into(),
            width: 704,
            height: 512,
            frames: Some(49),
            ..Default::default()
        };
        let cases = [
            GenerationRequest {
                conditioning: vec![Conditioning::Keyframe {
                    image: image.clone(),
                    frame_idx: 99,
                    strength: 1.0,
                }],
                ..base.clone()
            },
            GenerationRequest {
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![image.clone(), image.clone()],
                    frame_idx: 0,
                    strength: 1.0,
                }],
                ..base.clone()
            },
            GenerationRequest {
                conditioning: vec![control.clone(), control.clone()],
                ..base.clone()
            },
            GenerationRequest {
                sampler: Some("heun".into()),
                conditioning: vec![Conditioning::Reference {
                    image: image.clone(),
                    strength: Some(1.0),
                }],
                ..base.clone()
            },
        ];
        for request in cases {
            assert!(
                generator.validate(&request).is_err(),
                "must reject {request:?}"
            );
        }

        // SC-20776: all malformed/crossed replace-person requests fail in `validate`, before the
        // lazy provider ever constructs VAE/Gemma/AvDiT components.
        for conditioning in [
            vec![control.clone()],
            vec![Conditioning::MultiReference {
                images: vec![image.clone()],
            }],
            vec![
                control.clone(),
                Conditioning::Reference {
                    image: image.clone(),
                    strength: None,
                },
                Conditioning::MultiReference {
                    images: vec![image.clone()],
                },
            ],
            vec![
                control.clone(),
                Conditioning::MultiReference {
                    images: vec![image.clone(); 5],
                },
            ],
        ] {
            assert!(generator
                .validate(&GenerationRequest {
                    conditioning,
                    ..base.clone()
                })
                .is_err());
        }
    }

    #[test]
    fn vae_encoder_is_not_retained_for_unconditioned_t2v() {
        let base = GenerationRequest::default();
        assert!(!needs_ltx_vae_encoder(&base));
        assert!(needs_ltx_vae_encoder(&GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                },
                strength: Some(0.5),
            }],
            ..base
        }));
    }

    /// sc-18789: the DFR knobs are refused on the 2.3 checkpoint with a TYPED `Unsupported`
    /// (candle twin of the mlx refusal); `0`/`None` stay accepted.
    #[test]
    fn validate_refuses_dfr_knobs_on_2_3_typed() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let model = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "p".into(),
            width: 640,
            height: 384,
            frames: Some(25),
            ..Default::default()
        };
        for (label, req) in [
            (
                "num_generated_keyframes",
                GenerationRequest {
                    extensions: candle_gen::gen_core::FamilyExtensions {
                        ltx: Some(candle_gen::gen_core::LtxExtension {
                            num_generated_keyframes: Some(3),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    ..base.clone()
                },
            ),
            (
                "temporal_upsample_rounds",
                GenerationRequest {
                    extensions: candle_gen::gen_core::FamilyExtensions {
                        ltx: Some(candle_gen::gen_core::LtxExtension {
                            temporal_upsample_rounds: Some(1),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    ..base.clone()
                },
            ),
        ] {
            let err = model.validate(&req).expect_err(label);
            assert!(
                matches!(err, gen_core::Error::Unsupported(_)),
                "{label}: {err}"
            );
            assert!(err.to_string().contains("2.5"), "{label}: {err}");
        }
        let off = GenerationRequest {
            extensions: candle_gen::gen_core::FamilyExtensions {
                ltx: Some(candle_gen::gen_core::LtxExtension {
                    num_generated_keyframes: Some(0),
                    temporal_upsample_rounds: Some(0),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..base
        };
        model.validate(&off).expect("0 is off");
    }

    #[test]
    fn validate_accepts_txt2video_and_rejects_unsupported() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 704,
            height: 512,
            frames: Some(49),
            sampler: Some("rectified-flow".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        let zero_fps = g
            .validate(&GenerationRequest {
                fps: Some(0),
                ..ok.clone()
            })
            .expect_err(
                "plain Candle LTX validation must reject zero fps before position/audio math",
            );
        assert!(
            matches!(zero_fps, gen_core::Error::Msg(_)),
            "got: {zero_fps:?}"
        );
        assert!(zero_fps
            .to_string()
            .contains("fps must be greater than zero"));
        for bad in [
            GenerationRequest::default(),
            GenerationRequest {
                prompt: "x".into(),
                frames: Some(48), // not ≡ 1 (mod 8)
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                width: 700, // not a multiple of 32
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }
        // sc-12587: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties `requiresDimensionsMultipleOf`
        // to — candle's distilled ltx refines on the 64× final-output grid. Pin the value and prove
        // a multiple of 16 that is not a multiple of SIZE_MULTIPLE is rejected with the stride error.
        assert_eq!(SIZE_MULTIPLE, (config::SPATIAL_SCALE * 2) as u32);
        assert_eq!(SIZE_MULTIPLE, 64);
        let off_stride = g
            .validate(&GenerationRequest {
                width: 672, // 21×32 — above the minimum but not SIZE_MULTIPLE
                ..ok.clone()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 64"),
            "expected the stride error, got: {off_stride}"
        );
    }

    /// sc-9027 / F-043: the distilled schedule is fixed, so `render` runs exactly `NATIVE_STEPS`
    /// (`STAGE1_SIGMAS.len() − 1`) denoise steps and never resamples for an arbitrary `req.steps`.
    #[test]
    fn native_steps_matches_baked_schedule() {
        assert_eq!(NATIVE_STEPS as usize, STAGE1_SIGMAS.len() - 1);
        assert_eq!(NATIVE_STEPS, 8);
    }

    /// `req.steps` is no longer silently ignored: `None` (distilled default) and an explicit
    /// `Some(NATIVE_STEPS)` are accepted; any other override is rejected with a diagnostic rather than
    /// quietly running the baked 8-step schedule.
    #[test]
    fn validate_honors_or_rejects_req_steps() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 704,
            height: 512,
            frames: Some(49),
            ..Default::default()
        };
        // Default (None) → distilled schedule.
        assert!(g.validate(&base).is_ok());
        // Explicit native step count is honored.
        assert!(g
            .validate(&GenerationRequest {
                steps: Some(NATIVE_STEPS),
                ..base.clone()
            })
            .is_ok());
        // A non-native override (the F-043 `steps: 30` case) is rejected, not silently ignored.
        for s in [1u32, 4, 7, 9, 30, 50] {
            assert!(
                g.validate(&GenerationRequest {
                    steps: Some(s),
                    ..base.clone()
                })
                .is_err(),
                "steps={s} must be rejected"
            );
        }
    }

    /// F-131 / sc-11234: `validate` bounds the video latent token count (`t_lat · h_lat · w_lat`),
    /// so a huge frame count that passes the `% 8 == 1` shape check but would OOM the 22B AvDiT
    /// denoise loop is rejected catchably up front instead of blowing up mid-render. An in-bounds
    /// long clip still passes.
    #[test]
    fn validate_rejects_unbounded_frame_count() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            width: 1280,
            height: 1280,
            ..Default::default()
        };
        // A request under the 4 GiB whole-job retained-output cap (721 frames @ 1280² ≈ 3.54 GiB)
        // still exceeds the AvDiT latent-token cap (91 * 40 * 40 = 145_600 > 131_072) and must be
        // rejected with the clear latent-token message.
        assert_eq!(
            721 % config::TEMPORAL_SCALE as u32,
            1,
            "shape-valid frame count"
        );
        let over_tokens = GenerationRequest {
            frames: Some(721),
            ..base.clone()
        };
        let err = g.validate(&over_tokens).unwrap_err().to_string();
        assert!(
            err.contains("latent tokens") && err.contains("cap"),
            "over-cap request rejected with a clear message: {err}"
        );

        // The pathological 2001@1280² request is also rejected up front (by the whole-job
        // retained-output cap).
        let huge = GenerationRequest {
            frames: Some(2001),
            ..base.clone()
        };
        assert!(g.validate(&huge).is_err());

        // The token count is the actual driver: computing it here mirrors `validate`.
        let (t, h, w) = pipeline::latent_dims(721, 1280, 1280);
        assert!(
            t * h * w > config::max_latent_tokens(),
            "721@1280² exceeds the cap"
        );

        // A generous but in-bounds clip still validates: 129 frames at 704×480 → t_lat 17 ·
        // (22·15) = 5610 latent tokens, comfortably under the 131072 cap.
        let ok = GenerationRequest {
            frames: Some(129),
            width: 704,
            height: 512,
            ..base
        };
        assert!(
            g.validate(&ok).is_ok(),
            "an in-bounds long clip must pass: {ok:?}"
        );
    }

    /// sc-12397 — the DENSE layout: the footprint must size the ONE checkpoint `ltx_checkpoint_in`
    /// picks, plus the Gemma encoder. NOT the directory.
    ///
    /// This is why LTX owns its own footprint. The hosted `Lightricks/LTX-2.3` is ~146 GiB on disk
    /// (`estimatedSizeBytes: 157004895813`) against a SINGLE-file load, because the snapshot also ships
    /// fp8/mixed/lora/upscaler siblings. A consumer summing the dir would over-predict by ~7x and refuse
    /// LTX on every GPU in existence — a wall-reject, the worst failure a fit gate has.
    ///
    /// Kills the mutation: swapping `ltx_checkpoint_in` for `safetensors_dir_bytes(root)` makes `dit`
    /// read 12_400 instead of 9_000.
    #[test]
    fn component_footprint_dense_sizes_one_checkpoint_plus_gemma() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        for (name, len) in [
            ("ltx-2.3-22b-distilled.safetensors", 9_000_u64), // the one that loads
            ("ltx-2.3-22b-fp8.safetensors", 2_000),           // skipped: fp8
            ("ltx-2.3-22b-mixed.safetensors", 1_000),         // skipped: mixed
            ("some-upscaler.safetensors", 300),               // skipped: upscaler
            ("a-lora.safetensors", 100),                      // skipped: lora
        ] {
            std::fs::File::create(root.join(name))
                .unwrap()
                .set_len(len)
                .unwrap();
        }
        // The Gemma encoder is a SEPARATE snapshot threaded via `LoadSpec::text_encoder` — omitting it
        // would under-count by more than the DiT on the real model (~24 GB).
        let gemma = root.join("gemma-snapshot");
        std::fs::create_dir_all(&gemma).unwrap();
        std::fs::File::create(gemma.join("model.safetensors"))
            .unwrap()
            .set_len(4_000)
            .unwrap();

        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        spec.text_encoder = Some(WeightsSource::Dir(gemma.clone()));
        let fp = component_footprint(&spec).expect("footprint");

        assert_eq!(fp.dit, 9_000, "the distilled checkpoint alone, not the dir");
        assert_eq!(fp.text_encoder, 4_000, "the Gemma snapshot must be counted");
        assert_eq!(
            fp.vae, 0,
            "the dense checkpoint bundles the VAE — counting it again would double-count"
        );
        // The slots partition the load: 13_000, not the 12_400-in-root dir sum + gemma.
        assert_eq!(fp.text_encoder + fp.dit + fp.vae, 13_000);
    }

    /// sc-12397 — the PACKED TIER layout: the five files the video render loads, plus sibling Gemma.
    /// The VAE encoder is part of the truthful footprint because advertised conditioning consumes it.
    #[test]
    fn component_footprint_tier_sizes_conditioning_encoder_plus_gemma() {
        let snapshot_tmp = tempfile::tempdir().unwrap();
        let snapshot = snapshot_tmp.path().to_path_buf();
        let tier = snapshot.join("q4");
        std::fs::create_dir_all(&tier).unwrap();
        // `TierPaths::detect` needs BOTH markers: transformer.safetensors + quantize_config.json.
        std::fs::write(tier.join("quantize_config.json"), "{}").unwrap();
        for (name, len) in [
            ("transformer.safetensors", 5_000_u64), // loaded
            ("connector.safetensors", 700),         // loaded
            ("vae_decoder.safetensors", 300),       // loaded
            ("vae_encoder.safetensors", 9_000),     // loaded for video conditioning
            ("audio_vae.safetensors", 8_000),       // loaded for audible continuity
            ("vocoder.safetensors", 7_000),         // loaded for audible continuity
            ("upsampler.safetensors", 6_000),       // loaded for stage two
        ] {
            std::fs::File::create(tier.join(name))
                .unwrap()
                .set_len(len)
                .unwrap();
        }
        // The tier's Gemma is its SIBLING (`<snapshot>/gemma`), not an override.
        let gemma = snapshot.join("gemma");
        std::fs::create_dir_all(&gemma).unwrap();
        std::fs::File::create(gemma.join("model.safetensors"))
            .unwrap()
            .set_len(4_000)
            .unwrap();

        let spec = LoadSpec::new(WeightsSource::Dir(tier.clone()));
        let fp = component_footprint(&spec).expect("footprint");

        assert_eq!(fp.dit, 11_700, "transformer + connector + upsampler");
        assert_eq!(
            fp.vae, 24_300,
            "video + conditioning + continuity audio codecs"
        );
        assert_eq!(fp.text_encoder, 4_000, "the sibling gemma/ dir");
        assert_eq!(fp.text_encoder + fp.dit + fp.vae, 40_000);
    }

    /// An unresolvable snapshot reports NO SIGNAL rather than erroring: the footprint is a pre-load
    /// ADMISSION signal, so "no signal" (⇒ the caller admits) beats refusing a job over an unreadable
    /// path. `load_components` surfaces the real error moments later.
    ///
    /// sc-13749: all three slots are pinned to 0. `text_encoder` can now be asserted deterministically —
    /// `gemma_dir_for` no longer consults any environment side-channel (deleted), so with no override and
    /// no `<root>/text_encoder` it resolves to nothing regardless of the runner's environment.
    #[test]
    fn component_footprint_reports_no_signal_rather_than_failing() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-ltx-snapshot".into()));
        let fp = component_footprint(&spec).expect("a missing snapshot is not a footprint error");
        assert_eq!(
            (fp.text_encoder, fp.dit, fp.vae),
            (0, 0, 0),
            "an unreadable snapshot must read as no signal, not an error"
        );
    }
}
