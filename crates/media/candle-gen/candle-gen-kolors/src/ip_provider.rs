//! Kolors **IP-Adapter-Plus** provider (sc-5488, epic 5480) — reference-image (identity) conditioning
//! on Kolors, the candle (Windows/CUDA) sibling of the `mlx-gen-kolors` IP-Adapter path. It reuses the
//! vendored SDXL IP stack the InstantID/IP-Adapter slices built ([`candle_gen_sdxl`]) with the Kolors
//! conditioning the txt2img `crate::pipeline` already speaks:
//!
//! - the reference image's identity tokens come from the **CLIP ViT-L/14-336** image encoder
//!   ([`ClipVisionEncoder`] at [`VisionConfig::vit_l_14_336`]) → the IP-Adapter "plus"
//!   [`Resampler`] (`image_proj.*`, [`ResamplerConfig::kolors_plus`]) — the 1024-d penultimate → 16×2048
//!   tokens (vs the SDXL slice's ViT-H/14 1280-d tower);
//! - the decoupled cross-attention K/V (`ip_adapter.*`, 70 pairs) are installed into the **vendored
//!   SDXL [`UNet2DConditionModel`]** exactly as for SDXL/InstantID;
//! - the text path is **ChatGLM3-6B** (the Kolors encoder) projected to the cross-attention width by the
//!   Kolors `encoder_hid_proj` (4096→2048), and the denoise runs the Kolors **leading-Euler** sampler
//!   (`KolorsEulerSampler`) — NOT the SDXL EulerAncestral — so the output matches the Kolors txt2img
//!   numerics; the IP tokens are merely injected at `ip_scale` alongside the projected text context.
//!
//! Why the vendored SDXL UNet (not `crate::unet::KolorsUNet`)? The txt2img Kolors UNet composes the
//! *stock* candle-transformers cross-attn blocks, which expose no decoupled-cross-attention seam. The
//! vendored SDXL stack is the only candle UNet carrying the IP install; since Kolors is an SDXL-family
//! UNet, its checkpoint loads into it 1:1 — the two Kolors deltas are handled outside the block stack:
//! the **5632** `add_embedding` (via [`UNet2DConditionModel::with_add_embedding`]) and the
//! `encoder_hid_proj` context projection (applied here, before [`UNet2DConditionModel::forward_instantid`],
//! since the vendored UNet's context arrives already at the cross-attention width).
//!
//! Two candle divergences carried from the SDXL slice hold: **CFG is uncond-first** (`[negative,
//! prompt]`, the Kolors txt2img convention), and the IP tokens live on the UNet
//! ([`UNet2DConditionModel::set_ip_context`], set once before the denoise — so
//! [`generate`](IpAdapterKolors::generate) takes `&mut self`). The uncond IP row is **literal zero
//! tokens** ([`IpImageEncoder::zeros_tokens`]).

use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::{AdapterSpec, Image, PreviewSink, Progress};
use candle_gen::quant::{QLinear, MLX_GROUP_SIZE};
use candle_gen::{CandleError, Result};
use candle_gen_sdxl::ip_adapter::{load_ip_kv_pairs, IpImageEncoder, Resampler, ResamplerConfig};
use candle_gen_sdxl::vision_encoder::{check_layer_count, ClipVisionEncoder, VisionConfig};
use candle_gen_sdxl::weights::Weights;
use candle_gen_sdxl::{
    denoise_curated_nag, load_vendored_unet_with_adapters, NagText, SdxlVaeDecoder,
    UNet2DConditionModel,
};

use crate::chatglm3::ChatGlmModel;
use crate::common::{self, CuratedSetup};
use crate::config::ChatGlmConfig;
use crate::pipeline::{
    curated_route, detect_packed_group, nag_negative_context, project_nag_text, sdxl_vae_config,
    SynchronizedPhase, VAE_SCALE,
};
use crate::sampler::KolorsEulerSampler;
use crate::tokenizer::KolorsTokenizer;

/// The IP-Adapter compute dtype. Kolors runs the whole stack at **f32** (the candle port recipe — a
/// single matmul dtype; = mlx's "f32 activations over bf16 weights"), so the vendored UNet, the CLIP
/// image encoder, the Resampler, and the SDXL VAE all load at f32 here too.
const DTYPE: DType = DType::F32;

/// Kolors `add_embedding` dims (the Kolors `unet/config.json`): `addition_time_embed_dim = 256`,
/// `projection_class_embeddings_input_dim = 5632` (pooled 4096 + 6·256) — vs SDXL's 2816. The vendored
/// UNet needs the `add_embedding` head the plain `forward` omits.
const ADDITION_TIME_EMBED_DIM: usize = 256;
const PROJECTION_INPUT_DIM: usize = 5632;

/// ChatGLM3 context width (`encoder_hid_proj` in-features).
const CONTEXT_DIM: usize = 4096;
/// The SDXL/Kolors UNet cross-attention width (`encoder_hid_proj` out-features = the IP token width).
const CROSS_ATTENTION_DIM: usize = 2048;

/// The Kolors ViT-L/14-336 CLIP crop size (the IP-Adapter image tower).
const KOLORS_IP_IMAGE_SIZE: usize = 336;

/// The IP-Adapter-Plus bundle file inside a `Kwai-Kolors/Kolors-IP-Adapter-Plus` snapshot: the
/// `image_proj` Resampler + the 70 `ip_adapter.{n}.to_k_ip/to_v_ip` decoupled-attn pairs.
const IP_BUNDLE_FILE: &str = "ip_adapter_plus_general.safetensors";

/// Default `ip_adapter_scale` for Kolors IP-Adapter-Plus (the mlx `KolorsGenerator` registry's
/// `IP_DEFAULT_SCALE`; matches the torch Kolors IP-Adapter default — 0.6, vs SDXL's 0.7).
pub const DEFAULT_IP_ADAPTER_SCALE: f32 = 0.6;

/// Paths to the Kolors IP-Adapter-Plus checkpoints.
#[derive(Clone)]
pub struct IpAdapterKolorsPaths {
    /// The `Kwai-Kolors/Kolors-diffusers` snapshot dir (`tokenizer/`, `text_encoder/` ChatGLM3-6B,
    /// `unet/` SDXL-family UNet, `vae/` SDXL VAE).
    pub kolors_base: PathBuf,
    /// The `Kwai-Kolors/Kolors-IP-Adapter-Plus` snapshot dir (`image_encoder/` CLIP ViT-L/14-336 +
    /// `ip_adapter_plus_general.safetensors`).
    pub ip_adapter: PathBuf,
    /// User LoRA/LoKr stack applied to the base Kolors UNet before the IP-Adapter overlay.
    pub adapters: Vec<AdapterSpec>,
}

/// One Kolors IP-Adapter generation request.
#[derive(Clone)]
pub struct IpAdapterKolorsRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Classifier-free guidance scale.
    pub guidance: f32,
    /// IP-Adapter scale (the decoupled cross-attn weight on the image tokens).
    pub ip_adapter_scale: f32,
    /// Curated unified-sampler selection (epic 7114, sc-7297). `None` (or `euler_discrete`) keeps the
    /// bespoke leading-Euler default byte-exact (N1); a curated
    /// [`Solver`](candle_gen::gen_core::sampling::Solver) name routes the IP denoise
    /// through [`denoise_curated_nag`] over the Kolors `DiscreteModelSampling`.
    pub sampler: Option<String>,
    /// Curated σ-schedule selection (epic 7114). `None` ⇒ the native leading schedule; a `Scheduler`
    /// name re-shapes σ. A non-default scheduler alone also engages the curated path.
    pub scheduler: Option<String>,
    pub seed: u64,
    /// Cooperative cancellation, checked before each denoise step (the engine contract).
    pub cancel: CancelFlag,
    /// The caller's live per-step latent preview sink (epic 16948, sc-16954). This provider is driven
    /// by name rather than through the registry, so the sink travels on the request instead of on a
    /// `GenerationRequest` -- the shape sc-16950 used for Krea's control route. The default (inert)
    /// sink leaves the render byte-identical. See [`crate::preview`].
    pub preview: PreviewSink,
    /// Normalized Attention Guidance on the UNet's text cross-attention (`None` or an inactive
    /// setting = off, the ordinary render). NAG replaces classifier-free guidance (`guidance` must be
    /// 1.0); the negative prompt's ChatGLM3 context is projected by the UNet's `encoder_hid_proj`
    /// like the positive, and the IP image tokens stay an unguided term.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
}

impl Default for IpAdapterKolorsRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: 50,
            guidance: 5.0,
            ip_adapter_scale: DEFAULT_IP_ADAPTER_SCALE,
            sampler: None,
            scheduler: None,
            seed: 0,
            cancel: CancelFlag::default(),
            // Inert by default: a caller that never sets a sink gets exactly today's render.
            preview: PreviewSink::default(),
            nag: None,
        }
    }
}

/// mmap an f32 [`VarBuilder`] over every `.safetensors` in `dir` (the ChatGLM3 encoder + UNet ship
/// sharded or single-file) — mirrors the txt2img pipeline's loader.
fn f32_vb(dir: &Path, device: &Device) -> Result<VarBuilder<'static>> {
    candle_gen::load_sorted_mmap(dir, DTYPE, device, "kolors-ip")
}

/// Resolve the CLIP image-encoder weight file from the IP-Adapter snapshot's `image_encoder/` dir:
/// `model.safetensors` then `model.fp16.safetensors` (the diffusers `image_encoder/` layout).
fn resolve_image_encoder(dir: &Path) -> Result<PathBuf> {
    if dir.is_file() {
        return Ok(dir.to_path_buf());
    }
    for name in ["model.safetensors", "model.fp16.safetensors"] {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(CandleError::Msg(format!(
        "kolors-ip: CLIP image encoder not found under {} (expected model.safetensors)",
        dir.display()
    )))
}

/// Loaded Kolors IP-Adapter model: the ChatGLM3 tokenizer + encoder, the `encoder_hid_proj` context
/// projection, the vendored SDXL UNet (with the IP K/V pairs installed + the 5632 `add_embedding`), the
/// CLIP ViT-L/14-336 image-token source, and the f32 SDXL VAE.
struct IpConditioningPhase {
    tokenizer: KolorsTokenizer,
    chatglm: ChatGlmModel,
    ip_encoder: IpImageEncoder,
}

struct IpDenoisePhase {
    /// Kolors-only: project the ChatGLM3 context (4096) to the cross-attention width (2048), applied
    /// here (the vendored UNet has no `encoder_hid_proj`, unlike [`crate::unet::KolorsUNet`]).
    encoder_hid_proj: QLinear,
    unet: UNet2DConditionModel,
}

struct IpResident {
    conditioning: IpConditioningPhase,
    denoise: IpDenoisePhase,
    vae: SdxlVaeDecoder,
}

pub struct IpAdapterKolors {
    resident: Option<IpResident>,
    paths: IpAdapterKolorsPaths,
    device: Device,
    memory_contract: Option<candle_gen::gen_core::MemoryProviderContract>,
    admitted_context: Option<candle_gen::gen_core::MemoryRunContext>,
    source_root: PathBuf,
    load_seal: Option<crate::memory_strategy::KolorsLoadSeal>,
}

impl IpAdapterKolors {
    /// Load the Kolors backbone (ChatGLM3 + SDXL-family UNet into the vendored stack + SDXL VAE) + the
    /// CLIP ViT-L/14-336 image encoder + the IP-Adapter-Plus Resampler, installing the decoupled-cross-
    /// attn K/V pairs into the UNet.
    pub fn load(paths: &IpAdapterKolorsPaths) -> Result<Self> {
        Self::load_internal(paths, None, None, None)
    }

    pub fn load_with_memory_context(
        paths: &IpAdapterKolorsPaths,
        context: candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        let seal = crate::memory_strategy::KolorsLoadSeal::capture_ip(paths)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let contract = seal.contract().clone();
        crate::memory_strategy::validate_bespoke_context(
            &contract,
            &paths.kolors_base,
            &context,
            true,
            false,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_internal(paths, Some(contract), Some(context), Some(seal))
    }

    fn load_internal(
        paths: &IpAdapterKolorsPaths,
        memory_contract: Option<candle_gen::gen_core::MemoryProviderContract>,
        admitted_context: Option<candle_gen::gen_core::MemoryRunContext>,
        load_seal: Option<crate::memory_strategy::KolorsLoadSeal>,
    ) -> Result<Self> {
        let device = candle_gen::default_device()?;
        let staged = admitted_context.as_ref().is_some_and(|context| {
            context.selection.strategy == candle_gen::gen_core::MemoryStrategy::StagedResidency
        });
        let resident = if staged {
            None
        } else {
            if let Some(seal) = &load_seal {
                seal.ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
            }
            let conditioning = Self::load_conditioning_phase(paths, &device)?;
            if let Some(seal) = &load_seal {
                seal.ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
            }
            let denoise = Self::load_denoise_phase(paths, &device)?;
            if let Some(seal) = &load_seal {
                seal.ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
            }
            let vae = Self::load_vae(paths, &device)?;
            Some(IpResident {
                conditioning,
                denoise,
                vae,
            })
        };

        Ok(Self {
            resident,
            paths: paths.clone(),
            device,
            memory_contract,
            admitted_context,
            source_root: paths.kolors_base.clone(),
            load_seal,
        })
    }

    fn load_conditioning_phase(
        paths: &IpAdapterKolorsPaths,
        device: &Device,
    ) -> Result<IpConditioningPhase> {
        let base = paths.kolors_base.as_path();
        let tokenizer = KolorsTokenizer::from_dir(base.join("tokenizer"))?;
        let text_group =
            detect_packed_group(&base.join("text_encoder/config.json"))?.unwrap_or(MLX_GROUP_SIZE);
        let chatglm = ChatGlmModel::new_gs(
            ChatGlmConfig::chatglm3_6b(),
            f32_vb(&base.join("text_encoder"), device)?,
            text_group,
        )?;

        let bundle = paths.ip_adapter.join(IP_BUNDLE_FILE);
        let ipa = Weights::from_file(&bundle, device, DTYPE)
            .map_err(|e| CandleError::Msg(format!("kolors-ip: load bundle {bundle:?}: {e}")))?;
        let resampler =
            Resampler::from_weights(&ipa, "image_proj", &ResamplerConfig::kolors_plus())?;
        let enc_cfg = VisionConfig::vit_l_14_336();
        let enc_path = resolve_image_encoder(&paths.ip_adapter.join("image_encoder"))?;
        let enc_w = Weights::from_file(&enc_path, device, DTYPE).map_err(|e| {
            CandleError::Msg(format!(
                "kolors-ip: load CLIP image encoder {enc_path:?}: {e}"
            ))
        })?;
        check_layer_count(&enc_w, &enc_cfg)?;
        let encoder = ClipVisionEncoder::from_weights(&enc_w, &enc_cfg)?;
        Ok(IpConditioningPhase {
            tokenizer,
            chatglm,
            ip_encoder: IpImageEncoder::new(encoder, resampler, KOLORS_IP_IMAGE_SIZE),
        })
    }

    fn load_denoise_phase(paths: &IpAdapterKolorsPaths, device: &Device) -> Result<IpDenoisePhase> {
        let base = paths.kolors_base.as_path();

        // Vendored SDXL UNet from the Kolors `unet/` weights. One mmap'd VarBuilder feeds the UNet body,
        // the 5632 `add_embedding` head, and the `encoder_hid_proj` (all in the same checkpoint).
        let vs = f32_vb(&base.join("unet"), device)?;
        let mut unet = load_vendored_unet_with_adapters(
            base,
            device,
            DTYPE,
            &paths.adapters,
            ADDITION_TIME_EMBED_DIM,
            PROJECTION_INPUT_DIM,
        )?;
        let unet_group =
            detect_packed_group(&base.join("unet/config.json"))?.unwrap_or(MLX_GROUP_SIZE);
        let encoder_hid_proj = QLinear::linear_detect_gs(
            CONTEXT_DIM,
            CROSS_ATTENTION_DIM,
            &vs,
            "encoder_hid_proj",
            true,
            unet_group,
        )?;

        // IP-Adapter-Plus bundle: the Resampler (`image_proj.*`) + the decoupled K/V pairs
        // (`ip_adapter.*`), both at the UNet dtype.
        let bundle = paths.ip_adapter.join(IP_BUNDLE_FILE);
        let ipa = Weights::from_file(&bundle, device, DTYPE)
            .map_err(|e| CandleError::Msg(format!("kolors-ip: load bundle {bundle:?}: {e}")))?;
        unet.install_ip_adapter(load_ip_kv_pairs(&ipa)?)?;

        Ok(IpDenoisePhase {
            encoder_hid_proj,
            unet,
        })
    }

    fn load_vae(paths: &IpAdapterKolorsPaths, device: &Device) -> Result<SdxlVaeDecoder> {
        SdxlVaeDecoder::new_with_scale(
            f32_vb(&paths.kolors_base.join("vae"), device)?,
            3,
            &sdxl_vae_config(),
            VAE_SCALE,
        )
    }

    /// Reference-image T2I: condition the Kolors generation on `reference`'s CLIP-ViT-L/14-336 identity
    /// tokens at `req.ip_adapter_scale`, denoising with the Kolors leading-Euler sampler.
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &mut self,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct(&crate::descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(
                self.paths.adapters.len(),
                "candle-gen-kolors/src/ip_provider.rs",
            );
            candle_gen::execution::policy("direct_route", "kolors/ip_provider/generate".into());
            let image = self
                .generate(req, reference, &mut report_progress)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate(
        &mut self,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if self.admitted_context.is_some() {
            return Err(CandleError::Msg(
                "kolors-ip: admitted model requires generate_with_memory_context".into(),
            ));
        }
        self.generate_inner(req, reference, on_progress)
    }

    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &mut self,
        context: &candle_gen::gen_core::MemoryRunContext,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct(&crate::descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(
                self.paths.adapters.len(),
                "candle-gen-kolors/src/ip_provider.rs",
            );
            candle_gen::execution::policy(
                "direct_route",
                "kolors/ip_provider/generate_with_memory_context".into(),
            );
            let image = self
                .generate_with_memory_context(context, req, reference, &mut report_progress)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate_with_memory_context(
        &mut self,
        context: &candle_gen::gen_core::MemoryRunContext,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let admitted = self
            .admitted_context
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-ip: missing admitted context".into()))?;
        let contract = self
            .memory_contract
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-ip: missing memory contract".into()))?;
        if admitted != context {
            return Err(CandleError::Msg(
                "kolors-ip: request memory context changed after load".into(),
            ));
        }
        crate::memory_strategy::validate_bespoke_context(
            contract,
            &self.source_root,
            context,
            true,
            false,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        self.load_seal
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-ip: missing artifact seal".into()))?
            .ensure_unchanged()
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        // sc-20762 review: bind the request to the admitted memory key and run it inside the shared
        // Candle execution handle lifecycle, so cancellation/error cleanup and double-finish
        // rejection match every peer route.
        let mut handle = crate::memory_strategy::bespoke_prepare_execution(
            crate::memory_strategy::IP_PROVIDER_ID,
            self.device.clone(),
            contract,
            context,
            req.width,
            req.height,
            false,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        let result = if context.selection.strategy
            == candle_gen::gen_core::MemoryStrategy::StagedResidency
        {
            self.generate_staged(req, reference, on_progress)
        } else {
            self.generate_inner(req, reference, on_progress)
        };
        let outcome = match &result {
            Ok(_) => candle_gen::gen_core::MemoryRunOutcome::Complete,
            Err(CandleError::Canceled) => candle_gen::gen_core::MemoryRunOutcome::Canceled,
            Err(error) => candle_gen::gen_core::MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        // `finish` performs the device synchronization the contract's cleanup semantics promise.
        let cleanup = handle
            .finish(outcome)
            .map_err(|error| CandleError::Msg(error.to_string()));
        match (result, cleanup) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(image), Ok(())) => Ok(image),
        }
    }

    fn generate_inner(
        &mut self,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let resident = self.resident.as_mut().ok_or_else(|| {
            CandleError::Msg("kolors-ip: resident execution has no resident components".into())
        })?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        common::reject_zero_steps("kolors ip-adapter", req.steps)?;
        let guidance = candle_gen::execution::f32_policy("kolors/direct_guidance", req.guidance);
        let use_guide = guidance > 1.0;
        candle_gen::execution::policy(
            "kolors/ip_provider/use_guide",
            format!("{use_guide:?}").into(),
        );

        // Everything that borrows `&self`, computed into owned values BEFORE the `&mut self.unet`
        // `set_ip_context` (so the disjoint-field borrows don't overlap — the SDXL/InstantID pattern).
        // CFG batch is [neg, pos] = uncond-first (the Kolors txt2img convention); without guidance only
        // the positive branch is built. Shared CFG-concat (sc-9001); the ChatGLM3 encode stays local
        // (its immutable `&self` borrow ends before the `&mut self.unet` call below).
        let (context, pooled, batch, nag_context) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let (context, pooled, batch) = common::cfg_batch_context(
                    &req.prompt,
                    &req.negative,
                    use_guide,
                    // sc-18317: this provider is driven directly by the worker through its own
                    // `IpAdapterKolorsRequest`, which carries no `GenerationMemory` and therefore no execution
                    // selection — so the mode is this lane's fixed convention, stated rather than
                    // implied. `cfg_batch_context` still refuses anything else.
                    candle_gen::gen_core::CfgBatching::Batched,
                    |p| Self::encode_with(&resident.conditioning, p),
                )?;
                // NAG: the negative prompt's raw ChatGLM3 context, encoded once (CFG off).
                let nag_context =
                    nag_negative_context(req.nag.as_ref(), use_guide, NAG_FAMILY, |p| {
                        Self::encode_with(&resident.conditioning, p)
                    })?;
                // Project the ChatGLM3 context to the cross-attention width once up front — the vendored UNet
                Ok((context, pooled, batch, nag_context))
            },
        )?;
        // (unlike `KolorsUNet`) has no `encoder_hid_proj`, so its context must already be 2048-wide.
        let projected = resident.denoise.encoder_hid_proj.forward(&context)?;
        let nag = bind_nag(
            &resident.denoise.encoder_hid_proj,
            nag_context.as_ref(),
            req,
        )?;
        let time_ids = common::build_time_ids(&self.device, batch, req.height, req.width)?;
        // The IP lane's genuine drift: the CFG-batched (uncond zeros-first) reference image tokens.
        let ip_tokens =
            Self::ip_tokens_with(&resident.conditioning, reference, use_guide, &self.device)?;

        let (lat_h, lat_w) = ((req.height / 8) as usize, (req.width / 8) as usize);

        // Set the IP image tokens on the UNet (constant across the denoise) — picked up by BOTH the
        // native and curated denoise paths via `forward_instantid`'s decoupled-attn branch.
        resident.denoise.unet.set_ip_context(
            Some(&ip_tokens),
            candle_gen::execution::f64_policy(
                "kolors/ip_adapter_scale",
                req.ip_adapter_scale as f64,
            ),
        )?;

        // Curated unified-sampler path (epic 7114, sc-7297): a curated solver name (≠ the native
        // `euler_discrete`) OR a curated scheduler routes the IP denoise through the additive
        // k-diffusion `denoise_curated`, which threads the decoupled-attn IP tokens (set above) through
        // the curated solver. The native leading-Euler default stays byte-exact (N1). The decision is
        // the shared [`curated_route`] (sc-8984) so the three Kolors entry points can't drift.
        let curated = curated_route(req.sampler.as_deref(), req.scheduler.as_deref());

        let latents = if let Some(sampler_name) = curated {
            // k-diffusion VE-σ sampling over the Kolors `DiscreteModelSampling`. A scheduler-only curated
            // run keeps `euler_discrete` (a non-solver alias) ⇒ the driver's euler fallback (N3). Shared
            // curated-σ setup (sc-9001) from the SAME launch-portable seeded noise as the native path.
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let setup = CuratedSetup::new(req.scheduler.as_deref(), req.steps, &noise)?;
            // Pure IP: no ControlNet branch (`controls = &[]`); `projected` is the UNet cross-attn
            // conditioning (and fills the unused `controlnet_encoder` slot).
            // The curated lane denoises in raw VE sigma-space, so the preview
            // renormalizes before projecting (sc-16954). Built per image.
            let preview = crate::preview::ve_hook(&req.preview);
            denoise_curated_nag(
                &resident.denoise.unet,
                Some(sampler_name),
                &setup.model_sampling,
                &setup.sigmas,
                setup.prior,
                &projected,
                &pooled,
                &time_ids,
                req.guidance as f64,
                DTYPE,
                req.seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                &[],
                &projected,
                nag.as_ref(),
            )?
        } else {
            let sampler = KolorsEulerSampler::new(req.steps).map_err(CandleError::Msg)?;
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let latents = (noise * sampler.init_noise_sigma() as f64)?;
            denoise_ip_native(
                &sampler,
                latents,
                IpDenoiseText {
                    unet: &resident.denoise.unet,
                    projected: &projected,
                    pooled: &pooled,
                    time_ids: &time_ids,
                    nag: nag.as_ref(),
                },
                use_guide,
                req.guidance,
                &req.cancel,
                on_progress,
                &req.preview,
            )?
        };

        on_progress(Progress::Decoding);
        // IP-Adapter lane does not carry a PiD decoder (base txt2img is the shipping PiD path,
        // epic 7840 / sc-7853); native SDXL VAE decode.
        common::decode(&resident.vae, None, &latents)
    }

    /// True request-authoritative staged execution: ChatGLM + CLIP/Resampler are released before
    /// the IP-installed UNet is materialized, and the UNet is released before the F32 VAE opens.
    fn generate_staged(
        &mut self,
        req: &IpAdapterKolorsRequest,
        reference: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        common::reject_zero_steps("kolors ip-adapter", req.steps)?;
        let guidance = candle_gen::execution::f32_policy("kolors/direct_guidance", req.guidance);
        let use_guide = guidance > 1.0;
        candle_gen::execution::policy(
            "kolors/ip_provider/use_guide",
            format!("{use_guide:?}").into(),
        );

        let conditioning = SynchronizedPhase::new(
            {
                self.load_seal
                    .as_ref()
                    .expect("admitted staged route has a load seal")
                    .ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                Self::load_conditioning_phase(&self.paths, &self.device)?
            },
            self.device.clone(),
        );
        let (context, pooled, batch, nag_context) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let (context, pooled, batch) = common::cfg_batch_context(
                    &req.prompt,
                    &req.negative,
                    use_guide,
                    candle_gen::gen_core::CfgBatching::Batched,
                    |prompt| Self::encode_with(&conditioning, prompt),
                )?;
                let nag_context =
                    nag_negative_context(req.nag.as_ref(), use_guide, NAG_FAMILY, |prompt| {
                        Self::encode_with(&conditioning, prompt)
                    })?;
                Ok((context, pooled, batch, nag_context))
            },
        )?;
        let time_ids = common::build_time_ids(&self.device, batch, req.height, req.width)?;
        let ip_tokens = Self::ip_tokens_with(&conditioning, reference, use_guide, &self.device)?;
        conditioning.release()?;

        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let mut denoise = SynchronizedPhase::new(
            {
                self.load_seal
                    .as_ref()
                    .expect("admitted staged route has a load seal")
                    .ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                Self::load_denoise_phase(&self.paths, &self.device)?
            },
            self.device.clone(),
        );
        let projected = denoise.encoder_hid_proj.forward(&context)?;
        let nag = bind_nag(&denoise.encoder_hid_proj, nag_context.as_ref(), req)?;
        denoise.unet.set_ip_context(
            Some(&ip_tokens),
            candle_gen::execution::f64_policy(
                "kolors/ip_adapter_scale",
                req.ip_adapter_scale as f64,
            ),
        )?;
        let (lat_h, lat_w) = ((req.height / 8) as usize, (req.width / 8) as usize);
        let curated = curated_route(req.sampler.as_deref(), req.scheduler.as_deref());
        let latents = if let Some(sampler_name) = curated {
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let setup = CuratedSetup::new(req.scheduler.as_deref(), req.steps, &noise)?;
            let preview = crate::preview::ve_hook(&req.preview);
            denoise_curated_nag(
                &denoise.unet,
                Some(sampler_name),
                &setup.model_sampling,
                &setup.sigmas,
                setup.prior,
                &projected,
                &pooled,
                &time_ids,
                req.guidance as f64,
                DTYPE,
                req.seed,
                &req.cancel,
                on_progress,
                Some(&preview),
                &[],
                &projected,
                nag.as_ref(),
            )?
        } else {
            let sampler = KolorsEulerSampler::new(req.steps).map_err(CandleError::Msg)?;
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let current = (noise * sampler.init_noise_sigma() as f64)?;
            denoise_ip_native(
                &sampler,
                current,
                IpDenoiseText {
                    unet: &denoise.unet,
                    projected: &projected,
                    pooled: &pooled,
                    time_ids: &time_ids,
                    nag: nag.as_ref(),
                },
                use_guide,
                req.guidance,
                &req.cancel,
                on_progress,
                &req.preview,
            )?
        };
        denoise.release()?;

        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let vae = SynchronizedPhase::new(
            {
                self.load_seal
                    .as_ref()
                    .expect("admitted staged route has a load seal")
                    .ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                Self::load_vae(&self.paths, &self.device)?
            },
            self.device.clone(),
        );
        on_progress(Progress::Decoding);
        let image = common::decode(&vae, None, &latents)?;
        vae.release()?;
        Ok(image)
    }
}

/// The NAG family name of the Kolors IP-Adapter route in the execution receipt.
const NAG_FAMILY: &str = "kolors_ip_adapter";

/// The NAG negative text of this request on the UNet text cross-attention, projected like the
/// positive context (`None` without active NAG).
fn bind_nag(
    encoder_hid_proj: &QLinear,
    negative_context: Option<&Tensor>,
    req: &IpAdapterKolorsRequest,
) -> Result<Option<NagText>> {
    negative_context
        .zip(req.nag.as_ref())
        .map(|(negative, config)| project_nag_text(NAG_FAMILY, encoder_hid_proj, negative, config))
        .transpose()
}

/// The UNet and its step-invariant text conditioning for one IP denoise: the projected context,
/// pooled text and `time_ids` (CFG-batched under CFG, else the prompt row) and the NAG negative text.
/// The IP image tokens are already set on the UNet.
pub(crate) struct IpDenoiseText<'a> {
    pub(crate) unet: &'a UNet2DConditionModel,
    pub(crate) projected: &'a Tensor,
    pub(crate) pooled: &'a Tensor,
    pub(crate) time_ids: &'a Tensor,
    pub(crate) nag: Option<&'a NagText>,
}

impl crate::sampler::KolorsLeadingEulerForward for IpDenoiseText<'_> {
    fn predict_eps(&self, model_in: &Tensor, timestep: f64, _step_index: usize) -> Result<Tensor> {
        Ok(self.unet.forward_instantid_nag(
            model_in,
            timestep,
            self.projected,
            self.pooled,
            self.time_ids,
            None,
            None,
            self.nag,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_ip_native(
    sampler: &KolorsEulerSampler,
    latents: Tensor,
    text: IpDenoiseText<'_>,
    use_guide: bool,
    guidance: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Tensor> {
    // NAG replaces classifier-free guidance; the uncond row it would need is not built.
    if use_guide && text.nag.is_some() {
        return Err(CandleError::Unsupported(format!(
            "{NAG_FAMILY}: NAG requires CFG off (guidance 1.0)"
        )));
    }
    crate::sampler::run_leading_euler(
        sampler,
        latents,
        use_guide,
        guidance,
        text,
        cancel,
        None,
        on_progress,
        preview,
    )
}

impl IpAdapterKolors {
    /// Encode one prompt → `(context [1, 256, 4096], pooled [1, 4096])` via the ChatGLM3 encoder. Stays
    /// local (borrows `&self.tokenizer` / `&self.chatglm`); passed as a closure to the shared
    /// [`common::cfg_batch_context`], so only the CFG convention is shared, not the ChatGLM3 plumbing.
    fn encode_with(conditioning: &IpConditioningPhase, prompt: &str) -> Result<(Tensor, Tensor)> {
        let tokens = conditioning.tokenizer.encode(prompt)?;
        Ok(conditioning.chatglm.encode_prompt(&tokens)?)
    }

    /// Build the CFG-batched IP tokens from the reference image. **Uncond-first**: under CFG the uncond
    /// row is literal **zero tokens** (the IP-Adapter convention) stacked *before* the positive row.
    /// The IP lane's genuine drift — NOT shared with the txt2img / control lanes.
    fn ip_tokens_with(
        conditioning: &IpConditioningPhase,
        reference: &Image,
        use_guide: bool,
        device: &Device,
    ) -> Result<Tensor> {
        let tokens = conditioning.ip_encoder.tokens(reference, device)?; // [1, 16, 2048]
        if use_guide {
            let zeros = conditioning.ip_encoder.zeros_tokens(device)?;
            Ok(Tensor::cat(&[&zeros, &tokens], 0)?) // uncond (zeros) first, then cond
        } else {
            Ok(tokens)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The request defaults match the Kolors IP-Adapter production knobs (1024², 50 steps, CFG 5.0, ip
    /// scale 0.6).
    #[test]
    fn request_defaults() {
        let r = IpAdapterKolorsRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 50);
        assert_eq!(r.guidance, 5.0);
        assert_eq!(r.ip_adapter_scale, DEFAULT_IP_ADAPTER_SCALE);
        assert_eq!(DEFAULT_IP_ADAPTER_SCALE, 0.6);
        // The curated knobs default to None ⇒ the bespoke leading-Euler path (N1 byte-exact).
        assert!(r.sampler.is_none() && r.scheduler.is_none());
        assert!(!r.cancel.is_cancelled());
    }

    /// The Kolors `add_embedding` projection input is 5632 (pooled 4096 + 6·256) — vs SDXL's 2816 —
    /// pinning the one numeric delta that lets the vendored SDXL UNet carry the Kolors checkpoint.
    #[test]
    fn kolors_add_embedding_dims() {
        assert_eq!(ADDITION_TIME_EMBED_DIM, 256);
        assert_eq!(PROJECTION_INPUT_DIM, 4096 + 6 * 256);
        assert_eq!(CONTEXT_DIM, 4096);
        assert_eq!(CROSS_ATTENTION_DIM, 2048);
    }

    /// `resolve_image_encoder`: a directory resolves `model.safetensors`; a direct file is used as-is; a
    /// missing dir errors loudly.
    #[test]
    fn image_encoder_resolution() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        assert!(resolve_image_encoder(&dir).is_err());
        let f = dir.join("model.safetensors");
        std::fs::write(&f, b"x").unwrap();
        assert_eq!(resolve_image_encoder(&dir).unwrap(), f);
        assert_eq!(resolve_image_encoder(&f).unwrap(), f);
    }
}
