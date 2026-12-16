//! Kolors **ControlNet (strict pose)** provider (sc-5489, epic 5480) — reference-pose conditioning on
//! Kolors, the candle (Windows/CUDA) sibling of the `mlx-gen-kolors` ControlNet path. It reuses the
//! same vendored SDXL stack the Kolors IP-Adapter slice ([`crate::ip_provider`]) stands on, swapping the
//! IP-Adapter overlay for a diffusers **`ControlNetModel`**:
//!
//! - a rendered OpenPose skeleton (the worker draws it at the request size) is normalized to `[0,1]`
//!   and embedded ONCE by the ControlNet's `controlnet_cond_embedding` conv stack
//!   ([`ControlNet::embed_cond`], step-invariant);
//! - each denoise step the Kolors ControlNet — an SDXL-family encoder copy ([`ControlNet`], built from
//!   [`ControlNetConfig::kolors`]) — emits the per-down-block + mid `ControlResiduals` (scaled by
//!   `control_scale`), which the vendored SDXL [`UNet2DConditionModel::forward_instantid`] adds into its
//!   skip connections + mid output (the same residual seam InstantID rides on);
//! - the text path is **ChatGLM3-6B** (the Kolors encoder); the denoise runs the Kolors **leading-Euler**
//!   sampler (`KolorsEulerSampler`) — NOT the SDXL EulerAncestral — so the numerics match Kolors txt2img.
//!
//! The Kolors `ControlNetModel` carries its **own** `encoder_hid_proj` (4096→2048), trained separately
//! from the UNet's — so the raw ChatGLM3 context is projected **twice**: once by the UNet's
//! `encoder_hid_proj` (for the base cross-attentions) and once by the ControlNet's (for the control
//! branch's cross-attentions). No IP-Adapter K/V is installed, so [`UNet2DConditionModel::forward_instantid`]
//! runs as a plain SDXL UNet + control residuals (the decoupled-attn branch is `None`-guarded).
//!
//! Like the SDXL/InstantID/Kolors-IP lanes, **CFG is uncond-first** (`[negative, prompt]`, the Kolors
//! txt2img convention), and the control branch runs on **both** CFG passes (the diffusers
//! `guess_mode=False` rule). The provider is a plain struct driven **directly** by the worker (a bespoke
//! pose stream, like [`crate::ip_provider::IpAdapterKolors`]), not a gen-core-registered generator — the
//! registered `kolors` descriptor stays txt2img-only.

use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::{self as nn, Linear, Module, VarBuilder};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::{AdapterSpec, Image, PidWeights, PreviewSink, Progress};
use candle_gen::quant::{QLinear, MLX_GROUP_SIZE};
use candle_gen::{CandleError, Result};
use candle_gen_pid::{PidDecoder, PidEngine};

use candle_gen_sdxl::{
    denoise_curated_nag, load_vendored_unet_with_adapters, preprocess_control_image,
    ControlContext, ControlNet, ControlNetConfig, NagText, SdxlVaeDecoder, UNet2DConditionModel,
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

/// The control compute dtype. Kolors runs the whole stack at **f32** (the candle port recipe — a single
/// matmul dtype), so the vendored UNet, the ControlNet, and the SDXL VAE all load at f32 here too.
const DTYPE: DType = DType::F32;

/// Kolors `add_embedding` dims (the Kolors `unet/config.json` AND the `Kolors-ControlNet-*/config.json`):
/// `addition_time_embed_dim = 256`, `projection_class_embeddings_input_dim = 5632` (pooled 4096 + 6·256)
/// — vs SDXL's 2816. The vendored UNet needs the `add_embedding` head the plain `forward` omits; the
/// ControlNet builds its matching head from [`ControlNetConfig::kolors`].
const ADDITION_TIME_EMBED_DIM: usize = 256;
const PROJECTION_INPUT_DIM: usize = 5632;

/// ChatGLM3 context width (the `encoder_hid_proj` in-features, on BOTH the UNet and the ControlNet).
const CONTEXT_DIM: usize = 4096;
/// The SDXL/Kolors UNet cross-attention width (the `encoder_hid_proj` out-features).
const CROSS_ATTENTION_DIM: usize = 2048;

/// Default ControlNet conditioning scale (the strict-pose tier — parity with the Qwen control slice and
/// the mlx Kolors ControlNet path).
pub const DEFAULT_CONTROL_SCALE: f32 = 1.0;

fn control_report_descriptor() -> candle_gen::gen_core::ModelDescriptor {
    let mut descriptor = crate::descriptor();
    descriptor.id = "kolors_control";
    descriptor
}

/// Paths to the Kolors ControlNet checkpoints.
#[derive(Clone)]
pub struct KolorsControlPaths {
    /// The `Kwai-Kolors/Kolors-diffusers` snapshot dir (`tokenizer/`, `text_encoder/` ChatGLM3-6B,
    /// `unet/` SDXL-family UNet, `vae/` SDXL VAE).
    pub kolors_base: PathBuf,
    /// The `Kwai-Kolors/Kolors-ControlNet-Pose` checkpoint — a single `.safetensors` file or a dir
    /// (`diffusion_pytorch_model.safetensors`).
    pub controlnet: PathBuf,
    /// User LoRA/LoKr stack applied to the base Kolors UNet before ControlNet residuals.
    pub adapters: Vec<AdapterSpec>,
}

/// One Kolors ControlNet (strict-pose) generation request.
#[derive(Clone)]
pub struct KolorsControlRequest {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// Classifier-free guidance scale.
    pub guidance: f32,
    /// ControlNet conditioning scale on the pose residuals.
    pub control_scale: f32,
    /// Curated unified-sampler selection (epic 7114, sc-7297). `None` (or `euler_discrete`) keeps the
    /// bespoke leading-Euler default byte-exact (N1); a curated
    /// [`Solver`](candle_gen::gen_core::sampling::Solver) name routes the pose-control
    /// denoise through [`denoise_curated_nag`] over the Kolors `DiscreteModelSampling`.
    pub sampler: Option<String>,
    /// Curated σ-schedule selection (epic 7114). `None` ⇒ the native leading schedule; a `Scheduler`
    /// name re-shapes σ. A non-default scheduler alone also engages the curated path.
    pub scheduler: Option<String>,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8044): when `true` **and** the model was
    /// loaded with [`with_pid`](KolorsControl::with_pid), the final latent is decoded by the `sdxl` PiD
    /// student (4× SR → 2K/4K) instead of the native SDXL VAE (Kolors composes the SDXL VAE). `false`
    /// (default) keeps the VAE decode.
    pub use_pid: bool,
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
    /// only, and the ControlNet reads its own projection of the positive caption, unguided.
    pub nag: Option<candle_gen::gen_core::NagConfig>,
}

impl Default for KolorsControlRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative: String::new(),
            width: 1024,
            height: 1024,
            steps: 50,
            guidance: 5.0,
            control_scale: DEFAULT_CONTROL_SCALE,
            sampler: None,
            scheduler: None,
            seed: 0,
            use_pid: false,
            cancel: CancelFlag::default(),
            // Inert by default: a caller that never sets a sink gets exactly today's render.
            preview: PreviewSink::default(),
            nag: None,
        }
    }
}

/// mmap an f32 [`VarBuilder`] over every `.safetensors` in `dir` (the ChatGLM3 encoder + UNet ship
/// sharded or single-file) — mirrors the txt2img pipeline / IP-Adapter loaders.
fn f32_vb(dir: &Path, device: &Device) -> Result<VarBuilder<'static>> {
    candle_gen::load_sorted_mmap(dir, DTYPE, device, "kolors-control")
}

/// Resolve the ControlNet weight **file** from a dir-or-file path (the diffusers `ControlNetModel`
/// layout: a single `diffusion_pytorch_model(.fp16).safetensors`).
fn resolve_controlnet_file(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    for name in [
        "diffusion_pytorch_model.safetensors",
        "diffusion_pytorch_model.fp16.safetensors",
    ] {
        let p = path.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(CandleError::Msg(format!(
        "kolors-control: ControlNet weights not found under {} (expected a \
         diffusion_pytorch_model.safetensors or a direct .safetensors file)",
        path.display()
    )))
}

/// Loaded Kolors ControlNet model: the ChatGLM3 tokenizer + encoder, the UNet's `encoder_hid_proj`
/// context projection, the vendored SDXL UNet (NO IP installed — plain SDXL + control residuals), the
/// Kolors ControlNet + its OWN `encoder_hid_proj`, and the f32 SDXL VAE.
struct ControlConditioningPhase {
    tokenizer: KolorsTokenizer,
    chatglm: ChatGlmModel,
}

struct ControlDenoisePhase {
    /// The UNet's ChatGLM3 context projection (4096 → 2048), applied before the base cross-attentions
    /// (the vendored UNet has no `encoder_hid_proj`, unlike [`crate::unet::KolorsUNet`]).
    encoder_hid_proj: QLinear,
    unet: UNet2DConditionModel,
    /// The ControlNet's OWN ChatGLM3 context projection (4096 → 2048), trained separately from the
    /// UNet's, applied before the control branch's cross-attentions.
    cn_encoder_hid_proj: Linear,
    controlnet: ControlNet,
}

struct ControlDecodePhase {
    vae: SdxlVaeDecoder,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8044), attached via [`with_pid`](Self::with_pid).
    /// Kolors composes the SDXL VAE, so it loads the `sdxl` student (same tag as the base Kolors provider).
    pid: Option<PidEngine>,
}

struct ControlResident {
    conditioning: ControlConditioningPhase,
    denoise: ControlDenoisePhase,
    decode: ControlDecodePhase,
}

pub struct KolorsControl {
    resident: Option<ControlResident>,
    paths: KolorsControlPaths,
    pid_spec: Option<PidWeights>,
    device: Device,
    memory_contract: Option<candle_gen::gen_core::MemoryProviderContract>,
    admitted_context: Option<candle_gen::gen_core::MemoryRunContext>,
    source_root: PathBuf,
    load_seal: Option<crate::memory_strategy::KolorsLoadSeal>,
}

impl KolorsControl {
    /// Load the Kolors backbone (ChatGLM3 + SDXL-family UNet into the vendored stack + SDXL VAE) + the
    /// Kolors `ControlNetModel` (encoder copy + its own `encoder_hid_proj`). No IP-Adapter K/V is
    /// installed — the control branch is the only conditioning overlay.
    pub fn load(paths: &KolorsControlPaths) -> Result<Self> {
        Self::load_internal(paths, None, None, None, None)
    }

    pub fn load_with_memory_context(
        paths: &KolorsControlPaths,
        context: candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        if context.use_pid {
            return Err(CandleError::Msg(
                "kolors-control: PiD admission requires load_with_memory_context_and_pid".into(),
            ));
        }
        let seal = crate::memory_strategy::KolorsLoadSeal::capture_control(paths, None)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let contract = seal.contract().clone();
        crate::memory_strategy::validate_bespoke_context(
            &contract,
            &paths.kolors_base,
            &context,
            // The strict-pose route always consumes the rendered skeleton as its one conditioning
            // reference (sc-20762 review); admission must state it rather than claim none.
            true,
            context.use_pid,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_internal(paths, None, Some(contract), Some(context), Some(seal))
    }

    pub fn load_with_memory_context_and_pid(
        paths: &KolorsControlPaths,
        pid: Option<&PidWeights>,
        context: candle_gen::gen_core::MemoryRunContext,
    ) -> Result<Self> {
        let seal = crate::memory_strategy::KolorsLoadSeal::capture_control(paths, pid)
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        let contract = seal.contract().clone();
        crate::memory_strategy::validate_bespoke_context(
            &contract,
            &paths.kolors_base,
            &context,
            true,
            pid.is_some(),
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        Self::load_internal(
            paths,
            pid.cloned(),
            Some(contract),
            Some(context),
            Some(seal),
        )
    }

    fn load_internal(
        paths: &KolorsControlPaths,
        pid_spec: Option<PidWeights>,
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
            let decode = Self::load_decode_phase(paths, pid_spec.as_ref(), &device)?;
            Some(ControlResident {
                conditioning,
                denoise,
                decode,
            })
        };
        Ok(Self {
            resident,
            paths: paths.clone(),
            pid_spec,
            device,
            memory_contract,
            admitted_context,
            source_root: paths.kolors_base.clone(),
            load_seal,
        })
    }

    fn load_conditioning_phase(
        paths: &KolorsControlPaths,
        device: &Device,
    ) -> Result<ControlConditioningPhase> {
        let base = paths.kolors_base.as_path();
        let tokenizer = KolorsTokenizer::from_dir(base.join("tokenizer"))?;
        let text_group =
            detect_packed_group(&base.join("text_encoder/config.json"))?.unwrap_or(MLX_GROUP_SIZE);
        let chatglm = ChatGlmModel::new_gs(
            ChatGlmConfig::chatglm3_6b(),
            f32_vb(&base.join("text_encoder"), device)?,
            text_group,
        )?;
        Ok(ControlConditioningPhase { tokenizer, chatglm })
    }

    fn load_denoise_phase(
        paths: &KolorsControlPaths,
        device: &Device,
    ) -> Result<ControlDenoisePhase> {
        let base = paths.kolors_base.as_path();

        // Vendored SDXL UNet from the Kolors `unet/` weights + the 5632 `add_embedding` head + the UNet's
        // `encoder_hid_proj` (all in the same checkpoint). NOTE: no `install_ip_adapter` — `forward_instantid`
        // then runs as a plain SDXL UNet (its decoupled-attn branch is `None`-guarded) + control residuals.
        let vs = f32_vb(&base.join("unet"), device)?;
        let unet = load_vendored_unet_with_adapters(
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

        // Kolors ControlNet (a diffusers SDXL-family `ControlNetModel`) + its OWN `encoder_hid_proj`.
        let cn_file = resolve_controlnet_file(&paths.controlnet)?;
        let cn_plan = crate::weight_plan::controlnet_load_plan();
        let cn_src = candle_gen::gen_core::WeightsSource::File(cn_file.clone());
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let mut hooks = candle_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let (cn_vb, _receipt) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &cn_plan,
            "controlnet",
            &cn_src,
            None,
            None,
            &cancel,
            &mut hooks,
            |_compiled| candle_gen::mmap_var_builder(&[cn_file], DTYPE, device),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |_compiled, vb| Ok(vb),
            |vb, receipt| Ok((vb, receipt)),
        )?;
        let cn_encoder_hid_proj = nn::linear(
            CONTEXT_DIM,
            CROSS_ATTENTION_DIM,
            cn_vb.pp("encoder_hid_proj"),
        )?;
        let controlnet = ControlNet::new(cn_vb, &ControlNetConfig::kolors())?;

        Ok(ControlDenoisePhase {
            encoder_hid_proj,
            unet,
            cn_encoder_hid_proj,
            controlnet,
        })
    }

    fn load_decode_phase(
        paths: &KolorsControlPaths,
        pid: Option<&PidWeights>,
        device: &Device,
    ) -> Result<ControlDecodePhase> {
        let vae = SdxlVaeDecoder::new_with_scale(
            f32_vb(&paths.kolors_base.join("vae"), device)?,
            3,
            &sdxl_vae_config(),
            VAE_SCALE,
        )?;
        let pid = pid
            .map(|spec| PidEngine::from_spec(spec, "sdxl", device))
            .transpose()?;
        Ok(ControlDecodePhase { vae, pid })
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8044). Same [`PidWeights`] load-spec
    /// as the registry Kolors/SDXL provider; Kolors composes the SDXL VAE, so it loads the `sdxl` student.
    /// A `use_pid = true` request then decodes through it (4× SR) instead of the native VAE; without it,
    /// `use_pid` errors loudly. Call after [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        // Kolors reuses the SDXL VAE latent space, so the PiD backbone tag is `sdxl` (the base Kolors
        // provider's `pipeline::PID_BACKBONE`).
        if self.admitted_context.is_some() {
            return Err(CandleError::Msg(
                "kolors-control: admitted PiD must be sealed before load".into(),
            ));
        }
        self.pid_spec = Some(pid.clone());
        self.resident
            .as_mut()
            .ok_or_else(|| {
                CandleError::Msg("kolors-control: missing resident decode phase".into())
            })?
            .decode
            .pid = Some(PidEngine::from_spec(pid, "sdxl", &self.device)?);
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is loaded;
    /// `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid). A clean-latent (σ=0) decoder bound to the prompt + seed; the request
    /// cancel threads in for a cancellable SR decode.
    fn pid_decoder_for(&self, req: &KolorsControlRequest) -> Result<Option<PidDecoder>> {
        // Route through the shared guarded seam (sc-11242 / F-091) so the SR decode is budgeted
        // (F-013 sc-9095) and spatially tiled (sc-10087). Clean-latent σ=0 decode, single image.
        candle_gen_pid::resolve_pid_decoder_for_fields(
            self.resident
                .as_ref()
                .and_then(|resident| resident.decode.pid.as_ref()),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "kolors control",
            0.0,
        )
    }

    fn pid_decoder_with(
        decode: &ControlDecodePhase,
        req: &KolorsControlRequest,
    ) -> Result<Option<PidDecoder>> {
        candle_gen_pid::resolve_pid_decoder_for_fields(
            decode.pid.as_ref(),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "kolors control",
            0.0,
        )
    }

    /// Strict-pose T2I: condition the Kolors generation on `skeleton` (a rendered OpenPose image at the
    /// request size) via the Kolors ControlNet, denoising with the Kolors leading-Euler sampler. The
    /// worker renders the skeleton; this embeds it once, then runs the control denoise (the control
    /// branch runs on both CFG passes).
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct(&control_report_descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(
                self.paths.adapters.len(),
                "candle-gen-kolors/src/control.rs",
            );
            candle_gen::execution::policy("direct_route", "kolors/control/generate".into());
            let image = self
                .generate(req, skeleton, &mut report_progress)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate(
        &self,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if self.admitted_context.is_some() {
            return Err(CandleError::Msg(
                "kolors-control: admitted model requires generate_with_memory_context".into(),
            ));
        }
        self.generate_inner(req, skeleton, on_progress)
    }

    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_memory_context_with_execution_report(
        &self,
        context: &candle_gen::gen_core::MemoryRunContext,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct(&control_report_descriptor(), &req.cancel, || {
            candle_gen::execution::unobserved_adapters(
                self.paths.adapters.len(),
                "candle-gen-kolors/src/control.rs",
            );
            candle_gen::execution::policy(
                "direct_route",
                "kolors/control/generate_with_memory_context".into(),
            );
            let image = self
                .generate_with_memory_context(context, req, skeleton, &mut report_progress)
                .map_err(candle_gen::gen_core::Error::from)?;
            Ok(candle_gen::gen_core::GenerationOutput::Images(vec![image]))
        })
    }

    pub fn generate_with_memory_context(
        &self,
        context: &candle_gen::gen_core::MemoryRunContext,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let admitted = self
            .admitted_context
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-control: missing admitted context".into()))?;
        let contract = self
            .memory_contract
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-control: missing memory contract".into()))?;
        if admitted != context {
            return Err(CandleError::Msg(
                "kolors-control: request memory context changed after load".into(),
            ));
        }
        crate::memory_strategy::validate_bespoke_context(
            contract,
            &self.source_root,
            context,
            true,
            req.use_pid,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        self.load_seal
            .as_ref()
            .ok_or_else(|| CandleError::Msg("kolors-control: missing artifact seal".into()))?
            .ensure_unchanged()
            .map_err(|error| CandleError::Msg(error.to_string()))?;
        // sc-20762 review: bind the request to the admitted memory key and run it inside the shared
        // Candle execution handle lifecycle, so cancellation/error cleanup and double-finish
        // rejection match every peer route.
        let mut handle = crate::memory_strategy::bespoke_prepare_execution(
            crate::memory_strategy::CONTROL_PROVIDER_ID,
            self.device.clone(),
            contract,
            context,
            req.width,
            req.height,
            req.use_pid,
        )
        .map_err(|error| CandleError::Msg(error.to_string()))?;
        let result = if context.selection.strategy
            == candle_gen::gen_core::MemoryStrategy::StagedResidency
        {
            self.generate_staged(req, skeleton, on_progress)
        } else {
            self.generate_inner(req, skeleton, on_progress)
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
        &self,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        let resident = self.resident.as_ref().ok_or_else(|| {
            CandleError::Msg("kolors-control: resident execution has no resident components".into())
        })?;
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        common::reject_zero_steps("kolors control", req.steps)?;
        let guidance = candle_gen::execution::f32_policy("kolors/direct_guidance", req.guidance);
        let use_guide = guidance > 1.0;
        candle_gen::execution::policy("kolors/control/use_guide", format!("{use_guide:?}").into());

        // CFG batch is [neg, pos] = uncond-first (the Kolors txt2img convention); without guidance only
        // the positive branch is built. Shared CFG-concat (sc-9001); the ChatGLM3 encode stays local.
        let (context, pooled, batch, nag_context) = candle_gen::gen_core::with_prompt_encoding(
            on_progress,
            || -> std::result::Result<_, candle_gen::CandleError> {
                let (context, pooled, batch) = common::cfg_batch_context(
                    &req.prompt,
                    &req.negative,
                    use_guide,
                    // sc-18317: this provider is driven directly by the worker through its own
                    // `KolorsControlRequest`, which carries no `GenerationMemory` and therefore no execution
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
                Ok((context, pooled, batch, nag_context))
            },
        )?;
        // Two SEPARATE ChatGLM3 → cross-attention projections: the UNet's `encoder_hid_proj` feeds the
        // base cross-attentions; the ControlNet's own (separately-trained) `encoder_hid_proj` feeds the
        // control branch's. Both project the raw 4096-wide context to 2048 up front. (This dual
        // projection is the control lane's genuine drift — NOT shared.)
        let projected = resident.denoise.encoder_hid_proj.forward(&context)?;
        let cn_context = resident.denoise.cn_encoder_hid_proj.forward(&context)?;
        let nag = bind_nag(
            &resident.denoise.encoder_hid_proj,
            nag_context.as_ref(),
            req,
        )?;
        let time_ids = common::build_time_ids(&self.device, batch, req.height, req.width)?;

        // The pose skeleton → `[batch, 3, H, W]` in `[0,1]` (the diffusers control-image normalization,
        // NOT a VAE's `[-1,1]`), CFG-batched (same control on both rows). `embed_cond` is step-invariant,
        // so the conditioning embedding is computed ONCE here.
        let control = preprocess_control_image(skeleton, req.width, req.height, &self.device)?
            .to_dtype(DTYPE)?;
        let control = if use_guide {
            Tensor::cat(&[&control, &control], 0)?
        } else {
            control
        };
        let cond_embed = resident.denoise.controlnet.embed_cond(&control)?;
        let control_scale =
            candle_gen::execution::f64_policy("kolors/control_scale", req.control_scale as f64);
        let (lat_h, lat_w) = ((req.height / 8) as usize, (req.width / 8) as usize);

        // Curated unified-sampler path (epic 7114, sc-7297): a curated solver name (≠ the native
        // `euler_discrete`) OR a curated scheduler routes the pose-control denoise through the
        // additive k-diffusion `denoise_curated`, which threads the Kolors ControlNet residuals through
        // the curated solver. The native leading-Euler default stays byte-exact (N1). The decision is
        // the shared [`curated_route`] (sc-8984) so the three Kolors entry points can't drift.
        let curated = curated_route(req.sampler.as_deref(), req.scheduler.as_deref());

        let latents = if let Some(sampler_name) = curated {
            // k-diffusion VE-σ sampling over the Kolors `DiscreteModelSampling`. A scheduler-only curated
            // run keeps `euler_discrete` (a non-solver alias) ⇒ the driver's euler fallback (N3). Shared
            // curated-σ setup (sc-9001) from the SAME launch-portable seeded noise as the native path.
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let setup = CuratedSetup::new(req.scheduler.as_deref(), req.steps, &noise)?;
            // The control lane's genuine drift: the ControlNet residual context threaded into the solver.
            let control_ctx = ControlContext {
                controlnet: &resident.denoise.controlnet,
                cond_embed,
                scale: control_scale,
            };
            // No IP installed on this UNet ⇒ `forward_instantid`'s decoupled branch is inert; the
            // ControlNet cross-attends to its OWN text projection (`cn_context`), the UNet to `projected`.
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
                std::slice::from_ref(&control_ctx),
                &cn_context,
                nag.as_ref(),
            )?
        } else {
            let sampler = KolorsEulerSampler::new(req.steps).map_err(CandleError::Msg)?;
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let latents = (noise * sampler.init_noise_sigma() as f64)?;
            denoise_control_native(
                &sampler,
                latents,
                ControlDenoiseText {
                    unet: &resident.denoise.unet,
                    controlnet: &resident.denoise.controlnet,
                    cond_embed: &cond_embed,
                    cn_context: &cn_context,
                    projected: &projected,
                    pooled: &pooled,
                    time_ids: &time_ids,
                    control_scale,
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
        // Decode the final latent: native SDXL VAE by default, or the `sdxl` PiD student (4× SR) when this
        // generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8044). Kolors
        // composes the SDXL VAE, so it shares the `sdxl` student with the base Kolors provider.
        let pid_decoder = self.pid_decoder_for(req)?;
        common::decode(&resident.decode.vae, pid_decoder.as_ref(), &latents)
    }

    /// True request-authoritative staged execution: ChatGLM is released before the co-resident
    /// UNet + ControlNet phase opens, and both denoisers are released before F32 VAE/PiD decode.
    fn generate_staged(
        &self,
        req: &KolorsControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        common::reject_zero_steps("kolors control", req.steps)?;
        let guidance = candle_gen::execution::f32_policy("kolors/direct_guidance", req.guidance);
        let use_guide = guidance > 1.0;
        candle_gen::execution::policy("kolors/control/use_guide", format!("{use_guide:?}").into());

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
        conditioning.release()?;

        if req.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let denoise = SynchronizedPhase::new(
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
        let cn_context = denoise.cn_encoder_hid_proj.forward(&context)?;
        let nag = bind_nag(&denoise.encoder_hid_proj, nag_context.as_ref(), req)?;
        let control = preprocess_control_image(skeleton, req.width, req.height, &self.device)?
            .to_dtype(DTYPE)?;
        let control = if use_guide {
            Tensor::cat(&[&control, &control], 0)?
        } else {
            control
        };
        let cond_embed = denoise.controlnet.embed_cond(&control)?;
        let control_scale =
            candle_gen::execution::f64_policy("kolors/control_scale", req.control_scale as f64);
        let (lat_h, lat_w) = ((req.height / 8) as usize, (req.width / 8) as usize);
        let curated = curated_route(req.sampler.as_deref(), req.scheduler.as_deref());
        let latents = if let Some(sampler_name) = curated {
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let setup = CuratedSetup::new(req.scheduler.as_deref(), req.steps, &noise)?;
            let control_ctx = ControlContext {
                controlnet: &denoise.controlnet,
                cond_embed,
                scale: control_scale,
            };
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
                std::slice::from_ref(&control_ctx),
                &cn_context,
                nag.as_ref(),
            )?
        } else {
            let sampler = KolorsEulerSampler::new(req.steps).map_err(CandleError::Msg)?;
            let noise = common::initial_noise(&self.device, req.seed, lat_h, lat_w)?;
            let current = (noise * sampler.init_noise_sigma() as f64)?;
            denoise_control_native(
                &sampler,
                current,
                ControlDenoiseText {
                    unet: &denoise.unet,
                    controlnet: &denoise.controlnet,
                    cond_embed: &cond_embed,
                    cn_context: &cn_context,
                    projected: &projected,
                    pooled: &pooled,
                    time_ids: &time_ids,
                    control_scale,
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
        let decode = SynchronizedPhase::new(
            {
                self.load_seal
                    .as_ref()
                    .expect("admitted staged route has a load seal")
                    .ensure_unchanged()
                    .map_err(|error| CandleError::Msg(error.to_string()))?;
                Self::load_decode_phase(&self.paths, self.pid_spec.as_ref(), &self.device)?
            },
            self.device.clone(),
        );
        on_progress(Progress::Decoding);
        let pid_decoder = Self::pid_decoder_with(&decode, req)?;
        let image = common::decode(&decode.vae, pid_decoder.as_ref(), &latents)?;
        drop(pid_decoder);
        decode.release()?;
        Ok(image)
    }
}

/// The NAG family name of the Kolors ControlNet route in the execution receipt.
const NAG_FAMILY: &str = "kolors_control";

/// The NAG negative text of this request on the UNet text cross-attention, projected by the UNet's
/// `encoder_hid_proj` like the positive context (`None` without active NAG).
fn bind_nag(
    encoder_hid_proj: &QLinear,
    negative_context: Option<&Tensor>,
    req: &KolorsControlRequest,
) -> Result<Option<NagText>> {
    negative_context
        .zip(req.nag.as_ref())
        .map(|(negative, config)| project_nag_text(NAG_FAMILY, encoder_hid_proj, negative, config))
        .transpose()
}

/// The UNet, the ControlNet and the step-invariant conditioning of one pose-control denoise. The
/// ControlNet cross-attends to its own projection of the caption (`cn_context`); the UNet to
/// `projected`, guided by the NAG negative text when bound.
pub(crate) struct ControlDenoiseText<'a> {
    pub(crate) unet: &'a UNet2DConditionModel,
    pub(crate) controlnet: &'a ControlNet,
    pub(crate) cond_embed: &'a Tensor,
    pub(crate) cn_context: &'a Tensor,
    pub(crate) projected: &'a Tensor,
    pub(crate) pooled: &'a Tensor,
    pub(crate) time_ids: &'a Tensor,
    pub(crate) control_scale: f64,
    pub(crate) nag: Option<&'a NagText>,
}

impl crate::sampler::KolorsLeadingEulerForward for ControlDenoiseText<'_> {
    fn predict_eps(&self, model_in: &Tensor, timestep: f64, _step_index: usize) -> Result<Tensor> {
        let residuals = self.controlnet.forward(
            model_in,
            self.cond_embed,
            timestep,
            self.cn_context,
            self.pooled,
            self.time_ids,
            self.control_scale,
        )?;
        Ok(self.unet.forward_instantid_nag(
            model_in,
            timestep,
            self.projected,
            self.pooled,
            self.time_ids,
            Some(residuals.down.as_slice()),
            Some(&residuals.mid),
            self.nag,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_control_native(
    sampler: &KolorsEulerSampler,
    latents: Tensor,
    text: ControlDenoiseText<'_>,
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

impl KolorsControl {
    /// Encode one prompt → `(context [1, 256, 4096], pooled [1, 4096])` via the ChatGLM3 encoder. Stays
    /// local (borrows `&self.tokenizer` / `&self.chatglm`); passed as a closure to the shared
    /// [`common::cfg_batch_context`], so the ChatGLM3 plumbing is per-site and only the CFG convention
    /// is shared.
    fn encode_with(
        conditioning: &ControlConditioningPhase,
        prompt: &str,
    ) -> Result<(Tensor, Tensor)> {
        let tokens = conditioning.tokenizer.encode(prompt)?;
        Ok(conditioning.chatglm.encode_prompt(&tokens)?)
    }
}

// Route-level NAG proofs for the IP-Adapter and pose ControlNet routes (gated, registered); a child
// of this module so the pre-NAG control oracle reads the private denoise phase.
#[cfg(test)]
#[path = "nag_route_proofs.rs"]
mod nag_route_proofs;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_control_report_names_control_engine() {
        let descriptor = control_report_descriptor();
        assert_eq!(descriptor.id, "kolors_control");
        assert_eq!(descriptor.backend, "candle");
    }

    /// The request defaults match the Kolors production knobs (1024², 50 steps, CFG 5.0, control 1.0).
    #[test]
    fn request_defaults() {
        let r = KolorsControlRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 50);
        assert_eq!(r.guidance, 5.0);
        assert_eq!(r.control_scale, DEFAULT_CONTROL_SCALE);
        assert_eq!(DEFAULT_CONTROL_SCALE, 1.0);
        // The curated knobs default to None ⇒ the bespoke leading-Euler path (N1 byte-exact).
        assert!(r.sampler.is_none() && r.scheduler.is_none());
        assert!(!r.cancel.is_cancelled());
    }

    /// The Kolors `add_embedding` projection input is 5632 (pooled 4096 + 6·256) — vs SDXL's 2816 —
    /// shared by the vendored UNet AND the ControlNet's matching head (`ControlNetConfig::kolors`).
    #[test]
    fn kolors_add_embedding_dims() {
        assert_eq!(ADDITION_TIME_EMBED_DIM, 256);
        assert_eq!(PROJECTION_INPUT_DIM, 4096 + 6 * 256);
        assert_eq!(CONTEXT_DIM, 4096);
        assert_eq!(CROSS_ATTENTION_DIM, 2048);
        assert_eq!(
            ControlNetConfig::kolors().projection_class_embeddings_input_dim,
            PROJECTION_INPUT_DIM
        );
    }

    /// `resolve_controlnet_file`: a directory resolves `diffusion_pytorch_model.safetensors`; a direct
    /// file is used as-is; a missing dir errors loudly.
    #[test]
    fn controlnet_file_resolution() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        assert!(resolve_controlnet_file(&dir).is_err());
        let f = dir.join("diffusion_pytorch_model.safetensors");
        std::fs::write(&f, b"x").unwrap();
        assert_eq!(resolve_controlnet_file(&dir).unwrap(), f);
        assert_eq!(resolve_controlnet_file(&f).unwrap(), f);
    }
}
