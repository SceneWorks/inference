//! FLUX.2-klein configuration, lifted from the frozen Python mflux fork's
//! `ModelConfig.flux2_klein_*` (`models/common/config/model_config.py`) and the FLUX.2
//! transformer / Qwen3 text-encoder / VAE constructors.
//!
//! The config is **dimension-parametric**: the same Rust code runs the real 9b model, the 4b
//! variant, and tiny parity fixtures. The fork distinguishes the variants only by a handful of
//! `transformer_overrides` / `text_encoder_overrides` (block/head counts, the Qwen3 hidden /
//! intermediate sizes); everything else is shared.

use mlx_gen::gen_core::{
    AdapterInstallPolicy, AdapterSurface, ConditioningSurface, FamilyModelSpec,
    LatentCodecDeclaration, ModelBinding, OutputSurface, Pass0ConditioningRequirement,
    PreviewSupport, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface,
    RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, SizeFloor, StepSupport, TextEncoderDeclaration,
    TextEncoderSurface, UpsamplerSurface, WeightPlanDeclaration, WeightSourceKind,
    FLUX2_PACKED_LATENT_SPACE,
};
use mlx_gen::{
    curated_sampler_names, curated_scheduler_names, ConditioningKind, Modality, ModelDescriptor,
    Quant,
};

pub const FLUX2_KLEIN_9B_ID: &str = "flux2_klein_9b";
pub const FLUX2_KLEIN_9B_EDIT_ID: &str = "flux2_klein_9b_edit";
/// The KV-cache edit variant (sc-2347). Loads the `-kv`-distilled weights and caches reference
/// K/V across denoise steps for the ~2.4× single-ref edit speedup. Edit-only — the cache is
/// meaningless without reference tokens.
pub const FLUX2_KLEIN_9B_KV_EDIT_ID: &str = "flux2_klein_9b_kv_edit";
/// FLUX.2-dev txt2img (sc-5916). Undistilled 32B flagship: embedded guidance + more steps.
pub const FLUX2_DEV_ID: &str = "flux2_dev";
/// FLUX.2-dev image-conditioned edit (sc-5919): single + multi reference. Same dev snapshot as
/// [`FLUX2_DEV_ID`] — references condition via the **DiT token concat** (the klein edit mechanism,
/// per the diffusers `Flux2Pipeline`), NOT the Pixtral vision tower (that feeds caption upsampling,
/// a separate feature).
pub const FLUX2_DEV_EDIT_ID: &str = "flux2_dev_edit";
/// FLUX.2-dev strict-pose ControlNet (sc-2292): the `alibaba-pai/FLUX.2-dev-Fun-Controlnet-Union`
/// VACE-style control branch overlaid on the dev base. Loads the dev snapshot (`weights`) + the
/// control checkpoint (`control`); a required `Control` conditioning (pose/union skeleton) drives it.
pub const FLUX2_DEV_CONTROL_ID: &str = "flux2_dev_control";

pub const KLEIN_TOKENIZER_CONTRACT: mlx_gen::gen_core::EncoderTokenizerContract =
    mlx_gen::gen_core::EncoderTokenizerContract {
        family: "qwen3",
        binding: mlx_gen::gen_core::EncoderTokenizerBinding::RetainBase,
        artifact_candidates: &["tokenizer/tokenizer.json"],
        required_tokens: &[
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "qwen_endoftext",
                literal: "<|endoftext|>",
                id: 151_643,
                config_field: Some("bos_token_id"),
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "qwen_im_start",
                literal: "<|im_start|>",
                id: 151_644,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "qwen_im_end",
                literal: "<|im_end|>",
                id: 151_645,
                config_field: Some("eos_token_id"),
            },
        ],
    };
pub const DEV_TOKENIZER_CONTRACT: mlx_gen::gen_core::EncoderTokenizerContract =
    mlx_gen::gen_core::EncoderTokenizerContract {
        family: "mistral3_llama_fast",
        binding: mlx_gen::gen_core::EncoderTokenizerBinding::RetainBase,
        artifact_candidates: &["tokenizer/tokenizer.json"],
        required_tokens: &[
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "mistral_bos",
                literal: "<s>",
                id: 1,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "mistral_eos",
                literal: "</s>",
                id: 2,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "pixtral_image",
                literal: "[IMG]",
                id: 10,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "mistral_pad",
                literal: "<pad>",
                id: 11,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "pixtral_image_break",
                literal: "[IMG_BREAK]",
                id: 12,
                config_field: None,
            },
            mlx_gen::gen_core::EncoderRequiredToken {
                role: "pixtral_image_end",
                literal: "[IMG_END]",
                id: 13,
                config_field: None,
            },
        ],
    };
pub const KLEIN_PROMPT_EXECUTIONS: &[mlx_gen::gen_core::EncoderPromptExecutionContract] =
    &[mlx_gen::gen_core::EncoderPromptExecutionContract {
        purpose: "flux2_klein_conditioning",
        template: mlx_gen::gen_core::EncoderPromptTemplate::QwenInstructNoThink,
        add_special_tokens: true,
        length: mlx_gen::gen_core::EncoderPromptLengthPolicy::RightTruncate { max_tokens: 512 },
        padding: mlx_gen::gen_core::EncoderPromptPadding::RightToMax {
            pad_token_id: 151_643,
        },
        prefix_trim: 0,
    }];
pub const DEV_PROMPT_EXECUTIONS: &[mlx_gen::gen_core::EncoderPromptExecutionContract] = &[
    mlx_gen::gen_core::EncoderPromptExecutionContract {
        purpose: "flux2_dev_conditioning",
        template: mlx_gen::gen_core::EncoderPromptTemplate::Flux2DevMistral,
        add_special_tokens: true,
        length: mlx_gen::gen_core::EncoderPromptLengthPolicy::RightTruncate { max_tokens: 512 },
        padding: mlx_gen::gen_core::EncoderPromptPadding::RightToMax { pad_token_id: 11 },
        prefix_trim: 0,
    },
    mlx_gen::gen_core::EncoderPromptExecutionContract {
        purpose: "flux2_dev_caption_upsample",
        template: mlx_gen::gen_core::EncoderPromptTemplate::Flux2DevCaptionUpsample,
        add_special_tokens: true,
        length: mlx_gen::gen_core::EncoderPromptLengthPolicy::Unbounded,
        padding: mlx_gen::gen_core::EncoderPromptPadding::None,
        prefix_trim: 0,
    },
];

pub const KLEIN_ENCODER_CONTRACT: mlx_gen::gen_core::EncoderContract =
    mlx_gen::gen_core::EncoderContract {
        architecture: "qwen3",
        hidden_size: 4096,
        intermediate_size: 12_288,
        num_hidden_layers: 36,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151_936,
        output_width: 12_288,
        loaded_hidden_layers: 36,
        requires_final_norm: false,
        requires_lm_head: false,
        hidden_activation: "silu",
        attention_dropout: mlx_gen::gen_core::EncoderConfigFloat::new(0.0),
        rms_norm_eps: mlx_gen::gen_core::EncoderConfigFloat::new(1e-6),
        qk_norm_eps: Some(mlx_gen::gen_core::EncoderConfigFloat::new(1e-6)),
        rope_theta: mlx_gen::gen_core::EncoderConfigFloat::new(1_000_000.0),
        max_position_embeddings: 40_960,
        attention_bias: mlx_gen::gen_core::EncoderConfigBool::Required(false),
        tie_word_embeddings: mlx_gen::gen_core::EncoderConfigBool::Required(false),
        tokenizer: KLEIN_TOKENIZER_CONTRACT,
        prompt_executions: KLEIN_PROMPT_EXECUTIONS,
        bos_token_id: Some(151_643),
        eos_token_id: Some(151_645),
        image_token_id: None,
        vision_start_token_id: None,
        vision_end_token_id: None,
        mrope_section: &[],
        mrope_interleaved: None,
        selected_hidden_layers: &[9, 18, 27],
        packing: Some(mlx_gen::gen_core::EncoderPackingContract {
            group_size: 64,
            pack_embedding: true,
            pack_lm_head: false,
            supports_file: true,
        }),
        dense_storage_dtype_probe: None,
    };

pub const DEV_ENCODER_CONTRACT: mlx_gen::gen_core::EncoderContract =
    mlx_gen::gen_core::EncoderContract {
        // The multimodal wrapper is `mistral3`; the substituted language tower is Mistral.
        architecture: "mistral",
        hidden_size: 5120,
        intermediate_size: 32_768,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 131_072,
        output_width: 15_360,
        loaded_hidden_layers: 40,
        requires_final_norm: true,
        requires_lm_head: true,
        hidden_activation: "silu",
        attention_dropout: mlx_gen::gen_core::EncoderConfigFloat::new(0.0),
        rms_norm_eps: mlx_gen::gen_core::EncoderConfigFloat::new(1e-5),
        qk_norm_eps: None,
        rope_theta: mlx_gen::gen_core::EncoderConfigFloat::new(1_000_000_000.0),
        max_position_embeddings: 131_072,
        attention_bias: mlx_gen::gen_core::EncoderConfigBool::Optional(false),
        tie_word_embeddings: mlx_gen::gen_core::EncoderConfigBool::Optional(false),
        tokenizer: DEV_TOKENIZER_CONTRACT,
        prompt_executions: DEV_PROMPT_EXECUTIONS,
        bos_token_id: None,
        eos_token_id: None,
        image_token_id: None,
        vision_start_token_id: None,
        vision_end_token_id: None,
        mrope_section: &[],
        mrope_interleaved: None,
        selected_hidden_layers: &[10, 20, 30],
        packing: Some(mlx_gen::gen_core::EncoderPackingContract {
            group_size: 64,
            pack_embedding: true,
            pack_lm_head: false,
            supports_file: true,
        }),
        dense_storage_dtype_probe: None,
    };

/// Exact builtin multimodal side consumed by FLUX.2-dev caption upsampling. A selected
/// `LoadSpec::text_encoder` replaces only the Mistral language tower; Pixtral and this projector
/// remain checkpoint-coupled to the base snapshot and are admitted independently.
pub const DEV_VISION_ENCODER_CONTRACT: mlx_gen::gen_core::VisionEncoderContract =
    mlx_gen::gen_core::VisionEncoderContract {
        architecture: mlx_gen::gen_core::VisionEncoderArchitecture::PixtralMistral3,
        hidden_size: 1024,
        intermediate_size: 4096,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        output_width: 5120,
        hidden_activation: "silu",
        rope_theta: mlx_gen::gen_core::EncoderConfigFloat::new(10_000.0),
        normalization_eps: mlx_gen::gen_core::EncoderConfigFloat::new(1e-5),
        patch_size: 14,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: None,
        deepstack_visual_indexes: &[],
        window_size: None,
        full_attention_block_indexes: &[],
    };

pub const DEFAULT_WIDTH: u32 = 1024;
pub const DEFAULT_HEIGHT: u32 = 1024;
/// Distilled klein default; the fork generates in 4 steps at guidance 1.0.
pub const DEFAULT_STEPS: u32 = 4;
/// Distilled klein runs at guidance 1.0 (no CFG). Base (non-distilled) variants allow >1.0.
pub const DEFAULT_GUIDANCE: f32 = 1.0;

/// FLUX.2-dev is guidance-distilled (embedded scalar, the FLUX.1-dev pattern): ~28 steps (24–50)
/// at guidance ~4.0 — NOT true CFG with a negative prompt. (BFL reference call: `guidance_scale=4`,
/// `num_inference_steps=50` with 28 a good trade-off.)
pub const DEFAULT_STEPS_DEV: u32 = 28;
pub const DEFAULT_GUIDANCE_DEV: f32 = 4.0;

/// Both image dims must be multiples of 16 (VAE /8 then the DiT's 2×2 patch) for a clean pack.
/// Exposed as the pinned-engine stride SceneWorks ties each advertised FLUX.2 image bucket to
/// (sc-12612), mirroring `wan::config::SIZE_MULTIPLE_14B`. `validate_request` enforces exactly this
/// value, so the const cannot drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;

/// A pre-quantized-snapshot manifest (sc-5917): the `quantization` block written into a
/// component's `config.json` by [`crate::convert`]. Its presence on disk flips the matching
/// loader from the dense path to building each predicate Linear (and the TE token embedding)
/// directly from packed Q4/Q8 parts — so no dense bf16 weight is ever materialized, which is
/// what keeps the dev load-time memory floor under the 128 GB ceiling (60 GB DiT + 45 GB TE bf16
/// would peak ~105 GB dense *before* any in-place quantization). The consume-side mirror of
/// `mlx_gen_wan::config::WanQuant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Flux2Quant {
    pub bits: i32,
    pub group_size: i32,
}

/// The FLUX.2-klein variants this crate targets. 9b is the story target; the enum keeps the
/// door open for 4b (a near-free addition — only the dims in [`Flux2Config`] change).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flux2Variant {
    /// FLUX.2-klein-9b, distilled, txt2img.
    Klein9b,
    /// FLUX.2-klein-9b, distilled, image-conditioned edit (single + multi reference).
    Klein9bEdit,
    /// FLUX.2-klein-9b-kv, distilled, edit with the reference-K/V cache (sc-2347).
    Klein9bKvEdit,
    /// FLUX.2-dev, guidance-distilled txt2img (sc-5916). Larger MMDiT (48 single blocks, 48 heads,
    /// joint 15360) + the Mistral text encoder; embedded guidance ~4 over ~28 steps.
    Dev,
    /// FLUX.2-dev, image-conditioned edit (sc-5919): single + multi reference, loading the same dev
    /// snapshot as [`Dev`](Self::Dev). Per the diffusers `Flux2Pipeline`, dev references condition
    /// via the **DiT token concat** (VAE-encode → pack → concat to the image stream at t=10+10·i,
    /// the klein edit mechanism), with a **text-only** Mistral prompt — the Pixtral vision tower is
    /// not on this path (it feeds caption upsampling). Embedded guidance, same as `Dev`.
    DevEdit,
}

impl Flux2Variant {
    pub fn id(self) -> &'static str {
        match self {
            Self::Klein9b => FLUX2_KLEIN_9B_ID,
            Self::Klein9bEdit => FLUX2_KLEIN_9B_EDIT_ID,
            Self::Klein9bKvEdit => FLUX2_KLEIN_9B_KV_EDIT_ID,
            Self::Dev => FLUX2_DEV_ID,
            Self::DevEdit => FLUX2_DEV_EDIT_ID,
        }
    }

    pub fn hf_model(self) -> &'static str {
        match self {
            // Both txt2img and plain edit load the same base 9b snapshot; the edit path differs
            // only in how reference images are tokenized into extra sequence tokens.
            Self::Klein9b | Self::Klein9bEdit => "black-forest-labs/FLUX.2-klein-9B",
            // The KV-cache variant is a separately distilled checkpoint (same architecture).
            Self::Klein9bKvEdit => "black-forest-labs/FLUX.2-klein-9b-kv",
            // dev txt2img and dev edit share the one dev snapshot (no separate -edit checkpoint).
            Self::Dev | Self::DevEdit => "black-forest-labs/FLUX.2-dev",
        }
    }

    pub fn is_edit(self) -> bool {
        matches!(
            self,
            Self::Klein9bEdit | Self::Klein9bKvEdit | Self::DevEdit
        )
    }

    /// dev variants (txt2img + edit) — the ones loading the Mistral3 snapshot through the `*_dev`
    /// loaders and using the embedded-guidance forward.
    pub fn is_dev(self) -> bool {
        matches!(self, Self::Dev | Self::DevEdit)
    }

    pub fn encoder_contract(self) -> mlx_gen::gen_core::EncoderContract {
        if self.is_dev() {
            DEV_ENCODER_CONTRACT
        } else {
            KLEIN_ENCODER_CONTRACT
        }
    }

    /// The 9b-kv variant, which caches reference K/V across denoise steps.
    pub fn is_kv(self) -> bool {
        matches!(self, Self::Klein9bKvEdit)
    }

    /// The dimension-parametric model config for this variant.
    pub fn config(self) -> Flux2Config {
        if self.is_dev() {
            Flux2Config::dev()
        } else {
            Flux2Config::klein_9b()
        }
    }

    /// Default denoise steps. Distilled klein = 4; guidance-distilled dev ≈ 28 (range 24–50).
    pub fn default_steps(self) -> u32 {
        if self.is_dev() {
            DEFAULT_STEPS_DEV
        } else {
            DEFAULT_STEPS
        }
    }

    /// Default guidance. klein runs CFG-free (1.0); dev uses embedded guidance ~4.0.
    pub fn default_guidance(self) -> f32 {
        if self.is_dev() {
            DEFAULT_GUIDANCE_DEV
        } else {
            DEFAULT_GUIDANCE
        }
    }

    /// Whether the guidance scale is consumed as an **embedded scalar** fed into the transformer's
    /// guidance embedder (the guidance-distilled dev, FLUX.1-dev pattern) rather than as a true-CFG
    /// dual-forward over a negative prompt. dev (txt2img + edit) = `true` (single forward, no
    /// negative pass); klein = `false` (distilled, CFG-free at guidance 1.0; a base variant would do
    /// true-CFG when >1).
    pub fn uses_embedded_guidance(self) -> bool {
        self.is_dev()
    }

    /// Unified Perturbed-Attention Guidance capability for this FLUX.2 variant:
    /// - `dev*`: `56` blocks (`0..8` double + `8..56` single), default `[28]` (single block `20`).
    /// - `klein_9b*`: `32` blocks (`0..8` double + `8..32` single), default `[20]` (single block `12`).
    pub fn pag_capability(self) -> mlx_gen::gen_core::PagCapability {
        if self.is_dev() {
            mlx_gen::gen_core::PagCapability {
                num_blocks: 56,
                block_domain: std::borrow::Cow::Borrowed("flux2_blocks"),
                default_layers: vec![28],
                default_start: 0.0,
                default_stop: 1.0,
                recommended_scale: 1.5,
                max_scale: 15.0,
            }
        } else {
            mlx_gen::gen_core::PagCapability {
                num_blocks: 32,
                block_domain: std::borrow::Cow::Borrowed("flux2_blocks"),
                default_layers: vec![20],
                default_start: 0.0,
                default_stop: 0.75,
                recommended_scale: 1.2,
                max_scale: 15.0,
            }
        }
    }

    /// NAG on this variant's routes, as the shared FLUX declaration: klein's `guidance` is
    /// classifier-free guidance (off at 1.0), dev's is the distilled embedding. The KV-cache edit
    /// declares klein's: its reference K/V cache extracts and splices around the negative caption
    /// rows, so the cached reference keys are context of both branches.
    pub const fn nag_capability(self) -> Option<mlx_gen::gen_core::NagCapability> {
        match self {
            Self::Klein9b | Self::Klein9bEdit | Self::Klein9bKvEdit => {
                Some(gen_core_family::flux2_klein_nag_capability())
            }
            Self::Dev | Self::DevEdit => Some(gen_core_family::flux_embedded_nag_capability(
                gen_core_family::FLUX2_DEV_NAG_WORKSPACE,
            )),
        }
    }

    /// Primary typed route declaration for this FLUX.2 base or edit variant (`REG-1`, `AP5`).
    pub fn route_record(self) -> RouteRecord {
        let conditioning = if self.is_edit() {
            vec![
                ConditioningKind::Reference,
                ConditioningKind::MultiReference,
            ]
        } else {
            vec![ConditioningKind::Reference]
        };
        let mut schedulers = curated_scheduler_names();
        schedulers.push("flow_match_euler");
        let (te_name, dit_name) = if self.is_dev() {
            ("mistral3_24b", "flux2_dev_mmdit")
        } else {
            ("qwen3_8b", "flux2_klein_mmdit")
        };
        let mut model_spec = FamilyModelSpec::new(dit_name).with_pag(self.pag_capability());
        // KV-cached edit caches step-0 reference K/V without re-extracting at a phase-0->phase-1
        // geometry transition, so keep `flux2_klein_9b_kv_edit` fail-closed for `low_res_start`.
        if !self.is_kv() {
            model_spec = model_spec.with_low_res_start();
        }
        if let Some(nag) = self.nag_capability() {
            model_spec = model_spec.with_nag(nag);
        }

        let memory_contract = Some(match self {
            Self::Klein9b => crate::memory_strategy::klein_memory_contract_spec("flux2-klein-9b"),
            Self::Klein9bEdit => {
                crate::memory_strategy::klein_memory_contract_spec("flux2-klein-9b-edit")
            }
            Self::Klein9bKvEdit => {
                crate::memory_strategy::klein_memory_contract_spec("flux2-klein-9b-kv-edit")
            }
            Self::Dev | Self::DevEdit => crate::memory_strategy::dev_memory_contract_spec(self),
        });

        RouteRecord {
            route_id: self.id(),
            family: "flux2",
            backend: "mlx",
            modality: Modality::Image,
            mac_only: true,
            structure: RouteStructure {
                text_encoders: TextEncoderSurface {
                    encoders: vec![TextEncoderDeclaration::new(te_name, Some(512))],
                    encoder_contract: Some(self.encoder_contract()),
                    max_prompt_tokens: None,
                    supports_caption_overflow_policy: false,
                    supports_prompt_enhancement: self.is_dev(),
                    ..Default::default()
                },
                conditioning: ConditioningSurface {
                    kinds: conditioning,
                    control_kinds: None,
                    pass0_requirement: if self.is_edit() {
                        Pass0ConditioningRequirement::RequiresEdit
                    } else {
                        Pass0ConditioningRequirement::NoiseStartSupported
                    },
                    supports_negative_prompt: !self.uses_embedded_guidance(),
                    modules: if self.is_edit() {
                        vec!["flux2_ref_token_concat"]
                    } else {
                        vec![]
                    },
                    module_specs: if self.is_edit() {
                        let mut spec = crate::transformer::flux2_ref_concat_module_spec();
                        if self.is_kv() {
                            spec.proof_qualified = false;
                        }
                        vec![spec]
                    } else {
                        vec![]
                    },
                    ..Default::default()
                },
                sampling: SamplingSurface {
                    samplers: curated_sampler_names(),
                    schedulers,
                    guidance_methods: vec![],
                    supports_guidance: true,
                    supports_true_cfg: false,
                    supports_cfg_interval: false,
                    requires_sigma_shift: true,
                    supports_h3_image_sampler: false,
                },
                denoiser: ModelBinding::family_model(model_spec),
                latent_codec: LatentCodecDeclaration {
                    codec_id: Some("flux2_ae"),
                    output_latent_space: Some(&FLUX2_PACKED_LATENT_SPACE),
                    pixel_stride: Some(SIZE_MULTIPLE),
                    token_width: Some(128),
                    tiling_law: Some(&mlx_gen::gen_core::KL2D_FLUX2_TILING_LAW),
                    ..Default::default()
                },
                upsamplers: UpsamplerSurface {
                    components: vec!["pid_decoder"],
                    max_temporal_upsample_rounds: 0,
                },
                adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
                    .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
                        "flux2-mlx",
                        "transformer",
                        mlx_gen::gen_core::adapter_routing::families::flux2_mlx_alias_table(),
                        true,
                    )),
                residency: ResidencySurface {
                    lifetime_graph: vec![
                        ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, [te_name], true),
                        ResidencyPhaseNode::new(ResidencyPhaseKind::Denoise, [dit_name], false),
                        ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["flux2_ae"], false),
                    ],
                    supports_sequential_offload: true,
                    supports_kv_cache: self.is_kv(),
                    ..Default::default()
                },
                weight_plan: WeightPlanDeclaration {
                    source_kind: WeightSourceKind::SnapshotDirectory,
                    supported_quants: &[Quant::Q4, Quant::Q8],
                    component_precision_floors: &[],
                    required_components: &[],
                    requires_control_overlay: false,
                    requires_ip_adapter_overlay: false,
                    requires_identity_overlay: false,
                    plan: Some(crate::weight_plan::flux2_weight_plan(self)),
                    ..Default::default()
                },
                output: OutputSurface {
                    preview: PreviewSupport::LatentProjection,
                    supports_hdr: false,
                    supports_alpha_output: false,
                },
                execution: crate::chunk::EXECUTION_SURFACE,
                memory_contract,
                ..Default::default()
            },
            limits: ProductLimits {
                min_size: 256,
                max_size: 2048,
                size_floor: SizeFloor::RangeChecked,
                supported_steps: StepSupport::Unconstrained,
                max_audio_duration_secs: None,
            },
            seed_and_batch: SeedAndBatchSemantics {
                seed_scheme: SeedScheme::BackendGlobalSeeded,
                max_count: 8,
                supports_prompt_batch: false,
            },
            defaults: RouteDefaults {
                steps: Some(self.default_steps()),
                guidance: Some(self.default_guidance()),
                sampler: Some("euler"),
                schedule: Some("flow_match_euler"),
                shift: None,
                strength: None,
                dimensions: Some((DEFAULT_WIDTH, DEFAULT_HEIGHT)),
                ..Default::default()
            },
            bindings: RouteBindings::default(),
        }
    }

    pub fn descriptor(self) -> ModelDescriptor {
        self.route_record().compute_descriptor()
    }
}

/// Dimension-parametric FLUX.2 model dimensions. Field values come from the fork's
/// `ModelConfig` + the FLUX.2 module constructors; the 9b values are the story target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flux2Config {
    // --- MMDiT transformer ---
    /// Double (joint img+txt) blocks. 9b: 8, 4b: 5.
    pub num_double_layers: usize,
    /// Single (fused parallel attention+SwiGLU) blocks. 9b: 24, 4b: 20.
    pub num_single_layers: usize,
    /// Attention heads. 9b: 32, 4b: 24.
    pub num_heads: usize,
    /// Per-head dim (constant across variants). `inner_dim = num_heads * head_dim`.
    pub head_dim: usize,
    /// Latent channels entering/leaving the transformer = `num_latent_channels * 4` (2×2 patch).
    pub in_channels: usize,
    /// Reference-config mirror (= `in_channels`); the output projection width is read from the
    /// loaded weights, so the forward never consumes this. Carried for variant identity / parity.
    pub out_channels: usize,
    /// Text-embedding width entering the joint blocks = `3 * te_hidden_size` (the concat of the
    /// three Qwen3 hidden-state layers). 9b: 12288, 4b: 7680.
    pub joint_attention_dim: usize,
    /// Single-block SwiGLU expansion ratio (mlp_hidden = mlp_ratio * inner_dim).
    pub mlp_ratio: f32,
    /// Sinusoidal timestep-embedding width feeding `time_guidance_embed.linear_1` (klein: 256).
    pub timestep_channels: usize,

    // --- 4-axis RoPE over ids (t, h, w, layer) ---
    pub axes_dim: [usize; 4],
    pub rope_theta: f32,

    // --- Qwen3 text encoder (consumed in S1; carried here for variant identity) ---
    pub te_hidden_size: usize,
    /// Qwen3 FFN width; read from the TE weights in S1, so this mirror is variant-identity only.
    pub te_intermediate_size: usize,
    /// Concatenated hidden-state layers forming `prompt_embeds` (`joint_attention_dim` wide).
    pub te_out_layers: [usize; 3],
    /// Reference prompt-length cap; the encoder bounds sequence length from its inputs, so this
    /// mirror is variant-identity only (not read by the forward).
    pub max_sequence_length: usize,

    // --- VAE / latent geometry ---
    pub num_latent_channels: usize,
    /// VAE spatial downsample (= 8); the pipeline applies the 8×/16× latent geometry inline, so
    /// this mirror documents the variant and is not read by the forward.
    pub vae_scale_factor: usize,
}

impl Flux2Config {
    /// FLUX.2-klein-4b configuration.
    pub fn klein_4b() -> Self {
        Self {
            num_double_layers: 5,
            num_single_layers: 20,
            num_heads: 24,
            head_dim: 128,
            in_channels: 128,
            out_channels: 128,
            joint_attention_dim: 7680,
            mlp_ratio: 3.0,
            timestep_channels: 256,
            axes_dim: [32, 32, 32, 32],
            rope_theta: 2000.0,
            te_hidden_size: 2560,
            te_intermediate_size: 9728,
            te_out_layers: [9, 18, 27],
            max_sequence_length: 512,
            num_latent_channels: 32,
            vae_scale_factor: 8,
        }
    }

    /// FLUX.2-klein-9b (the story target).
    pub fn klein_9b() -> Self {
        Self {
            num_double_layers: 8,
            num_single_layers: 24,
            num_heads: 32,
            head_dim: 128,
            in_channels: 128,
            out_channels: 128,
            joint_attention_dim: 12288,
            mlp_ratio: 3.0,
            timestep_channels: 256,
            axes_dim: [32, 32, 32, 32],
            rope_theta: 2000.0,
            te_hidden_size: 4096,
            te_intermediate_size: 12288,
            te_out_layers: [9, 18, 27],
            max_sequence_length: 512,
            num_latent_channels: 32,
            vae_scale_factor: 8,
        }
    }

    /// FLUX.2-dev — the same MMDiT arch as klein, scaled up: 48 single blocks, 48 heads (inner
    /// 6144), `joint_attention_dim` 15360 (= 3 × the Mistral TE hidden 5120). The VAE + RoPE +
    /// patch geometry are identical to klein; only the block/head counts, the joint width, and the
    /// text-encoder dims change. Values from the dev `transformer/config.json` + `text_encoder/config.json`.
    pub fn dev() -> Self {
        Self {
            num_double_layers: 8,
            num_single_layers: 48,
            num_heads: 48,
            head_dim: 128,
            in_channels: 128,
            out_channels: 128,
            joint_attention_dim: 15360,
            mlp_ratio: 3.0,
            timestep_channels: 256,
            axes_dim: [32, 32, 32, 32],
            rope_theta: 2000.0,
            te_hidden_size: 5120,
            te_intermediate_size: 32768,
            te_out_layers: [10, 20, 30],
            max_sequence_length: 512,
            num_latent_channels: 32,
            vae_scale_factor: 8,
        }
    }

    /// `num_heads * head_dim` — the transformer inner width (9b: 4096).
    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// The double-block indices that carry a ControlNet branch: every other double block (the
    /// diffusers FLUX.2 ControlNet ships one control block per two base double blocks). Shared by the
    /// loader (it needs the count) and the transformer (it needs the indices) so the `step_by(2)`
    /// stride lives in one place (6937).
    pub fn control_layer_places(&self) -> Vec<usize> {
        (0..self.num_double_layers).step_by(2).collect()
    }
}

/// Bounded Mistral contract for provider tests that need to exercise the real sealed-source
/// validator rather than the production checkpoint's multi-gigabyte tensor payload.
///
/// Tests that use this must assert the production fields they care about separately. The compact
/// dimensions preserve the same architecture, behavior flags, tokenizer literals, prompt policies,
/// final norm, LM head, and packing policy while keeping the hashed fixture below a megabyte.
#[cfg(test)]
pub(crate) fn bounded_dev_encoder_contract() -> mlx_gen::gen_core::EncoderContract {
    mlx_gen::gen_core::EncoderContract {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        vocab_size: 14,
        output_width: 64,
        loaded_hidden_layers: 1,
        max_position_embeddings: 512,
        selected_hidden_layers: &[1],
        ..DEV_ENCODER_CONTRACT
    }
}

/// Bounded Qwen3 contract for sealed-source residency smoke tests.
#[cfg(test)]
pub(crate) fn bounded_klein_encoder_contract() -> mlx_gen::gen_core::EncoderContract {
    mlx_gen::gen_core::EncoderContract {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 32,
        output_width: 64,
        loaded_hidden_layers: 1,
        selected_hidden_layers: &[1],
        ..KLEIN_ENCODER_CONTRACT
    }
}

/// Bounded Pixtral companion for [`bounded_dev_encoder_contract`].
#[cfg(test)]
pub(crate) fn bounded_dev_vision_encoder_contract() -> mlx_gen::gen_core::VisionEncoderContract {
    mlx_gen::gen_core::VisionEncoderContract {
        hidden_size: 64,
        intermediate_size: 128,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        output_width: 64,
        ..DEV_VISION_ENCODER_CONTRACT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_policy_fields_match(
        bounded: mlx_gen::gen_core::EncoderContract,
        production: mlx_gen::gen_core::EncoderContract,
    ) {
        assert_eq!(bounded.architecture, production.architecture);
        assert_eq!(bounded.requires_final_norm, production.requires_final_norm);
        assert_eq!(bounded.requires_lm_head, production.requires_lm_head);
        assert_eq!(bounded.hidden_activation, production.hidden_activation);
        assert_eq!(bounded.attention_dropout, production.attention_dropout);
        assert_eq!(bounded.rms_norm_eps, production.rms_norm_eps);
        assert_eq!(bounded.qk_norm_eps, production.qk_norm_eps);
        assert_eq!(bounded.rope_theta, production.rope_theta);
        assert_eq!(bounded.attention_bias, production.attention_bias);
        assert_eq!(bounded.tie_word_embeddings, production.tie_word_embeddings);
        assert_eq!(bounded.tokenizer, production.tokenizer);
        assert_eq!(bounded.prompt_executions, production.prompt_executions);
        assert_eq!(bounded.bos_token_id, production.bos_token_id);
        assert_eq!(bounded.eos_token_id, production.eos_token_id);
        assert_eq!(bounded.image_token_id, production.image_token_id);
        assert_eq!(
            bounded.vision_start_token_id,
            production.vision_start_token_id
        );
        assert_eq!(bounded.vision_end_token_id, production.vision_end_token_id);
        assert_eq!(bounded.mrope_section, production.mrope_section);
        assert_eq!(bounded.mrope_interleaved, production.mrope_interleaved);
        assert_eq!(bounded.packing, production.packing);
        assert_eq!(
            bounded.dense_storage_dtype_probe,
            production.dense_storage_dtype_probe
        );
    }

    #[test]
    fn dev_authored_behavior_boole_must_match_the_biasless_untied_runtime() {
        assert_eq!(
            DEV_ENCODER_CONTRACT.attention_bias,
            mlx_gen::gen_core::EncoderConfigBool::Optional(false)
        );
        assert_eq!(
            DEV_ENCODER_CONTRACT.tie_word_embeddings,
            mlx_gen::gen_core::EncoderConfigBool::Optional(false)
        );
        DEV_ENCODER_CONTRACT.validate_definition().unwrap();

        let bounded = bounded_dev_encoder_contract();
        assert_policy_fields_match(bounded, DEV_ENCODER_CONTRACT);
        for field in ["attention_bias", "tie_word_embeddings"] {
            let tmp = tempfile::tempdir().unwrap();
            let encoder = tmp.path().join("encoder");
            gen_core_testkit::write_encoder_contract_fixture(&encoder, bounded).unwrap();
            bounded
                .validate_source(&mlx_gen::WeightsSource::Dir(encoder.clone()))
                .expect("the bounded source must exercise omission through the real validator");
            let config_path = encoder.join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
            config[field] = serde_json::json!(true);
            std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
            let error = bounded
                .validate_source(&mlx_gen::WeightsSource::Dir(encoder))
                .unwrap_err()
                .to_string();
            assert!(error.contains(field), "{field}: {error}");
            assert!(error.contains("expected false"), "{field}: {error}");
        }
    }

    #[test]
    fn bounded_klein_contract_retains_every_production_policy_field() {
        let bounded = bounded_klein_encoder_contract();
        assert_policy_fields_match(bounded, KLEIN_ENCODER_CONTRACT);
        bounded.validate_definition().unwrap();
    }

    #[test]
    fn bounded_vision_contract_retains_every_production_policy_field() {
        let bounded = bounded_dev_vision_encoder_contract();
        let production = DEV_VISION_ENCODER_CONTRACT;
        assert_eq!(bounded.architecture, production.architecture);
        assert_eq!(bounded.hidden_activation, production.hidden_activation);
        assert_eq!(bounded.rope_theta, production.rope_theta);
        assert_eq!(bounded.normalization_eps, production.normalization_eps);
        assert_eq!(bounded.patch_size, production.patch_size);
        assert_eq!(bounded.temporal_patch_size, production.temporal_patch_size);
        assert_eq!(bounded.spatial_merge_size, production.spatial_merge_size);
        assert_eq!(bounded.in_channels, production.in_channels);
        assert_eq!(
            bounded.num_position_embeddings,
            production.num_position_embeddings
        );
        assert_eq!(
            bounded.deepstack_visual_indexes,
            production.deepstack_visual_indexes
        );
        assert_eq!(bounded.window_size, production.window_size);
        assert_eq!(
            bounded.full_attention_block_indexes,
            production.full_attention_block_indexes
        );
        bounded
            .validate_definition(&bounded_dev_encoder_contract())
            .unwrap();
    }

    #[test]
    fn klein_9b_dims_match_fork() {
        let c = Flux2Config::klein_9b();
        assert_eq!(c.num_double_layers, 8);
        assert_eq!(c.num_single_layers, 24);
        assert_eq!(c.num_heads, 32);
        assert_eq!(c.inner_dim(), 4096);
        assert_eq!(c.joint_attention_dim, 3 * c.te_hidden_size);
        assert_eq!(c.in_channels, c.num_latent_channels * 4);
        // RoPE axes sum to the head dim; each axis emits dim/2 freqs → cos/sin width head_dim/2.
        assert_eq!(c.axes_dim.iter().sum::<usize>(), c.head_dim);
    }

    #[test]
    fn descriptors_have_expected_ids() {
        assert_eq!(Flux2Variant::Klein9b.id(), FLUX2_KLEIN_9B_ID);
        assert_eq!(Flux2Variant::Klein9bEdit.id(), FLUX2_KLEIN_9B_EDIT_ID);
        assert_eq!(Flux2Variant::Klein9bKvEdit.id(), FLUX2_KLEIN_9B_KV_EDIT_ID);
        assert!(Flux2Variant::Klein9bEdit.is_edit());
        assert!(!Flux2Variant::Klein9b.is_edit());
    }

    #[test]
    fn dev_dims_match_reference() {
        let c = Flux2Config::dev();
        assert_eq!(c.num_double_layers, 8);
        assert_eq!(c.num_single_layers, 48);
        assert_eq!(c.num_heads, 48);
        assert_eq!(c.inner_dim(), 6144);
        // joint_attention_dim = 3 × the Mistral TE hidden (5120) = 15360.
        assert_eq!(c.joint_attention_dim, 3 * c.te_hidden_size);
        assert_eq!(c.joint_attention_dim, 15360);
        assert_eq!(c.in_channels, c.num_latent_channels * 4);
        assert_eq!(c.axes_dim.iter().sum::<usize>(), c.head_dim);
        assert_eq!(c.te_out_layers, [10, 20, 30]);
    }

    #[test]
    fn dev_variant_is_txt2img_with_embedded_guidance() {
        let v = Flux2Variant::Dev;
        assert_eq!(v.id(), FLUX2_DEV_ID);
        assert_eq!(v.hf_model(), "black-forest-labs/FLUX.2-dev");
        assert!(!v.is_edit());
        assert!(!v.is_kv());
        // Guidance-distilled (embedded scalar): ~28 steps at guidance ~4, not 4-step CFG-free.
        assert_eq!(v.default_steps(), 28);
        assert_eq!(v.default_guidance(), 4.0);
        let caps = v.descriptor().capabilities;
        assert!(caps.supports_guidance);
        assert!(!caps.supports_negative_prompt);
        assert!(!caps.supports_true_cfg);
        assert!(!caps.supports_kv_cache);
        assert!(caps.supports_prompt_enhancement);
        assert!(caps.accepts(ConditioningKind::Reference));
        // config() now returns the dev dims, not klein's (the previous hardcode was a latent bug).
        assert_eq!(v.config().num_single_layers, 48);
    }

    #[test]
    fn dev_edit_variant_is_edit_with_dev_dims_and_embedded_guidance() {
        let e = Flux2Variant::DevEdit;
        assert_eq!(e.id(), FLUX2_DEV_EDIT_ID);
        // Same dev snapshot as txt2img dev (no separate -edit checkpoint).
        assert_eq!(e.hf_model(), "black-forest-labs/FLUX.2-dev");
        assert!(e.is_dev() && Flux2Variant::Dev.is_dev());
        assert!(e.is_edit() && !e.is_kv());
        // Embedded guidance + dev dims, like Dev.
        assert!(e.uses_embedded_guidance());
        assert_eq!(e.default_steps(), 28);
        assert_eq!(e.default_guidance(), 4.0);
        assert_eq!(e.config().num_single_layers, 48);
        // Edit conditioning surface = single + multi reference, like the klein edit variant; no
        // negative/true-CFG (embedded guidance), no KV cache (dev has no -kv checkpoint).
        let caps = e.descriptor().capabilities;
        assert!(caps.accepts(ConditioningKind::Reference));
        assert!(caps.accepts(ConditioningKind::MultiReference));
        assert!(
            caps.supports_guidance && !caps.supports_negative_prompt && !caps.supports_true_cfg
        );
        assert!(!caps.supports_kv_cache);
        assert!(caps.supports_prompt_enhancement);
        assert!(caps.mac_only);
    }

    #[test]
    fn kv_variant_is_edit_only_and_caches() {
        let kv = Flux2Variant::Klein9bKvEdit;
        assert!(kv.is_edit());
        assert!(kv.is_kv());
        assert!(!Flux2Variant::Klein9bEdit.is_kv());
        assert!(!kv.descriptor().capabilities.supports_prompt_enhancement);
        assert!(!Flux2Variant::Klein9b.is_kv());
        // Only the kv variant advertises the cache; it loads the distinct -kv checkpoint.
        assert!(kv.descriptor().capabilities.supports_kv_cache);
        assert!(
            !Flux2Variant::Klein9bEdit
                .descriptor()
                .capabilities
                .supports_kv_cache
        );
        assert_eq!(kv.hf_model(), "black-forest-labs/FLUX.2-klein-9b-kv");
        // Edit conditioning surface (single + multi reference), same as the plain edit variant.
        let caps = kv.descriptor().capabilities;
        assert!(caps.accepts(ConditioningKind::Reference));
        assert!(caps.accepts(ConditioningKind::MultiReference));
    }

    #[test]
    fn pag_capabilities_cover_all_flux2_variants() {
        for dev in [
            Flux2Variant::Dev.descriptor(),
            Flux2Variant::DevEdit.descriptor(),
            crate::model_control::descriptor_dev_control(),
        ] {
            let pag = dev.capabilities.pag.expect("dev pag");
            assert_eq!(pag.num_blocks, 56, "{}", dev.id);
            assert_eq!(pag.block_domain.as_ref(), "flux2_blocks");
            assert_eq!(pag.default_layers, vec![28]);
            assert_eq!((pag.default_start, pag.default_stop), (0.0, 1.0));
            assert_eq!((pag.recommended_scale, pag.max_scale), (1.5, 15.0));
        }

        for klein in [
            Flux2Variant::Klein9b.descriptor(),
            Flux2Variant::Klein9bEdit.descriptor(),
            Flux2Variant::Klein9bKvEdit.descriptor(),
        ] {
            let pag = klein.capabilities.pag.expect("klein pag");
            assert_eq!(pag.num_blocks, 32, "{}", klein.id);
            assert_eq!(pag.block_domain.as_ref(), "flux2_blocks");
            assert_eq!(pag.default_layers, vec![20]);
            assert_eq!((pag.default_start, pag.default_stop), (0.0, 0.75));
            assert_eq!((pag.recommended_scale, pag.max_scale), (1.2, 15.0));
        }
    }

    #[test]
    fn nag_capability_follows_each_variants_guidance_and_refuses_cfg_and_pag() {
        use mlx_gen::gen_core::{
            FeatureParams, GenerationRequest, NagConfig, NagGuidance, PagConfig,
        };
        let nag = NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let request = |guidance: f32, nag: NagConfig, pag: Option<PagConfig>| GenerationRequest {
            prompt: "a cat".into(),
            width: 512,
            height: 512,
            steps: Some(4),
            guidance: Some(guidance),
            features: FeatureParams {
                nag: Some(nag),
                pag,
                ..Default::default()
            },
            ..Default::default()
        };
        // Declared capability: klein's guidance is CFG, dev's (base, edit and control) the embedding.
        for (desc, guidance, on) in [
            (Flux2Variant::Klein9b.descriptor(), NagGuidance::Cfg, 1.0),
            (
                Flux2Variant::Klein9bEdit.descriptor(),
                NagGuidance::Cfg,
                1.0,
            ),
            (
                Flux2Variant::Klein9bKvEdit.descriptor(),
                NagGuidance::Cfg,
                1.0,
            ),
            (Flux2Variant::Dev.descriptor(), NagGuidance::Embedded, 4.0),
            (
                Flux2Variant::DevEdit.descriptor(),
                NagGuidance::Embedded,
                4.0,
            ),
            (
                crate::model_control::descriptor_dev_control(),
                NagGuidance::Embedded,
                4.0,
            ),
        ] {
            let capability = desc.capabilities.nag.as_ref().expect("nag capability");
            assert_eq!(capability.guidance, guidance, "{}", desc.id);
            assert!(capability.workspace.is_some(), "{}", desc.id);
            let caps = &desc.capabilities;
            let active = request(on, nag.clone(), None);
            let config = caps.resolve_nag(&active).unwrap();
            assert_eq!(config.expect("active nag").negative_prompt, "blurry");
            // Active PAG is refused; phi 0 / alpha 0 is the exact bypass.
            let pag = PagConfig {
                scale: 1.5,
                ..Default::default()
            };
            assert!(caps
                .resolve_nag(&request(on, nag.clone(), Some(pag)))
                .is_err());
            for inactive in [
                NagConfig {
                    phi: 0.0,
                    ..nag.clone()
                },
                NagConfig {
                    alpha: 0.0,
                    ..nag.clone()
                },
            ] {
                assert!(caps
                    .resolve_nag(&request(on, inactive, None))
                    .unwrap()
                    .is_none());
            }
        }
        // klein CFG (guidance 2.0) is refused with NAG, on the KV-cache edit too.
        for klein in [
            Flux2Variant::Klein9b.descriptor(),
            Flux2Variant::Klein9bKvEdit.descriptor(),
        ] {
            assert!(
                klein
                    .capabilities
                    .resolve_nag(&request(2.0, nag.clone(), None))
                    .is_err(),
                "{}",
                klein.id
            );
        }
        // The KV-cache edit declares exactly its sibling edit route's capability.
        assert_eq!(
            Flux2Variant::Klein9bKvEdit.descriptor().capabilities.nag,
            Flux2Variant::Klein9bEdit.descriptor().capabilities.nag
        );
    }
}
