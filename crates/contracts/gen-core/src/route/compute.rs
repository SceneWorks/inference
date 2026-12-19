//! Pure capability, descriptor, `HOOK-4` applicability structure, and JSON computation from
//! primary [`RouteRecord`] declarations (`REG-2`, `HOOK-4`, `AP5`).

use serde_json::{json, Value};

use crate::feature::{FeatureRouteStructure, Pass0ConditioningRequirement};
use crate::generator::{
    Capabilities, ConditioningKind, FamilyExtensionKind, Modality, ModelDescriptor, SizeFloor,
    StepSupport,
};
use crate::runtime::Quant;

use super::memory_derive::{
    RouteBlockStackMemorySpec, RouteMemoryDerivationMode, RouteStagedResidencyMode,
    RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
};
use super::types::{RenderPlanScope, RouteRecord};

fn has_block_residency_surface(record: &RouteRecord, stack: RouteBlockStackMemorySpec) -> bool {
    // A marker describes a potentially valid artifact, not every installed snapshot. Check the
    // remaining load prerequisites without assuming that the marker exists on this host.
    let marker_variant = if let RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
        window_sizes,
        components,
        requires_deferred_materialization,
        requires_sequential_offload,
        require_streamable_weight_plan,
        overlay_policy,
        dense_only,
        ..
    } = stack
    {
        let mut route = record.clone();
        route
            .structure
            .memory_contract
            .as_mut()
            .expect("declared contract")
            .block_stack = RouteBlockStackMemorySpec::Streamable {
            window_sizes,
            components,
            requires_deferred_materialization,
            requires_sequential_offload,
            require_streamable_weight_plan,
            overlay_policy,
            withheld_reason: None,
            dense_only,
        };
        Some(route)
    } else {
        None
    };
    let route = marker_variant.as_ref().unwrap_or(record);
    route
        .memory_contract_surface_specs()
        .is_some_and(|surfaces| {
            surfaces.into_iter().any(|surface| {
                route
                    .derive_memory_contract(
                        &surface.spec,
                        RouteMemoryDerivationMode::WeightsFree {
                            resolved_tier: Some(surface.selector.tier),
                        },
                    )
                    .is_ok_and(|contract| {
                        contract
                            .capability(crate::MemoryStrategy::BoundedTransformerResidency)
                            .is_some_and(|capability| {
                                capability.support == crate::MemoryStrategySupport::Implemented
                            })
                    })
            })
        })
}

fn block_residency_conditions(stack: RouteBlockStackMemorySpec) -> Vec<String> {
    let mut conditions = vec!["reopenable checkpoint directory".to_string()];
    let (deferred, offload, overlay, dense) = match stack {
        RouteBlockStackMemorySpec::Streamable {
            requires_deferred_materialization,
            requires_sequential_offload,
            overlay_policy,
            dense_only,
            ..
        } => (
            requires_deferred_materialization,
            requires_sequential_offload,
            overlay_policy,
            dense_only,
        ),
        RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
            marker,
            requires_deferred_materialization,
            requires_sequential_offload,
            overlay_policy,
            dense_only,
            ..
        } => {
            conditions.push(format!("checkpoint directory contains {marker}"));
            (
                requires_deferred_materialization,
                requires_sequential_offload,
                overlay_policy,
                dense_only,
            )
        }
        _ => return Vec::new(),
    };
    if deferred {
        conditions.push("deferred materialization".into());
    }
    match offload {
        RouteWindowSequentialOffload::None => {}
        RouteWindowSequentialOffload::PolicyOnly => {
            conditions.push("sequential offload policy".into())
        }
        RouteWindowSequentialOffload::StagedSequential => {
            conditions.push("staged residency with sequential offload policy".into())
        }
    }
    match overlay {
        RouteWindowOverlayPolicy::AllowAny => {}
        RouteWindowOverlayPolicy::DisallowRuntimeAdapters => {
            conditions.push("no runtime adapters".into())
        }
        RouteWindowOverlayPolicy::DisallowAllOverlays => {
            conditions.push("no runtime overlays".into())
        }
        RouteWindowOverlayPolicy::ControlOnly => {
            conditions.push("a control checkpoint with no unrelated overlays".into())
        }
        RouteWindowOverlayPolicy::AllowSingleControlOrIpNoAdapters => conditions.push(
            "at most one optional control or IP adapter overlay and no unrelated adapters".into(),
        ),
    }
    if dense {
        conditions.push("dense weight tier".into());
    }
    conditions
}

impl RouteRecord {
    /// Compute [`Capabilities`] purely from this route's primary declarations (`REG-2`, `AP5`).
    pub fn compute_capabilities(&self) -> Capabilities {
        let s = &self.structure;
        let supports_low_res_start = self.modality == Modality::Image
            && s.denoiser.supports_low_res_transition()
            && s.latent_codec.supports_spatial_unpack_repack()
            && s.conditioning.is_pass0_low_res_start_qualified();
        let allows_low_res_start_single_ref_img2img = supports_low_res_start
            && s.conditioning.pass0_requirement
                == Pass0ConditioningRequirement::NoiseStartSupported
            && s.conditioning.kinds.contains(&ConditioningKind::Reference)
            && !s.conditioning.low_res_start_forbids_reference_conditioning;
        let mut supported_family_extensions = s.supported_family_extensions.clone();
        let unconditional_staging = s.memory_contract.as_ref().map_or(
            s.residency.unconditionally_engages_staged_residency,
            |memory| {
                !memory.resident_only
                    && match memory.staged_residency {
                        RouteStagedResidencyMode::Unconditional => true,
                        RouteStagedResidencyMode::FromResidencySurface => {
                            s.residency.unconditionally_engages_staged_residency
                        }
                        _ => false,
                    }
            },
        );
        if s.sampling.supports_h3_image_sampler
            && !supported_family_extensions.contains(&FamilyExtensionKind::H3ImageSampler)
        {
            supported_family_extensions.push(FamilyExtensionKind::H3ImageSampler);
        }

        Capabilities {
            supports_negative_prompt: s.conditioning.supports_negative_prompt,
            supports_guidance: s.sampling.supports_guidance,
            supports_true_cfg: s.sampling.supports_true_cfg,
            conditioning: s.conditioning.kinds.clone(),
            supports_lora: s.adapters.supports_lora,
            supports_lokr: s.adapters.supports_lokr,
            samplers: s.sampling.samplers.clone(),
            schedulers: s.sampling.schedulers.clone(),
            supported_guidance_methods: s.sampling.guidance_methods.clone(),
            min_size: self.limits.min_size,
            max_size: self.limits.max_size,
            max_count: self.seed_and_batch.max_count,
            supported_steps: self.limits.supported_steps.clone(),
            mac_only: self.mac_only,
            size_floor: self.limits.size_floor,
            audio_sample_rates: s.audio.sample_rates.clone(),
            max_audio_duration_secs: self.limits.max_audio_duration_secs,
            audio_voices: s.audio.voices.clone(),
            audio_languages: s.audio.languages.clone(),
            audio_edit_modes: s.audio.edit_modes.clone(),
            supports_preview: s.output.preview.is_supported(),
            supports_hdr: s.output.supports_hdr,
            supports_cfg_interval: s.sampling.supports_cfg_interval,
            supports_prompt_batch: self.seed_and_batch.supports_prompt_batch,
            supports_caption_overflow_policy: s.text_encoders.supports_caption_overflow_policy,
            supports_h3_image_sampler: s.sampling.supports_h3_image_sampler,
            max_prompt_tokens: s.text_encoders.max_prompt_tokens,
            max_enhance_tokens: s.text_encoders.max_enhance_tokens,
            supports_alpha_output: s.output.supports_alpha_output,
            supports_prompt_enhancement: s.text_encoders.supports_prompt_enhancement,
            supports_streaming: s.audio.supports_streaming,
            supports_multi_speaker: s.audio.supports_multi_speaker,
            max_speakers: s.audio.max_speakers,
            supports_segmented_lyrics: s.audio.supports_segmented_lyrics,
            supports_repetition_penalty: s.audio.supports_repetition_penalty,
            supports_reference_region: s.audio.supports_reference_region,
            supports_output_limiter: s.audio.supports_output_limiter,
            supports_symbolic_song: s.audio.supports_symbolic_song,
            supports_audio_artifacts: s.audio.supports_audio_artifacts,
            supports_song_plan_only: s.audio.supports_song_plan_only,
            supports_song_cover: s.audio.supports_song_cover,
            request_memory_strategies: s.residency.request_memory_strategies,
            supports_auto_duration: s.video.supports_auto_duration,
            supports_generated_keyframes: s.video.supports_generated_keyframes,
            max_temporal_upsample_rounds: s.upsamplers.max_temporal_upsample_rounds,
            supports_diffusion_decoder: s.latent_codec.supports_diffusion_decoder,
            supports_conversation_history: s.audio.supports_conversation_history,
            supports_conversation_session: s.audio.supports_conversation_session,
            supported_quants: s.weight_plan.supported_quants,
            component_precision_floors: s.weight_plan.component_precision_floors,
            supports_ar_load_controls: s.weight_plan.supports_ar_load_controls,
            supports_kv_cache: s.residency.supports_kv_cache,
            requires_sigma_shift: s.sampling.requires_sigma_shift,
            supports_sequential_offload: s.residency.supports_sequential_offload,
            unconditionally_engages_staged_residency: unconditional_staging,
            execution: s.execution.clone(),
            approximation: s.approximation.clone(),
            pag: s.denoiser.pag().cloned(),
            nag: s.denoiser.nag().copied(),
            nag_selected_default: s.denoiser.nag_selected_default(),
            supports_phases: s.denoiser.supports_multiphase_denoise(),
            supports_low_res_start,
            pass0_requirement: s.conditioning.pass0_requirement,
            conditioning_modules: s.conditioning.module_specs.clone(),
            allows_low_res_start_single_ref_img2img,
            supported_family_extensions,
        }
    }

    /// Compute [`ModelDescriptor`] purely from this route's primary declarations (`REG-2`, `AP5`).
    pub fn compute_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor {
            encoder_contract: self.structure.text_encoders.encoder_contract,
            denoiser_output_latent_space: self.structure.latent_codec.output_latent_space,
            control_kinds: self.structure.conditioning.control_kinds.clone(),
            required_components: self.structure.weight_plan.required_components,
            id: self.route_id,
            family: self.family,
            backend: self.backend,
            modality: self.modality,
            capabilities: self.compute_capabilities(),
        }
    }

    /// Derive [`FeatureRouteStructure`] purely from this route's primary declarations (`HOOK-4`, `AP5`).
    ///
    /// Zero hardcoded model-ID lookup tables and zero string-matching heuristics on `route_id`:
    /// removing any structural precondition from this [`RouteRecord`] immediately flips Feature
    /// applicability and refusal reasons.
    pub fn to_feature_route_structure(&self) -> FeatureRouteStructure {
        let s = &self.structure;
        let has_render_plan = self.bindings.render_plan.is_some();
        let compiles_single_and_multi_pass = has_render_plan
            && self.bindings.render_plan_scope == RenderPlanScope::SingleAndMultiPass;
        let (pixel_stride, token_width) = if self.modality == Modality::Audio {
            (None, None)
        } else {
            (
                s.latent_codec
                    .effective_pixel_stride(self.limits.size_floor),
                s.latent_codec.effective_token_width(),
            )
        };
        let has_packed_image_trajectory = self.modality == Modality::Image
            && compiles_single_and_multi_pass
            && pixel_stride.is_some_and(|stride| stride > 0)
            && token_width.is_some_and(|width| width > 0);
        let supports_spatial_unpack_repack = self.modality == Modality::Image
            && has_packed_image_trajectory
            && s.latent_codec.supports_spatial_unpack_repack();
        let default_executed_steps = self.defaults.steps;
        let supports_clean_estimate_renoise_transition = s.denoiser.supports_low_res_transition()
            && compiles_single_and_multi_pass
            && supports_spatial_unpack_repack
            && default_executed_steps.is_some_and(|steps| steps >= 2);
        let supports_multiphase_denoise = s.denoiser.supports_multiphase_denoise();
        let supports_produced_reference_multipass = compiles_single_and_multi_pass
            && has_packed_image_trajectory
            && s.conditioning.kinds.contains(&ConditioningKind::Reference);
        let supports_expert_switching = s.denoiser.supports_expert_switching();
        let supports_pag = s.denoiser.pag().is_some();
        let supports_nag = s.denoiser.nag().is_some();
        let min_size = (self.limits.min_size > 0).then_some(self.limits.min_size);
        let has_bounded_attention_strategy = s
            .residency
            .request_memory_strategies
            .contains(&crate::MemoryStrategy::BoundedAttention);
        let supports_bounded_attention = has_bounded_attention_strategy
            || (!matches!(self.modality, Modality::Audio | Modality::Vector)
                && !matches!(s.denoiser, super::types::ModelBinding::NonDiffusion { .. }));
        let indexed_streamable_count = s.weight_plan.plan.as_ref().and_then(|plan| {
            plan.components
                .iter()
                .filter_map(|component| match component.block_layout {
                    crate::weight_plan::BlockLayout::IndexedBlocks {
                        count,
                        streamable: true,
                        ..
                    } if count > 0 => u32::try_from(count).ok(),
                    _ => None,
                })
                .max()
        });
        // The actual route memory contract can use a separately owned stack (e.g. an
        // SDXL UNet's named groups). Its explicit support and window domain take precedence
        // over the legacy indexed WeightPlan hint. Request-specific prerequisites still belong
        // to memory-contract derivation/admission.
        let (
            streamable_block_count,
            block_residency_windows,
            block_residency_unavailable_reason,
            block_residency_conditions,
        ) = match s.memory_contract.as_ref() {
            None => (indexed_streamable_count, None, None, Vec::new()),
            Some(memory) if memory.resident_only => {
                (None, None, Some("route is resident-only"), Vec::new())
            }
            Some(memory) => match memory.block_stack {
                RouteBlockStackMemorySpec::Streamable {
                    withheld_reason: Some(reason),
                    ..
                }
                | RouteBlockStackMemorySpec::StructurallyNotApplicable(reason) => {
                    (None, None, Some(reason), Vec::new())
                }
                RouteBlockStackMemorySpec::Streamable {
                    window_sizes,
                    require_streamable_weight_plan,
                    ..
                }
                | RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
                    window_sizes,
                    require_streamable_weight_plan,
                    ..
                } => {
                    if require_streamable_weight_plan && indexed_streamable_count.is_none() {
                        (
                            None,
                            None,
                            Some("route requires an indexed streamable WeightPlan"),
                            Vec::new(),
                        )
                    } else if !has_block_residency_surface(self, memory.block_stack) {
                        (
                            None,
                            None,
                            Some("no declared load surface supports block residency"),
                            Vec::new(),
                        )
                    } else {
                        (
                            window_sizes.iter().copied().max(),
                            Some(window_sizes),
                            None,
                            block_residency_conditions(memory.block_stack),
                        )
                    }
                }
                RouteBlockStackMemorySpec::EagerOnly => (
                    None,
                    None,
                    Some("route requires eager materialization"),
                    Vec::new(),
                ),
                RouteBlockStackMemorySpec::Unsupported => (
                    None,
                    None,
                    Some("route does not implement block residency"),
                    Vec::new(),
                ),
            },
        };

        let is_diffusion_route =
            !matches!(s.denoiser, super::types::ModelBinding::NonDiffusion { .. });

        FeatureRouteStructure {
            route_id: self.route_id.to_string(),
            family: self.family.to_string(),
            backend: self.backend.to_string(),
            modality: self.modality,
            is_diffusion_route,
            has_render_plan,
            has_packed_image_trajectory,
            supports_spatial_unpack_repack,
            supports_clean_estimate_renoise_transition,
            pass0_conditioning: s.conditioning.pass0_requirement,
            conditioning_modules: s.conditioning.module_specs.clone(),
            supports_multiphase_denoise,
            supports_produced_reference_multipass,
            supports_expert_switching,
            supports_pag,
            supports_nag,
            supports_guidance: s.sampling.supports_guidance,
            default_executed_steps,
            pixel_stride,
            token_width,
            min_size,
            tiling_law: s.latent_codec.tiling_law.copied(),
            supports_bounded_attention,
            streamable_block_count,
            block_residency_windows,
            block_residency_unavailable_reason,
            block_residency_conditions,
        }
    }

    /// Machine-readable JSON summary of this route's primary declarations, defaults, and limits.
    pub fn to_json(&self) -> Value {
        json!({
            "route_id": self.route_id,
            "family": self.family,
            "backend": self.backend,
            "modality": modality_name(self.modality),
            "mac_only": self.mac_only,
            "binding": self.structure.denoiser,
            "defaults": self.defaults,
            "limits": {
                "min_size": self.limits.min_size,
                "max_size": self.limits.max_size,
                "size_floor": size_floor_json(self.limits.size_floor),
                "supported_steps": step_support_json(&self.limits.supported_steps),
                "max_audio_duration_secs": self.limits.max_audio_duration_secs,
            },
            "seed_and_batch": self.seed_and_batch,
            "text_encoders": self.structure.text_encoders,
            "conditioning": {
                "pass0_requirement": self.structure.conditioning.pass0_requirement,
                "supports_negative_prompt": self.structure.conditioning.supports_negative_prompt,
                "modules": self.structure.conditioning.modules,
            },
            "latent_codec": self.structure.latent_codec,
            "upsamplers": self.structure.upsamplers,
            "adapters": self.structure.adapters,
            "residency": self.structure.residency,
            "weight_plan": {
                "source_kind": self.structure.weight_plan.source_kind,
                "supported_quants": self.structure.weight_plan.supported_quants.iter().copied().map(quant_name).collect::<Vec<_>>(),
                "required_components": self.structure.weight_plan.required_components,
                "requires_control_overlay": self.structure.weight_plan.requires_control_overlay,
                "requires_ip_adapter_overlay": self.structure.weight_plan.requires_ip_adapter_overlay,
                "requires_identity_overlay": self.structure.weight_plan.requires_identity_overlay,
            },
            "output": self.structure.output,
            "has_generator": self.bindings.generator.is_some(),
            "has_render_plan": self.bindings.render_plan.is_some(),
            "render_plan_scope": self.bindings.render_plan.map(|_| self.bindings.render_plan_scope),
            "has_video_plan": self.bindings.video_plan.is_some(),
            "has_memory_contract": self.bindings.memory.contract.is_some(),
        })
    }
}

fn modality_name(modality: Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Video => "video",
        Modality::Both => "both",
        Modality::Audio => "audio",
        Modality::Vector => "vector",
    }
}

fn quant_name(quant: Quant) -> &'static str {
    match quant {
        Quant::Q4 => "q4",
        Quant::Q8 => "q8",
        Quant::Nvfp4 => "nvfp4",
        Quant::Fp8Rowwise => "fp8r",
    }
}

fn size_floor_json(floor: SizeFloor) -> Value {
    match floor {
        SizeFloor::RangeChecked => json!({ "kind": "range_checked" }),
        SizeFloor::RangeCheckedOnGrid { multiple } => {
            json!({ "kind": "range_checked_on_grid", "multiple": multiple })
        }
        SizeFloor::RangeCheckedOnGridArea {
            multiple,
            max_cells,
        } => json!({
            "kind": "range_checked_on_grid_area",
            "multiple": multiple,
            "max_cells": max_cells,
        }),
        SizeFloor::ResolvedDownstream => json!({ "kind": "resolved_downstream" }),
        SizeFloor::ResolvedDownstreamExplicitGrid { multiple } => json!({
            "kind": "resolved_downstream_explicit_grid",
            "multiple": multiple,
        }),
    }
}

fn step_support_json(steps: &StepSupport) -> Value {
    match steps {
        StepSupport::Unconstrained => json!({ "kind": "unconstrained" }),
        StepSupport::Exact(counts) => json!({ "kind": "exact", "values": counts }),
        StepSupport::Range { min, max } => json!({ "kind": "range", "min": min, "max": max }),
    }
}
