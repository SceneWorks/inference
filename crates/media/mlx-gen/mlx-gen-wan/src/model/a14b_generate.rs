//! The A14B MoE `Generator` surface and generation body.

use super::*;

impl Wan14b {
    fn generate_execution_attempt(
        &self,
        request: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        // SC-20686 Metal lane: a direct `generate_impl` call unless a campaign is armed.
        mlx_gen::sc20686::observe_generation(
            &self.root,
            &request.cancel,
            self.descriptor.id,
            || mlx_gen::sc20686::RequestFacts::from_request(request),
            on_progress,
            |on_progress| self.generate_impl(request, observer, on_progress),
        )
        .map_err(Into::into)
    }
}

impl Generator for Wan14b {
    fn video_load_binding(&self) -> Option<&mlx_gen::gen_core::RenderLoadBinding> {
        self.load_binding.as_ref()
    }

    fn validate_video_plan(
        &self,
        plan: &mlx_gen::gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<()> {
        if &video_layout(&self.descriptor, &self.config, req, self.quant)? != plan.layout() {
            return Err(mlx_gen::gen_core::Error::Unsupported(
                "loaded Wan geometry differs from admission".into(),
            ));
        }
        Ok(())
    }

    fn video_memory_evidence_tier(
        &self,
        plan: &mlx_gen::gen_core::VideoRenderPlan,
        req: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryNumericTier>> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        plan.check_inputs(req)?;
        Ok(self.i2v_memory.as_ref().and_then(|p| {
            gen_core_memory_wan::validate_request(p, req)
                .is_ok()
                .then_some(p.tier)
        }))
    }

    fn project_video_memory_context(
        &self,
        plan: &mlx_gen::gen_core::VideoRenderPlan,
        req: &GenerationRequest,
        ctx: &mut mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::Result<bool> {
        plan.check_provider(self.descriptor(), self.video_load_binding())?;
        plan.check_inputs(req)?;
        if plan.geometry() != ctx.geometry {
            return Ok(false);
        }
        match &self.i2v_memory {
            Some(p) => gen_core_memory_wan::project_video_context(p, req, ctx),
            None => Ok(true),
        }
    }

    fn generate_with_execution_report(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_report(
        &self,
        req: &mlx_gen::GenerationRequest,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        let (output_res, step_cache) = mlx_gen::step_cache::with_step_cache(req.step_cache, || {
            mlx_gen::video_execution::without_capture(|| {
                self.generate_execution_attempt(req, None, on_progress)
            })
        });
        let output = output_res?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.step_cache = step_cache;
        report.nag = crate::nag::nag_execution_report(
            &self.descriptor,
            req,
            req.steps.map_or(self.config.sample_steps, |s| s as usize),
        )?;
        report.adapter_apply_reports = self
            .adapter_reports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        Ok(report)
    }

    fn generate_with_memory_execution(
        &self,
        req: &mlx_gen::GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(mlx_gen::Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        mlx_gen::video_execution::complete(self.descriptor(), &req.cancel, || {
            let (output_res, step_cache) =
                mlx_gen::step_cache::with_step_cache(req.step_cache, || {
                    self.generate_execution_attempt(req, active_observer, &mut |event| {
                        mlx_gen::video_execution::without_capture(|| on_progress(event));
                    })
                });
            let output = output_res?;
            let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
            report.step_cache = step_cache;
            report.nag = crate::nag::nag_execution_report(
                &self.descriptor,
                req,
                req.steps.map_or(self.config.sample_steps, |s| s as usize),
            )?;
            report.adapter_apply_reports = self
                .adapter_reports
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            Ok(report)
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, request: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        self.validate_impl(request).map_err(Into::into)
    }

    fn request_nag_workspace_bytes(
        &self,
        request: &GenerationRequest,
    ) -> mlx_gen::gen_core::Result<Option<u64>> {
        dense_nag_workspace_bytes(
            &self.descriptor,
            &self.config,
            A14bProviderVae::VAE_TILING,
            request,
        )
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::step_cache::with_step_cache(request.step_cache, || {
            mlx_gen::video_execution::without_capture(|| {
                self.generate_execution_attempt(request, None, on_progress)
            })
        })
        .0
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        self.i2v_memory.as_ref().map(|prepared| &prepared.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        self.i2v_memory.as_ref().map_or_else(
            || {
                if context.selection.strategy == mlx_gen::gen_core::MemoryStrategy::Resident {
                    mlx_gen::gen_core::MemorySafetyDecision::Accept
                } else {
                    mlx_gen::gen_core::MemorySafetyDecision::Reject {
                        reason: format!(
                            "{} has no prepared I2V memory receipt",
                            self.descriptor.id
                        ),
                    }
                }
            },
            |prepared| crate::i2v_memory_strategy::safety_check(prepared, context),
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        match &self.i2v_memory {
            Some(prepared) => crate::i2v_memory_strategy::prepare_execution(prepared, context),
            None => Ok(None),
        }
    }
}

impl Wan14b {
    /// Validate body — kept on the crate's own [`mlx_gen::Error`] so `?` on the capability check
    /// lifts transparently; the trait wrapper bridges the tail into [`gen_core::Error`] (epic 3720).
    pub(super) fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        Self::validate_metadata(&self.descriptor, &self.config, req)
    }

    pub(super) fn validate_metadata(
        descriptor: &ModelDescriptor,
        config: &WanModelConfig,
        req: &GenerationRequest,
    ) -> Result<()> {
        let id = descriptor.id;
        // Shared capability floor: size range (the advertised `min_size` = patch×vae_stride = 16 is
        // the sub-tile lower bound; `max_size` caps the long edge), count, guidance/negative/true_cfg,
        // sampler (`unipc`/`euler`/`dpmpp2m`), scheduler, and conditioning (none for T2V, `Reference`
        // for I2V).
        descriptor.capabilities.validate_request(id, req)?;
        // NAG (SW-7522): CFG off on both experts, PAG refused — from the route capability.
        descriptor.capabilities.resolve_nag(req)?;
        if let Some(frames) = req.frames {
            // num_frames must be 1 + 4·k (one VAE temporal chunk + 4× per chunk).
            if frames % 4 != 1 {
                return Err(Error::Msg(format!(
                    "{id}: num_frames must be 1 + 4·k (got {frames})"
                )));
            }
            if frames as usize > crate::MAX_WAN_FRAMES {
                return Err(Error::Msg(format!(
                    "{id}: num_frames {frames} exceeds the maximum {}",
                    crate::MAX_WAN_FRAMES
                )));
            }
        }
        // Reject an off-grid or over-area geometry rather than silently align-down refitting it.
        // sc-12607: the 16-px grid stride (candle rejects via `is_multiple_of(SIZE_MULTIPLE_14B)`).
        // sc-12308: the area cap (T2V was uncapped entirely; I2V refit 1280×720 → 1264×704). Both A14B
        // variants share the 14B family's 921 600 budget.
        let (dw, dh) = grid(config, A14bProviderVae::VAE_TILING);
        reject_off_grid(id, req, dw, dh)?;
        reject_over_area(id, req, dw, dh, config.max_area)?;
        // I2V channel-concat requires a single reference image (the first conditioning frame), and
        // does not support `trim_first_frames` (the reference builds `y` from `num_frames`, so an
        // extended noise length would mismatch the conditioning's temporal dim).
        if config.is_i2v_concat() {
            let Some((_, strength)) = i2v_reference(req) else {
                return Err(Error::Msg(format!(
                    "{id}: image-to-video requires a Reference conditioning image"
                )));
            };
            // sc-19571 — **refuse, do not ignore.** The A14B I2V conditions by CHANNEL-CONCAT: the
            // reference is VAE-encoded into `y` and concatenated onto every forward's latent, with
            // no denoise mask anywhere in the path. There is therefore nothing for a conditioning
            // strength to weight, and the 5B's `1 − strength` mask-blend cannot be extended here
            // (sc-19504). Accepting the knob and quietly rendering a full pin is the exact failure
            // this story exists to close, so a request that asks for anything other than a full pin
            // gets a typed error naming the mechanism.
            if strength != 1.0 {
                return Err(Error::Msg(format!(
                    "{id}: conditioning strength is not supported for A14B image-to-video (got \
                     {strength}) — the reference is channel-concatenated, not mask-blended, so \
                     there is no denoise mask to weight; use strength 1.0, or wan2_2_ti2v_5b, \
                     whose mask-blend honors it"
                )));
            }
            if req
                .extensions
                .wan
                .as_ref()
                .and_then(|w| w.trim_first_frames)
                .unwrap_or(0)
                > 0
            {
                return Err(Error::Msg(format!(
                    "{id}: trim_first_frames is not supported for I2V (the conditioning `y` is built \
                     from num_frames)"
                )));
            }
        }
        Ok(())
    }

    /// The full dual-expert MoE pipeline (port of `generate_wan.py`'s dual-model path) — serves both
    /// **T2V-A14B** and **I2V-A14B** (the struct's config selects). Resolves request knobs against the
    /// config defaults, then **stages** the phases to bound memory: (1) load UMT5, encode the prompt +
    /// negative prompt, drop the encoder; (1b, I2V only) load the z16 VAE encoder, build the
    /// channel-concat conditioning `y` from the reference image, drop it; (2) load both 14B experts,
    /// embed the contexts per expert, run the boundary-switched [`denoise_moe`] loop (with `y` for
    /// I2V), drop the experts; (3) load the z16 VAE, decode to RGB8 frames. CFG runs with the
    /// per-expert (low, high) guidance.
    pub(super) fn generate_impl(
        &self,
        req: &GenerationRequest,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        // Reject anything outside the advertised surface before doing expensive work — in particular
        // an unknown `sampler`, which `solver_kind` would otherwise silently map to UniPC.
        self.validate(req)?;
        if let Some(prepared) = &self.i2v_memory {
            crate::i2v_memory_strategy::validate_active_request(prepared, req)
                .map_err(Error::from)?;
        }
        // Every A14B route is an expert-swap route: the trajectory changes transformers at the
        // boundary, so a retained trunk residual or a rotation phase captured under the high-noise
        // expert is meaningless under the low-noise one (and retaining it would keep the outgoing
        // expert's weights alive). This provider therefore declares no approximate mechanism, and
        // refuses a non-exact plan **by name** here rather than by omission — resolving the plan is
        // what makes that refusal exist at all, and its absence was why the guard's doc claimed a
        // coverage it did not have (sc-18322).
        refuse_unwired_approximation(
            self.descriptor.id,
            "MoE expert swap",
            &self
                .descriptor
                .capabilities
                .approximation_plan(self.descriptor.id, req)?,
        )?;
        let cfg = &self.config;
        // Sequential offload (epic 12732, sc-12736): free the UMT5 TE / VAE off-GPU during denoise and
        // hold only the ACTIVE MoE expert resident (the expert swap). `Resident` (default) is the
        // byte-identical pre-swap path (both experts co-resident, no per-stage `clear_cache`).
        let offload = crate::i2v_memory_strategy::effective_offload(self.offload_policy, req);
        let sequential = offload == OffloadPolicy::Sequential;
        let attn_budget = crate::i2v_memory_strategy::attention_budget_from_request(req)?;
        let block_window = crate::i2v_memory_strategy::transformer_window_from_request(req)?;
        if block_window.is_some() && !self.adapters.is_empty() {
            return Err(Error::Unsupported(format!(
                "{}: bounded transformer residency does not support runtime adapters",
                self.descriptor.id
            )));
        }

        // --- Resolve request knobs against config defaults ---
        let vae = A14bProviderVae::VAE_TILING;
        let VideoDimensions {
            frames,
            trim_out,
            width,
            height,
            lat,
        } = video_dimensions(req, cfg, vae)?;
        let vae_stride = provider_vae_stride(vae);
        let (steps, shift, kind, seed) =
            resolve_sampler_knobs(req, cfg.sample_steps, cfg.sample_shift);
        // A scalar request `guidance` overrides both experts; otherwise use the config (low, high).
        let (low_gs, high_gs) = cfg.sample_guide_scale.resolve_dual(req.guidance);
        mlx_gen::video_execution::policy(
            "wan_moe",
            serde_json::json!({"sequential":sequential,"low_guidance_bits":low_gs.to_bits(),"high_guidance_bits":high_gs.to_bits()}),
        );
        // NAG (SW-7522) carries its own negative prompt with CFG off on both experts: the negative
        // encode slot then holds the NAG negative, which each expert projects itself, never a CFG
        // uncond.
        let nag = self.descriptor.capabilities.resolve_nag(req)?.cloned();
        let neg_prompt = match &nag {
            Some(config) => config.negative_prompt.clone(),
            None => req
                .negative_prompt
                .clone()
                .unwrap_or_else(|| cfg.sample_neg_prompt.clone()),
        };
        let nag_request = |negative| {
            nag.as_ref().map(|config| crate::pipeline::WanNagRequest {
                negative,
                config,
                shared_frames: &[],
            })
        };

        // Init-noise latent geometry: [z_dim, t_lat, h_lat, w_lat] for the (possibly trim-extended)
        // generation length.

        // sc-4986 — fail fast (catchable) if the DiT-denoise stage won't fit, before any heavy load.
        // sc-12736/sc-12795: every `Sequential` route keeps only ONE expert resident; `Resident`
        // budgets BOTH so an oversized both-resident job is rejected before loading. The
        // denoise always runs cond+uncond (batch 2).
        let low_bytes = dit_resident_bytes_for_window(
            &[self.root.join("low_noise_model.safetensors")],
            self.quant,
            block_window,
            cfg.num_layers,
        );
        let high_bytes = dit_resident_bytes_for_window(
            &[self.root.join("high_noise_model.safetensors")],
            self.quant,
            block_window,
            cfg.num_layers,
        );
        let adapter_mode = if self.config.quantization.is_some() {
            AdapterResidencyMode::Additive
        } else {
            AdapterResidencyMode::Folded
        };
        let (low_adapter_bytes, high_adapter_bytes) =
            wan14b_adapter_bytes_per_expert(&self.adapters, adapter_mode).ok_or_else(|| {
                Error::Msg(format!(
                    "{}: cannot size every additive adapter before the denoise fit gate",
                    self.descriptor.id
                ))
            })?;
        preflight_denoise_memory_guard(
            self.descriptor.id,
            wan14b_denoise_resident_bytes(
                offload,
                req.sampler.as_deref(),
                low_bytes.saturating_add(low_adapter_bytes),
                high_bytes.saturating_add(high_adapter_bytes),
            ),
            seq_len(lat, cfg.patch_size),
            cfg.dim,
            true,
            crate::nag::denoise_nag_workspace_bytes(
                &self.descriptor,
                req,
                width,
                height,
                frames + trim_out,
            )?,
        )?;

        // --- Stage 1: UMT5 text encode (loaded → used → freed) ---
        // A14B always encodes both prompts (the dual-expert default), so `skip_neg = false`; unwrap
        // the always-present negative context back to the `Array` the MoE denoise expects.
        let (context, context_null) = encode_text_staged_for_tier_with_progress(
            &self.root,
            cfg,
            &req.prompt,
            &neg_prompt,
            false,
            self.quant,
            on_progress,
        )?;
        let context_null = context_null.expect("a14b always encodes the negative context");
        // sc-12736: `encode_text_staged` already drops the UMT5 encoder before returning (only the
        // small `[1, L, dim]` raw contexts survive — each expert projects them through its own
        // `text_embedder` below). Under `Sequential`, flush its ~11 GB f32 weights out of MLX's buffer
        // cache to the OS now, so the TE is truly off-GPU for the whole denoise. `Resident` leaves the
        // cache warm (byte-identical pre-swap behavior). `context`/`context_null` are already eval'd.
        if sequential {
            mlx_rs::memory::clear_cache();
        }

        // Seeded init noise (f32, no batch dim) — matches the reference's `mx.random.normal(shape)`
        // shape; exact seeded-RNG values differ across the mlx-python/mlx-rs split (expected). I2V
        // (like the reference) starts from pure noise — the image enters via the `y` channel-concat.
        let key = random::key(seed)?;
        mlx_gen::video_execution::draw(0, "wan_initial_normal", seed);
        let init_noise = random::normal::<f32>(&lat[..], None, None, Some(&key))?;

        // --- Stage 1b (I2V only): build the channel-concat conditioning `y` (→ VAE encoder freed) ---
        // First frame = the reference image, the rest zero, VAE-encoded under a temporal mask →
        // `[20, T_lat, h_lat, w_lat]` (f32), concatenated onto each forward's noise latent in
        // `denoise_moe`. `frames` (not `gen_frames`) — validate() rejected `trim` for I2V.
        let y = if cfg.is_i2v_concat() {
            // sc-19571: the strength is deliberately NOT read here — the A14B I2V is channel-concat,
            // which has no denoise mask to weight, so `validate_impl` refuses a non-default strength
            // outright rather than accepting it and dropping it silently.
            let (image, _) = i2v_reference(req).ok_or_else(|| {
                Error::Msg(format!(
                    "{}: image-to-video requires a Reference conditioning image",
                    self.descriptor.id
                ))
            })?;
            let w = Weights::from_file_cancelable(self.root.join("vae.safetensors"), &req.cancel)?;
            let vae = A14bProviderVae::from_weights(&w)?;
            let y = build_i2v_y(&vae, image, frames, height, width, vae_stride)?;
            {
                use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
                mlx_gen::exec_policy::MlxExecPolicy::new().materialize(&y)?;
            }
            Some(y)
        } else {
            None
        };
        // sc-12736: the VAE encoder (loaded only to build `y`) drops at the brace above; `y` is eval'd
        // and independent of it. Under `Sequential`, flush the VAE out of the cache before the experts
        // load so the denoise peak is one expert, not one expert + a resident VAE. No-op for T2V.
        if sequential && y.is_some() {
            mlx_rs::memory::clear_cache();
        }

        // --- Stage 2: dual-expert MoE denoise (→ freed). Under `Sequential`, native solvers swap at
        // the step boundary and curated solvers at the exact model-evaluation boundary; both keep one
        // expert resident. `Resident` keeps both experts for byte-identical legacy behavior. ---
        let curated = req
            .sampler
            .as_deref()
            .filter(|name| is_wan_curated(Some(name)))
            .map(|name| {
                crate::pipeline::curated_phase(
                    name,
                    crate::scheduler::compute_sigmas(steps, shift, cfg.num_train_timesteps),
                    seed,
                    &lat,
                    A14bProviderVae::VAE_TILING,
                    u32::from(y.is_some()),
                    crate::pipeline::wan_expert_rule(
                        cfg.num_train_timesteps,
                        cfg.boundary * cfg.num_train_timesteps as f32,
                    ),
                )
            })
            .transpose()?;
        let active = curated
            .as_ref()
            .map(|phase| {
                mlx_gen::video_execution::enter_video_phase_with_observer(
                    phase,
                    &req.cancel,
                    observer,
                )
            })
            .transpose()?;
        let latents = if let (true, Some(phase)) = (sequential, curated.as_ref()) {
            let low_report: std::cell::Cell<Option<WanLoraReport>> = std::cell::Cell::new(None);
            let high_report: std::cell::Cell<Option<WanLoraReport>> = std::cell::Cell::new(None);
            on_progress(Progress::Loading(LoadPhase::Renderer));
            let latents = denoise_moe_curated_swapped(
                phase,
                req.sampler.as_deref().expect("curated sampler"),
                cfg.num_train_timesteps,
                &init_noise,
                y.as_ref(),
                &req.cancel,
                on_progress,
                nag_request(&context_null),
                |high| {
                    if req.cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let which = if high {
                        MoeExpert::High
                    } else {
                        MoeExpert::Low
                    };
                    let (dit, report) = self.build_expert_staged_with_memory(
                        which,
                        &req.cancel,
                        attn_budget,
                        block_window,
                    )?;
                    if req.cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let cond = dit.embed_text(&context)?;
                    let uncond = match nag {
                        Some(_) => None,
                        None => Some(dit.embed_text(&context_null)?),
                    };
                    if high {
                        high_report.set(report);
                    } else {
                        low_report.set(report);
                        if !self.adapters.is_empty() {
                            self.finalize_dual_report(
                                low_report.take().unwrap_or_default(),
                                high_report.take().unwrap_or_default(),
                            )?;
                        }
                    }
                    Ok((dit, cond, uncond, if high { high_gs } else { low_gs }))
                },
            )?;
            latents
        } else if sequential {
            let boundary_timestep = cfg.boundary * cfg.num_train_timesteps as f32;
            self.denoise_moe_swapped(
                &context,
                &context_null,
                low_gs,
                high_gs,
                kind,
                cfg.num_train_timesteps,
                steps,
                shift,
                boundary_timestep,
                &init_noise,
                y.as_ref(),
                attn_budget,
                block_window,
                &req.cancel,
                on_progress,
                nag_request(&context_null),
            )?
        } else {
            let (mut low_dit, mut high_dit) =
                self.build_resident_experts_cancelable(&req.cancel)?;
            low_dit.set_attention_budget(attn_budget);
            high_dit.set_attention_budget(attn_budget);

            // Each expert has its own text_embedding weights, so contexts are embedded per expert.
            // Under NAG there is no CFG uncond; each expert binds the NAG negative itself.
            let uncond = |dit: &WanTransformer| -> Result<Option<Array>> {
                match nag {
                    Some(_) => Ok(None),
                    None => Ok(Some(dit.embed_text(&context_null)?)),
                }
            };
            let low = Expert {
                transformer: &low_dit,
                ctx_cond: low_dit.embed_text(&context)?,
                ctx_uncond: uncond(&low_dit)?,
                guidance: low_gs,
            };
            let high = Expert {
                transformer: &high_dit,
                ctx_cond: high_dit.embed_text(&context)?,
                ctx_uncond: uncond(&high_dit)?,
                guidance: high_gs,
            };
            let boundary_timestep = cfg.boundary * cfg.num_train_timesteps as f32;
            let total = steps as u32;
            // Curated unified solver (epic 7114, sc-7121): the gen-core-only solvers route through
            // `denoise_moe_curated` (the boundary expert swap happens inside its predict closure); the
            // native unipc/euler/dpmpp2m stay on `scheduler.rs` (N1). Works for both T2V (`y = None`)
            // and I2V (`y = Some` channel-concat conditioning).
            if let Some(phase) = &curated {
                crate::pipeline::denoise_moe_curated_prepared(
                    &low,
                    &high,
                    phase,
                    req.sampler.as_deref().expect("curated sampler"),
                    cfg.num_train_timesteps,
                    &init_noise,
                    y.as_ref(),
                    &req.cancel,
                    on_progress,
                    nag_request(&context_null),
                )?
            } else {
                let mut on_step = |i: usize| {
                    on_progress(Progress::Step {
                        current: i as u32,
                        total,
                    })
                };
                denoise_moe_nag(
                    &low,
                    &high,
                    boundary_timestep,
                    kind,
                    cfg.num_train_timesteps,
                    steps,
                    shift,
                    &init_noise,
                    y.as_ref(),
                    &req.cancel,
                    &mut on_step,
                    nag_request(&context_null),
                )?
            }
        };

        if let Some(active) = active {
            drop((context, context_null, init_noise, y));
            active.finish()?;
        }

        // --- Stage 3: z16 VAE decode → RGB8 frames ---
        on_progress(Progress::Decoding);
        // sc-6894 F-009 — memory-**budgeted** (catchable) z16 decode tiling from the decoded output
        // dims (t_lat·4 frames after the non-causal decode), replacing the unbudgeted
        // `TilingConfig::auto` that could pick an over-budget tile and OOM the largest-resident model.
        // `Ok(None)` for small outputs → single-pass; an over-budget decode returns a catchable error
        // here instead of a SIGKILL in the decode. decode_to_frames re-checks `needs_tiling`.
        let out_frames = lat[1] * A14bProviderVae::VAE_TILING.temporal_scale;
        let out_height = lat[2] * A14bProviderVae::VAE_TILING.spatial_scale;
        let out_width = lat[3] * A14bProviderVae::VAE_TILING.spatial_scale;
        let tiling = a14b_decode_tiling(req, out_width, out_height, out_frames)?;
        let frames_u8 = {
            let w = Weights::from_file_cancelable(self.root.join("vae.safetensors"), &req.cancel)?;
            let vae = A14bProviderVae::from_weights(&w)?;
            decode_to_frames(&vae, &latents, tiling.as_ref(), Some(&req.cancel))?
        };
        let mut images = frames_to_images(&frames_u8)?;
        // Discard the extra leading frames generated for `trim_first_frames`.
        if trim_out > 0 {
            images.drain(0..trim_out.min(images.len()));
        }

        let fps = req.fps.unwrap_or(cfg.sample_fps);
        Ok(GenerationOutput::Video {
            frames: images,
            fps,
            audio: None,
        })
    }
}
