//! The A14B MoE providers (T2V and I2V): load-time quant, decode tiling and construction.

use super::*;

/// The loaded Wan2.2 T2V-A14B. Holds the resolved config + the snapshot directory; the heavy
/// components (UMT5 TE, the two 14B experts, the z16 VAE) are **staged** inside
/// [`Wan14b::generate`] — loaded, used, then dropped in turn — to bound peak memory (mirrors
/// `generate_wan.py`, which never holds the T5 encoder and both 27 GB experts resident at once).
pub struct Wan14b {
    pub(super) load_binding: Option<mlx_gen::gen_core::RenderLoadBinding>,
    pub(super) descriptor: ModelDescriptor,
    pub(super) config: WanModelConfig,
    pub(super) root: PathBuf,
    /// LoRA adapters merged onto the experts at generate time (sc-2683). Empty for a plain load;
    /// `moe_expert`-tagged specs route to the high/low expert (shared = both).
    pub(super) adapters: Vec<AdapterSpec>,
    /// Optional Q4/Q8 quantization for the transformer experts (sc-2682). `None` = dense bf16 (or a
    /// pre-quantized snapshot, which `from_weights` builds packed from its `config.json` manifest —
    /// see [`resolve_load_time_quant`]). When `Some`, [`Wan14b::generate`] quantizes **each** expert
    /// independently after load (transformer-only: attn `q/k/v/o` + `ffn.fc1/fc2`; T5 + VAE stay f32).
    pub(super) quant: Option<Quant>,
    /// Component-residency strategy for the denoise (epic 12732, sc-12736). [`OffloadPolicy::Resident`]
    /// (default) holds **both** ~8-9 GB MoE experts resident for the whole loop (the byte-identical
    /// pre-swap path). [`OffloadPolicy::Sequential`] runs the **expert swap** — only the ACTIVE expert
    /// is resident (high `0..k`, then evict-then-load the low `k..steps`, never co-resident) and the
    /// UMT5 TE / VAE encoder are `clear_cache`-freed off-GPU during denoise — bounding the unified-memory
    /// peak to ~one expert. Advertised via `supports_sequential_offload` so the worker's fit-gate can
    /// select it under a memory ceiling. Captured from [`LoadSpec::offload_policy`] at load.
    pub(super) offload_policy: OffloadPolicy,
    /// Exact provider-owned public-I2V artifact and adapter receipt. Absent on direct T2V loads.
    pub(super) i2v_memory: Option<crate::i2v_memory_strategy::PreparedWanI2vMemory>,
    /// Per-adapter apply outcomes from the most recent adapter fold/install (sc-27451), published
    /// through [`Generator::adapter_apply_reports`]. Interior-mutable because the adapters apply
    /// inside `generate(&self)`.
    pub(super) adapter_reports: std::sync::Mutex<Vec<AdapterApplyReport>>,
}

impl Wan14b {
    /// The resolved model config.
    pub fn config(&self) -> &WanModelConfig {
        &self.config
    }

    /// Enforce the "matched no module across either expert" error + surface the combined partial skips
    /// after an adapter apply (fold OR additive) — shared by both paths so the message can't drift. A
    /// non-empty adapter set that applied nothing across BOTH experts is a format/prefix
    /// misconfiguration; per-key skips (a target absent from this checkpoint) are surfaced as a
    /// warning, not fatal, mirroring the reference.
    pub(super) fn finalize_dual_report(
        &self,
        low: WanLoraReport,
        high: WanLoraReport,
    ) -> Result<()> {
        if low.applied + high.applied == 0 {
            return Err(Error::Msg(format!(
                "{}: {} LoRA file(s) matched no module across either expert — check the format \
                 (expected PEFT `lora_A/B` or kohya `lora_down/up`, `diffusion_model.`-prefixed Wan \
                 module names)",
                self.descriptor.id,
                self.adapters.len()
            )));
        }
        *self
            .adapter_reports
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = adapter_apply_reports(
            &self.adapters,
            &[low.per_spec.as_slice(), high.per_spec.as_slice()],
        );
        let mut skipped = low.skipped;
        skipped.extend(high.skipped);
        skipped.sort();
        skipped.dedup();
        warn_skipped_adapters(self.descriptor.id, &skipped);
        Ok(())
    }

    /// **Dense-bf16 path.** Fold the load-time LoRA/LoKr adapters onto the two expert weight maps in
    /// place (sc-2683), before the [`WanTransformer`]s are built (the reference fold order: LoRA folds
    /// into the dense weight, then `spec.quantize` may quantize it). No-op without adapters (the
    /// no-adapter path is byte-identical). Shared specs merge onto both experts, `moe_expert`-tagged
    /// specs onto their own (the reference `(loras)+(loras_high/low)` split). Called only for a dense
    /// snapshot; a pre-quantized snapshot uses [`Wan14b::install_adapters_additive`] (sc-10045).
    pub(super) fn merge_adapters(&self, low_w: &mut Weights, high_w: &mut Weights) -> Result<()> {
        if self.adapters.is_empty() {
            return Ok(());
        }
        let low = merge_wan_adapters(low_w, &self.adapters, MoeExpert::Low)?;
        let high = merge_wan_adapters(high_w, &self.adapters, MoeExpert::High)?;
        self.finalize_dual_report(low, high)
    }

    /// **Pre-quantized (packed Q4/Q8) path (sc-10045).** Install the load-time LoRA adapters onto the
    /// two already-built (packed) expert [`WanTransformer`]s as forward-time residuals — the bases
    /// stay packed, never dequantized (removing the old `model.rs:614` rejection). No-op without
    /// adapters. Shared specs install onto both experts, `moe_expert`-tagged onto their own (same
    /// high/low routing as the fold path). Plain LoRA and **LoKr** both apply (LoKr via the structured
    /// deferred-Kronecker vec-trick, sc-10050); only LoHa on a packed tier is rejected up front with an
    /// actionable error (deferred to sc-10051). Called only for a pre-quantized snapshot; a dense
    /// snapshot uses [`Wan14b::merge_adapters`] instead.
    pub(super) fn install_adapters_additive(
        &self,
        low_dit: &mut WanTransformer,
        high_dit: &mut WanTransformer,
    ) -> Result<()> {
        if self.adapters.is_empty() {
            return Ok(());
        }
        let prepared = prepare_packed_adapters(self.descriptor.id, &self.adapters)?;
        let low = apply_prepared_wan_adapters_additive(
            low_dit,
            &self.adapters,
            MoeExpert::Low,
            &prepared,
        )?;
        let high = apply_prepared_wan_adapters_additive(
            high_dit,
            &self.adapters,
            MoeExpert::High,
            &prepared,
        )?;
        self.finalize_dual_report(low, high)
    }

    /// Build **one** MoE expert's transformer, staged and cooperatively cancelable (sc-12736,
    /// `WGT-5`, `PIPE-15`): load its `{high,low}_noise_model.safetensors` via
    /// `Weights::from_file_cancelable`, apply *this* expert's adapters (dense FOLD before the build
    /// / packed ADDITIVE install after it), and quantize if requested — polling `cancel` between
    /// every stage and flushing MLX's buffer cache via
    /// [`mlx_gen::gen_core::weight_plan::SlotSwapGuard`] if cancelled or errored mid-load.
    pub(super) fn build_expert_staged_with_memory(
        &self,
        which: MoeExpert,
        cancel: &CancelFlag,
        attn_budget: mlx_gen::attention::AttentionBudget,
        block_window: Option<usize>,
    ) -> Result<(WanTransformer, Option<WanLoraReport>)> {
        self.build_expert_staged_cancelable_with_memory_and_cleanup(
            which,
            cancel,
            attn_budget,
            block_window,
            mlx_rs::memory::clear_cache,
        )
    }

    #[cfg(test)]
    pub(super) fn build_expert_staged_cancelable_with_cleanup(
        &self,
        which: MoeExpert,
        cancel: &CancelFlag,
        cleanup: impl FnOnce(),
    ) -> Result<(WanTransformer, Option<WanLoraReport>)> {
        self.build_expert_staged_cancelable_with_memory_and_cleanup(
            which,
            cancel,
            mlx_gen::attention::AttentionBudget::UNBOUNDED,
            None,
            cleanup,
        )
    }

    fn build_expert_staged_cancelable_with_memory_and_cleanup(
        &self,
        which: MoeExpert,
        cancel: &CancelFlag,
        attn_budget: mlx_gen::attention::AttentionBudget,
        block_window: Option<usize>,
        cleanup: impl FnOnce(),
    ) -> Result<(WanTransformer, Option<WanLoraReport>)> {
        let guard = mlx_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(cleanup);
        cancel.check_or(|| Error::Canceled)?;
        let cfg = &self.config;
        let (component_id, file) = match which {
            MoeExpert::Low => ("low_noise_model", "low_noise_model.safetensors"),
            MoeExpert::High => ("high_noise_model", "high_noise_model.safetensors"),
        };
        let path = self.root.join(file);
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_a14b_expert_preflight_plan(component_id, cfg.num_layers),
            component_id,
            &mlx_gen::WeightsSource::File(path.clone()),
            self.quant,
            None,
            cancel,
            &mut hooks,
        )?;
        cancel.check_or(|| Error::Canceled)?;
        let mut w = Weights::from_file_cancelable(&path, cancel)?;
        cancel.check_or(|| Error::Canceled)?;
        let prequantized = cfg.quantization.is_some();
        mlx_gen::video_execution::policy(
            "wan_expert_weight_tier",
            serde_json::json!({"stored":format!("{:?}",cfg.quantization),"applied":format!("{:?}",self.quant)}),
        );
        let has_adapters = !self.adapters.is_empty();
        // DENSE bf16 snapshot: FOLD this expert's LoRA/LoKr into the weights BEFORE building (fold,
        // then `spec.quantize` may quantize the merged weight) — mirrors `merge_adapters`, per expert.
        let (mut dit, fold_report) = if let Some(window) = block_window {
            if has_adapters {
                return Err(Error::Unsupported(format!(
                    "{}: bounded transformer residency does not support runtime adapters",
                    self.descriptor.id
                )));
            }
            let stream = crate::residency::WanBlockStream::new(
                WeightsSource::File(path),
                cfg.clone(),
                &self.adapters,
            )?;
            let mut dit = WanTransformer::from_weights_deferred(&w, cfg)?;
            dit.attach_block_stream(stream, window, cancel.clone())?;
            (dit, None)
        } else {
            let fold_report = if !prequantized && has_adapters {
                let report = merge_wan_adapters(&mut w, &self.adapters, which)?;
                cancel.check_or(|| Error::Canceled)?;
                Some(report)
            } else {
                None
            };
            (WanTransformer::from_weights(&w, cfg)?, fold_report)
        };
        drop(w);
        cancel.check_or(|| Error::Canceled)?;
        if let Some(q) = self.quant {
            dit.quantize(q.bits(), None)?;
            cancel.check_or(|| Error::Canceled)?;
        }
        // PRE-QUANTIZED (packed Q4/Q8) snapshot: install this expert's adapters as forward-time
        // residuals AFTER building (the bases stay packed) — mirrors `install_adapters_additive`.
        let report = if prequantized && has_adapters {
            let prepared = prepare_packed_adapters(self.descriptor.id, &self.adapters)?;
            let report =
                apply_prepared_wan_adapters_additive(&mut dit, &self.adapters, which, &prepared)?;
            cancel.check_or(|| Error::Canceled)?;
            Some(report)
        } else {
            fold_report
        };
        dit.set_attention_budget(attn_budget);
        guard.commit();
        Ok((dit, report))
    }

    /// Build **both** MoE experts for the resident path with cooperative [`CancelFlag`] checks
    /// across file loads, adapter folds/installs, transformer builds, and quantization, guarded by
    /// [`mlx_gen::gen_core::weight_plan::SlotSwapGuard`] so any abort drops partial weights BEFORE
    /// calling `mlx_rs::memory::clear_cache()` (`WGT-5`, `PIPE-15`).
    pub(super) fn build_resident_experts_cancelable(
        &self,
        cancel: &CancelFlag,
    ) -> Result<(WanTransformer, WanTransformer)> {
        self.build_resident_experts_cancelable_with_cleanup(cancel, mlx_rs::memory::clear_cache)
    }

    pub(super) fn build_resident_experts_cancelable_with_cleanup(
        &self,
        cancel: &CancelFlag,
        cleanup: impl FnOnce(),
    ) -> Result<(WanTransformer, WanTransformer)> {
        // Declared FIRST so on any early `?` exit, `high_dit`/`low_dit`/`high_w`/`low_w` drop
        // BEFORE `cleanup` flushes MLX's Metal buffer cache.
        let guard = mlx_gen::gen_core::weight_plan::SlotSwapGuard::with_cleanup(cleanup);
        cancel.check_or(|| Error::Canceled)?;
        let cfg = &self.config;
        let low_path = self.root.join("low_noise_model.safetensors");
        let high_path = self.root.join("high_noise_model.safetensors");
        // Preflight BOTH MoE experts header-only before opening either weight payload so a broken
        // or missing high-noise expert never wastes memory loading `low_w` first.
        let mut low_hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_a14b_expert_preflight_plan("low_noise_model", cfg.num_layers),
            "low_noise_model",
            &mlx_gen::WeightsSource::File(low_path.clone()),
            self.quant,
            None,
            cancel,
            &mut low_hooks,
        )?;
        cancel.check_or(|| Error::Canceled)?;
        let mut high_hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_a14b_expert_preflight_plan("high_noise_model", cfg.num_layers),
            "high_noise_model",
            &mlx_gen::WeightsSource::File(high_path.clone()),
            self.quant,
            None,
            cancel,
            &mut high_hooks,
        )?;
        cancel.check_or(|| Error::Canceled)?;
        let mut low_w = Weights::from_file_cancelable(low_path, cancel)?;
        cancel.check_or(|| Error::Canceled)?;
        let mut high_w = Weights::from_file_cancelable(high_path, cancel)?;
        cancel.check_or(|| Error::Canceled)?;
        // Adapter routing (sc-2683 / sc-2393 / sc-10045), two mutually-exclusive paths:
        //   • DENSE bf16 snapshot → FOLD LoRA/LoKr into each expert's dense weights BEFORE
        //     building (the fork order: fold, then `spec.quantize` may quantize the merged weight).
        //   • PRE-QUANTIZED (packed Q4/Q8) snapshot → build both experts packed first, then install
        //     LoRA as forward-time residuals per expert (bases stay packed; LoKr/LoHa rejected up
        //     front, deferred to sc-10050/sc-10051). Removes the old `model.rs:614` hard error.
        // Q4/Q8 (sc-2682) is transformer-only (attn q/k/v/o + ffn.fc1/fc2; T5 above + VAE below stay
        // f32 — the reference's quant scope), two routes:
        //   • pre-quantized snapshot (config.json `quantization` block) → `from_weights` already
        //     built the experts quantized from the on-disk packed weights (`self.quant` is None,
        //     resolved in load), so they load at the reduced ~Q4/Q8 size — the low-peak path;
        //   • dense bf16 snapshot + `spec.quantize` → quantize each expert in-memory after the fold.
        // Either way both experts are quantized independently.
        let prequantized = self.config.quantization.is_some();
        mlx_gen::video_execution::policy(
            "wan_weight_tier",
            serde_json::json!({"stored":format!("{:?}",self.config.quantization),"applied":format!("{:?}",self.quant)}),
        );
        if !prequantized {
            self.merge_adapters(&mut low_w, &mut high_w)?;
            cancel.check_or(|| Error::Canceled)?;
        }
        let mut low_dit = WanTransformer::from_weights(&low_w, cfg)?;
        drop(low_w);
        cancel.check_or(|| Error::Canceled)?;
        let mut high_dit = WanTransformer::from_weights(&high_w, cfg)?;
        drop(high_w);
        cancel.check_or(|| Error::Canceled)?;
        if let Some(q) = self.quant {
            low_dit.quantize(q.bits(), None)?;
            cancel.check_or(|| Error::Canceled)?;
            high_dit.quantize(q.bits(), None)?;
            cancel.check_or(|| Error::Canceled)?;
        }
        if prequantized {
            self.install_adapters_additive(&mut low_dit, &mut high_dit)?;
            cancel.check_or(|| Error::Canceled)?;
        }
        guard.commit();
        Ok((low_dit, high_dit))
    }

    /// The **sequential-offload** dual-expert denoise (sc-12736, epic 12732) — the staged twin of the
    /// resident [`denoise_moe`] that keeps only the ACTIVE ~8-9 GB expert resident, dropping the
    /// unified-memory denoise peak to ~one expert on a Mac ceiling. High runs steps `0..k`
    /// (`t ≥ boundary_timestep`); then, via [`staged_expert_swap`]'s **evict-then-load** discipline, the
    /// high expert is dropped and its buffers `clear_cache`-flushed **before** the low expert loads,
    /// which runs `k..steps`. Flow-match timesteps decrease monotonically ⇒ exactly one boundary
    /// crossing ⇒ at most one swap; the two experts are **never co-resident** (the Pillar-1 win).
    ///
    /// **Parity:** one continuous scheduler advances across the swap and each expert drives the
    /// identical per-step [`denoise_expert_slice`] the resident [`denoise_moe`] drives, so the prefix/suffix
    /// split reproduces the resident per-step `t ≥ boundary` choice bit-for-bit — only residency /
    /// lifetime changes. Each expert projects the raw UMT5 `context`/`context_null` through its **own**
    /// `text_embedder` after it loads (the entangled per-expert projection), so the small raw contexts
    /// stay resident across the swap. Curated solvers use a separate per-eval swap because Heun and
    /// DPM++ SDE may cross the boundary during a sub-evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn denoise_moe_swapped(
        &self,
        context: &Array,
        context_null: &Array,
        low_gs: f32,
        high_gs: f32,
        kind: SolverKind,
        num_train_timesteps: usize,
        steps: usize,
        shift: f32,
        boundary_timestep: f32,
        init_noise: &Array,
        y: Option<&Array>,
        attn_budget: mlx_gen::attention::AttentionBudget,
        block_window: Option<usize>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        nag: Option<crate::pipeline::WanNagRequest<'_>>,
    ) -> Result<Array> {
        // sc-2957 compiled elementwise glue, active for the whole (both-expert) denoise — see
        // `denoise_moe`. Scoped + restored on drop by the RAII guard.
        let _compile_glue = crate::transformer::CompileGlueGuard::enable();
        let sigmas = compute_sigmas(steps, shift, num_train_timesteps);
        let timesteps = integer_timesteps(&sigmas, num_train_timesteps);
        mlx_gen::video_execution::sampling(
            "wan_moe_swapped",
            &format!("{kind:?}"),
            "flow_velocity",
            serde_json::json!({"low_guidance_bits":low_gs.to_bits(),"high_guidance_bits":high_gs.to_bits(),"boundary_bits":boundary_timestep.to_bits()}),
        );
        mlx_gen::video_execution::schedule("wan_moe_swapped", &sigmas);
        mlx_gen::video_execution::policy(
            "wan_moe_residency",
            serde_json::json!({"expert_swap":true}),
        );
        // High runs `0..k` (`t ≥ boundary`), low runs `k..steps` — the single high→low crossing.
        let k = crossing_index(&timesteps, boundary_timestep);
        let mut latents = init_noise.clone();
        let total = steps as u32;

        // Each expert's adapter report, carried out of its (dropped-before-the-next-loads) load closure
        // so the cross-expert "matched no module across either expert" guard runs once both are known.
        let high_report: std::cell::Cell<Option<WanLoraReport>> = std::cell::Cell::new(None);
        let low_report: std::cell::Cell<Option<WanLoraReport>> = std::cell::Cell::new(None);

        // Build a borrowed `Expert` (per-expert `text_embedder` projection of the raw contexts) and run
        // its step range through the typed `WanNativeDriver` + request-owned `DriverRunState` (`Carry`).
        let denoise_expert = |dit: &WanTransformer,
                              guidance: f32,
                              range: std::ops::Range<usize>,
                              phase: usize,
                              st: &mut SwapState| {
            cancel.check_or(|| Error::Canceled)?;
            // Under NAG (SW-7522) there is no CFG uncond: this expert binds the NAG negative itself.
            let e = Expert {
                transformer: dit,
                ctx_cond: dit.embed_text(context)?,
                ctx_uncond: match nag {
                    Some(_) => None,
                    None => Some(dit.embed_text(context_null)?),
                },
                guidance,
            };
            cancel.check_or(|| Error::Canceled)?;
            let grid = dit.patch_grid(init_noise);
            let op = &mut *st.on_progress;
            let mut on_step = |i: usize| {
                op(Progress::Step {
                    current: i as u32,
                    total,
                })
            };
            denoise_expert_slice(
                kind,
                num_train_timesteps,
                steps,
                shift,
                &e,
                grid,
                y,
                &mut *st.latents,
                range,
                phase,
                cancel,
                &mut st.driver_state,
                &mut on_step,
                nag,
            )
        };

        let mut state = SwapState {
            driver_state: mlx_gen::driver::DriverRunState::new(),
            latents: &mut latents,
            on_progress: &mut *on_progress,
        };
        cancel.check_or(|| Error::Canceled)?;
        staged_expert_swap_cancelable(
            k,
            steps,
            cancel,
            &mut state,
            // load high
            |st| {
                cancel.check_or(|| Error::Canceled)?;
                (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                let (dit, report) = self.build_expert_staged_with_memory(
                    MoeExpert::High,
                    cancel,
                    attn_budget,
                    block_window,
                )?;
                cancel.check_or(|| Error::Canceled)?;
                high_report.set(report);
                Ok(dit)
            },
            // use high over `0..k`
            |dit, st| denoise_expert(dit, high_gs, 0..k, 0, st),
            // load low
            |st| {
                cancel.check_or(|| Error::Canceled)?;
                (st.on_progress)(Progress::Loading(LoadPhase::Renderer));
                let (dit, report) = self.build_expert_staged_with_memory(
                    MoeExpert::Low,
                    cancel,
                    attn_budget,
                    block_window,
                )?;
                cancel.check_or(|| Error::Canceled)?;
                low_report.set(report);
                // Both experts' reports are now known → run the cross-expert zero-match guard before
                // the low denoise (fail fast). An expert that owned no steps (didn't load) contributes
                // a default (applied 0) report, so the guard still requires SOME loaded expert to have
                // matched. No-op without adapters. (For the A14B the schedule always spans ~999→0, so
                // both experts always own steps — `k` is strictly inside `0..steps`.)
                if !self.adapters.is_empty() {
                    self.finalize_dual_report(
                        low_report.take().unwrap_or_default(),
                        high_report.take().unwrap_or_default(),
                    )?;
                }
                Ok(dit)
            },
            // use low over `k..steps`
            |dit, st| denoise_expert(dit, low_gs, k..steps, 1, st),
            // evict: flush the just-dropped expert's buffers to the OS BEFORE the next loads.
            || {
                mlx_rs::memory::clear_cache();
                Ok(())
            },
        )?;
        Ok(latents)
    }
}

/// The mutable denoise state threaded through [`staged_expert_swap`] (sc-12736, SW-6968): the
/// request-owned [`mlx_gen::driver::DriverRunState`] carrying solver history across the swap,
/// the in-place latents, and the progress sink.
pub(super) struct SwapState<'a> {
    pub(super) driver_state: mlx_gen::driver::DriverRunState,
    pub(super) latents: &'a mut Array,
    pub(super) on_progress: &'a mut dyn FnMut(Progress),
}

/// Resolve the **load-time** quantization to apply in [`Wan14b::generate`], reconciling the requested
/// `spec.quantize` against a pre-quantized snapshot's `config.json` manifest (`cfg.quantization`).
///
/// A *pre-quantized* snapshot (manifest present) ships packed weights on disk → [`WanTransformer::
/// from_weights`] builds the experts quantized directly (the `loading.py` consume path), so **no**
/// load-time re-quantization is applied (returns `None`). A *dense bf16* snapshot honors
/// `spec.quantize` (quantized in-memory after load). A bits conflict is a hard error: the on-disk
/// manifest is authoritative, so we don't silently ignore (or re-quantize at) a different width.
/// (This is a deliberately *loud* "stored wins" — a pre-quantized snapshot at a different width is a
/// hard error here, not a silent downgrade.)
pub(super) fn resolve_load_time_quant(
    id: &str,
    cfg: &WanModelConfig,
    requested: Option<Quant>,
) -> Result<Option<Quant>> {
    match (cfg.quantization, requested) {
        (Some(stored), Some(req)) if stored.bits != req.bits() => Err(Error::Msg(format!(
            "{id}: snapshot is pre-quantized {}-bit (config.json quantization block), but \
             spec.quantize requested {}-bit — the on-disk manifest is authoritative; drop the \
             precision override or convert a snapshot at the requested width",
            stored.bits,
            req.bits()
        ))),
        // Pre-quantized snapshot: `from_weights` builds it quantized; no load-time requant.
        (Some(_), _) => Ok(None),
        // Dense bf16 snapshot: quantize at load if requested.
        (None, req) => Ok(req),
    }
}

/// The z16 decode tiling for one A14B render, from the decoded output dims.
///
/// A BoundedDecode the route's own contract admitted has to be REACHED: the sealed edge/overlap
/// pair only ever comes out of [`crate::i2v_memory_strategy::decode_tiling`], never out of the auto
/// selector. The I2V arm reaches it through its `image_to_video` mode; the T2V route has no such
/// mode, so the `tile_vae_decode` knob is the second door — otherwise the T2V provider would
/// publish a BoundedDecode contract, admit the rung, and silently decode with the auto tile
/// (sc-22738). Everything else keeps the z16 selector, which is the A14B autoencoder's own cost
/// model.
pub(crate) fn a14b_decode_tiling(
    req: &GenerationRequest,
    out_width: i32,
    out_height: i32,
    out_frames: i32,
) -> Result<Option<mlx_gen::TilingConfig>> {
    let bounded_decode = req.memory.is_some_and(|memory| memory.tile_vae_decode);
    if bounded_decode
        || (req.video_mode.as_deref() == Some("image_to_video") && req.memory.is_some())
    {
        crate::i2v_memory_strategy::decode_tiling(
            req,
            out_width as u32,
            out_height as u32,
            out_frames as u32,
        )
    } else {
        auto_tiling_budgeted_z16(out_height, out_width, out_frames)
    }
}

/// Load the Wan2.2 T2V-A14B from a converted MLX snapshot directory (`convert_wan.py` output:
/// `low_noise_model.safetensors` + `high_noise_model.safetensors` + `t5_encoder.safetensors` +
/// `vae.safetensors` + `tokenizer.json` + `config.json`). LoRA adapters merge per-expert at generate
/// time (sc-2683); Q4/Q8 (sc-2682) loads via `spec.quantize` or a pre-quantized snapshot. LoKr is the
/// sibling sc-2393.
pub fn load_t2v_14b(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => return Err(Error::Msg(
            "wan2_2_t2v_14b: expected a model directory (converted MLX snapshot), not a single \
                 file"
                .into(),
        )),
    };
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(
            "wan2_2_t2v_14b: precision override is not wired (the experts run bf16 GEMMs over an \
             f32 residual stream — the parity regime)"
                .into(),
        ));
    }

    let config = WanModelConfig::from_model_dir(&root)?;
    if !config.dual_model {
        return Err(Error::Msg(format!(
            "wan2_2_t2v_14b: config.json is not a dual-expert model (dual_model=false, \
             model_type={}); expected the converted Wan2.2 A14B MoE checkpoint",
            config.model_type
        )));
    }
    let quant = resolve_load_time_quant(MODEL_ID_T2V_14B, &config, spec.quantize)?;
    // The T2V-A14B route publishes the same pre-load memory surface as its I2V sibling (`lib.rs`
    // registers `i2v_memory_strategy::t2v_14b::MEMORY_{REGISTRATION,FIXTURE,BEHAVIOR}`), so the
    // LOADED provider has to seal the same receipt. Without it the registry declares a contract
    // the generator never publishes: `memory_strategy_contract()` answers `None`,
    // `memory_strategy_safety_check` refuses every optimized rung with "has no prepared I2V memory
    // receipt", and `prepare_memory_execution` opens no handle — so a selection the video gate
    // admits dies at the consumer's scope check (sc-22738).
    let i2v_memory = if spec.resolved_route.as_deref() == Some(MODEL_ID_T2V_14B)
        && spec.prepared_file_pins().is_prepared()
    {
        Some(crate::i2v_memory_strategy::prepare(spec, MODEL_ID_T2V_14B).map_err(Error::from)?)
    } else {
        None
    };
    Ok(Box::new(Wan14b {
        load_binding: Some(mlx_gen::gen_core::RenderLoadBinding::from_video_spec(spec)),
        descriptor: descriptor_t2v_14b(),
        config,
        root,
        adapters: spec.adapters.clone(),
        quant,
        offload_policy: spec.offload_policy,
        i2v_memory,
        adapter_reports: Default::default(),
    }))
}

/// Load the Wan2.2 I2V-A14B from a converted MLX snapshot directory (same layout as the T2V-A14B:
/// `low_noise_model` + `high_noise_model` + `t5_encoder` + `vae` (with encoder) + `tokenizer.json` +
/// `config.json`). Requires `model_type == "i2v"` (in_dim 36) and a dual-expert checkpoint. LoRA
/// adapters merge per-expert at generate time (sc-2683); Q4/Q8 (sc-2682) loads via `spec.quantize`
/// or a pre-quantized snapshot. LoKr is the sibling sc-2393.
pub fn load_i2v_14b(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => return Err(Error::Msg(
            "wan2_2_i2v_14b: expected a model directory (converted MLX snapshot), not a single \
                 file"
                .into(),
        )),
    };
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(
            "wan2_2_i2v_14b: precision override is not wired (the experts run bf16 GEMMs over an \
             f32 residual stream — the parity regime)"
                .into(),
        ));
    }

    let config = WanModelConfig::from_model_dir(&root)?;
    if !config.is_i2v_concat() {
        return Err(Error::Msg(format!(
            "wan2_2_i2v_14b: config.json is not a channel-concat I2V model (model_type={}, \
             in_dim={}); expected the converted Wan2.2 I2V-A14B checkpoint (model_type=i2v, \
             in_dim=36)",
            config.model_type, config.in_dim
        )));
    }
    if !config.dual_model {
        return Err(Error::Msg(
            "wan2_2_i2v_14b: config.json is not a dual-expert model (dual_model=false); expected \
             the converted Wan2.2 I2V-A14B MoE checkpoint"
                .into(),
        ));
    }
    let quant = resolve_load_time_quant(MODEL_ID_I2V_14B, &config, spec.quantize)?;
    let i2v_memory = if spec.resolved_route.as_deref() == Some(MODEL_ID_I2V_14B)
        && spec.prepared_file_pins().is_prepared()
    {
        Some(crate::i2v_memory_strategy::prepare(spec, MODEL_ID_I2V_14B).map_err(Error::from)?)
    } else {
        None
    };
    Ok(Box::new(Wan14b {
        load_binding: Some(mlx_gen::gen_core::RenderLoadBinding::from_video_spec(spec)),
        descriptor: descriptor_i2v_14b(),
        config,
        root,
        adapters: spec.adapters.clone(),
        quant,
        offload_policy: spec.offload_policy,
        i2v_memory,
        adapter_reports: Default::default(),
    }))
}

#[cfg(test)]
mod a14b_cancel_tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::{Arc, Mutex};

    fn dummy_wan14b(root: PathBuf) -> Wan14b {
        Wan14b {
            load_binding: None,
            descriptor: descriptor_t2v_14b(),
            config: WanModelConfig::wan22_t2v_14b(),
            root,
            adapters: Vec::new(),
            quant: None,
            offload_policy: OffloadPolicy::Resident,
            i2v_memory: None,
            adapter_reports: Default::default(),
        }
    }

    fn write_tiny_safetensors(path: &std::path::Path) {
        let w = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        Array::save_safetensors(
            vec![
                ("patch_embedding_proj.weight", &w),
                ("head.head.weight", &w),
                ("blocks.0.self_attn.q.weight", &w),
            ],
            None,
            path,
        )
        .unwrap();
    }

    #[test]
    fn resident_and_staged_expert_builders_cancel_mid_load_and_run_cleanup() {
        let dir = tempfile::tempdir().unwrap();
        let low_path = dir.path().join("low_noise_model.safetensors");
        let high_path = dir.path().join("high_noise_model.safetensors");
        write_tiny_safetensors(&low_path);
        // Both experts pass header-only preflight before either payload opens; `high_path` carries
        // only the 3 tiny keys so if cancellation between `low_w` and `high_w` were ignored,
        // `WanTransformer::from_weights` would fail with MissingTensor instead of `Error::Canceled`.
        write_tiny_safetensors(&high_path);
        let model = dummy_wan14b(dir.path().to_path_buf());

        // 1. Pre-cancelled resident build aborts before touching disk and runs cleanup.
        let pre_cancel = CancelFlag::new();
        pre_cancel.cancel();
        let cleaned = Cell::new(0usize);
        let err = model
            .build_resident_experts_cancelable_with_cleanup(&pre_cancel, || {
                cleaned.set(cleaned.get() + 1);
            })
            .err()
            .expect("pre-cancelled resident build must abort");
        assert!(matches!(err, Error::Canceled), "got {err}");
        assert_eq!(cleaned.get(), 1, "SlotSwapGuard cleanup must run on cancel");

        // 2. Mid-load cancel after `low_noise_model.safetensors` loads stops BEFORE opening missing
        //    `high_noise_model.safetensors`, runs cleanup, and clears LoadActivity.
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        let mid_cancel = CancelFlag::new();
        let trigger = mid_cancel.clone();
        let _observer = mlx_gen::gen_core::LoadActivityObserver::new(move |ev| {
            if ev.as_ref().is_some_and(|a| {
                a.phase == mlx_gen::gen_core::LoadActivityPhase::Loading && a.bytes_read > 0
            }) {
                trigger.cancel();
            }
            sink.lock().unwrap().push(ev);
        });
        let cleaned_mid = Cell::new(0usize);
        let err_mid = model
            .build_resident_experts_cancelable_with_cleanup(&mid_cancel, || {
                cleaned_mid.set(cleaned_mid.get() + 1);
            })
            .err()
            .expect("mid-load cancel between low and high experts must abort");
        assert!(
            matches!(err_mid, Error::Canceled),
            "expected Canceled before opening missing high expert, got {err_mid}"
        );
        assert_eq!(cleaned_mid.get(), 1, "cleanup must run on mid-load cancel");
        assert_eq!(events.lock().unwrap().last(), Some(&None));

        // 3. Staged expert builder cancels after file read (before WanTransformer::from_weights
        //    which would fail with MissingTensor on the tiny file) and runs cleanup.
        events.lock().unwrap().clear();
        let staged_cancel = CancelFlag::new();
        let staged_trigger = staged_cancel.clone();
        drop(_observer);
        let sink2 = events.clone();
        let _observer2 = mlx_gen::gen_core::LoadActivityObserver::new(move |ev| {
            if ev.as_ref().is_some_and(|a| {
                a.phase == mlx_gen::gen_core::LoadActivityPhase::Loading && a.bytes_read > 0
            }) {
                staged_trigger.cancel();
            }
            sink2.lock().unwrap().push(ev);
        });
        let cleaned_staged = Cell::new(0usize);
        let err_staged = model
            .build_expert_staged_cancelable_with_cleanup(MoeExpert::Low, &staged_cancel, || {
                cleaned_staged.set(cleaned_staged.get() + 1);
            })
            .err()
            .expect("mid-load cancel in build_expert_staged_cancelable must abort");
        assert!(
            matches!(err_staged, Error::Canceled),
            "expected Canceled before WanTransformer::from_weights, got {err_staged}"
        );
        assert_eq!(
            cleaned_staged.get(),
            1,
            "SlotSwapGuard cleanup must run on staged cancel"
        );
        assert_eq!(events.lock().unwrap().last(), Some(&None));
    }

    #[test]
    fn denoise_moe_swapped_honors_cancel_flag_before_loading_experts() {
        let dir = tempfile::tempdir().unwrap();
        let model = dummy_wan14b(dir.path().to_path_buf());
        let cancel = CancelFlag::new();
        cancel.cancel();
        let ctx = Array::from_slice(&[0.0f32; 4], &[1, 4]);
        let init = Array::from_slice(&[0.0f32; 16], &[1, 1, 4, 4]);
        let mut on_progress = |_p: Progress| {};
        let err = model
            .denoise_moe_swapped(
                &ctx,
                &ctx,
                3.0,
                4.0,
                SolverKind::Euler,
                1000,
                4,
                5.0,
                875.0,
                &init,
                None,
                mlx_gen::attention::AttentionBudget::UNBOUNDED,
                None,
                &cancel,
                &mut on_progress,
                None,
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::Canceled),
            "expected Canceled from denoise_moe_swapped, got {err}"
        );
    }

    /// Tier 0 refusal-before-payload test (`SW-6993`, `WGT-1`, `WGT-5`): MLX Wan A14B expert load
    /// paths compile the declarative `WeightPlan` purely from headers before calling
    /// `Weights::from_file_cancelable`, refusing missing keys and dialect mismatches with zero
    /// payload reads while still honoring `CancelFlag` and `SlotSwapGuard` cleanup.
    #[test]
    fn expert_preflight_refuses_missing_keys_and_dialect_mismatch_before_payload_while_honoring_cancel(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let low_path = dir.path().join("low_noise_model.safetensors");
        let w = Array::zeros::<f32>(&[64, 64]).unwrap(); // 16 KiB payload
        Array::save_safetensors(vec![("unrelated.weight", &w)], None, &low_path).unwrap();
        let model = dummy_wan14b(dir.path().to_path_buf());

        let saw_loading = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let max_bytes_read = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let observed_loading = saw_loading.clone();
        let observed_bytes = max_bytes_read.clone();
        let _observer = mlx_gen::gen_core::LoadActivityObserver::new(move |ev| {
            if let Some(activity) = ev {
                if activity.phase == mlx_gen::gen_core::LoadActivityPhase::Loading {
                    observed_loading.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                observed_bytes.fetch_max(activity.bytes_read, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let cleaned = Cell::new(0usize);
        let cancel = CancelFlag::new();
        let err = model
            .build_expert_staged_cancelable_with_cleanup(MoeExpert::Low, &cancel, || {
                cleaned.set(cleaned.get() + 1);
            })
            .err()
            .expect("missing required keys must fail closed at header preflight");
        assert!(
            err.to_string().contains("patch_embedding_proj.weight"),
            "expected missing key refusal, got {err}"
        );
        assert!(
            !saw_loading.load(std::sync::atomic::Ordering::SeqCst),
            "preflight refusal must happen before entering LoadActivityPhase::Loading"
        );
        assert!(
            max_bytes_read.load(std::sync::atomic::Ordering::SeqCst) < 1024,
            "preflight refusal must only read the safetensors header, not the 16 KiB tensor payload"
        );
        assert_eq!(
            cleaned.get(),
            1,
            "SlotSwapGuard cleanup must run on preflight refusal"
        );

        // Dialect mismatch (.gguf) refuses before payload read.
        let wrong_dialect = dir.path().join("wrong.gguf");
        std::fs::write(&wrong_dialect, b"GGUF\x03\x00\x00\x00").unwrap();
        let mut hooks = mlx_gen::gen_core::weight_plan::RecordingLifecycleHooks::new();
        let err_dialect = crate::weight_plan::compile_component_weight_plan(
            &crate::weight_plan::wan_a14b_expert_preflight_plan("low_noise_model", 40),
            "low_noise_model",
            &mlx_gen::WeightsSource::File(wrong_dialect),
            None,
            None,
            &cancel,
            &mut hooks,
        )
        .unwrap_err();
        assert!(
            err_dialect.to_string().contains("dialect") || err_dialect.to_string().contains("gguf"),
            "expected dialect refusal, got {err_dialect}"
        );

        // Pre-set CancelFlag still returns Error::Canceled before header inspection.
        let cancelled = CancelFlag::new();
        cancelled.cancel();
        let cleaned_cancel = Cell::new(0usize);
        let err_cancel = model
            .build_expert_staged_cancelable_with_cleanup(MoeExpert::Low, &cancelled, || {
                cleaned_cancel.set(cleaned_cancel.get() + 1);
            })
            .err()
            .expect("cancelled expert load must abort");
        assert!(matches!(err_cancel, Error::Canceled), "got {err_cancel}");
        assert_eq!(cleaned_cancel.get(), 1);
    }

    #[test]
    fn resident_experts_preflight_both_low_and_high_before_opening_low_payload() {
        let dir = tempfile::tempdir().unwrap();
        let low_path = dir.path().join("low_noise_model.safetensors");
        let high_path = dir.path().join("high_noise_model.safetensors");
        let w = Array::zeros::<f32>(&[64, 64]).unwrap(); // 16 KiB payload
        Array::save_safetensors(
            vec![
                ("patch_embedding_proj.weight", &w),
                ("head.head.weight", &w),
                ("blocks.0.attn1.to_q.weight", &w),
            ],
            None,
            &low_path,
        )
        .unwrap();
        // High-noise expert is missing required keys; must fail before `low_w` payload is opened.
        Array::save_safetensors(vec![("unrelated.weight", &w)], None, &high_path).unwrap();

        let model = dummy_wan14b(dir.path().to_path_buf());
        let saw_loading = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let max_bytes_read = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let observed_loading = saw_loading.clone();
        let observed_bytes = max_bytes_read.clone();
        let _observer = mlx_gen::gen_core::LoadActivityObserver::new(move |ev| {
            if let Some(activity) = ev {
                if activity.phase == mlx_gen::gen_core::LoadActivityPhase::Loading {
                    observed_loading.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                observed_bytes.fetch_max(activity.bytes_read, std::sync::atomic::Ordering::SeqCst);
            }
        });

        let cleaned = Cell::new(0usize);
        let cancel = CancelFlag::new();
        let err = model
            .build_resident_experts_cancelable_with_cleanup(&cancel, || {
                cleaned.set(cleaned.get() + 1);
            })
            .err()
            .expect("broken high_noise_model must fail closed before low_w payload opens");
        assert!(
            err.to_string().contains("patch_embedding_proj.weight"),
            "expected missing key refusal on high_noise_model, got {err}"
        );
        assert!(
            !saw_loading.load(std::sync::atomic::Ordering::SeqCst),
            "high_noise_model preflight refusal must occur before Loading low_noise_model payload"
        );
        assert!(
            max_bytes_read.load(std::sync::atomic::Ordering::SeqCst) < 1024,
            "low_noise_model payload must not be read before both experts pass preflight"
        );
        assert_eq!(cleaned.get(), 1);
    }
}
