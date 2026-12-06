//! Krea 2 **pose-ControlNet control-branch trainer** — the callable library form (sc-8462, epic
//! 8459).
//!
//! The S0 spike ([`crate::control`]) proved the recipe; this module lifts the spike CLI's training
//! loop into a reusable [`ControlTrainer`] so a caller other than the example binary — the SceneWorks
//! ControlNet Training Studio worker driver (epic 10159 B2 / sc-10163) — can drive a run and stream
//! its progress. The numerics are unchanged: every step still routes through
//! [`crate::control::control_loss_grads`] and [`crate::control::probe_forward`], so a run built here is bit-for-bit the run the
//! `krea-control-train` example produced (which now wraps this).
//!
//! **Seam.** The trainer owns the *optimization* concern only — the two optimizer groups (the run-3
//! magnitude-control fix: branch bodies at the full lr, zero-init projections at a reduced lr with
//! decoupled weight decay), gradient accumulation, clipping, LR warmup, checkpointing, and live
//! residual/main-RMS telemetry. It consumes already-encoded [`ControlSample`]s (VAE latent + control
//! latent + caption embedding, CPU-resident) — the heavy VAE/TE *encode* stays a data-prep concern
//! (the example's cache builder; the studio's ingest stage) so this stays gen-core-neutral and the
//! MLX training lane (epic 10159 B5) is a bounded add, not a rewrite.
//!
//! The frozen base ([`Krea2Transformer`]) and the trainable [`ControlBranch`] are built by the caller and
//! moved in — branch construction (block count, inject offset, dtype, residual clamp) lives on
//! [`ControlBranch`], not here.

use std::path::{Path, PathBuf};
use std::time::Instant;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::train::ResolutionBucket;
use candle_gen::gen_core::BucketSchedule;
use candle_gen::train::flow_match::{
    self, item_major_schedule, sample_noise, sample_unit_timestep,
};
use candle_gen::train::optim::{accumulate_grads, clip_grad_norm, scale_grads, TrainOptimizer};
use candle_gen::{CandleError, Result};

use crate::control::{
    control_loss_grads_conditioning, probe_forward_conditioning, ControlBranch, ControlConditioning,
};
use crate::transformer::{Krea2Transformer, PreparedCaption, PreparedControlConditioning};

/// One pre-encoded training example, CPU-resident: the VAE-encoded target latent `x0`, the
/// VAE-encoded pose-skeleton control latent `ctrl`, and the caption embedding stack `cap` (the
/// unbatched `(L, layers, hidden)` the loss consumes). A GPU-resident cache scales with dataset size
/// — at 5k items it filled the card and WDDM-paged the run (~400 s/step); the trainer copies each
/// sample to the device for its micro-step only.
///
/// On-disk form (`ControlSample::{load, save}`): a flat `.safetensors` keyed `x0` / `ctrl` / `cap`.
/// This is the exact format the spike's encode cache wrote and the studio ingest stage should emit.
#[derive(Clone)]
pub struct ControlSample {
    /// Target-image VAE latent, f32 (the flow-match mix runs in f32).
    pub x0: Tensor,
    /// Pose-skeleton VAE control latent, f32.
    pub ctrl: Tensor,
    /// Caption embedding stack `(L, layers, hidden)`; typically bf16 (the DiT casts to bf16 at
    /// forward anyway — identical values, half the RAM).
    pub cap: Tensor,
}

impl ControlSample {
    /// Read a cached sample (`x0` / `ctrl` / `cap` keys) onto the CPU.
    pub fn load(path: &Path) -> Result<Self> {
        let cpu = Device::Cpu;
        let m = candle_gen::candle_core::safetensors::load(path, &cpu)?;
        let get = |k: &str| -> Result<Tensor> {
            m.get(k).cloned().ok_or_else(|| {
                CandleError::Msg(format!("control sample {} missing key {k}", path.display()))
            })
        };
        Ok(Self {
            x0: get("x0")?,
            ctrl: get("ctrl")?,
            cap: get("cap")?,
        })
    }

    /// Persist this sample to `path` in the `x0` / `ctrl` / `cap` `.safetensors` form.
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut m = std::collections::HashMap::new();
        m.insert("x0".to_string(), self.x0.clone());
        m.insert("ctrl".to_string(), self.ctrl.clone());
        m.insert("cap".to_string(), self.cap.clone());
        candle_gen::candle_core::safetensors::save(&m, path)?;
        Ok(())
    }
}

/// Optimization hyperparameters for a [`ControlTrainer`] run. Branch *architecture* (block count,
/// inject offset, dtype, residual clamp) is set on the [`ControlBranch`] the caller builds, not here.
#[derive(Clone, Debug)]
pub struct ControlTrainConfig {
    /// Base learning rate for the branch-block bodies (AdamW, no decay).
    pub lr: f32,
    /// lr multiplier for the zero-init injection-projection group (run-3 fix; default 0.1).
    pub proj_lr_mult: f32,
    /// Decoupled weight decay for the injection-projection group (run-3 fix; default 0.05).
    pub proj_weight_decay: f32,
    /// Micro-steps per optimizer update — gradient accumulation, memory-flat in batch size.
    pub batch: u32,
    /// Optimizer updates this run performs (added to the trainer's current step on `run`).
    pub max_steps: u32,
    /// Linear LR warmup from 0 over the first N updates (0 = off).
    pub warmup_steps: u32,
    /// Timestep sampler for the rectified-flow σ (`sigmoid|uniform|linear|weighted`).
    pub timestep_type: String,
    /// Seed for the deterministic per-micro-step σ / noise draws.
    pub seed: u64,
    /// Gradient-checkpointed backward (default on — the dense backward OOMs ≥ 512² on a 96 GB card).
    pub grad_checkpoint: bool,
    /// MAE (L1) velocity loss instead of MSE (default false = MSE).
    pub mae: bool,
    /// Activation/compute dtype for the loss forward (bf16 on CUDA; f32 for CPU tests).
    pub compute_dtype: DType,
    /// Write a checkpoint every N updates (0 = only at the end of `run`).
    pub save_every: u32,
    /// Bucketed square edge the samples were encoded at (the largest bucket edge when
    /// [`ControlTrainer::with_resolution_buckets`] is used) — recorded in the checkpoint meta sidecar.
    pub resolution: u32,
    /// Control type this branch is trained for (`"pose"`/`"canny"`/`"depth"`/…). Recorded in the
    /// checkpoint/overlay meta `kind` (`"{control_type}_control_branch"`) so registration describes it
    /// correctly rather than a hardcoded label. `None` ⇒ `"pose"` (the first control type).
    pub control_type: Option<String>,
    /// Base-DiT block residency mode (`Auto`, `Resident`, or `Streamed1Block`, `SW-7433`).
    pub block_residency: candle_gen::gen_core::TrainerBlockResidency,
    /// Whether minimum-memory optimized composition is requested (`SW-7433`).
    pub optimized_composition: bool,
    /// Optional explicit device memory limit in bytes (`SW-7433`).
    pub memory_limit_bytes: Option<u64>,
}

impl Default for ControlTrainConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            proj_lr_mult: 0.1,
            proj_weight_decay: 0.05,
            batch: 1,
            max_steps: 200,
            warmup_steps: 0,
            timestep_type: "uniform".into(),
            seed: 42,
            grad_checkpoint: true,
            mae: false,
            compute_dtype: DType::BF16,
            save_every: 100,
            resolution: 512,
            control_type: None,
            block_residency: candle_gen::gen_core::TrainerBlockResidency::Auto,
            optimized_composition: false,
            memory_limit_bytes: None,
        }
    }
}

/// Per-update training telemetry — the seam a driver streams into a job's progress feed.
#[derive(Clone, Debug)]
pub struct StepReport {
    /// 1-indexed optimizer update just completed.
    pub step: u32,
    /// Mean velocity loss over the batch's micro-steps.
    pub loss: f32,
    /// Pre-clip global gradient L2 norm.
    pub grad_norm: f64,
    /// Effective learning rate this update (after warmup).
    pub lr: f32,
    /// Wall-clock seconds for the update.
    pub secs: f32,
}

/// Events emitted over a [`ControlTrainer::run`], in occurrence order. A driver forwards these to the
/// job queue for live progress, loss curves, and resumability; the example CLI renders them to stdout
/// + a JSONL log.
#[derive(Clone, Debug)]
pub enum TrainEvent {
    /// An optimizer update completed.
    Step(StepReport),
    /// Fixed-probe residual/main-RMS telemetry (the run-3 early-warning): per injection point, the
    /// ratio `‖residual‖ / ‖main image tokens‖` pre- and post-clamp. A healthy run plateaus well
    /// under the clamp; a value pinned at the clamp ceiling is the stream-overwrite degeneracy.
    Telemetry {
        step: u32,
        pre: Vec<f64>,
        post: Vec<f64>,
    },
    /// A checkpoint (`control_step{step}.safetensors` + `.json` meta sidecar) was written.
    Checkpoint { step: u32, path: PathBuf },
}

/// Error-message prefix for the trainer's typed errors.
const LABEL: &str = "control trainer";

/// Interval (in updates) between fixed-probe telemetry emissions during `run`.
const TELEMETRY_EVERY: u32 = 50;

/// Accepted `timestep_type` values (mirrors `sample_unit_timestep`'s recognized set — anything else
/// it silently treats as sigmoid, so the trainer rejects unknown values instead).
const TIMESTEP_TYPES: [&str; 4] = ["sigmoid", "uniform", "linear", "weighted"];

enum SampleConditioning {
    Raw(Tensor),
    Prepared(PreparedCaption),
}

struct TrainingSample {
    x0: Tensor,
    control: Tensor,
    conditioning: SampleConditioning,
}

impl TrainingSample {
    fn prepare_control(
        &self,
        dit: &Krea2Transformer,
        device: &Device,
    ) -> Result<Option<PreparedControlConditioning>> {
        match &self.conditioning {
            SampleConditioning::Prepared(caption) if !self.control.track_op() => {
                let control = self.control.to_device(device)?;
                Ok(Some(dit.prepare_control_from_caption(caption, &control)?))
            }
            _ => Ok(None),
        }
    }

    fn with_conditioning<T>(
        &self,
        dit: &Krea2Transformer,
        device: &Device,
        active: Option<&PreparedControlConditioning>,
        f: impl FnOnce(ControlConditioning<'_>) -> Result<T>,
    ) -> Result<T> {
        if let Some(active) = active {
            return f(ControlConditioning::Prepared(active));
        }
        if let Some(prepared) = self.prepare_control(dit, device)? {
            return f(ControlConditioning::Prepared(&prepared));
        }
        match &self.conditioning {
            SampleConditioning::Raw(caption) => {
                let control = self.control.to_device(device)?;
                let context = caption.to_device(device)?.unsqueeze(0)?;
                f(ControlConditioning::Raw {
                    context: &context,
                    control: &control,
                })
            }
            _ => Err(CandleError::Msg(
                "krea control: tracked control requires live conditioning".into(),
            )),
        }
    }
}

/// Drives control-branch training over a fixed set of pre-encoded [`ControlSample`]s against a frozen
/// [`Krea2Transformer`] base. Construct with [`ControlTrainer::new`], then either [`run`](Self::run) to
/// completion (streaming [`TrainEvent`]s) or single-step with [`step`](Self::step).
pub struct ControlTrainer {
    dit: Krea2Transformer,
    branch: ControlBranch,
    samples: Vec<TrainingSample>,
    // One active item/bucket bounds expanded control-token residency independently
    // of dataset size; successive updates on that item reuse its frozen projection.
    active_conditioning: Option<(usize, PreparedControlConditioning)>,
    preparation_builds: u64,
    preparation_hits: u64,
    cfg: ControlTrainConfig,
    device: Device,
    /// All trainable branch vars (for accumulate/scale/clip over the combined gradient store).
    vars: Vec<candle_gen::candle_core::Var>,
    /// Branch-block bodies at the full lr, no decay.
    opt_body: TrainOptimizer,
    /// Zero-init injection projections at the reduced lr + decoupled weight decay.
    opt_proj: TrainOptimizer,
    /// Updates completed so far (nonzero when resumed from a checkpoint).
    step: u32,
    out_dir: PathBuf,
    /// Which sample each micro-step trains on (sc-2127): the plain `micro % samples.len()`
    /// round-robin by default; a seeded per-epoch `(item, bucket)` shuffle over an item-major
    /// sample list after [`with_resolution_buckets`](Self::with_resolution_buckets).
    schedule: BucketSchedule,
}

impl ControlTrainer {
    /// Wire a trainer over the caller-built frozen `dit` and trainable `branch` (with its clamp /
    /// inject-offset / dtype already set), the pre-encoded `samples`, and `cfg`. `start_step` is the
    /// resume point (0 for a fresh branch, the checkpoint's step when resuming). Checkpoints land in
    /// `out_dir`.
    pub fn new(
        mut dit: Krea2Transformer,
        branch: ControlBranch,
        samples: Vec<ControlSample>,
        cfg: ControlTrainConfig,
        out_dir: PathBuf,
        start_step: u32,
        device: Device,
    ) -> Result<Self> {
        if samples.is_empty() {
            return Err(CandleError::Msg("control trainer: no samples".into()));
        }
        if cfg.batch == 0 {
            return Err(CandleError::Msg(
                "control trainer: batch must be >= 1".into(),
            ));
        }
        // Reject an unsupported timestep sampler up front rather than let `sample_unit_timestep`
        // silently route it to its sigmoid fallback (repo policy: typed reject, never silent
        // fallback — the operator would otherwise train on a schedule they did not ask for).
        if !TIMESTEP_TYPES.contains(&cfg.timestep_type.as_str()) {
            return Err(CandleError::Msg(format!(
                "control trainer: unsupported timestep_type {:?} (expected one of {:?})",
                cfg.timestep_type, TIMESTEP_TYPES
            )));
        }
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| CandleError::Msg(format!("create out dir {}: {e}", out_dir.display())))?;
        // The base is owned by this job; only the branch's independent Vars are trained.
        // Prepare the frozen base once, and retain dataset conditioning on CPU to keep
        // VRAM independent of dataset size. Raw caption stacks are consumed/released;
        // control latents remain compact until the active item's embedding is needed.
        dit.prepare_training_projections()?;
        let prepare_start = Instant::now();
        let mut captions = std::collections::HashMap::new();
        let samples: Vec<_> = samples
            .into_iter()
            .map(|sample| -> Result<TrainingSample> {
                let id = sample.cap.id();
                if let std::collections::hash_map::Entry::Vacant(slot) = captions.entry(id) {
                    let context = sample.cap.to_device(&device)?.unsqueeze(0)?;
                    slot.insert(
                        dit.prepare_caption(&context)?
                            .map(|caption| caption.to_storage_device(&Device::Cpu))
                            .transpose()?,
                    );
                }
                let conditioning = match &captions[&id] {
                    Some(prepared) if !sample.ctrl.track_op() => {
                        SampleConditioning::Prepared(prepared.clone())
                    }
                    _ => SampleConditioning::Raw(sample.cap),
                };
                Ok(TrainingSample {
                    x0: sample.x0,
                    control: sample.ctrl,
                    conditioning,
                })
            })
            .collect::<Result<_>>()?;
        let caption_bytes: usize = captions
            .values()
            .flatten()
            .map(PreparedCaption::resident_bytes)
            .sum();
        eprintln!("krea control training: prepared {} unique captions, {caption_bytes} CPU bytes in {:?}; one active control item bounds device residency", captions.len(), prepare_start.elapsed());
        let vars = branch.vars();
        let branch_bytes: u64 = vars
            .iter()
            .map(|v| candle_gen::train::block_swap::tensor_bytes(v.as_tensor()))
            .sum();
        let mut residency_cfg = candle_gen::gen_core::TrainingConfig {
            gradient_checkpointing: cfg.grad_checkpoint,
            block_residency: cfg.block_residency,
            memory_limit_bytes: cfg.memory_limit_bytes,
            ..Default::default()
        };
        if cfg.optimized_composition {
            residency_cfg.model_options.insert(
                "optimized_composition".into(),
                serde_json::Value::Bool(true),
            );
        }
        let hw_budget = flow_match::device_training_budget_bytes(&device, LABEL);
        let effective_budget = cfg
            .memory_limit_bytes
            .map_or(hw_budget, |limit| hw_budget.min(limit));
        let plan =
            dit.plan_block_residency(&residency_cfg, branch_bytes, Some(effective_budget))?;
        if cfg.grad_checkpoint && plan.is_streamed() {
            let offloaded = dit.offload_blocks_for_training(&device)?;
            eprintln!(
                "krea control training: 1-block-window streaming enabled ({offloaded} base blocks on host; peak weights {} MiB vs resident {} MiB)",
                plan.peak_device_weight_bytes / (1024 * 1024),
                plan.resident_estimated_device_bytes / (1024 * 1024),
            );
        }
        // Two optimizer groups (run-3 fix): the branch-block bodies at the full lr with no decay, and
        // the injection projections at a reduced lr WITH decoupled weight decay — magnitude control on
        // the injection gain must be structural (AdamW's normalized steps otherwise regrow a zero-init
        // projection to unit gain regardless of lr). Both step from the same clipped GradStore; each
        // optimizer only updates its own vars.
        let opt_body = TrainOptimizer::from_config("adamw", branch.body_vars(), cfg.lr, 0.0)?;
        let opt_proj = TrainOptimizer::from_config(
            "adamw",
            branch.proj_vars(),
            cfg.lr * cfg.proj_lr_mult,
            cfg.proj_weight_decay,
        )?;
        let schedule = item_major_schedule(LABEL, samples.len(), &[], cfg.seed)?;
        Ok(Self {
            dit,
            branch,
            samples,
            active_conditioning: None,
            preparation_builds: 0,
            preparation_hits: 0,
            cfg,
            device,
            vars,
            opt_body,
            opt_proj,
            step: start_step,
            out_dir,
            schedule,
        })
    }

    /// Walk the samples as an **item-major** multi-resolution set (sc-2127): `samples[item *
    /// buckets.len() + bucket]` is the item encoded at `buckets[bucket]`, and each epoch visits
    /// every item at each bucket `repeats` times in a shuffle seeded from `cfg.seed`. A single
    /// bucket keeps the default round-robin. Errors when the sample count is not a whole number of
    /// items over `buckets`.
    pub fn with_resolution_buckets(mut self, buckets: &[ResolutionBucket]) -> Result<Self> {
        self.schedule = item_major_schedule(LABEL, self.samples.len(), buckets, self.cfg.seed)?;
        Ok(self)
    }

    /// The sample index micro-step `micro` (0-based, counted across updates) trains on.
    fn sample_index(&self, micro: u32) -> usize {
        self.schedule.cache_index(micro as usize)
    }

    /// Updates completed so far.
    pub fn current_step(&self) -> u32 {
        self.step
    }

    /// Frozen control-item builds and reuse hits, for the run's throughput evidence.
    pub fn preparation_stats(&self) -> (u64, u64) {
        (self.preparation_builds, self.preparation_hits)
    }

    /// Run one optimizer update: `batch` accumulated micro-steps, averaged + clipped gradients, warmup
    /// LR, both optimizer groups stepped. Advances the internal step counter and returns its
    /// [`StepReport`]. A caller stepping manually should inspect [`StepReport::loss`] for a non-finite
    /// value (divergence) — [`run`](Self::run) does this and aborts; a bare `step` loop must too.
    pub fn step(&mut self) -> Result<StepReport> {
        candle_gen::train::profile::cohort_begin_step(&self.device)?;
        let t0 = Instant::now();
        let mut acc = None;
        let mut loss_sum = 0f32;
        for j in 0..self.cfg.batch {
            let micro = self.step * self.cfg.batch + j;
            // The cache is CPU-resident (dataset-size-independent VRAM); copy this sample's tensors to
            // the device for the micro-step only — they drop at the end of the iteration.
            let index = self.sample_index(micro);
            if self.active_conditioning.as_ref().map(|(key, _)| *key) != Some(index) {
                self.active_conditioning = None;
                if let Some(prepared) =
                    self.samples[index].prepare_control(&self.dit, &self.device)?
                {
                    self.active_conditioning = Some((index, prepared));
                    self.preparation_builds += 1;
                }
            } else {
                self.preparation_hits += 1;
                candle_gen::train::profile::cohort_reuse(
                    "krea-control:active-item-conditioning-hit",
                );
            }
            let s = &self.samples[index];
            let x0 = s.x0.to_device(&self.device)?;
            let sigma = sample_unit_timestep(
                &self.cfg.timestep_type,
                "none",
                flow_match::timestep_seed(self.cfg.seed, micro),
            );
            let noise = sample_noise(
                x0.dims(),
                flow_match::noise_seed(self.cfg.seed, micro),
                &self.device,
            )?;
            let (loss, grads) = s.with_conditioning(
                &self.dit,
                &self.device,
                self.active_conditioning.as_ref().map(|(_, value)| value),
                |conditioning| {
                    control_loss_grads_conditioning(
                        &self.dit,
                        &self.branch,
                        &x0,
                        conditioning,
                        sigma,
                        &noise,
                        self.cfg.mae,
                        self.cfg.compute_dtype,
                        self.cfg.grad_checkpoint,
                    )
                },
            )?;
            loss_sum += loss;
            accumulate_grads(&mut acc, grads, &self.vars)?;
        }
        let mut grads = acc.expect("batch >= 1");
        // Average the accumulated micro-step gradients; skip at batch == 1 (the common config) — the
        // ×1.0 pass would still reallocate every one of the ~3B-param branch gradient tensors.
        if self.cfg.batch > 1 {
            scale_grads(&mut grads, &self.vars, 1.0 / self.cfg.batch as f64)?;
        }
        let grad_norm = clip_grad_norm(&mut grads, &self.vars, 1.0)?;
        // Linear LR warmup from 0 over the first `warmup_steps` updates.
        let warm = if self.cfg.warmup_steps > 0 {
            ((self.step + 1) as f32 / self.cfg.warmup_steps as f32).min(1.0)
        } else {
            1.0
        };
        self.opt_body.set_lr_scaled(warm);
        self.opt_proj.set_lr_scaled(warm);
        candle_gen::train::profile::cohort_before_update(&grads, &self.vars)?;
        self.opt_body.step(&grads)?;
        self.opt_proj.step(&grads)?;
        candle_gen::train::profile::cohort_after_update();
        candle_gen::train::profile::cohort_end_step(
            &self.device,
            loss_sum / self.cfg.batch as f32,
            &self.vars,
            "krea-control:body-and-projection",
        )?;

        self.step += 1;
        Ok(StepReport {
            step: self.step,
            loss: loss_sum / self.cfg.batch as f32,
            grad_norm,
            lr: self.cfg.lr * warm,
            secs: t0.elapsed().as_secs_f32(),
        })
    }

    /// Fixed-probe residual/main-RMS telemetry (the run-3 early-warning): sample 0 at σ = 0.5 with a
    /// fixed noise draw, so the trajectory is comparable across steps. Graph-free (detached weight
    /// reads). Returns per-injection `(pre-clamp, post-clamp)` `‖res‖/‖main‖` ratios.
    pub fn probe(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let s = &self.samples[0];
        let x0 = s.x0.to_device(&self.device)?;
        let sigma = 0.5f32;
        let noise = sample_noise(
            x0.dims(),
            flow_match::noise_seed(self.cfg.seed, u32::MAX),
            &self.device,
        )?;
        let (x_t, _) = flow_match::build_batch(&x0, &noise, sigma as f64)?;
        let t = Tensor::from_vec(vec![sigma], (1,), &self.device)?;
        let (rep, _, _) = s.with_conditioning(
            &self.dit,
            &self.device,
            self.active_conditioning
                .as_ref()
                .filter(|(index, _)| *index == 0)
                .map(|(_, value)| value),
            |conditioning| {
                probe_forward_conditioning(&self.dit, &self.branch, &x_t, &t, conditioning, 1.0)
            },
        )?;
        let ratio = |num: f64, den: f64| (num / (den + 1e-9) * 1e4).round() / 1e4;
        let pre = rep.iter().map(|(p, _, m)| ratio(*p, *m)).collect();
        let post = rep.iter().map(|(_, q, m)| ratio(*q, *m)).collect();
        Ok((pre, post))
    }

    /// Overlay meta sidecar contents: the branch's block count + encode resolution, the base model,
    /// and the `kind` derived from `cfg.control_type` (`"{control_type}_control_branch"`, default
    /// `"pose"`). `step` is included for intermediate checkpoints, omitted for a final overlay.
    fn overlay_meta(&self, step: Option<u32>, base_model: &str) -> serde_json::Value {
        let kind = format!(
            "{}_control_branch",
            self.cfg.control_type.as_deref().unwrap_or("pose")
        );
        let mut meta = serde_json::json!({
            "n_blocks": self.branch.num_blocks(),
            "baseModel": base_model,
            "family": "krea_2",
            "kind": kind,
            "resolution": self.cfg.resolution,
        });
        if let Some(step) = step {
            meta["step"] = serde_json::json!(step);
        }
        meta
    }

    /// Write an intermediate checkpoint (`control_step{step}.safetensors` + a `.json` meta sidecar)
    /// into `out_dir`; returns its path.
    pub fn save_checkpoint(&self, step: u32) -> Result<PathBuf> {
        let path = self.out_dir.join(format!("control_step{step}.safetensors"));
        self.branch.save(&path)?;
        std::fs::write(
            path.with_extension("json"),
            self.overlay_meta(Some(step), "krea_2_turbo").to_string(),
        )
        .map_err(|e| CandleError::Msg(format!("write checkpoint meta: {e}")))?;
        Ok(path)
    }

    /// Save the trained branch as a **final overlay** to an explicit `path` (e.g. the studio's
    /// `output_dir/file_name`), with a `.json` meta sidecar stamped with `base_model` + the
    /// control-type `kind`. Unlike [`save_checkpoint`](Self::save_checkpoint) the meta omits `step`.
    pub fn save_overlay(&self, path: &Path, base_model: &str) -> Result<()> {
        self.branch.save(path)?;
        std::fs::write(
            path.with_extension("json"),
            self.overlay_meta(None, base_model).to_string(),
        )
        .map_err(|e| CandleError::Msg(format!("write overlay meta: {e}")))?;
        Ok(())
    }

    /// Train for `cfg.max_steps` further updates, streaming [`TrainEvent`]s to `on_event` (a step
    /// report every update, fixed-probe telemetry every 50, and each checkpoint — the last carrying its
    /// path). Aborts with an error on a non-finite loss, *after* emitting that step's report so the
    /// divergence is visible in the caller's log. A zero `max_steps` is a clean no-op.
    pub fn run(&mut self, mut on_event: impl FnMut(&TrainEvent)) -> Result<()> {
        let start = self.step;
        let target = self.step + self.cfg.max_steps;
        while self.step < target {
            let at_start = self.step == start;
            let rep = self.step()?;
            let diverged = !rep.loss.is_finite();
            let step_no = rep.step;
            on_event(&TrainEvent::Step(rep));
            if diverged {
                return Err(CandleError::Msg(format!(
                    "non-finite loss at step {step_no}"
                )));
            }

            if self.step.is_multiple_of(TELEMETRY_EVERY) || at_start {
                let (pre, post) = self.probe()?;
                on_event(&TrainEvent::Telemetry {
                    step: self.step,
                    pre,
                    post,
                });
            }

            let done = self.step == target;
            if (self.cfg.save_every > 0 && self.step.is_multiple_of(self.cfg.save_every)) || done {
                let path = self.save_checkpoint(self.step)?;
                on_event(&TrainEvent::Checkpoint {
                    step: self.step,
                    path,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::control_loss_grads;
    use crate::loader::Weights;
    use crate::testfix::{randn_seeded, tiny_batch_seeded, tiny_dit_seeded};
    use rand::{rngs::StdRng, SeedableRng};

    /// A tiny-DiT control trainer over 2 items × 2 buckets, item-major: per item a 4×4 latent
    /// sample then an 8×8 one (target + control at the same size), sharing one caption.
    fn two_item_two_size_trainer(rng: &mut StdRng, out: &Path) -> ControlTrainer {
        let dev = Device::Cpu;
        let tmp = tempfile::tempdir().unwrap();
        let (dit, c, path) = tiny_dit_seeded(&tmp, rng);
        let w = Weights::from_file(&path, &dev, DType::F32).unwrap();
        let branch = ControlBranch::from_base(&w, &c, 1, DType::F32, 0).unwrap();
        let latent_ch = c.in_channels / (c.patch_size * c.patch_size);
        let mut samples = Vec::new();
        for _item in 0..2 {
            let cap = randn_seeded(rng, 0.0, 0.05, &[3, c.num_text_layers, c.text_hidden_dim]);
            for lat in [4usize, 8] {
                samples.push(ControlSample {
                    x0: randn_seeded(rng, 0.0, 0.05, &[1, latent_ch, lat, lat]),
                    ctrl: randn_seeded(rng, 0.0, 0.05, &[1, latent_ch, lat, lat]),
                    cap: cap.clone(),
                });
            }
        }
        let cfg = ControlTrainConfig {
            batch: 1,
            max_steps: 8,
            grad_checkpoint: false,
            compute_dtype: DType::F32,
            save_every: 0,
            ..Default::default()
        };
        ControlTrainer::new(dit, branch, samples, cfg, out.to_path_buf(), 0, dev).unwrap()
    }

    /// sc-2127: by default the trainer walks its samples round-robin (`micro % len`, the
    /// pre-bucket order); `with_resolution_buckets` switches to the item-major bucket mix (each item
    /// visited at each bucket `repeats` times per epoch), refuses a sample count that is not a whole
    /// number of items, and `step` trains across samples encoded at DIFFERENT latent sizes.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn control_trainer_walks_item_major_buckets() {
        let mut rng = StdRng::seed_from_u64(2127);
        let out = tempfile::tempdir().unwrap();
        let rb = |resolution, repeats| ResolutionBucket {
            resolution,
            repeats,
        };

        let tr = two_item_two_size_trainer(&mut rng, out.path());
        for micro in 0..40u32 {
            assert_eq!(tr.sample_index(micro), micro as usize % 4);
        }
        let err = tr
            .with_resolution_buckets(&[rb(256, 1), rb(512, 1), rb(768, 1)])
            .err()
            .expect("4 samples over 3 buckets is not a whole number of items")
            .to_string();
        assert!(err.contains("not a whole number of items"), "{err}");

        let mut tr = two_item_two_size_trainer(&mut rng, out.path())
            .with_resolution_buckets(&[rb(512, 3), rb(1024, 1)])
            .unwrap();
        // One epoch = 2 items · (3 + 1) = 8 samples: each item 3× at bucket 0, 1× at bucket 1.
        let mut counts = [0u32; 4];
        for micro in 0..8u32 {
            counts[tr.sample_index(micro)] += 1;
        }
        assert_eq!(counts, [3, 1, 3, 1]);
        // Both latent sizes reach the loss within the epoch; every update stays finite.
        let mut previous = None;
        for _ in 0..8 {
            let index = tr.sample_index(tr.step);
            let rep = tr.step().unwrap();
            let (key, active) = tr
                .active_conditioning
                .as_ref()
                .expect("frozen control prepared");
            assert_eq!(*key, index);
            let identity = active.ctrl_tokens.id();
            if let Some((previous_index, previous_identity)) = previous {
                if index == previous_index {
                    assert_eq!(
                        identity, previous_identity,
                        "repeat item reuses frozen control tokens"
                    );
                } else {
                    assert_ne!(
                        identity, previous_identity,
                        "changed item/bucket invalidates active preparation"
                    );
                }
            }
            previous = Some((index, identity));
            assert!(
                rep.loss.is_finite(),
                "non-finite loss at update {}",
                rep.step
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED control_train::tests::control_trainer_walks_item_major_buckets");
    }

    /// The trainer's optimizer loop lowers the loss on a fixed held-out probe point — the library twin
    /// of `control::tests::backward_reaches_branch_and_descends`, exercising `ControlTrainer::run`
    /// end-to-end (both optimizer groups, accumulation, clip, checkpoint) on the tiny DiT.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn control_trainer_descends() {
        let dev = Device::Cpu;
        // Draw the ENTIRE fixture — base DiT weights, branch nudge, probe batch, control latent —
        // from one seeded `StdRng`. candle's CPU `randn` is unseedable (it pulls the process-global
        // `rand::rng()`), so before sc-10794 every draw here was nondeterministic; a marginal descent
        // over a few steps could flip sign on an unlucky init (or on ubuntu's float reassociation vs
        // macos), red-failing CI. A fixed seed makes the loss trajectory reproducible run-to-run and
        // platform-to-platform; the 60-step budget then buys a large, unambiguous drop (see the
        // relative-floor assert below) so this still fails hard if the trainer stops learning.
        let mut rng = StdRng::seed_from_u64(10794);
        let tmp = tempfile::tempdir().unwrap();
        let (dit, c, path) = tiny_dit_seeded(&tmp, &mut rng);
        let w = Weights::from_file(&path, &dev, DType::F32).unwrap();
        let branch = ControlBranch::from_base(&w, &c, 1, DType::F32, 0).unwrap();
        // Nudge off the zero-init identity so there's a signal to descend (as the control tests do).
        for v in branch.vars() {
            v.set(&randn_seeded(&mut rng, 0.0, 0.02, v.as_tensor().dims()))
                .unwrap();
        }

        let (x0, cap, noise) = tiny_batch_seeded(&c, &mut rng);
        let ctrl = randn_seeded(&mut rng, 0.0, 1.0, x0.dims());
        // Fixed eval point (kept before the samples are moved into the trainer).
        let (ex0, ectrl, ecap, enoise) = (x0.clone(), ctrl.clone(), cap.clone(), noise.clone());
        let samples = vec![ControlSample { x0, ctrl, cap }];

        let cfg = ControlTrainConfig {
            lr: 1e-2,
            batch: 1,
            max_steps: 60,
            warmup_steps: 0,
            grad_checkpoint: false,
            compute_dtype: DType::F32,
            save_every: 0,
            resolution: 64,
            ..Default::default()
        };
        let out_tmp = tempfile::tempdir().unwrap();
        let out = out_tmp.path().to_path_buf();
        let mut tr = ControlTrainer::new(dit, branch, samples, cfg, out, 0, dev).unwrap();

        let eval = |tr: &ControlTrainer| -> f32 {
            control_loss_grads(
                &tr.dit,
                &tr.branch,
                &ex0,
                &ectrl,
                &ecap,
                0.5,
                &enoise,
                false,
                DType::F32,
                false,
            )
            .unwrap()
            .0
        };
        let before = eval(&tr);
        let mut ckpt = None;
        tr.run(|ev| {
            if let TrainEvent::Checkpoint { path, .. } = ev {
                ckpt = Some(path.clone());
            }
        })
        .unwrap();
        let after = eval(&tr);
        // A *correctly* working trainer drives the fixed-probe loss down by ~30% over these 60 steps
        // (seed 10794: 0.1359 -> 0.0950, ratio ~0.70). Assert a ≥10% relative drop rather than a bare
        // `after < before`: 0.90 sits ~20 points clear of the real ~0.70 ratio, so cross-platform float
        // reassociation (the ubuntu-vs-macos delta that flaked sc-10794) cannot lift it over the bar —
        // while a trainer that stopped learning (ratio ~1.0) still fails hard. This is a genuine
        // descent gate, NOT a `<= before + epsilon` no-op.
        assert!(
            after < before * 0.9,
            "trainer should lower the fixed-probe loss by >=10%: {before} -> {after} (ratio {})",
            after / before
        );
        assert!(
            ckpt.is_some_and(|p| p.exists()),
            "run must emit a final checkpoint event whose file exists"
        );
        let _ = std::fs::remove_file(path);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED control_train::tests::control_trainer_descends");
    }
}
