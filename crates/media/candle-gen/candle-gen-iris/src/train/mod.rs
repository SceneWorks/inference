//! Native Candle **Iris-3B generation training** (stories sc-25686, sc-25689) — the CUDA/CPU twin
//! of `mlx_gen_iris::train`: full training from random init or from weights, and LoRA / LoKr
//! adapter training, on the frozen upstream objective — `iris3b/train/trainer.py` semantics over
//! the one backend-neutral contract [`gen_core_iris::train`] (request surface, plan, positional
//! randomness, schedule, data pipeline, routing, artifact schemas, checkpoint layout — shared
//! verbatim with the MLX trainer, never forked), single-device or data-parallel.
//!
//! Per micro-batch (positional draws keyed on `mix_seed(seed, rank, epoch, position)`): walk this
//! rank's slice of the data plan (fixed-square ranged walk, or `bucket` / `area` shape batches),
//! select each sample's caption, encode it with the frozen Qwen3-VL tower (on the fly, or from the
//! memo), substitute the CFG null for dropped rows, sample the timestep indices and the noise, take
//! the rectified-flow loss — plus, under `repa.weight > 0`, the REPA / iREPA alignment to the
//! frozen DINOv2 teacher — and the gradient of `total / grad_accum` (candle autograd over f32
//! `Var` masters; activation-checkpointing regions run off the tape and are replayed on it by a
//! segmented backward). Every `grad_accum` micro-batches: reduce across ranks (DDP mean, or FSDP
//! rows), clip the global norm, update the EMA from the **pre-step** weights, step AdamW or the
//! Muon/AdamW hybrid at `lr · LambdaLR(step)`, advance the scheduler. Non-finite steps drop the
//! window collectively (`nan_loss_tolerance`).
//!
//! Durability: checkpoints are staged and published atomically ([`publish_checkpoint`]) in the
//! MLX twin's layout key for key (consolidated, or per-rank shards under `checkpoint_io: dcp`), so
//! cancel + resume reproduces the uninterrupted run exactly and a consolidated checkpoint reshards
//! to another rank count; retention keeps the newest `keep_last_checkpoints` plus milestones;
//! holdout validation appends to `<checkpoints>/metrics.jsonl`. The run ends by exporting a full
//! model directory or an adapter file that loads through the Candle and the MLX inference routes.
//!
//! [`gen_core_iris::train`]: gen_core_iris::train

pub mod critic;
pub mod depth;
pub mod dist;
#[cfg(feature = "model-inference-proof")]
mod frozen_cache;
pub mod lpips;
pub mod model;
pub mod optim;
pub mod restore;
pub mod teacher;

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use candle_gen::candle_core::{DType, Device, Tensor, Var};
use candle_gen::exec_policy::CandleExecPolicy;
use candle_gen::gen_core::exec_policy::ExecPolicy;
use candle_gen::gen_core::train::{
    Trainer, TrainerDescriptor, TrainingOutput, TrainingProgress, TrainingRequest,
};
use candle_gen::gen_core::{self, CancelFlag, Image, LoadSpec, WeightsSource};
use candle_gen::{CandleError as Error, Result};
use gen_core_iris::train::dist::{
    dist_error, Collective, DistError, Partition, Precision, ReduceOp, World,
};
use gen_core_iris::train::lineage::{
    agree_resume, elect_checkpoint_writer, publish_export_dir, retire_foreign_checkpoints,
};
use gen_core_iris::train::pipeline::DataPipeline;
use gen_core_iris::train::repa::{
    resolve_teacher_path, RepaPlan, PROJECTOR_PREFIX, TEACHER_COMPONENT,
};
use gen_core_iris::train::shapes::preprocess_file_to_shape;
use gen_core_iris::train::{holdout as holdout_contract, holdout::ValSums};
use gen_core_iris::{
    train as contract,
    train::{
        adapter_param_route, backbone_identity, batch_seed_rank, caption_seed, check_resume,
        checkpoint_root, checkpoint_staging_dir, dataset_fingerprint, dcp_shards, draw_batch,
        export_config_yaml, file_stem, full_model_metadata, full_param_route, grad_group,
        latest_checkpoint, linear_paths_from_keys, prune_checkpoints, publish_checkpoint,
        read_checkpoint_state, select_caption, AdapterMetadata, ArtifactPlan, CheckpointState,
        GradScaler, HostRng, InitMode, IrisTrainPlan, MixedPrecision, OptimizerOffload, ParamRoute,
        Prediction, RepaConditioningMode, ResumeDataPolicy, TextConditioningMode,
        TrainFlowDefaults, TrainSchedule, WeightsSelect, CKPT_EMA, CKPT_OPTIMIZER, CKPT_STATE,
        CKPT_TRAINABLE, TRAINER_ID,
    },
};
use gen_core_iris::{IrisConfig, TextEncoderConfig, TEXT_ENCODER_COMPONENT};
use gen_core_train::{
    refuse_reference_control_model_options, refuse_trainer_load_overlays, validate_control_request,
    validate_edit_request, validate_full_finetune_request, validate_training_techniques,
};
use serde_json::{json, Value as JsonValue};

use crate::dit::{IrisDiT, TextBatch};
use crate::nn::safetensors_shapes;
use crate::solver::{cfg_combine, sample};
use crate::text_encoder::IrisTextEncoder;
use dist::{make_collective, to_host, Topology};
use model::{
    adapter_tensors, flow_loss_per_sample, init_adapter, init_projector, loss_and_grads,
    loss_and_grads_ext, provider_dtype, random_init, save_safetensors_atomic, AdapterKind,
    AdapterTarget, RepaTargets, StepBatch, TrainExtras, TrainModel, Trainable,
};
use optim::{
    clip_grads, ema_update, grad_norm, mul_s, save_tensors, snapshot, tensors_to_device,
    IrisOptimizer, MuonShards, Params, Tensors,
};
use teacher::{spatial_normalize, Teacher};

/// The backend this trainer stamps into its checkpoints.
const BACKEND: &str = "candle";

pub use gen_core_iris::train::CKPT_REPA;

/// Identity + capabilities of the Candle Iris generation trainer.
pub fn trainer_descriptor() -> TrainerDescriptor {
    gen_core_iris::train::trainer_descriptor_for(BACKEND)
}

/// The resolved resources of a training load: the backbone directory, the Qwen3-VL snapshot and
/// (REPA) the frozen teacher resource.
pub struct IrisTrainer {
    descriptor: TrainerDescriptor,
    backbone_dir: PathBuf,
    text_encoder_dir: PathBuf,
    teacher_dir: Option<PathBuf>,
    config: IrisConfig,
    flow_defaults: TrainFlowDefaults,
    device: Device,
}

/// Construct the trainer from `spec.weights` (the backbone directory),
/// `spec.components["text_encoder"]` and, for REPA runs, `spec.components["repa_teacher"]`, on the
/// build's device ([`candle_gen::default_device`]: `cuda:0` on a CUDA build). Nothing heavy loads
/// here; `train` loads per request.
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    refuse_trainer_load_overlays(TRAINER_ID, spec)?;
    for (field, set) in [
        ("quantize", spec.quantize.is_some()),
        ("adapters", !spec.adapters.is_empty()),
        ("text_encoder", spec.text_encoder.is_some()),
        ("pid", spec.pid.is_some()),
    ] {
        if set {
            return Err(Error::Unsupported(format!(
                "{TRAINER_ID} trainer: LoadSpec::{field} is not supported (the text encoder is \
                 the '{TEXT_ENCODER_COMPONENT}' component)"
            )));
        }
    }
    gen_core::control::reject_unknown_components(
        spec,
        &[TEXT_ENCODER_COMPONENT, TEACHER_COMPONENT],
        TRAINER_ID,
    )?;
    let backbone_dir = match &spec.weights {
        WeightsSource::Dir(d) => d.clone(),
        WeightsSource::File(f) => {
            return Err(Error::Msg(format!(
                "{TRAINER_ID} trainer: the backbone resource must be a directory with config.yaml \
                 (+ model.safetensors), not the file {}",
                f.display()
            )))
        }
    };
    let text_encoder_dir = match spec.components.get(TEXT_ENCODER_COMPONENT) {
        Some(WeightsSource::Dir(d)) => d.clone(),
        _ => {
            return Err(Error::Msg(format!(
                "{TRAINER_ID} trainer: the generation task trains on frozen Qwen3-VL conditioning \
                 — stage the text encoder snapshot directory as the '{TEXT_ENCODER_COMPONENT}' \
                 component"
            )))
        }
    };
    let teacher_dir = match spec.components.get(TEACHER_COMPONENT) {
        None => None,
        Some(WeightsSource::Dir(d)) => Some(d.clone()),
        Some(WeightsSource::File(f)) => Some(f.clone()),
    };
    gen_core_iris::downstream::refuse_task_export(&backbone_dir, TRAINER_ID)?;
    let config = IrisConfig::from_dir(&backbone_dir)?;
    config.validate_supported()?;
    let flow_defaults = TrainFlowDefaults::from_dir(&backbone_dir)?;
    for name in gen_core_iris::TEXT_ENCODER_REQUIRED_FILES {
        let p = text_encoder_dir.join(name);
        if !p.is_file() {
            return Err(Error::Msg(format!(
                "{TRAINER_ID} trainer: the text encoder resource is incomplete — {} is missing",
                p.display()
            )));
        }
    }
    Ok(Box::new(IrisTrainer {
        descriptor: trainer_descriptor(),
        backbone_dir,
        text_encoder_dir,
        teacher_dir,
        config,
        flow_defaults,
        device: candle_gen::default_device()?,
    }))
}

candle_gen::register_trainer! {
    pub(crate) const REGISTRATION = trainer_descriptor => load_trainer
}

impl IrisTrainer {
    fn floors(&self, req: &TrainingRequest) -> Result<()> {
        let d = &self.descriptor;
        validate_training_techniques(d, req)?;
        validate_control_request(d, req)?;
        validate_full_finetune_request(d, req)?;
        validate_edit_request(d, req)?;
        refuse_reference_control_model_options(TRAINER_ID, req)?;
        if req.items.is_empty() {
            return Err(Error::Msg(format!(
                "{TRAINER_ID} trainer: the dataset is empty"
            )));
        }
        Ok(())
    }

    /// The plan, at the contract level (typed distributed refusals stay typed).
    fn plan(
        &self,
        req: &TrainingRequest,
        linear_paths: &[String],
    ) -> gen_core::Result<IrisTrainPlan> {
        IrisTrainPlan::resolve(req, &self.config, &self.flow_defaults, linear_paths)
    }

    fn resolve_plan(
        &self,
        req: &TrainingRequest,
        linear_paths: &[String],
    ) -> Result<IrisTrainPlan> {
        let plan = self.plan(req, linear_paths)?;
        self.check_resources(&plan)?;
        Ok(plan)
    }

    /// The resources the plan reads exist; the device can run its precision.
    fn check_resources(&self, plan: &IrisTrainPlan) -> Result<()> {
        if plan.init == InitMode::Weights {
            let w = self.backbone_dir.join(gen_core_iris::BACKBONE_WEIGHTS_FILE);
            if !w.is_file() {
                return Err(Error::Msg(format!(
                    "{TRAINER_ID} trainer: weights init needs {} (or init: random for a full run)",
                    w.display()
                )));
            }
        }
        if let InitMode::LoadFrom(p) = &plan.init {
            if p.extension().is_some_and(|e| e == "pth" || e == "pt") {
                return Err(Error::Unsupported(format!(
                    "{TRAINER_ID} trainer: load_from {} is a torch pickle; native training reads \
                     a native checkpoint or an exported model directory (export it with \
                     scripts/export_checkpoint.py)",
                    p.display()
                )));
            }
        }
        if plan.mixed_precision == MixedPrecision::Fp16 && self.device.is_cpu() {
            return Err(Error::Unsupported(format!(
                "{TRAINER_ID} trainer: fp16 mixed precision needs a CUDA device on the Candle \
                 backend (candle's CPU backend has no half-precision GEMM)"
            )));
        }
        if let Some(r) = &plan.repa {
            resolve_teacher_path(&self.teacher_dir, r)?;
        }
        Ok(())
    }
}

/// The REPA teacher resource of a run: `repa.teacher_weights` when set, else the `repa_teacher`
/// load component — refused when neither names an existing resource, never fetched.
impl Trainer for IrisTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        self.floors(req)?;
        let plan = self.plan(req, &[])?;
        self.check_resources(&plan)?;
        Ok(())
    }

    fn train(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        self.floors(req)?;
        self.plan(req, &[])?;
        let policy = generation_training_policy(self, req)?;
        let failure: Rc<RefCell<Option<DistError>>> = Rc::new(RefCell::new(None));
        let result = candle_gen::train::policy::with_job_policy(policy, || {
            let mut progress = |event| {
                candle_gen::train::policy::without_production_profile(|| on_progress(event))
            };
            Run::prepare(self, req, &mut progress, failure.clone())
                .and_then(|run| run.execute(req, &mut progress))
        });
        match result {
            Ok(out) => Ok(out),
            Err(e) => match failure.borrow_mut().take() {
                Some(d) => Err(d.into_error()),
                None => Err(e.into()),
            },
        }
    }
}

// This is the generation checkpoint owner's header selection, before any model,
// EMA, optimizer or pack preparation. Full/distributed modes retain Current.
fn generation_training_policy(
    trainer: &IrisTrainer,
    req: &TrainingRequest,
) -> Result<candle_gen::train::policy::JobTrainingPolicy> {
    use candle_gen::train::policy::{profile_from_state_identity, JobTrainingPolicy};
    let plan = trainer.resolve_plan(req, &[])?;
    let mut policy =
        JobTrainingPolicy::resolve(trainer.descriptor.id, trainer.device.is_cuda(), req)?;
    if plan.dist.world.world_size != 1 {
        policy = policy.for_unmeasured_mode();
    }
    let root = checkpoint_root(&req.output_dir, &req.file_name);
    let resume = match (&plan.resume_from, plan.resume) {
        (Some(path), _) => Some(if path.join(CKPT_STATE).is_file() {
            path.clone()
        } else {
            latest_checkpoint(path).ok_or_else(|| {
                Error::Msg(format!(
                    "iris resume: {} holds no complete checkpoint",
                    path.display()
                ))
            })?
        }),
        (None, true) => latest_checkpoint(&root),
        _ => None,
    };
    if let Some(path) = resume {
        let state = read_checkpoint_state(&path)?;
        policy = policy
            .with_native_resume_profile(profile_from_state_identity(&state.state_identity)?)?;
    }
    Ok(policy)
}

fn checked_generation_state_identity(saved: &str, expected_private_state: &str) -> Result<String> {
    checked_bound_state_identity(
        "iris resume",
        "; use load_from for a weights-only start",
        saved,
        expected_private_state,
    )
}

/// Verify a native checkpoint's bound state identity (`<private state>` plus the execution-profile
/// tag `bind_state_identity` appends) against this run's private state under the active profile,
/// and return the private state for the shared contract checker.
///
/// Both halves must match. Which half differs decides the refusal: a different private state is
/// the contract's own "trained a different state" refusal (an adapter shape or training-config
/// change), naming both identities exactly as `check_resume` would; only a matching state bound
/// to a different execution profile is the execution-profile refusal.
pub(super) fn checked_bound_state_identity(
    context: &str,
    different_state_hint: &str,
    saved: &str,
    expected_private_state: &str,
) -> Result<String> {
    use candle_gen::train::policy::{active_profile, bind_state_identity, private_state_of};
    let expected = bind_state_identity(expected_private_state, active_profile());
    if saved == expected {
        return Ok(expected_private_state.into());
    }
    let saved_private = private_state_of(saved);
    if saved_private != expected_private_state {
        return Err(Error::Msg(format!(
            "{context}: the checkpoint trained a different state ({saved_private}) than this run \
             ({expected_private_state}){different_state_hint}"
        )));
    }
    Err(Error::Msg(format!(
        "{context}: the checkpoint's private execution-profile identity ({saved}) differs from \
         this run's ({expected})"
    )))
}

/// A [`Collective`] that records the first typed distributed failure it surfaces.
struct Recording {
    inner: Box<dyn Collective>,
    slot: Rc<RefCell<Option<DistError>>>,
}

impl Recording {
    fn note<T>(&self, r: gen_core::Result<T>) -> gen_core::Result<T> {
        if let Err(e) = &r {
            if let Some(d) = dist_error(e) {
                let mut s = self.slot.borrow_mut();
                if s.is_none() {
                    *s = Some(d.clone());
                }
            }
        }
        r
    }
}

impl Collective for Recording {
    fn world(&self) -> &World {
        self.inner.world()
    }
    fn all_reduce(
        &mut self,
        data: &mut [f32],
        op: ReduceOp,
        p: Precision,
        g: &Partition,
    ) -> gen_core::Result<()> {
        let r = self.inner.all_reduce(data, op, p, g);
        self.note(r)
    }
    fn all_gather(&mut self, data: &[f32], g: &Partition) -> gen_core::Result<Vec<Vec<f32>>> {
        let r = self.inner.all_gather(data, g);
        self.note(r)
    }
    fn broadcast(&mut self, data: &mut Vec<u8>, root: usize) -> gen_core::Result<()> {
        let r = self.inner.broadcast(data, root);
        self.note(r)
    }
    fn barrier(&mut self, tag: &str) -> gen_core::Result<()> {
        let r = self.inner.barrier(tag);
        self.note(r)
    }
    fn all_reduce_f64(&mut self, data: &mut [f64], op: ReduceOp) -> gen_core::Result<()> {
        let r = self.inner.all_reduce_f64(data, op);
        self.note(r)
    }
    fn set_cancel_armed(&mut self, armed: bool) -> bool {
        self.inner.set_cancel_armed(armed)
    }
}

// =============================================================================================
// Text conditioning
// =============================================================================================

/// One caption's conditioning (`[1, T, L, Dt]` f32 on the training device + its mask).
#[derive(Clone)]
struct Encoded {
    states: Tensor,
    mask: Vec<i32>,
}

/// The frozen text conditioning of a run: the tower (on the fly) or the memo (cached).
struct TextSource {
    encoder: Option<IrisTextEncoder>,
    memo: HashMap<String, Encoded>,
    policy: String,
    max_length: usize,
}

impl TextSource {
    fn encode(&mut self, caption: &str) -> Result<Encoded> {
        if let Some(e) = self.memo.get(caption) {
            return Ok(e.clone());
        }
        let te = self.encoder.as_ref().ok_or_else(|| {
            Error::Msg(format!(
                "iris training: caption {caption:?} is not in the conditioning memo"
            ))
        })?;
        let window = te.window(caption)?;
        if window.truncated_tokens > 0 {
            match self.policy.as_str() {
                "error" => {
                    return Err(Error::Msg(format!(
                        "iris training: caption overflow ({} tokens over the {}-token window, \
                         on_caption_overflow = error): {caption:?}",
                        window.truncated_tokens, self.max_length
                    )))
                }
                "warn" => {
                    if let Some(m) = gen_core_iris::caption_overflow_warning(
                        &window,
                        self.max_length,
                        te.suffix_ids().len(),
                    ) {
                        eprintln!("{m}");
                    }
                }
                _ => {}
            }
        }
        let c = te.encode_window(&window)?;
        Ok(Encoded {
            states: c.states.to_dtype(DType::F32)?,
            mask: c.mask,
        })
    }

    fn remember(&mut self, caption: &str) -> Result<()> {
        if !self.memo.contains_key(caption) {
            let e = self.encode(caption)?;
            // Keep cached caption embeddings on CPU so they occupy zero discrete VRAM;
            // each micro-batch transfers only its B rows to the training device.
            let e = Encoded {
                states: e.states.to_device(&Device::Cpu)?,
                mask: e.mask,
            };
            self.memo.insert(caption.to_string(), e);
        }
        Ok(())
    }

    fn is_encoder_resident(&self) -> bool {
        self.encoder.is_some()
    }
}

/// Precomputed FP32 DINOv2 REPA target tokens for one training item (already spatially normalized
/// for iREPA), stored on `Device::Cpu` so cached targets occupy zero discrete GPU VRAM.
struct CachedRepaTarget {
    /// `[1, gh*gw, D]` FP32 on `Device::Cpu`.
    tokens: Tensor,
    student_grid: (usize, usize),
    teacher_grid: (usize, usize),
}

/// The frozen DINOv2 REPA teacher conditioning of a run: resident (`OnTheFly`) or precomputed
/// per-item targets (`Cached`, teacher dropped before step 0).
struct RepaSource {
    teacher: Option<Teacher>,
    memo: HashMap<usize, CachedRepaTarget>,
}

impl RepaSource {
    fn disabled() -> Self {
        Self {
            teacher: None,
            memo: HashMap::new(),
        }
    }

    fn is_teacher_resident(&self) -> bool {
        self.teacher.is_some()
    }

    fn cached_items(&self) -> usize {
        self.memo.len()
    }

    fn prepare(
        trainer: &IrisTrainer,
        plan: &IrisTrainPlan,
        patch_size: usize,
        pipeline: &DataPipeline,
        req: &TrainingRequest,
        device: &Device,
    ) -> Result<Self> {
        let Some(repa) = &plan.repa else {
            return Ok(Self::disabled());
        };
        let teacher_path = resolve_teacher_path(&trainer.teacher_dir, repa)?;
        let teacher = match Teacher::load(&teacher_path, repa.teacher.clone(), device) {
            Ok(teacher) => teacher,
            Err(err) => {
                let _ = ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()));
                return Err(err);
            }
        };
        if plan.repa_conditioning == RepaConditioningMode::OnTheFly {
            return Ok(Self {
                teacher: Some(teacher),
                memo: HashMap::new(),
            });
        }
        let cache_res: Result<HashMap<usize, CachedRepaTarget>> = (|| {
            let mut memo = HashMap::new();
            for &item_idx in &pipeline.train {
                if memo.contains_key(&item_idx) {
                    continue;
                }
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let item = &req.items[item_idx];
                let img = preprocess_file_to_shape(&item.image_path, &pipeline.policy)?;
                let student_grid = (img.height / patch_size, img.width / patch_size);
                let teacher_grid = repa.teacher_grid(student_grid);
                let x0 = Tensor::from_vec(img.chw, (1, 3, img.height, img.width), device)?;
                let mut t = teacher.tokens(&x0, teacher_grid)?;
                if repa.variant == gen_core_iris::train::repa::RepaVariant::Irepa {
                    t = spatial_normalize(&t, repa.spatial_norm_gamma)?;
                }
                memo.insert(
                    item_idx,
                    CachedRepaTarget {
                        tokens: t.detach().to_device(&Device::Cpu)?,
                        student_grid,
                        teacher_grid,
                    },
                );
            }
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            Ok(memo)
        })();
        // Drop the frozen FP32 DINOv2 teacher and synchronize the device on both success and
        // cancel/error exit so freed pages return to the pool before backbone/optimizer
        // allocation (and before step 0 or caller cleanup).
        drop(teacher);
        let sync_res = ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()));
        let memo = cache_res?;
        sync_res?;
        Ok(Self {
            teacher: None,
            memo,
        })
    }
}

// =============================================================================================
// The run
// =============================================================================================

struct Run {
    plan: IrisTrainPlan,
    config: IrisConfig,
    adaln_zero_init: bool,
    model: TrainModel,
    extras: TrainExtras,
    /// The trained `Var`s this rank holds: the whole map, or (sharded) its rows — backbone or
    /// adapter factors plus the REPA projector.
    params: Params,
    /// The gathered full parameters of a sharded run (fresh `Var`s), when held.
    full: Option<Params>,
    /// EMA of the core tensors (never the projector), rows under sharding.
    ema: Option<Tensors>,
    opt: IrisOptimizer,
    text: TextSource,
    null: Encoded,
    preview: Vec<(String, Encoded)>,
    preview_negative: Option<Encoded>,
    pipeline: DataPipeline,
    holdout_sizes: Vec<(usize, usize)>,
    schedule: TrainSchedule,
    total_steps: u64,
    ckpt_root: PathBuf,
    base_identity: String,
    dataset_fingerprint: String,
    repa_source: RepaSource,
    topo: Topology,
    scaler: Option<GradScaler>,
    step: u64,
    sched_step: u64,
    lr: f64,
    nan_count: u32,
    last_loss: f64,
    first_epoch: u32,
    resume_position: Option<JsonValue>,
    /// Whether this rank publishes consolidated checkpoints (the elected writer of its storage,
    /// sc-25690).
    writes_checkpoints: bool,
    log_window: Vec<f64>,
}

fn vars(m: HashMap<String, Tensor>) -> Result<Params> {
    m.into_iter()
        .map(|(k, v)| Ok((k, Var::from_tensor(&v)?)))
        .collect()
}

/// Load a backbone tensor file onto `device`: f32 masters for a full run, or (`adapter_compute`)
/// each tensor straight to the provider dtype.
fn load_source(
    path: &Path,
    adapter_compute: Option<DType>,
    device: &Device,
) -> Result<HashMap<String, Tensor>> {
    let shapes = safetensors_shapes(path)?;
    let vb = candle_gen::mmap_var_builder(&[path.to_path_buf()], DType::F32, device)
        .map_err(|e| Error::Msg(format!("iris training: load {}: {e}", path.display())))?;
    let mut out = HashMap::with_capacity(shapes.len());
    for k in shapes.into_keys() {
        let a = vb.get_unchecked(&k)?;
        let a = match adapter_compute {
            Some(c) => provider_dtype(&k, &a, c)?,
            None => a.to_dtype(DType::F32)?,
        };
        out.insert(k, a);
    }
    Ok(out)
}

/// Every key of `got` must be exactly the architecture's, with the architecture's shapes.
fn check_backbone_keys(
    cfg: &gen_core_iris::ModelConfig,
    got: &HashMap<String, Tensor>,
    what: &str,
) -> Result<()> {
    let want = contract::backbone_tensor_shapes(cfg);
    if want.len() != got.len() {
        return Err(Error::Msg(format!(
            "iris training: {what} carries {} tensors, the configured architecture {}",
            got.len(),
            want.len()
        )));
    }
    for (k, shape) in want {
        let a = got
            .get(&k)
            .ok_or_else(|| Error::Msg(format!("iris training: {what} lacks {k}")))?;
        if a.dims() != shape.as_slice() {
            return Err(Error::Msg(format!(
                "iris training: {what} {k} is {:?}, the config implies {shape:?}",
                a.dims()
            )));
        }
    }
    Ok(())
}

/// Read a checkpoint member onto `device`.
fn load_tensors(path: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    candle_gen::candle_core::safetensors::load(path, device)
        .map_err(|e| Error::Msg(format!("iris checkpoint: read {}: {e}", path.display())))
}

/// The Muon seam of a sharded step.
struct ShardMuon<'a> {
    topo: &'a mut Topology,
}

impl MuonShards for ShardMuon<'_> {
    fn gather(&mut self, key: &str, rows: &Tensor) -> Result<Tensor> {
        self.topo.gather_full(key, rows)
    }
    fn own_rows(&self, _key: &str, full: &Tensor) -> Result<Tensor> {
        self.topo.shard_of(full)
    }
}

/// The checkpoint members of a run.
struct CkptPayload {
    trainable: HashMap<String, Tensor>,
    projector: Option<HashMap<String, Tensor>>,
    ema: Option<HashMap<String, Tensor>>,
    optimizer: HashMap<String, Tensor>,
}

/// Read a checkpoint's members: the consolidated files, or (`dcp`) every shard reassembled.
/// Trainable parameters and REPA projector load onto `device`; EMA and optimizer states load
/// directly onto `state_device` (`Device::Cpu` when CPU-offloaded, avoiding a transient VRAM spike).
fn read_checkpoint_members(
    dir: &Path,
    saved: &CheckpointState,
    device: &Device,
    state_device: &Device,
) -> Result<CkptPayload> {
    let shard_files = dcp_shards(dir);
    if shard_files.is_empty() {
        let opt_file = |name: &str, dev: &Device| -> Result<Option<HashMap<String, Tensor>>> {
            let p = dir.join(name);
            p.is_file().then(|| load_tensors(&p, dev)).transpose()
        };
        return Ok(CkptPayload {
            trainable: load_tensors(&dir.join(CKPT_TRAINABLE), device)?,
            projector: opt_file(CKPT_REPA, device)?,
            ema: opt_file(CKPT_EMA, state_device)?,
            optimizer: load_tensors(&dir.join(CKPT_OPTIMIZER), state_device)?,
        });
    }
    let n = saved
        .dist
        .as_ref()
        .and_then(|d| d.get("dp_shard"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(shard_files.len() as u64) as usize;
    if shard_files.len() != n {
        return Err(Error::Msg(format!(
            "iris resume: the dcp checkpoint {} holds {} shard files, its topology wrote {n}",
            dir.display(),
            shard_files.len()
        )));
    }
    let load_dev = if device.same_device(state_device) {
        device
    } else {
        // When optimizer/EMA are CPU-offloaded, assemble DCP shards on CPU first and move only
        // trainable params/projector onto `device` so optimizer/EMA never touch GPU VRAM.
        state_device
    };
    let parts: Vec<HashMap<String, Tensor>> = shard_files
        .iter()
        .map(|p| load_tensors(p, load_dev))
        .collect::<Result<_>>()?;
    let mut merged: HashMap<String, Tensor> = HashMap::new();
    let keys: std::collections::BTreeSet<&String> = parts.iter().flat_map(|p| p.keys()).collect();
    for key in keys {
        if key == "o::__t" {
            merged.insert(key.clone(), parts[0][key].clone());
            continue;
        }
        // A shard holding zero rows of a tensor (more shards than rows) writes no entry for it;
        // the reassembled shape is checked against the run's when it is restored.
        let rows: Vec<Tensor> = parts
            .iter()
            .filter_map(|p| p.get(key).cloned())
            .filter(|t| t.rank() == 0 || t.dim(0).unwrap_or(0) > 0)
            .collect();
        merged.insert(key.clone(), Tensor::cat(&rows, 0)?);
    }
    let take = |prefix: &str, target_dev: &Device| -> Result<HashMap<String, Tensor>> {
        merged
            .iter()
            .filter_map(|(k, v)| k.strip_prefix(prefix).map(|s| (s.to_string(), v)))
            .map(|(k, v)| {
                let t = if v.device().same_device(target_dev) {
                    v.clone()
                } else {
                    v.to_device(target_dev)?
                };
                Ok((k, t))
            })
            .collect()
    };
    let trainable = take("p::", device)?;
    let projector: HashMap<String, Tensor> = trainable
        .iter()
        .filter(|(k, _)| k.starts_with(PROJECTOR_PREFIX))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let ema = take("e::", state_device)?;
    Ok(CkptPayload {
        trainable: trainable
            .into_iter()
            .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
            .collect(),
        projector: (!projector.is_empty()).then_some(projector),
        ema: (!ema.is_empty()).then_some(ema),
        optimizer: take("o::", state_device)?,
    })
}

/// What closing a window did.
enum WindowOutcome {
    Empty,
    NonFinite,
    Stepped {
        norm: f64,
        flow: f64,
        repa: Option<f64>,
        skipped_by_scaler: bool,
    },
}

fn mkdir(p: &Path) -> Result<()> {
    std::fs::create_dir_all(p)
        .map_err(|e| Error::Msg(format!("iris checkpoint: create {}: {e}", p.display())))
}

/// The device a rank trains on: upstream's `cuda:<local_rank>` (`world.py`) on a CUDA build. A rank
/// whose ordinal has no GPU is refused ([`DistError::InvalidMesh`]) unless the run opts into
/// sharing (`dist.world.share_device`): then it shares the build's device (several ranks on one
/// card — same semantics, shared memory and compute), said on stderr.
fn rank_device(base: &Device, world: &World) -> std::result::Result<Device, DistError> {
    if world.world_size == 1 || !base.is_cuda() {
        return Ok(base.clone());
    }
    match Device::new_cuda(world.local_rank) {
        Ok(d) => Ok(d),
        Err(e) if world.share_device => {
            eprintln!(
                "iris training: rank {} has no cuda:{} ({e}); dist.world.share_device: it shares \
                 {:?}",
                world.rank,
                world.local_rank,
                base.location()
            );
            Ok(base.clone())
        }
        Err(e) => Err(DistError::InvalidMesh(format!(
            "rank {} trains on cuda:{} (its local_rank), which this process cannot open ({e}); \
             a node needs one GPU per local rank, or set dist.world.share_device = true to run \
             several ranks on one card",
            world.rank, world.local_rank
        ))),
    }
}

/// A boundary of an ended pass and the data position captured when that pass ended.
struct Settled {
    boundary: (u32, usize, usize, usize),
    position: JsonValue,
}

impl Run {
    fn prepare(
        trainer: &IrisTrainer,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
        failure: Rc<RefCell<Option<DistError>>>,
    ) -> Result<Self> {
        on_progress(TrainingProgress::Preparing);
        let mut config = trainer.config.clone();
        let pre = trainer.resolve_plan(req, &[])?;
        let device = match rank_device(&trainer.device, &pre.dist.world) {
            Ok(d) => d,
            Err(d) => {
                *failure.borrow_mut() = Some(d.clone());
                return Err(d.into_error().into());
            }
        };
        config.model.rope_aspect = pre.rope_aspect.clone();
        let compute = match pre.mixed_precision {
            MixedPrecision::Bf16 => DType::BF16,
            MixedPrecision::Fp32 => DType::F32,
            MixedPrecision::Fp16 => DType::F16,
        };
        let coll = match make_collective(&pre.dist.world, &req.cancel) {
            Ok(c) => c,
            Err(e) => {
                if let Some(d) = dist_error(&e) {
                    *failure.borrow_mut() = Some(d.clone());
                }
                return Err(e.into());
            }
        };
        let mut coll: Box<dyn Collective> = Box::new(Recording {
            inner: coll,
            slot: failure.clone(),
        });
        if pre.dist.world.world_size > 1 {
            eprintln!(
                "[world] rank={}/{} local_rank={}/{} node={}/{} transport={} device={:?} | {}",
                pre.dist.world.rank,
                pre.dist.world.world_size,
                pre.dist.world.local_rank,
                pre.dist.world.local_world_size,
                pre.dist.world.node_rank,
                pre.dist.world.num_nodes,
                pre.dist.world.transport,
                device.location(),
                pre.dist.summary()
            );
        }

        let shapes = contract::backbone_tensor_shapes(&config.model);
        let linear_paths =
            linear_paths_from_keys(shapes.iter().map(|(k, s)| (k.as_str(), s.len())));
        let plan = trainer.resolve_plan(req, &linear_paths)?;

        on_progress(TrainingProgress::LoadingModel);

        // ---- stage 1: text conditioning (drops Qwen3-VL before REPA/backbone when Cached) --
        let mut te_cfg: TextEncoderConfig = config.text_encoder.clone();
        te_cfg.on_caption_overflow = plan.on_caption_overflow.clone();
        let encoder = match IrisTextEncoder::load(&trainer.text_encoder_dir, &te_cfg, &device) {
            Ok(encoder) => encoder,
            Err(err) => {
                let _ = ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()));
                return Err(err);
            }
        };
        let mut text = TextSource {
            encoder: Some(encoder),
            memo: HashMap::new(),
            policy: plan.on_caption_overflow.clone(),
            max_length: config.text_encoder.max_length,
        };
        struct EncodedPrompts {
            null: Encoded,
            preview: Vec<(String, Encoded)>,
            preview_negative: Option<Encoded>,
        }
        let is_main_rank = plan.dist.world.rank == 0;
        let text_stage_res: Result<EncodedPrompts> = (|| {
            let null = text.encode("")?;
            let mut preview = Vec::new();
            let mut preview_negative = None;
            if plan.preview.every > 0 && is_main_rank {
                for p in &plan.preview.prompts {
                    preview.push((p.clone(), text.encode(p)?));
                }
                if plan.preview.cfg_scale != 1.0 {
                    preview_negative = Some(text.encode(&plan.preview.negative_prompt)?);
                }
            }
            let total = req.items.len() as u32;
            for (i, item) in req.items.iter().enumerate() {
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                image::image_dimensions(&item.image_path).map_err(|e| {
                    Error::Msg(format!(
                        "iris training: item {} is not a readable image: {e}",
                        item.image_path.display()
                    ))
                })?;
                let variants = contract::item_caption_variants(
                    item,
                    &plan.caption_field,
                    &plan.caption_fields,
                );
                if variants.is_empty() {
                    return Err(Error::Msg(format!(
                        "iris training: item {} carries no caption field {:?}",
                        item.image_path.display(),
                        plan.caption_field
                    )));
                }
                if plan.text_conditioning == TextConditioningMode::Cached {
                    for c in &variants {
                        text.remember(c)?;
                    }
                }
                on_progress(TrainingProgress::Caching {
                    current: i as u32 + 1,
                    total,
                });
            }
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            Ok(EncodedPrompts {
                null,
                preview,
                preview_negative,
            })
        })();
        let EncodedPrompts {
            null,
            preview,
            preview_negative,
        } = match text_stage_res {
            Ok(encoded) => {
                if plan.text_conditioning == TextConditioningMode::Cached {
                    text.encoder = None;
                    ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()))?;
                }
                encoded
            }
            Err(err) => {
                text.encoder = None;
                drop(text);
                let _ = ExecPolicy::synchronize(&CandleExecPolicy::new(device.clone()));
                return Err(err);
            }
        };

        // ---- stage 2: data pipeline --------------------------------------------------------
        let world = plan.dist.world.clone();
        let mut pipeline = DataPipeline::new(
            &req.items,
            plan.shape.clone(),
            plan.batch_size,
            world.rank,
            world.world_size,
        )?;
        if let Some(warning) = pipeline.unused_tail_warning() {
            eprintln!("{warning}");
        }
        let mut local = [pipeline.epoch_batches() as f64];
        coll.all_reduce_f64(&mut local, ReduceOp::Min)?;
        pipeline.set_epoch_batches(local[0] as usize)?;
        let holdout_sizes = pipeline.holdout_sizes(&req.items)?;
        let total_steps = contract::total_optimizer_steps(
            pipeline.epoch_batches(),
            plan.grad_accum,
            plan.num_epochs,
            plan.max_steps,
        );
        let schedule = TrainSchedule::new(plan.flow.num_train_timesteps, plan.flow.shift);
        let ckpt_root = checkpoint_root(&req.output_dir, &req.file_name);
        let dataset_fingerprint = dataset_fingerprint(req)?;

        // ---- stage 3: REPA teacher (drops DINOv2 before backbone/optimizer when Cached) ----
        let repa_source = RepaSource::prepare(
            trainer,
            &plan,
            config.model.patch_size,
            &pipeline,
            req,
            &device,
        )?;

        // ---- stage 4: backbone, trainable params, optimizer, EMA ---------------------------
        let weights_path = trainer
            .backbone_dir
            .join(gen_core_iris::BACKBONE_WEIGHTS_FILE);
        let adapter_compute = (!req.config.full_finetune).then_some(compute);
        let source: Option<HashMap<String, Tensor>> = match &plan.init {
            InitMode::Weights => Some(load_source(&weights_path, adapter_compute, &device)?),
            InitMode::Random => None,
            InitMode::LoadFrom(p) => {
                let file = if p.join(CKPT_STATE).is_file() {
                    p.join(CKPT_TRAINABLE)
                } else if p.is_dir() {
                    p.join(gen_core_iris::BACKBONE_WEIGHTS_FILE)
                } else {
                    p.clone()
                };
                Some(load_source(&file, adapter_compute, &device)?)
            }
        };
        if let Some(src) = &source {
            check_backbone_keys(&config.model, src, "the source weights")?;
        }
        let base_identity = backbone_identity(&trainer.backbone_dir, source.is_some())?;
        let adaln_zero_init = trainer.flow_defaults.adaln_zero_init;

        let (model, mut full_params) = match &plan.artifact {
            ArtifactPlan::Full => {
                let params = match source {
                    Some(src) => vars(src)?,
                    None => random_init(&config.model, plan.seed, adaln_zero_init, &device)?,
                };
                (
                    TrainModel {
                        geometry: Default::default(),
                        cfg: config.model.clone(),
                        compute,
                        device: device.clone(),
                        trainable: Trainable::Full,
                    },
                    params,
                )
            }
            art => {
                let base = source.ok_or_else(|| {
                    Error::Msg("iris training: adapter runs need backbone weights".into())
                })?;
                let (kind, targets_paths) = match art {
                    ArtifactPlan::Lora {
                        rank,
                        alpha,
                        targets,
                    } => (
                        AdapterKind::Lora {
                            rank: *rank,
                            alpha: *alpha,
                        },
                        targets,
                    ),
                    ArtifactPlan::Lokr {
                        rank,
                        alpha,
                        decompose_factor,
                        targets,
                    } => (
                        AdapterKind::Lokr {
                            rank: *rank,
                            alpha: *alpha,
                            factor: *decompose_factor,
                        },
                        targets,
                    ),
                    ArtifactPlan::Full => unreachable!(),
                };
                let mut targets = Vec::with_capacity(targets_paths.len());
                for p in targets_paths {
                    let (out_f, in_f) = base[&format!("{p}.weight")].dims2()?;
                    targets.push(AdapterTarget {
                        path: p.clone(),
                        out_f,
                        in_f,
                    });
                }
                let params = init_adapter(kind, &targets, plan.seed, &device)?;
                let mut model = TrainModel {
                    geometry: Default::default(),
                    cfg: config.model.clone(),
                    compute,
                    device: device.clone(),
                    trainable: Trainable::Adapter {
                        kind,
                        targets,
                        packs: std::collections::BTreeMap::new(),
                        base,
                        host_blocks: None,
                    },
                };
                let budget = candle_gen::train::flow_match::device_training_budget_bytes(
                    &device,
                    "iris training",
                );
                let residency_plan =
                    model.plan_block_residency(&req.config, plan.ac.active(), Some(budget))?;
                if plan.ac.active() && residency_plan.is_streamed() {
                    let offloaded = model.offload_blocks_for_training()?;
                    eprintln!(
                        "iris training: 1-block-window streaming enabled ({offloaded} blocks on host; peak weights {} MiB vs resident {} MiB)",
                        residency_plan.peak_device_weight_bytes / (1024 * 1024),
                        residency_plan.resident_estimated_device_bytes / (1024 * 1024),
                    );
                } else if let Trainable::Adapter { base, packs, .. } = &mut model.trainable {
                    *packs = model::prepare_adapter_projection_packs(base)?;
                }
                (model, params)
            }
        };
        if let Some(r) = &plan.repa {
            full_params.extend(init_projector(r, plan.seed, &device)?);
        }
        let extras = TrainExtras {
            repa: plan.repa.clone(),
            ac: plan.ac,
        };
        let mut topo = Topology {
            plan: plan.dist.clone(),
            coll,
            shapes: full_params
                .iter()
                .map(|(k, v)| (k.clone(), v.as_tensor().dims().to_vec()))
                .collect(),
            device: device.clone(),
        };
        let cfg_model = config.model.clone();
        let kind = plan.optimizer.kind;
        let adapter_targets: HashMap<String, String> = match &model.trainable {
            Trainable::Adapter {
                kind: ak, targets, ..
            } => targets
                .iter()
                .flat_map(|t| t.factor_keys(*ak).into_iter().map(|k| (k, t.path.clone())))
                .collect(),
            Trainable::Full => HashMap::new(),
        };
        let route = |k: &str, nd: usize| -> ParamRoute {
            if k.starts_with(PROJECTOR_PREFIX) {
                return ParamRoute::AdamW;
            }
            match adapter_targets.get(k) {
                Some(target) => adapter_param_route(target, nd, kind),
                None => full_param_route(k, nd, kind, &cfg_model),
            }
        };
        let sharded = plan.dist.sharded();
        let params: Params = if sharded {
            full_params
                .iter()
                .map(|(k, v)| Ok((k.clone(), Var::from_tensor(&topo.shard_of(v.as_tensor())?)?)))
                .collect::<Result<_>>()?
        } else {
            full_params
        };
        let full_rows: HashMap<String, usize> = if sharded {
            topo.shapes
                .iter()
                .filter(|(_, s)| !s.is_empty())
                .map(|(k, s)| (k.clone(), s[0]))
                .collect()
        } else {
            HashMap::new()
        };
        let state_device = match plan.optimizer_offload {
            OptimizerOffload::None => device.clone(),
            OptimizerOffload::Cpu => Device::Cpu,
        };
        let mut opt = IrisOptimizer::new_sharded_with_options(
            &plan.optimizer,
            &params,
            &full_rows,
            plan.optimizer_offload,
            plan.optimizer_precision,
            route,
        )?;
        let core_ema = |m: &Params, dev: &Device| -> Result<Tensors> {
            m.iter()
                .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
                .map(|(k, v)| {
                    let t = v.as_tensor().detach().to_dtype(DType::F32)?;
                    let copied = if t.device().same_device(dev) {
                        t.copy()?
                    } else {
                        t.to_device(dev)?
                    };
                    Ok((k.clone(), copied))
                })
                .collect()
        };
        let mut ema = match plan.ema {
            Some(_) => Some(core_ema(&params, &state_device)?),
            None => None,
        };

        let (mut step, mut sched_step, mut lr, mut nan_count, mut last_loss) =
            (0u64, 0u64, plan.optimizer.lr, 0u32, f64::NAN);
        let mut first_epoch = 1u32;
        let mut resume_position = None;
        let mut scaler = (plan.mixed_precision == MixedPrecision::Fp16).then(GradScaler::default);
        let resume_dir = match (&plan.resume_from, plan.resume) {
            (Some(p), _) => {
                let dir = if p.join(CKPT_STATE).is_file() {
                    p.clone()
                } else {
                    latest_checkpoint(p).ok_or_else(|| {
                        Error::Msg(format!(
                            "iris resume: {} holds no complete checkpoint",
                            p.display()
                        ))
                    })?
                };
                Some(dir)
            }
            (None, true) => latest_checkpoint(&ckpt_root),
            (None, false) => None,
        };
        // sc-25690: every rank resumes from one agreed checkpoint; one writer per storage; the
        // checkpoints that are not this run's lineage move aside before its first publish.
        let search_root = match (&plan.resume_from, plan.resume) {
            (Some(p), _) if !p.join(CKPT_STATE).is_file() => Some(p.clone()),
            (None, true) => Some(ckpt_root.clone()),
            _ => None,
        };
        let resume_dir = match agree_resume(topo.coll.as_mut(), resume_dir, search_root.as_deref())
        {
            Ok(d) => d,
            Err(e) => {
                // typed at `Trainer::train`, like every other distributed failure
                if let Some(d) = dist_error(&e) {
                    failure.borrow_mut().get_or_insert(d.clone());
                }
                return Err(e.into());
            }
        };
        let writes_checkpoints =
            elect_checkpoint_writer(topo.coll.as_mut(), plan.dist.checkpoint_io, &ckpt_root)?;
        let resume_src = resume_dir.clone();
        if let Some(dir) = resume_dir {
            let saved = read_checkpoint_state(&dir)?;
            let mut validated = saved.clone();
            validated.state_identity =
                checked_generation_state_identity(&saved.state_identity, &plan.state_identity())?;
            check_resume(&validated, &plan, &dataset_fingerprint, &base_identity)?;
            let payload = read_checkpoint_members(&dir, &saved, &device, &state_device)?;
            let core_keys: Vec<&String> = params
                .keys()
                .filter(|k| !k.starts_with(PROJECTOR_PREFIX))
                .collect();
            if payload.trainable.len() != core_keys.len()
                || core_keys
                    .iter()
                    .any(|k| !payload.trainable.contains_key(*k))
            {
                return Err(Error::Msg(
                    "iris resume: the checkpoint's trainable tensors do not match this run".into(),
                ));
            }
            let set = |var: &Var, full: &Tensor, topo: &Topology| -> Result<()> {
                let t = topo.shard_of(&full.to_dtype(DType::F32)?)?;
                if t.dims() != var.as_tensor().dims() {
                    return Err(Error::Msg(format!(
                        "iris resume: checkpoint tensor is {:?}, this run's is {:?}",
                        t.dims(),
                        var.as_tensor().dims()
                    )));
                }
                if t.elem_count() > 0 {
                    var.set(&t)?;
                }
                Ok(())
            };
            for (k, v) in &payload.trainable {
                set(&params[k], v, &topo)?;
            }
            let projector_carries = plan.repa.as_ref().is_some_and(|r| {
                saved.repa_projector.as_deref() == Some(r.projector_identity().as_str())
            });
            if projector_carries {
                let pj = payload.projector.as_ref().ok_or_else(|| {
                    Error::Msg("iris resume: the checkpoint names a projector it lacks".into())
                })?;
                for (k, v) in pj {
                    set(&params[k], v, &topo)?;
                }
            }
            if let Some(e) = ema.as_mut() {
                let saved_ema = payload.ema.as_ref().ok_or_else(|| {
                    Error::Msg("iris resume: the checkpoint carries no EMA".into())
                })?;
                for (k, v) in e.iter_mut() {
                    let s = saved_ema
                        .get(k)
                        .ok_or_else(|| Error::Msg(format!("iris resume: the EMA lacks {k}")))?;
                    let sharded_ema = topo.shard_of(&s.to_dtype(DType::F32)?)?;
                    *v = if sharded_ema.device().same_device(&state_device) {
                        sharded_ema
                    } else {
                        sharded_ema.to_device(&state_device)?
                    };
                }
            }
            let mut slots: HashMap<String, Tensor> = HashMap::new();
            for (name, v) in &payload.optimizer {
                if name == "__t" {
                    slots.insert(name.clone(), v.clone());
                    continue;
                }
                let key = name.split("::").next().unwrap_or(name);
                if key.starts_with(PROJECTOR_PREFIX) && !projector_carries {
                    continue;
                }
                slots.insert(name.clone(), topo.shard_of(v)?);
            }
            if !projector_carries {
                for (name, v) in opt.state_tensors()? {
                    if name.starts_with(PROJECTOR_PREFIX) {
                        slots.insert(name, v);
                    }
                }
            }
            opt.load_state(&slots)?;
            step = saved.step;
            sched_step = saved.scheduler_step;
            lr = if plan.override_lr_on_resume {
                plan.optimizer.lr
            } else {
                saved.lr
            };
            nan_count = saved.nan_count;
            last_loss = saved.last_loss;
            if let (Some(s), Some(g)) = (scaler.as_mut(), saved.grad_scaler.as_ref()) {
                *s = g.clone();
            }
            let position = match plan.resume_data_policy {
                ResumeDataPolicy::NewPhase => {
                    eprintln!(
                        "iris training: resume_data_policy=new_phase: retained checkpoint step {} \
                         and model/EMA/optimizer/scheduler state; starting the current dataset at \
                         epoch 1 with zero consumed batches",
                        saved.step
                    );
                    pipeline.fresh_position()?
                }
                ResumeDataPolicy::Exact => match &saved.data_position {
                    Some(p) => p.clone(),
                    None => {
                        let (batch, _) = saved.legacy_batch().ok_or_else(|| {
                            Error::Msg(
                                "iris resume: the checkpoint has neither a data_position nor a \
                                 legacy batch identity; resume_data_policy new_phase starts the \
                                 current dataset fresh"
                                    .into(),
                            )
                        })?;
                        pipeline.legacy_position(saved.epoch, saved.batches_consumed, batch)?
                    }
                },
            };
            first_epoch = position
                .get("epoch")
                .and_then(JsonValue::as_u64)
                .unwrap_or(1) as u32;
            resume_position = Some(position);
        }
        // sc-25690: the root's checkpoints that are not this run's lineage move aside before its
        // first publish, and only once the resume source was validated and loaded (a refused
        // resume leaves the root as it was).
        if writes_checkpoints {
            retire_foreign_checkpoints(&ckpt_root, resume_src.as_deref())?;
        }
        if plan.dist.world.world_size > 1 {
            topo.coll.barrier("checkpoint lineage")?;
        }
        let run = Self {
            plan,
            config,
            adaln_zero_init,
            model,
            extras,
            params,
            full: None,
            ema,
            opt,
            text,
            null,
            preview,
            preview_negative,
            pipeline,
            holdout_sizes,
            schedule,
            total_steps,
            ckpt_root,
            base_identity,
            dataset_fingerprint,
            repa_source,
            topo,
            scaler,
            step,
            sched_step,
            lr,
            nan_count,
            last_loss,
            first_epoch,
            resume_position,
            writes_checkpoints,
            log_window: Vec::new(),
        };
        if candle_gen::train::comparison::active_stage().is_some() {
            assert_eq!(run.step, 0, "comparison requires a pristine native run");
            assert_eq!(run.sched_step, 0, "comparison scheduler starts at zero");
            assert_eq!(
                run.plan.dist.world.world_size, 1,
                "comparison is one native rank"
            );
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner":"iris-generation-native-run", "step":run.step,
                "schedule_step":run.sched_step,"lr":run.lr,"nan_count":run.nan_count,
                "first_epoch":run.first_epoch,"resume_position":run.resume_position,
                "ema_present":run.ema.is_some(),"scaler_present":run.scaler.is_some(),
                "data_seed":req.config.seed,"factory":"Run::prepare/fresh native DataPipeline"
            }));
            candle_gen::train::comparison::record_initial_tensors(
                "iris-generation-params",
                run.params
                    .iter()
                    .map(|(name, var)| (name.as_str(), var.as_tensor())),
            )?;
            let slots = run.opt.state_tensors()?;
            candle_gen::train::comparison::record_initial_tensors(
                "iris-generation-optimizer",
                slots.iter().map(|(name, tensor)| (name.as_str(), tensor)),
            )?;
            if let Some(ema) = &run.ema {
                candle_gen::train::comparison::record_initial_tensors(
                    "iris-generation-ema",
                    ema.iter().map(|(name, tensor)| (name.as_str(), tensor)),
                )?;
            }
        }
        if run.topo.is_main() {
            run.write_metrics_header()?;
        }
        Ok(run)
    }

    fn write_metrics_header(&self) -> Result<()> {
        Ok(holdout_contract::append_metrics(
            &self.ckpt_root,
            &json!({
                "kind": "run",
                "trainer": TRAINER_ID,
                "backend": BACKEND,
                "run_name": self.plan.run_name,
                "tracking": self.plan.tracking,
                "stage": self.plan.stage,
                "parent_stage": self.plan.parent_stage,
                "shape_policy": self.plan.shape_policy_id,
                "activation_checkpointing": self.plan.ac.name(),
                "text_conditioning": self.plan.text_conditioning.as_str(),
                "text_encoder_resident": self.text.is_encoder_resident(),
                "repa_conditioning": self.plan.repa_conditioning.as_str(),
                "repa_teacher_resident": self.repa_source.is_teacher_resident(),
                "repa_cached_items": self.repa_source.cached_items(),
                "optimizer_offload": self.plan.optimizer_offload.as_str(),
                "optimizer_offloaded_to_cpu": self.opt.offload() == OptimizerOffload::Cpu
                    && self.opt.all_states_on_cpu(),
                "ema_offloaded_to_cpu": self.plan.optimizer_offload == OptimizerOffload::Cpu
                    && self
                        .ema
                        .as_ref()
                        .is_some_and(|e| e.values().all(|t| t.device().is_cpu())),
                "repa": self.plan.repa.as_ref().map(|r| json!({
                    "variant": r.variant.as_str(), "weight": r.weight, "layer": r.layer,
                    "teacher": r.teacher.entrypoint,
                })),
                "dist": self.plan.dist.identity(),
                "perf": self.plan.perf,
                "start_step": self.step,
            }),
        )?)
    }

    fn world(&self) -> usize {
        self.plan.dist.world.world_size
    }

    fn any(&mut self, flags: &mut [f64]) -> Result<()> {
        if self.world() > 1 {
            self.topo.reduce_scalars(flags, ReduceOp::Max)?;
        }
        Ok(())
    }

    /// The gathered (unsharded) parameters at `dist.param_dtype` (FSDP2's
    /// `MixedPrecisionPolicy(param_dtype)`; see the MLX twin).
    fn gather_forward(&mut self) -> Result<Tensors> {
        let full = self.topo.gather_map(&snapshot(&self.params))?;
        let dtype = match self.plan.dist.param_dtype {
            Precision::Fp32 => return Ok(full),
            Precision::Bf16 => DType::BF16,
            Precision::Fp16 => DType::F16,
        };
        full.into_iter()
            .map(|(k, v)| Ok((k, v.to_dtype(dtype)?.to_dtype(DType::F32)?)))
            .collect()
    }

    /// The forward's `Var`s: this rank's own (replicated), or the gathered full parameters of a
    /// sharded run (fresh `Var`s; kept for the window unless `reshard_after_forward`, kept across
    /// steps under `grad_op`).
    fn forward_params(&mut self) -> Result<Params> {
        if !self.plan.dist.sharded() {
            return Ok(self.params.clone());
        }
        if let Some(f) = &self.full {
            return Ok(f.clone());
        }
        let full = self.gather_forward()?;
        let full = vars(full.into_iter().collect())?;
        let keep =
            !self.plan.dist.sharding.shards_params() || !self.plan.dist.reshard_after_forward;
        if keep {
            self.full = Some(full.clone());
        }
        Ok(full)
    }

    /// Where optimizer states and EMA master weights live (`Device::Cpu` when offloaded).
    fn state_device(&self) -> Device {
        match self.plan.optimizer_offload {
            OptimizerOffload::None => self.model.device.clone(),
            OptimizerOffload::Cpu => Device::Cpu,
        }
    }

    /// The full current values (detached copies) of `which` core tensors, gathered under sharding.
    /// When `which == Ema` and EMA is CPU-offloaded, stays on `Device::Cpu` so export incurs zero
    /// discrete VRAM spike.
    fn selected_full(&mut self, which: WeightsSelect) -> Result<Tensors> {
        let (src, target_dev): (Tensors, Device) = match (which, &self.ema) {
            (WeightsSelect::Ema, Some(e)) => (e.clone(), self.state_device()),
            _ => (
                self.params
                    .iter()
                    .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
                    .collect(),
                self.model.device.clone(),
            ),
        };
        let full = if self.plan.dist.sharded() {
            self.topo.gather_map_on(&src, &target_dev)?
        } else {
            src
        };
        Ok(full
            .into_iter()
            .filter(|(k, _)| !k.starts_with(PROJECTOR_PREFIX))
            .collect())
    }

    fn batch(
        &mut self,
        req: &TrainingRequest,
        epoch: u32,
        position: usize,
        positions: &[usize],
    ) -> Result<(StepBatch, Option<RepaTargets>)> {
        let device = self.model.device.clone();
        let b = positions.len();
        let (h0, w0) = self.pipeline.sizes[positions[0]];
        let shape = self.pipeline.policy.target(h0, w0);
        let (hh, ww) = (shape.height, shape.width);
        let numel = 3 * hh * ww;
        let draws = draw_batch(
            batch_seed_rank(self.plan.seed, self.plan.dist.world.rank, epoch, position),
            b,
            numel,
            self.plan.text_dropout,
            self.plan.flow.sampler,
            self.plan.flow.num_train_timesteps,
        );
        let mut pixels = Vec::with_capacity(b * numel);
        let mut states = Vec::with_capacity(b);
        let mut masks = Vec::with_capacity(b);
        let mut item_indices = Vec::with_capacity(b);
        for (row, &pos) in positions.iter().enumerate() {
            let item_idx = self.pipeline.train[pos];
            item_indices.push(item_idx);
            let item = &req.items[item_idx];
            let img = preprocess_file_to_shape(&item.image_path, &self.pipeline.policy)?;
            if (img.height, img.width) != (hh, ww) {
                return Err(Error::Msg(format!(
                    "iris training: a shape batch mixed {}x{} into {hh}x{ww}",
                    img.height, img.width
                )));
            }
            pixels.extend_from_slice(&img.chw);
            let mut rng = HostRng::new(caption_seed(self.plan.seed, epoch, pos));
            let caption = select_caption(
                item,
                &self.plan.caption_field,
                &self.plan.caption_fields,
                &mut rng,
            )?;
            let enc = if draws.drop[row] {
                self.null.clone()
            } else {
                self.text.encode(&caption)?
            };
            states.push(enc.states.to_device(&device)?);
            masks.push(enc.mask);
        }
        let shape4 = (b, 3, hh, ww);
        let sigmas: Vec<f32> = draws
            .timestep_idx
            .iter()
            .map(|&t| self.schedule.sigmas[t])
            .collect();
        let times: Vec<f32> = draws
            .timestep_idx
            .iter()
            .map(|&t| self.schedule.model_times[t])
            .collect();
        let batch = StepBatch {
            x0: Tensor::from_vec(pixels, shape4, &device)?,
            noise: Tensor::from_vec(draws.noise, shape4, &device)?,
            sigma: Tensor::from_vec(sigmas, (b, 1, 1, 1), &device)?,
            t: Tensor::from_vec(times, b, &device)?,
            states: Tensor::cat(&states, 0)?,
            masks,
        };
        let targets = self.repa_targets(&batch.x0, (hh, ww), &item_indices)?;
        Ok((batch, targets))
    }

    fn repa_targets(
        &self,
        x0: &Tensor,
        size: (usize, usize),
        item_indices: &[usize],
    ) -> Result<Option<RepaTargets>> {
        let Some(plan) = &self.plan.repa else {
            return Ok(None);
        };
        let p = self.config.model.patch_size;
        let student_grid = (size.0 / p, size.1 / p);
        let teacher_grid = plan.teacher_grid(student_grid);
        if let Some(teacher) = &self.repa_source.teacher {
            let mut t = teacher.tokens(x0, teacher_grid)?;
            if plan.variant == gen_core_iris::train::repa::RepaVariant::Irepa {
                t = spatial_normalize(&t, plan.spatial_norm_gamma)?;
            }
            return Ok(Some(RepaTargets {
                teacher: t.detach(),
                student_grid,
                teacher_grid,
            }));
        }
        let mut rows = Vec::with_capacity(item_indices.len());
        for &item_idx in item_indices {
            let cached = self.repa_source.memo.get(&item_idx).ok_or_else(|| {
                Error::Msg(format!(
                    "iris training: item {item_idx} is not in the REPA teacher cache"
                ))
            })?;
            if cached.student_grid != student_grid || cached.teacher_grid != teacher_grid {
                return Err(Error::Msg(format!(
                    "iris training: cached REPA grid {:?}/{:?} differs from batch {:?}/{:?}",
                    cached.student_grid, cached.teacher_grid, student_grid, teacher_grid
                )));
            }
            rows.push(cached.tokens.clone());
        }
        let stacked = Tensor::cat(&rows, 0)?.to_device(&self.model.device)?;
        Ok(Some(RepaTargets {
            teacher: stacked.detach(),
            student_grid,
            teacher_grid,
        }))
    }

    fn execute(
        mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<TrainingOutput> {
        let plan = self.plan.clone();
        let accum = plan.grad_accum;
        let max_epoch = plan.num_epochs.unwrap_or(u32::MAX);
        let first_step = self.step;
        let mut last_saved = if self.step > 0 { Some(self.step) } else { None };
        let mut window = Window::new(accum);
        let mut micro: u64 = 0;
        let mut boundary: Option<(u32, usize, usize, usize)> = None;
        let mut cancelled = false;
        let reached = |step: u64| plan.max_steps > 0 && step >= plan.max_steps as u64;
        let mut finished = reached(self.step);
        let mut epoch = self.first_epoch;
        let mut resume = self.resume_position.take();
        // sc-25690: the data position of a boundary is the walker's state of the pass that set
        // it. `begin_epoch` resets the walker, so a boundary carried into the next pass (a cancel
        // before its first step) saves the position captured when its pass ended.
        let mut walker_epoch = 0u32;
        let mut settled: Option<Settled> = None;
        while !finished && !cancelled && epoch <= max_epoch {
            let resumed_pass = resume.is_some();
            let skip = self.pipeline.begin_epoch(epoch, resume.take().as_ref())?;
            walker_epoch = epoch;
            if resumed_pass && self.pipeline.regroups() {
                let mut v = [self.pipeline.remaining_batches() as f64];
                self.topo.reduce_scalars(&mut v, ReduceOp::Min)?;
                self.pipeline.limit_remaining(v[0] as usize);
            }
            let batches = self.pipeline.batches();
            let mut plan_samples = 0usize;
            for (local_step, positions) in batches.iter().enumerate() {
                let mut cancel = [if req.cancel.is_cancelled() { 1.0 } else { 0.0 }];
                self.any(&mut cancel)?;
                if cancel[0] > 0.0 {
                    cancelled = true;
                    // The agreement decided: the cancel-save and export that follow wait for the
                    // writer however long its writes take (bounded by the transport timeout).
                    self.topo.coll.set_cancel_armed(false);
                    break;
                }
                candle_gen::train::profile::cohort_begin_step(&self.topo.device)?;
                let position = skip + local_step;
                plan_samples += positions.len();
                let (batch, targets) = self.batch(req, epoch, position, positions)?;
                let samples = batch.masks.len();
                micro += 1;
                let sync = micro.is_multiple_of(accum as u64);
                let scale = self.scaler.as_ref().map(|s| s.scale).unwrap_or(1.0) as f32;
                let fwd = self.forward_params()?;
                let (flow, repa, grads) = loss_and_grads_ext(
                    &self.model,
                    &fwd,
                    &batch,
                    &plan.flow,
                    &self.extras,
                    targets.as_ref(),
                    scale / accum as f32,
                )?;
                drop(fwd);
                if self.plan.dist.sharded()
                    && self.plan.dist.sharding.shards_params()
                    && self.plan.dist.reshard_after_forward
                {
                    self.full = None;
                }
                drop(batch);
                let total = flow as f64
                    + plan.repa.as_ref().map(|r| r.weight).unwrap_or(0.0)
                        * repa.unwrap_or(0.0) as f64;
                let mut bad = [if !plan.lazy_sync && !total.is_finite() {
                    1.0
                } else {
                    0.0
                }];
                self.any(&mut bad)?;
                if bad[0] > 0.0 {
                    self.nan_count += 1;
                    eprintln!(
                        "iris training: non-finite loss at step {} ({}/{})",
                        self.step, self.nan_count, plan.nan_loss_tolerance
                    );
                    if self.nan_count > plan.nan_loss_tolerance {
                        return Err(Error::Msg(format!(
                            "iris training: loss was non-finite {} times; aborting",
                            self.nan_count
                        )));
                    }
                    window.discard();
                    continue;
                }
                window.add(grads, flow, repa, samples)?;
                if !sync {
                    continue;
                }
                let lr_now = self.lr * plan.lr_factor_at(self.sched_step, self.total_steps);
                match self.close_window(&mut window, lr_now)? {
                    WindowOutcome::Empty => continue,
                    WindowOutcome::NonFinite => {
                        self.nan_count += 1;
                        eprintln!(
                            "iris training: non-finite grad norm at step {} ({}/{})",
                            self.step, self.nan_count, plan.nan_loss_tolerance
                        );
                        if self.nan_count > plan.nan_loss_tolerance {
                            return Err(Error::Msg(format!(
                                "iris training: grads were non-finite {} times; aborting",
                                self.nan_count
                            )));
                        }
                        continue;
                    }
                    WindowOutcome::Stepped {
                        norm,
                        flow,
                        repa,
                        skipped_by_scaler,
                    } => {
                        if !skipped_by_scaler {
                            self.sched_step += plan.scheduler_world();
                        }
                        self.step += 1;
                        self.last_loss = flow;
                        boundary = Some((epoch, position + 1, local_step + 1, plan_samples));
                        self.log_step(flow, repa, norm, lr_now, epoch)?;
                    }
                }
                on_progress(TrainingProgress::Training {
                    step: self.micro_step(),
                    total: (self.total_steps * accum as u64) as u32,
                    loss: self.last_loss as f32,
                });
                if plan.save_every > 0 && self.step.is_multiple_of(plan.save_every as u64) {
                    let b = boundary.expect("stepped");
                    let position = self.position_at(b, walker_epoch, &settled)?;
                    self.save_checkpoint(b, position)?;
                    last_saved = Some(self.step);
                    on_progress(TrainingProgress::Checkpoint {
                        step: self.micro_step(),
                    });
                }
                let preview_due = plan.preview.every > 0
                    && (self.step.is_multiple_of(plan.preview.every as u64)
                        || (plan.preview_at_step_one && self.step == 1));
                if preview_due {
                    candle_gen::train::policy::without_production_profile(|| {
                        self.render_previews(req, on_progress)
                    })?;
                }
                if plan.holdout.every > 0
                    && !self.pipeline.holdout.is_empty()
                    && self.step.is_multiple_of(plan.holdout.every as u64)
                {
                    self.validate_holdout(req)?;
                }
                if reached(self.step) {
                    finished = true;
                    break;
                }
            }
            if finished || cancelled {
                break;
            }
            if let Some(b) = boundary.filter(|b| b.0 == walker_epoch) {
                let position = self.pipeline.data_position(b.0, b.1, b.2, b.3)?;
                settled = Some(Settled {
                    boundary: b,
                    position,
                });
            }
            if plan.save_every_epochs > 0
                && (epoch.is_multiple_of(plan.save_every_epochs) || Some(epoch) == plan.num_epochs)
                && last_saved != Some(self.step)
            {
                if let Some(b) = boundary {
                    let position = self.position_at(b, walker_epoch, &settled)?;
                    self.save_checkpoint(b, position)?;
                    last_saved = Some(self.step);
                    on_progress(TrainingProgress::Checkpoint {
                        step: self.micro_step(),
                    });
                }
            }
            epoch += 1;
        }
        if cancelled && self.step == first_step {
            return Err(Error::Canceled);
        }
        if last_saved != Some(self.step) && self.step > 0 {
            if let Some(b) = boundary {
                let position = self.position_at(b, walker_epoch, &settled)?;
                self.save_checkpoint(b, position)?;
                on_progress(TrainingProgress::Checkpoint {
                    step: self.micro_step(),
                });
            }
        }
        on_progress(TrainingProgress::Saving);
        let path = self.export(req)?;
        Ok(TrainingOutput {
            adapter_path: path,
            steps: self.micro_step(),
            final_loss: self.last_loss as f32,
        })
    }

    fn close_window(&mut self, window: &mut Window, lr: f64) -> Result<WindowOutcome> {
        let plan = self.plan.clone();
        let Some((grads, flow_sum, repa_sum, samples)) = window.take() else {
            return Ok(WindowOutcome::Empty);
        };
        let mut logs = [flow_sum, repa_sum, samples as f64];
        if self.world() > 1 {
            self.topo.reduce_scalars(&mut logs, ReduceOp::Sum)?;
        }
        let flow = logs[0] / logs[2].max(1.0);
        let repa = plan.repa.as_ref().map(|_| logs[1] / logs[2].max(1.0));
        let grads: Tensors = grads
            .into_iter()
            .filter(|(k, _)| self.opt.is_trained(k))
            .collect();
        let mut grads = self.topo.reduce_grads(grads)?;
        if let Some(s) = &self.scaler {
            let inv = 1.0 / s.scale;
            for g in grads.values_mut() {
                *g = mul_s(&g.to_dtype(DType::F32)?, inv)?;
            }
        }
        if plan.log_block_grad_norms && self.topo.is_main() {
            self.log_block_norms(&grads)?;
        }
        // The norm alone: `clip_grads` would also build a second, scaled gradient map (one more
        // backbone in f32) only to drop it (sc-25690).
        let local_norm = grad_norm(&grads)?;
        let norm = self.topo.global_sq_norm(local_norm * local_norm)?.sqrt();
        if plan.lazy_sync && !norm.is_finite() {
            return Ok(WindowOutcome::NonFinite);
        }
        let found_inf = !norm.is_finite();
        if found_inf && self.scaler.is_none() {
            eprintln!(
                "iris training: non-finite gradient norm at step {} with a finite loss",
                self.step
            );
        }
        let coef = contract::clip_coefficient(plan.gradient_clip, norm);
        for g in grads.values_mut() {
            *g = mul_s(&g.to_dtype(DType::F32)?, coef)?;
        }
        if let (Some(ema), Some(decay)) = (self.ema.as_mut(), plan.ema) {
            ema_update(ema, &self.params, decay)?;
        }
        let skipped = found_inf && self.scaler.is_some();
        if !skipped {
            let cohort_vars = cohort_before_named_update(&self.params, &grads, &self.opt)?;
            if plan.dist.sharded() {
                let Self {
                    opt, params, topo, ..
                } = self;
                let mut seam = ShardMuon { topo };
                opt.step_sharded(params, &grads, lr, Some(&mut seam))?;
            } else {
                self.opt.step(&self.params, &grads, lr)?;
            }
            candle_gen::train::profile::cohort_after_update();
            candle_gen::train::profile::cohort_end_step(
                &self.topo.device,
                flow as f32,
                &cohort_vars,
                "iris-generation",
            )?;
        }
        if let Some(s) = self.scaler.as_mut() {
            s.update(found_inf);
        }
        self.full = None;
        if plan.dist.sharded() && !plan.dist.sharding.shards_params() {
            let full = self.gather_forward()?;
            self.full = Some(vars(full.into_iter().collect())?);
        }
        Ok(WindowOutcome::Stepped {
            norm,
            flow,
            repa,
            skipped_by_scaler: skipped,
        })
    }

    fn log_step(
        &mut self,
        flow: f64,
        repa: Option<f64>,
        norm: f64,
        lr: f64,
        epoch: u32,
    ) -> Result<()> {
        self.log_window.push(flow);
        let every = self.plan.log_every.max(1) as u64;
        if !self.topo.is_main() || !self.step.is_multiple_of(every) {
            return Ok(());
        }
        let mean = self.log_window.iter().sum::<f64>() / self.log_window.len().max(1) as f64;
        self.log_window.clear();
        let mut rec = json!({
            "kind": "step", "step": self.step, "epoch": epoch, "loss": mean,
            "loss/flow": flow, "grad_norm": norm, "lr": lr,
        });
        if let (Some(r), Some(plan)) = (repa, &self.plan.repa) {
            let o = rec.as_object_mut().expect("object");
            o.insert("loss/repa_raw".into(), json!(r));
            o.insert("loss/repa_weighted".into(), json!(plan.weight * r));
            o.insert("loss/total".into(), json!(flow + plan.weight * r));
        }
        if let Some(s) = &self.scaler {
            rec.as_object_mut()
                .expect("object")
                .insert("loss_scale".into(), json!(s.scale));
        }
        eprintln!(
            "iris training: epoch {epoch} | step {}/{} | loss {mean:.4} | grad {norm:.3} | lr {lr:.3e}",
            self.step, self.total_steps
        );
        Ok(holdout_contract::append_metrics(&self.ckpt_root, &rec)?)
    }

    fn log_block_norms(&self, grads: &Tensors) -> Result<()> {
        let mut groups: std::collections::BTreeMap<String, f64> = Default::default();
        for (k, g) in grads {
            let v = to_host(g)?;
            *groups.entry(grad_group(k)).or_insert(0.0) +=
                v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        }
        let mut rec = serde_json::Map::new();
        rec.insert("kind".into(), json!("grad_norms"));
        rec.insert("step".into(), json!(self.step + 1));
        for (k, v) in groups {
            rec.insert(format!("grad/{k}"), json!(v.sqrt()));
        }
        Ok(holdout_contract::append_metrics(
            &self.ckpt_root,
            &JsonValue::Object(rec),
        )?)
    }

    fn validate_holdout(&mut self, req: &TrainingRequest) -> Result<()> {
        let plan = self.plan.clone();
        let device = self.model.device.clone();
        let batches = self
            .pipeline
            .holdout_batches(&self.holdout_sizes, plan.holdout.samples)?;
        let weights = self.selected_full(WeightsSelect::Raw)?;
        let dit = self.model.dit(&weights)?;
        let n = plan.flow.num_train_timesteps;
        let mut sums = ValSums::default();
        for positions in batches {
            let (h0, w0) = self.holdout_sizes[positions[0]];
            let shape = self.pipeline.policy.target(h0, w0);
            let (hh, ww) = (shape.height, shape.width);
            let numel = 3 * hh * ww;
            let b = positions.len();
            let mut pixels = Vec::with_capacity(b * numel);
            let mut noise = Vec::with_capacity(b * numel);
            let mut states = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut t_idx = Vec::with_capacity(b);
            for &k in &positions {
                let item = &req.items[self.pipeline.holdout[k]];
                let img = preprocess_file_to_shape(&item.image_path, &self.pipeline.policy)?;
                pixels.extend_from_slice(&img.chw);
                noise.extend(holdout_contract::grid_noise(k, numel));
                t_idx.push(holdout_contract::grid_timestep(k, n));
                let mut rng = HostRng::new(caption_seed(0, 0, k));
                let caption =
                    select_caption(item, &plan.caption_field, &plan.caption_fields, &mut rng)?;
                let enc = self.text.encode(&caption)?;
                states.push(enc.states.to_device(&device)?);
                masks.push(enc.mask);
            }
            let shape4 = (b, 3, hh, ww);
            let sig: Vec<f32> = t_idx.iter().map(|&t| self.schedule.sigmas[t]).collect();
            let tim: Vec<f32> = t_idx
                .iter()
                .map(|&t| self.schedule.model_times[t])
                .collect();
            let batch = StepBatch {
                x0: Tensor::from_vec(pixels, shape4, &device)?,
                noise: Tensor::from_vec(noise, shape4, &device)?,
                sigma: Tensor::from_vec(sig, (b, 1, 1, 1), &device)?,
                t: Tensor::from_vec(tim, b, &device)?,
                states: Tensor::cat(&states, 0)?,
                masks,
            };
            let losses = to_host(&flow_loss_per_sample(&dit, &batch, &plan.flow)?)?;
            for (l, t) in losses.iter().zip(&t_idx) {
                sums.add(*l as f64, *t, n);
            }
        }
        drop(dit);
        let mut flat: Vec<f64> = sums
            .sums
            .iter()
            .chain(sums.counts.iter())
            .copied()
            .collect();
        if self.world() > 1 {
            self.topo.reduce_scalars(&mut flat, ReduceOp::Sum)?;
        }
        let total = ValSums {
            sums: flat[..5].try_into().expect("5"),
            counts: flat[5..].try_into().expect("5"),
        };
        if self.topo.is_main() {
            let logs = total.logs();
            eprintln!(
                "iris training: val @ {}: {}",
                self.step,
                logs.iter()
                    .map(|(k, v)| format!("{}={v:.4}", k.rsplit('/').next().unwrap_or(k)))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            holdout_contract::append_metrics(&self.ckpt_root, &total.record(self.step))?;
        }
        Ok(())
    }

    fn micro_step(&self) -> u32 {
        (self.step * self.plan.grad_accum as u64) as u32
    }

    /// The data position of boundary `b` (sc-25690): read from the walker while it still walks
    /// `b`'s pass (`walker_epoch`), else the position `settled` when that pass ended.
    fn position_at(
        &mut self,
        b: (u32, usize, usize, usize),
        walker_epoch: u32,
        settled: &Option<Settled>,
    ) -> Result<JsonValue> {
        if b.0 == walker_epoch {
            return Ok(self.pipeline.data_position(b.0, b.1, b.2, b.3)?);
        }
        match settled {
            Some(s) if s.boundary == b => Ok(s.position.clone()),
            _ => Err(Error::Msg(format!(
                "iris checkpoint: no data position was captured for the boundary {b:?} of an \
                 ended pass"
            ))),
        }
    }

    fn state(&self, position: JsonValue, boundary: (u32, usize)) -> CheckpointState {
        CheckpointState {
            step: self.step,
            epoch: boundary.0,
            batches_consumed: boundary.1,
            scheduler_step: self.sched_step,
            lr: self.lr,
            nan_count: self.nan_count,
            last_loss: if self.last_loss.is_finite() {
                self.last_loss
            } else {
                0.0
            },
            artifact: self.plan.artifact.kind().into(),
            optimizer: self.plan.optimizer.kind.as_str().into(),
            ema_decay: self.plan.ema,
            seed: self.plan.seed,
            backend: BACKEND.into(),
            state_identity: candle_gen::train::policy::bind_state_identity(
                &self.plan.state_identity(),
                candle_gen::train::policy::active_profile(),
            ),
            data_identity: self.plan.data_identity(),
            dataset_fingerprint: self.dataset_fingerprint.clone(),
            base_identity: self.base_identity.clone(),
            task: gen_core_iris::IrisTask::Generation,
            stage: self.plan.stage.clone(),
            parent_stage: self.plan.parent_stage.clone(),
            data_position: Some(position),
            dist: Some(self.plan.dist.identity()),
            repa_projector: self.plan.repa.as_ref().map(RepaPlan::projector_identity),
            grad_scaler: self.scaler.clone(),
        }
    }

    /// Publish a checkpoint at an optimizer-step boundary, collectively (see the MLX twin).
    fn save_checkpoint(
        &mut self,
        b: (u32, usize, usize, usize),
        position: JsonValue,
    ) -> Result<()> {
        // The waits of a checkpoint are for its writer, not a stalled peer: a cancel arriving
        // while a large checkpoint is written must not end them (sc-25690).
        let armed = self.topo.coll.set_cancel_armed(false);
        let r = self.write_checkpoint(b, position);
        self.topo.coll.set_cancel_armed(armed);
        r
    }

    fn write_checkpoint(
        &mut self,
        b: (u32, usize, usize, usize),
        position: JsonValue,
    ) -> Result<()> {
        if self.topo.is_main() {
            gen_core_iris::train::dist::writer_test_delay();
        }
        let state = self.state(position, (b.0, b.1));
        let io = self.plan.dist.checkpoint_io;
        let world = self.plan.dist.world.clone();
        let state_json = serde_json::to_string_pretty(&state.to_json())
            .map_err(|e| Error::Msg(e.to_string()))?;
        if io == gen_core_iris::train::dist::CheckpointIo::Dcp {
            let staging = self.ckpt_root.join(format!(
                ".{}.dcp",
                gen_core_iris::train::checkpoint_dir_name(self.step)
            ));
            if world.rank == 0 {
                mkdir(&self.ckpt_root)?;
                if staging.exists() {
                    let _ = std::fs::remove_dir_all(&staging);
                }
                mkdir(&staging)?;
            }
            self.topo.coll.barrier("dcp staging")?;
            if world.rank < self.plan.dist.dp_shard.max(1) || !self.plan.dist.sharded() {
                let mut list: Vec<(String, Tensor)> = Vec::new();
                for (k, v) in &self.params {
                    list.push((format!("p::{k}"), v.as_tensor().detach()));
                }
                if let Some(e) = &self.ema {
                    for (k, v) in e {
                        list.push((format!("e::{k}"), v.clone()));
                    }
                }
                for (k, v) in self.opt.state_tensors()? {
                    list.push((format!("o::{k}"), v));
                }
                // Zero-row shards (more shards than rows) have nothing to write.
                list.retain(|(_, t)| t.elem_count() > 0);
                let path = staging.join(format!(
                    "shard_{:05}.safetensors",
                    self.plan.dist.shard_index()
                ));
                save_tensors(&path, &list)?;
            }
            self.topo.coll.barrier("dcp shards")?;
            if world.rank == 0 {
                contract::atomic_write(&staging.join(CKPT_STATE), state_json.as_bytes())?;
                publish_checkpoint(&self.ckpt_root, &staging, self.step)?;
                prune_checkpoints(
                    &self.ckpt_root,
                    self.plan.keep_last_checkpoints,
                    &self.plan.milestone_steps,
                )?;
            }
            self.topo.coll.barrier("dcp publish")?;
            return Ok(());
        }
        let raw: Tensors = self
            .params
            .iter()
            .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
            .collect();
        let params = if self.plan.dist.sharded() {
            self.topo.gather_map(&raw)?
        } else {
            raw
        };
        let state_device = self.state_device();
        let ema = match &self.ema {
            Some(e) if self.plan.dist.sharded() => Some(self.topo.gather_map_on(e, &state_device)?),
            other => other.clone(),
        };
        let mut opt_state: Vec<(String, Tensor)> = Vec::new();
        for (name, v) in self.opt.state_tensors()? {
            if name == "__t" || !self.plan.dist.sharded() {
                opt_state.push((name, v));
                continue;
            }
            let key = name.split("::").next().unwrap_or(&name).to_string();
            let full = self.topo.gather_full_on(&key, &v, &state_device)?;
            opt_state.push((name, full));
        }
        if self.writes_checkpoints {
            mkdir(&self.ckpt_root)?;
            let mut staging = checkpoint_staging_dir(&self.ckpt_root, self.step);
            if io == gen_core_iris::train::dist::CheckpointIo::PerNode {
                staging = staging.with_extension(format!("n{}", world.node_rank));
            }
            if staging.exists() {
                let _ = std::fs::remove_dir_all(&staging);
            }
            mkdir(&staging)?;
            let list = |pred: &dyn Fn(&str) -> bool| -> Vec<(String, Tensor)> {
                params
                    .iter()
                    .filter(|(k, _)| pred(k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            };
            save_tensors(
                &staging.join(CKPT_TRAINABLE),
                &list(&|k| !k.starts_with(PROJECTOR_PREFIX)),
            )?;
            let projector = list(&|k| k.starts_with(PROJECTOR_PREFIX));
            if !projector.is_empty() {
                save_tensors(&staging.join(CKPT_REPA), &projector)?;
            }
            if let Some(e) = &ema {
                let l: Vec<(String, Tensor)> =
                    e.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                save_tensors(&staging.join(CKPT_EMA), &l)?;
            }
            save_tensors(&staging.join(CKPT_OPTIMIZER), &opt_state)?;
            contract::atomic_write(&staging.join(CKPT_STATE), state_json.as_bytes())?;
            publish_checkpoint(&self.ckpt_root, &staging, self.step)?;
            prune_checkpoints(
                &self.ckpt_root,
                self.plan.keep_last_checkpoints,
                &self.plan.milestone_steps,
            )?;
        }
        if self.world() > 1 {
            self.topo.coll.barrier("checkpoint")?;
        }
        Ok(())
    }

    /// Write the final artifact; the main rank writes, every rank returns the same path.
    fn export(&mut self, req: &TrainingRequest) -> Result<PathBuf> {
        // As a checkpoint: the export's waits are for its writer (sc-25690).
        let armed = self.topo.coll.set_cancel_armed(false);
        let r = self.write_export(req);
        self.topo.coll.set_cancel_armed(armed);
        r
    }

    fn write_export(&mut self, req: &TrainingRequest) -> Result<PathBuf> {
        let which = self.plan.export_weights;
        let tensors = self.selected_full(which)?;
        let path = match &self.model.trainable {
            Trainable::Full => req
                .output_dir
                .join(file_stem(&req.file_name))
                .join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
            Trainable::Adapter { .. } => req.output_dir.join(&req.file_name),
        };
        if !self.topo.is_main() {
            self.topo.coll.barrier("export")?;
            return Ok(path);
        }
        gen_core_iris::train::dist::writer_test_delay();
        std::fs::create_dir_all(&req.output_dir)
            .map_err(|e| Error::Msg(format!("iris export: {}: {e}", req.output_dir.display())))?;
        match &self.model.trainable {
            Trainable::Full => {
                let dir = req.output_dir.join(file_stem(&req.file_name));
                let dtype = if self.plan.export_bf16 {
                    DType::BF16
                } else {
                    DType::F32
                };
                let mut list: Vec<(String, Tensor)> = Vec::with_capacity(tensors.len());
                for (k, v) in &tensors {
                    list.push((k.clone(), v.to_dtype(dtype)?));
                }
                let yaml = export_config_yaml(&self.config, &self.plan.flow, self.adaln_zero_init);
                let meta = full_model_metadata(which, self.step, &self.base_identity);
                // sc-25690: config + weights appear together or not at all.
                publish_export_dir(&dir, |stage: &Path| -> Result<()> {
                    contract::atomic_write(
                        &stage.join(gen_core_iris::BACKBONE_CONFIG_FILE),
                        yaml.as_bytes(),
                    )?;
                    save_safetensors_atomic(
                        &stage.join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
                        &list,
                        &meta,
                    )
                })?;
            }
            Trainable::Adapter { kind, targets, .. } => {
                let meta = AdapterMetadata {
                    network_type: match kind {
                        AdapterKind::Lora { .. } => "lora".into(),
                        AdapterKind::Lokr { .. } => "lokr".into(),
                    },
                    rank: kind.rank(),
                    alpha: kind.alpha(),
                    decompose_factor: match kind {
                        AdapterKind::Lokr { factor, .. } => Some(*factor),
                        AdapterKind::Lora { .. } => None,
                    },
                    weights: which,
                    steps: self.step,
                    base_identity: self.base_identity.clone(),
                    prediction: self.plan.flow.prediction,
                    shift: self.plan.flow.shift,
                    targets: targets.iter().map(|t| t.path.clone()).collect(),
                };
                let mut map = meta.to_map();
                if !req.trigger_words.is_empty() {
                    map.insert(
                        "triggerWords".into(),
                        serde_json::Value::from(req.trigger_words.clone()).to_string(),
                    );
                }
                save_safetensors_atomic(&path, &adapter_tensors(*kind, targets, &tensors)?, &map)?;
            }
        }
        if self.world() > 1 {
            self.topo.coll.barrier("export")?;
        }
        Ok(path)
    }

    fn render_previews(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<()> {
        let pv = self.plan.preview.clone();
        let weights = self.selected_full(pv.weights)?;
        if !self.topo.is_main() {
            return Ok(());
        }
        let weights = tensors_to_device(&weights, &self.model.device)?;
        let dit = self.model.dit(&weights)?;
        let total = self.preview.len() as u32;
        for (i, (prompt, enc)) in self.preview.iter().enumerate() {
            if req.cancel.is_cancelled() {
                return Ok(());
            }
            let image = render_preview(
                &dit,
                &self.plan,
                enc,
                self.preview_negative.as_ref(),
                pv.seed.wrapping_add(i as u64),
            )?;
            on_progress(TrainingProgress::Sample {
                step: self.micro_step(),
                index: i as u32 + 1,
                total,
                prompt: prompt.clone(),
                image,
            });
        }
        Ok(())
    }
}

/// One gradient-accumulation window of `Trainer.run` (accelerate's `accumulate`).
pub struct Window {
    accum: usize,
    grads: Option<Tensors>,
    loss_sum: f64,
    repa_sum: f64,
    samples: usize,
}

impl Window {
    pub fn new(accum: usize) -> Self {
        Self {
            accum: accum.max(1),
            grads: None,
            loss_sum: 0.0,
            repa_sum: 0.0,
            samples: 0,
        }
    }

    /// One micro-batch of `samples` rows: returns its (unscaled) loss.
    pub fn micro(
        &mut self,
        model: &TrainModel,
        params: &Params,
        batch: &StepBatch,
        obj: &contract::FlowObjective,
        samples: usize,
    ) -> Result<f32> {
        let (loss, grads) = loss_and_grads(model, params, batch, obj, 1.0 / self.accum as f32)?;
        if !loss.is_finite() {
            return Ok(loss);
        }
        self.add(grads, loss, None, samples)?;
        Ok(loss)
    }

    /// Accumulate one micro-batch's gradients and losses.
    pub fn add(
        &mut self,
        grads: Tensors,
        flow: f32,
        repa: Option<f32>,
        samples: usize,
    ) -> Result<()> {
        self.grads = Some(match self.grads.take() {
            None => grads,
            Some(mut acc) => {
                for (k, g) in grads {
                    let s = acc[&k].add(&g)?;
                    acc.insert(k, s);
                }
                acc
            }
        });
        self.loss_sum += flow as f64 * samples as f64;
        self.repa_sum += repa.unwrap_or(0.0) as f64 * samples as f64;
        self.samples += samples;
        Ok(())
    }

    pub fn discard(&mut self) {
        self.grads = None;
        self.loss_sum = 0.0;
        self.repa_sum = 0.0;
        self.samples = 0;
    }

    pub fn mean_loss(&self) -> f64 {
        self.loss_sum / self.samples.max(1) as f64
    }

    fn take(&mut self) -> Option<(Tensors, f64, f64, usize)> {
        let g = self.grads.take()?;
        let out = (g, self.loss_sum, self.repa_sum, self.samples);
        self.discard();
        Some(out)
    }

    /// Close the window at learning rate `lr`: clip → EMA → step.
    pub fn update(
        &mut self,
        params: &Params,
        ema: Option<(&mut Tensors, f64)>,
        opt: &mut IrisOptimizer,
        clip: f64,
        lr: f64,
    ) -> Result<Option<f64>> {
        let Some(grads) = self.grads.take() else {
            self.discard();
            return Ok(None);
        };
        self.discard();
        let grads: Tensors = grads
            .into_iter()
            .filter(|(k, _)| opt.is_trained(k))
            .collect();
        let (norm, grads) = clip_grads(grads, clip)?;
        if let Some((ema, decay)) = ema {
            ema_update(ema, params, decay)?;
        }
        opt.step(params, &grads, lr)?;
        Ok(Some(norm))
    }
}

/// One preview image (release sampler, order 2); see [`render_preview_with_order`].
#[allow(clippy::too_many_arguments)]
pub fn render_preview_with(
    dit: &IrisDiT,
    steps: usize,
    cfg_scale: f32,
    shift: f64,
    num_timesteps: usize,
    prediction: Prediction,
    size: usize,
    cond: (&Tensor, &[i32]),
    uncond: Option<(&Tensor, &[i32])>,
    seed: u64,
) -> Result<Image> {
    render_preview_with_order(
        dit,
        steps,
        gen_core_iris::DEFAULT_SOLVER_ORDER,
        cfg_scale,
        shift,
        num_timesteps,
        prediction,
        size,
        cond,
        uncond,
        seed,
    )
}

/// One preview image at solver `order` (`sample.order`; 1 = Euler, ≥ 2 = DPM-Solver++ 2M) from
/// `seed`'s noise (the provider's launch-portable CPU `StdRng`), through the provider's
/// prediction-aware solver.
#[allow(clippy::too_many_arguments)]
pub fn render_preview_with_order(
    dit: &IrisDiT,
    steps: usize,
    order: usize,
    cfg_scale: f32,
    shift: f64,
    num_timesteps: usize,
    prediction: Prediction,
    size: usize,
    cond: (&Tensor, &[i32]),
    uncond: Option<(&Tensor, &[i32])>,
    seed: u64,
) -> Result<Image> {
    let plan = gen_core_iris::dpm_solver_plan(steps, order.min(2), shift)?;
    let device = dit.device().clone();
    let channels = dit.config().in_channels;
    let z = crate::pipeline::noise(seed, channels, size as u32, size as u32, &device)?;
    let cond_states = cond.0.to_device(&device)?;
    let cond_mask = vec![cond.1.to_vec()];
    let cond_batch = TextBatch {
        states: &cond_states,
        mask: &cond_mask,
    };
    let cfg_states;
    let cfg_mask;
    let cfg_batch = match uncond {
        Some((u, um)) if cfg_scale != 1.0 => {
            cfg_states = Tensor::cat(&[&u.to_device(&device)?, &cond_states], 0)?;
            cfg_mask = vec![um.to_vec(), cond.1.to_vec()];
            Some(TextBatch {
                states: &cfg_states,
                mask: &cfg_mask,
            })
        }
        _ => None,
    };
    let never = CancelFlag::default();
    let x = sample(
        &z,
        &plan,
        prediction,
        &never,
        |x, step| {
            let t = step.model_time(num_timesteps);
            match &cfg_batch {
                Some(batch)
                    if gen_core_iris::cfg_active(
                        cfg_scale,
                        step.s,
                        gen_core_iris::DEFAULT_CFG_INTERVAL,
                    ) =>
                {
                    let xb = Tensor::cat(&[x, x], 0)?;
                    let tb = Tensor::new(&[t, t], &device)?;
                    let out = dit.forward(&xb, &tb, batch)?;
                    cfg_combine(&out.narrow(0, 0, 1)?, &out.narrow(0, 1, 1)?, cfg_scale)
                }
                _ => dit.forward(x, &Tensor::new(&[t], &device)?, &cond_batch),
            }
        },
        |_, _| {},
    )?;
    crate::pipeline::to_image(&x.clamp(-1f32, 1f32)?)
}

fn render_preview(
    dit: &IrisDiT,
    plan: &IrisTrainPlan,
    cond: &Encoded,
    negative: Option<&Encoded>,
    seed: u64,
) -> Result<Image> {
    let pv = &plan.preview;
    render_preview_with_order(
        dit,
        pv.steps,
        plan.preview_order,
        pv.cfg_scale,
        plan.flow.shift,
        plan.flow.num_train_timesteps,
        plan.flow.prediction,
        pv.size,
        (&cond.states, &cond.mask),
        negative.map(|n| (&n.states, n.mask.as_slice())),
        seed,
    )
}

/// Adapt the existing named Iris gradient map to the shared proof observer. Only
/// the optimizer-owned surface is expected; frozen named parameters stay absent.
/// No snapshots or gradient copies are made without the exact manual scope.
pub(crate) fn cohort_before_named_update(
    params: &optim::Params,
    grads: &optim::Tensors,
    opt: &optim::IrisOptimizer,
) -> Result<Vec<candle_gen::candle_core::Var>> {
    if !candle_gen::train::profile::cohort_active() {
        return Ok(Vec::new());
    }
    let mut observed = candle_gen::candle_core::backprop::GradStore::default();
    let mut vars = Vec::new();
    for (name, var) in params.iter().filter(|(name, _)| opt.is_trained(name)) {
        let grad = grads.get(name).ok_or_else(|| {
            Error::Msg(format!(
                "iris bounded proof: missing active gradient {name}"
            ))
        })?;
        observed.insert(var.as_tensor(), grad.clone());
        vars.push(var.clone());
    }
    candle_gen::train::profile::cohort_before_update(&observed, &vars)?;
    Ok(vars)
}

#[cfg(test)]
mod production_policy_metadata_tests {
    use super::*;
    use candle_gen::train::policy::{self, JobTrainingPolicy, TrainingProfile};

    #[test]
    fn generation_native_state_identity_preserves_old_and_binds_new_profile() {
        let mut req = TrainingRequest {
            items: vec![],
            config: Default::default(),
            output_dir: "unused-policy".into(),
            file_name: "adapter.safetensors".into(),
            trigger_words: vec![],
            cancel: Default::default(),
        };
        let id = trainer_descriptor().id;
        assert_eq!(id, "iris_3b");
        let job = JobTrainingPolicy::resolve(id, true, &req).unwrap();
        assert_eq!(job.profile(), TrainingProfile::WithoutE3);
        let identity = policy::bind_state_identity("private-training-config", job.profile());
        policy::with_job_policy(job, || {
            assert_eq!(
                checked_generation_state_identity(&identity, "private-training-config").unwrap(),
                "private-training-config"
            );
            // Same private state, different profile binding: the execution-profile refusal.
            let profile = checked_generation_state_identity(
                "private-training-config",
                "private-training-config",
            )
            .unwrap_err()
            .to_string();
            assert!(profile.contains("execution-profile identity"), "{profile}");
            assert!(!profile.contains("different state"), "{profile}");
            // A different private state (e.g. another adapter rank) is the contract's
            // "different state" refusal naming both private identities, whatever the binding.
            for saved in [identity.as_str(), "private-training-config"] {
                let state = checked_generation_state_identity(saved, "wrong-config")
                    .unwrap_err()
                    .to_string();
                assert!(
                    state.contains(
                        "different state (private-training-config) than this run (wrong-config)"
                    ),
                    "{state}"
                );
                assert!(state.contains("use load_from"), "{state}");
            }
        });
        let historical = job
            .with_native_resume_profile(
                policy::profile_from_state_identity("private-training-config").unwrap(),
            )
            .unwrap();
        policy::with_job_policy(historical, || {
            assert_eq!(
                checked_generation_state_identity(
                    "private-training-config",
                    "private-training-config"
                )
                .unwrap(),
                "private-training-config"
            )
        });
        let saved = job
            .with_native_resume_profile(policy::profile_from_state_identity(&identity).unwrap())
            .unwrap();
        assert_eq!(saved.profile(), TrainingProfile::WithoutE3);
        assert!(job
            .with_native_resume_profile(TrainingProfile::WithoutE1)
            .is_err());
        assert_eq!(
            job.for_unmeasured_mode().profile(),
            TrainingProfile::Current
        );
        req.config.full_finetune = true;
        assert_eq!(
            JobTrainingPolicy::resolve(id, true, &req)
                .unwrap()
                .profile(),
            TrainingProfile::Current
        );
        assert_eq!(
            JobTrainingPolicy::resolve(id, false, &req)
                .unwrap()
                .profile(),
            TrainingProfile::Current
        );
    }
}
