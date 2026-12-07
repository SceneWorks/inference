//! Native Candle **Iris-3B restoration training** (story sc-25688) — the twin of
//! `mlx_gen_iris::train::restore`: the paper's one-step restoration recipe (following HYPIR) over
//! the backend-neutral contract [`gen_core_iris::restoration_train`]. Generator windows train
//! `x̂ = x_lq − σ·v` on `λ₂·mse + λ_lpips·LPIPS + λ_gan·D_G`, critic windows train the
//! spectral-normalized head on the frozen OpenCLIP ConvNeXt-XXL trunk; one of each is a step. The
//! checkpoint, resume, export (the `upscaler/` layout, adapters merged) and positional randomness
//! are the MLX twin's, key for key.
//!
//! Every hyper-parameter comes from the request. The documented default request is
//! [`recipe_training_config`] — the paper's **full** fine-tune, AdamW at lr 1e-5 with weight decay
//! 0.01 for generator and critic, constant LR; a LoRA/LoKr adapter (HYPIR's own arm) trains only
//! when the request asks for one.
//!
//! [`gen_core_iris::restoration_train`]: gen_core_iris::restoration_train
//! [`recipe_training_config`]: gen_core_iris::restoration_train::recipe_training_config

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::{DType, Device, Tensor, Var};
use candle_gen::gen_core::train::{
    Trainer, TrainerDescriptor, TrainingOutput, TrainingProgress, TrainingRequest,
};
use candle_gen::gen_core::{self, LoadSpec, Modality};
use candle_gen::train::lora::reconstruct_lokr_delta;
use candle_gen::{CandleError as Error, Result};
use gen_core_iris::restoration::RestorationResources;
use gen_core_iris::train::lineage::{publish_export_dir, retire_foreign_checkpoints};
use gen_core_iris::train::{
    adapter_param_route, checkpoint_root, checkpoint_staging_dir, file_stem, full_param_route,
    latest_checkpoint, linear_paths_from_keys, lr_factor, mix_seed, prune_checkpoints,
    publish_checkpoint, DataWalk, HostRng, MixedPrecision, MuonAdjustLr, OptimizerKind,
    OptimizerOffload, OptimizerPlan, ParamRoute, ResumeDataPolicy, WeightsSelect, CKPT_EMA,
    CKPT_OPTIMIZER, CKPT_STATE, CKPT_TRAINABLE, TECHNIQUES,
};
use gen_core_iris::FAMILY;
use gen_core_iris::{
    restoration_train as contract,
    restoration_train::{
        base_identity, check_resume, critic_head_init, export_metadata, phase_of,
        read_checkpoint_state, training_pair, validate_item, write_export_sidecars, ConvNextConfig,
        LossWindow, Phase, RestoreArtifact, RestoreCheckpointState, RestoreTrainPlan,
        RestoreTrainResources, TrainPair, WindowClose, CKPT_CRITIC, CKPT_CRITIC_OPTIMIZER,
        CRITIC_HEAD_WIDTH, TRAINER_ID,
    },
};
use gen_core_train::{
    refuse_reference_control_model_options, refuse_trainer_load_overlays, validate_control_request,
    validate_edit_request, validate_full_finetune_request, validate_training_techniques,
};

use super::critic::{
    head_from_host, head_from_tensors, multilevel_loss, power_iteration, ConvNextTrunk, Critic,
    SpectralState,
};
use super::lpips::Lpips;
use super::model::{
    fnv, grads_under_ac, init_adapter, provider_dtype, save_safetensors_atomic, AdapterKind,
    AdapterTarget, TrainModel, Trainable,
};
use super::optim::{
    clip_grads, detached_copy_on, ema_update, mul_s, save_tensors, snapshot, tensors_to_device,
    IrisOptimizer, Params, Tensors,
};
use super::{check_backbone_keys, load_source, load_tensors, vars};
use crate::dit::{ForwardHooks, IrisDiT, NoHooks, TextBatch};

const BACKEND: &str = "candle";

/// Identity + capabilities of the Candle Iris restoration trainer.
pub fn trainer_descriptor() -> TrainerDescriptor {
    TrainerDescriptor {
        id: TRAINER_ID,
        family: FAMILY,
        backend: BACKEND,
        modality: Modality::Image,
        supports_lora: true,
        supports_lokr: true,
        supports_control: false,
        supports_full_finetune: true,
        max_reference_images: 0,
        techniques: TECHNIQUES,
    }
}

/// The frozen training-only networks of a run.
pub struct FrozenNets {
    pub lpips: Lpips,
    pub trunk: ConvNextTrunk,
    pub trunk_cfg: ConvNextConfig,
    pub head_width: usize,
}

/// Builds the frozen networks for a critic compute dtype on a device.
pub type NetsProvider = Box<dyn Fn(DType, &Device) -> Result<FrozenNets>>;

/// The resolved resources of a restoration training load.
pub struct IrisRestoreTrainer {
    descriptor: TrainerDescriptor,
    res: RestoreTrainResources,
    nets: NetsProvider,
    device: Device,
}

impl IrisRestoreTrainer {
    /// A trainer whose frozen networks come from `nets` (the miniature lifecycle tests).
    pub fn with_networks(res: RestoreTrainResources, nets: NetsProvider, device: Device) -> Self {
        Self {
            descriptor: trainer_descriptor(),
            res,
            nets,
            device,
        }
    }
}

fn pinned_networks(res: &RestoreTrainResources) -> NetsProvider {
    let (trunk, vgg, lin) = (
        res.critic_trunk.clone(),
        res.vgg16.clone(),
        res.lpips_lin.clone(),
    );
    Box::new(move |compute, device| {
        let trunk_cfg = ConvNextConfig::xxlarge();
        #[cfg(feature = "model-inference-proof")]
        if candle_gen::train::comparison::active_stage().is_some() {
            use contract::{CRITIC_TRUNK_RESOURCE, LPIPS_LIN_RESOURCE, VGG16_RESOURCE};
            let frozen_start = std::time::Instant::now();
            let names = trunk_cfg
                .tensor_shapes()
                .into_iter()
                .map(|(name, _)| name)
                .collect::<std::collections::BTreeSet<_>>();
            let trunk_map =
                super::frozen_cache::load("convnext", &trunk, &CRITIC_TRUNK_RESOURCE, &|name| {
                    names.contains(name)
                })?;
            let vgg_map = super::frozen_cache::load("vgg", &vgg, &VGG16_RESOURCE, &|name| {
                name.starts_with("features.")
            })?;
            let lin_map = super::frozen_cache::load("lpips", &lin, &LPIPS_LIN_RESOURCE, &|_| true)?;
            let native_start = std::time::Instant::now();
            let frozen = FrozenNets {
                trunk: ConvNextTrunk::from_map(&trunk_map, &trunk_cfg, compute, device)?,
                lpips: Lpips::from_maps(&vgg_map, &lin_map, contract::VGG16_WIDTHS, device)?,
                trunk_cfg,
                head_width: CRITIC_HEAD_WIDTH,
            };
            eprintln!("IRIS_COMPARISON_FROZEN_NATIVE_CONSTRUCTOR native_cast_transfer_seconds={} frozen_bootstrap_including_hash_decode_read_seconds={}",
                native_start.elapsed().as_secs_f64(), frozen_start.elapsed().as_secs_f64());
            return Ok(frozen);
        }
        Ok(FrozenNets {
            trunk: ConvNextTrunk::load(&trunk, &trunk_cfg, compute, device)?,
            lpips: Lpips::load(&vgg, &lin, device)?,
            trunk_cfg,
            head_width: CRITIC_HEAD_WIDTH,
        })
    })
}

/// Construct the trainer: `spec.weights` = the restoration export directory + the training-only
/// components ([`RestoreTrainResources::from_spec`]). Nothing heavy loads here.
pub fn load_trainer(spec: &LoadSpec) -> Result<Box<dyn Trainer>> {
    refuse_trainer_load_overlays(TRAINER_ID, spec)?;
    for (field, set) in [
        ("quantize", spec.quantize.is_some()),
        ("adapters", !spec.adapters.is_empty()),
        ("pid", spec.pid.is_some()),
    ] {
        if set {
            return Err(Error::Unsupported(format!(
                "{TRAINER_ID} trainer: LoadSpec::{field} is not supported"
            )));
        }
    }
    let res = RestoreTrainResources::from_spec(spec)?;
    let nets = pinned_networks(&res);
    Ok(Box::new(IrisRestoreTrainer::with_networks(
        res,
        nets,
        candle_gen::default_device()?,
    )))
}

candle_gen::register_trainer! {
    pub(crate) const REGISTRATION = trainer_descriptor => load_trainer
}

impl IrisRestoreTrainer {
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

    fn plan(&self, req: &TrainingRequest, linear_paths: &[String]) -> Result<RestoreTrainPlan> {
        Ok(RestoreTrainPlan::resolve(
            req,
            &self.res.export,
            linear_paths,
            self.res.parent.is_some(),
        )?)
    }
}

impl Trainer for IrisRestoreTrainer {
    fn descriptor(&self) -> &TrainerDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TrainingRequest) -> gen_core::Result<()> {
        self.floors(req)?;
        self.plan(req, &[])?;
        Ok(())
    }

    fn train(
        &mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> gen_core::Result<TrainingOutput> {
        self.floors(req)?;
        let plan = self.plan(req, &[])?;
        let policy = restore_training_policy(
            req,
            self.device.is_cuda(),
            &plan.artifact,
            plan.resume_from.as_deref(),
            plan.resume,
        )?;
        candle_gen::train::policy::with_job_policy(policy, || {
            let mut progress = |event| {
                candle_gen::train::policy::without_production_profile(|| on_progress(event))
            };
            Run::prepare(self, req, &mut progress).and_then(|run| run.execute(req, &mut progress))
        })
        .map_err(Into::into)
    }
}

// Header/profile resolution is CPU metadata only and precedes every model,
// optimizer, EMA (and restoration critic/SN) construction in Run::prepare.
fn restore_resume_directory(
    req: &TrainingRequest,
    resume_from: Option<&Path>,
    resume: bool,
) -> Result<Option<PathBuf>> {
    let root = checkpoint_root(&req.output_dir, &req.file_name);
    match (resume_from, resume) {
        (Some(path), _) => Ok(Some(if path.join(CKPT_STATE).is_file() {
            path.to_path_buf()
        } else {
            latest_checkpoint(path).ok_or_else(|| {
                Error::Msg(format!(
                    "iris restore resume: {} holds no complete checkpoint",
                    path.display()
                ))
            })?
        })),
        (None, true) => Ok(latest_checkpoint(&root)),
        (None, false) => Ok(None),
    }
}

fn restore_training_policy(
    req: &TrainingRequest,
    is_cuda: bool,
    artifact: &RestoreArtifact,
    resume_from: Option<&Path>,
    resume: bool,
) -> Result<candle_gen::train::policy::JobTrainingPolicy> {
    use candle_gen::train::policy::{profile_from_state_identity, JobTrainingPolicy};
    let mut policy = JobTrainingPolicy::resolve(TRAINER_ID, is_cuda, req)?;
    // Only the measured LoRA G+D recipe is eligible; never inherit a
    // generation profile or apply it to restoration Full/LoKr.
    if !matches!(artifact, RestoreArtifact::Lora { .. }) {
        policy = policy.for_unmeasured_mode();
    }
    if let Some(path) = restore_resume_directory(req, resume_from, resume)? {
        let saved = read_checkpoint_state(&path)?;
        policy = policy
            .with_native_resume_profile(profile_from_state_identity(&saved.state_identity)?)?;
    }
    Ok(policy)
}

fn checked_restore_state_identity(saved: &str, expected_private_state: &str) -> Result<String> {
    super::checked_bound_state_identity("iris restore resume", "", saved, expected_private_state)
}

fn adamw_plan(lr: f64, betas: (f64, f64), weight_decay: f64) -> OptimizerPlan {
    OptimizerPlan {
        kind: OptimizerKind::AdamW,
        base_lr: lr,
        lr,
        betas,
        weight_decay,
        muon_momentum: 0.0,
        muon_nesterov: false,
        muon_adjust_lr: MuonAdjustLr::None,
        auto_lr: "none".into(),
        base_batch_size: 1,
    }
}

/// The frozen networks and fixed tensors of a run.
pub struct Frozen {
    pub lpips: Lpips,
    pub critic: Critic,
    /// `[1, T, L, D]` empty-prompt states.
    pub states: Tensor,
    pub mask: Vec<i32>,
    pub model_time: f32,
    pub sigma: f32,
    pub device: Device,
}

/// One micro-batch.
pub struct PairBatch {
    pub lq: Tensor,
    pub gt: Tensor,
}

impl PairBatch {
    pub fn from_pairs(pairs: &[TrainPair], device: &Device) -> Result<Self> {
        let s = pairs[0].size;
        let b = pairs.len();
        let lq: Vec<f32> = pairs.iter().flat_map(|p| p.lq.iter().copied()).collect();
        let gt: Vec<f32> = pairs.iter().flat_map(|p| p.gt.iter().copied()).collect();
        Ok(Self {
            lq: Tensor::from_vec(lq, (b, 3, s, s), device)?,
            gt: Tensor::from_vec(gt, (b, 3, s, s), device)?,
        })
    }
}

impl Frozen {
    /// `x̂ = x_lq − σ·v(x_lq, σ·N, ∅)` (f32).
    pub fn restore(&self, dit: &IrisDiT, lq: &Tensor) -> Result<Tensor> {
        self.restore_hooked(dit, lq, &mut NoHooks)
    }

    /// [`restore`](Self::restore) with `hooks` around the generator's trunk and pixel blocks (the
    /// generator step's activation-checkpointing regions, sc-25690).
    pub fn restore_hooked(
        &self,
        dit: &IrisDiT,
        lq: &Tensor,
        hooks: &mut dyn ForwardHooks,
    ) -> Result<Tensor> {
        let b = lq.dim(0)?;
        let states = if b == 1 {
            self.states.clone()
        } else {
            Tensor::cat(&vec![self.states.clone(); b], 0)?
        };
        let masks = vec![self.mask.clone(); b];
        let t = Tensor::from_vec(vec![self.model_time; b], b, &self.device)?;
        let v = dit
            .forward_hooked(
                lq,
                &t,
                &TextBatch {
                    states: &states,
                    mask: &masks,
                },
                hooks,
            )?
            .to_dtype(DType::F32)?;
        Ok(lq.sub(&mul_s(&v, self.sigma as f64)?)?)
    }
}

/// The weighted Eq. 6 terms on `x̂` (critic in eval mode), each a scalar tensor.
pub fn generator_terms(
    frozen: &Frozen,
    plan: &RestoreTrainPlan,
    head: &Tensors,
    sn: &SpectralState,
    xhat: &Tensor,
    gt: &Tensor,
) -> Result<[Tensor; 3]> {
    let w = plan.weights;
    let zero = Tensor::new(0f32, &frozen.device)?;
    let l2 = mul_s(&xhat.sub(gt)?.sqr()?.mean_all()?, w.l2)?;
    let lpips = if w.lpips != 0.0 {
        mul_s(&frozen.lpips.distance(xhat, gt)?.mean_all()?, w.lpips)?
    } else {
        zero.clone()
    };
    let gan = if w.gan != 0.0 {
        mul_s(
            &frozen
                .critic
                .generator_term(head, sn, xhat, plan.gan_real_label)?
                .mean_all()?,
            w.gan,
        )?
    } else {
        zero
    };
    Ok([l2, lpips, gan])
}

/// One generator micro-batch: `[total, l2, lpips, gan]` and the gradient of `total · grad_scale`
/// over the trainable tensors (zero for a tensor the graph never reads).
#[allow(clippy::too_many_arguments)]
pub fn generator_grads(
    model: &TrainModel,
    params: &Params,
    frozen: &Frozen,
    plan: &RestoreTrainPlan,
    head: &Tensors,
    sn: &SpectralState,
    batch: &PairBatch,
    grad_scale: f32,
) -> Result<([f64; 4], Tensors)> {
    let (dit, free) = model.dit_pair(&snapshot(params), plan.ac.active())?;
    let mut terms = None;
    let grads = grads_under_ac(&dit, free.as_ref(), plan.ac, params, |hooks| {
        let xhat = frozen.restore_hooked(&dit, &batch.lq, hooks)?;
        let [l2, lp, gan] = generator_terms(frozen, plan, head, sn, &xhat, &batch.gt)?;
        let total = l2.add(&lp)?.add(&gan)?;
        let scaled = mul_s(&total, grad_scale as f64)?;
        let h =
            |t: &Tensor| -> Result<f64> { Ok(t.to_dtype(DType::F32)?.to_vec0::<f32>()? as f64) };
        terms = Some([h(&total)?, h(&l2)?, h(&lp)?, h(&gan)?]);
        Ok(scaled)
    })?;
    Ok((terms.expect("the loss closure ran"), grads))
}

/// One critic micro-batch: two power iterations (`D(y)` then `D(x̂)`), the loss, the gradient of
/// `loss · grad_scale` over the head, and the advanced spectral state.
pub fn critic_grads(
    frozen: &Frozen,
    plan: &RestoreTrainPlan,
    head: &Params,
    sn: &SpectralState,
    xhat: &Tensor,
    gt: &Tensor,
    grad_scale: f32,
) -> Result<(f64, Tensors, SpectralState)> {
    let cfg = &frozen.critic.head;
    let cur = snapshot(head);
    let sn1 = power_iteration(cfg, &cur, sn)?;
    let sn2 = power_iteration(cfg, &cur, &sn1)?;
    let real = multilevel_loss(&frozen.critic.logits(&cur, &sn1, gt)?, plan.gan_real_label)?;
    let fake = multilevel_loss(&frozen.critic.logits(&cur, &sn2, &xhat.detach())?, 0.0)?;
    let loss = real.mean_all()?.add(&fake.mean_all()?)?;
    let store = mul_s(&loss, grad_scale as f64)?.backward()?;
    let mut grads = Tensors::new();
    for (k, v) in head {
        let g = match store.get(v.as_tensor()) {
            Some(g) => g.detach(),
            None => v.as_tensor().zeros_like()?.detach(),
        };
        grads.insert(k.clone(), g);
    }
    Ok((loss.to_vec0::<f32>()? as f64, grads, sn2))
}

#[derive(Default)]
struct Accum {
    grads: Option<Tensors>,
}

impl Accum {
    fn add(&mut self, g: Tensors) -> Result<()> {
        self.grads = Some(match self.grads.take() {
            None => g,
            Some(mut acc) => {
                for (k, v) in g {
                    let s = acc[&k].add(&v)?;
                    acc.insert(k, s);
                }
                acc
            }
        });
        Ok(())
    }
}

/// The frozen networks, conditioning and fresh critic head of a run.
fn build_frozen(
    res: &RestoreTrainResources,
    plan: &RestoreTrainPlan,
    nets: &dyn Fn(DType, &Device) -> Result<FrozenNets>,
    device: &Device,
) -> Result<(Frozen, Params, SpectralState)> {
    let critic_compute = if plan.critic_bf16 {
        if device.is_cpu() {
            return Err(Error::Unsupported(format!(
                "{TRAINER_ID} trainer: critic_dtype bf16 needs a GPU device (Candle's CPU backend \
                 has no bf16 GEMM) — set model_options.{}.critic_dtype = \"fp32\"",
                contract::OPTIONS_KEY
            )));
        }
        DType::BF16
    } else {
        DType::F32
    };
    let FrozenNets {
        lpips,
        trunk,
        trunk_cfg,
        head_width,
    } = nets(critic_compute, device)?;
    let head_cfg = trunk_cfg.head(head_width);
    let prompt = res.export.empty_prompt()?;
    let states = Tensor::from_vec(prompt.embeddings.clone(), prompt.shape.to_vec(), device)?;
    let frozen = Frozen {
        lpips,
        critic: Critic {
            trunk,
            head: head_cfg,
            compute: critic_compute,
        },
        states,
        mask: prompt.mask,
        model_time: plan.model_time,
        sigma: plan.sigma as f32,
        device: device.clone(),
    };
    let (head, sn) = head_from_host(&head_cfg, &critic_head_init(&head_cfg, plan.seed), device)?;
    Ok((frozen, head, sn))
}

/// The pieces of a full-fine-tune run at its initial state (tests driving the step functions).
pub fn miniature_parts(
    res: &RestoreTrainResources,
    plan: &RestoreTrainPlan,
    nets: NetsProvider,
    device: &Device,
) -> Result<(TrainModel, Params, Frozen, Params, SpectralState)> {
    let compute = match plan.mixed_precision {
        MixedPrecision::Bf16 => DType::BF16,
        MixedPrecision::Fp32 => DType::F32,
        // Only the generation plan resolves fp16 (sc-25689); this task's plan never does.
        MixedPrecision::Fp16 => {
            return Err(Error::Unsupported(
                "iris training: fp16 mixed precision is the generation trainer's".into(),
            ))
        }
    };
    let config = res.export.config();
    let source = load_source(&res.init_weights(plan.init), None, device)?;
    check_backbone_keys(&config.model, &source, "the generator weights")?;
    let (frozen, head, sn) = build_frozen(res, plan, nets.as_ref(), device)?;
    Ok((
        TrainModel {
            geometry: Default::default(),
            cfg: config.model.clone(),
            compute,
            device: device.clone(),
            trainable: Trainable::Full,
        },
        vars(source)?,
        frozen,
        head,
        sn,
    ))
}

/// PEFT `init_lora_weights="gaussian"`: `A ~ N(0, (1/r)²)` from the host stream (backend-portable).
fn gaussian_lora(
    params: &mut Params,
    targets: &[AdapterTarget],
    rank: usize,
    seed: u64,
    device: &Device,
) -> Result<()> {
    for t in targets {
        let k = format!("{}.lora_A.weight", t.path);
        let mut rng = HostRng::new(mix_seed(&[seed, fnv(&k)]));
        let data: Vec<f32> = rng
            .normals_f32(rank * t.in_f)
            .into_iter()
            .map(|v| v / rank as f32)
            .collect();
        params.insert(
            k,
            Var::from_tensor(&Tensor::from_vec(data, (rank, t.in_f), device)?)?,
        );
    }
    Ok(())
}

struct Run {
    plan: RestoreTrainPlan,
    model: TrainModel,
    params: Params,
    ema: Option<Tensors>,
    opt: IrisOptimizer,
    head: Params,
    sn: SpectralState,
    critic_opt: IrisOptimizer,
    frozen: Frozen,
    walk: DataWalk,
    total_steps: u64,
    ckpt_root: PathBuf,
    base_identity: String,
    dataset_fingerprint: String,
    export: RestorationResources,
    init_weights: PathBuf,
    device: Device,
    step: u64,
    sched_step: u64,
    lr: f64,
    lr_critic: f64,
    nan_count: u32,
    epoch: u32,
    pos: usize,
    losses: [f64; 5],
}

impl Run {
    fn prepare(
        trainer: &IrisRestoreTrainer,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<Self> {
        on_progress(TrainingProgress::Preparing);
        let res = &trainer.res;
        let device = trainer.device.clone();
        let config = res.export.config().clone();
        let pre = trainer.plan(req, &[])?;
        let compute = match pre.mixed_precision {
            MixedPrecision::Bf16 => DType::BF16,
            MixedPrecision::Fp32 => DType::F32,
            // Only the generation plan resolves fp16 (sc-25689); this task's plan never does.
            MixedPrecision::Fp16 => {
                return Err(Error::Unsupported(
                    "iris training: fp16 mixed precision is the generation trainer's".into(),
                ))
            }
        };
        for (i, item) in req.items.iter().enumerate() {
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            validate_item(item, &pre)?;
            on_progress(TrainingProgress::Caching {
                current: i as u32 + 1,
                total: req.items.len() as u32,
            });
        }
        on_progress(TrainingProgress::LoadingModel);
        let init_weights = res.init_weights(pre.init);
        let adapter_compute = (!req.config.full_finetune).then_some(compute);
        let source = load_source(&init_weights, adapter_compute, &device)?;
        check_backbone_keys(&config.model, &source, "the generator weights")?;
        let shapes = gen_core_iris::train::backbone_tensor_shapes(&config.model);
        let linear_paths =
            linear_paths_from_keys(shapes.iter().map(|(k, s)| (k.as_str(), s.len())));
        let plan = trainer.plan(req, &linear_paths)?;
        let base_identity = base_identity(&res.export, &init_weights)?;

        let (model, mut params) = match &plan.artifact {
            RestoreArtifact::Full => (
                TrainModel {
                    geometry: Default::default(),
                    cfg: config.model.clone(),
                    compute,
                    device: device.clone(),
                    trainable: Trainable::Full,
                },
                vars(source)?,
            ),
            art => {
                let (kind, paths) = match art {
                    RestoreArtifact::Lora {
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
                    RestoreArtifact::Lokr {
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
                    RestoreArtifact::Full => unreachable!(),
                };
                let targets: Vec<AdapterTarget> = paths
                    .iter()
                    .map(|p| {
                        let w = &source[&format!("{p}.weight")];
                        AdapterTarget {
                            path: p.clone(),
                            out_f: w.dims()[0],
                            in_f: w.dims()[1],
                        }
                    })
                    .collect();
                let mut base = HashMap::with_capacity(source.len());
                for (k, a) in source {
                    let a = provider_dtype(&k, &a, compute)?;
                    base.insert(k, a);
                }
                let mut params = init_adapter(kind, &targets, plan.seed, &device)?;
                if let (AdapterKind::Lora { rank, .. }, true) = (kind, plan.lora_gaussian_init) {
                    gaussian_lora(&mut params, &targets, rank, plan.seed, &device)?;
                }
                (
                    TrainModel {
                        geometry: Default::default(),
                        cfg: config.model.clone(),
                        compute,
                        device: device.clone(),
                        trainable: Trainable::Adapter {
                            kind,
                            targets,
                            packs: super::model::prepare_adapter_projection_packs(&mut base)?,
                            base,
                            host_blocks: None,
                        },
                    },
                    params,
                )
            }
        };
        let adapter_targets: HashMap<String, String> = match &model.trainable {
            Trainable::Adapter { kind, targets, .. } => targets
                .iter()
                .flat_map(|t| {
                    t.factor_keys(*kind)
                        .into_iter()
                        .map(|k| (k, t.path.clone()))
                })
                .collect(),
            Trainable::Full => HashMap::new(),
        };
        let g = &plan.generator;
        let cfg_model = config.model.clone();
        let state_device = match plan.optimizer_offload {
            OptimizerOffload::None => device.clone(),
            OptimizerOffload::Cpu => Device::Cpu,
        };
        let mut opt = IrisOptimizer::new_with_options(
            &adamw_plan(g.lr, g.betas, g.weight_decay),
            &params,
            plan.optimizer_offload,
            plan.optimizer_precision,
            |k, nd| match adapter_targets.get(k) {
                Some(t) => adapter_param_route(t, nd, OptimizerKind::AdamW),
                None => full_param_route(k, nd, OptimizerKind::AdamW, &cfg_model),
            },
        )?;
        let mut ema = match plan.ema {
            Some(_) => Some(detached_copy_on(&params, &state_device)?),
            None => None,
        };

        let (frozen, mut head, mut sn) = build_frozen(res, &plan, trainer.nets.as_ref(), &device)?;
        let head_cfg = frozen.critic.head;
        let c = &plan.critic;
        let mut critic_opt = IrisOptimizer::new_with_options(
            &adamw_plan(c.lr, c.betas, c.weight_decay),
            &head,
            plan.optimizer_offload,
            plan.optimizer_precision,
            |_, _| ParamRoute::AdamW,
        )?;

        let walk = DataWalk::new(req.items.len(), plan.batch_size)?;
        if let Some(w) = walk.unused_tail_warning() {
            eprintln!("{w}");
        }
        let total_steps = gen_core_iris::train::total_optimizer_steps(
            walk.batches_per_epoch(),
            plan.micro_per_step(),
            plan.num_epochs,
            plan.max_steps,
        );
        let ckpt_root = checkpoint_root(&req.output_dir, &req.file_name);
        let dataset_fingerprint = contract::dataset_fingerprint(req)?;

        let (mut step, mut sched_step, mut lr, mut lr_critic, mut nan_count, mut epoch, mut pos) = (
            0u64,
            0u64,
            plan.generator.lr,
            plan.critic.lr,
            0u32,
            1u32,
            0usize,
        );
        let mut losses = [f64::NAN; 5];
        let resume_dir = restore_resume_directory(req, plan.resume_from.as_deref(), plan.resume)?;
        let resume_src = resume_dir.clone();
        if let Some(dir) = resume_dir {
            let saved = read_checkpoint_state(&dir)?;
            // Normalize only a clone for the existing native contract checker;
            // retain the actual header/tag and every base/data/cursor identity.
            let mut compatible = saved.clone();
            compatible.state_identity =
                checked_restore_state_identity(&saved.state_identity, &plan.state_identity())?;
            check_resume(&compatible, &plan, &dataset_fingerprint, &base_identity)?;
            let restored = load_tensors(&dir.join(CKPT_TRAINABLE), &device)?;
            if restored.len() != params.len() || params.keys().any(|k| !restored.contains_key(k)) {
                return Err(Error::Msg(
                    "iris restore resume: the checkpoint's trainable tensors do not match this run"
                        .into(),
                ));
            }
            for (k, v) in &params {
                v.set(&restored[k])?;
            }
            if let Some(e) = ema.as_mut() {
                *e = load_tensors(&dir.join(CKPT_EMA), &state_device)?
                    .into_iter()
                    .collect();
            }
            opt.load_state(&load_tensors(&dir.join(CKPT_OPTIMIZER), &state_device)?)?;
            let critic = load_tensors(&dir.join(CKPT_CRITIC), &device)?;
            (head, sn) = head_from_tensors(&head_cfg, |k| critic.get(k).cloned())?;
            critic_opt.load_state(&load_tensors(
                &dir.join(CKPT_CRITIC_OPTIMIZER),
                &state_device,
            )?)?;
            step = saved.step;
            sched_step = saved.scheduler_step;
            lr = saved.lr;
            lr_critic = saved.lr_critic;
            nan_count = saved.nan_count;
            losses = saved.losses;
            if plan.resume_data_policy == ResumeDataPolicy::Exact {
                epoch = saved.epoch;
                pos = saved.batches_consumed;
            }
        }
        // sc-25690: the checkpoints under the root that are not this run's lineage move aside
        // before its first publish (retention and `latest` see only this run's) — once the resume
        // source was validated, so a refused resume leaves the root as it was.
        retire_foreign_checkpoints(&ckpt_root, resume_src.as_deref())?;
        if candle_gen::train::comparison::active_stage().is_some() {
            assert_eq!(step, 0, "comparison requires a pristine native run");
            assert_eq!(sched_step, 0, "comparison scheduler starts at zero");
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner":"iris-restoration-native-run","step":step,"schedule_step":sched_step,
                "lr":lr,"critic_lr":lr_critic,"nan_count":nan_count,"epoch":epoch,"position":pos,
                "total_native_steps":total_steps,"ema_present":ema.is_some(),"data_seed":req.config.seed,
                "factory":"Run::prepare/fresh native DataWalk"
            }));
            candle_gen::train::comparison::record_initial_tensors(
                "iris-restoration-params",
                params
                    .iter()
                    .map(|(name, var)| (name.as_str(), var.as_tensor())),
            )?;
            let slots = opt.state_tensors()?;
            candle_gen::train::comparison::record_initial_tensors(
                "iris-restoration-optimizer",
                slots.iter().map(|(name, tensor)| (name.as_str(), tensor)),
            )?;
            if let Some(ema) = &ema {
                candle_gen::train::comparison::record_initial_tensors(
                    "iris-restoration-ema",
                    ema.iter().map(|(name, tensor)| (name.as_str(), tensor)),
                )?;
            }
            candle_gen::train::comparison::record_initial_tensors(
                "iris-restoration-critic-head",
                head.iter()
                    .map(|(name, var)| (name.as_str(), var.as_tensor())),
            )?;
            let critic_slots = critic_opt.state_tensors()?;
            candle_gen::train::comparison::record_initial_tensors(
                "iris-restoration-critic-optimizer",
                critic_slots
                    .iter()
                    .map(|(name, tensor)| (name.as_str(), tensor)),
            )?;
            let spectral = sn
                .iter()
                .flat_map(|(name, (u, v))| {
                    [
                        (format!("{name}.weight_u"), u.clone()),
                        (format!("{name}.weight_v"), v.clone()),
                    ]
                })
                .collect::<Vec<_>>();
            candle_gen::train::comparison::record_initialization(&serde_json::json!({
                "owner":"iris-restoration-spectral-normalization",
                "tensor_count":spectral.len()
            }));
            if !spectral.is_empty() {
                candle_gen::train::comparison::record_initial_tensors(
                    "iris-restoration-spectral-normalization",
                    spectral
                        .iter()
                        .map(|(name, tensor)| (name.as_str(), tensor)),
                )?;
            }
        }
        let _ = &mut params;
        Ok(Self {
            plan,
            model,
            params,
            ema,
            opt,
            head,
            sn,
            critic_opt,
            frozen,
            walk,
            total_steps,
            ckpt_root,
            base_identity,
            dataset_fingerprint,
            export: res.export.clone(),
            init_weights,
            device,
            step,
            sched_step,
            lr,
            lr_critic,
            nan_count,
            epoch,
            pos,
            losses,
        })
    }

    fn batch(&self, req: &TrainingRequest, epoch: u32, pos: usize) -> Result<PairBatch> {
        let pairs = self
            .walk
            .batch(pos)
            .map(|i| training_pair(&req.items[i], &self.plan, epoch, i))
            .collect::<gen_core::Result<Vec<_>>>()?;
        PairBatch::from_pairs(&pairs, &self.device)
    }

    fn execute(
        mut self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<TrainingOutput> {
        let plan = self.plan.clone();
        let accum = plan.grad_accum;
        let per_step = plan.micro_per_step() as u64;
        let bpe = self.walk.batches_per_epoch();
        let max_epoch = plan.num_epochs.unwrap_or(u32::MAX);
        let first_step = self.step;
        let mut last_saved = (self.step > 0).then_some(self.step);
        let grad_scale = 1.0 / accum as f32;
        let mut batch_count: u64 = 0;
        let mut g_acc = Accum::default();
        let mut d_acc = Accum::default();
        let mut g_sums = [0f64; 4];
        let mut d_win: LossWindow<SpectralState> = LossWindow::default();
        let mut window_bad = false;
        let mut boundary = (self.epoch, self.pos);
        let mut cancelled = false;
        let mut finished = self.step >= plan.max_steps as u64;
        let mut epoch = self.epoch;
        let mut start_pos = self.pos;
        if candle_gen::train::profile::cohort_active() {
            // Both owners are captured before timing: the first critic update
            // must not allocate its initial diagnostics in a steady interval.
            let vars = self
                .params
                .iter()
                .filter(|(name, _)| self.opt.is_trained(name))
                .chain(
                    self.head
                        .iter()
                        .filter(|(name, _)| self.critic_opt.is_trained(name)),
                )
                .map(|(_, var)| var.clone())
                .collect::<Vec<_>>();
            candle_gen::train::profile::cohort_capture_initial(&vars)?;
        }
        while !finished && !cancelled && epoch <= max_epoch {
            for pos in start_pos..bpe {
                if req.cancel.is_cancelled() && batch_count.is_multiple_of(per_step) {
                    cancelled = true;
                    break;
                }
                candle_gen::train::profile::cohort_begin_step(&self.device)?;
                let batch = self.batch(req, epoch, pos)?;
                let (phase, sync) = phase_of(batch_count, accum);
                batch_count += 1;
                match phase {
                    Phase::Generator => {
                        let head = snapshot_detached(&self.head);
                        let (terms, grads) = generator_grads(
                            &self.model,
                            &self.params,
                            &self.frozen,
                            &plan,
                            &head,
                            &self.sn,
                            &batch,
                            grad_scale,
                        )?;
                        if terms.iter().all(|t| t.is_finite()) {
                            g_acc.add(grads)?;
                            for (s, t) in g_sums.iter_mut().zip(terms) {
                                *s += t / accum as f64;
                            }
                        } else {
                            window_bad = true;
                        }
                        if sync {
                            if window_bad {
                                contract::count_non_finite_window(
                                    "generator",
                                    self.step,
                                    &mut self.nan_count,
                                    plan.nan_loss_tolerance,
                                )?;
                                g_acc = Accum::default();
                                window_bad = false;
                            } else if let Some(g) = g_acc.grads.take() {
                                let lr = self.lr * self.factor();
                                let g: Tensors = g
                                    .into_iter()
                                    .filter(|(k, _)| self.opt.is_trained(k))
                                    .collect();
                                let (_, g) = clip_grads(g, plan.generator.clip)?;
                                let cohort_vars =
                                    super::cohort_before_named_update(&self.params, &g, &self.opt)?;
                                self.opt.step(&self.params, &g, lr)?;
                                candle_gen::train::profile::cohort_after_update();
                                if let (Some(e), Some(d)) = (self.ema.as_mut(), plan.ema) {
                                    ema_update(e, &self.params, d)?;
                                }
                                candle_gen::train::profile::cohort_end_step(
                                    &self.device,
                                    g_sums[0] as f32,
                                    &cohort_vars,
                                    "iris-restoration-generator",
                                )?;
                                self.losses[..4].copy_from_slice(&g_sums);
                            }
                            g_sums = [0.0; 4];
                        }
                    }
                    Phase::Critic => {
                        let dit = self.model.dit(&snapshot_detached(&self.params))?;
                        let xhat = self.frozen.restore(&dit, &batch.lq)?.detach();
                        drop(dit);
                        d_win.begin(|| self.sn.clone());
                        let (loss, grads, sn) = critic_grads(
                            &self.frozen,
                            &plan,
                            &self.head,
                            &self.sn,
                            &xhat,
                            &batch.gt,
                            grad_scale,
                        )?;
                        self.sn = sn;
                        if d_win.record(loss, accum) {
                            d_acc.add(grads)?;
                        }
                        if sync {
                            match d_win.close(
                                "critic",
                                self.step,
                                &mut self.nan_count,
                                plan.nan_loss_tolerance,
                            )? {
                                WindowClose::Step { loss } => {
                                    if let Some(g) = d_acc.grads.take() {
                                        let lr = self.lr_critic * self.factor();
                                        let (_, g) = clip_grads(g, plan.critic.clip)?;
                                        let cohort_vars = super::cohort_before_named_update(
                                            &self.head,
                                            &g,
                                            &self.critic_opt,
                                        )?;
                                        self.critic_opt.step(&self.head, &g, lr)?;
                                        candle_gen::train::profile::cohort_after_update();
                                        candle_gen::train::profile::cohort_end_step(
                                            &self.device,
                                            loss as f32,
                                            &cohort_vars,
                                            "iris-restoration-critic",
                                        )?;
                                    }
                                    self.losses[4] = loss;
                                }
                                WindowClose::Skip { restore } => {
                                    // A skipped window leaves no trace: no critic step, and the
                                    // spectral u/v go back to where the window started.
                                    d_acc = Accum::default();
                                    if let Some(sn) = restore {
                                        self.sn = sn;
                                    }
                                }
                            }
                            self.sched_step += 1;
                            self.step += 1;
                            boundary = (epoch, pos + 1);
                            on_progress(TrainingProgress::Training {
                                step: self.micro_step(),
                                total: (self.total_steps * per_step) as u32,
                                loss: self.losses[0] as f32,
                            });
                            if plan.save_every > 0
                                && self.step.is_multiple_of(plan.save_every as u64)
                            {
                                self.save_checkpoint(boundary)?;
                                last_saved = Some(self.step);
                                on_progress(TrainingProgress::Checkpoint {
                                    step: self.micro_step(),
                                });
                            }
                            if plan.preview_every > 0
                                && self.step.is_multiple_of(plan.preview_every as u64)
                            {
                                candle_gen::train::policy::without_production_profile(|| {
                                    self.render_preview(req, on_progress)
                                })?;
                            }
                            if self.step >= plan.max_steps as u64 {
                                finished = true;
                                break;
                            }
                        }
                    }
                }
            }
            if finished || cancelled {
                break;
            }
            epoch += 1;
            start_pos = 0;
        }
        if cancelled && self.step == first_step {
            return Err(Error::Canceled);
        }
        if last_saved != Some(self.step) && self.step > 0 {
            self.save_checkpoint(boundary)?;
            on_progress(TrainingProgress::Checkpoint {
                step: self.micro_step(),
            });
        }
        on_progress(TrainingProgress::Saving);
        let path = self.export(req)?;
        Ok(TrainingOutput {
            adapter_path: path,
            steps: self.micro_step(),
            final_loss: self.losses[0] as f32,
        })
    }

    fn factor(&self) -> f64 {
        lr_factor(
            self.plan.schedule,
            self.sched_step,
            self.plan.warmup_steps,
            self.total_steps,
        )
    }

    fn micro_step(&self) -> u32 {
        (self.step * self.plan.micro_per_step() as u64) as u32
    }

    fn state(&self, boundary: (u32, usize)) -> RestoreCheckpointState {
        RestoreCheckpointState {
            step: self.step,
            epoch: boundary.0,
            batches_consumed: boundary.1,
            scheduler_step: self.sched_step,
            lr: self.lr,
            lr_critic: self.lr_critic,
            nan_count: self.nan_count,
            losses: self.losses.map(|v| if v.is_finite() { v } else { 0.0 }),
            artifact: self.plan.artifact.kind().into(),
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
        }
    }

    fn save_checkpoint(&self, boundary: (u32, usize)) -> Result<()> {
        let io = |p: &std::path::Path, e: std::io::Error| {
            Error::Msg(format!("iris restore checkpoint: {}: {e}", p.display()))
        };
        std::fs::create_dir_all(&self.ckpt_root).map_err(|e| io(&self.ckpt_root, e))?;
        let staging = checkpoint_staging_dir(&self.ckpt_root, self.step);
        if staging.exists() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        std::fs::create_dir_all(&staging).map_err(|e| io(&staging, e))?;
        let list = |m: &Tensors| -> Vec<(String, Tensor)> {
            m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        };
        save_tensors(
            &staging.join(CKPT_TRAINABLE),
            &list(&snapshot_detached(&self.params)),
        )?;
        if let Some(e) = &self.ema {
            save_tensors(&staging.join(CKPT_EMA), &list(e))?;
        }
        save_tensors(&staging.join(CKPT_OPTIMIZER), &self.opt.state_tensors()?)?;
        let mut critic = list(&snapshot_detached(&self.head));
        for (prefix, (u, v)) in &self.sn {
            critic.push((format!("{prefix}.weight_u"), u.clone()));
            critic.push((format!("{prefix}.weight_v"), v.clone()));
        }
        save_tensors(&staging.join(CKPT_CRITIC), &critic)?;
        save_tensors(
            &staging.join(CKPT_CRITIC_OPTIMIZER),
            &self.critic_opt.state_tensors()?,
        )?;
        gen_core_iris::train::atomic_write(
            &staging.join(CKPT_STATE),
            serde_json::to_string_pretty(&self.state(boundary).to_json())
                .map_err(|e| Error::Msg(e.to_string()))?
                .as_bytes(),
        )?;
        publish_checkpoint(&self.ckpt_root, &staging, self.step)?;
        prune_checkpoints(
            &self.ckpt_root,
            self.plan.keep_last_checkpoints,
            &self.plan.milestone_steps,
        )?;
        Ok(())
    }

    fn selected(&self, which: WeightsSelect) -> Tensors {
        match (which, &self.ema) {
            (WeightsSelect::Ema, Some(e)) => e.clone(),
            _ => snapshot_detached(&self.params),
        }
    }

    fn merged(&self, which: WeightsSelect) -> Result<Vec<(String, Tensor)>> {
        let tensors = self.selected(which);
        let mut out: Vec<(String, Tensor)> = match &self.model.trainable {
            Trainable::Full => tensors
                .into_iter()
                .map(|(k, v)| Ok((k, v.to_dtype(DType::F32)?)))
                .collect::<Result<_>>()?,
            Trainable::Adapter { kind, targets, .. } => {
                // Merge in host RAM (`Device::Cpu`): `export()` immediately moves merged tensors
                // to CPU for serialization anyway, and loading the full FP32 3B base backbone onto
                // `self.device` would spike GPU VRAM (especially under `optimizer_offload: cpu`).
                let tensors = tensors_to_device(&tensors, &Device::Cpu)?;
                let mut base = load_source(&self.init_weights, None, &Device::Cpu)?;
                for t in targets {
                    let key = format!("{}.weight", t.path);
                    let w = base.get(&key).ok_or_else(|| {
                        Error::Msg(format!("iris restore export: base lacks {key}"))
                    })?;
                    let merged = w.add(&adapter_delta(*kind, t, &tensors)?)?;
                    base.insert(key, merged);
                }
                base.into_iter().collect()
            }
        };
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    fn export(&self, req: &TrainingRequest) -> Result<PathBuf> {
        let dir = req.output_dir.join(file_stem(&req.file_name));
        let which = self.plan.export_weights;
        let dtype = if self.plan.export_bf16 {
            DType::BF16
        } else {
            DType::F32
        };
        let list = self
            .merged(which)?
            .into_iter()
            .map(|(k, v)| Ok((k, v.to_dtype(dtype)?.to_device(&Device::Cpu)?)))
            .collect::<Result<Vec<_>>>()?;
        let meta = export_metadata(which, self.step, &self.base_identity);
        // sc-25690: the sidecars and the merged weights appear together or not at all.
        publish_export_dir(&dir, |stage: &Path| -> Result<()> {
            write_export_sidecars(&self.export, stage)?;
            save_safetensors_atomic(
                &stage.join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
                &list,
                &meta,
            )
        })?;
        Ok(dir.join(gen_core_iris::BACKBONE_WEIGHTS_FILE))
    }

    fn render_preview(
        &self,
        req: &TrainingRequest,
        on_progress: &mut dyn FnMut(TrainingProgress),
    ) -> Result<()> {
        let pair = training_pair(&req.items[0], &self.plan, 1, 0)?;
        let batch = PairBatch::from_pairs(std::slice::from_ref(&pair), &self.device)?;
        let weights = tensors_to_device(&self.selected(self.plan.preview_weights), &self.device)?;
        let dit = self.model.dit(&weights)?;
        let x = self.frozen.restore(&dit, &batch.lq)?.clamp(-1f32, 1f32)?;
        let image = crate::pipeline::to_image(&x)?;
        on_progress(TrainingProgress::Sample {
            step: self.micro_step(),
            index: 1,
            total: 1,
            prompt: format!("restoration preview: {}", req.items[0].image_path.display()),
            image,
        });
        Ok(())
    }
}

/// Detached copies of every `Var` (plain data, off the autograd tape).
fn snapshot_detached(params: &Params) -> Tensors {
    params
        .iter()
        .map(|(k, v)| (k.clone(), v.as_tensor().detach()))
        .collect()
}

/// The `[out, in]` f32 delta of one adapter target — what the exported merge adds.
pub fn adapter_delta(kind: AdapterKind, t: &AdapterTarget, p: &Tensors) -> Result<Tensor> {
    let get = |n: &str| p.get(&format!("{}.{n}", t.path));
    match kind {
        AdapterKind::Lora { rank, alpha } => {
            let a = get("lora_A.weight").ok_or_else(|| Error::Msg("lora_A missing".into()))?;
            let b = get("lora_B.weight").ok_or_else(|| Error::Msg("lora_B missing".into()))?;
            mul_s(
                &b.to_dtype(DType::F32)?.matmul(&a.to_dtype(DType::F32)?)?,
                (alpha / rank as f32) as f64,
            )
        }
        AdapterKind::Lokr { rank, alpha, .. } => reconstruct_lokr_delta(
            get("lokr_w1"),
            None,
            None,
            get("lokr_w2"),
            get("lokr_w2_a"),
            get("lokr_w2_b"),
            alpha,
            rank as f32,
            1.0,
            (t.out_f, t.in_f),
        ),
    }
}

#[cfg(test)]
mod production_policy_metadata_tests {
    use super::*;
    use candle_gen::train::policy::{self, TrainingProfile};

    fn request(output: &Path) -> TrainingRequest {
        TrainingRequest {
            items: vec![],
            config: Default::default(),
            output_dir: output.into(),
            file_name: "restore.safetensors".into(),
            trigger_words: vec![],
            cancel: Default::default(),
        }
    }
    fn lora() -> RestoreArtifact {
        RestoreArtifact::Lora {
            rank: 8,
            alpha: 8.,
            targets: vec![],
        }
    }
    fn header() -> RestoreCheckpointState {
        RestoreCheckpointState {
            step: 4,
            epoch: 1,
            batches_consumed: 4,
            scheduler_step: 4,
            lr: 1e-5,
            lr_critic: 1e-5,
            nan_count: 0,
            losses: [1.; 5],
            artifact: "lora".into(),
            ema_decay: Some(0.5),
            seed: 7,
            backend: BACKEND.into(),
            state_identity: "private-restore-config".into(),
            data_identity: "degradation-options".into(),
            dataset_fingerprint: "dataset".into(),
            base_identity: "original-base".into(),
        }
    }

    // Native JSON/G+D counters only; no Tensor/Device/optimizer/cache conversion.
    #[test]
    fn restore_measured_lora_preserves_historical_current_and_unmeasured_modes() {
        let temp = tempfile::tempdir().unwrap();
        let req = request(temp.path());
        let dir = checkpoint_root(&req.output_dir, &req.file_name).join("step_000004");
        std::fs::create_dir_all(&dir).unwrap();
        let saved = header();
        let original = serde_json::to_vec(&saved.to_json()).unwrap();
        std::fs::write(dir.join(CKPT_STATE), &original).unwrap();
        let job = restore_training_policy(&req, true, &lora(), None, true).unwrap();
        assert_eq!(job.model(), "iris_3b_restore");
        assert_eq!(job.profile(), TrainingProfile::Current);
        assert_eq!(
            restore_resume_directory(&req, Some(&dir), false).unwrap(),
            Some(dir.clone())
        );
        policy::with_job_policy(job, || {
            let mut compatible = saved.clone();
            compatible.state_identity =
                checked_restore_state_identity(&saved.state_identity, "private-restore-config")
                    .unwrap();
            assert_eq!(serde_json::to_vec(&compatible.to_json()).unwrap(), original);
            assert_eq!(
                policy::bind_state_identity(&saved.state_identity, policy::active_profile()),
                saved.state_identity
            );
            assert_eq!(compatible.lr_critic, saved.lr_critic);
            assert!(checked_restore_state_identity(&saved.state_identity, "other-config").is_err());
            policy::without_production_profile(|| {
                assert_eq!(policy::active_profile(), TrainingProfile::Current)
            });
        });
        for artifact in [
            RestoreArtifact::Full,
            RestoreArtifact::Lokr {
                rank: 8,
                alpha: 8.,
                decompose_factor: -1,
                targets: vec![],
            },
        ] {
            assert_eq!(
                restore_training_policy(&req, true, &artifact, None, false)
                    .unwrap()
                    .profile(),
                TrainingProfile::Current
            );
        }
        assert_eq!(
            restore_training_policy(&req, false, &lora(), None, false)
                .unwrap()
                .profile(),
            TrainingProfile::Current
        );
    }

    #[test]
    fn restore_selected_joint_lora_binds_only_private_resume_identity() {
        let temp = tempfile::tempdir().unwrap();
        let req = request(temp.path());
        let job = restore_training_policy(&req, true, &lora(), None, false).unwrap();
        assert_eq!(job.model(), "iris_3b_restore");
        assert_eq!(job.profile(), TrainingProfile::WithoutE3);
        let original = header();
        let original_bytes = serde_json::to_vec(&original.to_json()).unwrap();
        let tagged = policy::with_job_policy(job, || {
            assert!(!policy::projection_enabled());
            assert!(policy::cache_enabled());
            let mut saved = original.clone();
            saved.state_identity =
                policy::bind_state_identity(&saved.state_identity, policy::active_profile());
            assert_eq!(
                saved.state_identity,
                "private-restore-config;execution_profile=measured-reference-v1/minus-e3"
            );
            let mut compatible = saved.clone();
            compatible.state_identity =
                checked_restore_state_identity(&saved.state_identity, &original.state_identity)
                    .unwrap();
            // Compare every native JSON field, including base/data/seed and
            // joint G+D counters/losses: only the private state tag differs.
            assert_eq!(
                serde_json::to_vec(&compatible.to_json()).unwrap(),
                original_bytes
            );
            policy::without_production_profile(|| {
                assert_eq!(policy::active_profile(), TrainingProfile::Current);
                assert!(policy::projection_enabled());
            });
            assert_eq!(policy::active_profile(), TrainingProfile::WithoutE3);
            saved
        });
        assert_eq!(
            serde_json::to_vec(&original.to_json()).unwrap(),
            original_bytes
        );
        std::fs::write(
            temp.path().join(CKPT_STATE),
            serde_json::to_vec(&tagged.to_json()).unwrap(),
        )
        .unwrap();
        assert_eq!(
            restore_training_policy(&req, true, &lora(), Some(temp.path()), false)
                .unwrap()
                .profile(),
            TrainingProfile::WithoutE3
        );
        assert!(restore_training_policy(&req, false, &lora(), Some(temp.path()), false).is_err());
        for unmeasured in [
            RestoreArtifact::Full,
            RestoreArtifact::Lokr {
                rank: 8,
                alpha: 8.,
                decompose_factor: -1,
                targets: vec![],
            },
        ] {
            assert!(
                restore_training_policy(&req, true, &unmeasured, Some(temp.path()), false).is_err()
            );
        }
    }

    #[test]
    fn restore_native_header_rejects_foreign_and_proof_profiles_before_prepare() {
        let temp = tempfile::tempdir().unwrap();
        let req = request(temp.path());
        for tag in [
            "measured-reference-v1/legacy",
            "measured-reference-v1/minus-e1",
            "measured-reference-v1/minus-e2",
            "comparison-proof-v1/minus-e3",
            "comparison-proof-v1/plus-streaming",
            "unknown-v9/current",
        ] {
            let mut saved = header();
            saved.state_identity = format!("private-restore-config;execution_profile={tag}");
            std::fs::write(
                temp.path().join(CKPT_STATE),
                serde_json::to_vec(&saved.to_json()).unwrap(),
            )
            .unwrap();
            assert!(
                restore_training_policy(&req, true, &lora(), Some(temp.path()), false).is_err(),
                "{tag}"
            );
        }
        assert!(restore_resume_directory(&req, Some(&temp.path().join("absent")), false).is_err());
    }
}
