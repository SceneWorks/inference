//! Native supervised and serial GRPO LoRA over the pinned BF16 text decoder.
//! Public job entry points require embedded release qualification and the
//! existing shared data, resume, and resource contracts.
use super::{
    glimmer_lora, Architecture, Attention, CausalLm, LlamaAttention, LlamaLayer, RopeTables, Stack,
    GLIMMER_BLOCK,
};
use crate::models::qwen35::training::{
    self as shared, supervised::CandleAdamW, QwenTrainingError as Failure, TrainingMemoryBudget,
    TrainingResult as Result,
};
use candle_core::{DType, Device, Tensor, Var};
use candle_layers::op_mode::{with_op_mode, OpMode};
use core_llm::{
    adapter::{
        glimmer::{Base, Projection as Target},
        SafetensorsDType,
    },
    glimmer as g,
    training::*,
    LoadSpec, WeightsSource,
};
use std::{collections::BTreeMap, path::Path};
mod checkpoint;
#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(crate) mod forward;
mod graph;
mod jobs;
mod objective;
mod progress;
pub use jobs::{grpo_update, supervised_job};
use progress::Progress;

type Pair = ResolvedTrainingTarget<Target>;
type Params = BTreeMap<String, Var>;
type Gradients = BTreeMap<String, Tensor>;
type Shapes = BTreeMap<String, Vec<usize>>;
const HEADER_BYTES: u64 = 8 + core_llm::adapter::MAX_SAFETENSORS_HEADER_BYTES as u64;

fn invalid(reason: &str) -> Failure {
    Failure::InvalidBatch {
        reason: reason.into(),
    }
}
/// Preserve cancellation, permissions and typed checkpoint errors at the job boundary.
pub(crate) fn to_core(error: Failure) -> core_llm::Error {
    match error {
        Failure::Contract(e) => e.into(),
        Failure::InvalidBatch { reason } | Failure::EmptyLossMask { reason } => {
            core_llm::Error::InvalidRequest(reason)
        }
        e => crate::error::to_core(e.into()),
    }
}

fn job_error(error: Failure, max_seq_len: usize) -> core_llm::Error {
    match error {
        Failure::InsufficientMemory {
            required_bytes,
            available_bytes,
            ..
        } => core_llm::Error::RequestResourceExhausted(core_llm::RequestResourceExhausted {
            mid_request: false,
            prompt_tokens: max_seq_len,
            max_new_tokens: 0,
            max_context_tokens: max_seq_len,
            required_bytes,
            available_bytes,
        }),
        other => to_core(other),
    }
}

fn source_error(error: core_llm::Error) -> Failure {
    match error {
        core_llm::Error::Canceled => Failure::Engine(crate::Error::Canceled),
        core_llm::Error::Unsupported(reason) => Failure::Engine(crate::Error::Unsupported(reason)),
        other => Failure::Checkpoint(other.to_string()),
    }
}

fn resolve(job: &NativeTrainingJobSpec) -> Result<Vec<Pair>> {
    job.base
        .check_compatible(&TrainingBaseSpec::official_glimmer())?;
    job.validate()?;
    let targets = job.lora.resolve_glimmer_target_specs()?;
    for t in &targets {
        if t.layer >= g::NUM_LAYERS
            || t.projection.shape() != (t.out_features, t.in_features)
            || t.rank == 0
            || i32::try_from(t.rank).is_err()
            || !((t.scale as f32).is_finite() && t.scale as f32 > 0.)
        {
            return Err(invalid("invalid Glimmer projection rank, scale or shape"));
        }
    }
    Ok(targets)
}

fn shapes(targets: &[Pair]) -> Shapes {
    targets
        .iter()
        .flat_map(|t| {
            [
                (t.lora_a_key.clone(), vec![t.rank as usize, t.in_features]),
                (t.lora_b_key.clone(), vec![t.out_features, t.rank as usize]),
            ]
        })
        .collect()
}

/// One sequence at a time. The complete source load is a separate peak.
/// Account for promoted sandwich norms even if the loader priced BF16.
/// Use wide arithmetic through the final conversion for untrusted ranks.
fn estimate(
    targets: &[Pair],
    max_tokens: usize,
    load: &crate::LoadMemoryEstimate,
) -> Result<shared::QwenTrainingMemoryEstimate> {
    let n = max_tokens as u128;
    let h = g::HIDDEN_SIZE as u128;
    let width = g::INTERMEDIATE_SIZE as u128;
    let layers = g::NUM_LAYERS as u128;
    let heads = g::NUM_HEADS as u128;
    let q = heads * g::HEAD_DIM as u128;
    let kv = (g::KV_HEADS * g::HEAD_DIM) as u128;
    let base = u128::from(load.source_bytes) + layers * 4 * h * 4;
    let params = targets
        .iter()
        .map(|t| u128::from(t.rank) * (t.in_features + t.out_features) as u128)
        .sum::<u128>();
    let largest = targets
        .iter()
        .map(|t| u128::from(t.rank) * t.in_features.max(t.out_features) as u128)
        .max()
        .unwrap_or(0)
        * 4;
    let p = params * 4;
    // Detached BF16 boundaries plus the live reverse layer. Count retained
    // projections, RMSNorm intermediates, FP32 PEFT residuals and their VJPs.
    // A grouped GRPO forward also retains the frozen final hidden state.
    let saved = (layers + 2) * n * h * 2;
    let rank_rows = targets
        .iter()
        .map(|t| u128::from(t.rank))
        .max()
        .unwrap_or(0)
        * Target::ALL.len() as u128;
    let layer = n * 4 * (32 * h + 18 * width + 16 * (q + 2 * kv) + 3 * rank_rows);
    // At most one global query tile of scores, probabilities, masks and VJP.
    let score = 8 * 4 * heads * n * n.min(GLIMMER_BLOCK as u128);
    // Chunked, soft-capped CE or filtered GRPO. The host copy and support
    // plan are charged independently of the corresponding GPU arrays.
    let logits = n.min(shared::LOSS_LM_HEAD_CHUNK_TOKENS as u128) * g::VOCAB_SIZE as u128;
    // One extra reference projection, accumulated FP32 logit gradient
    // and its reduction temporaries, independent of the number of turns.
    let activation = saved + (layer + score).max(20 * 4 * logits);
    // Masters, accumulated gradients and moments coexist with staged AdamW
    // outputs. Live transposes and one layer of gradients fit that same bound.
    let update = 3 * p + 10 * largest;
    let reserve = (base / 20).clamp(32 << 20, 4 << 30);
    let backward = 3 * p + layer + score + saved;
    let device = (base + 4 * p + reserve + activation.max(update).max(backward)).max(u128::from(
        load.device_required_bytes
            .ok_or_else(|| invalid("missing CUDA load estimate"))?,
    ));
    // Optimizer serialization contains master + m + v, the little-endian
    // payloads and a sealed output buffer. Restore re-reads the approved PEFT.
    let host_staging = u128::from(load.host_required_bytes)
        .max(12 * p + 2 * u128::from(HEADER_BYTES))
        .max(8 * 4 * logits);
    let bytes = |x| u64::try_from(x).map_err(|_| invalid("Glimmer training allocation overflow"));
    Ok(shared::QwenTrainingMemoryEstimate {
        base_weight_bytes: bytes(base)?,
        host_staging_bytes: bytes(host_staging)?,
        lora_param_bytes: bytes(p)?,
        lora_grad_bytes: bytes(p)?,
        optimizer_state_bytes: bytes(2 * p)?,
        activation_working_bytes: bytes(activation)?,
        reserve_bytes: bytes(reserve)?,
        total_device_bytes: bytes(device)?,
        total_host_bytes: bytes(host_staging + reserve)?,
        resolved_target_count: targets.len(),
        trainable_param_count: bytes(params)?,
    })
}

fn current_policy(
    job: &NativeTrainingJobSpec,
    step: u32,
    version: &str,
    digest: Option<&str>,
) -> Result<PolicyIdentity> {
    if (step == 0 && digest.is_some()) || (step > 0 && digest.is_none()) {
        return Err(invalid(
            "fresh GRPO rollouts require the current exported policy",
        ));
    }
    Ok(PolicyIdentity {
        policy_version: version.into(),
        base_family: job.base.family,
        base_model_repo: job.base.repo_id.clone(),
        base_model_revision: job.base.revision.clone(),
        base_config_sha256: job.base.config_sha256.clone(),
        adapter_digest: digest.map(str::to_owned),
        template: job.template.clone(),
    })
}

fn training_spec(dir: &Path, cancel: &TrainingCancelFlag) -> LoadSpec {
    let mut spec = LoadSpec::from_weights_source(WeightsSource::from_path(dir));
    spec.cancel = Some(cancel.as_load_cancel());
    spec.prefix_cache_bytes = Some(0);
    spec.cuda_graphs = Some(false);
    spec
}

fn admit_training(
    dir: &Path,
    spec: &LoadSpec,
    job: &NativeTrainingJobSpec,
    targets: &[Pair],
    available_bytes: u64,
) -> Result<shared::QwenTrainingMemoryEstimate> {
    if !dir.is_dir() || crate::ModelConfig::from_dir(dir)?.architecture != Architecture::Glimmer {
        return Err(invalid("expected a Glimmer training snapshot"));
    }
    let load =
        crate::LlamaProvider::glimmer_load_memory_estimate(spec, g::source::Mode::Bf16, true)
            .map_err(source_error)?;
    let device = crate::select_device()?;
    if !device.is_cuda() {
        return Err(Failure::Engine(crate::Error::Unsupported(
            "Glimmer training requires CUDA".into(),
        )));
    }
    let budget =
        TrainingMemoryBudget::probe(&device, job.memory_budget_bytes.min(available_bytes))?;
    shared::check_training_budget(estimate(targets, job.max_seq_len, &load)?, budget)
}

enum Objective {
    Supervised(SupervisedJobPlan),
    Grpo {
        initial: String,
        authority: TrustedRolloutPermissionAuthority,
    },
}

pub(crate) struct Trainer {
    model: CausalLm,
    base: Option<Base>,
    job: NativeTrainingJobSpec,
    objective: Objective,
    cancel: TrainingCancelFlag,
    targets: Vec<Pair>,
    params: Params,
    optimizer: CandleAdamW,
    progress: Progress,
    adapter_digest: Option<String>,
    metrics: Option<TrainingMetricsSnapshot>,
    last_clipped_grad_norm: f64,
    last_numerical_guard_activations: GrpoNumericalGuardActivations,
    memory_estimate_device_bytes: u64,
    // A failed write to a device Var must never become a publishable step.
    usable: bool,
    #[cfg(test)]
    audit: Option<std::cell::RefCell<proof::Audit>>,
    #[cfg(test)]
    cancel_after_head: bool,
    #[cfg(test)]
    last_grads: Option<BTreeMap<String, Vec<f32>>>,
}

impl Trainer {
    pub(crate) fn supervised(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        data: &SupervisedDatasetBundle,
        authority: &TrustedRolloutPermissionAuthority,
        cancel: TrainingCancelFlag,
        resume: Option<&ResumeSource>,
        available_bytes: u64,
    ) -> Result<Self> {
        cancel.check("Glimmer supervised authorization")?;
        let plan = SupervisedJobPlan::build_authorized(job, data, authority)?;
        Self::load(
            dir,
            job,
            Objective::Supervised(plan),
            cancel,
            resume,
            available_bytes,
        )
    }

    pub(crate) fn grpo(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        options: &GrpoJobOptions,
        available_bytes: u64,
    ) -> Result<Self> {
        options.cancel.check("Glimmer GRPO admission")?;
        options.validate()?;
        validate_grpo_job_spec(job)?;
        Self::load(
            dir,
            job,
            Objective::Grpo {
                initial: options.initial_policy_version.trim().into(),
                authority: options.permission_authority.clone(),
            },
            options.cancel.clone(),
            options.resume_from.as_ref(),
            available_bytes,
        )
    }

    fn load(
        dir: &Path,
        job: &NativeTrainingJobSpec,
        objective: Objective,
        cancel: TrainingCancelFlag,
        resume: Option<&ResumeSource>,
        available_bytes: u64,
    ) -> Result<Self> {
        let targets = resolve(job)?;
        let spec = training_spec(dir, &cancel);
        let _guard = core_llm::install_load_cancel(spec.cancel.clone());
        cancel.check("Glimmer training admission")?;
        let initial = match &objective {
            Objective::Supervised(_) => "supervised-step-0".into(),
            Objective::Grpo { initial, .. } => initial.clone(),
        };
        let approved_resume = resume
            .map(|src| checkpoint::committed(job, src, &initial))
            .transpose()?;
        cancel.check("Glimmer resume admission")?;
        let memory = admit_training(dir, &spec, job, &targets, available_bytes)?;
        cancel.check("Glimmer decoder load")?;
        let (model, base) = crate::LlamaProvider::load_glimmer(&spec, g::source::Mode::Bf16)
            .and_then(crate::LlamaProvider::into_glimmer_training_base)
            .map_err(source_error)?;
        job.base.validate_against_glimmer(&base)?;
        if model.cfg.architecture != Architecture::Glimmer
            || !model.device.is_cuda()
            || model.dtype != DType::BF16
            || model.quantized
            || model.upcast_projections
            || model.glimmer_lora_workspace_per_row != 0
            || !matches!(&model.stack, Stack::Resident(layers) if layers.len()==g::NUM_LAYERS)
        {
            return Err(invalid("expected unadapted resident Glimmer BF16 decoder"));
        }
        let mut params = Params::new();
        let device = &model.device;
        let mut rng = TrainingRngCursor::new(job.seed);
        let mut policy = PolicyResumeState {
            policy_version: initial.clone(),
            accepted_groups: 0,
            rejected_groups: 0,
            flat_reward_groups: 0,
            last_committed_group_ids: vec![],
            last_committed_episode_ids: vec![],
        };
        let mut adapter_digest = None;
        let mut metrics = None;
        let shapes = shapes(&targets);
        let optimizer = if let Some((src, bundle)) = resume.zip(approved_resume) {
            cancel.check("Glimmer committed restore")?;
            let (opt, masters) = checkpoint::restore(job, src, &bundle, &shapes, device, &cancel)?;
            for (key, values) in masters {
                cancel.check("Glimmer master restore")?;
                let var =
                    Var::from_tensor(&Tensor::from_vec(values, shapes[&key].as_slice(), device)?)?;
                params.insert(key, var);
            }
            rng = TrainingRngCursor::from_resume(&bundle.state.rng_state)?;
            policy = bundle.policy_state;
            adapter_digest = Some(bundle.state.adapter_digest);
            metrics = Some(bundle.state.metrics);
            opt
        } else {
            for (index, t) in targets.iter().enumerate() {
                cancel.check("Glimmer factor initialization")?;
                let (a, b) = shared::init_lora_pair(
                    device,
                    job.lora.init_seed,
                    t.layer,
                    index,
                    t.projection.shape(),
                    t.packed_rank,
                    false,
                )?;
                params.insert(t.lora_a_key.clone(), a);
                params.insert(t.lora_b_key.clone(), b);
            }
            cancel.check("Glimmer optimizer initialization")?;
            CandleAdamW::from_shapes_cancellable(
                &shapes,
                job.optimizer.clone(),
                device,
                Some(&cancel),
            )?
        };
        cancel.check("Glimmer training ready")?;
        base.ensure_unchanged().map_err(source_error)?;
        Ok(Self {
            model,
            base: Some(base),
            job: job.clone(),
            objective,
            cancel,
            targets,
            params,
            optimizer,
            progress: Progress::new(rng, policy),
            adapter_digest,
            metrics,
            last_clipped_grad_norm: 0.,
            last_numerical_guard_activations: GrpoNumericalGuardActivations::default(),
            memory_estimate_device_bytes: memory.total_device_bytes,
            usable: true,
            #[cfg(test)]
            audit: None,
            #[cfg(test)]
            cancel_after_head: false,
            #[cfg(test)]
            last_grads: None,
        })
    }

    pub(super) fn ensure_base_unchanged(&self) -> Result<()> {
        if let Some(base) = &self.base {
            base.ensure_unchanged().map_err(source_error)?;
        }
        Ok(())
    }

    fn check(&self, stage: &str) -> Result<()> {
        self.cancel.check(stage)?;
        if !self.usable || self.progress.rng.step_cursor() != u64::from(self.optimizer.step_count())
        {
            return Err(invalid(
                "optimizer commit failed, reload last committed state",
            ));
        }
        self.ensure_base_unchanged()
    }

    fn check_step(&self) -> Result<()> {
        self.check("Glimmer training step")?;
        if self.optimizer.step_count() >= self.job.max_steps {
            return Err(invalid("job has reached max_steps"));
        }
        Ok(())
    }

    fn update(
        &mut self,
        grads: &Gradients,
        progress: Progress,
        mut metrics: TrainingMetricsSnapshot,
    ) -> Result<TrainingMetricsSnapshot> {
        metrics.validate()?;
        self.check("Glimmer optimizer commit")?;
        self.usable = false;
        let updated =
            self.optimizer
                .apply_step_cancellable(&self.params, grads, Some(&self.cancel))?;
        if progress.rng.step_cursor() != u64::from(updated.optimizer_step) {
            return Err(invalid("Glimmer optimizer and staged RNG disagree"));
        }
        #[cfg(test)]
        {
            if let Some(audit) = &mut self.audit {
                audit.get_mut().update(grads, &updated)?;
            }
            let mut host_grads = BTreeMap::new();
            for (k, g) in grads {
                let v = g
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                host_grads.insert(k.clone(), v);
            }
            self.last_grads = Some(host_grads);
        }
        self.progress = progress;
        self.adapter_digest = None;
        metrics.grad_norm = updated.grad_norm;
        self.last_clipped_grad_norm = updated.clipped_grad_norm;
        metrics.tokens_processed = metrics
            .tokens_processed
            .saturating_add(self.metrics.as_ref().map_or(0, |m| m.tokens_processed));
        self.metrics = Some(metrics.clone());
        self.usable = true;
        Ok(metrics)
    }

    pub(crate) fn supervised_step(&mut self) -> Result<TrainingMetricsSnapshot> {
        self.check_step()?;
        let Objective::Supervised(plan) = &self.objective else {
            return Err(invalid("expected supervised job"));
        };
        let count = self.job.optimizer.grad_accum_steps as usize;
        let mut progress = self.progress.clone();
        let mut grads = Gradients::new();
        let mut loss = 0.;
        let mut tokens = 0;
        with_op_mode(OpMode::Composable, || -> Result<()> {
            for _ in 0..count {
                self.cancel.check("Glimmer microbatch")?;
                let idx = progress.rng.next_usize_bound(plan.sequences.len());
                let batch = shared::supervised::sequence_to_candle_batch(&plan.sequences[idx])?;
                let (active, mask_sum) = batch.validate_for_model(
                    self.model.cfg.vocab_size as usize,
                    Some(self.job.max_seq_len),
                )?;
                let states = self.stash(&batch.input_ids[0], false)?;
                let (value, cot) = self.supervised_head(&states.output, &batch, mask_sum)?;
                self.backward(states, cot, &mut grads, 1. / count as f64)?;
                tokens += active as u64;
                loss += f64::from(value) / count as f64;
            }
            Ok(())
        })?;
        let step = self.optimizer.step_count() + 1;
        progress.rng.set_step_cursor(u64::from(step));
        progress.policy.policy_version = format!("supervised-step-{step}");
        self.update(
            &grads,
            progress,
            TrainingMetricsSnapshot {
                loss,
                mean_reward: None,
                kl_divergence: None,
                grad_norm: 0.,
                tokens_processed: tokens,
            },
        )
    }

    pub(crate) fn behavior_policy(&self) -> Result<PolicyIdentity> {
        self.check_step()?;
        if !matches!(self.objective, Objective::Grpo { .. }) {
            return Err(invalid("expected GRPO job"));
        }
        current_policy(
            &self.job,
            self.optimizer.step_count(),
            &self.progress.policy.policy_version,
            self.adapter_digest.as_deref(),
        )
    }

    /// Sample one fresh group. None means a validated flat reward. Its
    /// draws are included in the next accepted update's checkpoint.
    pub(crate) fn grpo_step(
        &mut self,
        next_group: impl FnOnce(
            &PolicyIdentity,
            &mut TrainingRngCursor,
            u32,
        ) -> Result<RolloutInterchangeBundle>,
    ) -> Result<Option<TrainingMetricsSnapshot>> {
        let expected = self.behavior_policy()?;

        let (progress, bundle, tokens, eligibility) = self.progress.stage_group(
            &self.job,
            &self.objective,
            &expected,
            &self.cancel,
            next_group,
        )?;
        let GrpoGroupEligibility::Eligible {
            advantages,
            mean_reward,
            ..
        } = eligibility
        else {
            self.check("Glimmer flat group commit")?;
            self.progress = progress;
            return Ok(None);
        };
        let turns = bundle
            .episodes
            .iter()
            .zip(advantages)
            .flat_map(|(ep, adv)| ep.turns.iter().map(move |turn| (turn, adv)));
        self.optimize_group(progress, tokens, mean_reward, turns)
            .map(Some)
    }

    fn optimize_group<'a>(
        &mut self,
        progress: Progress,
        tokens: usize,
        mean_reward: f64,
        turns: impl Iterator<Item = (&'a RolloutTurn, f64)>,
    ) -> Result<TrainingMetricsSnapshot> {
        let config = validate_grpo_job_spec(&self.job)?;
        let denom = tokens as f64;
        let mut grads = Gradients::new();
        let mut totals = objective::Totals::default();
        with_op_mode(OpMode::Composable, || -> Result<()> {
            for group in glimmer_objective::histories(turns).map_err(invalid)? {
                self.cancel.check("Glimmer group history")?;
                let (ids, _) = shared::grpo::build_turn_inputs(group[0].0);
                let reference = if config.kl_beta > 0. {
                    Some(self.stash(&ids, true)?.output)
                } else {
                    None
                };
                let states = self.stash(&ids, false)?;
                let cot = self.group_head(
                    &states.output,
                    reference.as_ref(),
                    &group,
                    config,
                    denom,
                    &mut totals,
                )?;
                drop(reference);
                self.backward(states, cot, &mut grads, 1.)?;
            }
            Ok(())
        })?;
        let metrics = self.update(
            &grads,
            progress,
            TrainingMetricsSnapshot {
                loss: totals.loss,
                mean_reward: Some(mean_reward),
                kl_divergence: Some((totals.kl / denom).max(0.)),
                grad_norm: 0.,
                tokens_processed: tokens as u64,
            },
        )?;
        self.last_numerical_guard_activations = totals.numerical_guard_activations;
        Ok(metrics)
    }
}

#[cfg(test)]
mod learning_and_resume;
#[cfg(test)]
mod tests {
    use super::*;
    use shared::MemoryDomain;

    fn job() -> NativeTrainingJobSpec {
        serde_json::from_str(include_str!(
            "../../../../testdata/glimmer/training/supervised_job.json"
        ))
        .unwrap()
    }

    #[test]
    fn exact_eight_training_targets_match_the_pinned_peft_shapes() {
        let mut j = job();
        let pairs = resolve(&j).unwrap();
        let names = shapes(&pairs);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../testdata/glimmer/peft/bf16/adapter_model.safetensors");
        let header = core_llm::adapter::inspect_safetensors_header(&path).unwrap();
        assert_eq!(names.len(), 16);
        assert_eq!(header.tensors.len(), names.len());
        for (key, dims) in names {
            assert_eq!(header.tensors[&key].shape, dims);
        }
        for projection in Target::ALL {
            assert!(pairs.iter().any(|p| p.projection == projection));
        }
        let gate = pairs
            .iter()
            .find(|p| p.projection == Target::SelfAttnGateProj)
            .unwrap();
        assert_eq!(gate.rank, 2);
        assert_eq!(gate.scale, 2.0 / 2f64.sqrt());
        assert_eq!(
            gate.projection.shape(),
            (g::HEAD_DIM * g::NUM_HEADS, g::HIDDEN_SIZE)
        );
        j.lora.target_modules = Target::ALL.map(|p| p.peft_suffix().to_owned()).to_vec();
        assert_eq!(resolve(&j).unwrap().len(), 416);
    }

    #[test]
    fn refuse_quantized_proof_bases_and_foreign_target_or_template() {
        for mutation in 0..6 {
            let mut j = job();
            match mutation {
                0 => j.base.repo_id = g::Tier::Int4.repository().into(),
                1 => j.base.revision = g::Tier::Nvfp4.revision().into(),
                2 => j.base.proof_base = true,
                3 => j.lora.target_modules.push("lm_head".into()),
                4 => j.template.renderer_revision.push('x'),
                _ => j.max_seq_len = g::MAX_POSITION_EMBEDDINGS + 1,
            }
            assert!(resolve(&j).is_err(), "mutation {mutation}");
        }
    }

    #[test]
    fn budget_includes_replay_and_commit_and_refuses_one_byte_short() {
        let j = job();
        let pairs = resolve(&j).unwrap();
        let load = crate::LoadMemoryEstimate {
            payload_bytes: 59553253376,
            host_required_bytes: 4 << 30,
            device_required_bytes: Some(60 << 30),
            prefix_cache_bytes: 0,
            source_bytes: 59553253376,
            cast_copy_bytes: 0,
            quantized_copy_bytes: 0,
            graph_param_cache_bytes: 0,
        };
        let e = estimate(&pairs, 4096, &load).unwrap();
        assert_eq!(
            e.lora_param_bytes,
            shapes(&pairs)
                .values()
                .map(|dims| dims.iter().product::<usize>() as u64 * 4)
                .sum::<u64>()
        );
        assert_eq!(e.optimizer_state_bytes, 2 * e.lora_param_bytes);
        let saved = 53 * 4096 * g::HIDDEN_SIZE as u64 * 2;
        assert!(e.activation_working_bytes > saved);
        assert!(
            e.total_device_bytes
                >= e.base_weight_bytes
                    + 4 * e.lora_param_bytes
                    + e.activation_working_bytes
                    + e.reserve_bytes
        );
        assert!(e.total_host_bytes >= load.host_required_bytes.max(12 * e.lora_param_bytes));
        let budget = TrainingMemoryBudget {
            available_host_bytes: e.total_host_bytes,
            available_device_bytes: Some(e.total_device_bytes),
            job_budget_bytes: e.total_device_bytes,
        };
        shared::check_training_budget(e, budget).unwrap();
        for expected in [
            MemoryDomain::DeviceVram,
            MemoryDomain::HostRam,
            MemoryDomain::JobBudget,
        ] {
            let mut b = budget;
            match expected {
                MemoryDomain::DeviceVram => {
                    b.available_device_bytes = Some(e.total_device_bytes - 1)
                }
                MemoryDomain::HostRam => b.available_host_bytes -= 1,
                MemoryDomain::JobBudget => b.job_budget_bytes -= 1,
            }
            assert!(
                matches!(shared::check_training_budget(e,b),Err(Failure::InsufficientMemory {domain,..}) if domain==expected)
            );
        }
        let large = estimate(&pairs, 8192, &load).unwrap();
        assert!(large.activation_working_bytes <= 2 * e.activation_working_bytes);
        assert!(shared::check_training_budget(large, budget).is_err());
    }
    #[test]
    fn permission_and_behavior_policy_must_be_independent_of_rollout_contents() {
        let j: NativeTrainingJobSpec = serde_json::from_str(include_str!(
            "../../../../testdata/glimmer/training/grpo_job.json"
        ))
        .unwrap();
        let bundle: RolloutInterchangeBundle = serde_json::from_str(include_str!(
            "../../../../testdata/glimmer/training/rollout.json"
        ))
        .unwrap();
        let policy = &bundle.episodes[0].policy;
        // The reference rollout was sampled on the independently frozen PEFT, not a fresh zero-B policy.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft/bf16");
        let hash = |name: &str| sha256_bytes_hex(&std::fs::read(dir.join(name)).unwrap());
        let adapter = core_llm::adapter::canonical_adapter_digest(
            &hash("adapter_config.json"),
            &hash("adapter_model.safetensors"),
        )
        .unwrap();
        let expected = current_policy(&j, 1, "glimmer-fixture-v1", Some(&adapter)).unwrap();
        assert_eq!(&expected, policy);
        assert_ne!(
            &current_policy(&j, 0, "glimmer-fixture-v1", None).unwrap(),
            policy
        );
        let denied = TrustedRolloutPermissionAuthority::new(|_, _| Ok(None));
        assert!(matches!(
            validate_grpo_job_and_bundle(&j, &bundle, &expected, &denied),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
        assert!(current_policy(&j, 1, "updated", None).is_err());
        let digest = format!("sha256:{}", "a".repeat(64));
        let changed = current_policy(&j, 1, "glimmer-fixture-v1", Some(&digest)).unwrap();
        assert!(matches!(
            validate_grpo_job_and_bundle(&j, &bundle, &changed, &denied),
            Err(TrainingContractError::ConflictingAdapterDigest { .. })
        ));
        let next = current_policy(&j, 1, "updated", Some(&adapter)).unwrap();
        assert!(matches!(
            validate_grpo_job_and_bundle(&j, &bundle, &next, &denied),
            Err(TrainingContractError::ConflictingPolicyIdentity { .. })
        ));
        let data: SupervisedDatasetBundle = serde_json::from_str(include_str!(
            "../../../../testdata/glimmer/training/supervised.json"
        ))
        .unwrap();
        assert!(matches!(
            SupervisedJobPlan::build_authorized(&job(), &data, &denied),
            Err(TrainingContractError::PermissionDenied { .. })
        ));
    }

    #[test]
    fn optimizer_cancellation_remains_a_typed_refusal() {
        let flag = TrainingCancelFlag::new();
        flag.cancel();
        let spec = job();
        let shapes = shapes(&resolve(&spec).unwrap());
        let result = CandleAdamW::from_shapes_cancellable(
            &shapes,
            spec.optimizer,
            &Device::Cpu,
            Some(&flag),
        );
        let fault = result
            .err()
            .expect("cancel before allocating the first moment");
        assert!(matches!(to_core(fault), core_llm::Error::Canceled));
    }
}

#[cfg(test)]
mod proof;
