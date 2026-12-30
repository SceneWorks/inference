//! Checkpoint admission: the approval pins the exact bytes, while the target
//! map proves those bytes describe this job's trainable (never frozen) tensors.
use super::*;
use crate::adapter::{inspect_safetensors_header_bytes, SafetensorsDType};
use checkpoint::RESUME_OPTIMIZER_FILENAME;
use std::fs;
use std::path::Path;

/// A public ValidatedResumeBundle can be assembled from fields. Only accept a
/// prior policy that passed independent checkpoint and serving pins together.
#[derive(Debug)]
pub struct CommittedPolicy(ValidatedResumeBundle);

impl CommittedPolicy {
    pub fn open(
        job: &NativeTrainingJobSpec,
        source: &ResumeSource,
        checkpoint_pin: &str,
        adapter_pin: &str,
    ) -> Result<Self> {
        job.base
            .check_compatible(&TrainingBaseSpec::official_nemo_chonk_nano())?;
        let prior = read_and_validate_resume_with_pins(
            &source.resume_dir,
            job,
            Some(checkpoint_pin),
            Some(adapter_pin),
        )?;
        verify_resume_peft_binding(&source.peft_dir, &prior)?;
        Ok(Self(prior))
    }

    pub fn bundle(&self) -> &ValidatedResumeBundle {
        &self.0
    }
}

pub(in crate::training) fn check_checkpoint(
    job: &NativeTrainingJobSpec,
    state: &ResumeState,
    policy: &PolicyResumeState,
) -> Result<()> {
    let cursor = TrainingRngCursor::from_resume(&state.rng_state)?;
    if state.template != job.template
        || state.step == 0
        || state.step > job.max_steps
        || state.optimizer_step != state.step
        || cursor.seed() != job.seed
        || cursor.step_cursor() != u64::from(state.step)
        || cursor.state() != state.rng_state
        || policy.policy_version != state.policy_version
    {
        return Err(invalid("Nano checkpoint requires exact tokenizer, step, optimizer and deterministic RNG identity"));
    }
    let base = match job.objective {
        TrainingObjectiveKind::SupervisedLora => "supervised",
        TrainingObjectiveKind::Grpo => "base",
    };
    if state.policy_version != next_grpo_policy_version(base, state.optimizer_step) {
        return Err(invalid(
            "Nano serving receipt belongs to a different committed policy",
        ));
    }
    let groups = &policy.last_committed_group_ids;
    let episodes = &policy.last_committed_episode_ids;
    let unique = |ids: &[String]| {
        ids.iter()
            .all(|id| !id.trim().is_empty() && id.trim() == id)
            && ids.iter().collect::<BTreeSet<_>>().len() == ids.len()
    };
    if let Some(grpo) = &job.grpo {
        if policy.accepted_groups != u64::from(state.optimizer_step)
            || groups.len() != state.optimizer_step as usize
            || groups.len().checked_mul(grpo.group_size) != Some(episodes.len())
            || !unique(groups)
            || !unique(episodes)
        {
            return Err(invalid(
                "missing, repeated or inconsistent committed Nano group receipts",
            ));
        }
    } else if !groups.is_empty()
        || !episodes.is_empty()
        || policy.accepted_groups != 0
        || policy.rejected_groups != 0
        || policy.flat_reward_groups != 0
    {
        return Err(invalid(
            "supervised Nano resume contains GRPO group accounting",
        ));
    }
    Ok(())
}

pub(in crate::training) fn check_optimizer(
    job: &NativeTrainingJobSpec,
    state: &ResumeState,
    bytes: &[u8],
) -> Result<DecodedAdamWState> {
    decode_adamw_state_safetensors(
        bytes,
        &factor_shapes(&job.lora)?,
        Some(state.optimizer_step),
    )
}

/// Re-read exactly the optimizer file that the checkpoint manifest committed.
/// Read-side admission already checked the geometry against the job. Here the
/// bound serving factors supply it again at the point of use.
pub(in crate::training) fn check_resume_pair(
    dir: &Path,
    resume: &ValidatedResumeBundle,
) -> Result<()> {
    let file = resume.resume_dir.join(RESUME_OPTIMIZER_FILENAME);
    let bytes = fs::read(&file).map_err(|e| TrainingContractError::Io {
        path: file.display().to_string(),
        reason: e.to_string(),
    })?;
    let expected = resume
        .manifest
        .files
        .get(RESUME_OPTIMIZER_FILENAME)
        .ok_or_else(|| invalid("missing Nano optimizer receipt"))?;
    if sha256_bytes_hex(&bytes) != expected.sha256 {
        return Err(invalid("Nano optimizer changed before attach"));
    }
    let (adapter, weights) = read_pair(dir, &resume.state)?;
    let expected = adapter
        .projections
        .iter()
        .flat_map(|p| {
            [
                (p.lora_a_key.clone(), vec![p.rank as usize, p.in_features]),
                (p.lora_b_key.clone(), vec![p.out_features, p.rank as usize]),
            ]
        })
        .collect();
    let optimizer =
        decode_adamw_state_safetensors(&bytes, &expected, Some(resume.state.optimizer_step))?;
    check_masters(&weights, &optimizer)
}

type NanoAdapter = crate::adapter::ValidatedLlmAdapter<peft::GeometryMap, peft::Projection>;

fn read_pair(dir: &Path, state: &ResumeState) -> Result<(NanoAdapter, Vec<u8>)> {
    let spec = crate::adapter::LlmAdapterSpec::from_source(
        dir.to_str()
            .ok_or_else(|| invalid("expected UTF-8 Nano adapter path"))?,
    )
    .with_expected_digest(&state.adapter_digest);
    let adapter = peft::validate_peft_adapter(&spec).map_err(|e| invalid(e.to_string()))?;
    let bytes = fs::read(&adapter.weights_path).map_err(|e| TrainingContractError::Io {
        path: dir.display().to_string(),
        reason: e.to_string(),
    })?;
    if sha256_bytes_hex(&bytes) != state.peft_weights_sha256 {
        return Err(invalid("Nano PEFT changed before optimizer validation"));
    }
    Ok((adapter, bytes))
}

pub(in crate::training) fn check_pair(
    dir: &Path,
    state: &ResumeState,
    opt: &DecodedAdamWState,
) -> Result<()> {
    check_masters(&read_pair(dir, state)?.1, opt)
}

fn check_masters(bytes: &[u8], opt: &DecodedAdamWState) -> Result<()> {
    let header = inspect_safetensors_header_bytes(bytes).map_err(|e| invalid(e.to_string()))?;
    if header.tensors.len() != opt.moments.len() {
        return Err(invalid("Nano adapter and optimizer key counts differ"));
    }
    let start = 8 + header.header_len as usize;
    for (key, meta) in header.tensors {
        let moment = opt
            .moments
            .get(&key)
            .ok_or_else(|| invalid(format!("foreign AdamW key {key}")))?;
        if moment.shape != meta.shape {
            return Err(invalid(format!("wrong moment shape for {key}")));
        }
        let Some(master) = &opt.master_params else {
            if meta.dtype == SafetensorsDType::F32 {
                continue;
            }
            return Err(invalid(
                "Nano mixed-precision factors require lossless FP32 masters",
            ));
        };
        let [lo, hi] = meta.data_offsets.map(|o| start + o as usize);
        let values: Vec<_> = bytes[lo..hi]
            .chunks_exact(meta.dtype.byte_size() as usize)
            .map(|v| match meta.dtype {
                SafetensorsDType::F32 => f32::from_le_bytes(v.try_into().unwrap()),
                SafetensorsDType::BF16 => half::bf16::from_le_bytes(v.try_into().unwrap()).to_f32(),
                SafetensorsDType::F16 => half::f16::from_le_bytes(v.try_into().unwrap()).to_f32(),
            })
            .collect();
        let master = master
            .get(&key)
            .ok_or_else(|| invalid(format!("missing Nano master {key}")))?;
        verify_master_matches_peft_values(&key, master, &values, meta.dtype)?;
    }
    Ok(())
}
