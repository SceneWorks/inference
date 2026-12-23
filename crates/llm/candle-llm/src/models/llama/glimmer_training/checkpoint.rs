//! Serve a standalone PEFT directory. Only a matching complete resume
//! manifest, with the lossless F32 masters, can restart optimization.
use super::*;
use core_llm::adapter::inspect_safetensors_header_bytes;
use shared::supervised::MasterParamMap;

pub(super) fn committed(
    job: &NativeTrainingJobSpec,
    src: &ResumeSource,
    initial: &str,
) -> Result<ValidatedResumeBundle> {
    let bundle = read_and_validate_resume(&src.resume_dir, job)?;
    match job.objective {
        TrainingObjectiveKind::SupervisedLora => {
            validate_supervised_resume_invariants(&bundle, job)?
        }
        TrainingObjectiveKind::Grpo => validate_grpo_resume_invariants(&bundle, job, initial)?,
    }
    verify_resume_peft_binding(&src.peft_dir, &bundle)?;
    Ok(bundle)
}

fn check_masters(peft: &[u8], shapes: &Shapes, masters: &MasterParamMap) -> Result<()> {
    let header = inspect_safetensors_header_bytes(peft).map_err(source_error)?;
    if header.tensors.len() != shapes.len() || masters.len() != shapes.len() {
        return Err(invalid("Glimmer PEFT/master key count mismatch"));
    }
    let data = &peft[8 + header.header_len as usize..];
    for (key, dims) in shapes {
        let meta = header
            .tensors
            .get(key)
            .ok_or_else(|| invalid("missing Glimmer PEFT tensor"))?;
        let master = masters
            .get(key)
            .ok_or_else(|| invalid("missing Glimmer optimizer master"))?;
        let [start, end] = meta.data_offsets;
        if !matches!(meta.dtype, SafetensorsDType::F32 | SafetensorsDType::BF16)
            || meta.shape != *dims
            || data.get(start as usize..end as usize)
                != Some(shared::encode_factor(master, meta.dtype).as_slice())
        {
            return Err(invalid("Glimmer optimizer master differs from PEFT export"));
        }
    }
    Ok(())
}

fn require_new_pair(peft: &Path, resume: &Path) -> Result<()> {
    ensure_disjoint_artifact_dirs(peft, resume)?;
    for path in [peft, resume] {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(invalid(
                    "refusing to overwrite a Glimmer checkpoint destination",
                ))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(crate::Error::from(error).into()),
        }
    }
    Ok(())
}

// Once PEFT publishing begins, finish the matching resume before observing
// cooperative cancellation. A cancelled return must never strand an adapter
// that occupies the destination of the caller's next retry.
fn publish_pair<P, R>(
    peft: &Path,
    resume: &Path,
    cancel: &TrainingCancelFlag,
    write_peft: impl FnOnce() -> Result<P>,
    write_resume: impl FnOnce(&P) -> Result<R>,
) -> Result<(P, R)> {
    require_new_pair(peft, resume)?;
    cancel.check("Glimmer checkpoint publication")?;
    let adapter = write_peft()?;
    let receipt = write_resume(&adapter)?;
    Ok((adapter, receipt))
}

pub(super) fn read_sealed(path: &Path, cap: u64, hash: &str) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    let limit = cap
        .checked_add(1)
        .ok_or_else(|| invalid("Glimmer checkpoint size overflow"))?;
    let mut file = std::fs::File::open(path)
        .map_err(crate::Error::from)?
        .take(limit);
    file.read_to_end(&mut bytes).map_err(crate::Error::from)?;
    if bytes.len() as u64 > cap || sha256_bytes_hex(&bytes) != hash {
        return Err(invalid("oversized or changed Glimmer checkpoint"));
    }
    Ok(bytes)
}

pub(super) fn restore(
    job: &NativeTrainingJobSpec,
    src: &ResumeSource,
    bundle: &ValidatedResumeBundle,
    shapes: &Shapes,
    device: &Device,
    cancel: &TrainingCancelFlag,
) -> Result<(CandleAdamW, MasterParamMap)> {
    // Bound reopened data by the validated shapes, then attest exactly the
    // buffers decoded below. A changed file must not supply replacement values.
    let payload = shapes
        .values()
        .map(|dims| dims.iter().product::<usize>() as u64 * 4)
        .sum::<u64>();
    let read = |path: &Path, cap: u64, hash: &str| -> Result<Vec<u8>> {
        cancel.check("Glimmer checkpoint read")?;
        read_sealed(path, cap, hash)
    };
    let entry = &bundle.manifest.files[RESUME_OPTIMIZER_FILENAME];
    let opt = read(
        &src.resume_dir.join(RESUME_OPTIMIZER_FILENAME),
        3 * payload + HEADER_BYTES,
        &entry.sha256,
    )?;
    let (optimizer, masters) = CandleAdamW::from_safetensors_bytes_with_shapes_and_master(
        shapes,
        job.optimizer.clone(),
        device,
        &opt,
        bundle.state.optimizer_step,
        Some(cancel),
    )?;
    drop(opt);
    let masters = masters.ok_or_else(|| invalid("Glimmer restore requires F32 masters"))?;
    let peft = read(
        &src.peft_dir.join("adapter_model.safetensors"),
        payload + HEADER_BYTES,
        &bundle.state.peft_weights_sha256,
    )?;
    check_masters(&peft, shapes, &masters)?;
    Ok((optimizer, masters))
}

impl Trainer {
    pub(crate) fn commit(
        &mut self,
        peft: &Path,
        resume: &Path,
        dtype: SafetensorsDType,
    ) -> Result<(PeftExportReceipt, CommittedResumeReceipt)> {
        self.check("Glimmer checkpoint")?;
        require_new_pair(peft, resume)?;
        let step = self.optimizer.step_count();
        if step == 0
            || self.adapter_digest.is_some()
            || !matches!(dtype, SafetensorsDType::F32 | SafetensorsDType::BF16)
        {
            return Err(invalid(
                "expected an uncommitted update and F32/BF16 PEFT export",
            ));
        }
        let metrics = self
            .metrics
            .clone()
            .ok_or_else(|| invalid("no Glimmer update"))?;
        let mut masters = MasterParamMap::new();
        for (key, var) in &self.params {
            self.cancel.check("Glimmer checkpoint transfer")?;
            masters.insert(
                key.clone(),
                var.to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
        }
        let bytes = self
            .optimizer
            .encode_with_master_map(&masters, Some(&self.cancel))?;
        let input = ResumeWriteInput {
            step,
            optimizer_step: step,
            metrics,
            policy_state: self.progress.policy.clone(),
            rng_state: self.progress.rng.state(),
            optimizer_state_safetensors: bytes,
        };
        let payloads: Vec<_> = self
            .targets
            .iter()
            .map(|t| PeftTensorPayload {
                layer: t.layer,
                projection: t.projection,
                rank: t.rank,
                dtype,
                in_features: t.in_features,
                out_features: t.out_features,
                lora_a_bytes: shared::encode_factor(&masters[&t.lora_a_key], dtype),
                lora_b_bytes: shared::encode_factor(&masters[&t.lora_b_key], dtype),
            })
            .collect();
        self.check("Glimmer PEFT export")?;
        let (adapter, receipt) = publish_pair(
            peft,
            resume,
            &self.cancel,
            || {
                Ok(peft_export::write_glimmer_peft_adapter(
                    peft,
                    &self.job.lora,
                    &payloads,
                )?)
            },
            |adapter| {
                self.base.ensure_unchanged().map_err(source_error)?;
                Ok(write_committed_resume(resume, &self.job, adapter, &input)?)
            },
        )?;
        self.adapter_digest = Some(adapter.adapter_digest.clone());
        Ok((adapter, receipt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_pair_preflights_collision_and_finishes_after_publication_cancel() {
        let root = tempfile::tempdir().unwrap();
        let peft = root.path().join("peft");
        let resume = root.path().join("resume");
        let cancel = TrainingCancelFlag::new();
        std::fs::create_dir(&resume).unwrap();
        let result = publish_pair(
            &peft,
            &resume,
            &cancel,
            || -> Result<()> { panic!("PEFT written despite existing resume destination") },
            |_: &()| -> Result<()> { panic!("resume overwritten") },
        );
        assert!(result.is_err());
        assert!(!peft.exists());
        std::fs::remove_dir(&resume).unwrap();
        let (adapter, receipt) = publish_pair(
            &peft,
            &resume,
            &cancel,
            || {
                std::fs::create_dir(&peft).map_err(crate::Error::from)?;
                cancel.cancel();
                Ok(7)
            },
            |adapter| {
                assert_eq!(*adapter, 7);
                assert!(cancel.is_cancelled());
                std::fs::create_dir(&resume).map_err(crate::Error::from)?;
                Ok(11)
            },
        )
        .unwrap();
        assert_eq!((adapter, receipt), (7, 11));
        assert!(peft.is_dir() && resume.is_dir());
        let later_peft = root.path().join("later-peft");
        let later_resume = root.path().join("later-resume");
        let result = publish_pair(
            &later_peft,
            &later_resume,
            &cancel,
            || -> Result<()> { panic!("PEFT written after pre-publication cancellation") },
            |_| -> Result<()> { panic!("resume written after pre-publication cancellation") },
        );
        assert!(matches!(
            result.map_err(to_core),
            Err(core_llm::Error::Canceled)
        ));
        assert!(!later_peft.exists() && !later_resume.exists());
    }

    #[test]
    fn exact_master_must_match_serving_bytes_at_the_export_precision() {
        let shapes = Shapes::from([("factor".into(), vec![1, 2])]);
        let mut masters = MasterParamMap::from([("factor".into(), vec![1.125, 0.123456])]);
        for dtype in [SafetensorsDType::F32, SafetensorsDType::BF16] {
            let bytes = shared::encode_factor(&masters["factor"], dtype);
            let peft = encode_safetensors(
                &[SafetensorsWriteEntry {
                    name: "factor".into(),
                    dtype,
                    shape: vec![1, 2],
                    bytes,
                }],
                &BTreeMap::new(),
            )
            .unwrap();
            check_masters(&peft, &shapes, &masters).unwrap();
            masters.get_mut("factor").unwrap()[0] = -1.125;
            assert!(check_masters(&peft, &shapes, &masters).is_err());
            masters.get_mut("factor").unwrap()[0] = 1.125;
            let wrong = Shapes::from([("factor".into(), vec![2, 1])]);
            assert!(check_masters(&peft, &wrong, &masters).is_err());
        }
    }
}
