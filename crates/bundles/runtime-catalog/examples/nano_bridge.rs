//! Private CPU consumer for SW-7720. Only the two frozen synthetic cases are reachable.
use core_llm::{
    adapter::nemochonk::{reference, validate_peft_adapter},
    training::*,
    LlmAdapterSpec,
};
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{self, Read},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

macro_rules! fixture {
    ($file:literal) => {
        include_bytes!(concat!("../../../llm/testdata/nemochonk/training/", $file))
    };
}

const JOB: &[u8] = fixture!("job.json");
const BASE: &[u8] = fixture!("rollout.json");
const ADAPTED: &[u8] = fixture!("reference.json");
const BASE_REQUEST: &[u8] = fixture!("base.request.json");
const ADAPTED_REQUEST: &[u8] = fixture!("reference.request.json");
const BASE_RECEIPT: &[u8] = fixture!("base.receipt.json");
const ADAPTED_RECEIPT: &[u8] = fixture!("reference.receipt.json");

fn verify_reference(path: &str, base: &TrainingBaseSpec) -> Result<()> {
    let spec = LlmAdapterSpec::from_source(path)
        .with_expected_digest(reference::DIGEST)
        .with_expected_base_model(&base.repo_id)
        .with_expected_base_config_sha256(&base.config_sha256);
    let checked = validate_peft_adapter(&spec)?;
    if checked.identity.adapter_digest != reference::DIGEST {
        return Err("wrong serving adapter".into());
    }
    Ok(())
}

// Freeze wire bytes separately from the native canonical identities. Reject changed
// bytes before parsing so unknown fields cannot disappear during decoding.
fn check(job_bytes: &[u8], rows: &[u8], request: &[u8], peft: Option<&str>) -> Result<Value> {
    let (expected_rows, expected_request, receipt) = match peft {
        None => (BASE, BASE_REQUEST, BASE_RECEIPT),
        Some(_) => (ADAPTED, ADAPTED_REQUEST, ADAPTED_RECEIPT),
    };
    if job_bytes != JOB || rows != expected_rows || request != expected_request {
        return Err("expected the exact synthetic job, group and fixture request".into());
    }
    let job: NativeTrainingJobSpec = serde_json::from_slice(job_bytes)?;
    let bundle: RolloutInterchangeBundle = serde_json::from_slice(rows)?;
    let req: Value = serde_json::from_slice(request)?;
    let expected: Value = serde_json::from_slice(receipt)?;
    let policy: PolicyIdentity = serde_json::from_value(req["policy"].clone())?;
    let base = TrainingBaseSpec::official_nemo_chonk_nano();
    job.base.check_compatible(&base)?;
    if let Some(path) = peft {
        verify_reference(path, &base)?;
    }
    if req["schema_version"] != "sceneworks.nano_fixture.v1"
        || req["training_grant"] != false
        || req["job_digest"] != job.identity_digest()?
        || policy.adapter_digest.as_deref() != peft.map(|_| reference::DIGEST)
        || policy.policy_version != next_grpo_policy_version("base", u32::from(peft.is_some()))
    {
        return Err("fixture request does not bind the expected policy".into());
    }

    // An isolated test lookup for two pinned synthetic bundles. No authority
    // is obtained from stdin or the submitted rollout, or returned to a trainer.
    let manifest = expected["dataset_manifest_digest"].clone();
    let digest = expected["bundle_digest"].clone();
    let permissions = DataPermissionBinding {
        training_authorized: true,
        derived_data_authorized: true,
        destination: TrainingDestinationKind::LocalNativeTraining,
        external_use_approved: false,
        permission_digest: expected["permission_digest"]
            .as_str()
            .ok_or("missing permission")?
            .into(),
        denied_or_quarantined: false,
    };
    let lookup = TrustedRolloutPermissionAuthority::new(move |m, d| {
        Ok((manifest == m && digest == d).then(|| permissions.clone()))
    });
    let (checked, eligibility) = validate_grpo_job_and_bundle(&job, &bundle, &policy, &lookup)?;
    let attempts: Vec<_> = bundle
        .episodes
        .iter()
        .flat_map(|e| e.turns.iter().map(|t| &t.attempt_id))
        .collect();
    let actual = json!({
        "job_digest":job.identity_digest()?, "bundle_digest":checked.bundle_digest,
        "dataset_manifest_digest":checked.dataset_manifest_digest,
        "permission_digest":bundle.permissions.permission_digest,
        "policy":policy, "group_id":bundle.episodes[0].group_id,
        "attempts":attempts, "trainable_tokens":checked.trainable_token_count,
        "flat_reward":matches!(eligibility, GrpoGroupEligibility::FlatReward { .. }),
        "schema_version":"devworks.nano_bridge.v1", "backend":"portable",
        "fixture_producer_revision":job.producer_revision,
    });
    if actual != expected || req["group_id"] != actual["group_id"] {
        return Err("portable receipt differs from DevWorks".into());
    }
    Ok(actual)
}

// The parent supplies its reviewed checkout pin independently of both
// the archived producer and the request. Cargo tracks this build-time input.
fn check_revision(expected: &str) -> Result<()> {
    let built = option_env!("DW_NANO_RUNTIME_COMMIT").ok_or("unpinned metadata consumer")?;
    if expected != built
        || built.len() != 40
        || built.bytes().all(|b| b == b'0')
        || !built
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("unexpected metadata consumer revision".into());
    }
    Ok(())
}

fn run() -> Result<Value> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, path] if cmd == "reference" => {
            let receipt = reference::write(Path::new(path))?;
            Ok(json!({"adapter_digest":receipt.adapter_digest}))
        }
        [spec, job, input, group, flag, revision, rest @ ..]
            if spec == "--job-spec" && input == "--group-input" && flag == "--consumer-commit" =>
        {
            check_revision(revision)?;
            let peft = match rest {
                [] => None,
                [flag, path] if flag == "--reference-peft" => Some(path.as_str()),
                _ => return Err("invalid policy selection".into()),
            };
            let mut request = Vec::new();
            io::stdin().lock().take(4096).read_to_end(&mut request)?;
            check(&fs::read(job)?, &fs::read(group)?, &request, peft)
        }
        _ => Err("expected a portable group or reference export".into()),
    }
}

fn main() -> Result<()> {
    serde_json::to_writer_pretty(io::stdout().lock(), &run()?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_native_receipts_match_the_portable_producer() -> Result<()> {
        let actual = check(JOB, BASE, BASE_REQUEST, None)?;
        assert_eq!(serde_json::to_vec_pretty(&actual)?, BASE_RECEIPT);
        assert!(actual.get("runtime_commit").is_none());
        assert!(check_revision(actual["fixture_producer_revision"].as_str().unwrap()).is_err());

        let dir = env::temp_dir().join(format!("sw7720-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.to_str().ok_or("non-UTF8 fixture path")?;
        let result = (|| -> Result<()> {
            let witness = dir.join("peft");
            reference::write(&witness)?;
            let source = witness.to_str().ok_or("non-UTF8 reference path")?;
            let adapted = check(JOB, ADAPTED, ADAPTED_REQUEST, Some(source))?;
            assert_eq!(serde_json::to_vec_pretty(&adapted)?, ADAPTED_RECEIPT);
            assert_ne!(actual["bundle_digest"], adapted["bundle_digest"]);
            assert_ne!(actual["group_id"], adapted["group_id"]);
            assert!(check(JOB, ADAPTED, ADAPTED_REQUEST, Some(path)).is_err());
            let weights = witness.join("adapter_model.safetensors");
            let mut bytes = fs::read(&weights)?;
            *bytes.last_mut().unwrap() ^= 1;
            fs::write(weights, bytes)?;
            assert!(check(JOB, ADAPTED, ADAPTED_REQUEST, Some(source)).is_err());
            Ok(())
        })();
        fs::remove_dir_all(dir)?;
        result
    }

    #[test]
    fn synthetic_requests_cannot_change_scope_or_grant_training() -> Result<()> {
        let mut request: Value = serde_json::from_slice(BASE_REQUEST)?;
        request["training_grant"] = json!(true);
        for bytes in [
            b"".as_slice(),
            BASE,
            BASE_RECEIPT,
            ADAPTED_REQUEST,
            &serde_json::to_vec(&request)?,
        ] {
            assert!(check(JOB, BASE, bytes, None).is_err());
        }
        assert!(check(JOB, BASE, BASE_REQUEST, Some("unused")).is_err());
        assert!(check(JOB, ADAPTED, BASE_REQUEST, None).is_err());
        assert!(check(JOB, ADAPTED, ADAPTED_REQUEST, None).is_err());
        let mut job: Value = serde_json::from_slice(JOB)?;
        job["base"]["revision"] = json!("unreviewed");
        assert!(check(&serde_json::to_vec(&job)?, BASE, BASE_REQUEST, None).is_err());
        for pointer in [
            "/permissions/training_authorized",
            "/episodes/0/turns/0/action_mask/4",
            "/episodes/0/turns/0/processed_logprobs/0",
            "/episodes/0/policy/policy_version",
            "/episodes/1/turns/0/attempt_id",
            "/episodes/0/reward/score",
        ] {
            let mut rows: Value = serde_json::from_slice(BASE)?;
            *rows.pointer_mut(pointer).unwrap() = Value::Null;
            assert!(check(JOB, &serde_json::to_vec(&rows)?, BASE_REQUEST, None).is_err());
        }
        Ok(())
    }
}
