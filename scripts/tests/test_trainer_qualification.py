"""Unit tests for SW-7712 independent CPU trainer qualification replay, binding, reuse and matrix reporting."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
import yaml

from scripts.release import glimmer_training, qwen4_lora, trainer_qualification as tq

ROOT = Path(__file__).resolve().parents[2]
SHA_OBS = "a" * 40
SHA_CAND = "b" * 40
TREE_SHA = "c" * 40
QWEN4_ADAPTER_DIGEST = qwen4_lora.fixture()["adapter"]["digest"]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_replay_inputs() -> tuple[dict[str, dict], dict[str, bytes]]:
    payload = b'{"prompt_tokens":[80,81,12,14],"target":[20,21]}\n'
    meta = {
        "heldout_split": {
            "relpath": "splits/heldout.json",
            "bytes": len(payload),
            "sha256": _sha256_bytes(payload),
        }
    }
    return meta, {"heldout_split": payload}


def _base_bundle(
    family: str,
    backend: str,
    objective: str,
    *,
    source_sha: str = SHA_OBS,
) -> tuple[dict, dict[str, bytes]]:
    replay_meta, replay_files = _make_replay_inputs()
    proof = tq.TRAINER_QUALIFICATION_PROOFS[(family, backend, objective)]
    pkg, target, fqn = proof["binding"].split("/", 2)
    req_dev = tq.BACKEND_REQUIRED_DEVICE[backend]
    bundle: dict = {
        "schema": tq.EVIDENCE_SCHEMA,
        "rule_version": tq.RULE_VERSION,
        "family": family,
        "backend": backend,
        "objective": objective,
        "source": {
            "revision": source_sha,
            "tree": TREE_SHA,
            "source_closure_sha256": "1" * 64,
        },
        "executable": {
            "sha256": "2" * 64,
            "package": pkg,
            "target": target,
            "fqn": fqn,
            "cargo_profile": "release",
            "cargo_features": ["model-inference-proof"],
        },
        "device": {
            "backend": backend,
            "expected_devices": [req_dev],
            "actual_devices": [req_dev],
            "hardware_id": "apple-m4-max" if backend == "mlx" else "nvidia-rtx-5090-gpu0",
        },
        "loaded_bytes": {
            "base_weights": {"path": f"{family}/base.safetensors", "bytes": 4096, "sha256": "3" * 64},
            "tokenizer": {"path": f"{family}/tokenizer.json", "bytes": 512, "sha256": "4" * 64},
        },
        "replay_inputs": replay_meta,
    }

    if objective == "numerical":
        ref_half = {
            "loss_terms": {"total_loss": 1.25, "supervised_loss": 1.20, "kl_loss": 0.05},
            "gradients": {"layer0.q_proj.lora_a": [0.10, -0.20, 0.30, 0.40]},
            "optimizer_state": {
                "step": 2,
                "m": {"layer0.q_proj.lora_a": [0.01, -0.02, 0.03, 0.04]},
                "v": {"layer0.q_proj.lora_a": [0.001, 0.002, 0.003, 0.004]},
                "prev_master": {"layer0.q_proj.lora_a": [0.51, -0.51, 0.26, -0.26]},
                "master": {"layer0.q_proj.lora_a": [0.50, -0.50, 0.25, -0.25]},
            },
        }
        bundle["numerical"] = {
            "bf16": {
                "loss_terms": {"total_loss": 1.252, "supervised_loss": 1.201, "kl_loss": 0.051},
                "gradients": {"layer0.q_proj.lora_a": [0.102, -0.199, 0.298, 0.401]},
                "optimizer_state": {
                    "step": 2,
                    "m": {"layer0.q_proj.lora_a": [0.0102, -0.0198, 0.0301, 0.0402]},
                    "v": {"layer0.q_proj.lora_a": [0.00102, 0.00201, 0.00301, 0.00401]},
                    "prev_master": {"layer0.q_proj.lora_a": [0.51, -0.51, 0.26, -0.26]},
                    "master": {"layer0.q_proj.lora_a": [0.501, -0.499, 0.251, -0.249]},
                },
                "reference": deepcopy(ref_half),
                "central_diff": {"analytic": 0.421, "finite_diff": 0.420},
                "kl_grad_diff": {"observed": [0.050, -0.030, 0.020], "expected": [0.051, -0.031, 0.020]},
            },
            "fp32": {
                "loss_terms": {"total_loss": 1.25001, "supervised_loss": 1.20001, "kl_loss": 0.05000},
                "gradients": {"layer0.q_proj.lora_a": [0.10001, -0.20001, 0.30001, 0.40001]},
                "optimizer_state": {
                    "step": 2,
                    "m": {"layer0.q_proj.lora_a": [0.010001, -0.020001, 0.030001, 0.040001]},
                    "v": {"layer0.q_proj.lora_a": [0.0010001, 0.0020001, 0.0030001, 0.0040001]},
                    "prev_master": {"layer0.q_proj.lora_a": [0.51, -0.51, 0.26, -0.26]},
                    "master": {"layer0.q_proj.lora_a": [0.50001, -0.50001, 0.25001, -0.25001]},
                },
                "reference": deepcopy(ref_half),
                "central_diff": {"analytic": 0.4201, "finite_diff": 0.4200},
                "kl_grad_diff": {"observed": [0.05001, -0.03001, 0.02000], "expected": [0.05000, -0.03000, 0.02000]},
            },
            "mutation_controls": [
                {"control": "sign_flip", "rejected": True, "observed_metric": 1.98, "threshold": 0.12},
                {"control": "dropped_kl", "rejected": True, "observed_metric": 0.85, "threshold": 0.08},
                {"control": "stale_moments", "rejected": True, "observed_metric": 0.42, "threshold": 0.05},
            ],
        }
    elif objective == "supervised":
        bundle["heldout_measurements"] = {
            "base_ce": 2.40,
            "adapted_ce": 2.10,
            "frozen_control_drift": 1e-6,
            "update_steps": 6,
            "per_example": [
                {"example_id": "h0", "base_ce": 2.50, "adapted_ce": 2.15, "base_margin": 0.10, "adapted_margin": 0.45},
                {"example_id": "h1", "base_ce": 2.30, "adapted_ce": 2.05, "base_margin": 0.12, "adapted_margin": 0.40},
            ],
        }
        bundle["exported_adapter"] = {
            "digest": "sha256:" + ("a" * 64),
            "files": {
                "adapter_config.json": {"bytes": 256, "sha256": "5" * 64},
                "adapter_model.safetensors": {"bytes": 8192, "sha256": "6" * 64},
            },
            "loaded_for_scoring": True,
            "source_bound_consumption": True,
        }
        bundle["resume_evidence"] = {
            "uninterrupted": {
                "rng_cursor_sha256": "0" * 64,
                "next_sample_id": "sw7707-train-2",
                "step_losses": [2.40, 2.25, 2.15, 2.10],
                "final_adapter_sha256": "7" * 64,
                "final_optimizer_sha256": "8" * 64,
                "final_master": {"w": [0.1, 0.2]},
                "final_m": {"w": [0.01, 0.02]},
                "final_v": {"w": [0.001, 0.002]},
            },
            "resumed": {
                "cancel_after_step": 2,
                "checkpoint_sha256": "9" * 64,
                "rng_cursor_sha256": "0" * 64,
                "next_sample_id": "sw7707-train-2",
                "step_losses": [2.40, 2.25, 2.15, 2.10],
                "final_adapter_sha256": "7" * 64,
                "final_optimizer_sha256": "8" * 64,
                "final_master": {"w": [0.1, 0.2]},
                "final_m": {"w": [0.01, 0.02]},
                "final_v": {"w": [0.001, 0.002]},
            },
        }
        bundle["learning_controls"] = {
            "frozen_control_passed": True,
            "memorization_control_rejected": True,
            "tampered_optimizer_resume_rejected": True,
            "reset_rng_resume_rejected": True,
        }
    else:  # grpo
        bundle["heldout_measurements"] = {
            "base_expected_reward": 0.20,
            "adapted_expected_reward": 0.45,
            "frozen_control_drift": 1e-6,
            "max_replay_logprob_err": 0.0005,
            "update_steps": 4,
            "per_example": [
                {
                    "example_id": "g0",
                    "base_reward": 0.15,
                    "adapted_reward": 0.40,
                    "base_logprob": -1.50,
                    "adapted_logprob": -1.20,
                    "replay_logprob": -1.2005,
                },
                {
                    "example_id": "g1",
                    "base_reward": 0.25,
                    "adapted_reward": 0.50,
                    "base_logprob": -1.40,
                    "adapted_logprob": -1.10,
                    "replay_logprob": -1.1003,
                },
            ],
        }
        bundle["policy_traces"] = [
            {
                "step": i,
                "policy_adapter_sha256": f"{i:064x}",
                "rollout_bundle_sha256": f"{100 + i:064x}",
                "group_size": 8,
                "mean_reward": 0.2 + 0.05 * i,
                "reward_std": 0.12,
                "kl_term": 0.01 * i,
                "policy_loss": -0.05 * i,
                "fresh_rollout": True,
            }
            for i in range(1, 5)
        ]
        bundle["exported_adapter"] = {
            "digest": "sha256:" + ("b" * 64),
            "files": {
                "adapter_config.json": {"bytes": 256, "sha256": "5" * 64},
                "adapter_model.safetensors": {"bytes": 8192, "sha256": "6" * 64},
            },
            "loaded_for_scoring": True,
            "source_bound_consumption": True,
        }
        bundle["resume_evidence"] = {
            "uninterrupted": {
                "rng_cursor_sha256": "0" * 64,
                "next_sample_id": "sw7707-grpo-step-3:[20,21]",
                "step_losses": [-0.05, -0.10, -0.15, -0.20],
                "final_adapter_sha256": "7" * 64,
                "final_optimizer_sha256": "8" * 64,
                "final_master": {"w": [0.1, 0.2]},
                "final_m": {"w": [0.01, 0.02]},
                "final_v": {"w": [0.001, 0.002]},
            },
            "resumed": {
                "cancel_after_step": 2,
                "checkpoint_sha256": "9" * 64,
                "rng_cursor_sha256": "0" * 64,
                "next_sample_id": "sw7707-grpo-step-3:[20,21]",
                "step_losses": [-0.05, -0.10, -0.15, -0.20],
                "final_adapter_sha256": "7" * 64,
                "final_optimizer_sha256": "8" * 64,
                "final_master": {"w": [0.1, 0.2]},
                "final_m": {"w": [0.01, 0.02]},
                "final_v": {"w": [0.001, 0.002]},
            },
        }
        bundle["learning_controls"] = {
            "frozen_control_passed": True,
            "flat_reward_control_rejected": True,
            "permuted_reward_control_rejected": True,
            "tampered_optimizer_resume_rejected": True,
            "reset_rng_resume_rejected": True,
        }

    return tq.seal_evidence_bundle(bundle), replay_files


def _qwen4_consumption(backend: str, source_sha: str = SHA_CAND) -> dict:
    return {
        "backend": backend,
        "source_sha": source_sha,
        "adapter_digest": QWEN4_ADAPTER_DIGEST,
        "consumed_on_audited_build": True,
        "loaded_bytes": {
            "adapter_config.json": {"bytes": 1024, "sha256": "a" * 64},
            "adapter_model.safetensors": {"bytes": 16384, "sha256": "b" * 64},
        },
    }


class TrainerQualificationAC1Tests(unittest.TestCase):
    def test_independent_cpu_reader_regrades_all_12_family_backend_objective_cells(self) -> None:
        for family in tq.FAMILIES:
            for backend in tq.BACKENDS:
                for objective in tq.OBJECTIVES:
                    bundle, _ = _base_bundle(family, backend, objective)
                    grade = tq.regrade_evidence(
                        bundle,
                        expected_family=family,
                        expected_backend=backend,
                        expected_objective=objective,
                        expected_source_sha=SHA_OBS,
                    )
                    self.assertTrue(grade["accepted"], (family, backend, objective, grade["reasons"]))

    def test_controlled_storage_persists_and_verifies_beyond_actions_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev_host = Path(tmp) / "dev-host-root"
            root = tq.controlled_storage_root(env={"DEV_HOST_ROOT": str(dev_host)})
            self.assertEqual(root, dev_host / "campaigns" / "inference" / "trainer-qualification")

            bundle, replay_files = _base_bundle("glimmer", "mlx", "supervised")
            entry = tq.persist_evidence_bundle(
                bundle, root, campaign_id="sw-f413-run-1", replay_files=replay_files
            )
            loaded = tq.load_evidence_bundle(Path(entry["evidence_dir"]), storage_root=root)
            self.assertEqual(loaded, bundle)
            self.assertTrue(tq.regrade_evidence(loaded)["accepted"])

            # Tampering with a retained replay input file on disk must be refused
            replay_file = Path(entry["evidence_dir"]) / "replay_inputs" / "splits" / "heldout.json"
            replay_file.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                tq.load_evidence_bundle(Path(entry["evidence_dir"]), storage_root=root)

    def test_all_12_sw_f413_proofs_are_registered_in_model_inference_proofs_json(self) -> None:
        registry = json.loads((ROOT / "scripts/ci/model-inference-proofs.json").read_text(encoding="utf-8"))
        bindings = {f"{e['package']}/{e['target']}/{e['fqn']}": e for e in registry}
        self.assertEqual(len(tq.TRAINER_QUALIFICATION_PROOFS), 12)
        for (family, backend, objective), spec in tq.TRAINER_QUALIFICATION_PROOFS.items():
            self.assertIn(spec["binding"], bindings, (family, backend, objective))
            self.assertEqual(tq.classify_proof_binding(spec["binding"], backend), (family, backend, objective))


class TrainerQualificationAC2Tests(unittest.TestCase):
    def test_refuses_absent_tampered_stale_and_swapped_evidence(self) -> None:
        # Absent
        self.assertFalse(tq.regrade_evidence(None)["accepted"])  # type: ignore[arg-type]

        # Tampered binding (modifying loaded_bytes without resealing)
        bundle, _ = _base_bundle("glimmer", "candle-cuda", "numerical")
        tampered = deepcopy(bundle)
        tampered["loaded_bytes"]["base_weights"]["bytes"] += 1
        grade = tq.regrade_evidence(tampered)
        self.assertFalse(grade["accepted"])
        self.assertTrue(any("tampered evidence" in r for r in grade["reasons"]))

        # Tampered measurement, learning control, or fidelity_claim without resealing fails binding_digest
        sup, _ = _base_bundle("glimmer", "mlx", "supervised")
        tampered_meas = deepcopy(sup)
        tampered_meas["heldout_measurements"]["per_example"][0]["adapted_ce"] = 2.14
        grade_meas = tq.regrade_evidence(tampered_meas)
        self.assertFalse(grade_meas["accepted"])
        self.assertTrue(any("tampered evidence" in r for r in grade_meas["reasons"]))

        tampered_ctrl = deepcopy(sup)
        tampered_ctrl["learning_controls"]["frozen_control_passed"] = False
        grade_ctrl = tq.regrade_evidence(tampered_ctrl)
        self.assertFalse(grade_ctrl["accepted"])
        self.assertTrue(any("tampered evidence" in r for r in grade_ctrl["reasons"]))

        tampered_claim = deepcopy(sup)
        tampered_claim["fidelity_claim"] = {
            "fidelity_status": tq.REFERENCE_PARITY_ONLY,
            "reference_parity": True,
            "native_fidelity": False,
        }
        grade_claim = tq.regrade_evidence(tampered_claim)
        self.assertFalse(grade_claim["accepted"])
        self.assertTrue(any("tampered evidence" in r for r in grade_claim["reasons"]))

        # Swapped executable binding (valid for another scope, resealed) must be refused
        swapped_exe = deepcopy(bundle)
        other_binding = tq.TRAINER_QUALIFICATION_PROOFS[("qwen4", "mlx", "numerical")]["binding"]
        pkg, target, fqn = other_binding.split("/", 2)
        swapped_exe["executable"].update(package=pkg, target=target, fqn=fqn)
        swapped_exe = tq.seal_evidence_bundle(swapped_exe)
        grade_exe = tq.regrade_evidence(swapped_exe)
        self.assertFalse(grade_exe["accepted"])
        self.assertTrue(any("swapped executable binding" in r for r in grade_exe["reasons"]))

        # Stale rule version
        stale_rule = deepcopy(bundle)
        stale_rule["rule_version"] = "old-rules-v0"
        stale_rule = tq.seal_evidence_bundle(stale_rule)
        self.assertFalse(tq.regrade_evidence(stale_rule)["accepted"])

        # Swapped backend / family / objective
        self.assertFalse(tq.regrade_evidence(bundle, expected_backend="mlx")["accepted"])
        self.assertFalse(tq.regrade_evidence(bundle, expected_family="qwen4")["accepted"])
        self.assertFalse(tq.regrade_evidence(bundle, expected_objective="grpo")["accepted"])

        # Wrong device witness (CPU claiming CUDA)
        wrong_dev = deepcopy(bundle)
        wrong_dev["device"]["actual_devices"] = ["candle-cpu"]
        wrong_dev = tq.seal_evidence_bundle(wrong_dev)
        self.assertFalse(tq.regrade_evidence(wrong_dev)["accepted"])

    def test_refuses_failed_learning_and_mutation_controls(self) -> None:
        # Numerical mutation control not rejected
        num, _ = _base_bundle("qwen4", "mlx", "numerical")
        num["numerical"]["mutation_controls"][0]["rejected"] = False
        num = tq.seal_evidence_bundle(num)
        self.assertFalse(tq.regrade_evidence(num)["accepted"])

        # Supervised memorization control not rejected
        sup, _ = _base_bundle("glimmer", "mlx", "supervised")
        sup["learning_controls"]["memorization_control_rejected"] = False
        sup = tq.seal_evidence_bundle(sup)
        self.assertFalse(tq.regrade_evidence(sup)["accepted"])

        # GRPO flat reward control not rejected + reused rollout trace
        grpo, _ = _base_bundle("qwen4", "candle-cuda", "grpo")
        grpo["learning_controls"]["flat_reward_control_rejected"] = False
        grpo = tq.seal_evidence_bundle(grpo)
        self.assertFalse(tq.regrade_evidence(grpo)["accepted"])
        grpo2, _ = _base_bundle("qwen4", "candle-cuda", "grpo")
        grpo2["policy_traces"][2]["rollout_bundle_sha256"] = grpo2["policy_traces"][0]["rollout_bundle_sha256"]
        grpo2 = tq.seal_evidence_bundle(grpo2)
        self.assertFalse(tq.regrade_evidence(grpo2)["accepted"])

    def test_refuses_unsupported_fidelity_claims_and_q8_uncertainty_violation(self) -> None:
        bundle, _ = _base_bundle("glimmer", "mlx", "supervised")
        # Unsupported native-fidelity claim when native_fidelity is False
        bad_claim = deepcopy(bundle)
        bad_claim["fidelity_claim"] = {
            "fidelity_status": tq.NATIVE_FIDELITY,
            "reference_parity": True,
            "native_fidelity": False,
        }
        bad_claim = tq.seal_evidence_bundle(bad_claim)
        self.assertFalse(tq.regrade_evidence(bad_claim)["accepted"])

        # Valid reference-parity-only claim passes when sealed
        ok_claim = deepcopy(bundle)
        ok_claim["fidelity_claim"] = {
            "fidelity_status": tq.REFERENCE_PARITY_ONLY,
            "reference_parity": True,
            "native_fidelity": False,
        }
        ok_claim = tq.seal_evidence_bundle(ok_claim)
        self.assertTrue(tq.regrade_evidence(ok_claim)["accepted"])

        # Exceeded CUDA Q8 uncertainty bound is refused
        q8_bad = deepcopy(bundle)
        q8_bad["fidelity_claim"] = {
            "fidelity_status": tq.NATIVE_FIDELITY,
            "reference_parity": True,
            "native_fidelity": True,
            "q8_uncertainty_bound": {"measured_drift": 0.08, "bound": 0.05, "bounded": False},
        }
        q8_bad = tq.seal_evidence_bundle(q8_bad)
        self.assertFalse(tq.regrade_evidence(q8_bad)["accepted"])

    def test_old_receipts_remain_historical_and_cannot_satisfy_new_qualification(self) -> None:
        historical = {
            "schema": glimmer_training.HISTORICAL_SCHEMA,
            "accepted": True,
            "request": {"backend": "mlx", "mode": "supervised"},
        }
        self.assertTrue(glimmer_training.is_historical_receipt(historical))
        with self.assertRaises(ValueError):
            glimmer_training.verify_replayable_evidence(historical, "mlx", "supervised")

    def test_relevant_source_diff_reuses_unaffected_proofs_and_expires_affected_ones(self) -> None:
        mlx_glimmer, _ = _base_bundle("glimmer", "mlx", "supervised", source_sha=SHA_OBS)
        cuda_qwen4, _ = _base_bundle("qwen4", "candle-cuda", "grpo", source_sha=SHA_OBS)

        # Unrelated doc/media change: BOTH proofs remain reusable
        unrelated = ["docs/guide/something.md", "crates/media/candle-gen/src/lib.rs"]
        r1 = tq.validate_trial_branch_reuse(mlx_glimmer, SHA_CAND, changed_paths=unrelated)
        r2 = tq.validate_trial_branch_reuse(cuda_qwen4, SHA_CAND, changed_paths=unrelated)
        self.assertEqual(r1["disposition"], "reused")
        self.assertEqual(r2["disposition"], "reused")

        # Candle Qwen4 change expires candle-cuda/qwen4, does NOT expire mlx/glimmer
        candle_qwen4_diff = ["crates/llm/candle-llm/src/models/qwen35/training/grpo.rs"]
        self.assertEqual(
            tq.validate_trial_branch_reuse(mlx_glimmer, SHA_CAND, changed_paths=candle_qwen4_diff)["disposition"],
            "reused",
        )
        with self.assertRaises(ValueError):
            tq.validate_trial_branch_reuse(cuda_qwen4, SHA_CAND, changed_paths=candle_qwen4_diff)

        # Shared training contract change (both training.rs and training/*) expires BOTH
        for shared_path in (
            "crates/contracts/core-llm/src/training.rs",
            "crates/contracts/core-llm/src/training/grpo.rs",
        ):
            with self.assertRaises(ValueError):
                tq.validate_trial_branch_reuse(mlx_glimmer, SHA_CAND, changed_paths=[shared_path])
            with self.assertRaises(ValueError):
                tq.validate_trial_branch_reuse(cuda_qwen4, SHA_CAND, changed_paths=[shared_path])

        # Real Qwen4 model paths invalidate only their own backend's Qwen4 proofs
        mlx_qwen4, _ = _base_bundle("qwen4", "mlx", "supervised", source_sha=SHA_OBS)
        mlx_qwen4_diff = ["crates/llm/mlx-llm/src/models/qwen35/qwen4.rs"]
        with self.assertRaises(ValueError):
            tq.validate_trial_branch_reuse(mlx_qwen4, SHA_CAND, changed_paths=mlx_qwen4_diff)
        self.assertEqual(
            tq.validate_trial_branch_reuse(cuda_qwen4, SHA_CAND, changed_paths=mlx_qwen4_diff)["disposition"],
            "reused",
        )
        self.assertEqual(
            tq.validate_trial_branch_reuse(mlx_glimmer, SHA_CAND, changed_paths=mlx_qwen4_diff)["disposition"],
            "reused",
        )

        candle_qwen4_model_diff = ["crates/llm/candle-llm/src/models/qwen35/qwen4.rs"]
        with self.assertRaises(ValueError):
            tq.validate_trial_branch_reuse(cuda_qwen4, SHA_CAND, changed_paths=candle_qwen4_model_diff)
        self.assertEqual(
            tq.validate_trial_branch_reuse(mlx_qwen4, SHA_CAND, changed_paths=candle_qwen4_model_diff)["disposition"],
            "reused",
        )
        self.assertEqual(
            tq.validate_trial_branch_reuse(mlx_glimmer, SHA_CAND, changed_paths=candle_qwen4_model_diff)["disposition"],
            "reused",
        )

        # Executed model & shared-kernel dependencies invalidate Glimmer CUDA retained evidence
        cuda_glimmer, _ = _base_bundle("glimmer", "candle-cuda", "supervised", source_sha=SHA_OBS)
        for path in (
            "crates/llm/candle-llm/src/models/llama.rs",
            "crates/llm/candle-llm/src/primitives/projection.rs",
            "crates/kernels/src/cuda.rs",
        ):
            with self.assertRaises(ValueError, msg=path):
                tq.validate_trial_branch_reuse(cuda_glimmer, SHA_CAND, changed_paths=[path])

        # Shared model roots invalidate their respective backend/family
        with self.assertRaises(ValueError):
            tq.validate_trial_branch_reuse(
                cuda_qwen4, SHA_CAND, changed_paths=["crates/llm/candle-llm/src/models/qwen35.rs"]
            )
        with self.assertRaises(ValueError):
            tq.validate_trial_branch_reuse(
                mlx_qwen4, SHA_CAND, changed_paths=["crates/llm/mlx-llm/src/models/qwen35.rs"]
            )

    def test_resume_length_mismatch_returns_rejected_cell_with_none_max_loss_diff(self) -> None:
        sup, _ = _base_bundle("glimmer", "mlx", "supervised")
        sup["resume_evidence"]["uninterrupted"]["step_losses"] = [1.0, 0.5]
        sup["resume_evidence"]["resumed"]["step_losses"] = [1.0]
        sup = tq.seal_evidence_bundle(sup)
        grade = tq.regrade_evidence(sup)
        self.assertFalse(grade["accepted"])
        self.assertIsNone(grade["metrics"]["resume"]["max_loss_diff"])
        self.assertTrue(any("step_losses length mismatch" in r for r in grade["reasons"]))

    def test_resume_rejects_mismatched_rng_cursor_or_next_sample_id(self) -> None:
        # Different uninterrupted vs resumed rng_cursor_sha256 must be rejected even when all else matches.
        sup, _ = _base_bundle("glimmer", "mlx", "supervised")
        sup["resume_evidence"]["uninterrupted"]["rng_cursor_sha256"] = "1" * 64
        sup["resume_evidence"]["resumed"]["rng_cursor_sha256"] = "2" * 64
        sup = tq.seal_evidence_bundle(sup)
        grade = tq.regrade_evidence(sup)
        self.assertFalse(grade["accepted"])
        self.assertTrue(any("rng_cursor_sha256" in r for r in grade["reasons"]), grade["reasons"])
        self.assertEqual(grade["metrics"]["resume"]["uninterrupted_rng_cursor_sha256"], "1" * 64)
        self.assertEqual(grade["metrics"]["resume"]["resumed_rng_cursor_sha256"], "2" * 64)

        # Different uninterrupted vs resumed next_sample_id must also be rejected.
        grpo, _ = _base_bundle("qwen4", "candle-cuda", "grpo")
        grpo["resume_evidence"]["uninterrupted"]["next_sample_id"] = "sw7707-grpo-step-3:[20,21]"
        grpo["resume_evidence"]["resumed"]["next_sample_id"] = "sw7707-grpo-step-3:[30,31]"
        grpo = tq.seal_evidence_bundle(grpo)
        grade2 = tq.regrade_evidence(grpo)
        self.assertFalse(grade2["accepted"])
        self.assertTrue(any("next_sample_id" in r for r in grade2["reasons"]), grade2["reasons"])
        self.assertEqual(
            grade2["metrics"]["resume"]["uninterrupted_next_sample_id"],
            "sw7707-grpo-step-3:[20,21]",
        )
        self.assertEqual(
            grade2["metrics"]["resume"]["resumed_next_sample_id"],
            "sw7707-grpo-step-3:[30,31]",
        )

    def test_numerical_master_delta_cosine_rejects_unchanged_and_reversed_updates(self) -> None:
        # prev=[0.5, -0.5], expected=[0.499, -0.499] -> exp_delta=[-0.001, 0.001]
        for label, bad_master in (
            ("unchanged", [0.5, -0.5]),
            ("reversed", [0.501, -0.501]),
        ):
            num, _ = _base_bundle("qwen4", "candle-cuda", "numerical")
            fp32 = num["numerical"]["fp32"]
            fp32["optimizer_state"]["prev_master"] = {"layer0.q_proj.lora_a": [0.5, -0.5]}
            fp32["optimizer_state"]["master"] = {"layer0.q_proj.lora_a": bad_master}
            fp32["reference"]["optimizer_state"]["prev_master"] = {"layer0.q_proj.lora_a": [0.5, -0.5]}
            fp32["reference"]["optimizer_state"]["master"] = {"layer0.q_proj.lora_a": [0.499, -0.499]}
            num = tq.seal_evidence_bundle(num)
            grade = tq.regrade_evidence(num)
            self.assertFalse(grade["accepted"], f"{label} master update must be rejected")
            self.assertTrue(
                any("master_delta" in r and "cosine" in r for r in grade["reasons"]),
                (label, grade["reasons"]),
            )

    def test_grpo_odds_ratio_uses_per_prompt_rewarded_odds_not_exp_logprob_diff(self) -> None:
        # 0.50 -> 0.52: odds_base = 1.0, odds_adapted = 0.52/0.48 = 1.08333... >= 1.05 (passes!)
        # Old exp(log(0.52) - log(0.50)) = 1.04 < 1.05 would have falsely rejected.
        grpo, _ = _base_bundle("glimmer", "mlx", "grpo")
        lp_base = math.log(0.50)
        lp_adapted = math.log(0.52)
        grpo["heldout_measurements"]["base_expected_reward"] = 0.50
        grpo["heldout_measurements"]["adapted_expected_reward"] = 0.52
        grpo["heldout_measurements"]["max_replay_logprob_err"] = 0.0
        grpo["heldout_measurements"]["per_example"] = [
            {
                "example_id": "g0",
                "base_reward": 0.50,
                "adapted_reward": 0.52,
                "base_logprob": lp_base,
                "adapted_logprob": lp_adapted,
                "replay_logprob": lp_adapted,
            },
            {
                "example_id": "g1",
                "base_reward": 0.50,
                "adapted_reward": 0.52,
                "base_logprob": lp_base,
                "adapted_logprob": lp_adapted,
                "replay_logprob": lp_adapted,
            },
        ]
        grpo = tq.seal_evidence_bundle(grpo)
        grade = tq.regrade_evidence(grpo)
        self.assertTrue(grade["accepted"], grade["reasons"])
        self.assertAlmostEqual(grade["metrics"]["odds_ratio_gain"], 0.52 / 0.48, places=6)

    def test_retain_fails_closed_when_replay_inputs_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "storage"
            ev_dir = Path(tmp) / "staged"
            ev_dir.mkdir(parents=True)
            bundle, _ = _base_bundle("glimmer", "mlx", "supervised")
            (ev_dir / "trainer-qualification-evidence.json").write_bytes(tq.canonical_bytes(bundle))
            with self.assertRaises(ValueError):
                tq.retain_workflow_evidence(ev_dir, root, campaign_id="sw-f413-missing-replay")

    def test_rust_emitted_bundle_layout_and_precision_mode_accepted_by_retain_and_regrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "storage"
            ev_dir = Path(tmp) / "model-proof-output"
            # 1. Supervised bundle under <family>-<backend>-<objective>/
            sup, sup_replay = _base_bundle("qwen4", "candle-cuda", "supervised")
            sup_cell = ev_dir / "qwen4-candle-cuda-supervised"
            (sup_cell / "replay_inputs" / "splits").mkdir(parents=True)
            (sup_cell / "replay_inputs" / "splits" / "heldout.json").write_bytes(
                sup_replay["heldout_split"]
            )
            (sup_cell / "trainer-qualification-evidence.json").write_bytes(tq.canonical_bytes(sup))

            # 2. Numerical bundle with single active precision_mode ("fp32" for MLX, "bf16" for CUDA)
            num_mlx, num_replay = _base_bundle("glimmer", "mlx", "numerical")
            num_mlx["numerical"] = {
                "precision_mode": "fp32",
                "fp32": num_mlx["numerical"]["fp32"],
                "mutation_controls": num_mlx["numerical"]["mutation_controls"],
            }
            num_mlx = tq.seal_evidence_bundle(num_mlx)
            num_cell = ev_dir / "glimmer-mlx-numerical"
            (num_cell / "replay_inputs" / "splits").mkdir(parents=True)
            (num_cell / "replay_inputs" / "splits" / "heldout.json").write_bytes(
                num_replay["heldout_split"]
            )
            (num_cell / "trainer-qualification-evidence.json").write_bytes(
                tq.canonical_bytes(num_mlx)
            )

            num_cuda, num_cuda_replay = _base_bundle("qwen4", "candle-cuda", "numerical")
            num_cuda["numerical"] = {
                "precision_mode": "bf16",
                "bf16": num_cuda["numerical"]["bf16"],
                "mutation_controls": num_cuda["numerical"]["mutation_controls"],
            }
            num_cuda = tq.seal_evidence_bundle(num_cuda)
            cuda_cell = ev_dir / "qwen4-candle-cuda-numerical"
            (cuda_cell / "replay_inputs" / "splits").mkdir(parents=True)
            (cuda_cell / "replay_inputs" / "splits" / "heldout.json").write_bytes(
                num_cuda_replay["heldout_split"]
            )
            (cuda_cell / "trainer-qualification-evidence.json").write_bytes(
                tq.canonical_bytes(num_cuda)
            )

            retained = tq.retain_workflow_evidence(ev_dir, root, campaign_id="sw-f413-rust-emit")
            self.assertEqual(len(retained), 3)
            for entry in retained:
                loaded = tq.load_evidence_bundle(Path(entry["evidence_dir"]), storage_root=root)
                grade = tq.regrade_evidence(loaded)
                self.assertTrue(grade["accepted"], (entry["family"], entry["backend"], entry["objective"], grade["reasons"]))

    @unittest.skipUnless(os.name == "posix", "POSIX symlink test")
    def test_symlink_rejection_in_persist_retain_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            outside = base / "outside"
            outside.mkdir()
            bundle, replay_files = _base_bundle("glimmer", "mlx", "supervised")

            # 1. Ancestor symlink under storage_root rejected BEFORE mkdir
            storage_anc = base / "storage-anc"
            (storage_anc / "camp-1").mkdir(parents=True)
            (storage_anc / "camp-1" / "evidence").symlink_to(outside)
            with self.assertRaises(ValueError):
                tq.persist_evidence_bundle(bundle, storage_anc, campaign_id="camp-1", replay_files=replay_files)
            self.assertEqual(list(outside.iterdir()), [])

            # 2. Dangling storage-index.json symlink rejected before write
            storage_idx = base / "storage-idx"
            (storage_idx / "camp-2").mkdir(parents=True)
            (storage_idx / "camp-2" / "storage-index.json").symlink_to(outside / "nonexistent-index.json")
            with self.assertRaises(ValueError):
                tq.persist_evidence_bundle(bundle, storage_idx, campaign_id="camp-2", replay_files=replay_files)
            self.assertFalse((outside / "nonexistent-index.json").exists())

            # 3. Symlinked parent directory under evidence_dir rejected in retain_workflow_evidence
            ev_root = base / "staged-sym"
            ev_root.mkdir()
            real_sub = outside / "sub"
            real_sub.mkdir()
            (real_sub / "trainer-qualification-evidence.json").write_bytes(tq.canonical_bytes(bundle))
            (ev_root / "linked").symlink_to(real_sub)
            with self.assertRaises(ValueError):
                tq.retain_workflow_evidence(ev_root, base / "storage-ok", campaign_id="camp-3")

            # 4. Symlinked evidence.json rejected by load_evidence_bundle even without explicit storage_root
            storage_load = base / "storage-load"
            entry = tq.persist_evidence_bundle(
                bundle, storage_load, campaign_id="camp-4", replay_files=replay_files
            )
            ev_dir = Path(entry["evidence_dir"])
            moved = outside / "evidence.json"
            (ev_dir / "evidence.json").rename(moved)
            (ev_dir / "evidence.json").symlink_to(moved)
            with self.assertRaises(ValueError):
                tq.load_evidence_bundle(ev_dir)


class TrainerQualificationAC3Tests(unittest.TestCase):
    def _full_bundles(self, source_sha: str = SHA_OBS) -> dict:
        bundles = {}
        for family in tq.FAMILIES:
            for backend in tq.BACKENDS:
                for objective in tq.OBJECTIVES:
                    bundles[(family, backend, objective)] = _base_bundle(
                        family, backend, objective, source_sha=source_sha
                    )[0]
        return bundles

    def test_matrix_reports_by_family_backend_objective_and_reuses_valid_outputs(self) -> None:
        bundles = self._full_bundles(source_sha=SHA_OBS)
        matrix = tq.build_qualification_matrix(
            bundles,
            candidate_sha=SHA_CAND,
            changed_paths_by_source={SHA_OBS: ["docs/README.md"]},
            qwen4_adapter_consumption={b: _qwen4_consumption(b, SHA_CAND) for b in tq.BACKENDS},
        )
        self.assertTrue(matrix["accepted"])
        self.assertEqual(matrix["broken_backends"], [])
        self.assertEqual(len(matrix["reused_cells"]), 12)
        md = tq.render_markdown_summary(matrix)
        self.assertIn("`glimmer` | `mlx` | `numerical`", md)
        self.assertIn("`qwen4` | `candle-cuda` | `grpo`", md)
        self.assertIn("Source-bound Qwen4 Adapter Consumption", md)

    def test_broken_backend_cannot_hide_behind_passing_backend(self) -> None:
        bundles = self._full_bundles(source_sha=SHA_CAND)
        # Break candle-cuda/qwen4/grpo while mlx passes every single cell
        broken = bundles[("qwen4", "candle-cuda", "grpo")]
        broken["learning_controls"]["flat_reward_control_rejected"] = False
        bundles[("qwen4", "candle-cuda", "grpo")] = tq.seal_evidence_bundle(broken)
        matrix = tq.build_qualification_matrix(
            bundles,
            candidate_sha=SHA_CAND,
            qwen4_adapter_consumption={b: _qwen4_consumption(b, SHA_CAND) for b in tq.BACKENDS},
        )
        self.assertFalse(matrix["accepted"])
        self.assertEqual(matrix["broken_backends"], ["candle-cuda"])
        self.assertTrue(matrix["backends"]["mlx"]["accepted"])
        self.assertFalse(matrix["backends"]["candle-cuda"]["accepted"])
        self.assertIn("qwen4/candle-cuda/grpo", matrix["failed_cells"])
        md = tq.render_markdown_summary(matrix)
        self.assertIn("cannot hide behind passing backends", md)
        self.assertIn("`candle-cuda`", md)

    def test_missing_qwen4_source_bound_adapter_consumption_fails_backend(self) -> None:
        bundles = self._full_bundles(source_sha=SHA_CAND)
        bad_consumption = {
            "mlx": _qwen4_consumption("mlx", SHA_CAND),
            "candle-cuda": _qwen4_consumption("candle-cuda", SHA_OBS),  # wrong source SHA!
        }
        matrix = tq.build_qualification_matrix(
            bundles,
            candidate_sha=SHA_CAND,
            qwen4_adapter_consumption=bad_consumption,
        )
        self.assertFalse(matrix["accepted"])
        self.assertEqual(matrix["broken_backends"], ["candle-cuda"])
        self.assertIn("qwen4/candle-cuda/adapter-consumption", matrix["failed_cells"])

    def test_missing_observed_sha_in_changed_paths_by_source_fails_closed(self) -> None:
        bundles = self._full_bundles(source_sha=SHA_OBS)
        matrix = tq.build_qualification_matrix(
            bundles,
            candidate_sha=SHA_CAND,
            changed_paths_by_source={},  # SHA_OBS missing -> must fail closed, never default to []
            qwen4_adapter_consumption={b: _qwen4_consumption(b, SHA_CAND) for b in tq.BACKENDS},
        )
        self.assertFalse(matrix["accepted"])
        self.assertEqual(matrix["reused_cells"], [])
        self.assertEqual(len(matrix["failed_cells"]), 12)
        self.assertEqual(matrix["broken_backends"], ["candle-cuda", "mlx"])
        cell = matrix["cells"]["glimmer"]["mlx"]["numerical"]
        self.assertEqual(cell["status"], "stale")
        self.assertTrue(any("missing changed_paths_by_source" in r for r in cell["reasons"]))

    def test_multiple_bundles_per_cell_selects_valid_fresh_regardless_of_hash_order(self) -> None:
        fresh_bundle, fresh_replay = _base_bundle("glimmer", "mlx", "supervised", source_sha=SHA_CAND)
        fresh_sha = hashlib.sha256(tq.canonical_bytes(fresh_bundle)).hexdigest()[:16]

        # Find two stale older bundles: one whose hash prefix sorts AFTER fresh_sha, and one BEFORE.
        stale_after: tuple[dict, dict[str, bytes]] | None = None
        stale_before: tuple[dict, dict[str, bytes]] | None = None
        for idx in range(500):
            cand, cand_replay = _base_bundle("glimmer", "mlx", "supervised", source_sha=SHA_OBS)
            cand["device"]["hardware_id"] = f"apple-m4-max-variant-{idx}"
            cand = tq.seal_evidence_bundle(cand)
            cand_sha = hashlib.sha256(tq.canonical_bytes(cand)).hexdigest()[:16]
            if stale_after is None and cand_sha > fresh_sha:
                stale_after = (cand, cand_replay)
            if stale_before is None and cand_sha < fresh_sha:
                stale_before = (cand, cand_replay)
            if stale_after is not None and stale_before is not None:
                break
        self.assertIsNotNone(stale_after)
        self.assertIsNotNone(stale_before)

        for label, (stale_bundle, stale_replay) in (
            ("stale_sorts_last", stale_after),
            ("stale_sorts_first", stale_before),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "storage"
                campaign_id = f"camp-{label}"
                # Persist all 12 fresh cells, plus the extra stale bundle for glimmer/mlx/supervised.
                for family in tq.FAMILIES:
                    for backend in tq.BACKENDS:
                        for objective in tq.OBJECTIVES:
                            if (family, backend, objective) == ("glimmer", "mlx", "supervised"):
                                b, r = fresh_bundle, fresh_replay
                            else:
                                b, r = _base_bundle(family, backend, objective, source_sha=SHA_CAND)
                            tq.persist_evidence_bundle(b, root, campaign_id=campaign_id, replay_files=r)
                tq.persist_evidence_bundle(
                    stale_bundle, root, campaign_id=campaign_id, replay_files=stale_replay
                )

                campaign_dir = root / campaign_id
                loaded = tq.load_campaign_bundles(campaign_dir)
                self.assertEqual(len(loaded[("glimmer", "mlx", "supervised")]), 2, label)

                mat = tq.build_qualification_matrix(
                    loaded,
                    candidate_sha=SHA_CAND,
                    changed_paths_by_source={
                        SHA_OBS: ["crates/llm/mlx-llm/src/models/qwen35/training/glimmer/learning_and_resume.rs"]
                    },
                    qwen4_adapter_consumption={b: _qwen4_consumption(b, SHA_CAND) for b in tq.BACKENDS},
                )
                self.assertTrue(mat["accepted"], (label, mat["failed_cells"]))
                cell = mat["cells"]["glimmer"]["mlx"]["supervised"]
                self.assertEqual(cell["status"], "passed", label)
                self.assertEqual(cell["disposition"], "fresh", label)
                self.assertEqual(cell["source_sha"], SHA_CAND, label)
                self.assertEqual(cell["binding_digest"], fresh_bundle["binding_digest"], label)

    def test_manual_trainer_qualification_workflow_is_dispatch_only_and_wired(self) -> None:
        wf_path = ROOT / ".github" / "workflows" / "trainer-qualification.yml"
        self.assertTrue(wf_path.is_file())
        raw = wf_path.read_text(encoding="utf-8")
        doc = yaml.safe_load(raw)
        events = doc.get("on", doc.get(True))
        self.assertEqual(set(events), {"workflow_dispatch"})
        inputs = events["workflow_dispatch"]["inputs"]
        self.assertIn("storage_root", inputs)
        self.assertIn("publish_retained_artifact", inputs)
        self.assertIn("scripts/release/trainer_qualification.py retain", raw)
        self.assertIn("scripts/release/trainer_qualification.py matrix", raw)
        self.assertIn("GITHUB_STEP_SUMMARY", raw)
        self.assertIn("TRAINER_QUALIFICATION_CAMPAIGN_DIR", raw)
        self.assertIn("retention-days: 90", raw)
        self.assertIn("refusing to silently discard retained evidence", raw)


if __name__ == "__main__":
    unittest.main()
