#!/usr/bin/env python3
"""Tests for the frozen Qwen3.8 LoRA compatibility fixture, licenses, and micro reference."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import generate_qwen38_lora_micro_reference as micro_gen
from scripts.release import build_release, cut_release


class Qwen38LoraFixtureTests(unittest.TestCase):
    def test_compatibility_fixture_matches_base_config_and_manifest(self) -> None:
        fixture = json.loads((ROOT / "release/qwen38-lora-fixture.json").read_text(encoding="utf-8"))
        self.assertEqual(fixture["kind"], "qwen38-lora-compatibility-fixture")

        config_bytes = (ROOT / fixture["base_model"]["reference_config_path"]).read_bytes()
        ref_config_sha = hashlib.sha256(config_bytes).hexdigest()
        self.assertEqual(ref_config_sha, fixture["base_model"]["reference_config_sha256"])
        upstream_config_sha = hashlib.sha256(config_bytes.rstrip(b"\n")).hexdigest()
        self.assertEqual(upstream_config_sha, fixture["base_model"]["config_sha256"])

        cfg_sha_adp = fixture["adapter"]["files"]["adapter_config.json"]["sha256"]
        wts_sha_adp = fixture["adapter"]["files"]["adapter_model.safetensors"]["sha256"]
        for fname, file_meta in fixture["adapter"]["files"].items():
            git_oid = file_meta.get("git_oid")
            self.assertIsInstance(git_oid, str, f"missing git_oid for {fname}")
            self.assertIsNotNone(
                re.fullmatch(r"[0-9a-f]{40}", git_oid),
                f"invalid git_oid for {fname}: {git_oid!r} (expected 40 lowercase hex chars)",
            )
        expected_digest = (
            "sha256:"
            + hashlib.sha256(
                f"adapter_config.json={cfg_sha_adp}\nadapter_model.safetensors={wts_sha_adp}\n".encode()
            ).hexdigest()
        )
        self.assertEqual(fixture["adapter"]["adapter_digest"], expected_digest)

        models = {
            row["key"]: row
            for row in tomllib.loads((ROOT / "release/real-weight-models.toml").read_text(encoding="utf-8"))[
                "models"
            ]
        }
        base = models[fixture["base_model"]["manifest_key"]]
        self.assertEqual(base["repository"], fixture["base_model"]["repository"])
        self.assertEqual(base["revision"], fixture["base_model"]["revision"])

        adapter = models[fixture["adapter"]["manifest_key"]]
        self.assertEqual(adapter["repository"], fixture["adapter"]["repository"])
        self.assertEqual(adapter["revision"], fixture["adapter"]["revision"])
        self.assertEqual(adapter["expected_files"], ["adapter_config.json", "adapter_model.safetensors"])
        self.assertEqual(fixture["rights_separation"]["official_base_license"], "Apache-2.0")
        self.assertEqual(fixture["rights_separation"]["compatibility_fixture_license"], "Apache-2.0")
        self.assertFalse(fixture["rights_separation"]["embedded_weights_allowed"])

    def test_qwen38_lora_license_manifest_validates_and_merges_with_audio_manifest(self) -> None:
        lora_doc = json.loads(
            (ROOT / "release/model-weight-licenses-qwen38-lora.json").read_text(encoding="utf-8")
        )
        build_release.validate_model_weight_licenses(lora_doc)
        audio_doc = json.loads(
            (ROOT / "release/model-weight-licenses.json").read_text(encoding="utf-8")
        )
        merged = build_release.merge_model_weight_licenses(
            [
                ("release/model-weight-licenses.json", audio_doc),
                ("release/model-weight-licenses-qwen38-lora.json", lora_doc),
            ]
        )
        providers = build_release.validate_model_weight_licenses(merged)
        provider_ids = {row["provider_id"] for row in providers}
        self.assertIn("qwen38_pi_lora_fixture", provider_ids)

    def test_micro_reference_is_deterministic_and_verified(self) -> None:
        ref_path = ROOT / "release/qwen38-lora-micro-reference.json"
        self.assertEqual(micro_gen.verify_reference(ref_path), [])

    def test_serving_matrix_matches_fixture_version_proofs_and_dense_boundary(self) -> None:
        fixture = json.loads((ROOT / "release/qwen38-lora-fixture.json").read_text(encoding="utf-8"))
        matrix = json.loads((ROOT / "release/qwen38-lora-matrix.json").read_text(encoding="utf-8"))

        self.assertEqual(matrix["schema_version"], 1)
        self.assertEqual(matrix["kind"], "qwen38-lora-serving-matrix")
        self.assertEqual(matrix["feature"], "SW-F382")
        self.assertEqual(matrix["story"], "SW-7293")

        release = matrix["release"]
        self.assertEqual(release["composition_profile"], "llm-only")
        self.assertFalse(release["default_features"])
        build_release.validate_tag(release["target_tag"])
        build_release.validate_tag(release["candidate_tag"])
        self.assertEqual(cut_release.promote_target(release["candidate_tag"]), release["target_tag"])
        repo_version_tag = (ROOT / "release/VERSION").read_text(encoding="utf-8").strip()
        repo_version = cut_release.parse(repo_version_tag)
        matrix_candidate = cut_release.parse(release["candidate_tag"])
        self.assertIsNotNone(repo_version)
        self.assertIsNotNone(matrix_candidate)
        assert repo_version is not None and matrix_candidate is not None
        self.assertGreaterEqual(
            repo_version.sort_key,
            matrix_candidate.sort_key,
            f"release/VERSION ({repo_version_tag}) must be >= matrix candidate_tag ({release['candidate_tag']})",
        )
        bundles = release["bundles"]
        self.assertEqual(bundles["macos_mlx"]["crate"], "runtime-macos")
        self.assertFalse(bundles["macos_mlx"]["default_features"])
        self.assertEqual(bundles["macos_mlx"]["platform"], "macos")
        self.assertEqual(bundles["macos_mlx"]["backend"], "mlx")
        self.assertEqual(bundles["macos_mlx"]["provider_id"], "mlx-llama")
        self.assertEqual(bundles["windows_linux_cuda"]["crate"], "runtime-cuda")
        self.assertFalse(bundles["windows_linux_cuda"]["default_features"])
        self.assertEqual(bundles["windows_linux_cuda"]["platform"], "cuda")
        self.assertEqual(bundles["windows_linux_cuda"]["backend"], "candle")
        self.assertEqual(bundles["windows_linux_cuda"]["provider_id"], "candle-llama")
        for rel_path_key in (
            "fixture_path",
            "micro_reference_path",
            "license_manifest_path",
            "consumer_guide_path",
        ):
            self.assertTrue(
                (ROOT / release[rel_path_key]).is_file(),
                f"matrix {rel_path_key} must exist: {release[rel_path_key]}",
            )

        models = {
            row["key"]: row
            for row in tomllib.loads((ROOT / "release/real-weight-models.toml").read_text(encoding="utf-8"))[
                "models"
            ]
        }
        self.assertEqual(matrix["base_model"]["manifest_key"], fixture["base_model"]["manifest_key"])
        self.assertEqual(matrix["base_model"]["repository"], fixture["base_model"]["repository"])
        self.assertEqual(matrix["base_model"]["revision"], fixture["base_model"]["revision"])
        self.assertEqual(models[matrix["base_model"]["manifest_key"]]["revision"], matrix["base_model"]["revision"])
        self.assertEqual(matrix["base_model"]["config_sha256"], fixture["base_model"]["config_sha256"])
        self.assertEqual(
            matrix["base_model"]["reference_config_sha256"],
            fixture["base_model"]["reference_config_sha256"],
        )
        self.assertEqual(matrix["base_model"]["profile"], "dense")
        self.assertFalse(matrix["base_model"]["quantized_load_supported"])

        adp = matrix["compatibility_adapter"]
        self.assertEqual(adp["manifest_key"], fixture["adapter"]["manifest_key"])
        self.assertEqual(adp["repository"], fixture["adapter"]["repository"])
        self.assertEqual(adp["revision"], fixture["adapter"]["revision"])
        self.assertEqual(models[adp["manifest_key"]]["revision"], adp["revision"])
        self.assertEqual(adp["adapter_digest"], fixture["adapter"]["adapter_digest"])
        self.assertEqual(adp["files"], fixture["adapter"]["files"])
        self.assertEqual(adp["tensor_count"], 512)
        self.assertEqual(adp["mapped_projection_count"], 256)
        self.assertEqual(len(adp["supported_projection_targets"]), 12)

        proofs = json.loads((ROOT / "scripts/ci/model-inference-proofs.json").read_text(encoding="utf-8"))
        proof_tuples = {(p["package"], p["target"], p["fqn"]) for p in proofs}

        combos = {c["id"]: c for c in matrix["combinations"]}
        dense_qualified_ids = (
            "mlx-qwen38-27b-dense-bf16-lora-f32",
            "candle-cuda-qwen38-27b-dense-bf16-lora-f32",
        )
        for combo_id in dense_qualified_ids:
            self.assertIn(combo_id, combos)
        self.assertIn("qwen38-27b-quantized-lora", combos)
        self.assertIn("candle-cpu-qwen38-27b-dense-lora", combos)

        for combo_id in dense_qualified_ids:
            combo = combos[combo_id]
            self.assertEqual(combo["status"], "qualified")
            self.assertTrue(combo["serving_eligible"])
            self.assertFalse(combo["bundle_default_features"])
            self.assertEqual(combo["base_profile"], "dense")
            self.assertFalse(combo["quantized"])
            self.assertEqual(combo["base_dtype"], "bf16")
            self.assertEqual(combo["adapter_dtype"], "f32")
            self.assertEqual(combo["base_model_revision"], fixture["base_model"]["revision"])
            self.assertEqual(combo["base_config_sha256"], fixture["base_model"]["config_sha256"])
            self.assertEqual(combo["adapter_revision"], fixture["adapter"]["revision"])
            self.assertEqual(combo["adapter_digest"], fixture["adapter"]["adapter_digest"])
            self.assertTrue(combo["capabilities"]["supports_lora_adapter"])
            self.assertTrue(combo["capabilities"]["adapter_isolated_prefix_cache"])
            w = combo["dw_f22_witnesses"]
            self.assertEqual(w["mapped_projection_count"], 256)
            self.assertEqual([r["effort"] for r in w["reasoning_efforts"]], ["XHigh", "Medium", "Low"])
            self.assertTrue(w["tool_call_and_continuation"]["verified"])
            self.assertGreater(w["tool_call_and_continuation"]["continuation_tokens"], 0)
            self.assertTrue(w["structured_output"]["constraint_json"])
            self.assertTrue(w["structured_output"]["constraint_json_schema"])
            self.assertTrue(w["vision_image"]["verified"])
            self.assertGreater(w["prefix_reuse"]["turn2_prefix_hit_tokens"], 0)
            self.assertTrue(w["resource_and_interruption"]["load_admission_refusal_verified"])
            self.assertTrue(w["resource_and_interruption"]["request_refusal_verified"])
            self.assertTrue(w["resource_and_interruption"]["pre_cancel_verified"])
            self.assertTrue(w["resource_and_interruption"]["post_cancel_recovery_parity"])
            self.assertTrue(w["eviction_and_reload"]["reloaded_base_parity"])
            self.assertTrue(w["eviction_and_reload"]["reloaded_adapted_parity"])
            self.assertEqual(
                w["eviction_and_reload"]["reloaded_adapter_digest"],
                combo["adapter_digest"],
            )
            for ev_key in ("micro_peft_parity", "real_27b_qualification"):
                ev = combo["evidence"][ev_key]
                self.assertTrue(ev["accepted"])
                self.assertIsNotNone(re.fullmatch(r"[0-9a-f]{40}", ev["source_sha"]))
                self.assertIn((ev["package"], ev["target"], ev["fqn"]), proof_tuples)

        quantized = combos["qwen38-27b-quantized-lora"]
        self.assertEqual(quantized["base_profile"], "quantized")
        self.assertTrue(quantized["quantized"])
        if quantized["status"] == "unsupported":
            self.assertFalse(quantized["serving_eligible"])
            self.assertEqual(quantized["refusal_error"], "Error::Unsupported")
        else:
            self.assertEqual(quantized["status"], "qualified")
            self.assertTrue(quantized["serving_eligible"])

        cpu = combos["candle-cpu-qwen38-27b-dense-lora"]
        self.assertEqual(cpu["status"], "unqualified")
        self.assertFalse(cpu["serving_eligible"])

        parity = matrix["cross_backend_parity"]
        self.assertEqual(tuple(parity["compared_combinations"]), dense_qualified_ids)
        self.assertEqual(len(parity["prompts"]), 2)
        for p in parity["prompts"]:
            self.assertEqual(p["mlx_step0_argmax"], p["cuda_step0_argmax"])
            self.assertGreaterEqual(p["shared_topk_cosine"], 0.999)
            self.assertIsInstance(p["adapted_text_equal"], bool)
        self.assertTrue(all(parity["witness_parity"].values()))


if __name__ == "__main__":
    unittest.main()
