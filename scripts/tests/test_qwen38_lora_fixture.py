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
from scripts.release import build_release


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


if __name__ == "__main__":
    unittest.main()
