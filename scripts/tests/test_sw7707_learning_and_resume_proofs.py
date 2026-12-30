"""Verify SW-7707 learning, export, and resume proof registration and policy invariants."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "scripts/ci/model-inference-proofs.json"

EXPECTED_PROOFS = [
    (
        "candle-llm",
        "crates/llm/candle-llm/src/learning_and_resume_tests.rs",
        "learning_and_resume_tests::candle_qwen4_supervised_learning_export_resume_and_controls_proof",
    ),
    (
        "candle-llm",
        "crates/llm/candle-llm/src/learning_and_resume_tests.rs",
        "learning_and_resume_tests::candle_qwen4_grpo_learning_export_resume_and_controls_proof",
    ),
    (
        "candle-llm",
        "crates/llm/candle-llm/src/models/llama/glimmer_training/learning_and_resume.rs",
        "models::llama::glimmer_training::learning_and_resume::candle_glimmer_supervised_learning_export_resume_and_controls_proof",
    ),
    (
        "candle-llm",
        "crates/llm/candle-llm/src/models/llama/glimmer_training/learning_and_resume.rs",
        "models::llama::glimmer_training::learning_and_resume::candle_glimmer_grpo_learning_export_resume_and_controls_proof",
    ),
    (
        "mlx-llm",
        "crates/llm/mlx-llm/src/learning_and_resume_tests.rs",
        "learning_and_resume_tests::mlx_qwen4_supervised_learning_export_resume_and_controls_proof",
    ),
    (
        "mlx-llm",
        "crates/llm/mlx-llm/src/learning_and_resume_tests.rs",
        "learning_and_resume_tests::mlx_qwen4_grpo_learning_export_resume_and_controls_proof",
    ),
    (
        "mlx-llm",
        "crates/llm/mlx-llm/src/models/qwen35/training/glimmer/learning_and_resume.rs",
        "models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_supervised_learning_export_resume_and_controls_proof",
    ),
    (
        "mlx-llm",
        "crates/llm/mlx-llm/src/models/qwen35/training/glimmer/learning_and_resume.rs",
        "models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_grpo_learning_export_resume_and_controls_proof",
    ),
]


class Sw7707LearningAndResumeProofRegistrationTest(unittest.TestCase):
    def test_all_eight_proofs_are_registered_ignored_and_marked(self) -> None:
        registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
        by_key = {(e["package"], e["fqn"]): e for e in registry}
        for pkg, rel_source, fqn in EXPECTED_PROOFS:
            self.assertIn((pkg, fqn), by_key, f"missing registry entry {(pkg, fqn)}")
            entry = by_key[(pkg, fqn)]
            self.assertEqual(entry["source"], rel_source)
            self.assertIn("model-inference-proof", entry["cargo_features"])
            if pkg == "candle-llm":
                self.assertIn("source-fixed-candle-cpu", entry["configurations"])
                self.assertIn("source-fixed-candle-cuda", entry["configurations"])
            else:
                self.assertEqual(entry["backend"], "mlx")
                self.assertEqual(entry["device_binding"], "runtime-stream")

            src = (ROOT / rel_source).read_text(encoding="utf-8")
            fn_name = fqn.split("::")[-1]
            self.assertIn(
                f'#[ignore = "model inference; explicit model-proof workflow"]\nfn {fn_name}()',
                src,
                f"{fn_name} must have unconditional model-inference ignore attribute",
            )
            self.assertIn(
                f"MODEL_INFERENCE_BODY_COMPLETED {fqn}",
                src,
                f"{fn_name} must emit MODEL_INFERENCE_BODY_COMPLETED marker",
            )

    def test_pure_non_model_unit_test_is_not_ignored(self) -> None:
        src = (ROOT / "crates/llm/candle-llm/src/learning_and_resume_tests.rs").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "#[test]\nfn sw7707_preregistered_split_and_independent_scorer_reject_defect_controls()",
            src,
        )


if __name__ == "__main__":
    unittest.main()
