"""Self-tests and negative controls for `scripts/check_weight_plan.py` (SW-6993 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_weight_plan.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_weight_plan", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()

VALID_WEIGHT_PLAN_RS = """
use gen_core::weight_plan::{ComponentPlan, WeightPlan};

pub fn demo_weight_plan() -> WeightPlan {
    let comp: ComponentPlan = todo!();
    WeightPlan::new("demo", vec![comp])
}
"""


class WeightPlanGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertEqual(guard.check(), [])

    def test_valid_single_file_and_dir_module_and_migrated_facades_pass(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B {\n"
                    "    let r = mlx_gen_demo::register_providers(r);\n"
                    "    let r = mlx_gen_clip::register_providers(r);\n"
                    "    mlx_gen_dirmod::register_providers(r)\n"
                    "}\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/lib.rs": "pub mod weight_plan;\n",
                "crates/media/mlx-gen/mlx-gen-demo/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
                "crates/media/mlx-gen/mlx-gen-demo/src/ldm.rs": (
                    "pub fn load() { let _ = crate::weight_plan::demo_weight_plan(); }\n"
                ),
                "crates/media/mlx-gen/mlx-gen-dirmod/src/lib.rs": "pub mod weight_plan;\n",
                "crates/media/mlx-gen/mlx-gen-dirmod/src/weight_plan/mod.rs": VALID_WEIGHT_PLAN_RS,
                "crates/media/mlx-gen/mlx-gen-clip/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B { r.register_image_embedder(X) }\n"
                ),
                "crates/media/candle-gen/candle-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B {\n"
                    "    candle_gen_demo::register_providers(r)\n"
                    "}\n"
                ),
                "crates/media/candle-gen/candle-gen-demo/src/lib.rs": "pub mod weight_plan;\n",
                "crates/media/candle-gen/candle-gen-demo/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
                "crates/media/candle-gen/candle-gen-demo/src/comfyui.rs": (
                    "pub fn load() { let _ = execute_candle_weight_lifecycle(); }\n"
                ),
                "crates/media/candle-gen/candle-gen-demo/src/gguf.rs": (
                    "pub fn remap() -> KeyRules { todo!() }\n"
                ),
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_missing_weight_plan_in_registered_provider_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B {\n"
                    "    mlx_gen_unmigrated::register_providers(r)\n"
                    "}\n"
                ),
                "crates/media/mlx-gen/mlx-gen-unmigrated/src/lib.rs": "pub fn register_providers() {}\n",
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[missing-weight-plan]", violations[0])
        self.assertIn("mlx-gen-unmigrated", violations[0])

    def test_comment_only_or_test_only_weight_plan_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/candle-gen/candle-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B {\n"
                    "    candle_gen_stub::register_providers(r)\n"
                    "}\n"
                ),
                "crates/media/candle-gen/candle-gen-stub/src/lib.rs": "pub mod weight_plan;\n",
                "crates/media/candle-gen/candle-gen-stub/src/weight_plan.rs": (
                    "// WeightPlan ComponentPlan\n"
                    "const S: &str = \"WeightPlan ComponentPlan\";\n"
                    "#[cfg(test)]\n"
                    "mod tests { fn t() { let _: (WeightPlan, ComponentPlan) = todo!(); } }\n"
                ),
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[incomplete-weight-plan]", violations[0])

    def test_unwired_weight_plan_module_fails(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B {\n"
                    "    mlx_gen_orphan::register_providers(r)\n"
                    "}\n"
                ),
                "crates/media/mlx-gen/mlx-gen-orphan/src/lib.rs": "// mod weight_plan;\n",
                "crates/media/mlx-gen/mlx-gen-orphan/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[unwired-weight-plan]", violations[0])

    def test_standalone_adhoc_remap_files_bypassing_weight_plan_fail(self) -> None:
        for filename in ("comfyui.rs", "ldm.rs", "native_remap.rs", "gguf.rs"):
            with self.subTest(filename=filename, mode="no_weight_plan_module"):
                root = self.tree(
                    {
                        f"crates/media/mlx-gen/mlx-gen-rogue/src/{filename}": (
                            "pub fn remap(k: &str) -> String { k.to_owned() }\n"
                        ),
                    }
                )
                violations = guard.check(root)
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[adhoc-remap-bypass]", violations[0])
                self.assertIn(filename, violations[0])

            with self.subTest(filename=filename, mode="comments_only_reference"):
                root = self.tree(
                    {
                        "crates/media/candle-gen/candle-gen-rogue/src/lib.rs": "pub mod weight_plan;\n",
                        "crates/media/candle-gen/candle-gen-rogue/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
                        f"crates/media/candle-gen/candle-gen-rogue/src/{filename}": (
                            "// weight_plan KeyRules execute_candle_weight_lifecycle\n"
                            "pub fn remap(k: &str) -> String { k.to_owned() }\n"
                        ),
                    }
                )
                violations = guard.check(root)
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[adhoc-remap-bypass]", violations[0])
                self.assertIn(filename, violations[0])

    def test_stale_embedder_exemption_fails_if_route_registered(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-catalog/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B { mlx_gen_clip::register_providers(r) }\n"
                ),
                "crates/media/mlx-gen/mlx-gen-clip/src/lib.rs": (
                    "pub fn register_providers(r: B) -> B { r.register_route(route()) }\n"
                ),
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("[stale-embedder-exemption]", violations[0])

    def test_missing_weight_plan_in_audio_provider_and_crate_api_provider_fails(self) -> None:
        root = self.tree(
            {
                "crates/audio/candle-audio-catalog/src/lib.rs": (
                    "pub const CRATE_API_PROVIDERS: &[&str] = &[candle_audio_api::ID];\n"
                    "pub fn register_providers(r: B) -> B {\n"
                    "    candle_audio_demo::register_providers(r)\n"
                    "}\n"
                ),
                "crates/audio/candle-audio-demo/src/lib.rs": "pub fn register_providers() {}\n",
                "crates/audio/candle-audio-api/src/lib.rs": "pub const ID: &str = \"api\";\n",
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 2, violations)
        self.assertTrue(all("[missing-weight-plan]" in v for v in violations))

    def test_audio_adhoc_remap_files_fail_and_audio_lifecycle_helpers_pass(self) -> None:
        for filename in ("comfyui.rs", "ldm.rs", "native_remap.rs", "gguf.rs"):
            with self.subTest(filename=filename, mode="audio_no_weight_plan"):
                root = self.tree(
                    {
                        f"crates/audio/candle-audio-rogue/src/{filename}": (
                            "pub fn remap(k: &str) -> String { k.to_owned() }\n"
                        ),
                    }
                )
                violations = guard.check(root)
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[adhoc-remap-bypass]", violations[0])
                self.assertIn("candle-audio-rogue", violations[0])

            with self.subTest(filename=filename, mode="audio_unmigrated"):
                root = self.tree(
                    {
                        "crates/audio/candle-audio-rogue/src/lib.rs": "pub mod weight_plan;\n",
                        "crates/audio/candle-audio-rogue/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
                        f"crates/audio/candle-audio-rogue/src/{filename}": (
                            "pub fn remap(k: &str) -> String { k.to_owned() }\n"
                        ),
                    }
                )
                violations = guard.check(root)
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[adhoc-remap-bypass]", violations[0])

        for marker in (
            "execute_audio_weight_lifecycle",
            "execute_audio_checkpoint_lifecycle",
            "execute_audio_pth_weight_lifecycle",
            "execute_yue2_safetensors_lifecycle",
            "compile_audio_component_source",
        ):
            with self.subTest(marker=marker):
                root = self.tree(
                    {
                        "crates/audio/candle-audio-good/src/lib.rs": "pub mod weight_plan;\n",
                        "crates/audio/candle-audio-good/src/weight_plan.rs": VALID_WEIGHT_PLAN_RS,
                        "crates/audio/candle-audio-good/src/native_remap.rs": (
                            f"pub fn load() {{ let _ = {marker}; }}\n"
                        ),
                    }
                )
                self.assertEqual(guard.check(root), [])


if __name__ == "__main__":
    unittest.main()
