"""Self-tests and negative controls for `scripts/check_exec_policy.py` (SW-6987 / DEC-6)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "check_exec_policy.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_exec_policy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


guard = _load()


class ExecPolicyGuardTests(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return root

    def test_live_workspace_passes_with_zero_violations(self) -> None:
        self.assertEqual(guard.check(), [])

    def test_direct_mlx_eval_async_eval_pending_loads_sync_and_imports_fail(self) -> None:
        cases = [
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/pipeline.rs",
                "fn f(x: &Array) -> Result<()> { x.eval()?; Ok(()) }\n",
                ".eval()",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/pipeline.rs",
                "fn f(x: &Array) -> Result<()> { mlx_rs::transforms::eval([x])?; Ok(()) }\n",
                "transforms::eval(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/pipeline.rs",
                "fn f(x: &Array) -> Result<()> { transforms::eval([x])?; Ok(()) }\n",
                "transforms::eval(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/pipeline.rs",
                "fn f(x: &Array) -> Result<()> { mlx_rs::transforms::async_eval([x])?; Ok(()) }\n",
                "transforms::async_eval(",
            ),
            (
                "crates/llm/mlx-llm/src/models/demo.rs",
                "fn f(x: &Array) -> Result<()> { transforms::async_eval([x])?; Ok(()) }\n",
                "transforms::async_eval(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/weights.rs",
                "fn f(x: &Array) -> Result<()> { eval_pending_loads([x])?; Ok(()) }\n",
                "eval_pending_loads(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/weights.rs",
                "fn f(x: &Array) -> Result<()> { mlx_rs::transforms::eval_pending_loads([x])?; Ok(()) }\n",
                "eval_pending_loads(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/sync.rs",
                "fn f() { unsafe { mlx_sys::mlx_synchronize(mlx_rs::Stream::cpu().as_ptr()); } }\n",
                "mlx_synchronize(",
            ),
            (
                "crates/llm/mlx-llm/src/sync.rs",
                "fn f(s: mlx_sys::mlx_stream) { unsafe { mlx_synchronize(s); } }\n",
                "mlx_synchronize(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms::eval;\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms::{async_eval, checkpoint};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/llm/mlx-llm/src/imports.rs",
                "use mlx_rs::transforms::{eval_pending_loads};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/pipeline.rs",
                "fn f(x: &Array) -> Result<()> { Array::eval(x)?; Ok(()) }\n",
                "Array::eval(",
            ),
            (
                "crates/llm/mlx-llm/src/models/demo.rs",
                "fn f(x: &Array) -> Result<()> { mlx_rs::Array::eval(x)?; Ok(()) }\n",
                "Array::eval(",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::{Array, transforms::eval};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms as t;\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/llm/mlx-llm/src/imports.rs",
                "use mlx_rs::{Array, transforms as t};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms::{self as t, checkpoint};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/llm/mlx-llm/src/imports.rs",
                "use mlx_rs::{Array, transforms::{self as t}};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms::{*};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/media/mlx-gen/mlx-gen-demo/src/imports.rs",
                "use mlx_rs::transforms::{checkpoint, *};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
            (
                "crates/llm/mlx-llm/src/imports.rs",
                "use mlx_rs::{Array, transforms::{*}};\nfn f() {}\n",
                "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
            ),
        ]
        for rel, src, expected in cases:
            with self.subTest(rel=rel, expected=expected, src=src.strip()):
                violations = guard.check(self.tree({rel: src}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[mlx-direct-eval]", violations[0])
                self.assertIn(expected, violations[0])

    def test_direct_candle_synchronize_in_family_and_llm_crates_fail(self) -> None:
        cases = [
            (
                "crates/media/candle-gen/candle-gen-demo/src/pipeline.rs",
                "fn f(device: &Device) -> Result<()> { device.synchronize()?; Ok(()) }\n",
                ".synchronize()",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/pipeline.rs",
                "fn f(&self) -> Result<()> { self.model.device().synchronize()?; Ok(()) }\n",
                ".synchronize()",
            ),
            (
                "crates/llm/candle-llm/src/provider/demo.rs",
                "fn f(dev: &Device) -> Result<()> { Device::synchronize(dev)?; Ok(()) }\n",
                "Device::synchronize(",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/pipeline.rs",
                "fn f(dev: &Device) -> Result<()> { candle_core::Device::synchronize(dev)?; Ok(()) }\n",
                "Device::synchronize(",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/pipeline.rs",
                "type Dev = candle_core::Device;\nfn f(dev: &Dev) -> Result<()> { Dev::synchronize(dev)?; Ok(()) }\n",
                "Dev::synchronize(",
            ),
            (
                "crates/llm/candle-llm/src/provider/demo.rs",
                "fn f(dev: &Device) -> Result<()> { crate::Dev::synchronize(dev)?; Ok(()) }\n",
                "Dev::synchronize(",
            ),
            (
                "crates/media/candle-gen/candle-gen-demo/src/pipeline.rs",
                "fn f(dev: &Device) -> Result<()> { <Device>::synchronize(dev)?; Ok(()) }\n",
                "::synchronize(",
            ),
            (
                "crates/llm/candle-llm/src/provider/demo.rs",
                "fn f(dev: &Device) -> Result<()> { <Device as SyncExt>::synchronize(dev)?; Ok(()) }\n",
                "::synchronize(",
            ),
        ]
        for rel, src, expected in cases:
            with self.subTest(rel=rel, expected=expected, src=src.strip()):
                violations = guard.check(self.tree({rel: src}))
                self.assertEqual(len(violations), 1, violations)
                self.assertIn("[candle-direct-sync]", violations[0])
                self.assertIn(expected, violations[0])

    def test_legitimate_exec_policy_non_tensor_eval_comments_strings_and_tests_pass(self) -> None:
        mlx_legit = """
        use mlx_rs::transforms::checkpoint;
        use mlx_rs::transforms::compile::compile_retained;
        use mlx_gen::exec_policy::{async_eval, materialize, materialize_all, MlxExecPolicy};

        // x.eval(); mlx_rs::transforms::eval([&x]); mlx_synchronize(stream);
        const DOC: &str = "eval_pending_loads([&x]); x.eval();";

        fn run(x: &Array, schedule: &Schedule, step: usize) -> Result<f32> {
            MlxExecPolicy::new().materialize(x)?;
            materialize(x)?;
            materialize_all([x])?;
            async_eval([x])?;
            Ok(schedule.eval(step))
        }

        #[cfg(test)]
        mod tests {
            use mlx_rs::transforms::eval;
            fn check(x: &Array) {
                x.eval().unwrap();
                eval([x]).unwrap();
                unsafe { mlx_sys::mlx_synchronize(mlx_rs::Stream::cpu().as_ptr()); }
            }
        }
        """
        candle_legit = """
        use candle_layers::exec_policy::CandleExecPolicy;
        use gen_core::exec_policy::ExecPolicy;

        // device.synchronize(); Device::synchronize(&dev);
        const DOC: &str = "device.synchronize(); Device::synchronize(&dev);";

        fn sync_both(dev: &Device) -> Result<()> {
            CandleExecPolicy::new(dev.clone()).synchronize()?;
            ExecPolicy::synchronize(&CandleExecPolicy::with_scope_sync(dev.clone()))?;
            CandleExecPolicy::synchronize(&CandleExecPolicy::new(dev.clone()))?;
            Ok(())
        }

        #[cfg(all(test, feature = "cuda"))]
        fn test_only(dev: &Device) {
            dev.synchronize().unwrap();
            Device::synchronize(dev).unwrap();
        }
        """
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/lib.rs": (
                    "#[cfg(test)]\nmod test_helper;\n" + mlx_legit
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/test_helper.rs": (
                    "pub fn helper(x: &Array) { x.eval().unwrap(); }\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/unit_tests.rs": (
                    "fn t(x: &Array) { mlx_rs::transforms::eval([x]).unwrap(); }\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/tests/integration.rs": (
                    "fn t(x: &Array) { x.eval().unwrap(); }\n"
                ),
                "crates/media/candle-gen/candle-gen-demo/src/lib.rs": (
                    "#[cfg(test)]\nmod cuda_proof;\n" + candle_legit
                ),
                "crates/media/candle-gen/candle-gen-demo/src/cuda_proof.rs": (
                    "pub fn proof(dev: &Device) { dev.synchronize().unwrap(); }\n"
                ),
                "crates/layers/mlx-layers/src/exec_policy.rs": (
                    "pub fn materialize(x: &Array) { let _ = x.eval(); }\n"
                ),
                "crates/layers/candle-layers/src/exec_policy.rs": (
                    "pub fn sync(d: &Device) { let _ = d.synchronize(); }\n"
                ),
            }
        )
        self.assertEqual(guard.check(root), [])

    def test_rehomed_qwen3_vl_cannot_bypass_exec_policy(self) -> None:
        cases = (
            (
                "crates/media/mlx-gen/src/qwen3_vl/mod.rs",
                "fn run(tensor: &Array) { crate::exec_policy::materialize(tensor).unwrap(); }",
                "fn run(tensor: &Array) { tensor.eval().unwrap(); }",
                "[mlx-direct-eval]",
            ),
            (
                "crates/media/candle-gen/candle-gen/src/qwen3_vl/mod.rs",
                "fn run(device: &Device) { CandleExecPolicy::new(device.clone()).synchronize().unwrap(); }",
                "fn run(device: &Device) { device.synchronize().unwrap(); }",
                "[candle-direct-sync]",
            ),
        )
        for rel, routed, direct, error in cases:
            with self.subTest(path=rel):
                root = self.tree({rel: routed})
                self.assertEqual(guard.check(root), [])
                (root / rel).write_text(direct, encoding="utf-8")
                violations = guard.check(root)
                self.assertEqual(len(violations), 1, violations)
                self.assertIn(rel, violations[0])
                self.assertIn(error, violations[0])

    def test_file_declared_in_both_prod_and_test_is_still_checked(self) -> None:
        root = self.tree(
            {
                "crates/media/mlx-gen/mlx-gen-demo/src/lib.rs": (
                    "mod shared;\n#[cfg(test)]\nmod test_only;\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/test_only.rs": (
                    "#[path = \"shared.rs\"]\nmod shared_again;\n"
                ),
                "crates/media/mlx-gen/mlx-gen-demo/src/shared.rs": (
                    "pub fn f(x: &Array) { let _ = x.eval(); }\n"
                ),
            }
        )
        violations = guard.check(root)
        self.assertEqual(len(violations), 1, violations)
        self.assertIn("shared.rs", violations[0])


if __name__ == "__main__":
    unittest.main()
