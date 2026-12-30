"""SW-7705 unit tests: fixture integrity, central differences, and refusal of silent substitutions.

Runs in ordinary CI with stdlib + NumPy + safetensors only (no learned model execution).
NumPy/safetensors-using checks execute in an isolated child Python process so the shared
`unittest discover` process never loads `numpy` or `safetensors` into `sys.modules`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts.ci import glimmer_training_contract as glimmer_ref_spec
from scripts.ci import training_audit_contract as spec

ROOT = Path(__file__).resolve().parents[2]
GLIMMER_AUDIT = ROOT / "crates/llm/testdata/glimmer/training_audit"
QWEN4_AUDIT = ROOT / "crates/llm/testdata/qwen4/training_audit"


def _copy_fixture_with_root(src_dir: Path, tmp_root: Path) -> Path:
    """Copy a fixture and its pinned files into a temporary root for mutation tests."""
    rel_fixture = src_dir.relative_to(ROOT)
    dst_fixture = tmp_root / rel_fixture
    shutil.copytree(src_dir, dst_fixture)
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    for rel_path in manifest["pinned_files"]:
        dst_file = tmp_root / rel_path
        if not dst_file.exists():
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel_path, dst_file)
    return dst_fixture


def _build_isolated_test_case() -> type[unittest.TestCase]:
    """Build the NumPy/safetensors TestCase subclass only inside the child process."""
    import numpy as np
    from safetensors.numpy import load_file as load_np, save_file as save_np

    class _IsolatedTrainingAuditExpectationsTests(unittest.TestCase):
        def test_glimmer_and_qwen4_audit_fixtures_verify_cleanly(self) -> None:
            glimmer_summary = spec.verify_audit_fixture(GLIMMER_AUDIT, root=ROOT)
            self.assertEqual(glimmer_summary["family"], "glimmer")
            self.assertEqual(glimmer_summary["targets"], 8)
            self.assertEqual(glimmer_summary["sft_updates"], 2)
            self.assertEqual(glimmer_summary["grpo_updates"], 2)
            self.assertGreaterEqual(glimmer_summary["grpo_flat_groups"], 1)
            self.assertGreaterEqual(glimmer_summary["cd_supervised"], 4)
            self.assertGreaterEqual(glimmer_summary["cd_grpo"], 4)

            qwen4_summary = spec.verify_audit_fixture(QWEN4_AUDIT, root=ROOT)
            self.assertEqual(qwen4_summary["family"], "qwen4")
            self.assertEqual(qwen4_summary["targets"], 19)
            self.assertEqual(qwen4_summary["sft_updates"], 2)
            self.assertEqual(qwen4_summary["grpo_updates"], 2)
            self.assertGreaterEqual(qwen4_summary["grpo_flat_groups"], 1)
            self.assertGreaterEqual(qwen4_summary["cd_supervised"], 5)
            self.assertGreaterEqual(qwen4_summary["cd_grpo"], 5)

            # Verify Qwen4 covers both linear_module and routed_expert_parameter targets,
            # and both families have tight smooth-point central-difference agreement.
            for fixture_dir, max_err in ((GLIMMER_AUDIT, 1e-6), (QWEN4_AUDIT, 5e-5)):
                manifest = json.loads((fixture_dir / "manifest.json").read_text(encoding="utf-8"))
                for obj in ("supervised", "grpo"):
                    for probe in manifest["central_differences"][obj]:
                        self.assertLess(probe["abs_err"], max_err, f"{fixture_dir.name} {obj} {probe}")

            qwen4_manifest = json.loads((QWEN4_AUDIT / "manifest.json").read_text(encoding="utf-8"))
            kinds = {t["kind"] for t in qwen4_manifest["lora"]["effective_targets"]}
            self.assertEqual(kinds, {"linear_module", "routed_expert_parameter"})
            expert_probes = [
                p for p in qwen4_manifest["central_differences"]["supervised"]
                if ".mlp.experts." in p["param_key"]
            ]
            self.assertGreaterEqual(len(expert_probes), 2)

        def test_central_differences_agree_with_analytical_gradients_at_smooth_points(self) -> None:
            rng = np.random.default_rng(7705)
            h = 1e-6

            # 1. Masked supervised CE with interior mask gaps and 2-step gradient accumulation.
            vocab = 12
            logits_a = rng.normal(0.0, 0.7, size=(5, vocab)).astype(np.float64)
            targets_a = [1, 4, 2, 7, 9]
            mask_a = [1.0, 1.0, 0.0, 1.0, 1.0]
            logits_b = rng.normal(0.0, 0.7, size=(4, vocab)).astype(np.float64)
            targets_b = [3, 0, 8, 5]
            mask_b = [0.0, 1.0, 0.0, 1.0]

            def sft_loss_and_grad(la: np.ndarray, lb: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
                def one(lg: np.ndarray, tg: list[int], mk: list[float]) -> tuple[float, np.ndarray]:
                    shifted = lg - np.max(lg, axis=-1, keepdims=True)
                    ex = np.exp(shifted)
                    probs = ex / np.sum(ex, axis=-1, keepdims=True)
                    logp = np.log(probs)
                    m = np.asarray(mk, dtype=np.float64)
                    msum = float(np.sum(m))
                    nll = -logp[np.arange(len(tg)), tg]
                    loss = float(np.sum(nll * m) / msum)
                    grad = probs.copy()
                    grad[np.arange(len(tg)), tg] -= 1.0
                    grad *= (m / msum)[:, None]
                    return loss, grad

                loss_a, grad_a = one(la, targets_a, mask_a)
                loss_b, grad_b = one(lb, targets_b, mask_b)
                return 0.5 * (loss_a + loss_b), 0.5 * grad_a, 0.5 * grad_b

            _, ga, gb = sft_loss_and_grad(logits_a, logits_b)
            for row, col in ((0, 1), (2, 2), (3, 7), (4, 5)):
                la_p = logits_a.copy()
                la_m = logits_a.copy()
                la_p[row, col] += h
                la_m[row, col] -= h
                fd = (sft_loss_and_grad(la_p, logits_b)[0] - sft_loss_and_grad(la_m, logits_b)[0]) / (2.0 * h)
                self.assertAlmostEqual(fd, ga[row, col], places=8)
            # Interior gap row (mask_a[2] == 0) must have identically zero gradient.
            self.assertTrue(np.allclose(ga[2], 0.0, atol=1e-12))

            # 2. GRPO clipped surrogate + Schulman k3 KL across both advantage signs & clip branches.
            cur_row = np.array([1.8, 1.3, 0.9, 0.4, -0.2, -0.8, -1.5, -2.2], dtype=np.float64)
            ref_row = np.array([1.1, 1.6, 0.7, 0.2, -0.1, -0.9, -1.4, -2.5], dtype=np.float64)
            temp, top_k, top_p = 1.0, 6, 0.85
            eps_low, eps_high, kl_beta = 0.2, 0.15, 0.1
            cur_ids, cur_lps = spec.independent_filtered_support(cur_row.tolist(), temp, top_k, top_p)
            _, ref_lps = spec.independent_filtered_support(ref_row.tolist(), temp, top_k, top_p)
            sid = cur_ids[1]
            cur_lp0 = cur_lps[sid]
            ref_lp0 = ref_lps[sid]

            cases = [
                ("pos_unclipped", +1.2, cur_lp0 - math.log(1.05), False),
                ("pos_upper_clipped", +1.2, cur_lp0 - math.log(1.35), True),
                ("neg_unclipped", -1.2, cur_lp0 - math.log(0.95), False),
                ("neg_lower_clipped", -1.2, cur_lp0 - math.log(0.65), True),
            ]
            for label, adv, old_lp, expect_clip in cases:
                with self.subTest(case=label):
                    def eval_grpo(row: np.ndarray) -> float:
                        sub = row[cur_ids] / temp
                        sub_s = sub - np.max(sub)
                        lse = np.log(np.sum(np.exp(sub_s)))
                        lp = float(sub_s[cur_ids.index(sid)] - lse)
                        ratio = math.exp(lp - old_lp)
                        clipped = max(1.0 - eps_low, min(1.0 + eps_high, ratio))
                        surrogate = min(adv * ratio, adv * clipped)
                        d = ref_lp0 - lp
                        kl = math.expm1(d) - d
                        return -surrogate + kl_beta * kl

                    # Analytical gradient w.r.t. cur_row (fixed smooth support)
                    sub = cur_row[cur_ids] / temp
                    sub_s = sub - np.max(sub)
                    probs = np.exp(sub_s) / np.sum(np.exp(sub_s))
                    ratio0 = math.exp(cur_lp0 - old_lp)
                    d0 = ref_lp0 - cur_lp0
                    d_surr_dlp = 0.0 if expect_clip else -adv * ratio0
                    d_kl_dlp = kl_beta * (1.0 - math.exp(d0))
                    dloss_dlp = d_surr_dlp + d_kl_dlp
                    dloss_drow = np.zeros_like(cur_row)
                    for idx_in_sup, tok in enumerate(cur_ids):
                        dlp_dlogit = ((1.0 if tok == sid else 0.0) - probs[idx_in_sup]) / temp
                        dloss_drow[tok] = dloss_dlp * dlp_dlogit

                    for tok in range(len(cur_row)):
                        rp = cur_row.copy()
                        rm = cur_row.copy()
                        rp[tok] += h
                        rm[tok] -= h
                        fd = (eval_grpo(rp) - eval_grpo(rm)) / (2.0 * h)
                        self.assertAlmostEqual(fd, dloss_drow[tok], places=8)

            # 3. LoRA effective scaling (RS-LoRA vs standard LoRA).
            x = rng.normal(0.0, 1.0, size=(3, 5)).astype(np.float64)
            a = rng.normal(0.0, 0.3, size=(3, 5)).astype(np.float64)
            b = rng.normal(0.0, 0.3, size=(4, 3)).astype(np.float64)
            for use_rslora in (True, False):
                scale = spec.effective_lora_scale(3, 6.0, use_rslora)
                def lora_loss(amat: np.ndarray, bmat: np.ndarray) -> float:
                    y = scale * ((x @ amat.T) @ bmat.T)
                    return float(0.5 * np.sum(y * y))
                y0 = scale * ((x @ a.T) @ b.T)
                grad_b = scale * (y0.T @ (x @ a.T))
                bp, bm = b.copy(), b.copy()
                bp[1, 2] += h
                bm[1, 2] -= h
                fd_b = (lora_loss(a, bp) - lora_loss(a, bm)) / (2.0 * h)
                self.assertAlmostEqual(fd_b, grad_b[1, 2], places=8)

        def test_refuse_silent_substitutions(self) -> None:
            def mutate_and_expect_failure(src_dir: Path, mutator, pattern: str) -> None:
                with tempfile.TemporaryDirectory() as td:
                    tmp_root = Path(td)
                    dst = _copy_fixture_with_root(src_dir, tmp_root)
                    mutator(dst, tmp_root)
                    with self.assertRaisesRegex(ValueError, pattern):
                        spec.verify_audit_fixture(dst, root=tmp_root)

            # 1. Tampered pinned base model file hash.
            def tamper_model(dst: Path, tmp_root: Path) -> None:
                target = tmp_root / "crates/llm/testdata/glimmer/tiny/config.json"
                target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")

            mutate_and_expect_failure(GLIMMER_AUDIT, tamper_model, "hash mismatch")

            # 2. Tampered initial adapter weight without updating pinned hash.
            def tamper_adapter(dst: Path, _tmp_root: Path) -> None:
                path = dst / "initial_adapter/adapter_model.safetensors"
                w = load_np(str(path))
                first_key = sorted(w)[0]
                w[first_key] = w[first_key] + np.float32(0.01)
                save_np(w, str(path))

            mutate_and_expect_failure(GLIMMER_AUDIT, tamper_adapter, "hash mismatch")

            # 3. Refusal of trainer_moments / shared_support_plan provenance.
            for field, bad_val in (
                ("adamw_source", "trainer_moments"),
                ("support_source", "shared_support_plan"),
            ):
                def tamper_prov(dst: Path, _tmp_root: Path, f=field, v=bad_val) -> None:
                    mp = dst / "manifest.json"
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    m["provenance"][f] = v
                    mp.write_text(json.dumps(m), encoding="utf-8")

                mutate_and_expect_failure(GLIMMER_AUDIT, tamper_prov, "non-independent provenance")

            # 4. Wrong effective RS-LoRA scale override.
            def tamper_scale(dst: Path, _tmp_root: Path) -> None:
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                t0 = m["lora"]["effective_targets"][0]
                t0["scale"] = t0["alpha"] / t0["rank"]  # silently substitute non-RS-LoRA scale
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(GLIMMER_AUDIT, tamper_scale, "scale: mismatch")

            # 5. Missing Qwen4 routed expert target.
            def drop_routed_expert(dst: Path, _tmp_root: Path) -> None:
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["lora"]["effective_targets"] = [
                    t for t in m["lora"]["effective_targets"] if t["kind"] != "routed_expert_parameter"
                ]
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(QWEN4_AUDIT, drop_routed_expert, "keys mismatch|routed expert")

            # 6. Zero weight_decay substitution.
            def zero_decay(dst: Path, _tmp_root: Path) -> None:
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["supervised"]["optimizer"]["weight_decay"] = 0.0
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(GLIMMER_AUDIT, zero_decay, "nonzero weight_decay")

            # 7. Flat group mutating master weights.
            def mutate_flat_master(dst: Path, tmp_root: Path) -> None:
                path = dst / "expected_grpo.safetensors"
                w = load_np(str(path))
                key = next(k for k in sorted(w) if k.startswith("g1.master."))
                w[key] = w[key] + np.float32(1e-3)
                save_np(w, str(path))
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                rel = path.relative_to(tmp_root).as_posix()
                m["pinned_files"][rel] = spec._sha256_file(path)
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(GLIMMER_AUDIT, mutate_flat_master, "grpo flat g1 master")

            # 8. Central-difference disagreement refused.
            def tamper_cd(dst: Path, _tmp_root: Path) -> None:
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                m["central_differences"]["grpo"][0]["autograd_grad"] += 0.25
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(QWEN4_AUDIT, tamper_cd, "disagreed")

            # 9. Small-magnitude wrong gradient (ag=0.0, fd=0.004) must be rejected.
            def tamper_small_grad(dst: Path, _tmp_root: Path) -> None:
                mp = dst / "manifest.json"
                m = json.loads(mp.read_text(encoding="utf-8"))
                probe = m["central_differences"]["grpo"][0]
                h = float(probe["step_size"])
                base_loss = float(probe["loss_minus"])
                probe["loss_plus"] = base_loss + 2.0 * h * 0.004
                probe["central_diff"] = 0.004
                probe["autograd_grad"] = 0.0
                probe["abs_err"] = 0.004
                mp.write_text(json.dumps(m), encoding="utf-8")

            mutate_and_expect_failure(QWEN4_AUDIT, tamper_small_grad, "disagreed")

            # 10. Dropping any required entry from pinned_files is refused.
            for src_dir, drop_rel in (
                (GLIMMER_AUDIT, "crates/llm/testdata/glimmer/tiny/model.safetensors"),
                (GLIMMER_AUDIT, "crates/llm/testdata/glimmer/training_audit/expected_sft.safetensors"),
                (QWEN4_AUDIT, "crates/llm/testdata/qwen4/tiny/model-00001-of-00003.safetensors"),
                (QWEN4_AUDIT, "crates/llm/testdata/qwen4/training_audit/initial_adapter/adapter_model.safetensors"),
            ):
                def drop_pinned(dst: Path, _tmp_root: Path, key=drop_rel) -> None:
                    mp = dst / "manifest.json"
                    m = json.loads(mp.read_text(encoding="utf-8"))
                    del m["pinned_files"][key]
                    mp.write_text(json.dumps(m), encoding="utf-8")

                mutate_and_expect_failure(src_dir, drop_pinned, "missing required pinned_files")

    return _IsolatedTrainingAuditExpectationsTests


class TrainingAuditExpectationsTests(unittest.TestCase):
    def _run_isolated(self, case_name: str) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.tests.test_training_audit_expectations",
                "--isolated",
                case_name,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            self.fail(
                f"Isolated test {case_name} failed (rc={proc.returncode}):\n"
                f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
            )

    def test_glimmer_and_qwen4_audit_fixtures_verify_cleanly(self) -> None:
        self._run_isolated("test_glimmer_and_qwen4_audit_fixtures_verify_cleanly")

    def test_manual_glimmer_reference_preserved_as_crosscheck(self) -> None:
        job = glimmer_ref_spec.contract()
        self.assertEqual(job["schema"], glimmer_ref_spec.SCHEMA)
        self.assertEqual(len(job["shapes"]), 16)
        self.assertEqual(len(glimmer_ref_spec.layout()), 143)
        self.assertEqual(job["conditions"]["depth"], 52)
        self.assertEqual(job["optimizer"]["max_grad_norm"], 1e-4)

    def test_central_differences_agree_with_analytical_gradients_at_smooth_points(self) -> None:
        self._run_isolated("test_central_differences_agree_with_analytical_gradients_at_smooth_points")

    def test_refuse_silent_substitutions(self) -> None:
        self._run_isolated("test_refuse_silent_substitutions")


def _main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--isolated":
        case_cls = _build_isolated_test_case()
        suite = unittest.TestSuite([case_cls(argv[1])])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1
    unittest.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
