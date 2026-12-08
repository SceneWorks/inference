"""Weights-free unit tests for DFlash2 domain distillation & export (SW-7361)."""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml

from scripts.ci import stage_pinned_hub_snapshots as stager
from scripts.release import dflash2_distill as mod
from scripts.release import speculative_bench_campaign as camp

REPO = Path(__file__).resolve().parents[2]


def _has_torch_and_safetensors() -> bool:
    try:
        import safetensors.torch  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[list[int], str]]) -> None:
    """Write a minimal valid safetensors file with zero-filled payloads using stdlib only."""
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8}
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (shape, dtype) in sorted(tensors.items()):
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * dtype_bytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(b"\x00" * offset)


def _tiny_qwen35_config() -> dict:
    """Tiny valid DFlash2 config whose quantized matrices are all 64-aligned for Q8/Q4."""
    return {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "is_causal": False,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 240,
            "selector_rank": 16,
            "selector_top_k": 4,
            "target_layer_ids": [0, 2],
        },
        "dtype": "bfloat16",
        "head_dim": 32,
        "hidden_act": "silu",
        "hidden_size": 64,
        "intermediate_size": 128,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "max_window_layers": 2,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_target_layers": 4,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 64,
        "tie_word_embeddings": False,
        "use_sliding_window": True,
        "vocab_size": 256,
    }


class BlockDraftContractTests(unittest.TestCase):
    def test_qwen38_and_qwen4_exact_tensor_counts_and_bytes_match_core_llm(self) -> None:
        q38 = mod.parse_dflash2_config(mod.QWEN38_27B_DFLASH2_CONFIG)
        self.assertFalse(q38.causal)
        self.assertEqual(q38.target_layer_ids, (5, 19, 33, 47, 61))
        self.assertEqual(len(mod.expected_dflash2_tensors(q38)), 81)
        self.assertEqual(len(mod.quantized_dflash2_matrices(q38)), 47)
        self.assertEqual(mod.check_target_compatibility(q38, "qwen35"), [])

        mem38 = mod.dflash2_memory_bytes(q38)
        # Exact numbers pinned in crates/contracts/core-llm/src/block_draft/tests.rs!
        self.assertEqual(mem38["bf16_payload_bytes"], 3_848_808_960)
        self.assertEqual(mem38["largest_group_window_bytes"], 665_845_760)
        self.assertEqual(mem38["q8_resident_bytes"], 2_164_124_160)
        self.assertEqual(mem38["q4_resident_bytes"], 1_265_625_600)

        q4 = mod.parse_dflash2_config(mod.QWEN4_35B_DFLASH2_CONFIG)
        self.assertTrue(q4.causal)
        self.assertEqual(q4.target_layer_ids, (19, 23, 27, 31, 35))
        self.assertEqual(len(mod.expected_dflash2_tensors(q4)), 81)
        self.assertEqual(mod.check_target_compatibility(q4, "qwen4"), [])
        self.assertEqual(mod.dflash2_memory_bytes(q4)["bf16_payload_bytes"], 395_158_784 * 2)
        # Non-causal Qwen3.8 draft is refused on Qwen4.
        self.assertTrue(mod.check_target_compatibility(q38, "qwen4"))

    def test_strict_checkpoint_validator_accepts_clean_bf16_and_rejects_drift(self) -> None:
        raw_cfg = _tiny_qwen35_config()
        cfg = mod.parse_dflash2_config(raw_cfg)
        target_spec = {
            "family": "qwen35",
            "hidden_size": 64,
            "num_layers": 4,
            "vocab_size": 256,
            "tokenizer_vocab": 250,
        }
        expected = {name: (shape, "BF16") for name, shape in mod.expected_dflash2_tensors(cfg)}

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
            (ckpt / "LICENSE").write_text(mod.apache2_license_text(), encoding="utf-8")
            _write_synthetic_safetensors(ckpt / "model.safetensors", expected)

            report = mod.validate_exported_checkpoint(
                ckpt, target_family="qwen35", target_spec=target_spec
            )
            self.assertTrue(report["valid"])
            self.assertTrue(report["mlx_q8_q4_compatible"])
            self.assertTrue(report["candle_q8_q4_compatible"])
            self.assertEqual(report["tensor_count"], len(expected))

            # Leaked LoRA adapter tensor must be refused.
            leaked = dict(expected)
            leaked["layers.0.self_attn.q_proj.lora_A.weight"] = ([8, 64], "BF16")
            _write_synthetic_safetensors(ckpt / "model.safetensors", leaked)
            with self.assertRaisesRegex(mod.ContractValidationError, "lora_A"):
                mod.validate_exported_checkpoint(
                    ckpt, target_family="qwen35", target_spec=target_spec
                )

            # Wrong dtype (F32 instead of BF16) must be refused.
            bad_dtype = dict(expected)
            bad_dtype["fc.weight"] = (bad_dtype["fc.weight"][0], "F32")
            _write_synthetic_safetensors(ckpt / "model.safetensors", bad_dtype)
            with self.assertRaisesRegex(mod.ContractValidationError, "F32"):
                mod.validate_exported_checkpoint(
                    ckpt, target_family="qwen35", target_spec=target_spec
                )

            # Missing tensor must be refused.
            missing = dict(expected)
            del missing["norm.weight"]
            _write_synthetic_safetensors(ckpt / "model.safetensors", missing)
            with self.assertRaisesRegex(mod.ContractValidationError, "norm.weight"):
                mod.validate_exported_checkpoint(
                    ckpt, target_family="qwen35", target_spec=target_spec
                )

            # Restore clean tensors but remove LICENSE -> LicenseComplianceError.
            _write_synthetic_safetensors(ckpt / "model.safetensors", expected)
            (ckpt / "LICENSE").unlink()
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_exported_checkpoint(
                    ckpt, target_family="qwen35", target_spec=target_spec
                )


class LicenseAndPromptGuardTests(unittest.TestCase):
    def test_license_guard_allows_apache2_and_blocks_minimax_and_radixark(self) -> None:
        mod.validate_source_license(mod.DEFAULT_QWEN38_TEACHER_REPO, "Apache-2.0", role="teacher")
        mod.validate_source_license(mod.DEFAULT_QWEN38_DRAFT_REPO, "Apache-2.0", role="base draft")
        mod.validate_source_license(mod.DEFAULT_QWEN4_TEACHER_REPO, "Apache-2.0", role="teacher")

        for forbidden in (
            "MiniMaxAI/MiniMax-H3-Image-PE",
            "/weights/minimax-h3-image/prompt/t2i/system_prompt.txt",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
        ):
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_source_license(forbidden, "Apache-2.0", role="test")

        with self.assertRaises(mod.LicenseComplianceError):
            mod.validate_source_license("some/model", "MIT", role="teacher")
        with self.assertRaises(mod.LicenseComplianceError):
            mod.validate_source_license("some/model", "", role="base draft")

        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "undeclared"
            bad_dir.mkdir()
            (bad_dir / "NO-LICENSE-DECLARED.txt").write_text("none\n", encoding="utf-8")
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_source_license(bad_dir, "Apache-2.0", role="base draft")

            mm_dir = Path(tmp) / "mm"
            (mm_dir / "prompt" / "t2i").mkdir(parents=True)
            (mm_dir / "prompt" / "t2i" / "system_prompt.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_source_license(mm_dir, "Apache-2.0", role="teacher")

    def test_training_prompts_are_disjoint_from_eval_and_minimax_free(self) -> None:
        prompts = mod.build_training_prompts(("describer_json", "h3_expand"), 48)
        self.assertEqual(len(prompts), 96)
        report = mod.verify_prompt_corpus_disjoint(prompts)
        self.assertTrue(report["disjoint"])
        self.assertTrue(report["minimax_clean"])

        # Colliding with a reserved eval prompt must fail loudly.
        contaminated = [
            {
                "id": "bad_eval_copy",
                "domain": "describer_json",
                "messages": [
                    {
                        "role": "user",
                        "content": "Photograph of a wet tram stop bench under cool evening rain reflections",
                    }
                ],
            }
        ]
        with self.assertRaises(mod.PromptDisjointnessError):
            mod.verify_prompt_corpus_disjoint(contaminated)

        # Colliding with MiniMax marker must fail loudly.
        mm_contaminated = [
            {
                "id": "bad_mm",
                "domain": "h3_expand",
                "messages": [{"role": "user", "content": "Copied from MiniMax-H3-Image-PE"}],
            }
        ]
        with self.assertRaises(mod.LicenseComplianceError):
            mod.verify_prompt_corpus_disjoint(mm_contaminated)


class PureLinearAlgebraAndLoRAMathTests(unittest.TestCase):
    def test_rms_norm_neox_rope_dynamic_conv_and_attention_mask(self) -> None:
        # RMSNorm scales unit vector to weight.
        normed = mod.pure_rms_norm([1.0, -1.0, 1.0, -1.0], [2.0, 3.0, 4.0, 5.0], 1e-6)
        for got, want in zip(normed, [2.0, -3.0, 4.0, -5.0]):
            self.assertAlmostEqual(got, want, places=5)

        # NeoX RoPE preserves L2 norm at every position and is identity at pos=0.
        vec = [0.5, -1.25, 0.75, 2.0]
        self.assertEqual(mod.pure_neox_rope(vec, 0, 1e7), vec)
        rot = mod.pure_neox_rope(vec, 17, 1e7)
        self.assertAlmostEqual(
            sum(x * x for x in vec), sum(x * x for x in rot), places=10
        )

        # 2-tap grouped dynamic causal convolution with zero-padding at t=0.
        # T=3, H=4, G_size=2 (G=2), K_conv=2.
        hidden = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ]
        base = [
            [1.0, 1.0, 0.5, 0.5],  # tap 0
            [0.2, 0.2, 0.1, 0.1],  # tap 1
        ]
        dyn = [
            [[0.5, -0.5], [0.0, 0.0]],  # t=0
            [[0.0, 0.5], [0.3, 0.4]],  # t=1
            [[0.1, 0.2], [0.0, 0.0]],  # t=2
        ]
        conv = mod.pure_dynamic_convolve(hidden, dyn, base, group_size=2)
        # t=0: tap 1 is zero-padded -> (base[0] + dyn[0][0][g]) * hidden[0]
        self.assertAlmostEqual(conv[0][0], (1.0 + 0.5) * 1.0, places=9)
        self.assertAlmostEqual(conv[0][2], (0.5 - 0.5) * 3.0, places=9)
        # t=1, c=0 (g=0): (1.0+0.0)*5.0 + (0.2+0.3)*1.0 = 5.5
        self.assertAlmostEqual(conv[1][0], 5.5, places=9)
        # t=1, c=3 (g=1): (0.5+0.5)*8.0 + (0.1+0.4)*4.0 = 10.0
        self.assertAlmostEqual(conv[1][3], 10.0, places=9)

        # Attention masks: non-causal Qwen3.8 vs causal Qwen4 with sliding window=4.
        non_causal = mod.pure_dflash2_attention_mask(3, 3, sliding_window=4, causal=False)
        # Query i=0 (pos 3) sees ctx j=0 (dist=3 < 4), j=1, j=2 and ALL block keys.
        self.assertEqual(non_causal[0], [True, True, True, True, True, True])
        # Query i=1 (pos 4) cannot see ctx j=0 (dist=4 >= 4), still sees all block keys.
        self.assertEqual(non_causal[1], [False, True, True, True, True, True])

        causal = mod.pure_dflash2_attention_mask(3, 3, sliding_window=4, causal=True)
        self.assertEqual(causal[0], [True, True, True, True, False, False])
        self.assertEqual(causal[1], [False, True, True, True, True, False])
        self.assertEqual(causal[2], [False, False, True, True, True, True])

        # Decaying position weights emphasize early positions and sum to 1.
        pw = mod.position_loss_weights(7, decay=0.85)
        self.assertAlmostEqual(sum(pw), 1.0, places=10)
        self.assertTrue(all(pw[i] > pw[i + 1] for i in range(6)))

    def test_pure_lora_merge_exact_equivalence(self) -> None:
        base_w = [[0.5, -0.2, 0.3, 0.1], [-0.4, 0.8, -0.1, 0.6], [0.2, 0.3, 0.7, -0.5]]
        lora_a = [[0.1, -0.2, 0.3, 0.4], [-0.5, 0.2, 0.1, -0.3]]
        lora_b = [[0.6, -0.1], [-0.2, 0.5], [0.3, 0.4]]
        alpha = 4.0
        merged = mod.pure_lora_merge(base_w, lora_a, lora_b, alpha)
        x = [1.2, -0.7, 0.4, 2.1]

        scale = alpha / len(lora_a)
        for o in range(len(base_w)):
            base_y = sum(base_w[o][i] * x[i] for i in range(len(x)))
            ax = [sum(lora_a[r][i] * x[i] for i in range(len(x))) for r in range(len(lora_a))]
            lora_y = scale * sum(lora_b[o][r] * ax[r] for r in range(len(lora_a)))
            merged_y = sum(merged[o][i] * x[i] for i in range(len(x)))
            self.assertAlmostEqual(base_y + lora_y, merged_y, places=10)


class WorkflowAndPairedComparisonTests(unittest.TestCase):
    def test_plan_workflow_request_modes_and_qwen4_from_scratch_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            preflight = mod.plan_workflow_request("{}", output_dir=out)
            self.assertEqual(preflight["mode"], "preflight")
            self.assertFalse(preflight["publish"])
            self.assertEqual(preflight["asset_setup"], "hub-snapshots")
            self.assertIn("DFLASH2_TEACHER_SNAPSHOT", preflight["hub_snapshots"])
            self.assertIn("DFLASH2_BASE_DRAFT_SNAPSHOT", preflight["hub_snapshots"])

            distill = mod.plan_workflow_request(
                {
                    "mode": "distill",
                    "publish": True,
                    "publish_repo": "SceneWorks/qwen3.8-27b-dflash2-domain",
                    "epochs": 3,
                }
            )
            self.assertEqual(distill["mode"], "distill")
            self.assertEqual(distill["asset_setup"], "hub-snapshots")
            self.assertTrue(distill["publish"])
            self.assertTrue(distill["run_bench"])

            # Local-only plan has no hub_snapshots and omits asset_setup.
            local_plan = mod.plan_workflow_request(
                {
                    "mode": "preflight",
                    "teacher": "/weights/qwen38",
                    "init_from_draft": r"D:\weights\qwen38-dflash2",
                }
            )
            self.assertEqual(local_plan["hub_snapshots"], {})
            self.assertNotIn("asset_setup", local_plan)

            # Publishing outside SceneWorks/ is refused.
            with self.assertRaises(mod.DistillError):
                mod.plan_workflow_request(
                    {"mode": "distill", "publish": True, "publish_repo": "other-org/draft"}
                )

            # Qwen4 from-scratch against Apache-2.0 teacher succeeds without a base draft.
            q4_plan = mod.plan_workflow_request(
                {
                    "mode": "preflight",
                    "target_family": "qwen4",
                    "from_scratch": True,
                    "teacher": f"hub:{mod.DEFAULT_QWEN4_TEACHER_REPO}@{'a' * 40}",
                    "teacher_license": "Apache-2.0",
                }
            )
            self.assertTrue(q4_plan["from_scratch"])
            self.assertIsNone(q4_plan["base_draft"])
            self.assertEqual(q4_plan["asset_setup"], "hub-snapshots")

            # Fine-tuning from RadixArk's undeclared-license Qwen4 draft is strictly refused.
            with self.assertRaises(mod.LicenseComplianceError):
                mod.plan_workflow_request(
                    {
                        "mode": "distill",
                        "target_family": "qwen4",
                        "from_scratch": False,
                        "teacher": f"hub:{mod.DEFAULT_QWEN4_TEACHER_REPO}@{'a' * 40}",
                        "init_from_draft": f"hub:RadixArk/Qwen4-35B-A3B-Dflash2@{'b' * 40}",
                    }
                )

    def test_stage_pinned_hub_snapshots_accepts_planned_json(self) -> None:
        """Exercise stage_pinned_hub_snapshots.py's plan validation directly on plan.json."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            hub_dir = root / "hub"
            runner_temp = root / "runner_temp"
            github_env = root / "github_env"
            hub_dir.mkdir()
            runner_temp.mkdir()
            github_env.write_text("", encoding="utf-8")

            plan = mod.plan_workflow_request("{}", output_dir=out_dir)
            plan_path = out_dir / "plan.json"
            self.assertEqual(plan["asset_setup"], "hub-snapshots")

            captured_snapshots: dict = {}

            def _fake_stage(snapshots: dict, hub: Path, *, native_home=None) -> dict:
                captured_snapshots.update(snapshots)
                return {
                    name: {
                        **pin,
                        "path": str(hub / name.lower()),
                        "status": "verified",
                        "fetched": [],
                        "kept_existing": [],
                        "placed_by_another_job": [],
                        "manifest_sha256": "0" * 64,
                        "files": {},
                    }
                    for name, pin in snapshots.items()
                }

            env = {
                "GITHUB_ENV": str(github_env),
                "RUNNER_TEMP": str(runner_temp),
                "MODEL_PROOF_HUB_ROOT": str(hub_dir),
            }
            with (
                mock.patch.object(sys, "argv", ["stage_pinned_hub_snapshots.py", "--plan", str(plan_path)]),
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(stager, "stage", side_effect=_fake_stage),
            ):
                rc = stager.main()

            self.assertEqual(rc, 0)
            self.assertIn("DFLASH2_TEACHER_SNAPSHOT", captured_snapshots)
            self.assertIn("DFLASH2_BASE_DRAFT_SNAPSHOT", captured_snapshots)
            written_env = github_env.read_text(encoding="utf-8")
            self.assertIn("DFLASH2_TEACHER_SNAPSHOT=", written_env)
            self.assertIn("DFLASH2_BASE_DRAFT_SNAPSHOT=", written_env)
            self.assertTrue((runner_temp / "model-proof-hub-snapshots.json").is_file())

    def test_request_validation_rejects_malformed_specs_paths_repos_and_bounds(self) -> None:
        valid_rev = "a" * 40
        # 1. Malformed hub: specs and unsafe subpaths must fail closed.
        bad_hub_specs = [
            "hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@deadbeef",  # short SHA
            "hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated",  # missing @rev
            "hub:badrepo@" + valid_rev,  # missing org/
            f"hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@{valid_rev}/../escape",
            f"hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@{valid_rev}/a/./b",
            f"hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@{valid_rev}/a\\b",
            f"hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@{valid_rev}/a//b",
            f"hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@{valid_rev}/a:b",
        ]
        for spec in bad_hub_specs:
            with self.subTest(hub_spec=spec):
                with self.assertRaises(mod.DistillError):
                    mod.plan_workflow_request({"mode": "preflight", "teacher": spec})

        # 2. URL schemes, relative paths, and traversal in local paths must be refused.
        bad_local_specs = [
            "http://example.com/model",
            "https://huggingface.co/org/model",
            "file:///weights/qwen38",
            "file:/weights/qwen38",
            "s3://bucket/model",
            "weights/qwen38",
            "./weights/qwen38",
            "../weights/qwen38",
            "/weights/../etc/passwd",
            "/weights/./qwen38",
            "/weights/foo\\bar",
            r"D:\weights\..\secret",
            r"D:\weights\.\qwen38",
            "//server/share/model",
        ]
        for spec in bad_local_specs:
            with self.subTest(local_spec=spec):
                with self.assertRaises(mod.DistillError):
                    mod.plan_workflow_request({"mode": "preflight", "teacher": spec})

        # 3. Invalid publish_repo values must be rejected in both planning and publication.
        bad_publish_repos = [
            "other-org/draft",
            "SceneWorks/",
            "SceneWorks/sub/path",
            "SceneWorks/bad name",
            "SceneWorks/..",
            "SceneWorks/foo..bar",
            "SceneWorks/draft?query=1",
        ]
        for repo in bad_publish_repos:
            with self.subTest(publish_repo=repo):
                with self.assertRaises(mod.DistillError):
                    mod.plan_workflow_request(
                        {"mode": "distill", "publish": True, "publish_repo": repo}
                    )
                with self.assertRaises(mod.DistillError):
                    mod.publish_dflash2_checkpoint(Path("/nonexistent"), repo, "msg")

        # 4. Out-of-bounds or mistyped numeric hyperparameters must be rejected.
        bad_hparams = [
            {"epochs": 0},
            {"epochs": -1},
            {"epochs": True},
            {"lora_rank": 0},
            {"lora_alpha": 0.0},
            {"lora_dropout": -0.1},
            {"lora_dropout": 1.0},
            {"batch_size": 0},
            {"grad_accum": 0},
            {"learning_rate": 0.0},
            {"learning_rate": -1e-4},
            {"learning_rate": float("nan")},
            {"pos_decay": 0.0},
            {"pos_decay": 1.01},
            {"selector_loss_weight": -0.01},
            {"max_new_tokens_extract": 0},
            {"bench_max_new_tokens": 0},
            {"bench_repeats": 0},
            {"wait_minutes": -1.0},
        ]
        for override in bad_hparams:
            with self.subTest(override=override):
                with self.assertRaises(mod.DistillError):
                    mod.plan_workflow_request({"mode": "preflight", **override})

    def test_speculative_bench_env_uses_new_tokens_not_max_new_tokens(self) -> None:
        env_json = mod._build_speculative_bench_env(
            base_env={"CUDA_VISIBLE_DEVICES": "0"},
            teacher_path=Path("/weights/teacher"),
            draft_dir=Path("/weights/draft"),
            precision="q8",
            prompt_set="describer_json",
            max_new_tokens=256,
            repeats=3,
            output_path=Path("/out/base.json"),
        )
        self.assertEqual(env_json["SPECULATIVE_BENCH_NEW_TOKENS"], "256")
        self.assertNotIn("SPECULATIVE_BENCH_MAX_NEW_TOKENS", env_json)
        self.assertEqual(env_json["SPECULATIVE_BENCH_REPEATS"], "3")
        self.assertEqual(env_json["SPECULATIVE_BENCH_CONSTRAINT"], "json")

        env_h3 = mod._build_speculative_bench_env(
            base_env={},
            teacher_path=Path("/weights/teacher"),
            draft_dir=Path("/weights/draft"),
            precision="q4",
            prompt_set="h3_expand",
            max_new_tokens=192,
            repeats=2,
            output_path=Path("/out/h3.json"),
        )
        self.assertEqual(env_h3["SPECULATIVE_BENCH_NEW_TOKENS"], "192")
        self.assertNotIn("SPECULATIVE_BENCH_MAX_NEW_TOKENS", env_h3)
        self.assertEqual(env_h3["SPECULATIVE_BENCH_CONSTRAINT"], "h3_expand_schema")

    def test_teacher_tap_hook_selection_for_qwen35_and_qwen4(self) -> None:
        dummy_layers = [
            SimpleNamespace(idx=i, input_layernorm=SimpleNamespace(layer_idx=i, kind="ln"))
            for i in range(40)
        ]
        q35_hooks = mod._select_teacher_tap_hooks(
            dummy_layers, target_family="qwen35", target_layer_ids=(5, 19, 33)
        )
        self.assertEqual(
            [(tid, m.idx, kind) for tid, m, kind in q35_hooks],
            [(5, 5, "post"), (19, 19, "post"), (33, 33, "post")],
        )

        q4_hooks = mod._select_teacher_tap_hooks(
            dummy_layers, target_family="qwen4", target_layer_ids=(19, 23, 27, 31, 35)
        )
        self.assertEqual(
            [(tid, m.layer_idx, m.kind, kind) for tid, m, kind in q4_hooks],
            [
                (19, 20, "ln", "pre"),
                (23, 24, "ln", "pre"),
                (27, 28, "ln", "pre"),
                (31, 32, "ln", "pre"),
                (35, 36, "ln", "pre"),
            ],
        )

        # Missing input_layernorm on Qwen4 fails loudly.
        broken_layers = [SimpleNamespace(idx=i) for i in range(40)]
        with self.assertRaises(mod.ContractValidationError):
            mod._select_teacher_tap_hooks(
                broken_layers, target_family="qwen4", target_layer_ids=(19,)
            )

        # Qwen4 teacher loading delegates to qwen4_reference.load (MappedRows mmap n-gram table).
        fake_model = object()
        fake_q4_ref = SimpleNamespace(load=mock.Mock(return_value=fake_model))
        with (
            mock.patch.object(mod, "_require_torch", return_value=(None, None, None)),
            mock.patch.dict(sys.modules, {"scripts.release.qwen4_reference": fake_q4_ref}),
        ):
            loaded = mod._load_teacher_model(
                Path("/weights/qwen4"), target_family="qwen4", device="cuda"
            )
        self.assertIs(loaded, fake_model)
        fake_q4_ref.load.assert_called_once_with(Path("/weights/qwen4"), "cuda")

    def test_real_weights_workflow_wiring_and_input_cap(self) -> None:
        rw_path = REPO / ".github" / "workflows" / "real-weights.yml"
        called_path = REPO / ".github" / "workflows" / "real-weights-dflash2-distill.yml"
        rw = yaml.safe_load(rw_path.read_text(encoding="utf-8"))
        called = yaml.safe_load(called_path.read_text(encoding="utf-8"))

        dispatch_inputs = rw[True]["workflow_dispatch"]["inputs"]
        self.assertLessEqual(len(dispatch_inputs), 25)
        self.assertIn("dflash2-distill", dispatch_inputs["profile"]["options"])
        self.assertIn("dflash2-distill", rw["jobs"])
        self.assertEqual(
            rw["jobs"]["dflash2-distill"]["uses"],
            "./.github/workflows/real-weights-dflash2-distill.yml",
        )
        self.assertIn("workflow_call", called[True])
        job = called["jobs"]["candle-dflash2-distill"]
        self.assertEqual(job["runs-on"], ["self-hosted", "windows", "cuda", "real-weights"])

    def test_paired_draft_comparison_metrics_and_greedy_parity(self) -> None:
        greedy_sampling = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "repetition_context": 0,
        }

        def _make_doc(
            acc: float,
            tok_s: float,
            wall_ms: float,
            draft_digest: str | None,
            *,
            off_digest: str | None = "deadbeef01234567:256",
            doc_sampling: dict | str = greedy_sampling,
            row_sampling: dict | None = None,
        ) -> dict:
            off_row: dict = {
                "prompt_id": "describer_json_scene",
                "class": "describer_json",
                "requested": "off",
                "prompt_tokens": 100,
                "generated_tokens": 256,
                "sampling": row_sampling if row_sampling is not None else doc_sampling,
                "samples": [{"decode_tok_s": 40.0, "wall_ms": 6000.0, "prefix_hit_tokens": 0}],
            }
            if off_digest is not None:
                off_row["token_digest"] = off_digest
            draft_row: dict = {
                "prompt_id": "describer_json_scene",
                "class": "describer_json",
                "requested": {"proposer": "block_draft", "depth": "recommended"},
                "prompt_tokens": 100,
                "mean_accepted_length": acc,
                "generated_tokens": 256,
                "verify_steps": 64,
                "draft": {"source": "draft", "format": "dflash2", "precision": "q8"},
                "draft_time": {"per_call_ms": 3.2},
                "sampling": row_sampling if row_sampling is not None else doc_sampling,
                "samples": [{"decode_tok_s": tok_s, "wall_ms": wall_ms, "prefix_hit_tokens": 0}],
            }
            if draft_digest is not None:
                draft_row["token_digest"] = draft_digest
            return {
                "schema": "speculative-bench/v1",
                "backend": "candle-cuda",
                "prompt_set": "describer_json",
                "sampling": doc_sampling,
                "rows": [off_row, draft_row],
            }

        with tempfile.TemporaryDirectory() as tmp:
            base_p = Path(tmp) / "base.json"
            cand_p = Path(tmp) / "distilled.json"
            digest_ok = "deadbeef01234567:256"
            base_p.write_text(json.dumps(_make_doc(2.4, 80.0, 3200.0, digest_ok)), encoding="utf-8")
            cand_p.write_text(json.dumps(_make_doc(3.6, 108.0, 2400.0, digest_ok)), encoding="utf-8")

            report = camp.compare_draft_documents(
                base_path=base_p,
                candidate_path=cand_p,
                base_label="base:q8",
                candidate_label="distilled:q8",
            )
            agg = report["aggregate"]
            self.assertAlmostEqual(agg["mean_accepted_delta"], 1.2, places=6)
            self.assertAlmostEqual(agg["geomean_decode_tok_s_ratio"], 108.0 / 80.0, places=6)
            self.assertAlmostEqual(agg["geomean_wall_ms_speedup"], 3200.0 / 2400.0, places=6)
            self.assertTrue(agg["all_greedy_identical"])
            md = camp.format_draft_comparison_markdown(report)
            self.assertIn("describer_json_scene", md)
            self.assertIn("+1.20", md)

            # Greedy token_digest mismatch between base and candidate must fail (E1).
            cand_p.write_text(
                json.dumps(_make_doc(3.6, 108.0, 2400.0, "cafebabe89abcdef:256")), encoding="utf-8"
            )
            bad = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
            self.assertFalse(bad["aggregate"]["all_greedy_identical"])

            # Greedy mismatch against `off` row must also fail (E1).
            base_p.write_text(
                json.dumps(_make_doc(2.4, 80.0, 3200.0, digest_ok, off_digest="0000000000000001:256")),
                encoding="utf-8",
            )
            cand_p.write_text(
                json.dumps(_make_doc(3.6, 108.0, 2400.0, digest_ok, off_digest=digest_ok)),
                encoding="utf-8",
            )
            bad_off = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
            self.assertFalse(bad_off["aggregate"]["all_greedy_identical"])

            # Missing or empty token_digest under greedy sampling must fail closed!
            base_p.write_text(json.dumps(_make_doc(2.4, 80.0, 3200.0, digest_ok)), encoding="utf-8")
            for missing_val in (None, ""):
                cand_p.write_text(
                    json.dumps(_make_doc(3.6, 108.0, 2400.0, missing_val)), encoding="utf-8"
                )
                missing_rep = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
                self.assertFalse(missing_rep["aggregate"]["all_greedy_identical"])

            # Per-row non-greedy sampling override disables greedy parity check.
            stochastic = {**greedy_sampling, "temperature": 0.7}
            base_p.write_text(
                json.dumps(_make_doc(2.4, 80.0, 3200.0, None, row_sampling=stochastic)),
                encoding="utf-8",
            )
            cand_p.write_text(
                json.dumps(_make_doc(3.6, 108.0, 2400.0, None, row_sampling=stochastic)),
                encoding="utf-8",
            )
            stoch_rep = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
            self.assertIsNone(stoch_rep["aggregate"]["all_greedy_identical"])


@unittest.skipUnless(
    os.environ.get("DFLASH2_RUN_TORCH_TESTS") == "1" and _has_torch_and_safetensors(),
    "set DFLASH2_RUN_TORCH_TESTS=1 with torch + safetensors installed to run PyTorch DFlash2 tests",
)
class TorchDFlash2DistillTests(unittest.TestCase):
    def test_torch_dflash2_matches_sglang_tiny_qwen4_reference(self) -> None:
        """Verify PyTorch DFlash2 forward & selector math against committed random-weight Qwen4 reference."""
        import torch
        from safetensors.torch import load_file

        cls = mod.build_torch_dflash2_classes()

        # Causal DFlash2 (Qwen4 tiny_dflash2 reference)
        q4_dir = REPO / "crates" / "llm" / "testdata" / "qwen4" / "tiny_dflash2"
        q4_ref = load_file(
            str(REPO / "crates" / "llm" / "testdata" / "qwen4" / "tiny_dflash2_reference.safetensors")
        )
        q4_target = {}
        for shard in sorted((REPO / "crates" / "llm" / "testdata" / "qwen4" / "tiny").glob("*.safetensors")):
            q4_target.update(load_file(str(shard)))
        q4_cfg = mod.parse_dflash2_config(
            json.loads((q4_dir / "config.json").read_text(encoding="utf-8"))
        )
        q4_model = cls["DFlash2DraftModel"](q4_cfg).float()
        q4_weights = {k: v.float() for k, v in load_file(str(q4_dir / "model.safetensors")).items()}
        q4_model.load_strict_state_dict(q4_weights)
        q4_model.eval()

        with torch.no_grad():
            taps = q4_ref["taps"].float().unsqueeze(0)
            ctx = q4_model.project_context(taps).squeeze(0)
            torch.testing.assert_close(ctx, q4_ref["context"].float(), rtol=1e-4, atol=1e-4)

            blk_ids = q4_ref["block_ids"].long()
            embeds = q4_target["model.language_model.embed_tokens.weight"].float()[blk_ids].unsqueeze(0)
            block_all = q4_model.forward_block(taps, embeds, return_all_rows=True).squeeze(0)
            torch.testing.assert_close(block_all, q4_ref["block"].float(), rtol=1e-3, atol=1e-3)

            # Candidate selector lattice parity
            draft_rows = block_all[1:]
            logits = draft_rows @ q4_target["lm_head.weight"].float().T
            cand_ids = q4_ref["candidates"].long()
            unary = torch.gather(logits, -1, cand_ids)
            scores = q4_model.candidate_selector.build_lattice(
                candidate_ids=cand_ids.unsqueeze(0),
                unary_logits=unary.unsqueeze(0),
                hidden_states=draft_rows.unsqueeze(0),
                anchor_token_ids=blk_ids[0:1],
            ).squeeze(0)
            torch.testing.assert_close(scores, q4_ref["scores"].float(), rtol=1e-3, atol=1e-3)

    def test_torch_qwen4_tap_hook_captures_collapsed_3d_attention_input(self) -> None:
        import torch
        import torch.nn as nn

        class _FakeQwen4Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = nn.Identity()

            def forward(self, streams_4d: torch.Tensor) -> torch.Tensor:
                # Collapse [B, T, 4, H] -> [B, T, H] before input_layernorm, mirroring Qwen4 hyper-connections.
                collapsed = streams_4d.mean(dim=2)
                _ = self.input_layernorm(collapsed)
                return streams_4d

        layers = nn.ModuleList([_FakeQwen4Layer() for _ in range(4)])
        captured: dict[int, torch.Tensor] = {}
        handles = mod._register_teacher_tap_hooks(
            layers, target_family="qwen4", target_layer_ids=(0, 2), captured=captured
        )
        try:
            streams = torch.randn(1, 5, 4, 16)
            for layer in layers:
                streams = layer(streams)
        finally:
            for h in handles:
                h.remove()

        self.assertEqual(sorted(captured), [0, 2])
        for tid in (0, 2):
            self.assertEqual(tuple(captured[tid].shape), (1, 5, 16))
            self.assertEqual(captured[tid].dtype, torch.bfloat16)

    def test_torch_lora_inject_merge_exactness_and_export(self) -> None:
        import torch

        cls = mod.build_torch_dflash2_classes()
        raw_cfg = _tiny_qwen35_config()
        cfg = mod.parse_dflash2_config(raw_cfg)
        torch.manual_seed(7)
        model = cls["DFlash2DraftModel"](cfg).float()

        taps = torch.randn(1, 6, cfg.tap_width)
        embeds = torch.randn(1, cfg.block_size, cfg.hidden_size)
        with torch.no_grad():
            y_base = model.forward_block(taps, embeds)

        # Inject LoRA -> at initialization lora_B == 0 so forward is identical to base.
        wrapped = cls["inject_lora"](model, rank=4, alpha=8.0)
        self.assertEqual(len(wrapped), len(mod.quantized_dflash2_matrices(cfg)))
        with torch.no_grad():
            y_init = model.forward_block(taps, embeds)
        torch.testing.assert_close(y_init, y_base, rtol=1e-5, atol=1e-5)

        # Populate non-zero LoRA B weights and verify merge produces identical output.
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("lora_B"):
                    param.normal_(0.0, 0.05)
            y_lora = model.forward_block(taps, embeds)
        self.assertGreater((y_lora - y_base).abs().max().item(), 1e-4)

        merged_count = cls["merge_lora_weights"](model, dtype=torch.float32)
        self.assertEqual(merged_count, len(wrapped))
        with torch.no_grad():
            y_merged = model.forward_block(taps, embeds)
        torch.testing.assert_close(y_merged, y_lora, rtol=1e-5, atol=1e-5)

        # Export to BF16 safetensors and verify zero extra tensors + strict BlockDraftConfig + SOURCE_REVISION.json.
        tiny_target_spec = {
            "family": "qwen35",
            "hidden_size": 64,
            "num_layers": 4,
            "vocab_size": 256,
            "tokenizer_vocab": 250,
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "exported"
            report = mod.export_dflash2_checkpoint(
                model,
                raw_cfg,
                out_dir,
                target_family="qwen35",
                target_spec=tiny_target_spec,
                teacher_repo=mod.DEFAULT_QWEN38_TEACHER_REPO,
                teacher_revision=mod.DEFAULT_QWEN38_TEACHER_REV,
                base_draft_repo=mod.DEFAULT_QWEN38_DRAFT_REPO,
                base_draft_revision=mod.DEFAULT_QWEN38_DRAFT_REV,
            )
            self.assertTrue(report["valid"])
            self.assertTrue(report["mlx_q8_q4_compatible"])
            self.assertTrue(report["candle_q8_q4_compatible"])
            self.assertEqual(report["tensor_count"], len(mod.expected_dflash2_tensors(cfg)))
            self.assertTrue((out_dir / "LICENSE").is_file())
            self.assertTrue((out_dir / "README.md").is_file())
            self.assertTrue((out_dir / "SOURCE_REVISION.json").is_file())
            src_rev = json.loads((out_dir / "SOURCE_REVISION.json").read_text(encoding="utf-8"))
            self.assertEqual(src_rev["teacher_repo"], mod.DEFAULT_QWEN38_TEACHER_REPO)
            self.assertEqual(src_rev["teacher_revision"], mod.DEFAULT_QWEN38_TEACHER_REV)
            self.assertEqual(src_rev["base_draft_repo"], mod.DEFAULT_QWEN38_DRAFT_REPO)
            self.assertEqual(src_rev["base_draft_revision"], mod.DEFAULT_QWEN38_DRAFT_REV)
            self.assertEqual(src_rev["init_mode"], "lora")
            readme = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn(mod.DEFAULT_QWEN38_TEACHER_REV, readme)
            self.assertIn(mod.DEFAULT_QWEN38_DRAFT_REV, readme)

    def test_torch_from_scratch_uses_fp32_master_weights_and_actual_provenance(self) -> None:
        import torch
        from safetensors.torch import save_file

        raw_cfg = _tiny_qwen35_config()
        raw_cfg["is_causal"] = True
        cfg = mod.parse_dflash2_config(raw_cfg)
        tiny_q4_spec = {
            "family": "qwen4",
            "hidden_size": 64,
            "num_layers": 4,
            "vocab_size": 256,
            "tokenizer_vocab": 250,
        }
        q4_rev = "c" * 40

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            (ds_dir / "samples").mkdir(parents=True)
            out_dir = root / "exported"

            torch.manual_seed(11)
            save_file(
                {
                    "embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                    "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                },
                str(ds_dir / "target_io.safetensors"),
                metadata={"format": "pt"},
            )
            seq_len = 24
            save_file(
                {
                    "input_ids": torch.randint(0, 200, (seq_len,), dtype=torch.int64),
                    "taps": torch.randn(seq_len, cfg.tap_width, dtype=torch.bfloat16),
                },
                str(ds_dir / "samples" / "s0.safetensors"),
                metadata={"format": "pt"},
            )
            manifest = {
                "target_family": "qwen4",
                "target_layer_ids": [0, 2],
                "teacher_snapshot": "/weights/qwen4-heretic",
                "teacher_repo": mod.DEFAULT_QWEN4_TEACHER_REPO,
                "teacher_revision": q4_rev,
                "teacher_license": "Apache-2.0",
                "target_io": "target_io.safetensors",
                "samples": [
                    {
                        "id": "s0",
                        "domain": "describer_json",
                        "file": "samples/s0.safetensors",
                        "prompt_len": 6,
                        "seq_len": seq_len,
                        "completion_len": seq_len - 6,
                    }
                ],
            }
            (ds_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            result = mod.train_dflash2_distill(
                ds_dir,
                out_dir,
                target_family="qwen4",
                from_scratch=True,
                from_scratch_config=raw_cfg,
                target_spec=tiny_q4_spec,
                epochs=1,
                batch_size=1,
                grad_accum=1,
                max_windows_per_sample=2,
            )

            # Finding 6: from-scratch trainable master weights stay FP32 during AdamW, exported to BF16.
            self.assertEqual(result["training"]["trainable_dtypes"], ["float32"])
            self.assertTrue(result["validation"]["valid"])

            # Finding 5: actual Qwen4 provenance flows into SOURCE_REVISION.json and README.md.
            src_rev = json.loads((out_dir / "SOURCE_REVISION.json").read_text(encoding="utf-8"))
            self.assertEqual(src_rev["teacher_repo"], mod.DEFAULT_QWEN4_TEACHER_REPO)
            self.assertEqual(src_rev["teacher_revision"], q4_rev)
            self.assertIsNone(src_rev["base_draft_repo"])
            self.assertIsNone(src_rev["base_draft_revision"])
            self.assertEqual(src_rev["init_mode"], "from-scratch")
            self.assertEqual(src_rev["target_family"], "qwen4")

            readme = (out_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn(mod.DEFAULT_QWEN4_TEACHER_REPO, readme)
            self.assertIn(q4_rev, readme)
            self.assertIn("initialized from scratch", readme)
            self.assertNotIn(mod.DEFAULT_QWEN38_TEACHER_REPO, readme)
            self.assertNotIn(mod.DEFAULT_QWEN38_DRAFT_REPO, readme)


if __name__ == "__main__":
    unittest.main()
