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
    def test_license_guard_allows_apache2_and_blocks_minimax_and_unlicensed_radixark(self) -> None:
        mod.validate_source_license(mod.DEFAULT_QWEN38_TEACHER_REPO, "Apache-2.0", role="teacher")
        mod.validate_source_license(mod.DEFAULT_QWEN38_DRAFT_REPO, "Apache-2.0", role="base draft")
        mod.validate_source_license(mod.DEFAULT_QWEN4_TEACHER_REPO, "Apache-2.0", role="teacher")
        mod.validate_source_license(
            f"{mod.DEFAULT_QWEN4_DRAFT_REPO}@{mod.DEFAULT_QWEN4_DRAFT_REV}",
            "Apache-2.0",
            role="base draft",
        )

        for forbidden in (
            "MiniMaxAI/MiniMax-H3-Image-PE",
            "/weights/minimax-h3-image/prompt/t2i/system_prompt.txt",
            f"RadixArk/Qwen4-35B-A3B-Dflash2@{mod.UNLICENSED_QWEN4_DRAFT_REV}",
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

            # A local RadixArk snapshot directory without an Apache-2.0 LICENSE file is refused,
            # while one carrying Apache-2.0 LICENSE is accepted.
            radix_dir = Path(tmp) / "models--RadixArk--Qwen4-35B-A3B-Dflash2"
            radix_dir.mkdir()
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_source_license(radix_dir, "Apache-2.0", role="base draft")
            (radix_dir / "LICENSE").write_text(mod.apache2_license_text(), encoding="utf-8")
            mod.validate_source_license(radix_dir, "Apache-2.0", role="base draft")

            mm_dir = Path(tmp) / "mm"
            (mm_dir / "prompt" / "t2i").mkdir(parents=True)
            (mm_dir / "prompt" / "t2i" / "system_prompt.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(mod.LicenseComplianceError):
                mod.validate_source_license(mm_dir, "Apache-2.0", role="teacher")

    def test_training_prompts_are_disjoint_from_eval_and_minimax_free(self) -> None:
        self.assertEqual(len(mod.DESCRIBER_TRAINING_SCENES), 64)
        self.assertEqual(len(mod.H3_EXPAND_TRAINING_IDEAS), 64)
        prompts = mod.build_training_prompts(("describer_json", "h3_expand"), 64)
        self.assertEqual(len(prompts), 128)
        report = mod.verify_prompt_corpus_disjoint(prompts)
        self.assertTrue(report["disjoint"])
        self.assertTrue(report["minimax_clean"])

        # Explicit zero 4-gram overlap against RESERVED_EVAL_PHRASES.
        eval_4grams = set()
        for phrase in mod.RESERVED_EVAL_PHRASES:
            eval_4grams |= mod._word_ngrams(phrase, 4)
        for rec in prompts:
            user_text = " ".join(m["content"] for m in rec["messages"] if m["role"] == "user")
            self.assertEqual(
                mod._word_ngrams(user_text, 4) & eval_4grams,
                set(),
                f"training prompt {rec['id']} shares a 4-gram with RESERVED_EVAL_PHRASES",
            )

        # Verify domain thinking and sampling schedules match production constraints.
        describer_prompts = [p for p in prompts if p["domain"] == "describer_json"]
        h3_prompts = [p for p in prompts if p["domain"] == "h3_expand"]
        self.assertEqual(len(describer_prompts), 64)
        self.assertEqual(len(h3_prompts), 64)
        for idx, p in enumerate(describer_prompts):
            self.assertFalse(p["enable_thinking"])
            if idx % 2 == 0:
                self.assertFalse(p["do_sample"])
                self.assertEqual(p["temperature"], 0.0)
            else:
                self.assertTrue(p["do_sample"])
                self.assertAlmostEqual(p["temperature"], 0.4)
                self.assertAlmostEqual(p["top_p"], 0.9)
        for p in h3_prompts:
            self.assertTrue(p["enable_thinking"])
            self.assertTrue(p["do_sample"])
            self.assertAlmostEqual(p["temperature"], 0.7)
            self.assertAlmostEqual(p["top_p"], 0.95)
            self.assertEqual(p["top_k"], 20)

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

    def test_normalize_teacher_completion_strips_fences_and_compacts_h3_schema(self) -> None:
        # 1. describer_json: strip markdown fence & prose, return clean valid JSON starting with '{'.
        raw_desc = (
            "Here is the scene description:\n```json\n"
            '{\n  "description": "man_1 coiling rope",\n  "style": "Documentary"\n}\n'
            "```\n"
        )
        clean_desc = mod.normalize_teacher_completion("describer_json", raw_desc)
        self.assertTrue(clean_desc.startswith("{"))
        self.assertNotIn("```", clean_desc)
        parsed_desc = json.loads(clean_desc)
        self.assertEqual(parsed_desc["description"], "man_1 coiling rope")
        self.assertEqual(parsed_desc["style"], "Documentary")

        # 2. h3_expand with full <think>...</think> + fenced pretty JSON -> compact schema JSON.
        raw_h3 = (
            "<think>\nChoose 21:9 for wide horizon.\n</think>\n\n"
            "```json\n"
            "{\n"
            '  "aspect_ratio": "21:9",\n'
            '  "expanded_caption": "Wide cinema frame of an icebreaker cutting through sapphire ice.",\n'
            '  "extra_ignored": true\n'
            "}\n"
            "```\n"
        )
        clean_h3 = mod.normalize_teacher_completion("h3_expand", raw_h3)
        self.assertEqual(
            clean_h3,
            "<think>\nChoose 21:9 for wide horizon.\n</think>"
            '{"expanded_caption":"Wide cinema frame of an icebreaker cutting through sapphire ice.","aspect_ratio":"21:9"}',
        )

        # 3. h3_expand when prompt opened <think>\n so completion starts with reasoning + </think>.
        raw_h3_prompt_opened = (
            "Reasoning about framing.\n</think>\n```json\n"
            '{\n  "expanded_caption": "Moody jazz hall", "aspect_ratio": "16:9"\n}\n```'
        )
        clean_h3_po = mod.normalize_teacher_completion("h3_expand", raw_h3_prompt_opened)
        self.assertEqual(
            clean_h3_po,
            'Reasoning about framing.\n</think>{"expanded_caption":"Moody jazz hall","aspect_ratio":"16:9"}',
        )

        # 4. Malformed / truncated outputs fall back cleanly to fence-stripped text without crashing.
        malformed_desc = '```json\n{"description": "truncated'
        self.assertEqual(
            mod.normalize_teacher_completion("describer_json", malformed_desc),
            '{"description": "truncated',
        )
        malformed_h3 = "<think>\nok\n</think>\n```json\n{not valid json"
        self.assertEqual(
            mod.normalize_teacher_completion("h3_expand", malformed_h3),
            "<think>\nok\n</think>{not valid json",
        )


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

            # Default Qwen4 LoRA plan uses Apache-2.0 qwen4-heretic-bf16 + RadixArk@162f0a55c.
            q4_lora = mod.plan_workflow_request(
                {
                    "mode": "distill",
                    "target_family": "qwen4",
                }
            )
            self.assertFalse(q4_lora["from_scratch"])
            self.assertEqual(q4_lora["teacher"]["repository"], mod.DEFAULT_QWEN4_BF16_REPO)
            self.assertEqual(q4_lora["teacher"]["subfolder"], "bf16")
            self.assertEqual(q4_lora["base_draft"]["repository"], mod.DEFAULT_QWEN4_DRAFT_REPO)
            self.assertEqual(q4_lora["base_draft"]["revision"], mod.DEFAULT_QWEN4_DRAFT_REV)
            self.assertEqual(q4_lora["publish_repo"], "SceneWorks/qwen4-35b-a3b-dflash2-domain")

            # Fine-tuning from RadixArk's old unlicensed revision cb9d9b2187 is strictly refused.
            with self.assertRaises(mod.LicenseComplianceError):
                mod.plan_workflow_request(
                    {
                        "mode": "distill",
                        "target_family": "qwen4",
                        "from_scratch": False,
                        "teacher": f"hub:{mod.DEFAULT_QWEN4_TEACHER_REPO}@{'a' * 40}",
                        "init_from_draft": (
                            f"hub:RadixArk/Qwen4-35B-A3B-Dflash2@{mod.UNLICENSED_QWEN4_DRAFT_REV}"
                        ),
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

            def _fake_stage(snapshots: dict, hub: Path, *, native_home=None, gated_token) -> dict:
                self.assertIsNone(gated_token)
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
                "MODEL_PROOF_HF_TOKEN": "example-credential",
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
            {"weight_decay": -0.01},
            {"kl_weight": -0.01},
            {"kl_weight": 1.01},
            {"kl_temperature": 0.0},
            {"extract_batch_size": 0},
            {"teacher_top_k": -1},
            {"window_stride": 0},
            {"max_windows_per_sample": 0},
            {"min_publish_acc_delta": -0.1},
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

        # 5. Non-overfitting defaults are surfaced in plan_workflow_request.
        defaults = mod.plan_workflow_request("{}")
        self.assertEqual(defaults["max_prompts_per_domain"], 64)
        self.assertEqual(defaults["extract_batch_size"], 8)
        self.assertEqual(defaults["teacher_top_k"], 64)
        self.assertEqual(defaults["window_stride"], 3)
        self.assertEqual(defaults["max_windows_per_sample"], 64)
        self.assertEqual(defaults["lora_rank"], 16)
        self.assertAlmostEqual(defaults["lora_alpha"], 32.0)
        self.assertAlmostEqual(defaults["lora_dropout"], 0.05)
        self.assertEqual(defaults["epochs"], 3)
        self.assertAlmostEqual(defaults["learning_rate"], 6e-5)
        self.assertAlmostEqual(defaults["weight_decay"], 0.05)
        self.assertAlmostEqual(defaults["kl_weight"], 0.85)
        self.assertAlmostEqual(defaults["kl_temperature"], 1.0)
        self.assertAlmostEqual(defaults["min_publish_acc_delta"], 0.25)

    def test_stratified_split_warmup_cosine_and_best_val_metric_selection(self) -> None:
        samples = [
            {"id": f"d_{i}", "domain": "describer_json"} for i in range(64)
        ] + [
            {"id": f"h_{i}", "domain": "h3_expand"} for i in range(64)
        ]
        train, val = mod.stratified_train_val_split(samples)
        self.assertEqual(len(train), 112)
        self.assertEqual(len(val), 16)
        val_domains = [r["domain"] for r in val]
        self.assertEqual(val_domains.count("describer_json"), 8)
        self.assertEqual(val_domains.count("h3_expand"), 8)
        self.assertEqual({r["id"] for r in train} & {r["id"] for r in val}, set())

        # Warmup over first 10% then cosine decay to 0.1.
        self.assertAlmostEqual(mod.warmup_cosine_lr_multiplier(0, 100), 0.1, places=6)
        self.assertAlmostEqual(mod.warmup_cosine_lr_multiplier(9, 100), 1.0, places=6)
        self.assertAlmostEqual(mod.warmup_cosine_lr_multiplier(10, 100), 1.0, places=6)
        self.assertAlmostEqual(mod.warmup_cosine_lr_multiplier(55, 100), 0.55, places=6)
        self.assertAlmostEqual(mod.warmup_cosine_lr_multiplier(100, 100), 0.1, places=6)

        # Best-val comparison prefers higher accepted_prefix, breaking ties within 1e-4 by lower distill_loss.
        base = {"accepted_prefix": 2.50, "distill_loss": 1.80}
        self.assertTrue(mod.is_better_val_metrics({"accepted_prefix": 2.65, "distill_loss": 2.10}, base))
        self.assertFalse(mod.is_better_val_metrics({"accepted_prefix": 2.40, "distill_loss": 0.90}, base))
        self.assertTrue(mod.is_better_val_metrics({"accepted_prefix": 2.50005, "distill_loss": 1.60}, base))
        self.assertFalse(mod.is_better_val_metrics({"accepted_prefix": 2.50005, "distill_loss": 1.90}, base))

    def test_benchmark_before_publish_gate_and_vram_wait(self) -> None:
        # Unit check on evaluate_publish_gate.
        good_comps = [
            {
                "prompt_set": "describer_json",
                "precision": "q8",
                "aggregate": {"mean_accepted_delta": 0.42, "all_greedy_identical": True},
            },
            {
                "prompt_set": "h3_expand",
                "precision": "q8",
                "aggregate": {"mean_accepted_delta": 0.30, "all_greedy_identical": None},
            },
        ]
        self.assertEqual(mod.evaluate_publish_gate(good_comps, min_publish_acc_delta=0.25), (True, None))

        bad_comps = [
            good_comps[0],
            {
                "prompt_set": "h3_expand",
                "precision": "q8",
                "aggregate": {"mean_accepted_delta": -0.22, "all_greedy_identical": None},
            },
        ]
        ok, reason = mod.evaluate_publish_gate(bad_comps, min_publish_acc_delta=0.25)
        self.assertFalse(ok)
        self.assertIn("h3_expand:q8", reason or "")

        ok_none, reason_none = mod.evaluate_publish_gate(good_comps, min_publish_acc_delta=None)
        self.assertFalse(ok_none)
        self.assertIn("None", reason_none or "")

        # End-to-end run_workflow_job order & gate verification (both skip and pass cases).
        for case_name, delta, expect_rc, expect_publish in (
            ("below_threshold_skips_publish", 0.10, 1, False),
            ("above_threshold_publishes_after_bench", 0.45, 0, True),
        ):
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out_dir = root / "out"
                scratch_dir = root / "scratch"
                teacher_dir = root / "teacher"
                base_draft = root / "base_draft"
                teacher_dir.mkdir()
                base_draft.mkdir()
                (teacher_dir / "LICENSE").write_text(mod.apache2_license_text(), encoding="utf-8")
                (base_draft / "LICENSE").write_text(mod.apache2_license_text(), encoding="utf-8")
                custom_base_cfg = json.loads(json.dumps(mod.QWEN38_27B_DFLASH2_CONFIG))
                custom_base_cfg["dflash_config"]["target_layer_ids"] = [6, 20, 34, 48, 62]
                (base_draft / "config.json").write_text(
                    json.dumps(custom_base_cfg), encoding="utf-8"
                )

                mod.plan_workflow_request(
                    {
                        "mode": "distill",
                        "teacher": str(teacher_dir),
                        "init_from_draft": str(base_draft),
                        "publish": True,
                        "publish_repo": "SceneWorks/qwen3.8-27b-dflash2-domain",
                        "min_publish_acc_delta": 0.25,
                        "bench_precisions": ["q8"],
                        "bench_prompt_sets": ["describer_json"],
                        "window_stride": 3,
                        "max_windows_per_sample": 64,
                        "kl_weight": 0.85,
                        "kl_temperature": 1.0,
                        "extract_batch_size": 8,
                        "teacher_top_k": 64,
                    },
                    output_dir=out_dir,
                )

                call_order: list[str] = []
                extract_args: list[str] = []
                train_args: list[str] = []

                def _fake_run(cmd, **kwargs):
                    cmd_list = [str(c) for c in cmd]
                    if "extract" in cmd_list:
                        call_order.append("extract")
                        extract_args.extend(cmd_list)
                    elif "train" in cmd_list:
                        call_order.append("train")
                        train_args.extend(cmd_list)
                    elif "--no-run" in cmd_list:
                        call_order.append("bench-build")
                    elif "speculative_bench" in cmd_list:
                        call_order.append("bench-run")
                        Path(kwargs["env"]["SPECULATIVE_BENCH_OUTPUT"]).write_text("{}", encoding="utf-8")
                    elif "publish" in cmd_list:
                        call_order.append("publish")
                        report_idx = cmd_list.index("--report") + 1
                        Path(cmd_list[report_idx]).write_text(
                            json.dumps({"repository": "SceneWorks/qwen3.8-27b-dflash2-domain", "revision": "abc"}),
                            encoding="utf-8",
                        )
                    return SimpleNamespace(returncode=0)

                fake_lock = mock.Mock()
                fake_device = {"uuid": "GPU-00000000-0000-0000-0000-000000000000", "index": 0}
                # First VRAM check sees 40 GiB (< 64 GiB) -> waits once -> then sees 80 GiB.
                vram_readings = iter([40 * 1024, 80 * 1024, 80 * 1024])
                fake_comp = {
                    "rows": [],
                    "aggregate": {
                        "mean_accepted_delta": delta,
                        "geomean_decode_tok_s_ratio": 1.15,
                        "geomean_wall_ms_speedup": 1.15,
                        "all_greedy_identical": True,
                    },
                }

                with (
                    mock.patch.object(mod, "_locked_cuda_python", return_value="/fake/python"),
                    mock.patch.object(mod, "validate_exported_checkpoint", return_value={"valid": True}),
                    mock.patch.object(mod, "_query_card_free_vram_mib", side_effect=lambda _u: next(vram_readings)),
                    mock.patch.object(mod.time, "sleep") as sleep_mock,
                    mock.patch.object(mod.subprocess, "run", side_effect=_fake_run),
                    mock.patch.object(
                        camp, "claim_card", return_value=(fake_device, fake_lock, {"used_mib": 100})
                    ),
                    mock.patch.object(camp, "compare_draft_documents", return_value=fake_comp),
                    mock.patch.object(camp, "format_draft_comparison_markdown", return_value="# md\n"),
                ):
                    rc = mod.run_workflow_job(out_dir, scratch_dir)

                self.assertEqual(rc, expect_rc)
                fake_lock.close.assert_called_once()
                sleep_mock.assert_called_once()

                # Verify new CLI flags passed through to extract and train subprocesses.
                self.assertIn("--target-layer-ids", extract_args)
                self.assertEqual(
                    extract_args[extract_args.index("--target-layer-ids") + 1],
                    "6,20,34,48,62",
                )
                self.assertIn("--extract-batch-size", extract_args)
                self.assertIn("--teacher-top-k", extract_args)
                self.assertIn("--window-stride", train_args)
                self.assertIn("--max-windows-per-sample", train_args)
                self.assertIn("--kl-weight", train_args)
                self.assertIn("--kl-temperature", train_args)
                self.assertIn("--weight-decay", train_args)

                summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                if expect_publish:
                    self.assertEqual(
                        call_order,
                        ["extract", "train", "bench-build", "bench-run", "bench-run", "publish"],
                    )
                    self.assertIn("publish_report", summary)
                    self.assertNotIn("publish_skipped_reason", summary)
                else:
                    self.assertEqual(
                        call_order,
                        ["extract", "train", "bench-build", "bench-run", "bench-run"],
                    )
                    self.assertNotIn("publish_report", summary)
                    self.assertIn("publish_skipped_reason", summary)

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
            SimpleNamespace(
                idx=i,
                attn_hyper_connection=SimpleNamespace(layer_idx=i, kind="hc"),
            )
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
                (19, 20, "hc", "post_collapsed"),
                (23, 24, "hc", "post_collapsed"),
                (27, 28, "hc", "post_collapsed"),
                (31, 32, "hc", "post_collapsed"),
                (35, 36, "hc", "post_collapsed"),
            ],
        )

        # Missing attn_hyper_connection on Qwen4 fails loudly.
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

            # Greedy mismatch in target `off` digests across runs must fail (E1).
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

            # Shared BF16 seq=8 vs seq=1 tie-break where base_off == cand_off AND base_draft == cand_draft
            # preserves exact draft parity while transparently recording off_digest_matches_draft=False.
            base_p.write_text(
                json.dumps(_make_doc(3.46, 79.0, 2988.0, "f7d6b4251ee86642:222", off_digest="2e4c0f18547ecd05:188")),
                encoding="utf-8",
            )
            cand_p.write_text(
                json.dumps(_make_doc(3.65, 80.2, 2968.0, "f7d6b4251ee86642:222", off_digest="2e4c0f18547ecd05:188")),
                encoding="utf-8",
            )
            tie_rep = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
            self.assertTrue(tie_rep["aggregate"]["all_greedy_identical"])
            self.assertFalse(tie_rep["prompts"][0]["off_digest_matches_draft"])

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

        class _FakeGatedResidual(nn.Module):
            def __init__(self, hc_count: int = 4, hidden_size: int = 16) -> None:
                super().__init__()
                self.hc_count = hc_count
                self.hidden_size = hidden_size

            def forward(
                self, hyper_input: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                # Mirrors transformers Qwen4MoeTextGatedResidual: returns
                # (mixed_input [B, T, H], hyper_input [B, T, 4*H], injection_weights [B, T, 4]).
                mixed = hyper_input.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
                inj = torch.ones(hyper_input.shape[0], hyper_input.shape[1], self.hc_count)
                return mixed, hyper_input, inj

        class _FakeQwen4Layer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn_hyper_connection = _FakeGatedResidual()

            def forward(self, hyper_input: torch.Tensor) -> torch.Tensor:
                _mixed, hyper_out, _inj = self.attn_hyper_connection(hyper_input)
                return hyper_out

        layers = nn.ModuleList([_FakeQwen4Layer() for _ in range(4)])
        captured: dict[int, torch.Tensor] = {}
        handles = mod._register_teacher_tap_hooks(
            layers, target_family="qwen4", target_layer_ids=(0, 2), captured=captured
        )
        try:
            streams = torch.randn(1, 5, 4 * 16)
            expected = streams.unflatten(-1, (4, 16)).mean(dim=-2).to(torch.bfloat16)
            for layer in layers:
                streams = layer(streams)
        finally:
            for h in handles:
                h.remove()

        self.assertEqual(sorted(captured), [0, 2])
        for tid in (0, 2):
            self.assertEqual(tuple(captured[tid].shape), (1, 5, 16))
            self.assertEqual(captured[tid].dtype, torch.bfloat16)
            torch.testing.assert_close(captured[tid], expected)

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
            manifest_samples = []
            for s_idx in range(2):
                s_name = f"s{s_idx}"
                save_file(
                    {
                        "input_ids": torch.randint(0, 200, (seq_len,), dtype=torch.int64),
                        "taps": torch.randn(seq_len, cfg.tap_width, dtype=torch.bfloat16),
                    },
                    str(ds_dir / "samples" / f"{s_name}.safetensors"),
                    metadata={"format": "pt"},
                )
                manifest_samples.append(
                    {
                        "id": s_name,
                        "domain": "describer_json",
                        "file": f"samples/{s_name}.safetensors",
                        "prompt_len": 6,
                        "seq_len": seq_len,
                        "completion_len": seq_len - 6,
                    }
                )
            manifest = {
                "target_family": "qwen4",
                "target_layer_ids": [0, 2],
                "teacher_snapshot": "/weights/qwen4-heretic",
                "teacher_repo": mod.DEFAULT_QWEN4_TEACHER_REPO,
                "teacher_revision": q4_rev,
                "teacher_license": "Apache-2.0",
                "target_io": "target_io.safetensors",
                "samples": manifest_samples,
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

    def test_torch_soft_kl_alignment_zero_kl_and_synthetic_distill_decrease(self) -> None:
        import torch
        from safetensors.torch import save_file

        # 1. Explicit off-by-one alignment check:
        #    Anchor c predicts targets = seq_ids[c + 1 : c + B] (length B - 1).
        #    Teacher prefill logits predicting seq_ids[c + 1 + j] live at index c + j.
        vocab = 32
        block_size = 5  # B - 1 = 4 draft positions
        seq_len = 12
        anchor_c = 4
        # Build sequence where token t = t + 10.
        seq_ids = torch.arange(10, 10 + seq_len, dtype=torch.int64)
        # Teacher prefill logits at pos t place peak mass on seq_ids[t + 1] (next token!).
        teacher_full = torch.full((seq_len, vocab), -6.0, dtype=torch.float32)
        for pos in range(seq_len - 1):
            next_tok = int(seq_ids[pos + 1].item())
            teacher_full[pos, next_tok] = 4.0
            teacher_full[pos, (next_tok + 1) % vocab] = 1.0
        k_top = vocab  # Full vocab top-K => exact KL == 0 when draft == teacher.
        t_top_logits, t_top_ids = torch.topk(teacher_full, k=k_top, dim=-1)
        pos_w = torch.tensor(mod.position_loss_weights(block_size - 1, 0.85), dtype=torch.float32)

        # Draft logits matching teacher at exact aligned indices [c : c + B - 1] give KL == 0.
        aligned_teacher_slice = teacher_full[anchor_c : anchor_c + block_size - 1]
        kl_aligned = mod.compute_soft_kl_loss(
            aligned_teacher_slice.unsqueeze(0),
            t_top_ids[anchor_c : anchor_c + block_size - 1],
            t_top_logits[anchor_c : anchor_c + block_size - 1],
            pos_w,
            kl_temperature=1.0,
        )
        self.assertAlmostEqual(float(kl_aligned.item()), 0.0, places=5)

        # Shifted by +1 (wrong off-by-one slice [c + 1 : c + B]) yields strictly positive KL.
        kl_misaligned = mod.compute_soft_kl_loss(
            aligned_teacher_slice.unsqueeze(0),
            t_top_ids[anchor_c + 1 : anchor_c + block_size],
            t_top_logits[anchor_c + 1 : anchor_c + block_size],
            pos_w,
            kl_temperature=1.0,
        )
        self.assertGreater(float(kl_misaligned.item()), 2.0)

        # 2. Synthetic PyTorch soft-KL distillation run: loss decreases & per_domain_val populated.
        raw_cfg = _tiny_qwen35_config()
        cfg = mod.parse_dflash2_config(raw_cfg)
        tiny_spec = {
            "family": "qwen35",
            "hidden_size": 64,
            "num_layers": 4,
            "vocab_size": 256,
            "tokenizer_vocab": 250,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            (ds_dir / "samples").mkdir(parents=True)
            base_dir = root / "base_draft"
            out_dir = root / "exported"

            torch.manual_seed(17)
            cls = mod.build_torch_dflash2_classes()
            base_model = cls["DFlash2DraftModel"](cfg).to(torch.bfloat16)
            mod.export_dflash2_checkpoint(
                base_model, raw_cfg, base_dir, target_family="qwen35", target_spec=tiny_spec
            )

            embed_w = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
            lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
            save_file(
                {"embed_tokens.weight": embed_w, "lm_head.weight": lm_w},
                str(ds_dir / "target_io.safetensors"),
                metadata={"format": "pt"},
            )

            sample_records = []
            seq_len_ds = 20
            k_save = 16
            # Deterministic repeated pattern so small LoRA learns quickly across epochs.
            pattern_ids = torch.tensor([((i * 7 + 3) % 180) for i in range(seq_len_ds)], dtype=torch.int64)
            shared_taps = torch.randn(seq_len_ds, cfg.tap_width, dtype=torch.bfloat16)
            t_ids = torch.zeros((seq_len_ds, k_save), dtype=torch.int32)
            t_logits = torch.full((seq_len_ds, k_save), -2.0, dtype=torch.bfloat16)
            for pos in range(seq_len_ds - 1):
                nxt = int(pattern_ids[pos + 1].item())
                t_ids[pos, 0] = nxt
                t_logits[pos, 0] = 5.0
                for j in range(1, k_save):
                    t_ids[pos, j] = (nxt + j) % 200
                    t_logits[pos, j] = 1.0 - 0.1 * j

            for dom in ("describer_json", "h3_expand"):
                for i in range(2):
                    sid = f"{dom}_{i}"
                    save_file(
                        {
                            "input_ids": pattern_ids,
                            "taps": shared_taps,
                            "teacher_top_ids": t_ids,
                            "teacher_top_logits": t_logits,
                        },
                        str(ds_dir / "samples" / f"{sid}.safetensors"),
                        metadata={"format": "pt"},
                    )
                    sample_records.append(
                        {
                            "id": sid,
                            "domain": dom,
                            "file": f"samples/{sid}.safetensors",
                            "prompt_len": 4,
                            "seq_len": seq_len_ds,
                            "completion_len": seq_len_ds - 4,
                        }
                    )
            manifest = {
                "target_family": "qwen35",
                "target_layer_ids": [0, 2],
                "teacher_snapshot": "/weights/qwen38",
                "teacher_repo": mod.DEFAULT_QWEN38_TEACHER_REPO,
                "teacher_revision": mod.DEFAULT_QWEN38_TEACHER_REV,
                "teacher_license": "Apache-2.0",
                "target_io": "target_io.safetensors",
                "samples": sample_records,
            }
            (ds_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            res = mod.train_dflash2_distill(
                ds_dir,
                out_dir,
                target_family="qwen35",
                init_from_draft=base_dir,
                target_spec=tiny_spec,
                lora_rank=8,
                lora_alpha=16.0,
                lora_dropout=0.0,
                epochs=3,
                batch_size=1,
                grad_accum=1,
                learning_rate=5e-3,
                weight_decay=0.0,
                kl_weight=0.85,
                kl_temperature=1.0,
                window_stride=4,
                max_windows_per_sample=4,
                seed=7,
            )
            tr = res["training"]
            self.assertIn("describer_json", tr["per_domain_val"])
            self.assertIn("h3_expand", tr["per_domain_val"])
            self.assertGreater(tr["baseline_val"]["kl_loss"], 0.0)
            self.assertLess(tr["best_val"]["distill_loss"], tr["baseline_val"]["distill_loss"])
            self.assertGreaterEqual(tr["best_epoch"], 1)
            self.assertTrue(res["validation"]["valid"])

    def test_torch_best_val_checkpoint_restores_best_epoch_not_overfitted_final(self) -> None:
        import torch
        from safetensors.torch import load_file, save_file

        raw_cfg = _tiny_qwen35_config()
        cfg = mod.parse_dflash2_config(raw_cfg)
        tiny_spec = {
            "family": "qwen35",
            "hidden_size": 64,
            "num_layers": 4,
            "vocab_size": 256,
            "tokenizer_vocab": 250,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            (ds_dir / "samples").mkdir(parents=True)
            base_dir = root / "base_draft"
            out_dir = root / "exported"

            torch.manual_seed(23)
            cls = mod.build_torch_dflash2_classes()
            base_model = cls["DFlash2DraftModel"](cfg).to(torch.bfloat16)
            mod.export_dflash2_checkpoint(
                base_model, raw_cfg, base_dir, target_family="qwen35", target_spec=tiny_spec
            )
            base_weights = load_file(str(base_dir / "model.safetensors"))

            save_file(
                {
                    "embed_tokens.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                    "lm_head.weight": torch.randn(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16),
                },
                str(ds_dir / "target_io.safetensors"),
                metadata={"format": "pt"},
            )
            seq_len_ds = 18
            # Train sample has target token 5; val sample has conflicting target token 99 so
            # aggressive training on train degrades val -> epoch 0 (baseline) must be restored!
            save_file(
                {
                    "input_ids": torch.full((seq_len_ds,), 5, dtype=torch.int64),
                    "taps": torch.ones(seq_len_ds, cfg.tap_width, dtype=torch.bfloat16),
                },
                str(ds_dir / "samples" / "train0.safetensors"),
                metadata={"format": "pt"},
            )
            save_file(
                {
                    "input_ids": torch.full((seq_len_ds,), 99, dtype=torch.int64),
                    "taps": torch.ones(seq_len_ds, cfg.tap_width, dtype=torch.bfloat16),
                },
                str(ds_dir / "samples" / "val0.safetensors"),
                metadata={"format": "pt"},
            )
            manifest = {
                "target_family": "qwen35",
                "target_layer_ids": [0, 2],
                "teacher_snapshot": "/weights/qwen38",
                "teacher_license": "Apache-2.0",
                "target_io": "target_io.safetensors",
                "samples": [
                    {
                        "id": "train0",
                        "domain": "describer_json",
                        "file": "samples/train0.safetensors",
                        "prompt_len": 4,
                        "seq_len": seq_len_ds,
                        "completion_len": seq_len_ds - 4,
                    },
                    {
                        "id": "val0",
                        "domain": "describer_json",
                        "file": "samples/val0.safetensors",
                        "prompt_len": 4,
                        "seq_len": seq_len_ds,
                        "completion_len": seq_len_ds - 4,
                    },
                ],
            }
            (ds_dir / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            res = mod.train_dflash2_distill(
                ds_dir,
                out_dir,
                target_family="qwen35",
                init_from_draft=base_dir,
                target_spec=tiny_spec,
                lora_rank=8,
                lora_alpha=16.0,
                lora_dropout=0.0,
                epochs=2,
                batch_size=1,
                grad_accum=1,
                learning_rate=2e-2,
                weight_decay=0.0,
                kl_weight=0.0,
                window_stride=4,
                max_windows_per_sample=2,
                seed=23,
            )
            tr = res["training"]
            # Epoch 1 improved val (39.39 < 45.14), then Epoch 2 overfit train0 (val 56.55 > 39.39).
            # Best-val selection must restore Epoch 1 instead of exporting the overfitted final epoch!
            self.assertEqual(tr["best_epoch"], 1)
            self.assertGreater(tr["final_val"]["distill_loss"], tr["best_val"]["distill_loss"])
            self.assertEqual(tr["best_val"], tr["history"][0]["val"])

            # Verify exported BF16 weights differ from base (Epoch 1 applied) AND reproduce best_val
            # rather than the degraded final epoch when re-evaluated!
            exported_weights = load_file(str(out_dir / "model.safetensors"))
            max_diff = max(
                float((exported_weights[k].float() - base_weights[k].float()).abs().max().item())
                for k in base_weights
            )
            self.assertGreater(max_diff, 1e-4)

            eval_model = cls["DFlash2DraftModel"](cfg).to(torch.bfloat16)
            eval_model.load_strict_state_dict(exported_weights)
            eval_model.eval()
            target_io = load_file(str(ds_dir / "target_io.safetensors"))
            val_blob = load_file(str(ds_dir / "samples" / "val0.safetensors"))
            pos_w = torch.tensor(mod.position_loss_weights(cfg.block_size - 1, 0.85), dtype=torch.float32)
            with torch.no_grad():
                losses = []
                for c in mod._sample_block_windows(4, seq_len_ds, cfg.block_size, stride=4, max_windows_per_sample=2):
                    ctx_taps = val_blob["taps"][:c].unsqueeze(0)
                    blk_ids = torch.full((1, cfg.block_size), cfg.mask_token_id, dtype=torch.long)
                    blk_ids[0, 0] = int(val_blob["input_ids"][c].item())
                    blk_emb = torch.nn.functional.embedding(blk_ids, target_io["embed_tokens.weight"])
                    rows = eval_model.forward_block(
                        ctx_taps,
                        blk_emb,
                        ctx_positions=torch.arange(c),
                        blk_positions=torch.arange(c, c + cfg.block_size),
                    )
                    logits = eval_model.transform_logits(
                        torch.nn.functional.linear(rows, target_io["lm_head.weight"])
                    )
                    targets = val_blob["input_ids"][c + 1 : c + cfg.block_size]
                    ce = (torch.nn.functional.cross_entropy(logits.squeeze(0), targets, reduction="none") * pos_w).sum()
                    losses.append(float(ce.item()))
            exported_val_loss = sum(losses) / len(losses)
            # Exported checkpoint matches Epoch 1 best_val (within BF16 merge rounding) and is far
            # below the overfitted final epoch's val loss.
            self.assertAlmostEqual(exported_val_loss, tr["best_val"]["distill_loss"], delta=0.5)
            self.assertLess(exported_val_loss, tr["final_val"]["distill_loss"] - 5.0)

            # Second check: when every epoch degrades val (epoch 0 is strictly best), epoch-0
            # baseline weights are restored identically.
            out_dir_ep0 = root / "exported_ep0"
            with mock.patch.object(mod, "is_better_val_metrics", return_value=False):
                res_ep0 = mod.train_dflash2_distill(
                    ds_dir,
                    out_dir_ep0,
                    target_family="qwen35",
                    init_from_draft=base_dir,
                    target_spec=tiny_spec,
                    lora_rank=8,
                    lora_alpha=16.0,
                    lora_dropout=0.0,
                    epochs=2,
                    batch_size=1,
                    grad_accum=1,
                    learning_rate=2e-2,
                    weight_decay=0.0,
                    kl_weight=0.0,
                    window_stride=4,
                    max_windows_per_sample=2,
                    seed=23,
                )
            self.assertEqual(res_ep0["training"]["best_epoch"], 0)
            ep0_weights = load_file(str(out_dir_ep0 / "model.safetensors"))
            for key, base_t in base_weights.items():
                torch.testing.assert_close(ep0_weights[key], base_t, rtol=0, atol=0)

    def test_torch_batched_extract_normalizes_and_saves_teacher_top_k(self) -> None:
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file

        vocab_size = 64
        hidden_size = 8
        eos_id = 2
        pad_id = 0

        class _FakeTokenizer:
            def __init__(self) -> None:
                self.eos_token_id = eos_id
                self.pad_token_id = pad_id
                self.padding_side = "right"
                self.vocab_map = {
                    '```json\n{"description":"ok"}\n```': [10, 11, 12, 13],
                    '{"description":"ok"}': [14, 15],
                    '<think>r</think>\n```json\n{"aspect_ratio":"16:9","expanded_caption":"sky"}\n```': [20, 21, 22, 23],
                    '<think>r</think>{"expanded_caption":"sky","aspect_ratio":"16:9"}': [24, 25, 26],
                }
                self.rev_map = {tuple(v): k for k, v in self.vocab_map.items()}
                self.seen_batch_sizes: list[int] = []
                self.seen_padding_sides: list[str] = []

            def apply_chat_template(self, messages, **_kwargs) -> str:
                return f"PROMPT:{messages[-1]['content'][:16]}|"

            def __call__(self, text, return_tensors=None, padding=False, add_special_tokens=False):
                def _enc_one(s: str) -> list[int]:
                    prefix, _, rest = s.partition("|")
                    base_ids = [5 + (sum(ord(c) for c in prefix) % 4), 6, 7]
                    if rest and rest in self.vocab_map:
                        return base_ids + self.vocab_map[rest]
                    return base_ids

                if isinstance(text, list):
                    self.seen_batch_sizes.append(len(text))
                    self.seen_padding_sides.append(self.padding_side)
                    seqs = [_enc_one(t) for t in text]
                    max_l = max(len(s) for s in seqs)
                    padded = []
                    masks = []
                    for s in seqs:
                        pad_n = max_l - len(s)
                        padded.append([self.pad_token_id] * pad_n + s)
                        masks.append([0] * pad_n + [1] * len(s))
                    return {
                        "input_ids": torch.tensor(padded, dtype=torch.long),
                        "attention_mask": torch.tensor(masks, dtype=torch.long),
                    }
                ids = _enc_one(text)
                if return_tensors == "pt":
                    return {"input_ids": torch.tensor([ids], dtype=torch.long)}
                return {"input_ids": ids}

            def decode(self, ids, skip_special_tokens=False) -> str:
                return self.rev_map.get(tuple(ids), "")

        class _FakeLayer(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1

        class _FakeTeacher(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
                self.layers = nn.ModuleList([_FakeLayer() for _ in range(4)])
                self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
                self.generation_config = SimpleNamespace(eos_token_id=eos_id)

            def generate(self, input_ids, attention_mask=None, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=16, pad_token_id=None):
                bsz = input_ids.shape[0]
                comp = (
                    torch.tensor([[20, 21, 22, 23, eos_id]], dtype=torch.long).expand(bsz, -1)
                    if top_k == 20
                    else torch.tensor([[10, 11, 12, 13, eos_id]], dtype=torch.long).expand(bsz, -1)
                )
                return torch.cat([input_ids, comp], dim=1)

            def forward(self, input_ids, use_cache=False):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return SimpleNamespace(logits=self.lm_head(h))

        fake_tok = _FakeTokenizer()
        fake_teacher = _FakeTeacher().eval()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher_dir = root / "teacher"
            out_dir = root / "dataset"
            teacher_dir.mkdir()
            (teacher_dir / "LICENSE").write_text(mod.apache2_license_text(), encoding="utf-8")

            fake_transformers = SimpleNamespace(
                AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tok)
            )
            with (
                mock.patch.dict(sys.modules, {"transformers": fake_transformers}),
                mock.patch.object(mod, "_load_teacher_model", return_value=fake_teacher),
            ):
                manifest = mod.extract_teacher_dataset(
                    teacher_dir,
                    out_dir,
                    target_family="qwen35",
                    target_layer_ids=(0, 2),
                    domains=("describer_json", "h3_expand"),
                    max_prompts_per_domain=4,
                    max_new_tokens=16,
                    extract_batch_size=2,
                    teacher_top_k=12,
                    seed=42,
                )

            # Batched left-padded generate was used (2 describer greedy + 2 describer sampled + 2x2 h3).
            self.assertTrue(fake_tok.seen_batch_sizes)
            self.assertTrue(all(bs == 2 for bs in fake_tok.seen_batch_sizes))
            self.assertTrue(all(side == "left" for side in fake_tok.seen_padding_sides))
            self.assertEqual(fake_tok.padding_side, "right")
            self.assertEqual(len(manifest["samples"]), 8)
            self.assertEqual(manifest["teacher_top_k"], 12)

            for rec in manifest["samples"]:
                self.assertTrue(rec["normalized"])
                self.assertTrue(rec["has_teacher_top_k"])
                blob = load_file(str(out_dir / rec["file"]))
                seq_len = int(blob["input_ids"].shape[0])
                # Normalized completion + EOS preserved.
                self.assertEqual(int(blob["input_ids"][-1].item()), eos_id)
                self.assertEqual(tuple(blob["taps"].shape), (seq_len, 2 * hidden_size))
                self.assertEqual(tuple(blob["teacher_top_ids"].shape), (seq_len, 12))
                self.assertEqual(blob["teacher_top_ids"].dtype, torch.int32)
                self.assertEqual(tuple(blob["teacher_top_logits"].shape), (seq_len, 12))
                self.assertEqual(blob["teacher_top_logits"].dtype, torch.bfloat16)


class ReviewHardeningTests(unittest.TestCase):
    def test_qwen4_bench_only_without_base_draft_rejected_at_plan_time(self):
        with self.assertRaisesRegex(mod.DistillError, "bench-only"):
            mod.plan_workflow_request(
                {
                    "mode": "bench-only",
                    "target_family": "qwen4",
                    "from_scratch": True,
                    "teacher": "/tmp/qwen4-teacher",
                    "distilled_draft": "/tmp/qwen4-distilled",
                }
            )

    def test_resolve_teacher_tokenizer_dir_prefers_tokenizer_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(mod._resolve_teacher_tokenizer_dir(root), root)
            compat = root / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer.json").write_text("{}", encoding="utf-8")
            self.assertEqual(mod._resolve_teacher_tokenizer_dir(root), compat)

    def test_from_scratch_with_publish_rejected_at_plan_time(self):
        with self.assertRaisesRegex(mod.DistillError, "from_scratch"):
            mod.plan_workflow_request(
                {
                    "mode": "distill",
                    "from_scratch": True,
                    "publish": True,
                }
            )

    def test_build_speculative_bench_env_clears_inherited_sampling_and_constraint(self):
        base_env = {
            "SPECULATIVE_BENCH_SAMPLING": '{"temperature": 0.9}',
            "SPECULATIVE_BENCH_CONSTRAINT": "json",
        }
        env = mod._build_speculative_bench_env(
            base_env=base_env,
            teacher_path=Path("/tmp/teacher"),
            draft_dir=Path("/tmp/draft"),
            precision="q8",
            prompt_set="condense",
            max_new_tokens=128,
            repeats=1,
            output_path=Path("/tmp/out.json"),
        )
        self.assertNotIn("SPECULATIVE_BENCH_SAMPLING", env)
        self.assertNotIn("SPECULATIVE_BENCH_CONSTRAINT", env)

    def test_query_card_free_vram_mib_reuses_veda_cuda_guard_inventory(self):
        from scripts.release import veda_cuda_guard

        uuid = "GPU-11111111-2222-3333-4444-555555555555"
        with mock.patch.object(
            veda_cuda_guard,
            "inventory",
            return_value=([{"uuid": uuid, "free_mib": 79872}], []),
        ) as inv_mock:
            free_mib = mod._query_card_free_vram_mib(uuid)
        self.assertEqual(free_mib, 79872)
        inv_mock.assert_called_once_with(selected_uuid=uuid)

    def test_stratified_split_keeps_singleton_per_domain_disjoint_and_rejects_under_two(self):
        singleton_two = [
            {"id": "train_describer_000", "domain": "describer_json"},
            {"id": "train_h3_000", "domain": "h3_expand"},
        ]
        train, val = mod.stratified_train_val_split(singleton_two)
        train_ids = {s["id"] for s in train}
        val_ids = {s["id"] for s in val}
        self.assertTrue(train_ids and val_ids)
        self.assertTrue(train_ids.isdisjoint(val_ids))

        with self.assertRaisesRegex(mod.DistillError, "at least 2"):
            mod.stratified_train_val_split([{"id": "only_one", "domain": "describer_json"}])

    def test_empty_validation_windows_fails_closed(self):
        # A disjoint split where held-out completions are shorter than `block_size - 1`
        # (e.g. prompt_len=100, seq_len=103 for block_size=8) must fail closed before training.
        short_val = [{"id": "val_0", "domain": "describer_json", "prompt_len": 100, "seq_len": 103}]
        with self.assertRaisesRegex(mod.DistillError, "0 usable block windows"):
            mod.require_nonempty_validation_windows(
                short_val, block_size=8, stride=3, max_windows_per_sample=64
            )
        good_val = [{"id": "val_1", "domain": "describer_json", "prompt_len": 100, "seq_len": 120}]
        self.assertEqual(
            mod.require_nonempty_validation_windows(
                good_val, block_size=8, stride=3, max_windows_per_sample=64
            ),
            5,
        )

    def test_validate_request_cmd_uses_dev_host_root_t_scratch(self):
        cmd_path = (
            REPO / "scripts" / "ci" / "real-weights" / "candle-dflash2-distill" / "validate-request.cmd"
        )
        text = cmd_path.read_text(encoding="utf-8")
        self.assertNotIn("sceneworks-terminal", text.lower())
        self.assertIn("%DEV_HOST_ROOT%", text)
        self.assertIn(r"D:\dev-host", text)
        self.assertIn(r"\t\dflash2-distill-%GITHUB_RUN_ID%-%GITHUB_RUN_ATTEMPT%", text)

    def test_build_speculative_bench_env_strips_all_inherited_bench_vars_and_switches(self):
        base_env = {
            "CUDA_VISIBLE_DEVICES": "GPU-1111",
            "SPECULATIVE_BENCH_FORMAT": "q4",
            "SPECULATIVE_BENCH_THINKING": "off",
            "SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE": "q4",
            "SPECULATIVE_BENCH_SAMPLING": '{"temperature": 0.9}',
            "SPECULATIVE_BENCH_CONSTRAINT": "json",
            "CANDLE_LLM_CUDA_GRAPHS": "0",
            "MLX_LLM_PIPELINING": "0",
        }
        env = mod._build_speculative_bench_env(
            base_env=base_env,
            teacher_path=Path("/tmp/teacher"),
            draft_dir=Path("/tmp/draft"),
            precision="q8",
            prompt_set="condense",
            max_new_tokens=128,
            repeats=1,
            output_path=Path("/tmp/out.json"),
        )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-1111")
        for leaked in (
            "SPECULATIVE_BENCH_FORMAT",
            "SPECULATIVE_BENCH_THINKING",
            "SPECULATIVE_BENCH_DRAFT_LM_HEAD_QUANTIZE",
            "SPECULATIVE_BENCH_SAMPLING",
            "SPECULATIVE_BENCH_CONSTRAINT",
            "CANDLE_LLM_CUDA_GRAPHS",
            "MLX_LLM_PIPELINING",
        ):
            self.assertNotIn(leaked, env)

    def test_target_layer_ids_derived_from_base_draft_and_validated_on_train(self):
        custom_raw = json.loads(json.dumps(mod.QWEN38_27B_DFLASH2_CONFIG))
        custom_raw["dflash_config"]["target_layer_ids"] = [6, 20, 34, 48, 62]
        custom_cfg = mod.parse_dflash2_config(custom_raw)

        with tempfile.TemporaryDirectory() as tmp:
            draft_dir = Path(tmp) / "custom_draft"
            draft_dir.mkdir()
            (draft_dir / "config.json").write_text(json.dumps(custom_raw), encoding="utf-8")
            self.assertEqual(
                mod._resolve_extraction_target_layer_ids("qwen35", draft_dir),
                (6, 20, 34, 48, 62),
            )
            self.assertEqual(
                mod._resolve_extraction_target_layer_ids("qwen35", None),
                (5, 19, 33, 47, 61),
            )

        # Matching layer IDs pass.
        mod.validate_dataset_target_layer_ids(
            {"target_layer_ids": [6, 20, 34, 48, 62]}, custom_cfg
        )
        # Same tap count (5) but different layer IDs must fail closed.
        with self.assertRaisesRegex(mod.DistillError, "target_layer_ids"):
            mod.validate_dataset_target_layer_ids(
                {"target_layer_ids": [5, 19, 33, 47, 61]}, custom_cfg
            )
        # Same layer IDs in different order must fail closed.
        with self.assertRaisesRegex(mod.DistillError, "target_layer_ids"):
            mod.validate_dataset_target_layer_ids(
                {"target_layer_ids": [20, 6, 34, 48, 62]}, custom_cfg
            )
        # CLI parser helper accepts valid CSV and rejects invalid values.
        self.assertEqual(mod._parse_target_layer_ids_arg("6, 20, 34, 48, 62"), (6, 20, 34, 48, 62))
        for bad in ("", "6,-1", "6,abc"):
            with self.assertRaises(mod.DistillError):
                mod._parse_target_layer_ids_arg(bad)


if __name__ == "__main__":
    unittest.main()
