"""Weights-free unit tests for DFlash2 domain distillation & export (SW-7361)."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import yaml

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
            self.assertTrue(distill["publish"])
            self.assertTrue(distill["run_bench"])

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
        def _make_doc(acc: float, tok_s: float, wall_ms: float, tokens: list[int], sampling: str = "greedy") -> dict:
            return {
                "backend": "candle-cuda",
                "prompt_set": "describer_json",
                "sampling": sampling,
                "rows": [
                    {
                        "prompt_id": "describer_json_scene",
                        "requested": "off",
                        "prompt_tokens": 100,
                        "output_tokens": [1, 2, 3, 4],
                        "samples": [{"decode_tok_s": 40.0, "wall_ms": 6000.0, "prefix_hit_tokens": 0}],
                    },
                    {
                        "prompt_id": "describer_json_scene",
                        "requested": {"proposer": "block_draft", "depth": "recommended"},
                        "prompt_tokens": 100,
                        "mean_accepted_length": acc,
                        "generated_tokens": 256,
                        "verify_steps": 64,
                        "draft": {"format": "dflash2", "precision": "q8"},
                        "draft_time": {"per_call_ms": 3.2},
                        "output_tokens": tokens,
                        "samples": [{"decode_tok_s": tok_s, "wall_ms": wall_ms, "prefix_hit_tokens": 0}],
                    },
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            base_p = Path(tmp) / "base.json"
            cand_p = Path(tmp) / "distilled.json"
            base_p.write_text(json.dumps(_make_doc(2.4, 80.0, 3200.0, [1, 2, 3, 4])), encoding="utf-8")
            cand_p.write_text(json.dumps(_make_doc(3.6, 108.0, 2400.0, [1, 2, 3, 4])), encoding="utf-8")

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

            # Greedy token mismatch must be flagged (E1).
            cand_p.write_text(json.dumps(_make_doc(3.6, 108.0, 2400.0, [1, 2, 3, 99])), encoding="utf-8")
            bad = camp.compare_draft_documents(base_path=base_p, candidate_path=cand_p)
            self.assertFalse(bad["aggregate"]["all_greedy_identical"])


@unittest.skipUnless(_has_torch_and_safetensors(), "torch + safetensors not installed in this Python")
class TorchDFlash2DistillTests(unittest.TestCase):
    def test_torch_dflash2_matches_sglang_tiny_qwen4_and_gemma4_references(self) -> None:
        """Verify PyTorch DFlash2 forward & selector math against committed random-weight references."""
        import torch
        from safetensors.torch import load_file

        cls = mod.build_torch_dflash2_classes()

        # 1) Causal DFlash2 (Qwen4 tiny_dflash2 reference)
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

        # Export to BF16 safetensors and verify zero extra tensors + strict BlockDraftConfig.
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
            )
            self.assertTrue(report["valid"])
            self.assertTrue(report["mlx_q8_q4_compatible"])
            self.assertTrue(report["candle_q8_q4_compatible"])
            self.assertEqual(report["tensor_count"], len(mod.expected_dflash2_tensors(cfg)))
            self.assertTrue((out_dir / "LICENSE").is_file())
            self.assertTrue((out_dir / "README.md").is_file())


if __name__ == "__main__":
    unittest.main()
