"""Unit tests for the Gemma 4 real-weight acceptance harness (`scripts/release/gemma4_acceptance.py`)."""

from __future__ import annotations

import array
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import gemma4_acceptance as acc  # noqa: E402
from scripts.release.qwen4_acceptance import (  # noqa: E402
    DEVICE_MARGIN_BYTES,
    GIB,
    MAC_SYSTEM_BYTES,
    RequestError,
    working_set_bytes,
)


def _env(request: dict[str, Any], hub_root: str = "/hub") -> dict[str, str]:
    return {
        acc.REQUEST_ENV: json.dumps(request),
        "MODEL_PROOF_HUB_ROOT": hub_root,
    }


def _describe_reply(
    token_ids: list[int] | None = None,
    *,
    proposer: str = "plain",
    decode_tok_s: float = 20.0,
    proposed: int = 0,
    accepted: int = 0,
    fallbacks: list[str] | None = None,
    prompt_tokens: int = 2100,
) -> dict[str, Any]:
    toks = token_ids if token_ids is not None else list(range(100, 164))
    return {
        "turn": 0,
        "round": 0,
        "prompt_tokens": prompt_tokens,
        "finish_reason": "stop",
        "text": "A red fox stands alertly on a mossy forest trail bathed in soft morning light.",
        "thinking": None,
        "tool_calls": [],
        "token_ids": toks,
        "sample": {
            "prefix_hit_tokens": 0,
            "generated_tokens": len(toks),
            "prefill_ms": 500.0,
            "decode_tok_s": decode_tok_s,
            "memory_before_bytes": 10 * GIB,
            "peak_memory_bytes": 12 * GIB,
        },
        "decode": {
            "path": "test",
            "proposer": proposer,
            "attention": "sdpa",
            "kv_cache": "contiguous",
            "prefill_forwards": 1,
            "target_forwards": len(toks),
            "proposed_tokens": proposed,
            "accepted_tokens": accepted,
            "speculative_demoted_at": None,
            "adaptive_speculative": None,
            "fallbacks": list(fallbacks or []),
        },
    }


def _base_record(
    conversations: list[dict[str, Any]],
    *,
    load_fallbacks: list[str] | None = None,
    proposers: list[str] | None = None,
    mlx: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "backend": "mlx" if mlx else "candle",
        "load_seconds": 12.5,
        "load": {"fallbacks": list(load_fallbacks or [])},
        "load_estimate": {
            "required_bytes": 24 * GIB,
            "without_mtp_head_bytes": 24 * GIB,
            "working_room_bytes": 4 * GIB,
        },
        "proposers": list(proposers or []),
        "device_bytes_before_load": 1 * GIB,
        "device_bytes_after_load": 10 * GIB,
        "device_bytes_load_peak": 11 * GIB,
        "conversations": conversations,
    }
    if mlx:
        reading = {
            "footprint_bytes": 12 * GIB,
            "mlx_active_bytes": 10 * GIB,
            "mlx_cache_bytes": 1 * GIB,
        }
        rec["memory_before_load"] = reading
        rec["memory_load"] = [
            {
                "part": "load",
                "footprint_peak_bytes": 12 * GIB,
                "mlx_active_peak_bytes": 10 * GIB,
                "mlx_cache_peak_bytes": 1 * GIB,
                "highest_sample": reading,
            }
        ]
        rec["memory_after_load"] = reading
        rec["memory_requests"] = [
            {
                "before": reading,
                "parts": [],
                "after": reading,
                "admission_told_bytes": 20 * GIB,
                "error": None,
            }
        ]
    return rec


def _write_f32(path: Path, values: list[float]) -> None:
    arr = array.array("f", values)
    path.write_bytes(arr.tobytes())


class PlanTests(unittest.TestCase):
    def test_defaults_select_official_31b_and_budget_560(self) -> None:
        doc, scenario = acc.plan(_env({}))
        self.assertEqual(doc["model"], acc.OFFICIAL_31B)
        self.assertEqual(doc["image_soft_token_budget"], 560)
        self.assertIn(acc.SNAPSHOT_ENV, doc["hub_snapshots"])
        ids = [c["id"] for c in scenario["conversations"]]
        self.assertEqual(ids, ["describe", "chat"])
        self.assertEqual(scenario["conversations"][0]["image_soft_token_budget"], 560)
        self.assertEqual(scenario["conversations"][0]["speculative"], "auto")

    def test_model_aliases_and_published_tier_subfolder(self) -> None:
        doc26, _ = acc.plan(_env({"model": "official-26b-a4b"}))
        self.assertEqual(doc26["model"], acc.OFFICIAL_26B)

        pin = f"hub:SceneWorks/gemma-4-31b-it-abliterated-v2-candle@{'a' * 40}/q4"
        doc_tier, _ = acc.plan(_env({"model": pin, "conversations": ["describe"]}))
        self.assertEqual(doc_tier["model"], pin)
        self.assertEqual(doc_tier["hub_snapshots"][acc.SNAPSHOT_ENV]["subfolder"], "q4")

    def test_budget_validation_accepts_all_supported_and_rejects_invalid(self) -> None:
        for budget in (70, 140, 280, 560, 1120):
            doc, scenario = acc.plan(_env({"image_soft_token_budget": budget, "conversations": ["describe"]}))
            self.assertEqual(doc["image_soft_token_budget"], budget)
            self.assertEqual(scenario["conversations"][0]["image_soft_token_budget"], budget)
        for bad in (0, 100, 561, "560", True):
            with self.assertRaises(RequestError):
                acc.plan(_env({"image_soft_token_budget": bad}))

    def test_dual_draft_staging_and_compare_mode_expansion(self) -> None:
        doc, scenario = acc.plan(
            _env(
                {
                    "model": "official-31b",
                    "draft": acc.ASSISTANT_31B,
                    "block_draft": acc.DFLASH2_31B,
                    "speculative": "compare",
                    "conversations": ["describe"],
                }
            )
        )
        self.assertTrue(doc["compare"])
        self.assertEqual(doc["compare_arms"], ["off", "draft_model", "block_draft", "auto"])
        self.assertEqual(
            set(doc["hub_snapshots"]),
            {acc.SNAPSHOT_ENV, acc.DRAFT_SNAPSHOT_ENV, acc.BLOCK_DRAFT_SNAPSHOT_ENV},
        )
        convs = scenario["conversations"]
        self.assertEqual(
            [c["id"] for c in convs],
            ["describe-off", "describe-draft_model", "describe-block_draft", "describe-auto"],
        )
        self.assertEqual(convs[0]["speculative"], "off")
        self.assertEqual(convs[1]["speculative"], {"proposer": "draft_model", "depth": "recommended"})
        self.assertEqual(convs[2]["speculative"], {"proposer": "block_draft", "depth": "recommended"})
        self.assertEqual(convs[3]["speculative"], "auto")

    def test_compare_mode_single_draft_and_no_draft_error(self) -> None:
        doc_a, scenario_a = acc.plan(
            _env({"draft": "assistant-26b-a4b", "speculative": "compare", "conversations": ["describe"]})
        )
        self.assertEqual(doc_a["compare_arms"], ["off", "draft_model", "auto"])
        self.assertEqual(len(scenario_a["conversations"]), 3)

        doc_b, scenario_b = acc.plan(
            _env({"block_draft": "dflash2-31b", "speculative": "compare", "conversations": ["describe"]})
        )
        self.assertEqual(doc_b["compare_arms"], ["off", "block_draft", "auto"])
        self.assertEqual(len(scenario_b["conversations"]), 3)

        with self.assertRaises(RequestError):
            acc.plan(_env({"speculative": "compare", "conversations": ["describe"]}))

    def test_at4_memory_anchors_validation(self) -> None:
        doc_cuda, _ = acc.plan(_env({"card_free_gib": [24, 32.5], "conversations": ["describe"]}))
        self.assertEqual(doc_cuda["card_free_gib"], [24, 32.5])

        doc_mac, _ = acc.plan(_env({"mac_memory_gib": 36, "conversations": ["describe"]}))
        self.assertEqual(doc_mac["mac_memory_gib"], [36])

        with self.assertRaises(RequestError):
            acc.plan(_env({"card_free_gib": 24, "mac_memory_gib": 36}))
        with self.assertRaises(RequestError):
            acc.plan(_env({"card_free_gib": 24, "reference_run": "12345"}))

    def test_reference_run_validation(self) -> None:
        doc, scenario = acc.plan(
            _env({"model": "official-26b-a4b", "conversations": ["describe"], "reference_run": "987654"})
        )
        self.assertEqual(doc["reference_run"], "987654")
        self.assertNotIn("speculative", scenario["conversations"][0])

        with self.assertRaises(RequestError):
            acc.plan(_env({"reference_run": "987654", "speculative": "off"}))
        with self.assertRaises(RequestError):
            acc.plan(
                _env(
                    {
                        "model": f"hub:SceneWorks/gemma-4-31b-it-abliterated-v2-candle@{'b' * 40}/q4",
                        "reference_run": "987654",
                    }
                )
            )


class MlxCapTests(unittest.TestCase):
    def test_default_mlx_cap_comes_from_shard_bytes_and_caps_at_110(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap = root / "target"
            draft = root / "draft"
            block = root / "block"
            for folder in (snap, draft, block):
                folder.mkdir()
            # 20 GiB sparse target + 2 GiB draft + 1 GiB block -> 23 GiB + 20 GiB margin = 43 GiB
            with (snap / "model.safetensors").open("wb") as f:
                f.truncate(20 * GIB)
            with (draft / "model.safetensors").open("wb") as f:
                f.truncate(2 * GIB)
            with (block / "model.safetensors").open("wb") as f:
                f.truncate(1 * GIB)
            self.assertEqual(acc.default_mlx_cap_gib(snap), 40)
            self.assertEqual(acc.default_mlx_cap_gib(snap, draft, block), 43)

            # 100 GiB sparse target -> clamped to 110 GiB (never unbounded!)
            with (snap / "model.safetensors").open("wb") as f:
                f.truncate(100 * GIB)
            self.assertEqual(acc.default_mlx_cap_gib(snap), 110)


class ReferenceComparisonTests(unittest.TestCase):
    def _build_reference_pair(
        self,
        tmp: Path,
        *,
        our_greedy: list[int],
        our_at_top: list[list[float]] | None = None,
        our_best_logit: list[float] | None = None,
        pixel_delta: float = 0.0,
        feature_delta: float = 0.0,
    ) -> tuple[dict[str, Any], dict[str, Any], Path]:
        ref_dir = tmp / "reference"
        trace_dir = tmp / "trace"
        ref_dir.mkdir()
        trace_dir.mkdir()

        # Prompt len 4 (image at [1, 3)), greedy len 4 -> total len 8.
        greedy = [10, 20, 30, 40]
        full_ids = [1, 2, 2, 3, *greedy]
        pos = list(range(len(full_ids)))
        top_ids = [[10, 11, 12, 13, 14] for _ in full_ids]
        # At generation positions (3..7), top_ids[3+s][0] == greedy[s]
        for s, tok in enumerate(greedy):
            top_ids[3 + s] = [tok, tok + 1, tok + 2, tok + 3, tok + 4]
        top = [[10.0, 9.8, 8.0, 7.0, 6.0] for _ in full_ids]
        eager = [[10.05, 9.85, 8.0, 7.0, 6.0] for _ in full_ids]
        cached = [[10.02, 9.82, 8.0, 7.0, 6.0] for _ in greedy]

        ref_doc = {
            "conversation": "describe",
            "ids": full_ids,
            "positions": [pos, pos, pos],
            "image": [1, 3],
            "greedy": greedy,
            "token_ids": greedy,
            "greedy_gaps": [0.2] * len(greedy),
            "top_ids": top_ids,
            "top": top,
            "eager": eager,
            "cached": cached,
            "bf16_feature_error": 0.002,
        }
        (ref_dir / "reference.json").write_text(json.dumps(ref_doc), encoding="utf-8")
        _write_f32(ref_dir / "pixels.f32", [0.25, 0.5, 0.75])
        _write_f32(ref_dir / "features.f32", [1.0, 2.0, 3.0, 4.0])

        seq_doc = {
            "ids": full_ids,
            "positions": [pos, pos, pos],
            "best": [row[0] for row in top_ids],
            "best_logit": our_best_logit if our_best_logit is not None else [10.0] * len(full_ids),
            "at_top": our_at_top if our_at_top is not None else top,
        }
        (trace_dir / "sequence.json").write_text(json.dumps(seq_doc), encoding="utf-8")
        _write_f32(trace_dir / "pixels.f32", [0.25 + pixel_delta, 0.5, 0.75])
        _write_f32(trace_dir / "features.f32", [1.0 + feature_delta, 2.0, 3.0, 4.0])

        record = _base_record(
            [{"id": "describe", "speculative": None, "replies": [_describe_reply(our_greedy + [99] * 60)], "error": None}]
        )
        run = {"returncode": 0, "weight_bytes": 10 * GIB, "shard_bytes": 10 * GIB}
        return record, run, ref_dir

    def test_at1_exact_match_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record, run, ref_dir = self._build_reference_pair(Path(tmp), our_greedy=[10, 20, 30, 40])
            result = acc.check(record, run, ref_dir)
            self.assertTrue(result["passed"], result["checks"])
            self.assertTrue(result["reference"]["same_tokens"])
            self.assertEqual(result["reference"]["matched_tokens"], 4)
            self.assertIsNone(result["reference"]["difference"])

    def test_at1_large_mismatch_fails_and_reports_step_and_logit_gap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Diverge at step 2: choose token 32 (gap 2.0 in transformers, vs noise 0.05 -> unexplained!)
            record, run, ref_dir = self._build_reference_pair(Path(tmp), our_greedy=[10, 20, 32, 40])
            result = acc.check(record, run, ref_dir)
            self.assertFalse(result["passed"])
            ref = result["reference"]
            self.assertFalse(ref["same_tokens"])
            self.assertEqual(ref["matched_tokens"], 2)
            diff = ref["difference"]
            self.assertEqual(diff["step"], 2)
            self.assertEqual(diff["position"], 5)
            self.assertEqual(diff["token"], 32)
            self.assertEqual(diff["transformers_token"], 30)
            self.assertAlmostEqual(diff["gap_in_transformers"], 2.0, places=4)

    def test_at1_pixel_mismatch_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record, run, ref_dir = self._build_reference_pair(
                Path(tmp), our_greedy=[10, 20, 30, 40], pixel_delta=0.01
            )
            result = acc.check(record, run, ref_dir)
            self.assertFalse(result["passed"])
            pixel_check = next(c for c in result["checks"] if c["check"] == "reference: the same pixels")
            self.assertFalse(pixel_check["passed"])


class StrictCheckAndCompareTests(unittest.TestCase):
    def test_strict_check_fails_on_unexpected_load_or_decode_fallbacks(self) -> None:
        run = {"returncode": 0, "weight_bytes": 10 * GIB, "shard_bytes": 10 * GIB}

        rec_load_fb = _base_record(
            [{"id": "describe", "speculative": "off", "replies": [_describe_reply()], "error": None}],
            load_fallbacks=["unexpected fallback during load"],
        )
        res_load = acc.check(rec_load_fb, run)
        self.assertFalse(res_load["passed"])
        self.assertTrue(any(not c["passed"] and "load: no unexpected fallbacks" in c["check"] for c in res_load["checks"]))

        rec_dec_fb = _base_record(
            [
                {
                    "id": "describe",
                    "speculative": "auto",
                    "replies": [_describe_reply(fallbacks=["unexpected decode downgrade"])],
                    "error": None,
                }
            ]
        )
        res_dec = acc.check(rec_dec_fb, run)
        self.assertFalse(res_dec["passed"])
        self.assertTrue(
            any(not c["passed"] and "no unexpected decode fallbacks" in c["check"] for c in res_dec["checks"])
        )

    def test_summarize_fails_on_missing_or_corrupt_record_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            acc.write_json(out / "plan.json", {"model": acc.OFFICIAL_31B})
            acc.write_json(out / "run.json", {"returncode": 0, "shard_bytes": 10 * GIB, "weight_bytes": 10 * GIB})

            # Missing record.json -> must FAIL
            self.assertFalse(acc.summarize(out))
            summary = acc.read_json(out / "summary.json")
            self.assertFalse(summary["passed"])

            # Corrupt record.json -> must FAIL
            (out / "record.json").write_text("{not valid json", encoding="utf-8")
            self.assertFalse(acc.summarize(out))
            summary = acc.read_json(out / "summary.json")
            self.assertFalse(summary["passed"])

    def test_tight_memory_refusal_is_reported_clearly_as_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            mem = 24 * GIB
            mac = {
                "memory_bytes": mem,
                "available_bytes": mem - MAC_SYSTEM_BYTES,
                "working_set_bytes": working_set_bytes(mem),
            }
            acc.write_json(out / "plan.json", {"model": acc.OFFICIAL_31B, "mac_memory_gib": [24]})
            acc.write_json(
                out / "run.json",
                {
                    "returncode": 1,
                    "shard_bytes": 20 * GIB,
                    "weight_bytes": 20 * GIB,
                    "mac": mac,
                    "guard": {"max_process_lifetime_max_bytes": 1 * GIB},
                },
            )
            (out / "run.log").write_text(
                "Error: loading this model requires an estimated 25.00 GiB, only 16.00 GiB available\n",
                encoding="utf-8",
            )
            self.assertFalse(acc.summarize(out))
            summary = acc.read_json(out / "summary.json")
            self.assertFalse(summary["passed"])
            self.assertFalse(summary["mac"]["loaded"])
            self.assertIn("load", summary["mac"]["refused"])
            self.assertIn("REFUSED", (out / "summary.md").read_text(encoding="utf-8"))

    def test_at3_compare_reports_exact_match_and_rounding_tie_without_failing(self) -> None:
        toks = list(range(200, 264))
        run = {"returncode": 0, "weight_bytes": 10 * GIB, "shard_bytes": 10 * GIB}
        rec_ok = _base_record(
            [
                {"id": "describe-off", "speculative": "off", "replies": [_describe_reply(toks, proposer="plain", decode_tok_s=20.0)], "error": None},
                {"id": "describe-draft_model", "speculative": {"proposer": "draft_model", "depth": "recommended"}, "replies": [_describe_reply(toks, proposer="draft_model", decode_tok_s=32.0, proposed=80, accepted=56)], "error": None},
                {"id": "describe-block_draft", "speculative": {"proposer": "block_draft", "depth": "recommended"}, "replies": [_describe_reply(toks, proposer="block_draft", decode_tok_s=45.0, proposed=90, accepted=60)], "error": None},
                {"id": "describe-auto", "speculative": "auto", "replies": [_describe_reply(toks, proposer="block_draft", decode_tok_s=44.0, proposed=90, accepted=60)], "error": None},
            ],
            proposers=["draft_model", "block_draft"],
        )
        res_ok = acc.check(rec_ok, run)
        self.assertTrue(res_ok["passed"], res_ok["checks"])
        self.assertEqual(len(res_ok["compare"]), 4)
        df_row = next(r for r in res_ok["compare"] if r["arm"] == "block_draft")
        self.assertAlmostEqual(df_row["speedup_vs_off"], 2.25)
        self.assertTrue(df_row["exact_token_match"])
        self.assertIsNone(df_row["first_difference_token"])

        # A BF16/quantized GEMV-vs-GEMM rounding tie in compare mode is reported informatively
        # (`exact_token_match=False`, `first_difference_token=5`, `no (tok 5)` in markdown)
        # without failing the overall AT3 run as long as the arm finishes cleanly, has no
        # unexpected fallbacks, generates >= 64 tokens, and names the fox.
        tie_toks = list(toks)
        tie_toks[5] = 999
        rec_tie = _base_record(
            [
                {"id": "describe-off", "speculative": "off", "replies": [_describe_reply(toks, proposer="plain")], "error": None},
                {"id": "describe-block_draft", "speculative": {"proposer": "block_draft", "depth": "recommended"}, "replies": [_describe_reply(tie_toks, proposer="block_draft", proposed=90, accepted=60)], "error": None},
            ],
            proposers=["block_draft"],
        )
        res_tie = acc.check(rec_tie, run)
        self.assertTrue(res_tie["passed"], res_tie["checks"])
        tie_row = next(r for r in res_tie["compare"] if r["arm"] == "block_draft")
        self.assertFalse(tie_row["exact_token_match"])
        self.assertEqual(tie_row["first_difference_token"], 5)
        md = acc.markdown(
            {
                "model": acc.OFFICIAL_31B,
                "load_seconds": 12.5,
                "storage": None,
                "load": rec_tie["load"],
                "load_estimate": rec_tie["load_estimate"],
                **res_tie,
            }
        )
        self.assertIn("| no (tok 5) |", md)

        # A compare arm with an unexpected fallback or missing fox still fails overall.
        bad_reply = _describe_reply(tie_toks, proposer="block_draft", fallbacks=["unexpected downgrade"])
        rec_fail = _base_record(
            [
                {"id": "describe-off", "speculative": "off", "replies": [_describe_reply(toks, proposer="plain")], "error": None},
                {"id": "describe-block_draft", "speculative": {"proposer": "block_draft", "depth": "recommended"}, "replies": [bad_reply], "error": None},
            ],
            proposers=["block_draft"],
        )
        res_fail = acc.check(rec_fail, run)
        self.assertFalse(res_fail["passed"])

    def test_tight_memory_load_fallbacks_tolerated_only_under_card_or_mac_runs(self) -> None:
        verbatim_fallbacks = [
            "prefix_cache: disabled because load admission left no headroom beside the model; running without prefix cache",
            "draft model: its load needs an estimated 4294967296 bytes beside the target's 32212254720 bytes",
        ]
        # Normal run: MUST reject both fallbacks.
        normal_run = {"returncode": 0, "weight_bytes": 10 * GIB, "shard_bytes": 10 * GIB}
        for fb in verbatim_fallbacks:
            rec = _base_record(
                [{"id": "describe", "speculative": "off", "replies": [_describe_reply()], "error": None}],
                load_fallbacks=[fb],
            )
            res = acc.check(rec, normal_run)
            self.assertFalse(res["passed"], f"normal run should reject {fb!r}")
            fb_check = next(c for c in res["checks"] if c["check"] == "load: no unexpected fallbacks")
            self.assertFalse(fb_check["passed"])

        # Tight Mac anchor run: MUST tolerate both verbatim core_llm admission fallbacks.
        mem = 32 * GIB
        mac_run = {
            "returncode": 0,
            "weight_bytes": 10 * GIB,
            "shard_bytes": 10 * GIB,
            "mac": {
                "memory_bytes": mem,
                "available_bytes": mem - MAC_SYSTEM_BYTES,
                "working_set_bytes": working_set_bytes(mem),
            },
            "guard": {"max_process_lifetime_max_bytes": 14 * GIB},
        }
        rec_mac = _base_record(
            [{"id": "describe", "speculative": "off", "replies": [_describe_reply()], "error": None}],
            load_fallbacks=verbatim_fallbacks,
            mlx=True,
        )
        res_mac = acc.check(rec_mac, mac_run)
        self.assertTrue(res_mac["passed"], res_mac["checks"])

        # Tight CUDA card anchor run: MUST also tolerate both verbatim admission fallbacks.
        asked = 24 * GIB
        card_run = {
            "returncode": 0,
            "weight_bytes": 10 * GIB,
            "shard_bytes": 10 * GIB,
            "card": {
                "asked_bytes": asked,
                "free_before_bytes": 90 * GIB,
                "told_bytes": asked - 512 * 1024**2,
                "right_before": {"free_bytes": asked, "held_bytes": 60 * GIB, "lowest_held_on_card_bytes": 60 * GIB},
                "during": {"lowest_free_bytes": 4 * GIB, "lowest_held_on_card_bytes": 60 * GIB},
                "right_after": {"free_bytes": asked, "held_bytes": 60 * GIB, "lowest_held_on_card_bytes": 60 * GIB},
            },
            "windows_memory": {"dedicated_peak_bytes": 12 * GIB, "shared_peak_bytes": 128 * 1024**2},
        }
        rec_card = _base_record(
            [{"id": "describe", "speculative": "off", "replies": [_describe_reply()], "error": None}],
            load_fallbacks=verbatim_fallbacks,
        )
        res_card = acc.check(rec_card, card_run)
        self.assertTrue(res_card["passed"], res_card["checks"])

    def test_cuda_required_bytes_and_run_include_draft_and_block_draft_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap, draft, block, out = root / "target", root / "draft", root / "block", root / "out"
            for folder in (snap, draft, block, out):
                folder.mkdir()
            with (snap / "model.safetensors").open("wb") as f:
                f.truncate(60 * GIB)
            with (draft / "model.safetensors").open("wb") as f:
                f.truncate(4 * GIB)
            with (block / "model.safetensors").open("wb") as f:
                f.truncate(2 * GIB)
            estimate = {"device_required_bytes": 64 * GIB}
            expected_req = 64 * GIB + 4 * GIB + 2 * GIB + DEVICE_MARGIN_BYTES
            self.assertEqual(acc.cuda_required_bytes(estimate, draft, block), expected_req)
            self.assertEqual(acc.cuda_required_bytes(estimate, None, None), 64 * GIB + DEVICE_MARGIN_BYTES)

            # Verify acc.run() passes expected_req directly into run_on_card().
            acc.write_json(
                out / "plan.json",
                {"model": acc.OFFICIAL_31B, "snapshot": str(snap), "draft": str(draft), "block_draft": str(block)},
            )
            acc.write_json(out / "scenario.json", {"conversations": []})
            captured: dict[str, Any] = {}

            def fake_run_on_card(name, command, output, required_bytes, *args, **kwargs):
                captured["required_bytes"] = required_bytes
                return {"returncode": 0}

            fake_proc = mock.MagicMock(stdout=json.dumps(estimate))
            with (
                mock.patch.object(acc.subprocess, "run", return_value=fake_proc),
                mock.patch.object(acc.local_snapshot, "storage", return_value={}),
                mock.patch.object(acc, "run_on_card", side_effect=fake_run_on_card),
                mock.patch.object(acc, "finish", return_value=True),
            ):
                self.assertTrue(acc.run(out, snap, root / "run_conversations", 60, 90))
            self.assertEqual(captured["required_bytes"], expected_req)


if __name__ == "__main__":
    unittest.main()
