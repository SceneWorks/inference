"""Metadata, routing and refusal checks only. No Torch or model execution."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_q8_diagnostic as d


class CandleDiagnostic(unittest.TestCase):
    source = "a" * 40

    def setUp(self):
        self.req = d.request(self.source, "glimmer-q8-diagnostic-gpu1-v1")

    def test_exact_two_cuda_plans_seal_the_model_factors_and_diagnostic(self):
        with (patch.object(d.quant, "repository_identity", return_value={"revision": self.source}),
              patch.object(d.bf16, "verify_ancestry") as dense,
              patch.object(d.adapter.replay, "checked_files") as adapted):
            plans = [d.plan(d.request(self.source, policy), self.source) for policy in d.POLICIES]
        self.assertEqual(len(set(p["policy"]["cudaDeviceUuid"] for p in plans)), 2)
        self.assertEqual(dense.call_count, 2)
        self.assertEqual(adapted.call_count, 2)
        for doc in plans:
            self.assertIs(doc["diagnostic_only"], True)
            self.assertEqual(doc["model"]["live_tensor_bytes"], 46_594_820_096)
            self.assertEqual(doc["request"]["mode"], "w8a16-bf16kv")
            self.assertEqual(doc["adapter"]["adapter_digest"], self.req["adapter_digest"])
            self.assertEqual(len(doc["adapter"]["targets"]), 8)
            self.assertTrue({d.CHILD, d.WORKFLOW, d.adapter.CALLER, d.adapter.CHILD,
                             d.quant.SCRIPT, "scripts/ci/glimmer_q8_diagnostic.py"} <= doc["reference_files"].keys())
        headers = d.adapter.fmt.quant.expected_headers("candle_q8")
        self.assertEqual(d.PACKED, sorted(n.removesuffix(".weight") for n, (dtype, _) in headers.items() if dtype == "U8"))
        self.assertEqual(len(d.PACKED), 104)
        self.assertEqual(d.adapter.caller_route((d.ROOT / d.adapter.CALLER).read_text(encoding="utf-8"))["call"][0].strip(),
                         d.adapter.SELECTION + ":")

    def test_no_ordinary_acceptance_and_no_alternate_inputs(self):
        for controller in (d.quant, d.adapter):
            with self.assertRaises(ValueError):
                controller.exact_request(self.req, self.source)
        for changes in (dict(mode="native-bf16kv"), dict(build="mlx_q8"), dict(policy="glimmer-quantized-gpu1-v1"),
                        dict(extra=True), dict(download_missing=1), dict(source_sha="f"*40), dict(adapter_digest="0"*64),
                        dict(bf16_reference=d.ADAPTED), dict(adapted_bf16_reference=d.BF16)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                d.plan(self.req | changes, self.source)

    def test_only_the_manual_caller_can_select_the_diagnostic(self):
        text = (d.ROOT / d.adapter.CALLER).read_text(encoding="utf-8")
        call = d.quant.mapping_block(text, "  " + d.NAME + ":")
        self.assertIn(f"    if: github.event_name == 'workflow_dispatch' && inputs.profile == '{d.NAME}'", call)
        self.assertIn(f"    uses: ./{d.WORKFLOW}", call)
        self.assertIn("      request: ${{ inputs.glimmer_qualification_request }}", call)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "event.json"
            env = dict(GITHUB_EVENT_PATH=str(path), GITHUB_REPOSITORY="SceneWorks/inference", GITHUB_SHA=self.source,
                       GITHUB_REF="refs/heads/story", GITHUB_WORKFLOW_SHA=self.source, GITHUB_ACTIONS="true",
                       GITHUB_EVENT_NAME="workflow_dispatch",
                       GITHUB_WORKFLOW_REF=f"SceneWorks/inference/{d.adapter.CALLER}@refs/heads/story")
            inputs = {"profile": d.NAME, d.adapter.FIELD: json.dumps(self.req)}
            path.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
            d.require_caller(env, self.req, self.source)
            with self.assertRaises(ValueError):
                d.require_caller(env | {"GITHUB_EVENT_NAME": "push"}, self.req, self.source)
            path.write_text(json.dumps({"inputs": inputs | {"profile": d.adapter.SELECTION}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                d.require_caller(env, self.req, self.source)

    def test_complete_inventory_and_nonqualifying_replay(self):
        names = d.inventory()
        self.assertEqual(len(names), 209)
        self.assertIn("base/video.projection.primary.f32le", names)
        self.assertIn("adapted/image.projection.shadow.f32le", names)
        self.assertNotIn("receipt.json", names)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "inventory"):
                d.report(root, {}, 1, 1, {}, None, None)
            observed = dict(supervision={}, accepted=True)
            (root / "diagnostic.json").write_text(json.dumps(observed), encoding="utf-8")
            with (patch.object(d, "plan"), patch.object(d, "report", return_value=observed | {"accepted": False}),
                  self.assertRaisesRegex(ValueError, "raw replay")):
                d.verify_directory(root, self.req, self.source, 1, 1, None, None)

    def test_original_frozen_decisions_are_retained_even_on_failure(self):
        rows = d.raw.cases()
        for case in rows:
            for key in d.raw.matrix_shapes(case):
                case[key] = dict(adapted_bf16_fidelity=dict(max_relative_rmse=0.01))
            case["logits"].update(bf16_fidelity=dict(max_case_mean_nll_increase_nats=0.1),
                                  unadapted_delta=dict(max_relative_abs=0.002))
        result = d.decisions(self.req, rows, rows)
        self.assertTrue(result["base"]["passed"])
        self.assertTrue(result["adapted"]["adapted_bf16_fidelity"]["passed"])
        rows[1]["logits"]["bf16_fidelity"]["max_case_mean_nll_increase_nats"] = 0.110742
        rows[2]["tap49"]["adapted_bf16_fidelity"]["max_relative_rmse"] = 0.14
        result = d.decisions(self.req, rows, rows)
        self.assertFalse(result["base"]["passed"])
        failure = result["adapted"]["adapted_bf16_fidelity"]
        self.assertFalse(failure["passed"])
        self.assertEqual(failure["failures"]["max_relative_rmse"], dict(limit=0.1, observed={"long.tap49": 0.14}))
        for case in rows:
            case["logits"]["unadapted_delta"]["max_relative_abs"] = 0
        with self.assertRaisesRegex(ValueError, "no actual adapted"):
            d.decisions(self.req, rows, rows)
