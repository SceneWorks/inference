"""Only static geometry, artifact metadata, and refusal checks. No CUDA or model execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import struct
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_nvfp4_schedule as schedule
from scripts.ci import glimmer_q8_diagnostic as route
from scripts.ci import glimmer_schedule_diagnostic as d


class StaticSchedule(unittest.TestCase):
    source = "a" * 40
    policy = next(iter(route.POLICIES))

    def test_exact_input_and_physical_retention(self):
        bf16 = d.request(self.source, self.policy, "bf16")
        q8 = d.request(self.source, self.policy, "candle_q8")
        short, window, tool = q8["cases"]
        self.assertEqual(bf16["cases"], [tool])
        self.assertEqual(short["chunks"], [156] + [1]*5)
        self.assertEqual(tool["chunks"], [256, 256, 212] + [1]*5)
        self.assertEqual(window["chunks"], [256]*9 + [57] + [1]*6)
        self.assertEqual(window["local_first"], [0]*8 + [1, 58, 59, 60, 61, 62, 63, 64])
        self.assertEqual(window["head_rows"], [1]*7)
        self.assertEqual(schedule.static_first(2367, None), 0)
        with self.assertRaises(ValueError):
            d.geometry(d.cases("bf16")[0] | {"forced_ids": []})

    def test_explicit_attention_switch_restores_scope(self):
        attention = object()
        module = SimpleNamespace(torch=object(), F=SimpleNamespace(linear=object()), rms=object(), causal_attention=attention)
        for enabled in (False, True):
            with patch.object(schedule, "causal_prefixes") as calls:
                with schedule.chunked_reference(module, [156] + [1]*5, 6, static_attention=enabled):
                    module.causal_attention("q", "k", "v", "positions", 2048)
                calls.assert_called_once_with(module.torch, "q", "k", "v", "positions", 2048, [156] + [1]*5,
                                              static_attention=enabled)
            self.assertIs(module.causal_attention, attention)

    def test_two_explicit_anchors_and_guards(self):
        with (patch.object(route.quant, "repository_identity", return_value={"revision": self.source}),
              patch.object(route.bf16, "verify_ancestry") as base,
              patch.object(route.adapter, "verify_ancestor") as native,
              patch.object(route.adapter.replay, "checked_files") as adapted,
              patch.object(route.adapter.history, "verify_ancestry") as packed):
            for build in d.NATIVE:
                docs = [route.plan(d.request(self.source, policy, build), self.source) for policy in route.POLICIES]
                self.assertEqual(len({doc["policy"]["cudaDeviceUuid"] for doc in docs}), 2)
                for doc in docs:
                    self.assertIs(doc["diagnostic_only"], True)
                    self.assertEqual(doc["request"]["bf16_reference"], route.BF16)
                    self.assertTrue({"scripts/ci/glimmer_schedule_diagnostic.py", "scripts/ci/glimmer_nvfp4_schedule.py",
                                     "scripts/ci/glimmer_quant_native.py", route.CHILD, route.WORKFLOW, route.adapter.CALLER,
                                     route.adapter.CHILD, route.quant.SCRIPT} <= doc["reference_files"].keys())
                    if build == "bf16":
                        self.assertEqual(doc["request"]["adapted_bf16_reference"], route.ADAPTED)
                        self.assertEqual(len(doc["adapter"]["targets"]), 8)
                    else:
                        self.assertEqual(doc["request"]["quant_reference"], d.Q8)
                        self.assertIsNone(doc["adapter"])
                        self.assertEqual(doc["model"]["revision"], "0237c16133b18089684244e36e506f8c9d8c8c7d")
            self.assertEqual([m.call_count for m in (base, native, adapted, packed)], [4, 4, 2, 2])

    def test_closed_shape_and_nonqualifying_only(self):
        for build in d.NATIVE:
            req = d.request(self.source, self.policy, build)
            for wrong in ({"diagnostic": "other"}, {"mode": "w8a8-bf16kv"}, {"cases": []}, {"accepted": True},
                          {"bf16_reference": d.Q8}, {"adapter_digest": "0"*64}, {"quant_reference": route.ADAPTED},
                          {"source_sha": "c"*40}, {"build": "int4"}, {"policy": "other"}, {"download_missing": 1}):
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    route.plan(req | wrong, self.source)
            for controller in (route.adapter, route.quant):
                with self.assertRaises(ValueError):
                    controller.exact_request(req, self.source)
            self.assertEqual(len(d.inventory(build)), 1 + len(req["cases"])*24)
            self.assertNotIn("receipt.json", d.inventory(build))
            with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "inventory"):
                route.report(Path(directory), {"request": req}, 1, 1, {}, None, None)

    def test_rows_are_compared_in_order_and_nonfinite_refused(self):
        with TemporaryDirectory() as directory:
            a, b = Path(directory)/"a", Path(directory)/"b"
            a.write_bytes(struct.pack("<4f", 1, 2, 3, 4))
            b.write_bytes(struct.pack("<4f", 1, 2, 3, 7))
            first, last = d.compare(a, b, [2, 2])
            self.assertEqual(first["changed"], 0)
            self.assertEqual((last["channel"], last["left"], last["right"], last["max_abs"]), (1, 4, 7, 3))
            with self.assertRaisesRegex(ValueError, "shape"):
                d.compare(a, b, [2, 1])
            b.write_bytes(struct.pack("<4f", 1, 2, 3, float("nan")))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                d.compare(a, b, [2, 2])

    def test_full_primary_and_shadow_must_match_before_offline_replay(self):
        req = d.request(self.source, self.policy, "bf16")
        doc = {"request": req}
        with (TemporaryDirectory() as directory, patch.object(d, "verify_device"), patch.object(route, "anchors"),
              patch.object(d.raw, "matrix_shapes", return_value={"tap1": [1, 2]})):
            root, anchor = Path(directory)/"raw", Path(directory)/"anchor"
            root.mkdir()
            anchor.mkdir()
            (root/"execution.json").write_bytes(b"{}")
            for tag in d.TAGS:
                name = f"tool.tap1.{tag}.f32le"
                (anchor/name).write_bytes(struct.pack("<2f", 1, 2))
                (root/("full."+name)).write_bytes((anchor/name).read_bytes())
                (root/("matched."+name)).write_bytes(struct.pack("<2f", 1, 3))
            report = d.report(root, doc, 1, 1, {}, None, anchor)
            self.assertIs(report["accepted"], False)
            self.assertEqual(report["matrices"]["tool.tap1"]["primary"]["rows"][0]["changed"], 1)
            for tag in d.TAGS:
                path = anchor/f"tool.tap1.{tag}.f32le"
                original = path.read_bytes()
                path.write_bytes(struct.pack("<2f", 1, 3))
                with self.assertRaisesRegex(ValueError, "full teacher"):
                    d.report(root, doc, 1, 1, {}, None, anchor)
                path.write_bytes(original)
            with patch.object(route, "verify_directory") as replay, self.assertRaisesRegex(ValueError, "wrong unaccepted"):
                (root/"native.json").write_bytes(b"{}")
                d.compare_native(root, root, req, 1, 1, None, anchor)
            replay.assert_called_once()

    def test_missing_pass_wrong_device_and_failed_guard_rejected(self):
        from scripts.ci import glimmer_quant_native as native

        policy = route.quant.policy_for(route.adapter.POLICY_IDS[route.POLICIES[self.policy]])
        req = d.request(self.source, self.policy, "bf16")
        _, model, adapter = route.adapter.closure(req)
        doc = dict(policy=policy, request=req, model=model, adapter=adapter)
        passes = [["full", "tool", "primary"], ["full", "tool", "shadow"],
                  ["matched", "tool", "primary"], ["matched", "tool", "shadow"]]
        loaded = model["live_tensor_bytes"] + adapter["live_tensor_bytes"]
        metadata = dict(uuid=policy["cudaDeviceUuid"], ordinal=0, visible=1, name="fixture", torch="2.11.0+cu130",
                        cuda="13.0", tf32=False, deterministic=True, reduced_bf16=False, mode="native-bf16kv",
                        tensor_count=model["tensor_count"], live_tensor_bytes=model["live_tensor_bytes"],
                        adapter_tensor_count=adapter["tensor_count"], adapter_live_tensor_bytes=adapter["live_tensor_bytes"],
                        passes=passes, operator_witnesses=sorted(adapter["targets"]), producer=None, total_bytes=96*1024**3,
                        loaded_bytes=loaded, peak_allocated_bytes=loaded, peak_reserved_bytes=loaded)
        with patch.object(native, "verify_supervision") as guard:
            d.verify_device(doc, {}, metadata)
            guard.assert_called_once_with(doc, {}, [route.CHILD])
            for wrong in ({"uuid": "other"}, {"passes": passes[:-1]}, {"reduced_bf16": True}, {"tf32": True},
                          {"operator_witnesses": []}, {"producer": {}}, {"peak_reserved_bytes": policy["childGpuCapBytes"]+1}):
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    d.verify_device(doc, {}, metadata | wrong)
            guard.side_effect = ValueError("missing release")
            with self.assertRaisesRegex(ValueError, "missing release"):
                d.verify_device(doc, {}, metadata)
