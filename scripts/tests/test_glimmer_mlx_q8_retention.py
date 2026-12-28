"""Pure metadata and family-selection checks; no Torch or model execution."""
from pathlib import Path
import copy
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_mlx_q8_retention as diag


class GlimmerMlxQ8RetentionTests(unittest.TestCase):
    def request(self):
        request = dict.fromkeys(diag.adapter.FIELDS)
        request.update(selection=diag.SELECTION, build="mlx_q8", mode="native-bf16kv", retention_arm="residual-writers",
                       policy=f"{diag.SELECTION}-gpu0-v1")
        return request

    def test_exact_request_carrier(self):
        req = self.request()
        base = diag.ordinary_request(req)
        self.assertEqual(set(base), diag.adapter.FIELDS)
        self.assertEqual(base["selection"], diag.adapter.SELECTION)
        self.assertEqual(base["policy"], "glimmer-adapter-reference-gpu0-v1")
        self.assertEqual(req["selection"], diag.SELECTION)
        for changes in ({"selection": diag.adapter.SELECTION}, {"build": "bf16"}, {"mode": "other"},
                        {"retention_arm": "fit-layer-49"}, {"policy": "arbitrary"}, {"extra": True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                diag.ordinary_request({**req, **changes})

    def test_v2_diagnostic_refuses_selected_v3(self):
        manifest = diag.quant_artifact.read_json(diag.ROOT / diag.fmt.MODEL_FILES)
        model = diag.fmt.model_for("mlx_q8", manifest)
        self.assertEqual(model["repo"], "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v3")
        with mock.patch.object(diag.adapter, "plan", return_value=dict(model=model)):
            with self.assertRaisesRegex(ValueError, "v2 package"):
                diag.plan(self.request(), "a"*40)

    def test_uniform_retention_and_exact_payloads(self):
        for arm, count, payload in (("residual-writers", 104, 40_852_170_752),
                                    ("attention-down", 312, 43_488_159_744),
                                    ("gate-up-only", 614, 47_458_715_648)):
            with self.subTest(arm=arm):
                retained = diag.retained_tensors(arm)
                self.assertEqual(len(retained), count)
                self.assertEqual(diag.payload_bytes(arm), payload)
                for layer in range(52):
                    self.assertIn(f"{diag.fmt.LANGUAGE}{layer}.mlp.down_proj.weight", retained)
                    self.assertIn(f"{diag.fmt.LANGUAGE}{layer}.self_attn.o_proj.weight", retained)
                    self.assertNotIn(f"{diag.fmt.LANGUAGE}{layer}.mlp.gate_proj.weight", retained)
                    self.assertNotIn(f"{diag.fmt.LANGUAGE}{layer}.mlp.up_proj.weight", retained)
                    for key in ("q_proj", "k_proj", "v_proj", "gate_proj"):
                        self.assertEqual(f"{diag.fmt.LANGUAGE}{layer}.self_attn.{key}.weight" in retained, arm != "residual-writers")
                self.assertEqual("lm_head.weight" in retained, arm == "gate-up-only")
                self.assertEqual("model.language_model.embed_tokens.weight" in retained, arm == "gate-up-only")

    def test_diagnostic_inventory_bounded_full_rows(self):
        cases = diag.cases()
        self.assertEqual(tuple(cases), diag.CASES)
        self.assertEqual((len(cases["long"]["input_ids"]), len(cases["schema"]["input_ids"])), (17161, 206))
        inventory = diag.matrix_inventory(Path("rows"))
        self.assertEqual(len(inventory), 144)
        self.assertEqual(sum(inventory.values()), 192_027_648)
        self.assertLess(sum(inventory.values()), diag.MAX_BYTES)
        self.assertEqual(inventory[Path("rows/retained.adapted.shadow.long.tap49.f32le")], 7*6656*4)

    def test_distinct_manual_route(self):
        text = (diag.ROOT/diag.adapter.CALLER).read_text(encoding="utf-8")
        self.assertEqual(diag.caller_route(text)["profile"], diag.SELECTION)
        self.assertEqual(diag.adapter.caller_route(text)["profile"], diag.adapter.SELECTION)
        with self.assertRaises(ValueError):
            diag.caller_route(text.replace(f"inputs.profile == '{diag.SELECTION}'", "inputs.profile == 'all'"))

    def test_serial_release_workspace_bound_preserves_guard_caps(self):
        policy = diag.oracle.policy_for(diag.oracle.POLICY_ID)
        uuid = policy["cudaDeviceUuid"]
        model = {"tensor_count": 5, "live_tensor_bytes": 500*1024**2}
        document = dict(policy=policy, model=model, bf16_model=model,
                        adapter={"tensor_count": 16, "live_tensor_bytes": 1024}, retained_tensors={})
        idle = 4096
        stage = dict(tensor_count=5, live_bytes=model["live_tensor_bytes"], allocated=model["live_tensor_bytes"]+idle,
                     peak_allocated_bytes=550*1024**2, peak_reserved_bytes=600*1024**2,
                     after_release=idle+diag.RELEASE_WORKSPACE_BYTES)
        peak = {key: stage[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes")}
        device = dict(uuid=uuid, ordinal=0, visible=1, name="reviewed CUDA device", compute_capability=[12, 0],
                      torch="2.11.0+cu130", cuda="13.0", allocator="native", tf32=False,
                      deterministic_algorithms=True, bf16_reduced_precision_reduction=False,
                      total_bytes=policy["childGpuCapBytes"], adapter_tensor_count=16, adapter_live_bytes=1024,
                      passes={"bf16": 8, "q8": 8, "retained": 8}, idle_allocated=idle,
                      stages={"bf16": dict(stage), "q8": dict(stage)}, retained_peak=peak,
                      retained_text_tensors=[], **peak)
        admission = {**policy, "hostAvailableBytes": policy["childFootprintCapBytes"]+policy["hostFreeReserveBytes"],
                     "gpuAvailableBytes": policy["childGpuCapBytes"]+policy["gpuFreeReserveBytes"]}
        completion = dict(scope="supervisor-owned-windows-job", root_pid=123, root_returncode=0)
        supervision = {"device_claim": dict(device_uuid=uuid, physical_index=0, lease_released=True, post_execution_verified=True,
                                            owned_execution_completion=completion),
                       "process": dict(owned_completion=completion, pid=123, returncode=0, admission=admission,
                                       peak_host_bytes=700*1024**2, host_free_at_launch=admission["hostAvailableBytes"],
                                       gpu_free_at_launch=admission["gpuAvailableBytes"], peak_gpu_bytes=650*1024**2,
                                       samples=[{"phase": "process-sample", "peak_bytes": 700*1024**2}])}
        with mock.patch.object(diag, "validate_admission", return_value=admission), mock.patch.object(diag, "shared_owned_completion", return_value=True):
            diag.verify_execution(document, device, supervision)
            device["stages"]["bf16"]["after_release"] += 1
            with self.assertRaisesRegex(ValueError, "serially release"):
                diag.verify_execution(document, device, supervision)
            device["stages"]["bf16"]["after_release"] -= 1
            malformed = copy.deepcopy(supervision)
            malformed["device_claim"]["physical_index"] = False
            with self.assertRaisesRegex(ValueError, "Windows Job"):
                diag.verify_execution(document, device, malformed)
            malformed = copy.deepcopy(supervision)
            malformed["process"]["samples"].append({"phase": "process-sample", "peak_bytes": -1})
            with self.assertRaisesRegex(ValueError, "process memory samples"):
                diag.verify_execution(document, device, malformed)
            wddm = {"phase": "cuda-global-used-upper-bound-sample", "cudaDeviceUuid": uuid,
                    "gpuFreeBytes": policy["gpuFreeReserveBytes"], "childGlobalUsedGrowthBytes": 650*1024**2,
                    "globalUsedUpperBoundBytes": 700*1024**2}
            supervision["process"]["samples"].append(wddm)
            supervision["process"]["peak_gpu_bytes"] = None
            diag.verify_execution(document, device, supervision)
            for key, invalid in (("cudaDeviceUuid", "wrong"), ("gpuFreeBytes", 0), ("gpuFreeBytes", float(wddm["gpuFreeBytes"])),
                                 ("childGlobalUsedGrowthBytes", False), ("globalUsedUpperBoundBytes", -1),
                                 ("globalUsedUpperBoundBytes", 0.0)):
                with self.subTest(key=key, invalid=invalid):
                    malformed = copy.deepcopy(supervision)
                    malformed["process"]["samples"][-1][key] = invalid
                    with self.assertRaisesRegex(ValueError, "selected-device measurements"):
                        diag.verify_execution(document, device, malformed)
            for key, value in (("deterministic_algorithms", False), ("bf16_reduced_precision_reduction", True), ("tf32", True)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "wrong CUDA device or Torch"):
                    diag.verify_execution(document, {**device, key: value}, supervision)

    def test_complete_download_replay(self):
        request = self.request()
        document = {"request": request, "source": {"revision": "a"*40}}
        inputs = map(Path, ("bf16", "q8", "adapted"))
        bf16, q8, adapted = inputs
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = root/"rows"
            rows.mkdir()
            raw = rows/"long.tap49.f32le"
            raw.write_bytes(b"ABCD")
            diag.write(rows/"device.json", {"uuid": "diagnostic-test"})
            supervision = {"process": {"test": True}}
            receipt_path = root/"diagnostic.json"
            with (mock.patch.object(diag, "plan", return_value=document),
                  mock.patch.object(diag, "matrix_inventory", return_value={raw: 4}),
                  mock.patch.object(diag, "verify_execution"),
                  mock.patch.object(diag.adapted_artifact, "reference_bindings", return_value={"base": "sealed"}),
                  mock.patch.object(diag, "baseline_replay", return_value={"known-row": True}),
                  mock.patch.object(diag, "comparisons", return_value={"long": {"tap49": 0.0123456789}})):
                record = diag.diagnostic_record(document, 123, 1, rows, bf16, q8, adapted, supervision)
                receipt_path.write_bytes(diag.canonical(record))
                def replay():
                    return diag.verify_directory(root, request, "a"*40, 123, 1, bf16, q8, adapted)
                self.assertEqual(replay(), diag.digest(receipt_path))
                # Cross-host libm rounding is allowed only for recomputed comparison metrics.
                receipt_path.write_bytes(diag.canonical({**record, "comparisons": {"long": {"tap49": 0.012345678900001}}}))
                self.assertEqual(replay(), diag.digest(receipt_path))
                for changes in ({"accepted": 0}, {"accepted": True}, {"run_id": 124}, {"run_attempt": 2}, {"extra": True},
                                {"plan": {"wrong": True}}, {"references": {"base": "altered"}}, {"device": {"uuid": "altered"}},
                                {"row_sha256": {}}, {"baseline_replay": {"known-row": False}},
                                {"comparisons": {"long": {"tap49": 0.02}}}):
                    with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "receipt differs"):
                        receipt_path.write_bytes(diag.canonical({**record, **changes}))
                        replay()
                receipt_path.write_bytes(diag.canonical(record))
                raw.write_bytes(b"WXYZ")
                with self.assertRaisesRegex(ValueError, "receipt differs"):
                    replay()

    def test_baseline_replay_requires_every_published_digest(self):
        root, bf, q8, adapted = map(Path, ("rows", "bf16", "q8", "adapted"))
        with mock.patch.object(diag, "digest", return_value="same"):
            self.assertEqual(len(diag.baseline_replay(root, bf, q8, adapted)), 52)
        with mock.patch.object(diag, "digest", side_effect=lambda path: "different" if path == q8/"long.tap49.primary.f32le" else "same"):
            with self.assertRaisesRegex(ValueError, "long.tap49"):
                diag.baseline_replay(root, bf, q8, adapted)


if __name__ == "__main__":
    unittest.main()
