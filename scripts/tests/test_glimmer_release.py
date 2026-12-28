"""Source, archive, route and negative evidence checks. Never start a model or device."""
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.tests import test_glimmer_app_build as app
from scripts.ci import glimmer_source_closure as closure
from scripts.release import cut_release, glimmer_training as training
from scripts.release import glimmer_qualification as gate, glimmer_release as release
from scripts.release import qwen4_runtime_consumer as controller

ROOT = controller.ROOT
SHA = "a" * 40
TAG = "runtime-2026.12.2"
LINK = dict(run_id=31, run_attempt=2, source_sha=SHA, artifact_id=41, artifact_sha256="f" * 64,
            receipt_sha256="d" * 64)


def trainer(backend):
    offset = 200 if backend == "mlx" else 210
    return dict(backend=backend, base=training.contract.contract()["base"], reference_receipt_sha256="c"*64,
                proofs={mode: dict(LINK, artifact_id=i, run_id=i+50)
                        for i, mode in enumerate(sorted(training.MODES), offset)})


def row(backend, key, adapter=None, draft=None, mode=None):
    kinds = (["adapter"] if adapter else []) + (["draft"] if draft else [])
    mode = mode or release.formats.MODES.get(key, (gate.ORIGINAL,))[0]
    proofs = {k: dict(LINK, artifact_id=41+i) for i, k in enumerate(["native", "memory", *kinds])}
    if key != "bf16":
        proofs["native"]["request"] = dict(backend=backend, build=key, mode=mode, layer_residency="resident",
                                           offload_policy="resident")
    return dict(backend=backend, build=key, mode=mode, adapter_digest=adapter, draft=draft,
                capabilities=gate.CAPABILITIES + kinds, proofs=proofs)


def step(mode, backend="candle-cuda", older=False):
    """The step receipt link that belongs to row(backend, "int4", mode=mode), or to its proof with older kernels."""
    check, version = ("w4a16", "v1") if mode.startswith("w4a16") else ("w4a8", "v2")
    policy = "gpu0-v1" if backend == "candle-cuda" else f"mlx-applegpu_g16s-{version}" if older else f"mlx-{version}"
    return dict(LINK, artifact_id=300 + len(mode) + 20*(backend == "mlx") + 20*older, run_id=91, request=dict(
        backend=backend, build="int4", mode=mode, policy=f"glimmer-{check}-steps-{policy}"))


def steps_of(rows):
    """Every step receipt link that belongs to these rows."""
    modes = sorted({(entry["backend"], entry["mode"]) for entry in rows
                    if entry["mode"].startswith("w4a8") or (entry["backend"] == "mlx" and entry["mode"].startswith("w4a16"))})
    return [step(mode, backend, older) for backend, mode in modes for older in ((False, True) if backend == "mlx" else (False,))]


def attention(backend="candle-cuda", **changes):
    """The FP64 attention run beside the step receipts of this backend."""
    return dict(LINK, artifact_id=700 + (backend == "mlx"), run_id=92, backend=backend) | changes


def attention_of(rows):
    checks = {link["request"]["backend"] for link in steps_of(rows)}
    checks |= {link["request"].get("backend", "candle-cuda") for link in layers_of(rows)}  # The NVFP4 check runs on CUDA only.
    return [attention(backend) for backend in sorted(checks)]


def layer(**changes):
    """The layer check link that belongs to row("candle-cuda", "nvfp4", adapter, mode="mixed-bf16kv")."""
    return dict(LINK, artifact_id=751, run_id=851, request=dict(selection="glimmer-nvfp4-lora-native"), **changes)


def layer_of(backend, build, mode, adapter=None):
    """The link of the layer check that serves the adapter and combined rows of one BF16 or INT4 component."""
    policy = "glimmer-adapter-native-lora-layers-" + ("gpu0-v1" if backend == "candle-cuda" else "mlx-nax-v1")
    offset = [("candle-cuda", "bf16"), ("mlx", "bf16"), ("candle-cuda", "int4"), ("mlx", "int4")].index((backend, build))
    return dict(LINK, artifact_id=760 + offset, run_id=860 + offset, request=dict(
        selection="glimmer-adapter-native", policy=policy, backend=backend, build=build, mode=mode, adapter_digest=adapter))


def layers_of(rows):
    """Every layer check link that belongs to these rows."""
    from scripts.ci.glimmer_lora_layers import COMPONENTS
    adapted = [entry for entry in rows if entry["adapter_digest"]]
    links = [layer()] if any(entry["mode"] == "mixed-bf16kv" for entry in adapted) else []
    return links + [layer_of(*scope, digest) for scope, digest in sorted({
        ((entry["backend"], entry["build"], entry["mode"]), entry["adapter_digest"]) for entry in adapted}) if scope in COMPONENTS]


def older_mac(rows):
    """The links with the kernels of an older Mac that belong to these rows, one for each MLX build and mode."""
    links = {}
    for i, entry in enumerate(entry for entry in rows if entry["backend"] == "mlx"):
        native = entry["proofs"]["native"]
        name = "q8" if entry["build"] == "mlx_q8" else "packed"
        request = dict(native.get("request", {}), policy=f"glimmer-quant-native-mlx-nax-applegpu_g16s-{name}-resident-v1")
        links.setdefault((entry["build"], entry["mode"]), dict(LINK, artifact_id=500 + i, run_id=600 + i) | (
            {} if entry["build"] == "bf16" else {"request": request}))
    if any(entry["build"] == "mlx_q8" and entry["adapter_digest"] and not entry["draft"] for entry in rows):
        links["adapter"] = dict(LINK, artifact_id=490, run_id=590, proof="adapter")
    return list(links.values())


def turn(device, first):
    decode = dict(path="step_model", proposer="none", sampler="device", kv_cache="growing", attention="gqa",
                  fallbacks=[], cuda_graphs=False, graph_path="none", graph_reason=None, target_forwards=43,
                  prefill_forwards=1, prefix_path="miss", prefix_hit_tokens=0, prefix_reason=None,
                  fused_path="mixed", fused_reason=None)
    return dict(prompt_tokens=400 if first else 500, generated_tokens=42, image_tokens=16, decode=decode,
                video_tokens=16, finish="stop", tool_completion="complete", assistant_messages=2,
                calls=[dict(name="lookup", arguments={"id": 7})] if first else [], device=device,
                text="" if first else "cobalt-5827")


class GlimmerReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        document, cls.builds, cls.assistants, cls.seals = release.inventory(ROOT)
        # Every test adds its own rows. The committed ones must not decide a result here.
        cls.document = {name: value for name, value in document.items() if not name.endswith("_proofs")} | {
            "qualifications": [], "training_qualifications": []}
        cls.empty = (cls.document, cls.builds, cls.assistants, cls.seals)
        cls.adapter = cls.document["adapters"]["int4"]["digest"]

    def test_inventory_covers_every_origin_drafter_and_sidecar(self):
        self.assertEqual(len(self.builds), 5)
        self.assertEqual(len(self.assistants), 3)
        self.assertIn(release.SUPPLEMENT, self.seals)
        self.assertNotIn("publisher_sidecars", self.document)
        self.assertEqual(self.document["supplemental_manifest_sha256"], release.snapshots.SUPPLEMENT_SHA256)
        for name, build in self.builds.items():
            files = release.files_by_name(build["files"])
            native = release.snapshots.staged_model(name)
            for path, digest in native["sha256"].items():
                self.assertEqual((files[path]["sha256"], files[path]["size"]), (digest, native["file_sizes"][path]))
            self.assertTrue(set(release.formats.SOURCE_SIDECARS) <= set(files))
            self.assertIn(".gitattributes", files)
            if name.endswith("_q8"):
                self.assertEqual(build["source"], self.builds["bf16"]["source"])
                self.assertIn("PRECISION.json", files)
        self.assertIn(release.PROBE, self.seals)

    def test_step_attention_older_mac_and_layer_proofs_are_the_only_optional_inventory_fields(self):
        for name, accepted in (("step_proofs", True), ("attention_proofs", True), ("older_mac_proofs", True), ("layer_proofs", True), ("other", False)):
            with patch.object(release, "read", side_effect=lambda path, name=name: json.loads(path.read_bytes()) | (
                    {name: []} if path.name == "glimmer-evidence.json" else {})):
                if accepted:
                    self.assertEqual(release.inventory(ROOT)[0][name], [])
                else:
                    with self.assertRaisesRegex(ValueError, "unsealed"):
                        release.inventory(ROOT)

    def test_mutated_tagged_inventory_and_adapter(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*self.seals, release.OFFICIAL):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            for name in (release.DRAFTS, release.OFFICIAL, release.SUPPLEMENT, release.PEFT + "/int4/adapter_config.json"):
                path = root / name
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaises(ValueError):
                    release.inventory(root)
                path.write_bytes((ROOT / name).read_bytes())

    def test_both_consumers_are_tag_pinned_default_features_off_and_metadata_only(self):
        for backend, (bundle, target) in controller.TARGETS.items():
            with self.subTest(backend=backend), TemporaryDirectory() as folder:
                root = Path(folder)
                dependency = dict(name=bundle, rename="runtime", uses_default_features=False, features=[])
                cargo = {"packages": [{"name": "glimmer-release-consumer", "dependencies": [dependency]}]}
                with patch.object(controller, "command", side_effect=[SHA.encode(), json.dumps(cargo).encode()]), \
                     patch.object(release, "inventory", return_value=self.empty):
                    controller.prepare(SimpleNamespace(output=root, runtime_source=ROOT, tag=None, family="glimmer",
                                                       backend=backend, proof_mode="final", preflight=True))
                plan = json.loads((root / "plan.json").read_bytes())
                manifest = tomllib.loads((root / "consumer/Cargo.toml").read_text(encoding="utf-8"))
                self.assertEqual(manifest["dependencies"]["runtime"],
                                 {"package": bundle, "git": controller.ORIGIN, "tag": plan["runtime"]["tag"],
                                  "default-features": False})
                self.assertEqual(plan["runtime"]["target"], target)
                self.assertEqual(plan["snapshots"]["q8"]["build"], backend + "_q8")
                self.assertEqual(plan["snapshots"]["int4"]["adapter"]["digest"], self.adapter)
                self.assertTrue(plan["metadata_only"])
                self.assertIsNone(plan["snapshots"]["int4"]["qualification"])
                self.assertEqual((root / "consumer/src/main.rs").read_bytes(), self.seals[release.PROBE])
                with patch.dict("os.environ", GLIMMER_PLAN_SHA256="0" * 64), self.assertRaisesRegex(ValueError, "plan changed"):
                    controller.run(SimpleNamespace(output=root, family="glimmer"))
                with patch.object(release, "inventory", return_value=self.empty), self.assertRaisesRegex(ValueError, "unqualified"):
                    release.prepare(ROOT, backend, online=True)

    def test_manual_only_workflow_passes_sealed_plan_and_family(self):
        import yaml
        workflow = yaml.safe_load((ROOT / controller.WORKFLOW).read_text(encoding="utf-8"))
        trigger = workflow.get("on", workflow.get(True))
        self.assertEqual(list(trigger), ["workflow_dispatch"])
        selection = trigger["workflow_dispatch"]["inputs"]["family"]
        self.assertEqual(selection["default"], "qwen4")
        self.assertEqual(selection["options"], ["qwen4", "glimmer"])
        steps = workflow["jobs"]["consumer"]["steps"]
        calls = [s for s in steps if "scripts/release/qwen4_runtime_consumer.py" in s.get("run", "")]
        self.assertEqual(len(calls), 3)
        for step in calls:
            self.assertIn("--family", step["run"])
            self.assertIn("--runtime-source tagged-runtime", step["run"])
        for step in calls[1:]:
            self.assertIn("steps.prepare.outputs.glimmer_plan_sha256", step["env"]["GLIMMER_PLAN_SHA256"])

    def test_resolved_dependencies_must_be_production_and_exact_tag(self):
        names = ["mlx-llm", "core-llm", "runtime-catalog"]
        doc = dict(packages=[dict(id=x, name=x, source=SHA) for x in names],
                   resolve=dict(nodes=[dict(id=x, features=[]) for x in names]))
        release.verify_graph(doc, "mlx", SHA)
        for key in names:
            with self.subTest(package=key):
                changed = deepcopy(doc)
                changed["packages"][names.index(key)]["source"] = "wrong"
                with self.assertRaises(ValueError):
                    release.verify_graph(changed, "mlx", SHA)
                changed = deepcopy(doc)
                changed["resolve"]["nodes"][names.index(key)]["features"].append("model-inference-proof")
                with self.assertRaises(ValueError):
                    release.verify_graph(changed, "mlx", SHA)

    def test_unqualified_unsupported_and_stale_combinations(self):
        expected = row("mlx", "int4", self.adapter, "int4")
        def check(rows):
            return gate.validate({**self.document, "qualifications": rows, "older_mac_proofs": older_mac([expected]), "step_proofs": steps_of([expected]),
                                  "attention_proofs": attention_of([expected]), "layer_proofs": layers_of([expected])},
                                 self.builds, self.assistants, online=False)
        self.assertEqual(list(check([expected]).values()), [None])
        for change in (dict(backend="cpu"), dict(build="candle_q8"), dict(mode="unknown"),
                       dict(draft="bf16"), dict(adapter_digest=self.document["adapters"]["bf16"]["digest"]),
                       dict(capabilities=gate.CAPABILITIES), dict(unreviewed=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check([{**expected, **change}])
        for kind in expected["proofs"]:
            wrong = deepcopy(expected)
            del wrong["proofs"][kind]
            with self.assertRaises(ValueError):
                check([wrong])
            wrong["proofs"][kind] = dict(LINK, source_sha="main")
            with self.assertRaises(ValueError):
                check([wrong])
        with self.assertRaises(ValueError):
            check([expected, expected])
        with self.assertRaises(ValueError):
            check([row("mlx", "nvfp4")])

    def test_online_requires_all_modes_and_combinations_before_network(self):
        identities = set(gate.required_identities(self.document))
        rows = [row(b, key, a, d, m) for b, key, m, d, a in sorted(identities, key=str)]
        ids = {}
        for entry in rows:
            for kind, link in entry["proofs"].items():
                scope = [kind, entry["backend"], entry["build"]]
                if kind != "memory":
                    scope.append(entry["mode"])
                if kind != "native":
                    scope.extend([entry["draft"], entry["adapter_digest"]])
                link["artifact_id"] = ids.setdefault(tuple(scope), len(ids) + 1)
        self.assertEqual(len(rows), 56)
        consumers = [r for r in rows if r["draft"] is None and (
            (r["build"].endswith("_q8") and not r["adapter_digest"]) or
            (r["build"] == "int4" and r["mode"] == "w4a8-q4kv" and r["adapter_digest"]))]
        self.assertEqual(len(consumers), 4)
        from scripts.ci import glimmer_quant_native as native
        names = native.components.step_check().row_names()
        trainers = [trainer(backend) for backend in gate.DEVICES]
        def verify(entries, evidence=trainers):
            return gate.validate(self.document | {"qualifications": entries, "training_qualifications": evidence,
                                                  "older_mac_proofs": older_mac(entries), "step_proofs": steps_of(entries),
                                                  "attention_proofs": attention_of(entries),
                                                  "layer_proofs": layers_of(entries)},
                                 self.builds, self.assistants, online=True)
        with patch.object(training, "replay") as replay, patch.object(gate, "check_revision") as check, \
                patch.object(gate, "native_receipt") as native, patch.object(gate, "step_receipt") as steps, \
                patch.object(gate, "attention_receipt") as fp64, patch.object(gate, "layer_receipt") as layers, \
                patch.object(gate, "memory_receipt") as memory, patch.object(gate, "combination_receipt") as paired:
            for subset in [consumers] + [rows[:i] + rows[i+1:] for i in range(len(rows))]:
                with self.assertRaisesRegex(ValueError, "unqualified"):
                    verify(subset)
            paired.return_value = dict(request={}, result=dict(target=dict(whole_model_misses=[])), files={"rows/target." + name: "3" * 64 for name in names})
            for subset in ([], trainers[:1], trainers[1:]):
                with self.assertRaisesRegex(ValueError, "unqualified"):
                    verify(rows, subset)
            check.assert_not_called()
            self.assertEqual(set(verify(rows)), identities)
            self.assertEqual(replay.call_args.args[0].keys(), gate.DEVICES.keys())
            check.assert_called_once_with(SHA)
            self.assertEqual((native.call_count, memory.call_count, paired.call_count), (20, 28, 57))
            forced = [call.args for call in native.call_args_list if len(call.args) == 5]
            self.assertEqual([args[4] for args in forced], ["applegpu_g16s"] * 6)
            self.assertEqual({(args[1]["backend"], args[1]["build"], args[1]["mode"]) for args in forced},
                             {identity[:3] for identity in identities if identity[0] == "mlx"})
            forced = [call.args for call in paired.call_args_list if len(call.args) == 6]
            self.assertEqual([(args[0], args[2]["build"], args[2]["draft"], args[4], args[5]) for args in forced],
                             [("adapter", "mlx_q8", None, None, "applegpu_g16s")])
            self.assertEqual(forced[0][1], dict(LINK, artifact_id=490, run_id=590))
            self.assertCountEqual([call.args for call in fp64.call_args_list], [
                (attention(backend), backend, check.return_value) for backend in gate.DEVICES])
            # Beside each generation proof, with either kernels, and each drafting proof without an adapter.
            self.assertCountEqual([call.args[0] for call in steps.call_args_list], [
                link for link in steps_of(rows) for _ in range(1 if "applegpu" in link["request"]["policy"] else 2)])
            self.assertCountEqual([(call.args[2]["build"], call.args[2]["mode"], call.args[2]["draft"], call.args[2]["adapter_digest"])
                              for call in paired.call_args_list if call.kwargs.get("step")],
                             [("int4", mode, "int4", None) for mode in ("w4a8-bf16kv", "w4a8-q4kv") for _ in gate.DEVICES]
                             + [("int4", mode, "int4", None) for mode in ("w4a16-bf16kv", "w4a16-q4kv")])
            # One replay for each adapter proof and for both links of each combined row.
            components = [("candle-cuda", "bf16", gate.ORIGINAL), ("mlx", "bf16", gate.ORIGINAL),
                          ("candle-cuda", "int4", "w4a16-q4kv"), ("mlx", "int4", "w4a8-q4kv"), ("candle-cuda", "nvfp4", "mixed-bf16kv")]
            self.assertCountEqual([(*(call.args[1][key] for key in ("backend", "build", "mode")), call.args[1]["draft"] is not None)
                                   for call in layers.call_args_list],
                                  [*((*scope, paired) for scope in components
                                                                                     for paired in (False, True, True))])
            paired.side_effect = lambda *args, step=None: dict(
                request=dict(policy="x", base_reference=len(args)), result=dict(target=dict(whole_model_misses=[])), files=dict.fromkeys(
                    ["rows/target." + name for name in names], "3" * 64))
            with self.assertRaisesRegex(ValueError, "other references or limits than the adapter"):
                verify(rows)
            paired.side_effect = None
            memory.side_effect = ValueError("wrong anchors")
            with self.assertRaisesRegex(ValueError, "wrong anchors"):
                verify(rows)

    def offline(self, target, links):
        doc = self.document | {"qualifications": [target], "attention_proofs": [attention()]} | (
            {} if links is None else {"step_proofs": links})
        return gate.validate(doc, self.builds, self.assistants, online=False)

    def test_candle_w4a8_counts_only_beside_its_own_step_receipt(self):
        def check(rows, links, refusal=None, fp64=None):
            with patch.object(gate, "check_revision", return_value=dict(revision=SHA)), \
                    patch.object(gate, "native_receipt", return_value=({"a": "1"}, ["miss"])), patch.object(gate, "memory_receipt"), patch.object(gate, "combination_receipt"), \
                    patch.object(gate, "attention_receipt"), \
                    patch.object(gate, "step_receipt", side_effect=refusal) as replay:
                doc = self.document | {"qualifications": rows, "older_mac_proofs": older_mac(rows),
                                       "attention_proofs": [attention()] if links else []} | (
                    {} if links is None else {"step_proofs": links})
                with TemporaryDirectory() as folder, patch("scripts.ci.model_inference_proofs.repository_identity", return_value={}):
                    path = Path(folder) / "candidate.json"
                    path.write_text(json.dumps(doc), encoding="utf-8")
                    result = gate.verify_candidate(SHA, path)
                return result, replay
        for mode, other in (("w4a8-q4kv", "w4a8-bf16kv"), ("w4a8-bf16kv", "w4a8-q4kv")):
            target = row("candle-cuda", "int4", mode=mode)
            result, replay = check([target], [step(mode)])
            replay.assert_called_once_with(step(mode), self.builds["int4"], dict(revision=SHA), {"a": "1"}, ["miss"])
            self.assertEqual(result["verified_steps"], [step(mode)])
            refs = deepcopy(step(mode))
            refs["request"]["quant_reference"] = dict(run_id=5)
            whole = deepcopy(step(mode))
            whole["request"]["policy"] = "glimmer-quant-native-gpu0-v1"
            foreign = deepcopy(step(mode))
            foreign["request"]["backend"] = "mlx"
            for links, message in ((None, f"missing W4A8 step receipt for {mode}"), ([], "missing W4A8 step receipt"),
                                   ({}, "step inventory"), ([step(other)], "mode without native evidence"),
                                   ([step(mode), step(other)], "mode without native evidence"),
                                   ([step(mode), step(mode)], "duplicate"), ([refs], "other references"),
                                   ([step(mode) | {"source_sha": "b" * 40}], "another source"),
                                   ([step(mode) | {"artifact_id": 41}], "reused"),
                                   ([whole], "does not select"), ([foreign], "does not select"),
                                   ([{k: v for k, v in step(mode).items() if k != "receipt_sha256"}], "receipt seal")):
                with self.subTest(mode=mode, message=message), self.assertRaisesRegex(ValueError, message):
                    check([target], links)
                with self.assertRaisesRegex(ValueError, message):
                    self.offline(target, links)
            for field in ("layer_residency", "offload_policy"):
                for value in ("sequential", None):
                    staged = deepcopy(target)
                    staged["proofs"]["native"]["request"][field] = value
                    with self.subTest(mode=mode, field=field), self.assertRaisesRegex(ValueError, "must be resident"):
                        check([staged], [step(mode)])
            with self.assertRaisesRegex(ValueError, "step check refused"):
                check([target], [step(mode)], ValueError("step check refused"))
        # Every other route keeps its evidence format, and takes no step receipt.
        for backend, key, mode in (("candle-cuda", "int4", "w4a16-bf16kv"), ("candle-cuda", "int4", "w4a16-q4kv"),
                                   ("candle-cuda", "nvfp4", None), ("mlx", "mlx_q8", None)):
            entry = row(backend, key, mode=mode)
            entry["proofs"]["native"]["request"].update(layer_residency="sequential", offload_policy="sequential")
            result, replay = check([entry], None)
            replay.assert_not_called()
            self.assertNotIn("verified_steps", result)
            with self.assertRaisesRegex(ValueError, "mode without native evidence"):
                check([row(backend, key, mode=mode)], [step("w4a8-q4kv")])

    def test_w4a8_needs_one_fp64_attention_run_of_the_same_source(self):
        targets = [row("candle-cuda", "int4", mode=mode) for mode in ("w4a8-q4kv", "w4a8-bf16kv")]
        targets[1]["proofs"]["native"].update(artifact_id=51, run_id=61)
        links = [step(entry["mode"]) for entry in targets]

        def check(value, rows=targets, steps=links, refusal=None):
            doc = self.document | {"qualifications": rows, "step_proofs": steps} | ({} if value is None else {"attention_proofs": value})
            with patch.object(gate, "check_revision", side_effect=lambda sha: dict(revision=sha)), patch.object(gate, "native_receipt"), \
                    patch.object(gate, "memory_receipt"), patch.object(gate, "step_receipt"), \
                    patch.object(gate, "attention_receipt", side_effect=refusal) as replay, \
                    TemporaryDirectory() as folder, patch("scripts.ci.model_inference_proofs.repository_identity", return_value={}):
                path = Path(folder) / "candidate.json"
                path.write_text(json.dumps(doc), encoding="utf-8")
                return gate.verify_candidate(SHA, path), replay
        # One run serves both modes.
        result, replay = check([attention()])
        self.assertEqual(result["verified_attention"], [attention()])
        replay.assert_called_once_with(attention(), "candle-cuda", dict(revision=SHA))
        for value, message in ((None, f"missing FP64 attention receipt for W4A8 on candle-cuda at {SHA}"), ([], "missing FP64"),
                               ({}, "attention inventory"), ([attention(source_sha="b" * 40)], "missing FP64"),
                               ([attention(), attention(source_sha="b" * 40)], "has another source"),
                               ([attention(), attention()], "duplicate"), ([attention("cpu")], "unknown FP64 attention backend"),
                               ([attention(artifact_id=41)], "reused"), ([attention(artifact_id=links[0]["artifact_id"])], "reused"),
                               ([{k: v for k, v in attention().items() if k != "receipt_sha256"}], "receipt seal")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check(value)
        with self.assertRaisesRegex(ValueError, "the test refused"):
            check([attention()], refusal=ValueError("the test refused"))
        # A second source of step receipts needs its own run.
        moved = deepcopy(targets[1])
        moved["proofs"]["native"]["source_sha"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "at " + "b" * 40):
            check([attention()], [targets[0], moved], [links[0], links[1] | dict(source_sha="b" * 40)])
        # No other mode takes this evidence.
        with self.assertRaisesRegex(ValueError, "has another source"):
            check([attention()], [row("candle-cuda", "int4", mode="w4a16-q4kv")], [])
        # Each backend needs its own run. One MLX run serves the steps with either kernels.
        rows = {("mlx", "int4", "w4a8-q4kv", None, None): row("mlx", "int4", mode="w4a8-q4kv")}
        steps = {(entry["request"]["policy"],): entry for entry in steps_of(rows.values())}
        steps = {("mlx", *key): entry for key, entry in steps.items()}
        self.assertEqual(len(steps), 2)
        self.assertEqual(gate._select_attention(dict(attention_proofs=[attention("mlx")]), rows, steps, {}), {("mlx", SHA): attention("mlx")})
        with self.assertRaisesRegex(ValueError, "missing FP64 attention receipt for W4A8 on mlx"):
            gate._select_attention(dict(attention_proofs=[attention()]), rows, steps, {})
        # The same run serves W4A16 on MLX, which needs it too.
        for modes, named in ((("w4a16-bf16kv",), "W4A16"), (("w4a8-q4kv", "w4a16-q4kv"), "W4A8 and W4A16")):
            entries = {("mlx", "int4", mode, None, None): row("mlx", "int4", mode=mode) for mode in modes}
            steps = {("mlx", entry["request"]["policy"], entry["request"]["mode"]): entry for entry in steps_of(entries.values())}
            self.assertEqual(gate._select_attention(dict(attention_proofs=[attention("mlx")]), entries, steps, {}), {("mlx", SHA): attention("mlx")})
            with self.assertRaisesRegex(ValueError, f"missing FP64 attention receipt for {named} on mlx"):
                gate._select_attention({}, entries, steps, {})

    def test_every_lora_layer_check_needs_the_fp64_attention_run_of_its_backend_and_source(self):
        from scripts.ci.glimmer_lora_layers import COMPONENTS
        other = "b" * 40
        for scope in (*COMPONENTS, ("candle-cuda", "nvfp4", "mixed-bf16kv")):
            backend, build, mode = scope
            digest = self.document["adapters"][build]["digest"]
            for draft in (None, build):
                entry = row(backend, build, digest, draft, mode=mode)
                rows = {(*scope, draft, digest): entry}
                for link in entry["proofs"].values():
                    link["source_sha"] = other
                checks = [link | dict(source_sha=other) for link in layers_of([entry])]
                layers = gate._select_layers(dict(layer_proofs=checks), rows)
                self.assertEqual(len(layers), 1)

                def select(links, steps):
                    return gate._select_attention(dict(attention_proofs=links), rows, steps, layers)
                own, foreign = attention(backend, source_sha=other), attention(backend, artifact_id=790)
                away = attention("mlx" if backend == "candle-cuda" else "candle-cuda", source_sha=other, artifact_id=791)
                with self.subTest(scope=scope, draft=draft):
                    self.assertEqual(select([own], {}), {(backend, other): own})
                    for links in ([], [foreign], [away]):
                        with self.assertRaisesRegex(ValueError, f"missing FP64 attention receipt for the LoRA layer check on {backend} at {other}"):
                            select(links, {})
                    for extra in (foreign, away):
                        with self.assertRaisesRegex(ValueError, "another source than the step receipts and layer checks"):
                            select([own, extra], {})
                    # Step receipts of another source do not stand in for it, and both sources are needed then.
                    steps = {(backend, "int4", "w4a8-bf16kv", None): step("w4a8-bf16kv", backend)}
                    with self.assertRaisesRegex(ValueError, "missing FP64 attention receipt for the LoRA layer check"):
                        select([foreign], steps)
                    with self.assertRaisesRegex(ValueError, "missing FP64 attention receipt for W4A8 on"):
                        select([own], steps)
                    self.assertEqual(len(select([own, foreign], steps)), 2)
        # The release path has the same rule.
        entry = row("candle-cuda", "bf16", self.document["adapters"]["bf16"]["digest"])
        doc = self.document | dict(qualifications=[entry], layer_proofs=layers_of([entry]))
        with self.assertRaisesRegex(ValueError, "missing FP64 attention receipt for the LoRA layer check"):
            gate.validate(doc, self.builds, self.assistants, online=False)
        self.assertEqual(len(gate.validate(doc | dict(attention_proofs=[attention()]), self.builds, self.assistants, online=False)), 1)

    def test_fp64_attention_receipt_is_replayed_for_its_exact_test(self):
        from scripts.ci import model_inference_proofs as native
        source, raw = dict(revision=SHA), {"receipt.json": b"{}", "00000/result.json": b"{}"}
        for backend, platform in (("candle-cuda", "windows-cuda"), ("mlx", "darwin-mlx")):
            policy = dict(backend=platform)
            selected, = native.select(native.load_registry(), gate.ATTENTION[backend], backend)
            self.assertEqual(native.identity(selected), gate.ATTENTION[backend])
            for recorded, accepted, message in ((dict(resource_policy=policy), True, None),
                                                (dict(resource_policy=dict(card=1), request_resource_policy=policy), True, None),
                                                (dict(resource_policy=policy), False, "not accepted")):
                receipt = dict(source=source, **recorded)
                with patch.object(gate, "artifact", return_value=(receipt, raw)) as fetch, \
                        patch.object(gate.app_build, "verify_case") as build, \
                        patch.object(native, "verify_artifacts", return_value=dict(accepted_model_run=accepted)) as verify:
                    if message:
                        with self.assertRaisesRegex(ValueError, message):
                            gate.attention_receipt(attention(backend), backend, source)
                        continue
                    gate.attention_receipt(attention(backend), backend, source)
                    link = {name: value for name, value in attention(backend).items() if name != "backend"}
                    fetch.assert_called_once_with(link, gate.actions.WORKFLOW, f"model-proof-{SHA}-{backend}", "receipt.json", None)
                    self.assertEqual(verify.call_args.args[2:], (dict(selection=gate.ATTENTION[backend], policy=policy), SHA,
                                                                 (selected,), backend))
                    self.assertEqual(build.call_args.args[1:], (selected, receipt))
                    with self.assertRaisesRegex(ValueError, "wrong FP64 attention source"):
                        gate.attention_receipt(attention(backend), backend, dict(revision=SHA, tree="other"))

    def test_mlx_w4a8_needs_a_step_receipt_for_its_own_kernels_and_for_those_of_an_older_mac(self):
        self.each_mlx_kernel_needs_a_step_receipt("w4a8-q4kv", "W4A8")

    def test_mlx_w4a16_needs_a_step_receipt_for_its_own_kernels_and_for_those_of_an_older_mac(self):
        for mode in ("w4a16-bf16kv", "w4a16-q4kv"):
            with self.subTest(mode=mode):
                self.each_mlx_kernel_needs_a_step_receipt(mode, "W4A16")
                # The policy of the other arithmetic, and a receipt of the other cache mode.
                rows = {("mlx", "int4", mode, None, None): row("mlx", "int4", mode=mode)}
                older = {("mlx", "int4", mode): older_mac(rows.values())[0]}
                for policy in ("glimmer-w4a8-steps-mlx-v2", "glimmer-quant-native-mlx-nax-packed-resident-v1"):
                    links = steps_of(rows.values())
                    links[0]["request"]["policy"] = policy
                    with self.assertRaisesRegex(ValueError, "does not select the W4A16"):
                        gate._select_steps(dict(step_proofs=links), rows, older)
                other = step({"w4a16-bf16kv": "w4a16-q4kv", "w4a16-q4kv": "w4a16-bf16kv"}[mode], "mlx")
                for links in ([other], [step(mode.replace("w4a16", "w4a8"), "mlx")]):
                    with self.assertRaisesRegex(ValueError, "mode without native evidence"):
                        gate._select_steps(dict(step_proofs=links), rows, older)
                with self.assertRaisesRegex(ValueError, "does not select a step check"):
                    gate._select_steps(dict(step_proofs=[step(mode)]), {}, {})

    def each_mlx_kernel_needs_a_step_receipt(self, mode, check):
        target = row("mlx", "int4", mode=mode)
        scope, links, older = ("mlx", "int4", mode), steps_of([target]), older_mac([target])

        def replay(value):
            doc = dict(older_mac_proofs=older, step_proofs=value)
            rows = {(*scope, None, None): target}
            forced = gate._select_older(doc, rows)
            steps = gate._select_steps(doc, rows, forced)
            with patch.object(gate, "check_revision", return_value=dict(revision=SHA)), patch.object(gate, "memory_receipt"), \
                    patch.object(gate, "native_receipt", side_effect=lambda *args: (args[4] if len(args) == 5 else "own", ["miss"])), \
                    patch.object(gate, "step_receipt") as check:
                gate._replay(rows, self.builds, self.assistants, steps, forced, {}, {})
            return [(call.args[0], *call.args[3:]) for call in check.call_args_list]
        # Each step receipt is compared with the rows of the proof that ran the same kernels.
        self.assertEqual(replay(links), [(links[0], "own", ["miss"]), (links[1], "applegpu_g16s", ["miss"])])
        own, other = links
        cuda = deepcopy(own)
        cuda["request"]["policy"] = "glimmer-w4a8-steps-gpu0-v1"
        swapped, stray = deepcopy(step(mode)), step("w4a8-q4kv")
        swapped["request"]["policy"] = own["request"]["policy"]
        for value, message in (([], f"missing {check} step receipt for {mode}$"), ([other], f"missing {check} step receipt for {mode}$"),
                               ([own], "with the kernels of an older Mac"), ([own, own], "duplicate"), ([cuda, other], "does not select"),
                               ([swapped, *links], "does not select"), ([*links, stray], "mode without native evidence"),
                               ([own, other | dict(source_sha="b" * 40)], "another source"),
                               ([own, other | dict(artifact_id=older[0]["artifact_id"])], "reused")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                replay(value)

    def test_lora_on_nvfp4_counts_only_beside_its_own_layer_check(self):
        digest, adapter = self.document["adapters"]["nvfp4"]["digest"], dict(request={})

        def check(rows, links, refusal=None):
            with patch.object(gate, "check_revision", return_value=dict(revision=SHA)), patch.object(gate, "native_receipt"), \
                    patch.object(gate, "combination_receipt", return_value=adapter), \
                    patch.object(gate, "attention_receipt"), \
                    patch.object(gate, "layer_receipt", side_effect=refusal) as replay, \
                    patch("scripts.ci.model_inference_proofs.repository_identity", return_value={}), TemporaryDirectory() as folder:
                path = Path(folder) / "candidate.json"
                for entry in rows:
                    entry["proofs"].pop("memory", None)
                path.write_text(json.dumps(self.document | {"qualifications": rows, "attention_proofs": attention_of(rows)} | (
                    {} if links is None else {"layer_proofs": links})), encoding="utf-8")
                return gate.verify_candidate(SHA, path), replay
        target = row("candle-cuda", "nvfp4", digest, mode="mixed-bf16kv")
        result, replay = check([deepcopy(target)], [layer()])
        self.assertEqual(result["verified_layers"], [layer()])
        self.assertEqual(replay.call_args.args[0], layer())
        self.assertEqual(replay.call_args.args[2:4], (self.builds["nvfp4"], dict(revision=SHA)))
        self.assertIs(replay.call_args.args[4], adapter)
        other = layer()
        other["request"] = dict(selection="glimmer-nvfp4-lora-reference")
        for links, message in ((None, "missing layer check"), ([], "missing layer check"), ({}, "inventory"),
                               ([layer(), layer()], "duplicate"), ([other], "does not select"),
                               ([layer() | {"source_sha": "b" * 40}], "another source"),
                               ([layer() | {"artifact_id": target["proofs"]["adapter"]["artifact_id"]}], "reused")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check([deepcopy(target)], links)
        with self.assertRaisesRegex(ValueError, "layer check refused"):
            check([deepcopy(target)], [layer()], ValueError("layer check refused"))
        for name in ("step_proofs", "attention_proofs", "older_mac_proofs"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "reused"):
                gate._select_layers({"layer_proofs": [layer()], name: [attention(artifact_id=layer()["artifact_id"])]},
                                    {("candle-cuda", "nvfp4", "mixed-bf16kv", None, digest): target})
        # With a draft model the same check counts, for both proofs of the row and beside the row without one.
        drafted = row("candle-cuda", "nvfp4", digest, "nvfp4", mode="mixed-bf16kv")
        for offset, link in enumerate(drafted["proofs"].values()):
            link["artifact_id"] = 60 + offset
        drafted["proofs"]["native"] = deepcopy(target["proofs"]["native"])
        result, replay = check([deepcopy(target), deepcopy(drafted)], [layer()])
        self.assertEqual((result["verified_layers"], replay.call_count), ([layer()] * 2, 3))
        with self.assertRaisesRegex(ValueError, "missing layer check"):
            check([deepcopy(drafted)], None)
        for kind in ("adapter", "draft"):
            moved = deepcopy(drafted)
            moved["proofs"][kind]["source_sha"] = "b" * 40
            with self.subTest(kind), self.assertRaisesRegex(ValueError, "another source"):
                check([moved], [layer()])
        # The mode without an adapter and the other NVFP4 mode keep their limits.
        for entry in (row("candle-cuda", "nvfp4", mode="mixed-bf16kv"), row("candle-cuda", "nvfp4", None, "nvfp4", mode="mixed-bf16kv"),
                      row("candle-cuda", "nvfp4", digest, mode="mixed-nvfp4kv"), row("candle-cuda", "nvfp4", digest, "nvfp4", mode="mixed-nvfp4kv")):
            result, replay = check([deepcopy(entry)], None)
            replay.assert_not_called()
            self.assertNotIn("verified_layers", result)
            with self.assertRaisesRegex(ValueError, "without native evidence"):
                check([deepcopy(entry)], [layer()])

    def test_layer_receipt_must_be_accepted_for_the_same_base_and_adapter(self):
        from scripts.ci import glimmer_nvfp4_lora as tables, glimmer_nvfp4_lora_native as native
        cases = list(tables.frozen("fixture"))
        self.assertEqual(len(cases), 7)
        logits = {case: f"{index}" * 64 for index, case in enumerate(cases)}
        build, digest = self.builds["nvfp4"], self.document["adapters"]["nvfp4"]["digest"]
        target, source = row("candle-cuda", "nvfp4", digest, mode="mixed-bf16kv"), dict(revision=SHA)

        def verify(seal="d" * 64, ordinary=logits, **change):
            adapter = dict(files={f"rows/target.{case}.logits.native.f32le": value for case, value in ordinary.items()})
            receipt = dict(accepted=True, captured_files=dict(fixture={"short.0.input": "9" * 64, **{f"{case}.logits": value for case, value in logits.items()}}),
                           plan=dict(model=dict(repo=build["repository"], revision=build["revision"]), adapter=digest)) | change
            with patch.object(native, "fetch_verified_receipt", return_value=(receipt, seal)) as fetch:
                gate.layer_receipt(layer(), target, build, source, adapter)
            coordinate = {key: value for key, value in layer().items() if key not in ("request", "receipt_sha256")}
            fetch.assert_called_once_with(coordinate, layer()["request"], source)
        verify()
        # Every case counts: the ordinary run must have returned the logits that the layer check graded.
        for case in cases:
            for ordinary in (logits | {case: "f" * 64}, {name: value for name, value in logits.items() if name != case}):
                with self.assertRaisesRegex(ValueError, f"different logits, first {case}$"):
                    verify(ordinary=ordinary)
        model = dict(repo=build["repository"], revision=build["revision"])
        for change in (dict(seal="e" * 64), dict(accepted=False), dict(accepted=1), dict(plan=dict(model=model, adapter="sha256:" + "0" * 64)),
                       dict(plan=dict(model=model | {"revision": SHA}, adapter=digest)), dict(plan=dict(model=model | {"repo": "x"}, adapter=digest))):
            with self.subTest(change), self.assertRaises(ValueError):
                verify(**change)

    def test_replaced_limits_are_accepted_only_for_resident_lora_on_nvfp4_with_bf16_kv(self):
        from scripts.ci.glimmer_native import WHOLE_MODEL
        base, digest = self.builds["nvfp4"], self.document["adapters"]["nvfp4"]["digest"]
        placement = dict(layer_residency="resident", offload_policy="resident", policy="normal")

        def verify(mode, **change):
            receipt = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="candle-cuda", build="nvfp4", mode=mode, adapter_digest=digest,
                           base_revision=base["revision"], draft_revision=None,
                           base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                           schema="glimmer-adapter-receipt-v1", device="candle-cuda", cache_isolation=True, body_completed=True,
                           exact_base_reference=True, peft_parity=True, bf16_transfer="refused", request=placement) | change
            with patch.object(gate, "combination_replay", return_value=receipt):
                gate.combination_receipt("adapter", LINK, row("candle-cuda", "nvfp4", digest, mode=mode), base, None)
        replaced = dict(accepted=False, target_parity=False, whole_model_limits=WHOLE_MODEL)
        verify("mixed-bf16kv", **replaced)
        verify("mixed-nvfp4kv", accepted=True, target_parity=True)
        for change in (dict(accepted=True), dict(accepted=None), dict(target_parity=True), dict(whole_model_limits=None),
                       dict(whole_model_limits=WHOLE_MODEL | {"limits": "v1"}), dict(peft_parity=False), dict(cache_isolation=False),
                       dict(request=placement | {"layer_residency": "sequential"}), dict(request=placement | {"offload_policy": "sequential"})):
            with self.subTest(change), self.assertRaises(ValueError):
                verify("mixed-bf16kv", **replaced | change)
        for change in (replaced, dict(accepted=None, target_parity=True), dict(accepted=True, target_parity=True, whole_model_limits=WHOLE_MODEL)):
            with self.subTest(change), self.assertRaises(ValueError):
                verify("mixed-nvfp4kv", **change)

    def test_lora_on_bf16_and_int4_counts_only_beside_the_layer_check_of_its_component(self):
        from scripts.ci.glimmer_lora_layers import COMPONENTS
        self.assertEqual(len(COMPONENTS), 4)
        for (backend, build, mode) in COMPONENTS:
            digest, draft = self.document["adapters"][build]["digest"], build
            alone, combined = (row(backend, build, digest, tier, mode=mode) for tier in (None, draft))
            link = layer_of(backend, build, mode, digest)

            def select(rows, links, **others):
                return gate._select_layers({"layer_proofs": links} | others, {
                    (*(entry[key] for key in ("backend", "build", "mode", "draft", "adapter_digest")),): entry for entry in rows})
            with self.subTest(backend=backend, build=build):
                # One check serves both rows.
                self.assertEqual(list(select([alone, combined], [link]).values()), [link, link])
                stale = deepcopy(combined)
                stale["proofs"]["draft"]["source_sha"] = "b" * 40
                foreign, unnamed = deepcopy(link), deepcopy(link)
                foreign["request"].update(build="int4" if build == "bf16" else "bf16")
                unnamed["request"]["policy"] = "glimmer-adapter-native-gpu0-v1"
                for rows, links, message in (([alone], [], "missing layer check"), ([combined], [], "missing layer check"),
                                             ([alone], [link, link], "duplicate"), ([stale], [link], "another source"),
                                             ([alone], [link | dict(source_sha="b" * 40)], "another source"),
                                             ([alone], [foreign], "does not cover"), ([alone], [unnamed], "does not select"),
                                             ([alone], [layer()], "without native evidence"),
                                             ([alone], [link | dict(artifact_id=alone["proofs"]["adapter"]["artifact_id"])], "reused")):
                    with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                        select(rows, links)
                # The plain and the drafting row without an adapter need none, and neither does the same mode on the other backend.
                self.assertEqual(select([row(backend, build, mode=mode), row(backend, build, draft=draft, mode=mode)], []), {})
        for backend, mode in (("mlx", "w4a16-q4kv"), ("candle-cuda", "w4a8-q4kv"), ("mlx", "w4a8-bf16kv")):
            self.assertFalse(gate.layer_checked((backend, "int4", mode, None, self.adapter)))

    def test_no_mode_gets_in_through_the_layer_check_of_another(self):
        """NVFP4 and the four components, each alone and with a draft model, against every link."""
        from scripts.ci import glimmer_lora_layers_native, glimmer_nvfp4_lora_native
        from scripts.ci.glimmer_lora_layers import COMPONENTS
        nvfp4 = ("candle-cuda", "nvfp4", "mixed-bf16kv")
        links = {scope: layer_of(*scope, self.document["adapters"][scope[1]]["digest"]) for scope in COMPONENTS} | {nvfp4: layer()}

        def select(entry, chosen):
            return gate._select_layers({"layer_proofs": chosen}, {tuple(entry[key] for key in ("backend", "build", "mode", "draft", "adapter_digest")): entry})
        for scope in links:
            digest = self.document["adapters"][scope[1]]["digest"]
            for draft in (None, scope[1]):
                entry = row(*scope[:2], digest, draft, mode=scope[2])
                for other, link in links.items():
                    with self.subTest(scope=scope, draft=draft, link=other):
                        if other == scope:
                            self.assertEqual(list(select(entry, [link]).values()), [link])
                        else:
                            with self.assertRaisesRegex(ValueError, "without native evidence"):
                                select(entry, [link])
                # A link of the other kind that names this row's own build and mode.
                forged = deepcopy(layer() if scope != nvfp4 else links[next(iter(COMPONENTS))])
                forged["request"].update(dict(zip(("backend", "build", "mode"), scope)))
                with self.assertRaisesRegex(ValueError, "without native evidence" if scope != nvfp4 else "does not cover"):
                    select(entry, [forged])
                # Each row is replayed with the verifier of its own check.
                own, wrong = glimmer_lora_layers_native, glimmer_nvfp4_lora_native
                if scope == nvfp4:
                    own, wrong = wrong, own
                with (patch.object(own, "fetch_verified_receipt", side_effect=ValueError("own verifier")), patch.object(wrong, "fetch_verified_receipt") as unused,
                      self.assertRaisesRegex(ValueError, "own verifier")):
                    gate.layer_receipt(links[scope], entry, self.builds[scope[1]], dict(revision=SHA), None)
                unused.assert_not_called()

    def test_layer_check_of_bf16_and_int4_must_match_the_adapter_proof(self):
        from scripts.ci import glimmer_lora_layers_native as native
        backend, build_name, mode = "mlx", "int4", "w4a8-q4kv"
        build, target, source = self.builds[build_name], row(backend, build_name, self.adapter, mode=mode), dict(revision=SHA)
        references = dict(bf16_reference=dict(run_id=1), base_reference=dict(run_id=2), adapter_reference=dict(run_id=3))
        link = layer_of(backend, build_name, mode, self.adapter)
        logits = {case: f"{index}" * 64 for index, case in enumerate(("image", "long", "schema", "short", "tool", "video", "window"))}
        proof = dict(request=references, files={f"rows/target.{case}.logits.native.f32le": value for case, value in logits.items()})
        observed = dict(repo=build["repository"], revision=build["revision"], adapter_digest=self.adapter)

        def verify(seal="d" * 64, ordinary=proof, request=None, runtime=None, **change):
            receipt = dict(accepted=True, request=link["request"] | references | (request or {}), runtime=dict(fixture=observed | (runtime or {})),
                           report=dict(files=dict(fixture={f"{case}.logits": value for case, value in logits.items()}))) | change
            with patch.object(native, "fetch_verified_receipt", return_value=(receipt, seal)) as fetch:
                gate.layer_receipt(link, target, build, source, ordinary)
            fetch.assert_called_once_with({key: value for key, value in link.items() if key not in ("request", "receipt_sha256")}, link["request"], source)
        verify()
        for change in (dict(seal="e" * 64), dict(accepted=False), dict(accepted=1), dict(request=dict(backend="candle-cuda")), dict(request=dict(mode="w4a16-q4kv")),
                       dict(request=dict(adapter_digest="sha256:" + "0" * 64)), dict(request=dict(adapter_reference=dict(run_id=9))),
                       dict(runtime=dict(revision=SHA)), dict(runtime=dict(repo="x")), dict(runtime=dict(adapter_digest="sha256:" + "0" * 64))):
            with self.subTest(change), self.assertRaises(ValueError):
                verify(**change)
        for case in logits:
            files = proof["files"] | {f"rows/target.{case}.logits.native.f32le": "f" * 64}
            with self.assertRaisesRegex(ValueError, f"different logits, first {case}$"):
                verify(ordinary=proof | dict(files=files))

    def test_replaced_limits_of_bf16_and_int4_name_their_layer_check(self):
        from scripts.ci import glimmer_native as native
        from scripts.ci.glimmer_lora_layers import COMPONENTS
        for (backend, name, mode), component in COMPONENTS.items():
            base, digest = self.builds[name], self.document["adapters"][name]["digest"]
            for draft in (None, self.assistants[name]):
                receipt = dict(source_sha=SHA, run_id=31, run_attempt=2, backend=backend, build=name, mode=mode, adapter_digest=digest,
                               base_revision=base["revision"], draft_revision=draft and draft["revision"], schema="glimmer-adapter-receipt-v1",
                               base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"], device=gate.DEVICES[backend],
                               cache_isolation=True, body_completed=True, exact_base_reference=True, peft_parity=True, draft_parity=True, rollback=True,
                               bf16_transfer="refused" if name == "int4" else "qualified", transfer_parity=name != "int4",
                               request=dict(layer_residency="resident", offload_policy="sequential", policy="normal", pass_rules=dict(input="first", limits={
                                   part: LINK for part, valid in (("draft", draft), ("adapter", component.v3)) if valid})),
                               accepted=False, target_parity=False,
                               whole_model_limits=dict(limits=component.limits, verdict="replaced", requires="glimmer-lora-layers-v1"))

                def verify(**change):
                    with patch.object(gate, "combination_replay", return_value=receipt | change):
                        gate.combination_receipt("adapter", LINK, row(backend, name, digest, draft and name, mode=mode), base, draft)
                with self.subTest(backend=backend, build=name, draft=draft is not None):
                    verify()
                    named = receipt["request"]["pass_rules"]["limits"]
                    for limits in (None, {}, dict(adapter=LINK), dict(draft=LINK), dict(draft=LINK, adapter=LINK)):
                        if (limits or {}) != named:
                            with self.subTest(limits=limits), self.assertRaisesRegex(ValueError, "beside a layer check needs its v3"):
                                verify(request=receipt["request"] | dict(pass_rules=limits and dict(input="first", limits=limits)))
                    for change in (dict(accepted=True), dict(target_parity=True), dict(whole_model_limits=None), dict(whole_model_limits=native.WHOLE_MODEL),
                                   dict(accepted=True, target_parity=True, whole_model_limits=None), dict(peft_parity=False),
                                   dict(request=receipt["request"] | dict(layer_residency="sequential")),
                                   *((dict(draft_parity=False), dict(rollback=False)) if draft else ())):
                        with self.subTest(change), self.assertRaises(ValueError):
                            verify(**change)

    def test_lora_with_drafting_on_nvfp4_needs_the_layer_check_and_the_v3_draft_limits(self):
        from scripts.ci.glimmer_native import WHOLE_MODEL
        base, draft, digest = self.builds["nvfp4"], self.assistants["nvfp4"], self.document["adapters"]["nvfp4"]["digest"]

        def verify(limits=dict(draft=LINK), mode="mixed-bf16kv", **change):
            request = dict(layer_residency="resident", offload_policy="resident", policy="normal")
            if limits is not None:
                request["pass_rules"] = dict(input="first", limits=limits)
            receipt = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="candle-cuda", build="nvfp4", mode=mode, adapter_digest=digest,
                           base_revision=base["revision"], draft_revision=draft["revision"],
                           base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                           schema="glimmer-adapter-receipt-v1", device="candle-cuda", cache_isolation=True, body_completed=True,
                           exact_base_reference=True, peft_parity=True, bf16_transfer="refused", draft_parity=True, rollback=True,
                           accepted=False, target_parity=False, whole_model_limits=WHOLE_MODEL, request=request) | change
            with patch.object(gate, "combination_replay", return_value=receipt):
                gate.combination_receipt("adapter", LINK, row("candle-cuda", "nvfp4", digest, "nvfp4", mode=mode), base, draft)
        verify()
        for limits in (None, {}, dict(adapter=LINK), dict(draft=LINK, adapter=LINK)):
            with self.subTest(limits), self.assertRaisesRegex(ValueError, "v3 draft limits"):
                verify(limits)
        missing = "missing native Glimmer adapter acceptance"
        for change, message in ((dict(whole_model_limits=None), missing), (dict(whole_model_limits=WHOLE_MODEL | {"requires": "another-check"}), missing),
                                (dict(accepted=True), missing), (dict(target_parity=True), missing),
                                (dict(accepted=True, target_parity=True, whole_model_limits=None), missing), (dict(mode="mixed-nvfp4kv"), missing),
                                (dict(draft_parity=False), "missing draft parity"), (dict(rollback=False), "missing draft parity")):
            with self.subTest(change), self.assertRaisesRegex(ValueError, message):
                verify(**change)

    def test_only_mlx_q8_with_an_adapter_may_record_its_native_drift(self):
        from scripts.ci import glimmer_lora_layers_native as lora_layers
        from scripts.ci.glimmer_adapted_q8 import LIMITED
        for backend, build, adapter, draft in (("mlx", "mlx_q8", True, None), ("mlx", "mlx_q8", True, "bf16"), ("mlx", "mlx_q8", False, "bf16"),
                                               ("candle-cuda", "candle_q8", True, None), ("mlx", "bf16", True, None)):
            digest = self.document["adapters"]["bf16"]["digest"] if adapter else None
            target, base = row(backend, build, digest, draft), self.builds[build]
            kind = "adapter" if adapter else "draft"
            # BF16 with an adapter waits for its layer check.
            waiting = dict(accepted=False, target_parity=False, whole_model_limits=lora_layers.whole_model(target), request=dict(
                policy="normal", layer_residency="resident", pass_rules=dict(limits=dict(adapter=LINK)))) if build == "bf16" else {}

            def verify(**change):
                receipt = dict(source_sha=SHA, run_id=31, run_attempt=2, backend=backend, build=build, mode=target["mode"], adapter_digest=digest,
                               base_revision=base["revision"], draft_revision=draft and self.assistants[draft]["revision"],
                               base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                               schema=f"glimmer-{kind}-receipt-v1", device=gate.DEVICES[backend], cache_isolation=True, body_completed=True,
                               accepted=True, target_parity=True, exact_base_reference=True, peft_parity=True, bf16_transfer="qualified",
                               transfer_parity=True, draft_parity=True, rollback=True, request=dict(policy="normal")) | waiting | change
                with patch.object(gate, "combination_replay", return_value=receipt):
                    gate.combination_receipt(kind, LINK, target, base, draft and self.assistants[draft])
            moved = (build, adapter) == ("mlx_q8", True)
            verify(**(dict(q8_drift_limit=LIMITED) if moved else {}))
            wrong = [{}, dict(q8_drift_limit=LIMITED | dict(limits=dict(LIMITED["limits"], max_relative_rmse=.2))),
                     dict(q8_drift_limit=LIMITED | dict(limited="native")),
                     dict(q8_drift_limit=LIMITED | dict(limited=dict(LIMITED["limited"], projections=LIMITED["limited"]["taps"]))),
                     # The value of the first wording, which limited the FP32 output at every matrix.
                     dict(q8_drift_limit=dict(rule="glimmer-lora-q8-draft-rules-v1", limited="fp32-output-of-the-adapted-q8-reference",
                                              against="adapted-bf16-reference", native="recorded", limits=LIMITED["limits"]))]
            for change in wrong if moved else [dict(q8_drift_limit=LIMITED)]:
                with self.subTest((backend, build, adapter, draft, change)), self.assertRaisesRegex(ValueError, "wrong Q8 drift limit"):
                    verify(**change)

    def test_step_receipt_is_fetched_from_its_exact_run_plan_and_references(self):
        from scripts.ci import glimmer_quant_native as native
        link, build, source = step("w4a8-q4kv"), self.builds["int4"], dict(revision=SHA)
        link["request"].update(bf16_reference={}, quant_reference={})
        plan = dict(request=link["request"], model=dict(repo=build["repository"], revision=build["revision"]))
        raw = {"plan.json": native.canonical(plan)}
        names = native.components.step_check().row_names()
        rows = dict.fromkeys(names, "3" * 64)
        receipt = {"accepted": False, "comparison": {"rows": dict(rows)}}
        with patch.object(native, "plan_for_source", return_value=plan), \
                patch.object(gate, "artifact", return_value=(receipt, raw)) as fetch, \
                patch.object(gate.actions, "fetch", return_value="1" * 64), patch.object(gate.oracle, "fetch", return_value="2" * 64), \
                patch.object(native, "verify_step_receipt") as verify:
            gate.step_receipt(link, build, source, rows, [])
            fetch.assert_called_once_with(link, gate.REAL, f"glimmer-w4a8-components-{SHA}", "diagnostic.json", ("plan.json",))
            verify.assert_called_once_with(plan, receipt, 91, 2, dict(
                quant_reference_receipt_sha256="2" * 64, bf16_reference_receipt_sha256="1" * 64))
            # The message names the first differing matrix in case and matrix order.
            for bad in ((names[-1],), ("window.tap37.native.f32le", names[-1]), (names[0], "window.tap37.native.f32le")):
                receipt["comparison"]["rows"] = rows | dict.fromkeys(reversed(bad), "4" * 64)
                with self.assertRaisesRegex(ValueError, f"different whole-model rows, first {bad[0]}$"):
                    gate.step_receipt(link, build, source, rows, [])
            receipt["comparison"]["rows"] = rows
            mlx = step("w4a8-q4kv", "mlx")
            mlx["request"].update(bf16_reference={}, quant_reference={})
            plan["request"] = mlx["request"]
            raw["plan.json"] = native.canonical(plan)
            receipt["whole_model_misses"] = [dict(case="tool", row=0)]
            gate.step_receipt(mlx, build, source, rows, [dict(case="tool", row=0)])
            for misses in ([], [dict(case="tool", row=1)]):
                with self.assertRaisesRegex(ValueError, "list different whole-model misses"):
                    gate.step_receipt(mlx, build, source, rows, misses)
            self.assertEqual(fetch.call_args.args[2], f"glimmer-mlx-w4a8-steps-{SHA}")
            direct = step("w4a16-q4kv", "mlx")
            direct["request"].update(bf16_reference={}, quant_reference={})
            plan["request"], plain = direct["request"], plan["request"]
            raw["plan.json"] = native.canonical(plan)
            gate.step_receipt(direct, build, source, rows, [dict(case="tool", row=0)])
            with self.assertRaisesRegex(ValueError, "the W4A16 step run and the native proof list different"):
                gate.step_receipt(direct, build, source, rows, [])
            with self.assertRaisesRegex(ValueError, "the W4A16 step run and the native proof have different whole-model rows"):
                gate.step_receipt(direct, build, source, dict.fromkeys(rows, "f" * 64), [dict(case="tool", row=0)])
            plan["request"] = plain
            raw["plan.json"] = native.canonical(plan)
            raw["plan.json"] += b" "
            with self.assertRaisesRegex(ValueError, "another plan"):
                gate.step_receipt(link, build, source, rows, [])
            with self.assertRaisesRegex(ValueError, "step check base"):
                gate.step_receipt(link, self.builds["nvfp4"], source, rows, [])

    def test_candidate_replays_only_proposed_rows_and_any_supplied_memory(self):
        target = row("mlx", "int4", self.adapter, "int4")
        memory_link = target["proofs"].pop("memory")
        target["proofs"]["adapter"] = target["proofs"]["draft"]
        source, links = dict(revision=SHA, tree="c"*40), older_mac([target])
        with TemporaryDirectory() as folder, patch("scripts.ci.model_inference_proofs.repository_identity",
                return_value=source), patch.object(gate, "check_revision", return_value=source) as check, \
                patch.object(gate, "native_receipt") as native, patch.object(gate, "memory_receipt") as memory, \
                patch.object(gate, "combination_receipt") as paired, patch.object(gate, "step_receipt"), \
                patch.object(gate, "attention_receipt"), patch.object(gate, "layer_receipt"):
            path = Path(folder) / "candidate.json"
            def verify():
                path.write_text(json.dumps(self.document | {"qualifications": [target], "older_mac_proofs": links, "step_proofs": steps_of([target]),
                                             "attention_proofs": attention_of([target]), "layer_proofs": layers_of([target])}), encoding="utf-8")
                return gate.verify_candidate(SHA, path)
            self.assertEqual(verify(), {"source": source, "candidate_sha256": release.file_sha(path),
                                        "verified_rows": [target], "verified_steps": steps_of([target]), "verified_attention": attention_of([target]), "verified_older_mac": links,
                                        "verified_layers": layers_of([target])})
            check.assert_called_once_with(SHA)
            self.assertEqual([call.args for call in native.call_args_list], [
                (target["proofs"]["native"], target, self.builds["int4"], source),
                (links[0], target, self.builds["int4"], source, "applegpu_g16s")])
            self.assertEqual([args.args[0] for args in paired.call_args_list], ["adapter", "draft"])
            memory.assert_not_called()
            for online in (False, True):
                with self.assertRaisesRegex(ValueError, "missing qualification"):
                    gate.validate(self.document | {"qualifications": [target], "older_mac_proofs": links, "step_proofs": steps_of([target]),
                                             "attention_proofs": attention_of([target]), "layer_proofs": layers_of([target])},
                                  self.builds, self.assistants, online=online)
            target["proofs"]["memory"] = memory_link
            verify()
            memory.assert_called_once_with(memory_link, target, self.builds["int4"], self.assistants["int4"])
            with self.assertRaisesRegex(ValueError, "unqualified"):
                gate.validate(self.document | {"qualifications": [target], "older_mac_proofs": links, "step_proofs": steps_of([target]),
                                             "attention_proofs": attention_of([target]), "layer_proofs": layers_of([target])},
                              self.builds, self.assistants, online=True)
            memory.side_effect = ValueError("unverified anchors")
            with self.assertRaisesRegex(ValueError, "unverified anchors"):
                verify()

    def test_every_mlx_build_needs_its_own_receipt_with_the_kernels_of_an_older_mac(self):
        bf16, q8 = row("mlx", "bf16"), row("mlx", "mlx_q8")
        cuda = row("candle-cuda", "candle_q8")
        links = older_mac([bf16, q8])
        def check(rows, value):
            return gate._select_older(self.document | ({} if value is None else {"older_mac_proofs": value}),
                                      {(entry["backend"], entry["build"], entry["mode"], None, None): entry for entry in rows})
        self.assertEqual(list(check([bf16, q8, cuda], links).values()), links)
        self.assertEqual(check([cuda], None), {})
        adapted = row("mlx", "mlx_q8", self.document["adapters"]["bf16"]["digest"])
        both = older_mac([adapted])
        def check_adapted(value):
            return gate._select_older(self.document | {"older_mac_proofs": value}, {
                ("mlx", "mlx_q8", adapted["mode"], None, adapted["adapter_digest"]): adapted})
        self.assertEqual(list(check_adapted(both).values()), both)
        for value, message in ((both[:1], "missing older Mac receipt for mlx_q8 native-bf16kv adapter"),
                               ([*both, both[1]], "duplicate"), ([both[0], both[1] | {"proof": "draft"}], "unknown older Mac proof"),
                               ([both[0], both[1] | {"source_sha": "b" * 40}], "another source"),
                               ([both[0], both[1] | {"artifact_id": both[0]["artifact_id"]}], "reused")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check_adapted(value)
        with self.assertRaisesRegex(ValueError, "without native evidence"):
            check([bf16, q8], [*links, both[1]])
        def changed(**fields):
            return [links[0], deepcopy(links[1]) | fields]
        def requested(**fields):
            return changed(request=links[1]["request"] | fields)
        for value, message in ((None, "missing older Mac receipt for bf16"), (links[:1], "missing older Mac receipt for mlx_q8"),
                               (links[1:], "missing older Mac receipt for bf16"), ({}, "older Mac inventory"),
                               ([*links, links[0]], "duplicate"), ([links[0], q8["proofs"]["native"]], "cannot replace each other"),
                               (requested(policy="glimmer-quant-native-mlx-nax-q8-resident-v3"), "cannot replace each other"),
                               (requested(build="int4", mode="w4a8-q4kv"), "without native evidence"),
                               (requested(quant_reference=dict(run_id=5)), "other references"),
                               (requested(bf16_reference=dict(run_id=5)), "other references"),
                               (changed(source_sha="b" * 40), "another source"), (changed(artifact_id=41), "reused"),
                               (changed(artifact_id=links[0]["artifact_id"]), "reused"),
                               (changed(receipt_sha256=None), "receipt seal")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                check([bf16, q8], value)

    def test_candidate_refuses_missing_or_reused_evidence_and_drift(self):
        target = row("mlx", "bf16", self.document["adapters"]["bf16"]["digest"])
        del target["proofs"]["memory"]
        with TemporaryDirectory() as folder, patch("scripts.ci.model_inference_proofs.repository_identity",
                return_value={"revision":SHA}) as current, patch.object(gate, "check_revision") as check, \
                patch.object(gate, "native_receipt") as native, patch.object(gate, "combination_receipt"), patch.object(gate, "layer_receipt"), \
                patch.object(gate, "attention_receipt"):
            path = Path(folder) / "candidate.json"
            def verify(rows, **changes):
                path.write_text(json.dumps(dict(
                    self.document, qualifications=rows, older_mac_proofs=older_mac([target]),
                    **dict(dict(layer_proofs=layers_of(rows), attention_proofs=attention_of(rows)), **changes))), encoding="utf-8")
                return gate.verify_candidate(SHA, path)
            for changes in (dict(base_manifest_sha256="0"*64), dict(schema_version=True), dict(adapters={})):
                with self.assertRaisesRegex(ValueError, "inventory"):
                    verify([target], **changes)
            for rows in ([], [target, target], [dict(target, proofs={})],
                         [dict(target, proofs={"native": LINK})]):
                with self.assertRaises(ValueError):
                    verify(rows)
            check.assert_not_called()
            check.side_effect = ValueError("wrong producer")
            with self.assertRaisesRegex(ValueError, "wrong producer"):
                verify([target])
            native.assert_not_called()
            check.side_effect = None
            other = dict(target, backend="candle-cuda")
            with self.assertRaisesRegex(ValueError, "reused"):
                verify([target, other])
            native.side_effect = lambda *_: path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "changed during"):
                verify([target])
            current.side_effect = ValueError("wrong checkout")
            with self.assertRaisesRegex(ValueError, "wrong checkout"):
                verify([target])

    def test_prepublication_gate_on_candidate_and_final_only_when_selected(self):
        with patch.object(cut_release, "_git", return_value=SHA):
            for plan in (cut_release.plan_release(TAG, glimmer=True),
                         cut_release.plan_promote(TAG+"-rc.1", TAG, SHA, glimmer=True)):
                self.assertIn("glimmer_qualification.py", str(plan[0]))
                self.assertIn(SHA, str(plan[0]))
            self.assertNotIn("glimmer_qualification.py", str(cut_release.plan_release(TAG)))
        with patch("scripts.ci.model_inference_proofs.repository_identity", return_value={"revision": SHA}), \
             patch.object(gate, "inventory", return_value=(self.document | {"qualifications":[]},
                                                          self.builds, self.assistants, self.seals)), \
             self.assertRaisesRegex(ValueError, "unqualified"):
            gate.verify_release(SHA)

    def test_release_rejects_proof_source_drift(self):
        with patch.object(closure.subprocess, "run", side_effect=[None, subprocess.CalledProcessError(1, "git")]) as git:
            with self.assertRaises(subprocess.CalledProcessError):
                gate.check_revision(SHA)
            paths = git.call_args.args[0]
            self.assertEqual(set(paths[paths.index("--") + 1:]), {
                "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo", "vendor", "crates",
                ".github", "scripts", "tests/fixtures", release.OFFICIAL, release.DRAFTS, release.SUPPLEMENT,
            })
        with self.assertRaises(ValueError):
            gate.check_revision("HEAD")
        source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=ROOT, text=True).strip()
        self.assertEqual(gate.check_revision(source), {"revision": source, "tree": tree})

    def test_shared_proof_source_rejects_kernel_guard_and_build_changes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def git(*args):
                return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                                                "-c", "commit.gpgsign=false", "-c", "core.hooksPath=unused", *args],
                                               cwd=root, text=True).strip()
            git("init", "--quiet")
            git("commit", "--allow-empty", "-m", "source")
            for name in (release.EVIDENCE, "crates/kernels/src/lib.rs", "scripts/media_campaign_supervisor.py",
                         "Cargo.toml", "vendor/kernel/src/lib.rs"):
                previous = git("rev-parse", "HEAD")
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(b"changed")
                git("add", "--force", name)
                git("commit", "-m", name)
                if name == release.EVIDENCE:
                    self.assertEqual(closure.source_identity(previous, root)["revision"], previous)
                else:
                    with self.subTest(path=name), self.assertRaises(subprocess.CalledProcessError):
                        closure.source_identity(previous, root)

    def test_bf16_raw_replay_refuses_altered_producer_evidence(self):
        from scripts.ci import model_inference_proofs as native
        source = dict(revision=SHA, tree="c"*40)
        request = dict(LINK, native_sha=SHA)
        slot = {k:self.builds["bf16"][k] for k in ("repository", "revision", "subfolder")}
        slot["status"] = "hub_content_verified"
        case = dict(actual_devices=["mlx-metal"], hub_snapshots={"GLIMMER_BF16_DIR":slot},
                    source_file_sha256=release.file_sha(ROOT / release.PROBE))
        receipt = dict(source=source, glimmer_reference=request, resource_policy={"backend":"darwin-mlx"}, cases=[case])
        case["build_preparation"] = app.PREPARED
        body = "\n".join(app.lines()).encode()
        raw = {"receipt.json":json.dumps(receipt).encode(), "00000/body.stdout.log":body, "00000/body.stderr.log":b""}
        def verify():
            gate.native_receipt(LINK, row("mlx","bf16"), self.builds["bf16"], source)
        def verify_raw(out, _root, _request, expected, _rows, backend):
            self.assertEqual((backend, expected), ("mlx", SHA))
            if (out / "00000/body.stdout.log").read_bytes() == b"altered":
                raise ValueError("altered body")
            return {"accepted_model_run":True}
        with patch.object(gate, "artifact", return_value=(receipt, raw)), \
                patch.object(gate.actions, "api", return_value=dict(path=gate.actions.WORKFLOW)), \
                patch.object(gate.actions,"verify_ancestry"), patch.object(gate.actions,"fetch",return_value=LINK["receipt_sha256"]), \
                patch.object(native,"load_registry",return_value=()), patch.object(native,"select",return_value=[dict(app.AppBuild.row, source=release.PROBE)]), \
                patch.object(native,"verify_artifacts",side_effect=verify_raw) as replay:
            verify()
            replay.assert_called_once()
            raw["00000/body.stdout.log"] = body.replace(b"26.2", b"15.0")
            with self.assertRaisesRegex(ValueError, "app's build"):
                verify()
            raw["00000/body.stdout.log"] = body
            slot["revision"] = "wrong"
            with self.assertRaisesRegex(ValueError, "BF16 acceptance"):
                verify()
            raw["00000/body.stdout.log"] = b"altered"
            with self.assertRaisesRegex(ValueError, "altered body"):
                verify()

    def test_the_old_bf16_workflow_cannot_supply_older_kernels(self):
        with patch.object(gate.actions, "api", return_value=dict(path=gate.actions.WORKFLOW)), \
                self.assertRaisesRegex(ValueError, "only the profile with v2 limits"):
            gate.native_receipt(LINK, row("mlx", "bf16"), self.builds["bf16"], dict(revision=SHA), "applegpu_g16s")

    def test_cuda_bf16_replay_preserves_explicit_configuration(self):
        from scripts.ci import model_inference_proofs as native
        from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
        source = dict(revision=SHA, tree="c" * 40)
        reference = dict(LINK, native_sha=SHA)
        slot = {k: self.builds["bf16"][k] for k in ("repository", "revision", "subfolder")}
        slot["status"] = "hub_content_verified"
        case = dict(actual_devices=["candle-cuda"], hub_snapshots={"GLIMMER_BF16_DIR": slot},
                    source_file_sha256=release.file_sha(ROOT / release.PROBE))
        configuration = "source-fixed-candle-cuda"
        receipt = dict(source=source, glimmer_reference=reference,
                       resource_policy={"backend": "windows-cuda", "cudaDeviceUuid": next(iter(REGISTERED_CUDA_CARDS))},
                       request_configuration=configuration, cases=[case])
        raw = {"receipt.json": json.dumps(receipt).encode()}
        with patch.object(gate, "artifact", return_value=(receipt, raw)), \
                patch.object(gate.actions, "api", return_value=dict(path=gate.actions.WORKFLOW)), \
                patch.object(gate.actions, "verify_ancestry"), \
                patch.object(gate.actions, "fetch", return_value=LINK["receipt_sha256"]), \
                patch.object(native, "load_registry", return_value=()), \
                patch.object(native, "select", return_value=[{"source": release.PROBE, "backend": "candle-cuda"}]) as select, \
                patch.object(native, "verify_artifacts", return_value={"accepted_model_run": True}) as replay:
            gate.native_receipt(LINK, row("candle-cuda", "bf16"), self.builds["bf16"], source)
            select.assert_called_once_with((), gate.actions.PROOFS["candle-cuda"], "candle-cuda", configuration)
            self.assertEqual(replay.call_args.args[2]["configuration"], configuration)

    def test_exact_packed_replay_uses_both_references_and_producer_verifier(self):
        from scripts.ci import glimmer_quant_native as native
        target = row("mlx", "mlx_q8")
        link = target["proofs"]["native"]
        link["request"].update(bf16_reference={}, quant_reference={})
        build = self.builds["mlx_q8"]
        plan = {"request":link["request"], "model":{"repo":build["repository"], "revision":build["revision"]}}
        def fetched(_link, out, *_):
            app.publish(out)
            return replay.return_value
        def verify():
            gate.native_receipt(link, target, build, {"revision":SHA})
        with patch.object(native, "plan_for_source", return_value=plan), patch.object(gate.actions,"fetch") as bf16, \
                patch.object(gate.oracle, "fetch") as oracle, patch.object(native,"fetch",return_value=link["receipt_sha256"]) as replay:
            replay.side_effect = fetched
            verify()
            bf16.assert_called_once()
            oracle.assert_called_once()
            replay.assert_called_once()
            replay.return_value = "0"*64
            with self.assertRaisesRegex(ValueError, "digest"):
                verify()
            with self.assertRaisesRegex(ValueError, "cannot replace each other"):
                gate.native_receipt(link, target, build, {"revision":SHA}, "applegpu_g16s")
            normal = link["request"]
            link["request"] = plan["request"] = older_mac([target])[0]["request"]
            with self.assertRaisesRegex(ValueError, "cannot replace each other"):
                verify()
            def with_older_kernels(_link, out, *_):
                self.assertIn(link["request"]["policy"], native.POLICIES)
                app.publish(out, body, request=link["request"])
                return link["receipt_sha256"]
            replay.side_effect = with_older_kernels
            body = "\n".join(app.lines(architecture="applegpu_g16s"))
            gate.native_receipt(link, target, build, {"revision":SHA}, "applegpu_g16s")
            self.assertNotIn(link["request"]["policy"], native.POLICIES)
            body = "\n".join(app.lines())  # Another path ran than the policy names.
            with self.assertRaisesRegex(ValueError, "exactly one"):
                gate.native_receipt(link, target, build, {"revision":SHA}, "applegpu_g16s")
            link["request"] = plan["request"] = normal
            replay.side_effect = ValueError("altered matrix")
            with self.assertRaisesRegex(ValueError, "altered matrix"):
                verify()
            link["request"]["mode"] = "other"
            with self.assertRaisesRegex(ValueError, "selection"):
                verify()

    def test_packed_replay_returns_the_row_digests_of_the_step_checked_modes_only(self):
        from scripts.ci import glimmer_quant_native as native
        names = native.components.step_check().row_names()
        files = {"plan.json": "0"} | {"rows/" + name: str(i) for i, name in enumerate(reversed(names))} | {"rows/native.json": "0"}
        for backend, mode, returned in (("candle-cuda", "w4a8-q4kv", True), ("candle-cuda", "w4a8-bf16kv", True),
                                        ("mlx", "w4a8-q4kv", True), ("mlx", "w4a8-bf16kv", True),
                                        ("mlx", "w4a16-q4kv", True), ("mlx", "w4a16-bf16kv", True),
                                        ("candle-cuda", "w4a16-q4kv", False), ("candle-cuda", "w4a16-bf16kv", False)):
            target, build = row(backend, "int4", mode=mode), self.builds["int4"]
            link = target["proofs"]["native"]
            link["request"].update(bf16_reference={}, quant_reference={})
            plan = dict(request=link["request"], model=dict(repo=build["repository"], revision=build["revision"]))
            def fetch(_link, out, *_):
                app.publish(out, files=files, result=dict(whole_model_misses=["miss"]))
                return link["receipt_sha256"]
            with self.subTest(backend=backend, mode=mode), patch.object(native, "plan_for_source", return_value=plan), \
                    patch.object(gate.actions, "fetch"), patch.object(gate.oracle, "fetch"), \
                    patch.object(native, "fetch", side_effect=fetch):
                result = gate.native_receipt(link, target, build, dict(revision=SHA))
                self.assertEqual(result, ({name: files["rows/" + name] for name in names}, ["miss"]) if returned else None)
                if returned:
                    self.assertEqual(list(result[0]), names)

    def test_combination_refuses_missing_raw_replay_or_swapped_receipt(self):
        for kind in ("adapter", "draft"):
            with patch.object(gate.importlib,"import_module", side_effect=ModuleNotFoundError), self.assertRaisesRegex(ValueError, "verifier"):
                gate.combination_replay(kind, LINK)
            def producer(coordinate, directory):
                directory.mkdir()
                (directory / "receipt.json").write_bytes(b"{}")
                return {"accepted": True}
            with patch.object(gate.importlib,"import_module",return_value=SimpleNamespace(fetch_verified_receipt=producer)), \
                    self.assertRaisesRegex(ValueError, "seal"):
                gate.combination_replay(kind, LINK | {"receipt_sha256":controller.sha256(b"{}")})

    def test_adapter_needs_separate_exact_base_parity_and_explicit_transfer_decision(self):
        target = row("mlx", "int4", self.adapter, mode="w4a8-bf16kv")
        base = self.builds["int4"]
        proof = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="mlx", build="int4", mode="w4a8-bf16kv",
                     adapter_digest=self.adapter, base_revision=base["revision"], draft_revision=None,
                     base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                     schema="glimmer-adapter-receipt-v1", accepted=True, device="mlx-metal",
                     target_parity=True, cache_isolation=True, body_completed=True,
                     exact_base_reference=True, peft_parity=True, bf16_transfer="refused", request=dict(policy="normal"))
        def verify(receipt):
            with patch.object(gate, "combination_replay", return_value=receipt):
                gate.combination_receipt("adapter", LINK, target, base, None)
        verify(proof)
        for bad in (dict(exact_base_reference=False), dict(bf16_transfer="qualified", transfer_parity=True),
                    dict(schema="glimmer-draft-receipt-v1"),
                    dict(cache_isolation=False), dict(device="cpu"), dict(draft_revision=SHA), dict(source_sha="b"*40)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(proof | bad)

    def test_paired_proof_requires_both_results_from_either_producer(self):
        from scripts.ci.glimmer_adapted_q8 import LIMITED
        base, draft = self.builds["mlx_q8"], self.assistants["bf16"]
        target = row("mlx", "mlx_q8", self.document["adapters"]["bf16"]["digest"], "bf16")
        proof = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="mlx", build="mlx_q8", mode=target["mode"],
                     adapter_digest=target["adapter_digest"], base_revision=base["revision"],
                     draft_revision=draft["revision"], accepted=True, device="mlx-metal",
                     base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                     target_parity=True, cache_isolation=True, body_completed=True, rollback=True, draft_parity=True,
                     exact_base_reference=True, peft_parity=True, bf16_transfer="qualified", transfer_parity=True,
                     q8_drift_limit=LIMITED, request=dict(policy="normal"))
        def verify(kind, receipt):
            with patch.object(gate, "combination_replay", return_value=receipt):
                gate.combination_receipt(kind, LINK, target, base, draft)
        for kind in ("adapter", "draft"):
            for producer in ("adapter", "draft"):
                receipt = dict(proof, schema=f"glimmer-{producer}-receipt-v1")
                verify(kind, receipt)
                for field in ("adapter_digest", "draft_revision", "exact_base_reference", "peft_parity",
                              "transfer_parity", "draft_parity", "rollback", "target_parity", "cache_isolation",
                              "body_completed", "accepted", "schema"):
                    with self.subTest(kind=kind, producer=producer, field=field), self.assertRaises(ValueError):
                        verify(kind, receipt | {field: None})
                with self.assertRaises(ValueError):
                    verify(kind, receipt | {"bf16_transfer": "refused"})
        older = "glimmer-adapter-native-mlx-nax-applegpu_g16s-q8-resident-v1"
        for policy, architecture in ((older, None), ("normal", "applegpu_g16s")):
            with patch.object(gate, "combination_replay", return_value=dict(proof, schema="glimmer-adapter-receipt-v1", request=dict(policy=policy))), \
                    self.assertRaisesRegex(ValueError, "cannot replace each other"):
                gate.combination_receipt("adapter", LINK, target, base, draft, architecture)
        target = row("mlx", "mlx_q8", draft="bf16")
        standalone = dict(proof, adapter_digest=None, q8_drift_limit=None, schema="glimmer-draft-receipt-v1")
        verify("draft", standalone)
        with self.assertRaises(ValueError):
            verify("draft", standalone | {"schema": "glimmer-adapter-receipt-v1"})

    def test_a_candle_w4a8_drafting_proof_counts_only_beside_the_step_receipt(self):
        from scripts.ci import glimmer_quant_native as native
        names = native.components.step_check().row_names()
        base, draft, mode = self.builds["int4"], self.assistants["int4"], "w4a8-q4kv"
        target, link = row("candle-cuda", "int4", draft="int4", mode=mode), step(mode)
        link["request"].update(quant_reference=dict(run_id=1), bf16_reference=dict(run_id=2))
        proof = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="candle-cuda", build="int4", mode=mode, adapter_digest=None,
                     base_revision=base["revision"], draft_revision=draft["revision"], schema="glimmer-draft-receipt-v1",
                     base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"], device=gate.DEVICES["candle-cuda"],
                     accepted=False, target_parity=False, whole_model_limits=native.WHOLE_MODEL, cache_isolation=True, body_completed=True,
                     rollback=True, draft_parity=True, result=dict(target=dict(whole_model_misses=["miss"])), files={"rows/target." + name: "3" * 64 for name in names},
                     request=dict(policy="normal", base_reference=dict(run_id=1), bf16_reference=dict(run_id=2),
                                  layer_residency="resident", offload_policy="resident"))

        def verify(receipt, step=link, target=target):
            with patch.object(gate, "combination_replay", return_value=receipt):
                return gate.combination_receipt("draft", LINK, target, base, draft, step=step)
        verify(proof)
        accepted = {k: v for k, v in proof.items() if k != "whole_model_limits"} | dict(accepted=True, target_parity=True)
        for bad in (accepted, proof | dict(accepted=True), proof | dict(target_parity=True), proof | dict(whole_model_limits=None),
                    proof | dict(whole_model_limits=native.WHOLE_MODEL | dict(requires="glimmer-w4a8-steps-v1"))):
            with self.assertRaisesRegex(ValueError, "missing native Glimmer draft acceptance"):
                verify(bad)
        for bad, message in ((dict(base_reference=dict(run_id=9)), "other references"), (dict(bf16_reference=dict(run_id=9)), "other references"),
                             (dict(layer_residency="sequential"), "must be resident"), (dict(offload_policy="sequential"), "must be resident")):
            with self.assertRaisesRegex(ValueError, message):
                verify(proof | dict(request=proof["request"] | bad))
        with self.assertRaisesRegex(ValueError, "draft parity"):
            verify(proof | dict(draft_parity=False))
        # Without a step link, a proof that waits for one never counts.
        with self.assertRaisesRegex(ValueError, "missing native Glimmer draft acceptance"):
            verify(proof, None)
        verify(accepted, None)
        # The MLX W4A16 drafting proof names the rule of its own mode.
        plain = row("mlx", "int4", draft="int4", mode="w4a16-q4kv")
        direct = proof | dict(backend="mlx", mode="w4a16-q4kv", device=gate.DEVICES["mlx"], whole_model_limits=native.whole_model(plain))
        verify(direct, target=plain)
        self.assertEqual(direct["whole_model_limits"]["requires"], "glimmer-w4a16-steps-v1")
        with self.assertRaisesRegex(ValueError, "missing native Glimmer draft acceptance"):
            verify(direct | dict(whole_model_limits=native.WHOLE_MODEL), target=plain)
        with self.assertRaisesRegex(ValueError, "the W4A16 step receipt used other references"):
            verify(direct | dict(request=proof["request"] | dict(base_reference=dict(run_id=9))), target=plain)
        # The step receipt must come from the drafting proof's source and show its exact target rows.
        rows = {("candle-cuda", "int4", mode, None, None): row("candle-cuda", "int4", mode=mode),
                ("candle-cuda", "int4", mode, "int4", None): target}
        for entry in rows.values():
            entry["proofs"]["native"]["request"].update(quant_reference=dict(run_id=1), bf16_reference=dict(run_id=2))
            del entry["proofs"]["memory"]  # Both rows of this fixture name one artifact.
        doc = dict(step_proofs=[link])
        steps = gate._select_steps(doc, rows, {})
        moved = deepcopy(rows)
        moved[("candle-cuda", "int4", mode, "int4", None)]["proofs"]["draft"]["source_sha"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "another source than the drafting proof"):
            gate._select_steps(doc, moved, {})
        with patch.object(gate, "check_revision", return_value=dict(revision=SHA)), patch.object(gate, "native_receipt", return_value=({}, [])), \
                patch.object(gate, "memory_receipt"), patch.object(gate, "combination_replay", return_value=proof), \
                patch.object(gate, "step_receipt") as replay:
            gate._replay(rows, self.builds, self.assistants, steps, {}, {}, {})
        self.assertEqual(replay.call_args_list[-1].args, (link, base, dict(revision=SHA), dict.fromkeys(names, "3" * 64), ["miss"]))
        self.assertEqual(replay.call_count, 2)
        # Every other drafting proof, and every combined one, keeps its limits.
        others = [("mlx", "int4", "w4a16-q4kv", "int4", "sha256:x"), ("candle-cuda", "int4", "w4a16-bf16kv", "int4", None), ("mlx", "mlx_q8", gate.ORIGINAL, "bf16", None), ("mlx", "bf16", gate.ORIGINAL, "bf16", None),
                  ("candle-cuda", "int4", "w4a16-q4kv", "int4", None), ("candle-cuda", "bf16", gate.ORIGINAL, "bf16", None),
                  ("candle-cuda", "candle_q8", "w8a16-bf16kv", "bf16", None), ("candle-cuda", "nvfp4", "mixed-bf16kv", "nvfp4", None),
                  ("candle-cuda", "int4", mode, "int4", "sha256:x"), ("mlx", "int4", mode, "int4", "sha256:x"), ("candle-cuda", "int4", mode, None, None)]
        for backend in gate.DEVICES:
            self.assertTrue(gate.drafting_step_checked((backend, "int4", mode, "int4", None)))
        for name in ("w4a16-q4kv", "w4a16-bf16kv"):
            self.assertTrue(gate.drafting_step_checked(("mlx", "int4", name, "int4", None)))
        self.assertEqual([identity for identity in others if gate.drafting_step_checked(identity)], [])

    def test_successful_workflow_and_exact_archive_receipt_required(self):
        raw = b'{"accepted":true}'
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as zipped:
            zipped.writestr("receipt.json", raw)
        digest = controller.sha256(data.getvalue())
        link = dict(LINK, artifact_sha256=digest, receipt_sha256=controller.sha256(raw))
        run = dict(id=31, run_attempt=2, head_sha=SHA, event="workflow_dispatch", path=gate.REAL,
                   status="completed", conclusion="success", head_repository=dict(full_name="SceneWorks/inference"))
        artifact = dict(id=41, name="glimmer-test-31-2", expired=False, digest="sha256:" + digest,
                        workflow_run=dict(id=31, head_sha=SHA))
        def check(metadata=run, item=artifact, body=data.getvalue(), coordinate=link):
            with patch.object(gate.actions, "api", side_effect=[metadata, item, body]):
                return gate.artifact(coordinate, gate.REAL, "glimmer-test", "receipt.json")
        self.assertTrue(check()[0]["accepted"])
        for changes in (dict(metadata=run | {"conclusion": "cancelled"}), dict(item=artifact | {"expired": True}),
                        dict(body=b"tampered"), dict(coordinate=LINK | {"artifact_sha256": digest})):
            with self.assertRaises(ValueError):
                check(**changes)

    def test_tag_bundle_must_contain_exact_probe_and_peft_bytes(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            bundle = output / "bundle"
            bundle.mkdir()
            files = {release.OFFICIAL: b"model", **self.seals}
            def verify():
                archive = bundle / f"{TAG}.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    for name, content in files.items():
                        info = tarfile.TarInfo(f"inference-{TAG}/{name}")
                        info.size = len(content)
                        tar.addfile(info, io.BytesIO(content))
                for suffix in (".spdx.json", ".model-licenses.json"):
                    (bundle / (TAG + suffix)).write_bytes(b"{}")
                assets = [dict(name=p.name, bytes=p.stat().st_size, sha256=release.file_sha(p),
                               kind="source-tar-gzip" if p == archive else "metadata") for p in bundle.glob("runtime-*")
                          if p.name != "runtime-manifest.json"]
                (bundle / "SHA256SUMS").write_text("".join(f"{a['sha256']}  {a['name']}\n" for a in assets), encoding="utf-8")
                controller.write_json(bundle / "runtime-manifest.json",
                                      dict(release=dict(tag=TAG, revision=SHA, dirty=False), artifacts=assets))
                with patch.object(controller, "unpack_ci_bundle", return_value={}):
                    controller.verify_bundle(output, TAG, SHA, TAG+"-rc.0", "final", b"model",
                                             manifest_name=Path(release.OFFICIAL).name, sealed_files=self.seals)
            verify()
            files[release.PEFT + "/int4/adapter_model.safetensors"] = b"swapped"
            with self.assertRaisesRegex(ValueError, "input differs"):
                verify()
            files.update(self.seals)
            del files[release.PROBE]
            with self.assertRaisesRegex(ValueError, "missing tagged"):
                verify()

    def test_strict_multimodal_continuation_and_observed_accelerator(self):
        for backend in ("mlx", "candle"):
            with patch.object(release, "inventory", return_value=self.empty):
                builds, _ = release.prepare(ROOT, backend, online=False)
            hw = dict(guard={"exit": 0}, windows_process_memory=dict(dedicated_peak_bytes=121),
                      device=dict(uuid="GPU-1"))
            device = (dict(backend="mlx", device="metal", active_bytes=1, peak_bytes=4) if backend == "mlx" else
                      dict(backend="candle-cuda", device="cuda:0", uuid="GPU-1", compute_capability=[12, 0]))
            for build in builds.values():
                rows = release.files_by_name(build["files"])
                adapter = build["adapter"]
                loaded = dict(adapter_digest=adapter["digest"], config_sha256=adapter["files"][0]["sha256"],
                              weights_sha256=adapter["files"][1]["sha256"], base_config_sha256=rows["config.json"]["sha256"],
                              base_model_name_or_path=build["repository"], mapped_projection_count=8) if adapter else None
                storage = (("glimmer-int4-w4a8" if backend == "mlx" else "glimmer_int4") if adapter else
                           ("mlx_q8" if backend == "mlx" else "ggml"))
                load = dict(repository=build["repository"], revision=build["revision"], config_sha256=rows["config.json"]["sha256"],
                            fallbacks=[], cuda_graphs=None if backend == "mlx" else False,
                            projection=dict(kind=storage, count=417, params=2500, resident_bytes=1500))
                if build["build"] == "candle_q8":
                    load.update(projection=dict(kind="ggml", count=104, params=13_822_328_832, resident_bytes=14_686_228_544),
                                retained=dict(kind="dense", count=313, params=12_686_229_504, resident_bytes=25_372_459_008))
                elif build["build"] == "mlx_q8":
                    load.update(projection=dict(kind="mlx_q8", count=313, params=18_179_719_168, resident_bytes=20_452_184_064),
                                retained=dict(kind="dense", count=104, params=8_328_839_168, resident_bytes=16_657_678_336))
                model = dict(passed=True, pid=43, provider=build["provider"], backend=backend, family="muse_glimmer", load=load,
                             training=dict(base=training.contract.contract()["base"], supervised="invalid_steps", grpo="invalid_steps"),
                             source=build["source"], mode=build["mode"],
                             build=build["build"], adapter=loaded, tokenizer_sha256=rows["tokenizer.json"]["sha256"],
                             template_sha256=rows["chat_template.jinja"]["sha256"], call=turn(device, True),
                             continuation=turn(device, False), settings=dict(reasoning_effort="low", sampling="greedy",
                                                                         speculative="off", max_new_tokens=2048, prefix_cache_bytes=1 << 30))
                release.verify_model_receipt(model, build, hw)
                with self.assertRaises(ValueError):
                    release.verify_model_receipt(dict(model, training=None), build, hw)
                if build["build"] == "candle_q8":
                    with self.assertRaises(ValueError):
                        release.verify_model_receipt(model | {"mode": "native-bf16kv"},
                                                     build | {"mode": "native-bf16kv"}, hw)
                if build["build"].endswith("_q8"):
                    uniform = {k: v for k, v in load.items() if k != "retained"}
                    uniform["projection"] = load["projection"] | {"count": 417}
                    with self.assertRaises(ValueError):
                        release.verify_model_receipt(model | {"load": uniform}, build, hw)
                    for key in ("projection", "retained"):
                        census = load[key]
                        for bad in [None, census | {"kind": "wrong"},
                                    *(census | {k: census[k] + 1} for k in ("count", "params", "resident_bytes"))]:
                            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                                release.verify_model_receipt(model | {"load": load | {key: bad}}, build, hw)
                for mutation in (dict(revision=SHA), dict(config_sha256="b"*64), dict(fallbacks=["different storage"]),
                                 dict(cuda_graphs=True), *(dict(projection=load["projection"] | change) for change in
                                   [dict(kind="dense"), dict(count=416), dict(resident_bytes=0), dict(params=0)])):
                    with self.subTest(backend=backend, load=mutation), self.assertRaises(ValueError):
                        release.verify_model_receipt(model | {"load": load | mutation}, build, hw)
                with self.assertRaises(ValueError):
                    release.verify_model_receipt(model | {"settings": model["settings"] | {"prefix_cache_bytes": 0}}, build, hw)
                for name in ("call", "continuation"):
                    for mutation in (dict(proposer="block_draft"), dict(path="other"), dict(sampler="none"),
                                     dict(kv_cache="unused"), dict(attention="opaque"), dict(target_forwards=0),
                                     dict(prefix_path="hit"), dict(prefix_path="off"), dict(graph_path="captured"),
                                     dict(fallbacks=["speculative: downgraded"])):
                        wrong = model | {name: model[name] | {"decode": model[name]["decode"] | mutation}}
                        with self.subTest(backend=backend, decode=mutation), self.assertRaises(ValueError):
                            release.verify_model_receipt(wrong, build, hw)
                for mutation in (dict(tool_completion="incomplete"), dict(image_tokens=0), dict(video_tokens=0),
                                 dict(device=device | {"device": "cpu"}), dict(text="unknown"), dict(calls=[{}])):
                    wrong = model | {"continuation": model["continuation"] | mutation}
                    with self.subTest(backend=backend, change=mutation), self.assertRaises(ValueError):
                        release.verify_model_receipt(wrong, build, hw)
                with self.assertRaises(ValueError):
                    release.verify_model_receipt(model | {"adapter": None if adapter else {}}, build, hw)


if __name__ == "__main__":
    unittest.main()
