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

from scripts.ci import glimmer_native, glimmer_quant_native as quant_native, glimmer_source_closure as closure
from scripts.ci.glimmer_lora_layers import COMPONENTS
from scripts.release import cut_release, glimmer_training as training
from scripts.release import glimmer_qualification as gate, glimmer_release as release
from scripts.release import qwen4_runtime_consumer as controller

ROOT = controller.ROOT
SHA = "a" * 40
TAG = "runtime-2026.12.2"
LINK = dict(run_id=31, run_attempt=2, source_sha=SHA, artifact_id=41, artifact_sha256="f" * 64,
            receipt_sha256="d" * 64)

# The requests of the real generation proofs, which the runtime tests read too.
REQUESTS = {(request["backend"], request.get("build", "bf16"), request.get("mode", gate.ORIGINAL)): request for request in json.loads(
    (ROOT / "crates/contracts/core-llm/src/glimmer/qualification/native_requests.json").read_text(encoding="utf-8"))}


def preparation(backend, **changes):
    return dict(gate.app_build.PREPARED, metallib_path="/mlx.metallib", **changes) if backend == "mlx" else dict(prebuilt="not applicable")


DEBUG = preparation("mlx") | dict(build_type="Debug", deployment_target="15.0")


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
        proofs["native"]["request"] = dict(REQUESTS[backend, key, mode], source_sha=SHA)
    return dict(backend=backend, build=key, mode=mode, adapter_digest=adapter, draft=draft,
                capabilities=gate.CAPABILITIES + kinds, proofs=proofs)


class Published:
    """GitHub with a complete record. Every result comes from its own commit, and none of them is in this repository."""
    LIMITS = {key: value for key, value in LINK.items() if key != "receipt_sha256"}

    def __init__(self, document, builds, assistants):
        self.builds, self.assistants = builds, assistants
        self.runs, self.items, self.archives, self.receipts, self.requests = {}, {}, {}, {}, []
        self.document = document | dict(qualifications=[], training_qualifications=[], step_proofs=[], layer_proofs=[],
                                        attention_proofs=[], older_mac_proofs=[])
        self.rows = {}
        native, memory = {}, {}
        for identity in gate.required_identities(document):
            backend, build, mode, draft, adapter = identity
            entry = row(backend, build, adapter, draft, mode)
            if identity[:3] not in native:
                native[identity[:3]] = self.native(*identity[:3])
            weights = (backend, build, draft, adapter)
            if weights not in memory:
                memory[weights] = self.memory(*weights)
            entry["proofs"] = dict(native=native[identity[:3]], memory=memory[weights]) | {
                kind: self.component(kind, identity) for kind in ("adapter", "draft") if kind in entry["proofs"]}
            self.rows[identity] = entry
            self.document["qualifications"].append(entry)
        for scope in native:
            if scope[0] == "mlx":
                self.document["older_mac_proofs"].append(self.native(*scope, older="applegpu_g16s"))
        self.document["older_mac_proofs"].append(self.component(
            "adapter", ("mlx", "mlx_q8", gate.ORIGINAL, None, document["adapters"]["bf16"]["digest"]), older=True))
        self.document["step_proofs"] = [self.step(*scope, older) for scope in quant_native.STEP_CHECKED
                                        for older in ((False, True) if scope[0] == "mlx" else (False,))]
        self.document["layer_proofs"] = [self.layer(*scope, document["adapters"][scope[1]]["digest"])
                                         for scope in (*COMPONENTS, glimmer_native.LAYER_CHECKED)]
        self.document["attention_proofs"] = [self.model_proof(backend, gate.ATTENTION[backend], backend=backend) for backend in gate.BACKENDS]
        for backend in gate.BACKENDS:
            entry = trainer(backend)
            entry["proofs"] = {mode: self.publish(
                "glimmer-native-training-{}", dict(schema="glimmer-native-training-receipt-v2", accepted=True, reference_receipt_sha256="c"*64,
                                                      request=dict(backend=backend, mode=mode))) for mode in training.MODES}
            self.document["training_qualifications"].append(entry)

    def publish(self, name, receipt, *, path=gate.REAL, member="receipt.json", run=True, **extra):
        aid = len(self.items) + 1
        run_id, source = 1000 + aid, f"{aid:040x}"
        self.runs[run_id] = dict(id=run_id, run_attempt=2, head_sha=source, event="workflow_dispatch", path=path, status="completed",
                                 conclusion="success", head_repository=dict(full_name="SceneWorks/inference"))
        self.items[aid] = dict(id=aid, name=f"{name.format(source)}-{run_id}-2", expired=False, workflow_run=dict(id=run_id, head_sha=source))
        link = dict(run_id=run_id, run_attempt=2, source_sha=source, artifact_id=aid) | extra
        self.receipts[aid] = (member, receipt | dict(source=dict(revision=source, tree="c"*40)) | (dict(run_id=run_id, run_attempt=2) if run else {}))
        self.seal(link)
        return link

    def seal(self, link, **changes):
        """Publish the receipt again with other contents, and record its new digests."""
        aid = link["artifact_id"]
        member, receipt = self.receipts[aid]
        receipt = receipt | changes
        self.receipts[aid] = (member, receipt)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            if receipt.get("schema") == "glimmer-bf16-native-receipt-v1":
                runner = json.dumps(dict(cases=receipt["cases"])).encode()
                archive.writestr("proof/receipt.json", runner)
                receipt = dict(proof_receipt_sha256=controller.sha256(runner)) | {key: value for key, value in receipt.items() if key != "cases"}
            raw = json.dumps(receipt).encode()
            archive.writestr(member, raw)
        self.archives[aid] = data.getvalue()
        link.update(receipt_sha256=controller.sha256(raw), artifact_sha256=controller.sha256(data.getvalue()))
        self.items[aid]["digest"] = "sha256:" + link["artifact_sha256"]

    def case(self, backend):
        base = dict(status="hub_content_verified", subfolder="", **{key: self.builds["bf16"][key] for key in ("repository", "revision")})
        return dict(build_preparation=preparation(backend), hub_snapshots=dict(GLIMMER_BF16_DIR=base))

    def model_proof(self, backend, selection, /, **extra):
        return self.publish(f"model-proof-{{}}-{backend}", dict(accepted=True, request_selection=selection, cases=[self.case(backend)]),
                            path=gate.actions.WORKFLOW, run=False, **extra)

    def request(self, *scope, **changes):
        """The real request of this mode, for the commit of the next artifact."""
        return dict(REQUESTS[scope], source_sha=f"{len(self.items) + 1:040x}", **changes)

    def native(self, backend, build, mode, older=None):
        if build == "bf16":
            if backend == "candle-cuda":
                return self.model_proof(backend, gate.actions.PROOFS[backend])
            return self.publish("glimmer-bf16-native-{}", dict(schema="glimmer-bf16-native-receipt-v1", accepted=True, cases=[self.case(backend)],
                                request=self.request(backend, build, mode, **(dict(metal_architecture=older) if older else {}))))
        request = self.request(backend, build, mode)
        if older:
            request["policy"] = f'glimmer-quant-native-mlx-nax-{older}-{"q8" if build == "mlx_q8" else "packed"}-resident-v1'
        model = dict(repo=self.builds[build]["repository"], revision=self.builds[build]["revision"])
        proof, = [entry for entry in quant_native.registry() if entry["backend"] == backend]
        return self.publish("glimmer-quant-native-{}", dict(quant_native.acceptance(request), request=request, model=model, proof=proof,
                                                            build_preparation=preparation(backend)), request=request)

    def component(self, kind, identity, older=False, *, native_fidelity=True):
        """The receipt that the producer writes for this row."""
        backend, build, mode, draft, adapter = identity
        limits, component = {}, COMPONENTS.get(identity[:3]) if adapter else None
        if component and component.v3:
            limits = dict(adapter=self.LIMITS)
        if draft and (component or adapter and identity[:3] == glimmer_native.LAYER_CHECKED):
            limits["draft"] = self.LIMITS
        request = dict(selection=f"glimmer-{kind}-native", backend=backend, build=build, mode=mode, adapter_origin=adapter and "origin", adapter_digest=adapter, draft_tier=draft,
                       layer_residency="resident", offload_policy="resident",
                       policy=gate.app_build.OLDER_ADAPTER_POLICY if older else "normal",
                       **(dict(pass_rules=dict(input="first", limits=limits)) if limits else {}),
                       **(dict(limits_reference=self.LIMITS) if component and component.v3 else {}))
        document = dict(request=request, source=dict(revision=SHA), adapter=adapter, draft=self.assistants[draft] if draft else None,
                        model=dict(revision=self.builds[build]["revision"], sha256={"config.json": "e"*64}))
        target = dict(bf16_transfer=None, transfer_parity=native_fidelity)
        if (backend, build) == ("mlx", "mlx_q8") and adapter:
            target.update(reference_parity=True, native_fidelity=native_fidelity,
                          fidelity_status=gate.NATIVE_FIDELITY if native_fidelity else gate.REFERENCE_PARITY_ONLY)
        receipt = glimmer_native.acceptance(kind, document, dict(draft={}, generation=dict(rollback={}), target=target),
                                            1, 1, dict(actual_devices=["device"], body_completed=1))
        return self.publish(f"glimmer-{kind}-{{}}", receipt | dict(
            request=request, build_preparation=preparation(backend),
            proof=next(entry for entry in glimmer_native.registry(kind) if entry["backend"] == backend)), **(dict(proof="adapter") if older else {}))

    def memory(self, backend, build, draft, adapter):
        link = self.publish(f"glimmer-memory-{backend}-{build}-{{}}", dict(
            schema="glimmer-native-memory-two-anchor-v1", evidence="measured", backend=backend, build=build, base=dict(revision=self.builds[build]["revision"]),
            adapter=dict(digest=adapter) if adapter else None, draft=dict(revision=self.assistants[draft]["revision"]) if draft else None),
            member="glimmer-memory-receipt.json", run=False)
        self.seal(link, source_sha=link["source_sha"], endpoints={name: dict(run_id=str(link["run_id"]), run_attempt="2") for name in ("resident", "optimized")})
        return link

    def step(self, backend, build, mode, older=False):
        check, version = ("w4a16", "v1") if mode.startswith("w4a16") else ("w4a8", "v2")
        policy = "gpu0-v1" if backend == "candle-cuda" else f"mlx-applegpu_g16s-{version}" if older else f"mlx-{version}"
        request = self.request(backend, build, mode) | dict(policy=f"glimmer-{check}-steps-{policy}")
        return self.publish("glimmer-mlx-w4a8-steps-{}" if backend == "mlx" else "glimmer-w4a8-components-{}", dict(
            schema=quant_native.diagnostic_schema(request), accepted=False, request=request, comparison=dict(accepted=True),
            **(dict(build_preparation=preparation(backend)) if backend == "mlx" else {})),
            member="diagnostic.json", request=request)

    def layer(self, backend, build, mode, adapter):
        if build == "nvfp4":
            request = dict(selection="glimmer-nvfp4-lora-native")
            link = self.publish("glimmer-nvfp4-lora-native-{}", dict(schema="glimmer-nvfp4-lora-native-receipt-v1", accepted=True), request=request)
            member, receipt = self.receipts[link["artifact_id"]]
            self.receipts[link["artifact_id"]] = (member, receipt | dict(plan=dict(source=receipt.pop("source"), request=request, adapter=adapter)))
            self.seal(link)
            return link
        policy = "glimmer-adapter-native-lora-layers-" + ("gpu0-v1" if backend == "candle-cuda" else "mlx-nax-v1")
        request = dict(selection="glimmer-adapter-native", policy=policy, backend=backend, build=build, mode=mode, adapter_digest=adapter)
        return self.publish("glimmer-lora-layers-{}", dict(schema="glimmer-lora-layers-v1", accepted=True, request=request, build_preparation=preparation(backend)),
                            member="diagnostic.json", request=request)

    def api(self, suffix):
        self.requests.append(suffix)
        kind, number, *_ = suffix.split("/")
        return (self.runs if kind == "runs" else self.items)[int(number)]

    def verify(self, committed, proposed=None):
        """The check before `proposed` is committed. Returns its report and the artifacts that it downloaded."""
        fetched = []
        def download(aid):
            fetched.append(aid)
            return self.archives[aid]
        with TemporaryDirectory() as folder, patch.object(gate.actions, "api", self.api), patch.object(glimmer_native, "archive_bytes", download), \
                patch("scripts.ci.model_inference_proofs.repository_identity", return_value=dict(revision=SHA)), \
                patch.object(gate, "inventory", return_value=(committed, self.builds, self.assistants, {})):
            path = Path(folder) / "candidate.json"
            path.write_text(json.dumps(self.document if proposed is None else proposed), encoding="utf-8")
            result = gate.verify_candidate(SHA, path)
            assert result["candidate_sha256"] == release.file_sha(path)
        return result, fetched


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
                    release.prepare(ROOT, backend, preflight=False)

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

    def published(self):
        return Published(self.document, self.builds, self.assistants)

    def test_results_of_different_commits_are_checked_once_and_then_read_offline(self):
        github = self.published()
        result, fetched = github.verify(self.document)
        self.assertEqual(sorted(fetched), sorted(github.items))
        self.assertEqual((sorted(result["verified_artifacts"]), result["already_recorded_artifacts"]), (sorted(fetched), 0))
        self.assertEqual((len(result["recorded"]), result["not_recorded"], result["training_not_recorded"]), (56, [], []))
        # A recorded result is never fetched again, even if GitHub has deleted it.
        github.items[1]["expired"] = True
        github.requests.clear()
        committed = deepcopy(github.document)
        result, fetched = github.verify(committed)
        self.assertEqual((result["verified_artifacts"], result["already_recorded_artifacts"], fetched, github.requests), ([], len(github.items), [], []))
        # Only a new or moved link is checked.
        entry = github.rows["mlx", "int4", "w4a16-bf16kv", None, self.adapter]
        entry["proofs"]["adapter"] = github.component("adapter", ("mlx", "int4", "w4a16-bf16kv", None, self.adapter))
        result, fetched = github.verify(committed)
        self.assertEqual(result["verified_artifacts"], [entry["proofs"]["adapter"]["artifact_id"]])
        self.assertEqual(fetched, result["verified_artifacts"])
        # Like the first real record: nothing with a draft model or NVFP4, and no adapter in the default INT4 mode on MLX.
        absent = {scope for scope in COMPONENTS if scope[1:] == ("int4", "w4a8-q4kv")} | {glimmer_native.LAYER_CHECKED}
        partial = committed | dict(
            qualifications=[entry for identity, entry in github.rows.items() if identity[1] != "nvfp4" and not identity[3]
                            and not (identity[4] and identity[:3] in absent)],
            layer_proofs=[link for link in committed["layer_proofs"]
                          if tuple(link["request"].get(key) for key in ("backend", "build", "mode")) in COMPONENTS.keys() - absent])
        for value in (committed, partial):
            with patch("socket.socket", side_effect=AssertionError("network")), patch.object(gate.actions, "api", side_effect=AssertionError("network")), \
                    patch.object(glimmer_native, "archive_bytes", side_effect=AssertionError("network")), \
                    patch("scripts.ci.model_inference_proofs.repository_identity", return_value=dict(revision=SHA)), \
                    patch.object(gate, "inventory", return_value=(value, self.builds, self.assistants, {})):
                result = gate.verify_release(SHA)
            self.assertEqual((len(result["recorded"]), len(result["not_recorded"])), (len(value["qualifications"]), 56 - len(value["qualifications"])))
        # Missing combinations are reported and never fatal.
        self.assertEqual(len(result["recorded"]), 23)
        self.assertTrue({"mlx int4 w4a8-q4kv adapter", "candle-cuda nvfp4 mixed-bf16kv draft adapter"} <= set(result["not_recorded"]))
        self.refuses_a_tag_without_its_consumer(github, partial)

    def refuses_a_tag_without_its_consumer(self, github, record):
        """Any other missing combination is only reported. Without one of these the consumer proof fails after the tag exists."""
        for consumer, route, other, cases in (("mlx", "mlx", "candle", ("mlx_q8 native-bf16kv", "int4 w4a8-bf16kv adapter")),
                                              ("candle", "candle-cuda", "mlx", ("candle_q8 w8a16-bf16kv", "int4 w4a8-q4kv adapter"))):
            for missing in (*cases, "trainer"):
                value = record
                if missing == "trainer":
                    value = value | dict(training_qualifications=[entry for entry in value["training_qualifications"] if entry["backend"] != route])
                    self.assertEqual(github.verify(github.document, value)[0]["training_not_recorded"], [route])
                else:
                    build, mode, *adapted = missing.split()
                    gone = github.rows[route, build, mode, None, self.adapter if adapted else None]
                    value = value | dict(qualifications=[entry for entry in value["qualifications"] if entry is not gone])
                    if missing.startswith("mlx_q8"):
                        value["older_mac_proofs"] = [link for link in value["older_mac_proofs"] if link.get("request", {}).get("build") != "mlx_q8"]
                with self.subTest(route=route, missing=missing), \
                        patch("scripts.ci.model_inference_proofs.repository_identity", return_value=dict(revision=SHA)), \
                        patch.object(gate, "inventory", return_value=(value, self.builds, self.assistants, {})), \
                        patch.object(release, "inventory", return_value=(value, self.builds, self.assistants, {})):
                    for check in (lambda: gate.verify_release(SHA), lambda: release.prepare(ROOT, consumer, preflight=False)):
                        with self.assertRaisesRegex(ValueError, f"unqualified Glimmer consumer on {route}, not recorded: {missing}$"):
                            check()
                    release.prepare(ROOT, consumer, preflight=True)
                    snapshots, _ = release.prepare(ROOT, other, preflight=False)
                    self.assertEqual(snapshots["int4"]["mode"], {"mlx": "w4a8-bf16kv", "candle": "w4a8-q4kv"}[other])
                    self.assertTrue(snapshots["int4"]["qualification"]["proofs"]["adapter"])

    def test_the_candidate_check_refuses_a_failed_run_wrong_bytes_and_a_foreign_receipt(self):
        github = self.published()
        claims = {}
        for kind, scope, link in gate.validate(github.document, self.assistants)[2].values():
            shape = (kind, scope[1] in ("bf16", "nvfp4") and scope[:2], len(scope))
            claims.setdefault(shape, (kind, scope, link))
            if kind == "component":
                claims[kind, gate.replaced_limits(scope) is None] = (kind, scope, link)
        self.assertEqual({kind for kind, _, _ in claims.values()}, {"native", "component", "memory", "older", "step", "layer", "attention", "training"})
        for kind, scope, link in claims.values():
            aid = link["artifact_id"]

            def verify():
                with patch.object(gate.actions, "api", github.api), patch.object(glimmer_native, "archive_bytes", github.archives.__getitem__):
                    gate.verify_link(kind, scope, link, self.builds, self.assistants)
            verify()
            run, item = github.runs[link["run_id"]], github.items[aid]
            for target, change in ((run, dict(conclusion="failure")), (run, dict(event="push")), (run, dict(head_sha="b"*40)), (run, dict(run_attempt=1)),
                                   (run, dict(path=".github/workflows/ci.yml")), (run, dict(head_repository=dict(full_name="fork/inference"))),
                                   (item, dict(expired=True)), (item, dict(name="other")), (item, dict(digest="sha256:" + "0"*64))):
                with self.subTest(kind=kind, scope=scope, change=change), patch.dict(target, change), \
                        self.assertRaisesRegex(ValueError, "not the exact successful"):
                    verify()
            with patch.dict(github.archives, {aid: b"other"}), self.assertRaisesRegex(ValueError, "ZIP digest"):
                verify()
            with patch.dict(link, receipt_sha256="0"*64), self.assertRaisesRegex(ValueError, "receipt digest"):
                verify()
            receipt = github.receipts[aid][1]
            changes = [dict(accepted=not receipt["accepted"]), dict(accepted=int(receipt["accepted"]))] if "accepted" in receipt else [dict(evidence="estimated")]
            if "run_id" in receipt:
                changes += [dict(run_id=1), dict(run_attempt=1)]
            if kind == "layer" and scope[1] == "nvfp4":
                changes += [dict(plan=receipt["plan"] | dict(source=dict(revision="b"*40))), dict(plan=receipt["plan"] | dict(request={})),
                            dict(plan=receipt["plan"] | dict(adapter="other"))]
            else:
                changes += [dict(source_sha="b"*40)] if kind == "memory" else [dict(source=dict(revision="b"*40))]
            if kind == "component" or kind == "older" and len(scope) == 5:
                changes += [dict(backend="other"), dict(build="other"), dict(mode="other"), dict(adapter_digest="other"), dict(draft_revision="other"),
                            dict(base_revision="other"), dict(whole_model_limits=dict(requires="other"))]
            elif kind == "memory":
                changes += [dict(backend="other"), dict(build="other"), dict(adapter=dict(digest="other")), dict(draft=dict(revision="other")),
                            dict(base=dict(revision="other")), dict(endpoints={})]
            elif "request_selection" in receipt:
                changes += [dict(request_selection="other")]
            elif kind != "layer":
                changes += [dict(request=receipt["request"] | {key: "other"}) for key in ("backend", "build", "mode") if key in receipt["request"]]
            if kind == "native" and scope[1] == "bf16":
                case, = receipt["cases"]
                base = case["hub_snapshots"]["GLIMMER_BF16_DIR"]
                changes += [dict(cases=[case | dict(hub_snapshots=dict(GLIMMER_BF16_DIR=base | {key: "other"}))]) for key in ("repository", "revision")]
                if "schema" in receipt:
                    changes += [dict(proof_receipt_sha256="0"*64)]
            if kind == "step":
                changes += [dict(comparison=dict(accepted=False))]
            if kind == "training":
                changes += [dict(reference_receipt_sha256="d"*64)]
            if "model" in receipt:
                changes += [dict(model=dict(receipt["model"], revision="other"))]
            if kind == "component" and gate.replaced_limits(scope):
                changes += [dict(request=receipt["request"] | dict(layer_residency="sequential"))]
            for change in changes:
                github.seal(link, **change)
                with self.subTest(kind=kind, scope=scope, change=change), self.assertRaises(ValueError):
                    verify()
                github.receipts[aid] = (github.receipts[aid][0], receipt)
            github.seal(link)
            verify()

    def test_the_candidate_check_refuses_an_mlx_proof_of_another_build(self):
        """Earlier runs passed their limits with an unoptimized MLX for macOS 15.0, which has other kernels than the app."""
        github, checked = self.published(), set()
        old = dict(github.model_proof("mlx", gate.actions.PROOFS["mlx"]))
        claims = [("native", ("mlx", "bf16", gate.ORIGINAL), old), *gate.validate(github.document, self.assistants)[2].values()]
        for kind, scope, link in claims:
            receipt = github.receipts[link["artifact_id"]][1]
            if "mlx" not in (scope, scope[0]) or "cases" not in receipt and "build_preparation" not in receipt:
                continue
            checked.add(kind)
            changes = [dict(cases=[dict(case, build_preparation=wrong) for case in receipt["cases"]]) if "cases" in receipt else dict(build_preparation=wrong)
                       for wrong in (DEBUG, DEBUG | dict(build_type="Release"), None)]
            if "proof" in receipt:
                unregistered = {key: value for key, value in receipt["proof"].items() if key not in gate.app_build.APP}
                changes += [dict(proof=unregistered), dict(proof=receipt["proof"] | dict(deployment_target="15.0"))]
            with patch.object(gate.actions, "api", github.api), patch.object(glimmer_native, "archive_bytes", github.archives.__getitem__):
                gate.verify_link(kind, scope, link, self.builds, self.assistants)
                for change in changes:
                    github.seal(link, **change)
                    with self.subTest(kind=kind, scope=scope, change=change), self.assertRaisesRegex(ValueError, "the app's"):
                        gate.verify_link(kind, scope, link, self.builds, self.assistants)
                    github.receipts[link["artifact_id"]] = (github.receipts[link["artifact_id"]][0], receipt)
        self.assertEqual(checked, {"native", "component", "older", "step", "layer", "attention"})

    def test_kernels_of_an_older_mac_and_of_the_run_itself_cannot_replace_each_other(self):
        github = self.published()
        bf16, q8 = ("mlx", "bf16", gate.ORIGINAL), ("mlx", "mlx_q8", gate.ORIGINAL)
        own, older = github.rows[*bf16, None, None]["proofs"]["native"], github.document["older_mac_proofs"]
        adapted = (*q8, None, self.document["adapters"]["bf16"]["digest"])
        with patch.object(gate.actions, "api", github.api), patch.object(glimmer_native, "archive_bytes", github.archives.__getitem__):
            for claim in (("older", bf16, own), ("native", bf16, older[0]), ("component", adapted, older[-1]),
                          ("older", adapted, github.rows[adapted]["proofs"]["adapter"])):
                with self.subTest(claim), self.assertRaisesRegex(ValueError, "cannot replace each other"):
                    gate.verify_link(*claim, self.builds, self.assistants)
        for link in github.document["older_mac_proofs"]:
            if link.get("request", {}).get("build") == "mlx_q8":
                link["request"]["policy"] = "normal"
        with self.assertRaisesRegex(ValueError, "cannot replace each other"):
            gate.validate(github.document, self.assistants)

    def test_the_record_must_name_every_deciding_check_and_nothing_foreign(self):
        github = self.published()
        def check(changes, message, base=None):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                gate.validate((base or github.document) | changes, self.assistants)
        for name, required in (("step_proofs", "missing W4A(8|16) step receipt"), ("layer_proofs", "missing layer check receipt"),
                               ("attention_proofs", "missing FP64 attention receipt for ")):
            links = github.document[name]
            for index in range(len(links)):
                check({name: links[:index] + links[index+1:]}, required)
            check({name: [*links, links[0]]}, "duplicate")
            check({name: {}}, "inventory")
            check({name: [{key: value for key, value in links[0].items() if key != "receipt_sha256"}]}, "receipt seal")
        # A deciding check alone proves nothing. The kernels of an older Mac are optional.
        plain = dict(qualifications=[github.rows["mlx", "bf16", gate.ORIGINAL, None, None]], training_qualifications=[])
        check(plain, "without native evidence")
        check(plain | dict(older_mac_proofs=[]), "without native evidence")
        check(plain | dict(older_mac_proofs=[], step_proofs=[]), "without native evidence")
        gate.validate(github.document | plain | dict(older_mac_proofs=[], step_proofs=[], layer_proofs=[]), self.assistants)
        gate.validate(github.document | dict(older_mac_proofs=[], step_proofs=[
            link for link in github.document["step_proofs"] if "applegpu" not in link["request"]["policy"]]), self.assistants)
        check(dict(older_mac_proofs=[*github.document["older_mac_proofs"], github.document["older_mac_proofs"][0]]), "duplicate")
        for index, link in enumerate(github.document["layer_proofs"]):
            if "adapter_digest" in link["request"]:
                layers = deepcopy(github.document["layer_proofs"])
                layers[index]["request"]["adapter_digest"] = "sha256:" + "0"*64
                check(dict(layer_proofs=layers), "another adapter")
        # One artifact proves one thing.
        reused = deepcopy(github.document["attention_proofs"])
        reused[0]["artifact_id"] = github.document["layer_proofs"][0]["artifact_id"]
        check(dict(attention_proofs=reused), "reused")
        trainers = deepcopy(github.document["training_qualifications"])
        trainers[0]["proofs"]["grpo"]["artifact_id"] = trainers[0]["proofs"]["numerical"]["artifact_id"]
        check(dict(training_qualifications=trainers), "reused")
        for field, value, message in (("policy", "normal", "does not select"), ("quant_reference", dict(run_id=9), "other references")):
            steps = deepcopy(github.document["step_proofs"])
            steps[0]["request"][field] = value
            check(dict(step_proofs=steps), message)
        staged = deepcopy(github.document)
        next(entry for entry in staged["qualifications"] if (entry["backend"], entry["mode"]) == ("candle-cuda", "w4a8-q4kv"))["proofs"]["native"][
            "request"].update(layer_residency="sequential", offload_policy="sequential")
        check({}, "must be resident", staged)

    def test_unsupported_and_malformed_rows(self):
        github = self.published()
        expected = github.rows["mlx", "int4", "w4a16-bf16kv", "int4", self.adapter]
        def check(rows):
            return gate._select_rows(self.document | dict(qualifications=rows), self.assistants)[0]
        self.assertEqual(list(check([expected]).values()), [expected])
        without_memory = expected | dict(proofs={kind: link for kind, link in expected["proofs"].items() if kind != "memory"})
        self.assertEqual(len(check([without_memory])), 1)
        for change in (dict(backend="cpu"), dict(build="candle_q8"), dict(mode="unknown"), dict(mode="w4a8-q4kv"),
                       dict(draft="bf16"), dict(adapter_digest=self.document["adapters"]["bf16"]["digest"]),
                       dict(capabilities=gate.CAPABILITIES), dict(unreviewed=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check([expected | change])
        for kind in expected["proofs"]:
            wrong = deepcopy(expected)
            wrong["proofs"][kind]["source_sha"] = "main"
            with self.assertRaises(ValueError):
                check([wrong])
            if kind != "memory":
                del wrong["proofs"][kind]
                with self.assertRaisesRegex(ValueError, "missing qualification"):
                    check([wrong])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            check([expected, expected])
        # The runtime refuses the whole file for one of these requests.
        request = expected["proofs"]["native"]["request"]
        for change in (dict(selection="glimmer-w4a8-steps"), dict(download_missing=False), dict(source_sha="b"*40), dict(extra=1),
                       dict(policy="glimmer-quant-native-gpu0-v1"), dict(policy="glimmer-w4a16-steps-mlx-v1"),
                       dict(policy="glimmer-quant-native-mlx-nax-q8-resident-v3"), dict(layer_residency="sequential"),
                       dict(layer_residency="other"), dict(offload_policy=None), dict(materialization="verified-local-int4-v1"),
                       dict(limits_reference=request["bf16_reference"]), dict(bf16_reference=dict(run_id=1)),
                       dict(quant_reference=request["quant_reference"] | dict(run_id=0))):
            wrong = deepcopy(expected)
            wrong["proofs"]["native"]["request"] |= change
            with self.subTest(change=change), self.assertRaises((ValueError, KeyError)):
                check([wrong])

    def test_the_candidate_must_keep_the_sealed_inventory_and_stay_unchanged(self):
        github = self.published()
        for change in (dict(base_manifest_sha256="0"*64), dict(schema_version=True), dict(adapters={}), dict(other=1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "changed the sealed"):
                github.verify(self.document, github.document | change)
        with self.assertRaisesRegex(ValueError, "empty"):
            github.verify(self.document, self.document)
        write = Path.write_text
        with patch.object(gate, "verify_link", side_effect=lambda *_: write(self.path, "{}")), \
                patch.object(Path, "write_text", autospec=True, side_effect=lambda path, *args, **options: (setattr(self, "path", path), write(path, *args, **options))), \
                self.assertRaisesRegex(ValueError, "changed during"):
            github.verify(self.document)

    def test_prepublication_gate_on_candidate_and_final_only_when_selected(self):
        with patch.object(cut_release, "_git", return_value=SHA + "\n"):
            for plan in (cut_release.plan_release(TAG, glimmer=True),
                         cut_release.plan_promote(TAG+"-rc.1", TAG, SHA, glimmer=True)):
                self.assertIn("glimmer_qualification.py", str(plan[0]))
                self.assertEqual(plan[0].argv[-1], SHA)
            self.assertNotIn("glimmer_qualification.py", str(cut_release.plan_release(TAG)))
        with patch("scripts.ci.model_inference_proofs.repository_identity", return_value={"revision": SHA}), \
             patch.object(gate, "inventory", return_value=(self.document | {"qualifications":[]},
                                                          self.builds, self.assistants, self.seals)), \
             self.assertRaisesRegex(ValueError, "unqualified"):
            gate.verify_release(SHA)

    def test_the_staged_grpo_proof_still_refuses_source_drift(self):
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
                builds, _ = release.prepare(ROOT, backend, preflight=True)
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
                    load.update(projection=dict(kind="ggml", count=104, params=13_822_328_832, resident_bytes=14_686_224_384),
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
                if adapter:
                    # The other KV mode of INT4 W4A8 stands in for neither backend's case.
                    self.assertEqual(build["mode"], "w4a8-bf16kv" if backend == "mlx" else "w4a8-q4kv")
                    with self.assertRaises(ValueError):
                        release.verify_model_receipt(model | {"mode": "w4a8-q4kv" if backend == "mlx" else "w4a8-bf16kv"}, build, hw)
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

    def test_mlx_q8_adapter_reference_parity_and_native_fidelity_are_separated(self):
        # Checked-in release evidence preserves all 54 historical results while separating
        # the 2 over-limit MLX Q8 + LoRA rows from the 52 native-fidelity modes.
        with patch("scripts.ci.model_inference_proofs.repository_identity", return_value=dict(revision=SHA)):
            report = gate.verify_release(SHA)
        self.assertEqual(len(report["recorded"]), 54)
        self.assertEqual(len(report["native_fidelity_recorded"]), 52)
        self.assertEqual(report["reference_parity_only"],
                         ["mlx mlx_q8 native-bf16kv adapter", "mlx mlx_q8 native-bf16kv draft adapter"])
        self.assertNotIn("mlx mlx_q8 native-bf16kv adapter", report["native_fidelity_recorded"])
        self.assertNotIn("mlx mlx_q8 native-bf16kv draft adapter", report["native_fidelity_recorded"])
        self.assertIn("mlx mlx_q8 native-bf16kv", report["native_fidelity_recorded"])
        self.assertIn("mlx mlx_q8 native-bf16kv draft", report["native_fidelity_recorded"])

        # An over-limit native MLX Q8 + LoRA receipt cannot be advertised as native-fidelity.
        github = self.published()
        bf16_adapter = self.document["adapters"]["bf16"]["digest"]
        github.document["older_mac_proofs"][-1] = github.component(
            "adapter", ("mlx", "mlx_q8", gate.ORIGINAL, None, bf16_adapter), older=True, native_fidelity=False)
        for draft in (None, "bf16"):
            identity = ("mlx", "mlx_q8", gate.ORIGINAL, draft, bf16_adapter)
            entry = github.rows[identity]
            link = github.component("adapter", identity, native_fidelity=False)
            entry["proofs"]["adapter"] = link
            if draft:
                entry["proofs"]["draft"] = link
            entry.pop("fidelity_status", None)
            with self.subTest(draft=draft), self.assertRaisesRegex(ValueError, "cannot claim native-fidelity"):
                github.verify(self.document)
            entry["fidelity_status"] = gate.REFERENCE_PARITY_ONLY
        result, _ = github.verify(self.document)
        self.assertEqual(result["reference_parity_only"],
                         ["mlx mlx_q8 native-bf16kv adapter", "mlx mlx_q8 native-bf16kv draft adapter"])
        self.assertEqual(len(result["native_fidelity_recorded"]), 54)
        self.assertEqual(len(result["recorded"]), 56)

        # Upgrading an already-committed reference-parity-only row to native-fidelity
        # re-verifies its receipt and refuses if native_fidelity is False.
        committed = deepcopy(github.document)
        upgraded = deepcopy(committed)
        for entry in upgraded["qualifications"]:
            if entry["build"] == "mlx_q8" and entry["adapter_digest"]:
                entry["fidelity_status"] = gate.NATIVE_FIDELITY
        with self.assertRaisesRegex(ValueError, "cannot claim native-fidelity"):
            github.verify(committed, upgraded)

        # Non-MLX-Q8-adapter rows cannot carry reference-parity-only, and unknown statuses are refused.
        for bad_identity in (("mlx", "mlx_q8", gate.ORIGINAL, None, None),
                             ("candle-cuda", "candle_q8", "w8a16-bf16kv", None, bf16_adapter)):
            bad = deepcopy(github.document)
            target = next(r for r in bad["qualifications"]
                          if (r["backend"], r["build"], r["mode"], r["draft"], r["adapter_digest"]) == bad_identity)
            target["fidelity_status"] = gate.REFERENCE_PARITY_ONLY
            with self.assertRaisesRegex(ValueError, "applies only to MLX Q8 with an adapter"):
                gate.validate(bad, self.assistants)
        bad_status = deepcopy(github.document)
        bad_status["qualifications"][0]["fidelity_status"] = "unknown"
        with self.assertRaisesRegex(ValueError, "invalid Glimmer fidelity status"):
            gate.validate(bad_status, self.assistants)

        # Consumer selection refuses a reference-parity-only row.
        rows, trainers, _ = gate.validate(github.document, self.assistants)
        rows["mlx", "mlx_q8", gate.ORIGINAL, None, None] = dict(
            rows["mlx", "mlx_q8", gate.ORIGINAL, None, None], fidelity_status=gate.REFERENCE_PARITY_ONLY)
        with self.assertRaisesRegex(ValueError, "unqualified Glimmer consumer on mlx"):
            release.consumer_rows(github.document, rows, trainers, "mlx")

    def test_older_mac_mlx_q8_adapter_receipt_respects_fidelity_status(self):
        github = self.published()
        bf16_adapter = self.document["adapters"]["bf16"]["digest"]
        identity = ("mlx", "mlx_q8", gate.ORIGINAL, None, bf16_adapter)
        entry = github.rows[identity]

        # Even if the regular component proof has native_fidelity=True, an older-Mac
        # MLX Q8 adapter receipt with native_fidelity=False is refused under native-fidelity.
        github.document["older_mac_proofs"][-1] = github.component(
            "adapter", identity, older=True, native_fidelity=False)
        with self.assertRaisesRegex(ValueError, "cannot claim native-fidelity"):
            github.verify(self.document)

        # Marking the row reference-parity-only requires both receipts to be non-native-fidelity.
        entry["proofs"]["adapter"] = github.component("adapter", identity, native_fidelity=False)
        entry["fidelity_status"] = gate.REFERENCE_PARITY_ONLY
        github.verify(self.document)

        # Upgrading the committed row to native-fidelity with only a new component receipt
        # must still re-verify the unchanged older-Mac receipt and refuse it.
        committed = deepcopy(github.document)
        upgraded = deepcopy(committed)
        upgraded_entry = next(
            r for r in upgraded["qualifications"]
            if (r["backend"], r["build"], r["mode"], r["draft"], r["adapter_digest"]) == identity
        )
        upgraded_entry["fidelity_status"] = gate.NATIVE_FIDELITY
        upgraded_entry["proofs"]["adapter"] = github.component("adapter", identity, native_fidelity=True)
        with self.assertRaisesRegex(ValueError, "cannot claim native-fidelity"):
            github.verify(committed, upgraded)

        # Replacing the older-Mac receipt with a native_fidelity=True receipt succeeds.
        upgraded["older_mac_proofs"][-1] = github.component("adapter", identity, older=True, native_fidelity=True)
        result, fetched = github.verify(committed, upgraded)
        expected_ids = sorted([
            upgraded_entry["proofs"]["adapter"]["artifact_id"],
            upgraded["older_mac_proofs"][-1]["artifact_id"],
        ])
        self.assertEqual(sorted(result["verified_artifacts"]), expected_ids)
        self.assertEqual(sorted(fetched), expected_ids)


if __name__ == "__main__":
    unittest.main()
