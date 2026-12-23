"""Source, archive, route and negative evidence checks. Never start a model or device."""
from copy import deepcopy
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts.release import glimmer_qualification as gate, glimmer_release as release
from scripts.release import qwen4_runtime_consumer as controller

ROOT = controller.ROOT
SHA = "a" * 40
TAG = "runtime-2026.12.2"
LINK = dict(run_id=31, run_attempt=2, source_sha=SHA, artifact_id=41, artifact_sha256="f" * 64,
            receipt_sha256="d" * 64)


def row(backend, key, adapter=None, draft=None):
    kinds = (["adapter"] if adapter else []) + (["draft"] if draft else [])
    return dict(backend=backend, build=key, mode=release.formats.MODES[key][0],
                adapter_digest=adapter, draft=draft, capabilities=gate.CAPABILITIES + kinds,
                proofs={k: dict(LINK, artifact_id=41+i) for i, k in enumerate(["native", "memory", *kinds])})


def turn(device, first):
    return dict(prompt_tokens=400 if first else 500, generated_tokens=42, image_tokens=16,
                video_tokens=16, finish="stop", tool_completion="complete", assistant_messages=2,
                calls=[dict(name="lookup", arguments={"id": 7})] if first else [], device=device,
                text="" if first else "cobalt-5827")


class GlimmerReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document, cls.builds, cls.assistants, cls.seals = release.inventory(ROOT)
        cls.adapter = cls.document["adapters"]["int4"]["digest"]

    def test_inventory_covers_every_origin_drafter_and_sidecar(self):
        self.assertEqual(len(self.builds), 5)
        self.assertEqual(len(self.assistants), 3)
        for name, build in self.builds.items():
            files = release.files_by_name(build["files"])
            self.assertTrue(set(release.formats.SOURCE_SIDECARS) <= set(files))
            self.assertIn(".gitattributes", files)
            if name.endswith("_q8"):
                self.assertEqual(build["source"], self.builds["bf16"]["source"])
                self.assertIn("PRECISION.json", files)
        self.assertIn(release.PROBE, self.seals)

    def test_mutated_tagged_inventory_and_adapter(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (*self.seals, release.OFFICIAL):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            for name in (release.DRAFTS, release.OFFICIAL, release.PEFT + "/int4/adapter_config.json"):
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
                with patch.object(controller, "command", side_effect=[SHA.encode(), json.dumps(cargo).encode()]):
                    controller.prepare(SimpleNamespace(output=root, runtime_source=ROOT, tag=None, family="glimmer",
                                                       backend=backend, proof_mode="final", preflight=True))
                plan = json.loads((root / "plan.json").read_bytes())
                manifest = tomllib.loads((root / "consumer/Cargo.toml").read_text())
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
                empty = (self.document | {"qualifications": []}, self.builds, self.assistants, self.seals)
                with patch.object(release, "inventory", return_value=empty), self.assertRaisesRegex(ValueError, "unqualified"):
                    release.prepare(ROOT, backend, online=True)

    def test_manual_only_workflow_passes_sealed_plan_and_family(self):
        import yaml
        workflow = yaml.safe_load((ROOT / controller.WORKFLOW).read_text())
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
            return gate.validate({**self.document, "qualifications": rows}, self.builds, self.assistants, online=False)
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

    def test_adapter_needs_separate_exact_base_parity_and_explicit_transfer_decision(self):
        target = row("mlx", "int4", self.adapter)
        base = self.builds["int4"]
        proof = dict(source_sha=SHA, run_id=31, run_attempt=2, backend="mlx", build="int4", mode="w4a8-q4kv",
                     adapter_digest=self.adapter, base_revision=base["revision"], draft_revision=None,
                     base_config_sha256=release.files_by_name(base["files"])["config.json"]["sha256"],
                     schema="glimmer-adapter-receipt-v1", accepted=True, device="mlx-metal",
                     target_parity=True, cache_isolation=True, body_completed=True,
                     exact_base_reference=True, peft_parity=True, bf16_transfer="refused")
        def verify(receipt):
            with patch.object(gate, "artifact", return_value=(receipt, {})):
                gate.combination_receipt("adapter", LINK, target, base, None)
        verify(proof)
        for bad in (dict(exact_base_reference=False), dict(bf16_transfer="qualified", transfer_parity=False),
                    dict(cache_isolation=False), dict(device="cpu"), dict(draft_revision=SHA), dict(source_sha="b"*40)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify(proof | bad)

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
                (bundle / "SHA256SUMS").write_text("".join(f"{a['sha256']}  {a['name']}\n" for a in assets))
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
                model = dict(passed=True, pid=43, provider=build["provider"], backend=backend, family="muse_glimmer",
                             source=build["source"], mode=build["mode"],
                             build=build["build"], adapter=loaded, tokenizer_sha256=rows["tokenizer.json"]["sha256"],
                             template_sha256=rows["chat_template.jinja"]["sha256"], call=turn(device, True),
                             continuation=turn(device, False), settings=dict(reasoning_effort="low", sampling="greedy",
                                                                         speculative="off", max_new_tokens=2048, prefix_cache_bytes=1 << 30))
                release.verify_model_receipt(model, build, hw)
                for mutation in (dict(tool_completion="incomplete"), dict(image_tokens=0), dict(video_tokens=0),
                                 dict(device=device | {"device": "cpu"}), dict(text="unknown"), dict(calls=[{}])):
                    wrong = model | {"continuation": model["continuation"] | mutation}
                    with self.subTest(backend=backend, change=mutation), self.assertRaises(ValueError):
                        release.verify_model_receipt(wrong, build, hw)
                with self.assertRaises(ValueError):
                    release.verify_model_receipt(model | {"adapter": None if adapter else {}}, build, hw)


if __name__ == "__main__":
    unittest.main()
