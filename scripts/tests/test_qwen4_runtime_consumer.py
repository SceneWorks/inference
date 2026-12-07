"""Exercise the tagged consumer's Cargo and dispatch provenance without running a model."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.release import qwen4_runtime_consumer as consumer


TAG = "runtime-2026.12.0"
RUNTIME_SHA = "a" * 40
PROOF_SHA = "b" * 40
GIT_PIN = f'git = "{consumer.ORIGIN}", tag = "{TAG}"'
SOURCE = f"git+{consumer.ORIGIN}?tag={TAG}#{RUNTIME_SHA}"


def lock_with_unused(name: str, source: str = SOURCE) -> bytes:
    return (f'version = 4\n\n[[patch.unused]]\nname = "{name}"\nversion = "1.0.0"\nsource = "{source}"\n').encode()


def metadata() -> dict:
    names = ("runtime-cuda", "candle-core", "candle-kernels", "candle-nn", "candle-llm")
    packages = [{"id": name, "name": name, "source": SOURCE} for name in names]
    packages.append({"id": "consumer", "name": "qwen4-release-consumer", "source": None})
    nodes = [{"id": package["id"], "features": [], "dependencies": [], "deps": []} for package in packages]
    nodes[0]["deps"] = [{"name": "candle_llm", "pkg": "candle-llm", "dep_kinds": [{"kind": None, "target": None}]}]
    nodes[0]["dependencies"] = ["candle-llm"]
    return {"packages": packages, "resolve": {"root": "consumer", "nodes": nodes}}


class Qwen4ReleaseConsumerTest(unittest.TestCase):
    def test_resolver_preserves_exact_graph_and_only_drops_unused_declarations(self):
        bundle, target = consumer.TARGETS["candle"]
        patches = {"https://github.com/huggingface/candle": {
            name: {"path": name} for name in ("candle-core", "candle-kernels", "candle-nn", "candle-metal-kernels")}}
        manifest = ["[package]", 'name = "qwen4-release-consumer"']
        initial = metadata()
        final = deepcopy(initial)
        final["packages"].reverse()
        final["resolve"]["nodes"].reverse()
        with TemporaryDirectory() as folder:
            project = Path(folder)
            lock = project / "Cargo.lock"
            calls = []
            off_target = (b'\n[[package]]\nname = "off-target"\nversion = "1.0.0"\n'
                          b'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "shared-checksum"\n')

            def cargo(*args, cwd):
                self.assertEqual(cwd, project)
                self.assertEqual(args[:6], ("cargo", "metadata", "--format-version", "1", "--filter-platform", target))
                calls.append(args)
                cargo_manifest = (project / "Cargo.toml").read_text(encoding="utf-8")
                if len(calls) == 1:
                    self.assertIn("candle-metal-kernels", cargo_manifest)
                    lock.write_bytes(lock_with_unused("candle-metal-kernels") + off_target)
                    return json.dumps(initial).encode()
                for required in ("candle-core", "candle-kernels", "candle-nn"):
                    self.assertIn(required, cargo_manifest)
                self.assertNotIn("candle-metal-kernels", cargo_manifest)
                if len(calls) == 2:
                    entry = off_target.replace(b"shared-checksum", b"drifted-checksum") if drift == "checksum" else off_target
                    lock.write_bytes(b"version = 4\n" + entry)
                else:
                    self.assertEqual(args[-1], "--locked")
                return json.dumps(final).encode()

            for drift in (None, "graph", "checksum"):
                with self.subTest(drift=drift), patch.object(consumer, "command", side_effect=cargo):
                    calls.clear()
                    consumer.write_consumer_manifest(project, manifest, patches, GIT_PIN, set())
                    if drift == "graph":
                        final["resolve"]["nodes"][1]["features"].append("different")
                        with self.assertRaisesRegex(ValueError, "changed the selected graph"):
                            consumer.resolve_consumer(project, manifest, patches, GIT_PIN, bundle, "candle", target, SOURCE)
                        final["resolve"]["nodes"][1]["features"].clear()
                    elif drift == "checksum":
                        with self.assertRaisesRegex(ValueError, "changed its full lockfile"):
                            consumer.resolve_consumer(project, manifest, patches, GIT_PIN, bundle, "candle", target, SOURCE)
                    else:
                        _, proof = consumer.resolve_consumer(project, manifest, patches, GIT_PIN, bundle, "candle", target, SOURCE)
                        self.assertEqual(proof["unused_patches_removed"], ["candle-metal-kernels"])
                        self.assertEqual(proof["dependency_count"], 5)
                        self.assertEqual(proof["lock_sha256"], consumer.sha256(lock.read_bytes()))
                    self.assertEqual(len(calls), 2 if drift == "checksum" else 3)

    def test_unused_entries_must_match_tagged_patch_declarations(self):
        known = tomllib.loads(lock_with_unused("known").decode("utf-8"))
        self.assertEqual(consumer.unused_patches(known, {"known"}, SOURCE), {"known"})
        for lock in (lock_with_unused("other"), lock_with_unused("known", "git+https://example.com/other")):
            with self.assertRaisesRegex(ValueError, "unknown or unpinned unused patch"):
                consumer.unused_patches(tomllib.loads(lock.decode("utf-8")), {"known"}, SOURCE)

    def test_prepare_takes_inputs_from_the_separate_runtime_checkout(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runtime = root / "tagged"
            (runtime / "release").mkdir(parents=True)
            (runtime / "release/VERSION").write_text(f"{TAG}-rc.0\n", encoding="utf-8")
            model_manifest = (consumer.ROOT / "release" / consumer.MANIFEST).read_bytes()
            (runtime / "release" / consumer.MANIFEST).write_bytes(model_manifest)
            (runtime / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.96.0"\n', encoding="utf-8")
            (runtime / "Cargo.toml").write_text('[patch.crates-io]\nknown = { path = "vendor/known" }\n', encoding="utf-8")
            rust = runtime / "scripts/release/qwen4_runtime_consumer/main.rs"
            rust.parent.mkdir(parents=True)
            rust.write_text("// Rust program from the runtime checkout\n", encoding="utf-8")
            output = root / "output"
            dependency = {"name": "runtime-cuda", "rename": "runtime", "uses_default_features": False, "features": []}
            cargo = {"packages": [{"name": "qwen4-release-consumer", "dependencies": [dependency]}]}

            with patch.object(consumer, "command", side_effect=[RUNTIME_SHA.encode(), json.dumps(cargo).encode()]) as command:
                consumer.prepare(SimpleNamespace(runtime_source=runtime, tag=None, backend="candle", output=output,
                                                 preflight=True))
            command.assert_any_call("git", "rev-parse", "HEAD", cwd=runtime)
            project = output / "consumer"
            self.assertEqual((project / "src/main.rs").read_bytes(), rust.read_bytes())
            self.assertEqual((project / "rust-toolchain.toml").read_bytes(), (runtime / "rust-toolchain.toml").read_bytes())
            self.assertIn("known =", (project / "Cargo.toml").read_text(encoding="utf-8"))
            plan = json.loads((output / "plan.json").read_bytes())
            self.assertEqual((plan["runtime"]["commit"], plan["runtime"]["tag"]), (RUNTIME_SHA, TAG))
            self.assertEqual(plan["official_manifest_sha256"], consumer.sha256(model_manifest))

    def test_proof_workflow_reports_branch_provenance_and_rejects_other_workflow_head(self):
        reference = "refs/heads/codex/sw-7460-consumer-lock"
        env = {"GITHUB_SHA": PROOF_SHA, "GITHUB_REF": reference, "GITHUB_WORKFLOW_SHA": PROOF_SHA,
               "GITHUB_WORKFLOW_REF": f"SceneWorks/inference/{consumer.WORKFLOW}@{reference}",
               "GITHUB_REPOSITORY": "SceneWorks/inference", "GITHUB_EVENT_NAME": "workflow_dispatch",
               "GITHUB_RUN_ID": "1234", "GITHUB_RUN_ATTEMPT": "2"}
        with patch.dict(consumer.os.environ, env, clear=True), patch.object(consumer, "command", return_value=PROOF_SHA.encode()):
            proof = consumer.proof_workflow()
            self.assertEqual((proof["sha"], proof["ref"], proof["event_name"]), (PROOF_SHA, reference, "workflow_dispatch"))
            self.assertEqual((proof["run_id"], proof["run_attempt"]), ("1234", "2"))
            with patch.dict(consumer.os.environ, {"GITHUB_WORKFLOW_SHA": RUNTIME_SHA}):
                with self.assertRaisesRegex(ValueError, "exact dispatched proof workflow"):
                    consumer.proof_workflow()
