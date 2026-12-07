"""Exercise the tagged consumer's Cargo and dispatch provenance without running a model."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts.release import qwen4_runtime_consumer as consumer


TAG = "runtime-2026.12.0"
CANDIDATE = f"{TAG}-rc.0"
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


def bundle_provenance(output: Path, tag: str) -> dict:
    files = {name: name.encode() for name in ("runtime-manifest.json", f"{tag}.tar.gz",
                                              f"{tag}.spdx.json", f"{tag}.model-licenses.json")}
    checksums = "".join(f"{consumer.sha256(body)}  {name}\n" for name, body in files.items())
    bundle = output / "bundle.zip"
    with ZipFile(bundle, "w") as zipped:
        for name, body in files.items():
            zipped.writestr(name, body)
        zipped.writestr("SHA256SUMS", checksums)
    return {
        "candidate_tag": CANDIDATE,
        "run": {"head_sha": RUNTIME_SHA, "head_branch": tag, "path": ".github/workflows/ci.yml",
                "event": "push", "conclusion": "success"},
        "artifact": {"name": f"{tag}-source", "id": 42, "size_in_bytes": bundle.stat().st_size,
                     "digest": f"sha256:{consumer.sha256(bundle.read_bytes())}"},
    }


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
            (runtime / "release/VERSION").write_text(f"{CANDIDATE}\n", encoding="utf-8")
            model_manifest = (consumer.ROOT / "release" / consumer.MANIFEST).read_bytes()
            (runtime / "release" / consumer.MANIFEST).write_bytes(model_manifest)
            (runtime / "rust-toolchain.toml").write_text('[toolchain]\nchannel = "1.96.0"\n', encoding="utf-8")
            (runtime / "Cargo.toml").write_text('[patch.crates-io]\nknown = { path = "vendor/known" }\n', encoding="utf-8")
            rust = runtime / "scripts/release/qwen4_runtime_consumer/main.rs"
            rust.parent.mkdir(parents=True)
            rust.write_text("// Rust program from the runtime checkout\n", encoding="utf-8")
            dependency = {"name": "runtime-cuda", "rename": "runtime", "uses_default_features": False, "features": []}
            cargo = {"packages": [{"name": "qwen4-release-consumer", "dependencies": [dependency]}]}

            for mode, requested_tag, resolved_tag, source in (
                ("final", None, TAG, rust),
                ("candidate", CANDIDATE, CANDIDATE, consumer.ROOT / consumer.CONSUMER_SOURCE),
            ):
                with self.subTest(mode=mode):
                    output = root / mode
                    with patch.object(consumer, "command", side_effect=[
                        RUNTIME_SHA.encode(), json.dumps(cargo).encode(),
                    ]) as command:
                        consumer.prepare(SimpleNamespace(runtime_source=runtime, tag=requested_tag, backend="candle",
                                                         output=output, proof_mode=mode, preflight=True))
                    command.assert_any_call("git", "rev-parse", "HEAD", cwd=runtime)
                    command.assert_any_call("cargo", "metadata", "--format-version", "1", "--no-deps",
                                            cwd=output / "consumer")
                    project = output / "consumer"
                    self.assertEqual((project / "src/main.rs").read_bytes(), source.read_bytes())
                    self.assertEqual((project / "rust-toolchain.toml").read_bytes(),
                                     (runtime / "rust-toolchain.toml").read_bytes())
                    manifest = tomllib.loads((project / "Cargo.toml").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["dependencies"]["runtime"]["tag"], resolved_tag)
                    self.assertEqual(manifest["patch"]["crates-io"]["known"]["tag"], resolved_tag)
                    self.assertEqual(manifest["features"].get("default", []),
                                     ["strict-tool-completion"] if mode == "candidate" else [])
                    plan = json.loads((output / "plan.json").read_bytes())
                    self.assertEqual((plan["runtime"]["commit"], plan["runtime"]["tag"]), (RUNTIME_SHA, resolved_tag))
                    self.assertEqual(plan["official_manifest_sha256"], consumer.sha256(model_manifest))
                    self.assertEqual(plan["consumer_source_sha256"], consumer.sha256(source.read_bytes()))
                    self.assertEqual(plan["proof_mode"], mode)

    def test_proof_mode_binds_tag_to_release_version(self):
        self.assertEqual(consumer.proof_tag(CANDIDATE, CANDIDATE, "candidate"), CANDIDATE)
        for tag in (None, TAG, f"{TAG}-rc.1", "runtime-2026.11.3-rc.0"):
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "exact tag declared"):
                consumer.proof_tag(CANDIDATE, tag, "candidate")
        for tag in (None, TAG):
            self.assertEqual(consumer.proof_tag(CANDIDATE, tag, "final"), TAG)
        with self.assertRaisesRegex(ValueError, "expected the final tag"):
            consumer.proof_tag(CANDIDATE, CANDIDATE, "final")
        for invalid in (TAG, f"{TAG}-rc.00", "runtime-2026.13.0-rc.0"):
            with self.subTest(candidate=invalid), self.assertRaisesRegex(ValueError, "canonical release candidate"):
                consumer.proof_tag(invalid, invalid, "candidate")

    def test_candidate_requires_passing_artifact_from_the_exact_tag(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            receipt = output / "bundle-provenance.json"
            provenance = bundle_provenance(output, CANDIDATE)
            receipt.write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bind this release candidate and proof mode"):
                consumer.unpack_ci_bundle(output, CANDIDATE, RUNTIME_SHA, CANDIDATE, "candidate")
            provenance["proof_mode"] = "candidate"
            for changes, error in (
                ({"proof_mode": "final"}, "bind this release candidate and proof mode"),
                ({"proof_mode": None}, "bind this release candidate and proof mode"),
                ({"candidate_tag": f"{TAG}-rc.1"}, "bind this release candidate and proof mode"),
                ({"run": {**provenance["run"], "head_branch": TAG}}, "passing tag CI run"),
                ({"run": {**provenance["run"], "head_sha": PROOF_SHA}}, "passing tag CI run"),
                ({"run": {**provenance["run"], "event": "workflow_dispatch"}}, "passing tag CI run"),
                ({"run": {**provenance["run"], "conclusion": "failure"}}, "passing tag CI run"),
                ({"artifact": {**provenance["artifact"], "digest": f"sha256:{'0' * 64}"}}, "API digest and size"),
            ):
                with self.subTest(changes=changes):
                    receipt.write_text(json.dumps({**provenance, **changes}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        consumer.unpack_ci_bundle(output, CANDIDATE, RUNTIME_SHA, CANDIDATE, "candidate")
            receipt.write_text(json.dumps(provenance), encoding="utf-8")
            self.assertEqual(consumer.unpack_ci_bundle(output, CANDIDATE, RUNTIME_SHA, CANDIDATE, "candidate"),
                             provenance)

    def test_legacy_provenance_requires_the_exact_final_binding(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            provenance = bundle_provenance(output, TAG)
            receipt = output / "bundle-provenance.json"
            receipt.write_text(json.dumps(provenance), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected the final tag"):
                consumer.unpack_ci_bundle(output, CANDIDATE, RUNTIME_SHA, CANDIDATE, "final")
            with self.assertRaisesRegex(ValueError, "passing tag CI run"):
                consumer.unpack_ci_bundle(output, TAG, PROOF_SHA, CANDIDATE, "final")
            receipt.write_text(json.dumps({**provenance, "proof_mode": None}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "bind this release candidate and proof mode"):
                consumer.unpack_ci_bundle(output, TAG, RUNTIME_SHA, CANDIDATE, "final")
            receipt.write_text(json.dumps(provenance), encoding="utf-8")
            self.assertEqual(consumer.unpack_ci_bundle(output, TAG, RUNTIME_SHA, CANDIDATE, "final"),
                             provenance)

    def test_candidate_requires_complete_strict_q4_turns(self):
        turns = {name: {"tool_completion": "complete"} for name in ("call_reply", "tool_reply", "follow_up_reply")}
        model = {"passed": True, "tier": "q4", "conversation": turns}
        consumer.verify_model_receipt(model, "q4", strict=True)
        turns["call_reply"]["tool_completion"] = "incomplete"
        with self.assertRaisesRegex(ValueError, "did not prove strict tool completion"):
            consumer.verify_model_receipt(model, "q4", strict=True)
        del turns["call_reply"]["tool_completion"]
        with self.assertRaisesRegex(ValueError, "did not prove strict tool completion"):
            consumer.verify_model_receipt(model, "q4", strict=True)
        consumer.verify_model_receipt(model, "q4", strict=False)
        for tier in ("q8", "bf16"):
            consumer.verify_model_receipt({"passed": True, "tier": tier}, tier, strict=True)

    def test_run_refuses_plan_from_a_different_mode_or_tag_before_build(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            proof = {"run_id": "1234"}
            plan = {"metadata_only": False, "proof_workflow": proof,
                    "proof_mode": "candidate", "runtime": {"tag": CANDIDATE}}
            (output / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            with patch.object(consumer, "proof_workflow", return_value=proof):
                for mode, tag in (("final", CANDIDATE), ("candidate", TAG)):
                    with self.subTest(mode=mode, tag=tag):
                        with self.assertRaisesRegex(ValueError, "different runtime tag or proof mode"):
                            consumer.run(SimpleNamespace(output=output, proof_mode=mode, tag=tag))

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
