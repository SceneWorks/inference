"""The standalone BF16 route from request to release replay. Tiny matrices; no model, GPU or network."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import media_campaign_supervisor as safety
from scripts.tests.test_glimmer_app_build import PREPARED, lines as app_build_lines
from scripts.ci import glimmer_bf16_native as ctrl, glimmer_native_misses as misses, glimmer_quant_native as packed
from scripts.ci import glimmer_reference_artifact as bf16, glimmer_variants as producer, glimmer_variants_artifact as art
from scripts.ci import model_inference_proofs as native, model_proof_resources as resources
from scripts.release import glimmer_qualification as gate

GIT = lambda name: subprocess.check_output(["git", "rev-parse", name], cwd=ctrl.ROOT, text=True).strip()
SHA = GIT("HEAD")
SOURCE = dict(revision=SHA, tree=GIT("HEAD^{tree}"))
CARD = next(iter(resources.REGISTERED_CUDA_CARDS))
POLICIES = {"mlx": packed.MLX_POLICY, "candle-cuda": producer.bf16.POLICY}
REAL_RUN = subprocess.run
REGISTRY = native.load_registry()
MATRICES = {label: dict(matrix, shape=[1, 3]) for label, matrix in art.matrices(dict(kind="bf16")).items()}


def pack(values):
    return struct.pack(f"<{len(values)}f", *values)


def item(path, sha=None):
    name = dict(display=path, os_encoded_hex=path.encode().hex())
    proof = (dict(kind="same-read-buffer", content_integrity="same-buffer-sha256", sha256=sha) if sha else
             dict(kind="successful-reader-binding", content_integrity="not_attested"))
    return dict(literal_path=name, absolute_lexical_path=name, os_encoding="rust-osstr-encoded",
                source_origin="external-selected", provenance=proof)


class Route(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.store, self.observed = {}, {}
        self.returncode, self.exit_code, self.read_limits = 0, 0, True
        self.architecture, self.decoder = None, None
        (self.root / "runner").mkdir()
        verify = lambda root, *_: ctrl.digest(root / "receipt.json")
        claim = contextlib.contextmanager(self.claim)
        for active in (
                patch.object(art, "matrices", return_value=MATRICES), patch.object(producer, "verify_execution"),
                patch.object(bf16, "verify_directory", side_effect=verify), patch.object(bf16, "inventory", side_effect=self.names),
                patch.object(bf16, "api", side_effect=self.api), patch.object(art, "download", side_effect=self.download),
                patch.object(ctrl.base, "archive_bytes", side_effect=lambda aid: self.store[f"artifacts/{aid}/zip"]),
                patch.object(native, "repository_identity", return_value=SOURCE),
                patch.object(native, "load_registry", return_value=REGISTRY),  # The real registry, read once.
                patch.object(native, "verified_toolchain", return_value={}), patch.object(native, "prepare_build", return_value=PREPARED),
                patch.object(resources, "execution_claim", side_effect=claim),
                patch.object(safety, "run_guarded", side_effect=self.guarded),
                patch.object(ctrl.base, "require_checkout", return_value=(3, 1)),
                patch.object(ctrl.subprocess, "run", side_effect=self.run_process),
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            active.__enter__()
            self.addCleanup(active.__exit__, None, None, None)
        self.reference = self.root / "sealed"
        (self.reference / "tiny").mkdir(parents=True)
        for matrix in MATRICES.values():
            (self.reference / matrix["primary"]).write_bytes(pack([4., 1., 0.]))
            (self.reference / matrix["shadow"]).write_bytes(pack([4., 1.5, 0.]))
        (self.reference / "receipt.json").write_text("{}", encoding="utf-8")
        self.bf16 = self.publish(1, 11, f"glimmer-reference-{SHA}-1-1", self.reference, bf16.WORKFLOW)
        self.limits = self.publish_limits()

    # GitHub, reduced to the runs and archives this test published.
    def publish(self, run, artifact, name, folder, path=producer.CALLER, conclusion="success"):
        raw = io.BytesIO()
        with zipfile.ZipFile(raw, "w") as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(folder).as_posix())
        raw = raw.getvalue()
        sha = hashlib.sha256(raw).hexdigest()
        self.store[f"runs/{run}/attempts/1"] = dict(
            id=run, run_attempt=1, head_sha=SHA, event="workflow_dispatch", path=path, status="completed",
            conclusion=conclusion, head_repository=dict(full_name="SceneWorks/inference"))
        self.store[f"artifacts/{artifact}"] = dict(id=artifact, name=name, expired=False, digest="sha256:" + sha,
                                                   workflow_run=dict(id=run, head_sha=SHA))
        self.store[f"artifacts/{artifact}/zip"] = raw
        return dict(source_sha=SHA, run_id=run, run_attempt=1, artifact_id=artifact, artifact_sha256=sha)

    def api(self, suffix, archive=False):
        return self.store[suffix]

    def download(self, artifact, path, _cap):
        path.write_bytes(self.store[f"artifacts/{artifact}/zip"])
        return ctrl.digest(path)

    def names(self):
        return {path.relative_to(self.reference).as_posix() for path in self.reference.rglob("*") if path.is_file()}

    def publish_limits(self, variant=(4., 2.25, 0.), control=(1., 4., 0.)):
        """A complete variant artifact, sealed by the producer's own report code. v1 max_abs is 1.0, v2 is 1.25."""
        request = dict(selection=producer.SELECTION, source_sha=SHA, gpu=0, download_missing=True, kind="bf16", build="bf16",
                       mode="native-bf16kv", references=dict(bf16=self.bf16))
        folder = self.root / "variants"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        for label in MATRICES:
            for role in art.VARIANTS:
                (folder / f"{role}.{label}.f32le").write_bytes(pack(variant))
        for name in art.inventory(request):
            if not (folder / name).exists():
                (folder / name).write_bytes(pack(control))
        write = lambda name, value: (folder / name).write_text(json.dumps(value), encoding="utf-8")
        write("child.json", dict(schema=art.SCHEMA, request=request, v0=art.sealed_digests(request, self.reference), incomplete={}))
        write("device.json", {})
        report = art.compute_report(request, self.reference, folder, {})
        write("report.json", report)
        plan = producer.document(request, SOURCE)
        write("receipt.json", dict(
            schema=art.SCHEMA, plan=plan, plan_sha256=producer.quant.plan_sha256(plan), run_id=2, run_attempt=1,
            **{key: report[key] for key in art.VERDICT}, references=dict(bf16=ctrl.digest(self.reference / "receipt.json")),
            device={}, argv=[], supervision={}, files={path.name: ctrl.digest(path) for path in folder.iterdir()}))
        return self.publish(2, 12, f"{producer.SELECTION}-{SHA}-2-1", folder)

    # The machine: the runner's physical claim and the guarded Cargo test.
    def claim(self, backend, *_args, **_options):
        record = dict(post_execution_verified=False)
        if backend == "candle-cuda":
            record.update(activity_profile=resources.SHARED_CUDA_HEADROOM_ACTIVITY, device_uuid=CARD,
                          physical_index=resources.REGISTERED_CUDA_CARDS[CARD], claim_deadline_monotonic=1e11)
        yield record
        record.update(post_execution_verified=True, lease_released=True)

    def guarded(self, argv, **options):
        row, = native.select(native.load_registry(), bf16.PROOFS[self.backend], self.backend, self.configuration())
        body = "--list" not in argv
        if body:
            self.assertNotIn("GH_TOKEN", options["env"])
            text = self.native_test(row, options["env"])
        else:
            text = (f"{row['fqn']}: test\n\n1 test, 0 benchmarks\n" + json.dumps(dict(
                reason="compiler-artifact", profile=dict(test=True), executable="never-executed",
                target=row["cargo_target_metadata"], package_id="synthetic", features=[])))
        options["stdout_path"].write_text(text, encoding="utf-8")
        options["stderr_path"].write_text("", encoding="utf-8")
        code = self.returncode if body else 0
        if body and self.backend == "candle-cuda":
            completion = dict(scope="supervisor-owned-windows-job", root_pid=42, root_returncode=code, waited_returncode=code,
                              job_member_pids=[], owned_pids=[])
            return safety.OwnedCudaRunResult(42, code, 1024, None, 10**9, None, .01, (), dict(cudaDeviceUuid=CARD,
                originalClaimDeadlineMonotonic=options["claim_deadline_monotonic"]), completion)
        return safety.RunResult(42, code, 1024, None, 10**9, None, .01, (), {})

    def native_test(self, row, env):
        """What the Rust test leaves behind: its rows and its input receipts."""
        for label in MATRICES:
            values = self.observed.get(label, [4., 1., 0.])
            if values is not None:
                (Path(env["GLIMMER_BF16_ROWS_DIR"]) / f"{label}.native.f32le").write_bytes(pack(values))
        self.assertEqual(ctrl.digest(Path(env["GLIMMER_LIMITS_V2_DIR"]) / "receipt.json"), env["GLIMMER_LIMITS_V2_RECEIPT_SHA256"])
        lines, serial = [], 0
        for need in row["input_contract"]["requirements"]:
            reader, = need["readers"]
            for _ in range(need["minimum_collections"]):
                items = []
                for _ in range(need["minimum_items"]):
                    serial += 1
                    items.append(item(f"/synthetic/{serial}", f"{serial:064x}" if reader == ctrl.READER else None))
                if reader == ctrl.READER:
                    items.append(item(f"/synthetic/{serial}/receipt.json", env["GLIMMER_RECEIPT_SHA256"]))
                    if self.read_limits:
                        items.append(item(f"/synthetic/{serial}/limits.json", env["GLIMMER_LIMITS_V2_RECEIPT_SHA256"]))
                lines.append(f"MODEL_INFERENCE_INPUT_USED {row['fqn']} " + json.dumps(
                    dict(schema_version=1, reader=reader, role=need["role"], complete=True, items=items)))
        device, = row["expected_devices"]
        state = "FAILED. 0 passed; 1 failed" if self.returncode else "ok. 1 passed; 0 failed"
        if self.backend == "mlx":
            forced = {key: env.get(key) for key in ("MLX_METAL_GPU_ARCH", "GLIMMER_OLDER_MAC_MODEL")}
            architecture = self.architecture or forced["MLX_METAL_GPU_ARCH"]
            self.assertEqual(len(set(forced.values())), 1)
            lines += app_build_lines(architecture=architecture)
        return "\n".join([*lines, f"MODEL_INFERENCE_BODY_COMPLETED {row['fqn']}", f"MODEL_INFERENCE_DEVICE {row['fqn']} {device}",
                          f"test result: {state}; 0 ignored;", ""])

    def run_process(self, argv, *args, **options):
        """The sealed runner's own main(), in this process so that its machine can be replaced."""
        if ctrl.RUNNER not in str(argv[2:3]):
            return REAL_RUN(argv, *args, **options)
        with patch.dict(os.environ, options["env"], clear=True), patch.object(sys, "argv", argv[2:]):
            return subprocess.CompletedProcess(argv, native.main() or self.exit_code)

    def configuration(self):
        return "source-fixed-candle-cuda" if self.backend == "candle-cuda" else self.decoder

    def environment(self, request):
        """Exactly what the workflow steps before the controller leave in the environment."""
        runner = self.root / "runner"
        event, hub = self.root / "event.json", self.root / "hub.json"
        event.write_text(json.dumps(dict(inputs=dict(profile=ctrl.SELECTION, glimmer_qualification_request=json.dumps(request)))), encoding="utf-8")
        row, = native.select(native.load_registry(), bf16.PROOFS[self.backend], self.backend, self.configuration())
        self.pin = native.bind_hub_snapshots((row,), {})["GLIMMER_BF16_DIR"]
        hub.write_text(json.dumps(dict(snapshots=dict(GLIMMER_BF16_DIR=dict(self.pin, status="hub_content_verified", path="/hub")))), encoding="utf-8")
        return dict(
            GITHUB_ACTIONS="true", GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REPOSITORY="SceneWorks/inference", GITHUB_SHA=SHA,
            GITHUB_WORKFLOW_SHA=SHA, GITHUB_REF="refs/heads/x", GITHUB_EVENT_PATH=str(event), GH_TOKEN="synthetic",
            GITHUB_WORKFLOW_REF=f"SceneWorks/inference/{ctrl.base.CALLER}@refs/heads/x", RUNNER_TEMP=str(runner),
            RUNNER_OS="macOS" if self.backend == "mlx" else "Windows", RUNNER_NAME="synthetic",
            MODEL_PROOF_RUNNER_ENVIRONMENT="self-hosted", GLIMMER_BF16_DIR="/hub", MODEL_PROOF_HUB_SNAPSHOT_RECEIPT=str(hub),
            GLIMMER_REFERENCE_DIR=str(self.reference), GLIMMER_RECEIPT_SHA256=ctrl.digest(self.reference / "receipt.json"),
            GITHUB_STEP_SUMMARY=str(self.root / "summary.md"))

    def request(self, backend, **changes):
        self.backend = backend
        optional = {} if self.configuration() is None else dict(configuration=self.configuration())
        return dict(selection=ctrl.SELECTION, source_sha=SHA, backend=backend, policy=POLICIES[backend],
                    bf16_reference=self.bf16, limits_reference=self.limits, **optional) | changes

    def execute(self, backend="mlx", **changes):
        shutil.rmtree(self.root / "runner")
        (self.root / "runner").mkdir()
        request = self.request(backend, **changes)
        with patch.dict(os.environ, self.environment(request)):
            document = ctrl.plan(request, SHA)
            with patch.dict(os.environ, GLIMMER_BF16_NATIVE_PLAN_SHA256=hashlib.sha256(ctrl.canonical(document)).hexdigest()):
                ctrl.execute(document)
        return self.root / f"runner/{ctrl.SELECTION}-3-1"

    def reject(self, pattern, **options):
        with self.assertRaisesRegex(ValueError, pattern):
            self.execute(**options)
        self.assertFalse((self.root / f"runner/{ctrl.SELECTION}-3-1/receipt.json").exists())
        return self.root / f"runner/{ctrl.SELECTION}-diagnostic-3-1"

    def release(self, out, backend="mlx", architecture=None, **changes):
        coordinate = self.publish(3, 13, f"{ctrl.SELECTION}-{SHA}-3-1", out)
        link = dict(coordinate, receipt_sha256=ctrl.digest(out / "receipt.json")) | changes
        gate.native_receipt(link, (backend, "bf16", gate.ORIGINAL), self.pin, architecture)

    def replay(self, out):
        coordinate = self.publish(3, 13, f"{ctrl.SELECTION}-{SHA}-3-1", out)
        with tempfile.TemporaryDirectory() as folder:
            ctrl.fetch(coordinate, Path(folder).resolve(), SOURCE, "mlx")

    def test_the_kernels_of_an_older_mac_are_a_separate_kind_of_proof(self):
        self.decoder, older = "resident_decoder", "applegpu_g16s"
        out = self.execute(metal_architecture=older)
        for name in ("plan.json", "receipt.json"):
            self.assertEqual(json.loads((out / name).read_text(encoding="utf-8"))["request"]["metal_architecture"], older)
        self.release(out, architecture=older)
        with self.assertRaisesRegex(ValueError, "cannot replace each other"):
            self.release(out)
        out = self.execute()
        self.release(out)
        with self.assertRaisesRegex(ValueError, "cannot replace each other"):
            self.release(out, architecture=older)
        self.architecture = older  # The test says it used other kernels than its request.
        self.reject("exactly one|did not run the app's build")
        self.architecture = None
        for backend, decoder, value in (("mlx", None, older), ("mlx", "resident_decoder", "applegpu_g13s"), ("mlx", "resident_decoder", None),
                                        ("candle-cuda", None, older)):
            self.decoder = decoder
            with self.subTest(backend=backend, decoder=decoder, value=value), self.assertRaisesRegex(ValueError, "older Mac"):
                ctrl.plan_for_source(self.request(backend, metal_architecture=value), SOURCE)

    def test_both_backends_from_dispatch_to_release(self):
        # One row between the two limits: v1 rejects it and v2 accepts it.
        self.observed = {"tiny.image.projection": [4., 2.125, 0.]}
        for backend in ("mlx", "candle-cuda"):
            with self.subTest(backend):
                out = self.execute(backend)
                receipt = json.loads((out / "receipt.json").read_text(encoding="utf-8"))
                self.assertIs(receipt["accepted"], True)
                self.assertEqual(receipt["rejected"], dict(v1=["tiny.image.projection"], v2=[]))
                self.assertEqual(set(receipt["comparisons"]), set(MATRICES))
                self.assertEqual(len({label.rpartition(".")[0] for label in MATRICES}), 11)
                peak, = [entry for entry in receipt["misses"] if entry["metric"] == "max_abs"]
                self.assertEqual((peak["case"], peak["value"], peak["limits"], peak["rejected_by"]),
                                 ("tiny.image", 1.125, dict(v1=1., v2=1.25), ["v1"]))
                self.assertEqual(receipt["bf16_receipt_sha256"], ctrl.digest(self.reference / "receipt.json"))
                self.assertEqual(receipt["limits_receipt_sha256"], ctrl.digest(self.root / "variants/receipt.json"))
                self.assertEqual(receipt["proof_receipt_sha256"], ctrl.digest(out / "proof/receipt.json"))
                self.assertIn("rows/tiny.image.projection.native.f32le", receipt["files"])
                self.release(out, backend)
                with self.assertRaisesRegex(ValueError, "backend"):
                    self.release(out, "mlx" if backend == "candle-cuda" else "candle-cuda")

    def test_the_replay_refuses_changed_evidence(self):
        out = self.execute()
        original = {path: path.read_bytes() for path in out.rglob("*") if path.is_file()}

        def resealed(name, change):
            value = json.loads((out / name).read_text(encoding="utf-8"))
            change(value)
            (out / name).write_text(json.dumps(value), encoding="utf-8")

        def another_plan():
            """Resealed consistently, but not the plan of this request and source."""
            value = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            value["files"]["Cargo.lock"] = "0" * 64
            (out / "plan.json").write_bytes(ctrl.canonical(value))
            sha = ctrl.digest(out / "plan.json")
            resealed("receipt.json", lambda v: (v.update(plan_sha256=sha), v["files"].update({"plan.json": sha})))

        body = out / "proof/00000/body.stdout.log"
        cases = [
            lambda: (out / "rows/tiny.short.logits.native.f32le").write_bytes(pack([4., 1.25, 0.])),
            lambda: (out / "rows/short.logits.native.f32le").unlink(),
            lambda: body.write_bytes(body.read_bytes() + b"x"),
            lambda: (out / "extra").write_text("x", encoding="utf-8"),
            another_plan,
            lambda: resealed("receipt.json", lambda v: v["rejected"].update(v1=["short.logits"])),
            lambda: resealed("receipt.json", lambda v: v.update(accepted=1)),
            lambda: resealed("receipt.json", lambda v: v.update(limits_receipt_sha256="0" * 64)),
            lambda: resealed("receipt.json", lambda v: v["request"].update(limits_reference=self.bf16)),
        ]
        for index, tamper in enumerate(cases):
            with self.subTest(index):
                tamper()
                with self.assertRaises((ValueError, OSError)):
                    self.replay(out)
                for path, raw in original.items():
                    path.write_bytes(raw)
                (out / "extra").unlink(missing_ok=True)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.release(out, receipt_sha256="0" * 64)
        self.replay(out)
        self.release(out)

    def test_every_miss_is_reported_and_the_rows_can_be_regraded(self):
        self.returncode = 1  # The Rust test fails after it kept all rows.
        self.observed = {"short.logits": [1., 4., 0.], "tiny.video.projection": [4., 2.125, 0.], "video.logits": [4., 3., 0.]}
        folder = self.reject("exceeds the v2 limits: short.logits, video.logits")
        record = json.loads((folder / "misses.json").read_text(encoding="utf-8"))
        peaks = {f"{entry['case']}.{entry['matrix']}": entry["rejected_by"] for entry in record["misses"] if entry["metric"] == "max_abs"}
        self.assertEqual(peaks, {"short.logits": ["v1", "v2"], "video.logits": ["v1", "v2"], "tiny.video.projection": ["v1"]})
        self.assertEqual(len(list((folder / "rows").glob("*.f32le"))), 15)
        self.assertIn("body.stdout.log", {path.name for path in (folder / "proof/00000").iterdir()})
        self.assertIs(json.loads((folder / "unaccepted.json").read_text(encoding="utf-8"))["runner_evidence"], True)
        self.assertIn("exceeds the v2 limits", (self.root / "summary.md").read_text(encoding="utf-8"))
        coordinate = self.publish(3, 13, f"{ctrl.SELECTION}-diagnostic-{SHA}-3-1", folder, conclusion="failure")
        wider = self.publish_limits(variant=(4., 5., 0.), control=(-90., 90., 0.))
        work = self.root / "regrade"
        work.mkdir()
        report = misses.regrade_artifact(coordinate, wider, work)
        self.assertIs(report["run_accepted"], False)
        self.assertEqual(report["missed"]["v1"], len(record["misses"]))
        self.assertLess(report["missed"]["v2"], report["missed"]["v1"])

    def test_an_interrupted_proof_keeps_its_rows_and_names_the_missing_ones(self):
        self.returncode, self.observed = 1, {"schema.logits": None, "tool.logits": [4.], "short.logits": [4., 3., 0.]}
        folder = self.reject("did not complete every matrix: tool.logits.native.f32le, schema.logits.native.f32le")
        record = json.loads((folder / "misses.json").read_text(encoding="utf-8"))
        self.assertEqual({entry["case"] for entry in record["misses"]}, {"short"})
        self.assertEqual(len(json.loads((folder / "rows/native.json").read_text(encoding="utf-8"))["rows"]), 13)

    def test_a_failure_outside_the_limits_still_rejects(self):
        self.returncode = 1
        folder = self.reject("runner rejected the native run")
        self.assertEqual(json.loads((folder / "misses.json").read_text(encoding="utf-8"))["misses"], [])
        # The evidence is genuine, so its replay is refused by the verdict in the runner's receipt.
        sealed = dict(bf16=(self.bf16, self.reference, ctrl.digest(self.reference / "receipt.json")))
        with self.assertRaisesRegex(ValueError, "runner rejected the native run"):
            ctrl.verify_proof(json.loads((folder / "plan.json").read_text(encoding="utf-8")), folder / "proof", sealed, {})
        # The runner can also fail after it wrote an accepted receipt. Only its exit code shows that.
        self.returncode, self.exit_code = 0, 1
        folder = self.reject("runner rejected the native run")
        self.assertIs(json.loads((folder / "proof/receipt.json").read_text(encoding="utf-8"))["accepted"], True)
        self.exit_code, self.read_limits = 0, False
        self.reject("did not read both")

    def test_a_native_test_that_forgets_its_deferred_misses_is_still_rejected(self):
        self.observed = {"tiny.short.logits": [1., 4., 0.]}  # The Rust test itself passes.
        self.reject("exceeds the v2 limits: tiny.short.logits")

    def test_limits_are_refused_before_the_runner_starts(self):
        failed = self.publish_limits(variant=(4., 3.5, 0.), control=(4., 2.25, 0.))
        with patch.object(ctrl, "run_proof") as run:
            self.reject("METHOD FAILED", limits_reference=failed)
            good = self.publish_limits()
            self.reject("exact successful manual run", limits_reference=good | dict(run_id=1))
            with self.assertRaisesRegex(ValueError, "exact run, source"):
                self.execute(limits_reference=good | dict(artifact_sha256="short"))
            raw = self.store["artifacts/12/zip"]
            self.store["artifacts/12/zip"] = raw + b"x"
            self.reject("archive digest", limits_reference=good)
            self.store["artifacts/12/zip"] = raw
            # The limits were made from other sealed reference bytes.
            (self.reference / "receipt.json").write_text('{"other": 1}', encoding="utf-8")
            other = self.publish(1, 11, f"glimmer-reference-{SHA}-1-1", self.reference, bf16.WORKFLOW)
            self.reject("different sealed reference", limits_reference=good, bf16_reference=other)
        run.assert_not_called()

    def test_requests_are_exact(self):
        request = self.request("mlx")
        without = {key: value for key, value in request.items() if key != "limits_reference"}
        for changed in (without, request | dict(backend="candle-metal"), request | dict(selection="glimmer-quant-native"),
                        request | dict(source_sha="a" * 40), request | dict(extra=1), request | dict(configuration="unknown"),
                        request | dict(backend="candle-cuda"), request | dict(policy=POLICIES["candle-cuda"])):
            with self.assertRaises((ValueError, KeyError)):
                ctrl.plan_for_source(changed, SOURCE)
        document = ctrl.plan_for_source(request, SOURCE)
        self.assertEqual(document["proof"]["runner"], "nax")
        with patch.dict(os.environ, self.environment(request | dict(configuration="sequential"))), \
                self.assertRaisesRegex(ValueError, "carrier differ"):
            ctrl.plan(request, SHA)

    def test_an_mlx_proof_may_add_only_the_validation_runner_label(self):
        plan = lambda backend, **changes: ctrl.plan_for_source(self.request(backend, **changes), SOURCE)
        labels = native.NAX_ROUTES["nax"]["labels"]
        self.assertEqual(plan("mlx")["runner"], labels)
        document = plan("mlx", runner_label="cv-validation")
        self.assertEqual((document["runner"], document["proof"]["runner"]), (labels + ["cv-validation"], "nax"))
        for backend, label in (("mlx", "nax-macos-2"), ("candle-cuda", "cv-validation")):
            with self.subTest(backend), self.assertRaisesRegex(ValueError, "runner label"):
                plan(backend, runner_label=label)

    def test_the_route_is_manual(self):
        text = (ctrl.ROOT / ctrl.base.CALLER).read_text(encoding="utf-8")
        ctrl.base.caller_fragment("bf16", text)
        for change in ((f"inputs.profile == '{ctrl.SELECTION}'", "true"), ("type: choice", "type: string")):
            with self.assertRaises(ValueError):
                ctrl.base.caller_fragment("bf16", text.replace(*change))


if __name__ == "__main__":
    unittest.main()
