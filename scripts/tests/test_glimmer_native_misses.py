"""Rejected native proofs list every miss and keep rows that can be regraded. No model runs."""
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_native, glimmer_native_misses as misses, glimmer_quant_native as quant_native, glimmer_variants_artifact as art

SOURCE = "a" * 40
COORDINATE = dict(source_sha=SOURCE, run_id=7, run_attempt=1, artifact_id=9, artifact_sha256="b" * 64)
CASE = dict(name="short", input_ids=[1], position_ids=[0, 1], forced_ids=[2], media=[])
SHAPES = {"tap37": [2, 3], "logits": [1, 3]}


def pack(values):
    return struct.pack(f"<{len(values)}f", *values)


class Tiny:
    """The real quant controller and frozen verifier over two tiny matrices."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sealed, self.bf16, self.output = (self.root / name for name in ("sealed", "bf16", "rows"))
        for folder in (self.sealed, self.bf16, self.output):
            folder.mkdir()
        self.primary = {"tap37": [4., 1., 0., 4., 1., 0.], "logits": [4., 1., 0.]}
        for key, values in self.primary.items():
            (self.sealed / f"short.{key}.primary.f32le").write_bytes(pack(values))
            # Every matrix gets max_abs 1.0 under v1.
            (self.sealed / f"short.{key}.shadow.f32le").write_bytes(pack([4., 1.5, 0.] * (len(values) // 3)))
        (self.bf16 / "short.logits.bf16.f32le").write_bytes(pack([4., 1., 0.]))
        request = dict(selection="glimmer-quant-native", source_sha=SOURCE, build="int4")
        self.document = dict(request=request, source=dict(revision=SOURCE), model={}, proof={})
        self.bindings = dict(quant_reference_receipt_sha256="c" * 64)
        self.plan_sha = misses.quant.hashlib.sha256(misses.canonical(self.document)).hexdigest()
        for active in (patch.object(misses.quant, "cases", return_value=[CASE]),
                       patch.object(misses.quant, "matrix_shapes", return_value=SHAPES),
                       patch.object(quant_native, "component_controller", return_value=None),
                       patch.object(quant_native, "verify_runtime")):
            active.start()
            self.addCleanup(active.stop)

    def run_native(self, limits=None, **changed):
        rows = {}
        for key, values in (self.primary | changed).items():
            path = self.output / f"short.{key}.native.f32le"
            path.write_bytes(pack(values))
            rows[path.name] = dict(shape=SHAPES[key], sha256=misses.quant.file_digest(path))
        child = dict(schema="glimmer-quant-native-child-v1", request=self.document["request"], source=self.document["source"],
                     model={}, proof={}, plan_sha256=self.plan_sha, **self.bindings, rows=rows, runtime={}, generation={},
                     inputs=dict(short=dict(input_ids=[1], position_ids=[0, 1], media_ranges=[])))
        (self.output / "native.json").write_text(json.dumps(child), encoding="utf-8")
        return self.verify(limits)

    def verify(self, limits=None):
        with patch.object(art, "require_bound"):
            return quant_native.verify_child(self.document, self.output, self.sealed, self.bf16, self.bindings, self.plan_sha, limits)

    def reject(self, **options):
        with self.assertRaises(ValueError) as caught:
            self.run_native(**options)
        return caught.exception

    def limits(self, scale):
        matrices = {f"short.{key}": art.measure(self.sealed / f"short.{key}.primary.f32le", self.sealed / f"short.{key}.shadow.f32le",
                                                {}, shape, key == "logits") for key, shape in SHAPES.items()}
        for record in matrices.values():
            record["limits"]["v2"] = [value * scale for value in record["limits"]["v1"]]
        return dict(report=dict(matrices=matrices), request={}, receipt_sha256="d" * 64)

    def retained(self):
        error = self.reject(tap37=[4., 2.5, 0., 4., 1., 3.], logits=[1., 4., 0.])
        folder = self.root / "diagnostic"
        misses.retain(error, folder, self.output, self.document, 7, 1)
        return folder

    def regrade(self, folder, scale):
        bound = self.limits(scale)
        return misses.regrade(folder, COORDINATE, lambda: quant_native.limit_misses(
            self.document, folder / "rows", self.sealed, self.bf16, bound), bound)

    def accepted(self, limits=None, **changed):
        """The published folder of an accepted proof, which has a receipt and no miss table."""
        self.run_native(limits, **changed)
        folder = self.root / "accepted"
        shutil.copytree(self.output, folder / "rows")
        (folder / "plan.json").write_bytes(misses.canonical(self.document))
        (folder / "body.stdout.log").write_text("log", encoding="utf-8")
        files = {path.relative_to(folder).as_posix(): misses.quant.file_digest(path) for path in folder.rglob("*") if path.is_file()}
        (folder / "receipt.json").write_text(json.dumps(dict(accepted=True, source=self.document["source"], run_id=7, run_attempt=1,
                                                             request=self.document["request"], files=files)), encoding="utf-8")
        return folder


class Forward(Tiny, unittest.TestCase):
    def test_a_pass_never_collects(self):
        with patch.object(misses, "explain") as explain:
            result = self.run_native()
        explain.assert_not_called()
        self.assertEqual(result["cases"][0]["tap37"]["limits"]["max_abs"], 1.)
        self.assertEqual(result["bf16_fidelity_decision"], misses.quant.fidelity_decision("int4", []))

    def test_every_miss_is_listed_and_the_first_rejection_is_unchanged(self):
        error = self.reject(tap37=[4., 2.5, 0., 4., 1., 3.], logits=[1., 4., 0.])
        self.assertTrue(str(error).startswith("short.tap37 native row 0: max_abs 1.5 > 1.0"))
        table = error.limit_misses
        peaks = [(entry["matrix"], entry["row"], entry["value"], entry["limits"]) for entry in table if entry["metric"] == "max_abs"]
        self.assertEqual(peaks, [("tap37", 0, 1.5, dict(v1=1.)), ("tap37", 1, 3., dict(v1=1.)), ("logits", 0, 3., dict(v1=1.))])
        top, = [entry for entry in table if entry["metric"] == "top_id_margin"]
        self.assertEqual((top["value"], top["limits"], top["observed_id"], top["reference_id"]), (3., dict(v1=2.), 1, 0))
        self.assertTrue(all(entry["case"] == "short" and entry["rejected_by"] == ["v1"] for entry in table))

    def test_v2_limits_are_listed_beside_v1(self):
        with patch.object(art, "native_rows", side_effect=ValueError("v2 miss")):
            error = self.reject(tap37=[4., 2.5, 0., 4., 1., 3.], limits=self.limits(2.))
        peaks = [(entry["limits"], entry["rejected_by"]) for entry in error.limit_misses if entry["metric"] == "max_abs"]
        self.assertEqual(peaks, [(dict(v1=1., v2=2.), ["v1"]), (dict(v1=1., v2=2.), ["v1", "v2"])])

    def test_q8_fidelity_misses_are_listed(self):
        self.document["request"]["build"] = "mlx_q8"
        self.plan_sha = "0" * 64
        (self.bf16 / "short.logits.bf16.f32le").write_bytes(pack([4., 3., 0.]))
        error = self.reject()
        self.assertIn("Q8 fidelity", str(error))
        self.assertIn("bf16_fidelity.max_relative_rmse", {entry["metric"] for entry in error.limit_misses})

    def test_invalid_rows_fail_without_a_table(self):
        for value in (math.nan, math.inf):
            # The miss in row 0 does not hide the invalid value behind it.
            error = self.reject(tap37=[4., 2.5, 0., 4., 1., value])
            self.assertFalse(hasattr(error, "limit_misses"))
            misses.retain(error, self.root / "diagnostic", self.output, self.document, 7, 1)
            self.assertFalse((self.root / "diagnostic").exists())
        self.run_native()
        (self.output / "short.tap37.native.f32le").write_bytes(pack([4., 9., 0., 4., 1., 0.]))
        with self.assertRaisesRegex(ValueError, "hash or exact shape") as caught:
            self.verify()
        self.assertFalse(hasattr(caught.exception, "limit_misses"))
        self.run_native()
        child = json.loads((self.output / "native.json").read_text(encoding="utf-8"))
        child["rows"]["short.tap37.native.f32le"]["shape"] = [3, 2]
        (self.output / "native.json").write_text(json.dumps(child), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash or exact shape"):
            self.verify()

    def test_retained_rows_can_only_be_reported_under_v2(self):
        folder = self.retained()
        record = json.loads((folder / "misses.json").read_text(encoding="utf-8"))
        self.assertIs(record["accepted"], False)
        self.assertEqual(set(record["files"]), {"plan.json", "rows/native.json", "rows/short.tap37.native.f32le",
                                                "rows/short.logits.native.f32le"})
        for scale, remaining in ((1., len(record["misses"])), (100., 0)):
            report = self.regrade(folder, scale)
            self.assertEqual(report["missed"], dict(v1=len(record["misses"]), v2=remaining))
            self.assertEqual((report["report_only"], report["run_accepted"]), (True, False))

    def test_accepted_rows_can_be_regraded(self):
        folder = self.accepted(tap37=[4., 1.75, 0., 4., 1., 0.])
        for scale, count in ((1., 0), (.5, 1)):
            report = self.regrade(folder, scale)
            self.assertEqual((report["missed"]["v1"], bool(report["missed"]["v2"]), report["run_accepted"]), (0, bool(count), True))
        record = folder / "receipt.json"
        original = record.read_text(encoding="utf-8")
        for change in (dict(accepted=False), dict(run_id=8), dict(files={})):
            record.write_text(json.dumps(json.loads(original) | change), encoding="utf-8")
            with self.subTest(change=change), self.assertRaises(ValueError):
                misses.verify_retained(folder, COORDINATE)
        record.write_text(original, encoding="utf-8")
        (folder / "rows/short.tap37.native.f32le").write_bytes(pack([4., 3., 0., 4., 1., 0.]))
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            misses.verify_retained(folder, COORDINATE)

    def test_an_accepted_proof_with_a_v1_miss_must_have_named_v2_limits(self):
        with patch.object(art, "native_rows", return_value=dict(versions=dict(v1=dict(accepted=False), v2=dict(accepted=True)))), \
                patch.object(art, "require_native", return_value={}):
            folder = self.accepted(self.limits(2.), tap37=[4., 2.5, 0., 4., 1., 0.])
        with self.assertRaisesRegex(ValueError, "does not follow"):
            self.regrade(folder, 2.)
        with patch.object(art, "FIELD", "build"):  # Any field the request has.
            self.assertGreater(self.regrade(folder, 2.)["missed"]["v1"], 0)

    def test_tampered_or_foreign_retained_rows_are_refused(self):
        folder = self.retained()
        for change in (dict(source_sha="e" * 40), dict(run_id=8), dict(run_attempt=2)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "another source, run"):
                misses.verify_retained(folder, COORDINATE | change)
        path, record = folder / "rows/short.tap37.native.f32le", folder / "misses.json"
        raw, original = path.read_bytes(), record.read_text(encoding="utf-8")
        path.write_bytes(pack([4., 1., 0., 4., 1., 0.]))
        with self.assertRaisesRegex(ValueError, "bytes changed"):
            misses.verify_retained(folder, COORDINATE)
        # Resealing the outer record does not match the child receipt.
        value = json.loads(original)
        value["files"]["rows/" + path.name] = misses.quant.file_digest(path)
        record.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash or shape"):
            misses.verify_retained(folder, COORDINATE)
        path.write_bytes(raw)
        value = json.loads(original)
        value["misses"].pop()
        record.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not follow"):
            self.regrade(folder, 1.)
        value["accepted"] = True
        record.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaises(ValueError):
            misses.verify_retained(folder, COORDINATE)
        record.write_text(original, encoding="utf-8")
        path.unlink()
        with self.assertRaises(ValueError):
            misses.verify_retained(folder, COORDINATE)

    def test_the_artifact_is_fetched_only_from_its_exact_failed_run(self):
        retained, accepted, head = self.retained(), self.accepted(), self.document["source"]["revision"]
        (retained / "body.stderr.log").write_text("log", encoding="utf-8")
        run = dict(id=7, run_attempt=1, head_sha=head, event="workflow_dispatch", path=misses.variants_controller().CALLER,
                   status="completed", conclusion="failure", head_repository=dict(full_name="SceneWorks/inference"))
        meta = dict(id=9, expired=False, workflow_run=dict(id=7, head_sha=head), digest="sha256:" + "b" * 64,
                    name=f"glimmer-quant-native-diagnostic-{head}-7-1")

        folder = retained

        def transfer(_aid, path, _cap):
            with misses.zipfile.ZipFile(path, "w") as archive:
                for file in folder.rglob("*"):
                    if file.is_file():
                        archive.write(file, file.relative_to(folder).as_posix())
            return "b" * 64

        def fetch(name, **changes):
            nonlocal folder
            folder = accepted if meta["name"] == f"glimmer-quant-native-{head}-7-1" else retained
            with patch.object(misses.bf16, "api", side_effect=[run | changes, meta]), \
                    patch.object(art, "download", side_effect=transfer):
                misses.download(COORDINATE, self.root / name)
        fetch("good")
        self.assertEqual({path.name for path in (self.root / "good").iterdir()}, {"misses.json", "plan.json", "rows"})
        misses.verify_retained(self.root / "good", COORDINATE)
        for index, change in enumerate((dict(conclusion="success"), dict(head_sha="f" * 40), dict(run_attempt=2))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "exact manual run"):
                fetch(f"bad{index}", **change)
        meta["name"] = f"glimmer-quant-native-{head}-7-1"
        fetch("passed", conclusion="success")
        self.assertEqual({path.name for path in (self.root / "passed").iterdir()}, {"receipt.json", "plan.json", "rows"})
        misses.verify_retained(self.root / "passed", COORDINATE)
        with self.assertRaisesRegex(ValueError, "exact manual run"):
            fetch("mixed")
        # Accepted training publishes no rows, so its artifact is never read as rows.
        meta["name"] = f"glimmer-native-training-{head}-7-1"
        with self.assertRaisesRegex(ValueError, "exact manual run"):
            fetch("training", conclusion="success")

    def test_oversized_rows_keep_the_table_and_say_so(self):
        with patch.dict(misses.MAX_BYTES, {"glimmer-quant-native": 8}):
            folder = self.retained()
        record = json.loads((folder / "misses.json").read_text(encoding="utf-8"))
        self.assertIs(record["rows"]["retained"], False)
        self.assertTrue(record["misses"])
        self.assertFalse((folder / "rows").exists())
        with self.assertRaisesRegex(ValueError, "kept no raw rows"):
            misses.verify_retained(folder, COORDINATE)


STEP_CHECKED = [*((backend, mode) for backend in ("candle-cuda", "mlx") for mode in ("w4a8-q4kv", "w4a8-bf16kv")),
                ("mlx", "w4a16-q4kv"), ("mlx", "w4a16-bf16kv")]


class StepChecked(Tiny, unittest.TestCase):
    """W4A8, and W4A16 on MLX: the step check replaces the whole-model limits and nothing else."""

    def setUp(self):
        super().setUp()
        self.select("candle-cuda", "w4a8-q4kv")

    def select(self, backend, mode, build="int4"):
        self.document["request"].update(backend=backend, build=build, mode=mode)
        self.plan_sha = misses.quant.hashlib.sha256(misses.canonical(self.document)).hexdigest()

    def test_only_the_step_checked_modes_record_a_v1_miss_instead_of_refusing(self):
        changed = dict(tap37=[4., 2.5, 0., 4., 1., 3.])
        for backend, mode in STEP_CHECKED:
            self.select(backend, mode)
            result = self.run_native(**changed)
            table = result["whole_model_misses"]
            self.assertEqual(table, misses.forward(self.output, "", self.sealed, ("primary", "shadow"), None))
            self.assertEqual([(e["matrix"], e["row"], e["value"], e["limits"]) for e in table if e["metric"] == "max_abs"],
                             [("tap37", 0, 1.5, dict(v1=1.)), ("tap37", 1, 3., dict(v1=1.))])
            self.assertEqual((result["cases"][0]["tap37"]["errors"]["max_abs"], result["cases"][0]["tap37"]["limits"]["max_abs"]), (3., 1.))
            self.assertEqual(quant_native.acceptance(self.document["request"]), dict(accepted=False, whole_model_limits=dict(
                limits="v1", verdict="replaced", requires="glimmer-w4a16-steps-v1" if mode.startswith("w4a16") else "glimmer-w4a8-steps-v2")))
        others = [("candle-cuda", "int4", "w4a16-q4kv"), ("candle-cuda", "int4", "w4a16-bf16kv"), ("candle-cuda", "nvfp4", "mixed-nvfp4kv"),
                  ("candle-cuda", "nvfp4", "mixed-bf16kv"), ("candle-cuda", "candle_q8", "w8a16-bf16kv"), ("mlx", "mlx_q8", "native-bf16kv")]
        for backend, build, mode in others:
            with self.subTest(backend=backend, mode=mode):
                self.select(backend, mode, build)
                self.assertTrue(str(self.reject(**changed)).startswith("short.tap37 native row 0: max_abs 1.5 > 1.0"))
                self.assertEqual(quant_native.acceptance(self.document["request"]), dict(accepted=True))
                self.assertNotIn("whole_model_misses", self.run_native())

    def test_within_v1_the_values_equal_the_v1_proof(self):
        changed = dict(tap37=[4., 1.75, 0., 4., 1., 0.], logits=[4., 1.5, .25])
        recorded = self.run_native(**changed)
        self.assertEqual(recorded.pop("whole_model_misses"), [])
        self.select("candle-cuda", "w4a16-q4kv")
        self.assertEqual(recorded, self.run_native(**changed))

    def test_every_other_refusal_stays(self):
        for backend, mode in STEP_CHECKED:
            with self.subTest(backend=backend, mode=mode):
                self.select(backend, mode)
                self.every_other_refusal()

    def every_other_refusal(self):
        (self.sealed / "short.logits.primary.f32le").write_bytes(pack(self.primary["logits"]))
        (self.sealed / "short.logits.shadow.f32le").write_bytes(pack([4., 1.5, 0.]))
        # The invalid value sits behind a recorded miss.
        for bad, message in ((math.nan, "nonfinite"), (math.inf, "nonfinite")):
            self.assertIn(message, str(self.reject(tap37=[4., 2.5, 0., 4., 1., bad])))
        self.assertIn("undefined", str(self.reject(tap37=[4., 2.5, 0., 0., 0., 0.])))
        self.assertIn("undefined", str(self.reject(logits=[0., 0., 0.])))
        # Reference margin 3 and permitted gap 2.
        self.assertIn("top ID 1 is 3.0 below", str(self.reject(logits=[1., 4., 0.])))
        # A row whose reference margin is too small for the stable top ID check still cannot take any token.
        for name in ("primary", "shadow"):
            (self.sealed / f"short.logits.{name}.f32le").write_bytes(pack([4., 3., 0.] if name == "primary" else [4., 3.5, 0.]))
        self.assertTrue(self.run_native(logits=[3., 8., 0.])["whole_model_misses"])
        self.assertIn("top ID 2 is 4.0 below", str(self.reject(logits=[3., 2., 8.])))

    def test_missing_extra_or_misshapen_rows_refuse(self):
        self.run_native()
        path = self.output / "short.tap37.native.f32le"
        raw = path.read_bytes()
        path.write_bytes(raw[:-4])
        with self.assertRaisesRegex(ValueError, "hash or exact shape"):
            self.verify()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "matrix inventory"):
            self.verify()
        path.write_bytes(raw)
        (self.output / "extra.native.f32le").write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "matrix inventory"):
            self.verify()

    def test_the_vision_tower_output_keeps_its_v1_limit(self):
        for folder, name in ((self.sealed, "primary"), (self.bf16, "bf16"), (self.sealed, "shadow")):
            (folder / f"short.projection.{name}.f32le").write_bytes(pack([4., 1.5 if name == "shadow" else 1., 0.]))
        self.primary["projection"] = [4., 1., 0.]
        with patch.dict(SHAPES, projection=[1, 3]):
            self.assertEqual(self.run_native()["whole_model_misses"], [])
            error = self.reject(tap37=[4., 2.5, 0., 4., 1., 0.], projection=[4., 2.5, 0.])
        self.assertIn("short.projection native row 0: max_abs 1.5 > 1.0", str(error))
        self.assertEqual({entry["matrix"] for entry in error.limit_misses}, {"tap37", "projection"})

    def test_a_completed_proof_is_regraded_but_never_reported_as_accepted(self):
        result = self.run_native(tap37=[4., 2.5, 0., 4., 1., 0.])
        folder = self.accepted(tap37=[4., 2.5, 0., 4., 1., 0.])
        path = folder / "receipt.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "does not follow"):  # An ordinary acceptance cannot carry the miss.
            self.regrade(folder, 2.)
        receipt.update(quant_native.acceptance(self.document["request"]), result=dict(whole_model_misses=result["whole_model_misses"]))
        path.write_text(json.dumps(receipt), encoding="utf-8")
        report = self.regrade(folder, 2.)
        self.assertEqual((report["run_accepted"], report["missed"]["v1"]), (False, len(result["whole_model_misses"])))
        path.write_text(json.dumps(receipt | dict(result=dict(whole_model_misses=[]))), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not follow"):
            self.regrade(folder, 2.)
        path.write_text(json.dumps(receipt | dict(accepted=True)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not an accepted"):
            self.regrade(folder, 2.)


class DraftingTarget(Tiny, unittest.TestCase):
    """The plain target inside a drafting proof. Only the step-checked modes record its v1 misses."""
    MISSED = dict(tap37=[4., 2.5, 0., 4., 1., 3.])

    def target(self, backend, build, mode, adapter=None, **changed):
        request = dict(backend=backend, build=build, mode=mode, draft_tier=build, adapter_origin=adapter, selection="glimmer-draft-native",
                       source_sha="c" * 40)
        self.document = dict(self.document, request=request, adapter=None)
        for key, shape in SHAPES.items():
            (self.output / f"target.short.{key}.native.f32le").write_bytes(pack(changed.get(key, self.primary[key])))
        return glimmer_native.target_comparison(self.document, self.output, dict(base_reference=self.sealed, bf16_reference=self.bf16))

    def test_the_step_checked_modes_record_the_miss_like_the_generation_proof(self):
        for backend, mode in STEP_CHECKED:
            result = self.target(backend, "int4", mode, **self.MISSED)
            self.assertEqual([(e["matrix"], e["row"], e["value"]) for e in result["whole_model_misses"] if e["metric"] == "max_abs"],
                             [("tap37", 0, 1.5), ("tap37", 1, 3.)])
            self.assertEqual(self.target(backend, "int4", mode)["whole_model_misses"], [])
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                self.target(backend, "int4", mode, tap37=[4., 2.5, 0., 4., 1., math.nan])
            with self.assertRaisesRegex(ValueError, "top ID 1 is 3.0 below"):
                self.target(backend, "int4", mode, logits=[1., 4., 0.])

    def test_no_other_route_reaches_the_step_rule(self):
        others = [("candle-cuda", "int4", "w4a16-q4kv"), ("candle-cuda", "int4", "w4a16-bf16kv"), ("candle-cuda", "nvfp4", "mixed-nvfp4kv"), ("candle-cuda", "nvfp4", "mixed-bf16kv"),
                  ("candle-cuda", "candle_q8", "w8a16-bf16kv"), ("mlx", "mlx_q8", "native-bf16kv")]
        for backend, build, mode in others:
            with self.subTest(backend=backend, mode=mode):
                with self.assertRaisesRegex(ValueError, "short.tap37 native row 0: max_abs 1.5 > 1.0"):
                    self.target(backend, build, mode, **self.MISSED)
                self.assertNotIn("whole_model_misses", self.target(backend, build, mode))
        for backend in ("mlx", "candle-cuda"):
            with patch.object(glimmer_native, "verify_bf16_rows", side_effect=ValueError("BF16 limit")), self.assertRaisesRegex(ValueError, "BF16 limit"):
                self.target(backend, "bf16", "native-bf16kv", **self.MISSED)
        # A combined proof keeps its limits.
        for backend in ("mlx", "candle-cuda"):
            with self.assertRaisesRegex(ValueError, "max_abs 1.5 > 1.0"):
                self.target(backend, "int4", "w4a8-q4kv", "int4", **self.MISSED)

    def test_a_drafting_run_is_decided_by_its_draft_limits_and_not_by_the_target_miss(self):
        draft = misses.draft
        case, key, shape = dict(name="short"), "layer3_mlp_pre", [1, 3]
        with patch.object(draft.fmt, "CASES", [case]), patch.object(draft.fmt, "matrix_shapes", return_value={key: shape}):
            name = draft.matrix_file(case, key)
        inventory = {f"target.short.{matrix}.native.f32le": size for matrix, size in SHAPES.items()} | {name: shape}
        reference = self.root / "draft"
        reference.mkdir()
        (reference / name).write_bytes(pack([1., 1., 1.]))
        roots = dict(base_reference=self.sealed, bf16_reference=self.bf16, draft_reference=reference)

        def run(build, mode, values):
            self.target("candle-cuda", build, mode, **self.MISSED)  # Writes the rows and the request.
            self.document["draft"] = {}
            self.document["request"]["policy"] = "normal"
            (self.output / name).write_bytes(pack(values))
            rows = {file: dict(shape=size, sha256=glimmer_native.digest(self.output / file)) for file, size in inventory.items()}
            child = dict(schema="glimmer-draft-native-child-v1", request=self.document["request"], source=self.document["source"], model={},
                         proof={}, plan_sha256="plan", bindings={}, inputs={}, rows=rows, runtime={}, generation=dict(sampled=dict(rows=1)))
            (self.output / "native.json").write_text(json.dumps(child), encoding="utf-8")
            return glimmer_native.verify_child("draft", self.document, self.output, roots, {}, "plan", None)

        def compare(*_):
            return [draft.compare_native_matrix(reference / name, self.output / name, shape, key)]
        with (patch.multiple(draft.fmt, CASES=[case], matrix_shapes=lambda _: {key: shape}),
              patch.multiple(glimmer_native, matrix_inventory=lambda *_: inventory, expected_inputs=dict, verify_runtime=lambda *_: None,
                             verify_generation=lambda *_: dict(rollback={}), compare_draft=compare)):
            for mode in ("w4a8-q4kv", "w4a8-bf16kv"):
                result = run("int4", mode, [1., 1., 1.])
                self.assertEqual({entry["matrix"] for entry in result["target"]["whole_model_misses"]}, {"tap37"})
                # The same run with a draft row beyond its limit. The table still lists the target miss.
                with self.assertRaisesRegex(ValueError, "native DFlash2 layer3_mlp_pre exceeds") as failure:
                    run("int4", mode, [1., 1., 3.])
                self.assertEqual({entry["matrix"] for entry in failure.exception.limit_misses}, {"tap37", "draft." + key})
            with self.assertRaisesRegex(ValueError, "short.tap37 native row 0: max_abs 1.5 > 1.0"):
                run("int4", "w4a16-q4kv", [1., 1., 1.])

    def test_a_pending_drafting_proof_is_regraded_with_its_draft_limits(self):
        misses_found = self.target("candle-cuda", "int4", "w4a8-q4kv", **self.MISSED)["whole_model_misses"]
        folder = self.root / "drafted"
        (folder / "rows").mkdir(parents=True)
        (folder / "plan.json").write_bytes(misses.canonical(self.document))
        (folder / "rows/native.json").write_text(json.dumps(dict(generation={})), encoding="utf-8")
        receipt = dict(accepted=False, whole_model_limits=quant_native.WHOLE_MODEL, source=self.document["source"], run_id=7, run_attempt=1,
                       request=self.document["request"], files={}, result=dict(target=dict(whole_model_misses=misses_found)))
        fixed = [dict(misses_found[0], matrix="draft.block_hidden", limits=dict(fixed=1.), rejected_by=["fixed"])]

        def regrade(table, **changed):
            (folder / "receipt.json").write_text(json.dumps(receipt | changed), encoding="utf-8")
            record = misses.accepted_record(folder)
            with patch.object(misses, "verify_retained", return_value=(record, self.document, None)):
                return misses.regrade(folder, COORDINATE, lambda: table, dict(receipt_sha256="d" * 64))
        self.assertIs(regrade(misses_found)["run_accepted"], False)
        with self.assertRaisesRegex(ValueError, "do not follow"):
            regrade([])
        with self.assertRaisesRegex(ValueError, "does not follow"):  # A draft miss is not a whole-model miss.
            regrade(misses_found + fixed)
        # A proof that waits for the layer check lists its fixed misses as well. The adapter producer keeps them in the same place.
        layered = dict(receipt, whole_model_limits=dict(verdict="replaced"), result=dict(target=dict(whole_model_misses=misses_found + fixed)),
                       request=dict(self.document["request"], selection="glimmer-adapter-native", adapter_origin="nvfp4"))
        with patch.dict(self.document, request=layered["request"]):
            # The layer check does not see the draft model. Its misses need the v3 draft limits.
            with self.assertRaisesRegex(ValueError, "does not follow"):
                regrade(misses_found + fixed, **layered)
            witness = [dict(fixed[0], matrix="witness.residual")]
            self.assertIs(regrade(misses_found + witness, **layered | dict(result=dict(target=dict(
                whole_model_misses=misses_found + witness))))["run_accepted"], False)
        layered["request"]["pass_rules"] = dict(input="first", limits=dict(draft=COORDINATE))
        with patch.dict(self.document, request=layered["request"]):
            self.assertIs(regrade(misses_found + fixed, **layered)["run_accepted"], False)
            with self.assertRaisesRegex(ValueError, "do not follow"):
                regrade(misses_found, **layered)
        with patch.object(misses, "pass_rules_decided", return_value=True):
            regrade(misses_found + fixed)
        with self.assertRaisesRegex(ValueError, "not an accepted"):
            regrade(misses_found, accepted=True)
        # An adapter proof that waits for its layer check keeps the table at the same place.
        (folder / "receipt.json").write_text(json.dumps(receipt | dict(request=receipt["request"] | dict(selection="glimmer-adapter-native"))), encoding="utf-8")
        self.assertEqual(misses.accepted_record(folder)["misses"], misses_found)

    def test_only_the_recorded_drift_of_mlx_q8_with_an_adapter_is_left_out_of_the_v1_test(self):
        def entry(matrix, metric):
            return dict(case="long", matrix=matrix, row=None, metric=metric, value=.12, limits=dict(v1=.1), rejected_by=["v1"])
        drift = [entry("tap49", "bf16_fidelity." + name) for name in ("max_relative_rmse", "max_cosine_distance")]
        record = dict(accepted=True, misses=None, failure=None)

        def regrade(table, backend="mlx", build="mlx_q8", **request):
            document = dict(request=dict(backend=backend, build=build) | request)
            with patch.object(misses, "verify_retained", return_value=(record, document, None)):
                return misses.regrade(None, COORDINATE, lambda: table, dict(receipt_sha256="d" * 64))
        found = regrade(drift, adapter_origin="mlx_q8")
        self.assertEqual((found["run_accepted"], found["missed"]["v1"], found["misses"]), (True, 2, drift))
        # The projections keep these limits on the native output, whichever whole-model limits the request names.
        for metric in ("max_relative_rmse", "max_cosine_distance"):
            for named in ({}, {misses.variants.FIELD: {}}):
                with self.subTest(metric, named=named), self.assertRaisesRegex(ValueError, "does not follow"):
                    regrade([entry("projection", "bf16_fidelity." + metric)], adapter_origin="mlx_q8", **named)
        self.assertIs(regrade(drift, adapter_origin="mlx_q8", **{misses.variants.FIELD: {}})["run_accepted"], True)
        for table, change in ((drift, {}), (drift, dict(adapter_origin=None)), (drift, dict(adapter_origin="candle_q8", backend="candle-cuda", build="candle_q8")),
                              (drift + [entry("tap49", "max_relative_rmse")], dict(adapter_origin="mlx_q8")),
                              (drift + [entry("tap49", "bf16_fidelity.max_relative_abs")], dict(adapter_origin="mlx_q8"))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "does not follow"):
                regrade(table, **change)


class FixedLimits(unittest.TestCase):
    def test_draft_rows_reuse_the_frozen_row_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            reference, observed = Path(folder) / "reference", Path(folder) / "observed"
            reference.write_bytes(pack([1., 1.] * 3))
            observed.write_bytes(pack([3., 1., 1., 1., 1., 5.]))
            table = misses.fixed("short", "draft.block_hidden", reference, observed, [3, 2], "block_hidden")
            self.assertEqual({entry["row"] for entry in table}, {0, 2})
            self.assertTrue(all(entry["rejected_by"] == ["fixed"] for entry in table))
            observed.write_bytes(pack([3., 1., 1., 1., 1., math.nan]))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                misses.fixed("short", "draft.block_hidden", reference, observed, [3, 2], "block_hidden")


class Training(unittest.TestCase):
    def test_every_rejected_logit_row_and_scalar_is_listed(self):
        spec = misses.training.spec
        layout = {"sft.logits": dict(offset=0, shape=[2, 2]), "sft.loss": dict(offset=4, shape=[1])}
        with tempfile.TemporaryDirectory() as folder, patch.object(spec, "layout", return_value=layout), \
                patch.object(spec, "initial_values", return_value={}), patch.object(spec, "VOCAB", 2), \
                patch.object(misses.training, "WIDTH", 20):
            sealed = Path(folder)
            (sealed / f"{spec.ROLES[0]}.f32le").write_bytes(pack([4., 1., 4., 1., 2.]))
            (sealed / f"{spec.ROLES[1]}.f32le").write_bytes(pack([4., 1.5, 4., 1.5, 2.25]))
            self.assertEqual(misses.training_rows(sealed, pack([4., 1.5, 4., 1.5, 2.5]), None), [])
            data = pack([4., 3., 4., 4., 4.])
            table = misses.training_rows(sealed, data, None)
            peaks = [(entry["matrix"], entry["row"], entry["value"], entry["limits"]["v1"]) for entry in table
                     if entry["metric"] in ("max_abs", "scalar_abs")]
            self.assertEqual(peaks, [("sft.logits", 0, 2., 1.), ("sft.logits", 1, 3., 1.), ("sft.loss", 0, 2., .5)])
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                misses.training_rows(sealed, pack([4., math.nan, 4., 4., 4.]), None)


if __name__ == "__main__":
    unittest.main()
