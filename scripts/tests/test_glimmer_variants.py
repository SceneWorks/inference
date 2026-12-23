"""Small synthetic arrays only. No model, GPU or network."""
import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_native_training as native_training, glimmer_quant_native as quant_native
from scripts.ci import glimmer_native, glimmer_variants as ctrl, glimmer_variants_artifact as art

SHA = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ctrl.ROOT, text=True).strip()
COORDINATE = dict(source_sha="a" * 40, run_id=1, run_attempt=1, artifact_id=2, artifact_sha256="b" * 64)
MATRIX = dict(shape=[1, 3], logits=True, tiny=False, media=False, primary="short.logits.bf16.f32le",
              shadow="short.logits.fp32.f32le")


def request(kind="bf16", build="bf16", mode="native-bf16kv", **changes):
    references = {name: dict(COORDINATE) for name in ctrl.reference_names(kind, build)}
    if kind == "training":
        references["training"]["gpu"] = 1
    return dict(selection=ctrl.SELECTION, source_sha=SHA, gpu=0, download_missing=True, kind=kind, build=build,
                mode=mode, references=references) | changes


def pack(values):
    return struct.pack(f"<{len(values)}f", *values)


def save(path, values):
    path.write_bytes(pack(values))
    return path


class Limits(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_zero_variants_are_v1_exactly(self):
        primary = save(self.root / "p", [4., 1., .25, -2., 3., .1])
        shadow = save(self.root / "s", [4.01, 1.003, .2, -2.2, 3.1, .13])
        old = art.quant.analyze_matrix(primary, shadow, [2, 3], None, [0])
        for variants in ({}, {role: primary for role in art.VARIANTS}):
            new = art.measure(primary, shadow, variants, [2, 3], True)
            self.assertEqual(new["limits"]["v1"], list(old[0].values()))
            self.assertEqual(new["limits"]["v2"], new["limits"]["v1"])
            self.assertEqual(new["top"], [list(pair) for pair in zip(old[1], old[2], strict=True)])
        self.assertEqual(new["changed"], dict.fromkeys(art.VARIANTS, 0))

    def test_formula_and_changed_count(self):
        self.assertEqual(art.combine([1., 2., 4.], [[3., 1., 9.], [2., 5., 1.]]), [4., 7., 25.])
        # A better variant never lowers a limit below v1.
        self.assertEqual(art.combine([1., 2., 4.], [[0., 0., 0.]]), [2., 4., 16.])
        primary, shadow = save(self.root / "p", [4., 1., 0.]), save(self.root / "s", [4., 1.5, 0.])
        record = art.measure(primary, shadow, dict(v1=save(self.root / "v", [4., 2.5, 0.])), [1, 3], False)
        self.assertEqual((record["errors"]["v0"][0], record["errors"]["v1"][0]), (.5, 1.))
        self.assertEqual(record["limits"]["v2"][0], 1.5)
        self.assertAlmostEqual(record["limits"]["v2"][1], 1.5 / math.sqrt(3))
        cosine = [record["errors"][role][2] for role in ("v0", "v1")]
        self.assertAlmostEqual(record["limits"]["v2"][2], (math.sqrt(cosine[0]) + math.sqrt(cosine[1])) ** 2)
        self.assertEqual(record["changed"], dict(v1=1))

    def test_native_grade_reports_both_versions(self):
        primary, native = save(self.root / "p", [4., 1., 0.]), save(self.root / "n", [4., 2.25, 0.])
        limits = dict(v1=[1., 1., 1.], v2=[1.5, 1., 1.])
        result = art.grade(primary, native, [1, 3], limits, [[0, 3.]])
        self.assertEqual((result["v1"]["accepted"], result["v1"]["rejected_by"]), (False, ["max_abs"]))
        self.assertTrue(result["v2"]["accepted"])
        self.assertEqual(art.require_native({"a": result}), dict(v1=["a"], v2=[]))
        result["v2"]["accepted"] = False
        with self.assertRaisesRegex(ValueError, "v2 limits"):
            art.require_native({"a": result})
        # The top-token rule keeps its margin of twice the limit.
        flipped = save(self.root / "f", [1., 4., 0.])
        wide = dict(v1=[1.4, 9., 9.], v2=[1.5, 9., 9.])
        result = art.grade(primary, flipped, [1, 3], wide, [[0, 3.]])
        self.assertIn("top_id", result["v1"]["rejected_by"])
        self.assertNotIn("top_id", result["v2"]["rejected_by"])

    def test_control_verdicts(self):
        result = lambda v1, v2: dict(v1=dict(accepted=v1), v2=dict(accepted=v2))
        self.assertEqual(art.judge("rope-bf16", dict(a=result(False, False), b=result(True, True)))["verdict"], "rejected")
        lost = art.judge("rope-bf16", dict(a=result(False, True), b=result(True, True)))
        self.assertEqual((lost["verdict"], lost["newly_accepted"]), ("method-rejected", ["a"]))
        self.assertEqual(art.judge("kv-unquantized", dict(a=result(True, True)))["verdict"], "gap")
        self.assertEqual(art.judge("vision-ln-bf16", dict(a=result(False, True)))["verdict"], "report-only")

    def test_training_units_reproduce_v1(self):
        spec = art.training.spec
        key = "sft.updated.w"
        layout = {"sft.logits": {}, "sft.loss": {}, key: {}}
        old = [1., 2., 3., 4., 5., 6.]
        primary = {"sft.logits": [1., 2., 3., -1.], "sft.loss": [2.], key: [x + .1 * i for i, x in enumerate(old, 1)]}
        shadow = {"sft.logits": [1.1, 2., 3., -1.2], "sft.loss": [2.25], key: [x + .11 * i for i, x in enumerate(old, 1)]}
        wide = {"sft.logits": [1., 2.4, 3., -1.], "sft.loss": [3.], key: [x + .15 * i for i, x in enumerate(old, 1)]}
        with patch.object(spec, "layout", return_value=layout), patch.object(spec, "VOCAB", 2), \
                patch.object(spec, "initial_values", return_value={"w": pack(old)}):
            sealed = art.training.compare(primary, shadow, primary)
            limits = art.measure_training(primary, shadow, dict(v1=primary))
            for unit, name, index in (("sft.logits[0]", "sft.logits", 0), ("sft.logits[1]", "sft.logits", 1)):
                self.assertEqual(limits[unit]["limits"]["v2"], sealed[name][index]["limits"])
            self.assertEqual(limits["sft.loss[0]"]["limits"]["v2"], [sealed["sft.loss"][0]["limit"]])
            self.assertEqual(limits[key]["limits"]["v2"], sealed[key]["limits"])
            limits = art.measure_training(primary, shadow, dict(v1=primary, v2=wide))
            self.assertEqual(limits["sft.loss[0]"]["limits"], dict(v1=[.5], v2=[1.]))
            graded = art.grade_training(primary, wide, limits)
            self.assertFalse(graded[key]["v1"]["accepted"])
            zero = dict(primary, **{"sft.logits": [0.] * 4})
            self.assertFalse(art.grade_training(primary, zero, limits)["sft.logits[0]"]["v2"]["accepted"])

    def test_floors_are_kept(self):
        floor = art.training.spec.CALIBRATION["fp32_floor"]
        self.assertEqual(art.training_bounds([2., 1.], False, [[0., 0., 0.]] * 2), [2 * floor, 2 * floor, floor**2])
        self.assertEqual(art.training_bounds(3., True, [[0.], [0.]]), [3 * floor])


class Schedule(unittest.TestCase):
    def test_chunk_geometry_covers_media_and_adapter_cases(self):
        for case in art.quant.cases():
            prompt, forced = len(case["input_ids"]), len(case["forced_ids"])
            for seed in range(1, 9):
                steps = art.prompt_steps(seed, prompt, forced)
                if seed % 2:
                    self.assertIsNone(steps)
                    continue
                self.assertEqual(sum(steps), prompt + forced)
                self.assertEqual(steps[-forced:], [1] * forced)
                self.assertTrue(max(steps) <= 256 if seed in (2, 6) else steps[0] == prompt)
                tiles = art.attention_tiles(seed, steps)
                self.assertEqual(sum(tiles), sum(steps))
                self.assertLessEqual(max(tiles), 256 if seed in (2, 6) else 128)
        self.assertEqual(art.prompt_steps(2, 600, 2), [256, 256, 88, 1, 1])
        self.assertEqual(art.attention_tiles(4, [300, 1]), [128, 128, 44, 1])

    def test_inventory_sizes_fit_their_caps(self):
        kinds = [("bf16", "bf16", "native-bf16kv"), ("training", "bf16", "native-bf16kv")]
        kinds += [(kind, build, mode) for kind in ("quant", "adapter") for build, modes in ctrl.formats.MODES.items() for mode in modes]
        for kind, build, mode in (*kinds, ("adapter", "bf16", "native-bf16kv")):
            value = dict(kind=kind, build=build, mode=mode)
            size = sum(art.inventory(value).values())
            self.assertLess(size + art.MAX_METADATA, art.MAX_BYTES[kind], value)
            self.assertEqual("kv-unquantized" in art.controls(value), mode.endswith("-q4kv"))


class Requests(unittest.TestCase):
    def test_exact_requests_on_both_cards(self):
        for value in (request(), request("quant", "int4", "w4a8-q4kv"), request("adapter"),
                      request("adapter", "candle_q8", "w8a16-bf16kv"), request("training")):
            for gpu in (0, 1):
                ctrl.exact_request(dict(value, gpu=gpu), SHA)
        policies = [ctrl.exact_request(request(gpu=gpu), SHA)["cudaDeviceUuid"] for gpu in (0, 1)]
        self.assertEqual(len(set(policies)), 2)
        for wrong in (request(gpu=2), request(gpu=True), dict(request(), kind="draft"),
                      dict(request(), build="int4"), dict(request("quant", "int4", "w4a8-q4kv"), mode="mixed-bf16kv"),
                      dict(request(), references={}), dict(request("adapter", "mlx_q8", "native-bf16kv"),
                                                           references=request("adapter")["references"]),
                      dict(request(), extra=1), dict(request(), source_sha="c" * 40)):
            with self.assertRaises(ValueError):
                ctrl.exact_request(wrong, SHA)

    def test_plan_binds_equations_and_the_registered_route(self):
        plan = ctrl.document(request("adapter", "mlx_q8", "native-bf16kv"), dict(revision=SHA, tree="t"))
        self.assertTrue({ctrl.CHILD, "scripts/ci/glimmer_reference_model.py", f"{ctrl.CALLER}#{ctrl.SELECTION}"} <= set(plan["files"]))
        self.assertEqual(plan["model"]["build"], "mlx_q8")
        text = (ctrl.ROOT / ctrl.CALLER).read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            ctrl.caller_route(text.replace(f"uses: ./{ctrl.WORKFLOW}", "uses: ./other.yml"))

    def test_native_requests_take_explicit_v2_limits_only(self):
        self.assertIsNone(art.requested({}))
        self.assertEqual(art.requested({art.FIELD: COORDINATE}), COORDINATE)
        for wrong in ({}, dict(COORDINATE, run_id=0), dict(COORDINATE, artifact_sha256="x")):
            with self.assertRaises(ValueError):
                art.requested({art.FIELD: wrong})
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            art.requested({art.FIELD: COORDINATE}, "component")
        bound = dict(coordinate=COORDINATE)
        art.require_bound({}, None)
        art.require_bound({art.FIELD: COORDINATE}, bound)
        for value, limits in (({}, bound), ({art.FIELD: COORDINATE}, None), ({art.FIELD: dict(COORDINATE, run_id=9)}, bound)):
            with self.assertRaisesRegex(ValueError, "exactly the v2 limits"):
                art.require_bound(value, limits)
        # Each native controller refuses a named but missing artifact before it reads any row.
        document = dict(request={art.FIELD: COORDINATE})
        with patch.object(quant_native, "component_controller", return_value=None), self.assertRaisesRegex(ValueError, "exactly"):
            quant_native.verify_child(document, None, None, None, None, None)
        with self.assertRaisesRegex(ValueError, "exactly"):
            glimmer_native.target_comparison(document, None, None)
        with self.assertRaisesRegex(ValueError, "exactly"):
            native_training.child_result(document, None, None, None, None)

    def test_v2_limits_from_changed_equations_are_refused(self):
        ctrl.verify_ancestry(SHA, SHA)
        with self.assertRaises(subprocess.CalledProcessError):
            ctrl.verify_ancestry("a" * 40, SHA)


class Artifact(unittest.TestCase):
    """One synthetic matrix through report, receipt and readback."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.sealed, self.root = Path(temporary.name) / "sealed", Path(temporary.name) / "variants"
        self.sealed.mkdir()
        self.root.mkdir()
        for active in (patch.object(art, "matrices", return_value={"short.logits": MATRIX}),
                       patch.object(ctrl, "verify_execution")):
            active.start()
            self.addCleanup(active.stop)
        self.request = request()
        self.coordinate = dict(COORDINATE, source_sha=SHA)
        self.references = dict(bf16=(COORDINATE, self.sealed, "e" * 64))
        save(self.sealed / MATRIX["primary"], [4., 1., 0.])
        save(self.sealed / MATRIX["shadow"], [4., 1.5, 0.])

    def publish(self, variant=(4., 1.25, 0.), control=(1., 4., 0.)):
        for role in art.VARIANTS:
            save(self.root / f"{role}.short.logits.f32le", variant)
        save(self.root / "rope-bf16.short.logits.f32le", control)
        tree = subprocess.check_output(["git", "rev-parse", SHA + "^{tree}"], cwd=ctrl.ROOT, text=True).strip()
        plan = ctrl.document(self.request, dict(revision=SHA, tree=tree))
        write = lambda name, value: (self.root / name).write_text(json.dumps(value), encoding="utf-8")
        write("child.json", dict(schema=art.SCHEMA, request=self.request, v0=art.sealed_digests(self.request, self.sealed), incomplete={}))
        write("device.json", {})
        report = art.compute_report(self.request, self.sealed, self.root)
        write("report.json", report)
        files = {path.name: art.quant.file_digest(path) for path in self.root.iterdir() if path.name != "receipt.json"}
        write("receipt.json", dict(schema=art.SCHEMA, plan=plan, plan_sha256=ctrl.quant.plan_sha256(plan), run_id=1, run_attempt=1,
                                   accepted=report["accepted"], references=dict(bf16="e" * 64), device={}, argv=[], supervision={},
                                   files=files))
        return report

    def verify(self, **options):
        return art.verify_directory(self.root, self.coordinate, self.references, **options)

    def rewrite(self, name, change):
        value = json.loads((self.root / name).read_text())
        change(value)
        (self.root / name).write_text(json.dumps(value))

    def test_accepted_artifact_grades_native_rows(self):
        report = self.publish()
        self.assertEqual(report["controls"]["rope-bf16"]["verdict"], "rejected")
        self.assertEqual(report["matrices"]["short.logits"]["changed"], dict.fromkeys(art.VARIANTS, 1))
        self.assertEqual(report["matrices"]["short.logits"]["controls"]["rope-bf16"]["changed"], 2)
        bound = self.verify()
        native = save(self.sealed.parent / "native", [4., 1.75, 0.])
        rows = art.native_rows(bound, "short.logits", native, self.sealed, dict(bf16_fidelity=None), [0])
        self.assertEqual((rows["errors"]["max_abs"], rows["limits"]["max_abs"]), (.75, 1.))
        self.assertNotIn("bf16_fidelity", rows)
        art.recheck(bound)
        save(self.root / "v1.short.logits.f32le", [4., 9., 0.])
        with self.assertRaisesRegex(ValueError, "changed during"):
            art.recheck(bound)

    def test_method_rejection_is_published_but_never_consumed(self):
        # One wide variant makes v2 accept a control that v1 rejects.
        report = self.publish(variant=(4., 3.5, 0.), control=(4., 2.25, 0.))
        self.assertEqual(report["controls"]["rope-bf16"]["verdict"], "method-rejected")
        self.assertFalse(self.verify(accepted=False)["report"]["accepted"])
        with self.assertRaisesRegex(ValueError, "must-reject"):
            self.verify()

    def test_tampered_or_mismatched_artifacts_are_refused(self):
        def limit(value):
            value["matrices"]["short.logits"]["limits"]["v2"][0] *= 2

        cases = [
            lambda: save(self.root / "v4.short.logits.f32le", [4., 2., 0.]),
            lambda: (self.root / "v4.short.logits.f32le").unlink(),
            lambda: (self.root / "extra").write_text("x"),
            lambda: self.rewrite("report.json", limit),
            lambda: self.rewrite("child.json", lambda v: v["v0"].update({MATRIX["primary"]: "0" * 64})),
            lambda: self.rewrite("receipt.json", lambda v: v.update(accepted=1)),
            lambda: self.rewrite("receipt.json", lambda v: v["plan"]["files"].update({ctrl.CHILD: "0" * 64})),
            lambda: self.references.update(bf16=(COORDINATE, self.sealed, "f" * 64)),
            lambda: self.references.update(bf16=(dict(COORDINATE, run_id=7), self.sealed, "e" * 64)),
            lambda: self.coordinate.update(run_id=5),
            lambda: save(self.sealed / MATRIX["primary"], [4., 1.125, 0.]),
        ]
        for index, tamper in enumerate(cases):
            with self.subTest(index):
                self.references = dict(bf16=(COORDINATE, self.sealed, "e" * 64))
                self.coordinate["run_id"] = 1
                (self.root / "extra").unlink(missing_ok=True)
                self.publish()
                self.verify()
                tamper()
                with self.assertRaises((ValueError, OSError)):
                    self.verify()

    def test_resealed_limits_must_follow_from_the_raw_rows(self):
        self.publish()
        self.rewrite("report.json", lambda v: v["matrices"]["short.logits"]["limits"]["v2"].__setitem__(0, 9.))
        sha = art.quant.file_digest(self.root / "report.json")
        self.rewrite("receipt.json", lambda v: v["files"].update({"report.json": sha}))
        with self.assertRaisesRegex(ValueError, "raw variant rows"):
            self.verify()


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "safetensors")), "needs PyTorch")
class Permutations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from scripts.ci import glimmer_variants_model as model
        cls.torch, cls.model = torch, model

    def integers(self, *shape, seed=0):
        return self.torch.randint(-8, 8, shape, generator=self.torch.Generator().manual_seed(seed)).float()

    def test_exact_integers_do_not_change(self):
        torch, F = self.torch, self.torch.nn.functional
        x, w, bias = self.integers(5, 32), self.integers(7, 32, seed=1), self.integers(7, seed=2)
        for backward in (False, True):
            with self.model.Order(3, backward).scope("layer"):
                self.assertTrue(torch.equal(F.linear(x, w, bias), (x.unsqueeze(1) * w).sum(-1) + bias))
                a, b = self.integers(2, 5, 16), self.integers(2, 16, 4, seed=1)
                expected = (a.unsqueeze(-1) * b.unsqueeze(1)).sum(2)
                self.assertTrue(torch.equal(torch.bmm(a, b), expected))
                self.assertTrue(torch.equal(a @ b, expected))

    def test_attention_uses_one_key_order_and_restores_it(self):
        torch = self.torch
        order = self.model.Order(1, False)
        scores = torch.zeros(1, 2, 8)
        scores[..., 4:] = -math.inf
        value = self.integers(1, 8, 3)
        with order.scope("layer"):
            probs = scores.softmax(-1)
            self.assertTrue(torch.equal(probs[0, 0], torch.tensor([.25] * 4 + [0.] * 4)))
            self.assertTrue(torch.equal(torch.bmm(probs, value)[0, 0], value[0, :4].mean(0)))
            scores.softmax(-1)
            with self.assertRaisesRegex(ValueError, "softmax"):
                torch.bmm(torch.ones(1, 2, 9), torch.ones(1, 9, 3))

    def test_order_repeats_by_seed_module_and_tile(self):
        def orders(seed, name):
            seen = []
            order = self.model.Order(seed, False)
            with order.scope("caller"), order.scope(name, root=True):
                for _ in range(2):
                    seen.append(order.next("linear", 64, "cpu")[0].tolist())
            return seen

        first = orders(1, "a")
        self.assertEqual(first, orders(1, "a"))
        self.assertEqual(sorted(first[0]), list(range(64)))
        self.assertEqual(len({tuple(row) for row in (*first, *orders(2, "a"), *orders(1, "b"))}), 6)

    def test_gradients_are_exact_and_recomputation_repeats(self):
        torch, F = self.torch, self.torch.nn.functional
        from torch.utils.checkpoint import checkpoint
        x, w, factor = torch.randn(6, 16), torch.randn(5, 16), torch.randn(16, 16)
        order = self.model.Order(5, True)

        def block(value):
            with order.scope("block", root=True):
                return F.linear(F.linear(x, value), w)

        grads = []
        for run in (block, lambda value: checkpoint(block, value, use_reentrant=False)):
            value = factor.clone().requires_grad_()
            run(value).square().sum().backward()
            grads.append(value.grad)
        self.assertTrue(torch.equal(*grads))
        integer = self.integers(16, 16).requires_grad_()
        with order.scope("block", root=True):
            F.linear(x.round(), integer).sum().backward()
        self.assertTrue(torch.equal(integer.grad, x.round().sum(0).expand(16, 16)))

    def packed(self, role):
        """A two-group affine INT4 projection with exact integer products."""
        torch = self.torch
        name = "model.toy"
        codes = torch.arange(3 * 256, dtype=torch.uint8).reshape(3, 256)
        weights = {name + ".weight_packed": codes, name + ".weight_offset": torch.tensor([[0., -8.], [1., 0.], [0., 2.]]),
                   name + ".weight_scale": torch.tensor([[1., .5], [2., 1.], [.25, 4.]])}
        config = dict(text_config={}, vision_config={})
        net = self.model.build("quant", role, (config, weights, torch.float32, "int4", "w4a8-q4kv", {}))
        net.dense = {name + ".weight": ("BF16", [3, 512])}
        return net, name

    def test_quantization_groups_and_chunks_keep_exact_results(self):
        torch = self.torch
        quant = self.model.quant
        x = self.integers(11, 512) * 4
        inputs = []
        activation = lambda value: (inputs.append(value.clone()), (value.round(), torch.ones(len(value), 1)))[1]
        with patch.object(quant, "DEVICE", torch.device("cpu")), patch.object(quant, "ROW_TILE", 2), \
                patch.object(quant, "per_token_int8", side_effect=activation):
            net, name = self.packed("v0")
            expected = net.linear(x, name)
            for role, steps in (("v1", None), ("v2", [4, 4, 1, 1, 1]), ("v4", [9, 1, 1])):
                net, name = self.packed(role)
                net.steps, net.predictors = steps, 3
                inputs.clear()
                with patch.object(quant.QuantReference, "matrix", autospec=True,
                                  side_effect=quant.QuantReference.matrix) as decode:
                    self.assertTrue(torch.equal(net.linear(x, name), expected))
                # The quantizer sees the original order, and each tile is decoded once.
                self.assertTrue(torch.equal(torch.cat(inputs), x))
                self.assertEqual(decode.call_count, 2)
            net.linear(x[:3], name)
            with self.assertRaisesRegex(ValueError, "rows"):
                net.linear(x[:5], name)
            net.in_vision = True
            net.linear(x[:5], name)

    def test_adapter_tiles_can_be_chunked(self):
        torch = self.torch
        name = "model.toy"
        x, weights = self.integers(11, 32), {name + ".weight": self.integers(6, 32, seed=1).bfloat16()}
        slots = {name: (self.integers(2, 32, seed=2), self.integers(6, 2, seed=3), .5)}
        results = []
        with patch.object(self.model.quant, "ROW_TILE", 4):
            for role, steps in (("v0", None), ("v3", None), ("v6", [8, 1, 1, 1])):
                net = self.model.build("adapter", role, (dict(text_config={}, vision_config={}), weights, torch.float32,
                                                         "bf16", "native-bf16kv", {}, slots))
                net.dense = {name + ".weight": ("BF16", [6, 32])}
                net.steps, net.predictors = steps, 3
                results.append(net.linear(x, name))
        self.assertTrue(all(torch.equal(result, results[0]) for result in results))

    def test_a_variant_must_finish_and_a_failed_control_is_recorded(self):
        import contextlib
        import numpy as np
        model = self.model
        layout = {"sft.loss": dict(offset=0, shape=[1]), "grpo.loss": dict(offset=1, shape=[1])}
        job = dict(token_ids=[1, 2])
        toy = lambda *args: type("Net", (), dict(logits=lambda self, ids, rows: None))()
        with patch.object(model, "build", side_effect=toy), \
                patch.object(model, "patched", side_effect=lambda net: contextlib.nullcontext()), \
                patch.object(model.spec, "layout", return_value=layout), \
                patch.object(model.training, "supervised", return_value={"sft.loss": np.array([2.], dtype="<f4")}), \
                patch.object(model.training, "group", side_effect=ValueError("7 is not in list")):
            with self.assertRaisesRegex(ValueError, "v3 left the sampled support"):
                model.training_role("v3", {}, {}, job, {})
            data, reasons = model.training_role("lora-scale", {}, {}, job, {})
        self.assertEqual((data, reasons), (pack([2., 0.]), ["7 is not in list"]))

    def test_controls_change_one_operation_and_restore_the_modules(self):
        torch, bf16 = self.torch, self.model.bf16
        config = dict(text_config={}, vision_config={})
        net = self.model.build("bf16", "rope-bf16", (config, {}, torch.bfloat16))
        original = bf16.frequencies
        with patch.object(bf16, "DEVICE", torch.device("cpu")):
            positions = torch.arange(3)
            exact = original(positions, 8, 10000.)
            with self.model.patched(net):
                rounded = self.model.quant.frequencies(positions, 8, 10000.)
        self.assertIs(self.model.quant.frequencies, original)
        self.assertTrue(torch.equal(rounded, torch.outer(positions.float(), exact[1].bfloat16().float())))
        self.assertFalse(torch.equal(rounded, exact))
        net = self.model.build("quant", "kv-unquantized", (config, {}, torch.bfloat16, "int4", "w4a8-q4kv", {}))
        self.assertEqual(net.mode, "w4a8-bf16kv")
        with self.assertRaises(ValueError):
            self.model.build("quant", "kv-unquantized", (config, {}, torch.bfloat16, "int4", "w4a8-bf16kv", {}))


if __name__ == "__main__":
    unittest.main()
