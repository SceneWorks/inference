"""CPU checks of the v3 pass rule child with synthetic tensors. No model, checkpoint or GPU is used."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_draft_reference_formats as fmt, glimmer_pass_rules as rules
from scripts.ci import glimmer_pass_rules_artifact as art, glimmer_second_inputs as inputs


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("torch", "numpy", "safetensors")), "needs PyTorch")
class Child(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from scripts.ci import glimmer_pass_rules_model as model
        cls.torch, cls.model = torch, model

    def random(self, *shape, seed=0):
        return self.torch.randn(shape, generator=self.torch.Generator().manual_seed(seed))

    def integers(self, *shape, seed=0):
        return self.torch.randint(-8, 8, shape, generator=self.torch.Generator().manual_seed(seed)).float()


class Orders(Child):
    def test_the_eight_limit_runs_are_the_orders_of_v2(self):
        order, sealed = self.model.make_order("v-3", True), self.model.variants.Order(3, True)
        self.assertIs(type(order), type(sealed))
        self.assertEqual(vars(order).get("seed"), vars(sealed).get("seed"))
        self.assertFalse(self.model.parse("v-3")[2])


class Structural(Child):
    def test_tiles_are_added_one_after_another_in_fp32(self):
        torch = self.torch
        # 2^24 + 1 + 1 loses both ones, but a tile that sums the ones first keeps them.
        values = torch.tensor([[2.**24, 0., 1., 1.]])
        ones = torch.ones(1, 4)
        self.assertEqual(self.model.Contract.apply(values, ones, True, 4).item(), 2.**24)
        self.assertEqual(self.model.Contract.apply(values, ones, True, 2).item(), 2.**24 + 2)

    def test_exact_integers_and_gradients_do_not_change(self):
        torch, F = self.torch, self.torch.nn.functional
        for seed in (3101, 3102, 3103, 3104):
            order = self.model.Structural(seed, True)
            self.assertEqual(order.count, rules.tile_count(seed))
            x, w = self.integers(5, 33).requires_grad_(), self.integers(7, 33, seed=1).requires_grad_()
            a, b = self.integers(2, 5, 16).requires_grad_(), self.integers(2, 16, 4, seed=1).requires_grad_()
            seeds = self.integers(5, 7, seed=4), self.integers(2, 5, 4, seed=5)
            with order.scope("layer"):
                results = F.linear(x, w), torch.bmm(a, b)
            expected = F.linear(x, w), torch.bmm(a, b)
            for result, plain, seeded in zip(results, expected, seeds):
                self.assertTrue(torch.equal(result, plain))
            got = torch.autograd.grad(results, (x, w, a, b), seeds)
            for left, right in zip(got, torch.autograd.grad(expected, (x, w, a, b), seeds)):
                self.assertTrue(torch.equal(left, right))

    def test_nonlinear_operations_stay_close_and_change_bits(self):
        torch, F = self.torch, self.torch.nn.functional
        rms = self.model.bf16.rms
        scores = (self.random(4, 6, 300) * 3).requires_grad_()
        value, scale = self.random(9, 300, seed=1).requires_grad_(), self.random(300, seed=2).requires_grad_()
        order = self.model.Structural(3101, True)
        with order.scope("layer"):
            order.local.keys = None
            got = dict(softmax=scores.softmax(-1), sigmoid=value.sigmoid(), silu=F.silu(value))
            order.local.keys = None
            got["rms"] = order.rms(value, 1e-5, scale, 1)
        plain = dict(softmax=scores.softmax(-1), sigmoid=value.sigmoid(), silu=F.silu(value), rms=rms(value, 1e-5, scale, 1))
        for name, expected in plain.items():
            # PyTorch's CPU sigmoid and SiLU use the same formula, so only their calls are checked, below.
            self.assertTrue(name in ("sigmoid", "silu") or not torch.equal(got[name], expected), name)
            torch.testing.assert_close(got[name], expected, rtol=1e-5, atol=1e-6)
            leaves = [scores] if name == "softmax" else [value, scale] if name == "rms" else [value]
            seed = self.random(*expected.shape, seed=9)
            for left, right in zip(torch.autograd.grad(got[name], leaves, seed), torch.autograd.grad(expected, leaves, seed)):
                torch.testing.assert_close(left, right, rtol=2e-4, atol=2e-5)

    def test_sigmoid_and_silu_use_the_explicit_exponential(self):
        order, value = self.model.Structural(3101, False), self.random(4)
        for name in ("sigmoid", "silu"):
            with patch.object(order, name, return_value="explicit") as call, order.scope("layer"):
                result = value.sigmoid() if name == "sigmoid" else self.torch.nn.functional.silu(value, inplace=True)
            self.assertEqual((result, call.call_count), ("explicit", 1))

    def test_bf16_results_are_rounded_once(self):
        torch, F = self.torch, self.torch.nn.functional
        x, w = self.random(5, 640).bfloat16(), self.random(7, 640, seed=1).bfloat16()
        with self.model.Structural(3104, False).scope("layer"):
            result = F.linear(x, w)
        self.assertEqual(result.dtype, torch.bfloat16)
        exact = (x.double() @ w.double().T)
        self.assertLess(((result.double() - exact).abs() / exact.abs().clamp(min=1.)).max().item(), 2**-7)

    def test_a_permuted_seed_equals_the_v2_implementation(self):
        torch, F = self.torch, self.torch.nn.functional
        x, w = self.random(5, 640), self.random(7, 640, seed=1)
        orders = self.model.make_order("a-1001", False), self.model.variants.Order(1001, False)
        results = []
        for order in orders:
            with order.scope("layer"):
                results.append(F.linear(x, w))
        self.assertTrue(torch.equal(*results))
        self.assertIsInstance(self.model.make_order("d2-3101", False), self.model.Structural)
        self.assertNotIsInstance(self.model.make_order("d1-3001", False), self.model.Structural)
        self.assertTrue(all(self.model.make_order(role, False) is None for role in ("s", "v0", "control-one-head")))

    def test_roles_name_their_activation_dtype(self):
        parse = self.model.parse
        self.assertEqual(parse("s"), ("s", None, True))
        self.assertEqual(parse("v0"), ("v0", None, False))
        self.assertEqual(parse("d2-3105-fp32"), ("d2", 3105, True))
        self.assertEqual(parse("f-4001"), ("f", 4001, True))
        self.assertEqual(parse("control-gate-detached-fp32"), ("control", "gate-detached", True))
        self.assertEqual(parse("control-rope-bf16"), ("control", "rope-bf16", False))


class ToyDraft(Child):
    """The draft class at 64 features against the sealed class, with random BF16 weights."""

    HIDDEN, VOCAB = 64, 97

    def setUp(self):
        torch, model = self.torch, self.model
        cases = (dict(name="short", context_end=5, block_rows=4, proposal_depth=3, anchor=3),
                 dict(name="window", context_end=20, block_rows=3, proposal_depth=2, anchor=9))
        for change in (patch.object(fmt, "HIDDEN", self.HIDDEN), patch.object(fmt, "VOCAB", self.VOCAB), patch.object(fmt, "MASK", 5),
                       patch.object(fmt, "WINDOW", 16), patch.object(fmt, "CASES", cases),
                       patch.object(fmt, "COUNTS", {"bf16": 81}), patch.object(model.draft, "DEVICE", torch.device("cpu")),
                       patch.object(model.bf16, "DEVICE", torch.device("cpu"))):
            change.start()
            self.addCleanup(change.stop)
        shapes = self.shapes()
        change = patch.object(fmt, "expected_draft", return_value=shapes)
        change.start()
        self.addCleanup(change.stop)
        self.weights = {name: (self.random(*shape, seed=index) * (.1 if len(shape) > 1 else .01) + (len(shape) == 1)).bfloat16()
                        for index, (name, (_, shape)) in enumerate(shapes.items())}
        self.target = {"model.language_model.embed_tokens.weight": self.random(self.VOCAB, self.HIDDEN, seed=900).bfloat16(),
                       "lm_head.weight": self.random(self.VOCAB, self.HIDDEN, seed=901).bfloat16()}
        self.cases = cases

    def shapes(self):
        """fmt.expected_draft without its payload check. The attention and inner widths stay."""
        captured = {}
        with patch.object(fmt, "PAYLOAD", {"bf16": None}), patch.object(fmt.math, "prod", return_value=0):
            try:
                fmt.expected_draft("bf16")
            except ValueError as error:
                captured = error.__traceback__.tb_next.tb_frame.f_locals["result"]
        return captured

    def reference(self, dtype):
        return self.model.bf16.Reference(dict(text_config={}, vision_config={}), self.target, dtype)

    def output(self, role, case, sealed, which="first"):
        net = self.model.Draft(self.weights, "bf16", role, which)
        with self.torch.inference_mode(), self.model.patched(net):
            body, heads = net.forward(case, self.reference(net.dtype), {"bf16": self.reference(net.dtype)}, {"bf16": sealed})
        return dict(body, **{key: value for key, value in heads["bf16"].items()}), net

    def test_v0_reproduces_the_sealed_class(self):
        for case in self.cases:
            sealed = self.model.draft.OriginalDraft(self.weights, "bf16")
            with self.torch.inference_mode():
                expected = sealed.forward(case, self.reference(self.torch.bfloat16))
            got, net = self.output("v0", case, None)
            own = got.pop("actual_selector_scores")
            self.assertEqual(set(got), set(expected))
            for name, matrix in expected.items():
                self.assertTrue(self.torch.equal(got[name], matrix), name)
            self.assertTrue(self.torch.equal(own, expected["selector_scores"]))
            self.assertEqual(net.used, set(self.weights))

    def campaign(self, heads, roles, **patches):
        """The whole draft campaign of the child on the toy draft. Returns (child record, device record)."""
        m, torch = self.model, self.torch
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root, shapes = Path(temporary.name), {}
        for case in self.cases:
            got, _ = self.output("v0", case, None)
            got.pop("actual_selector_scores")
            shapes[case["name"]] = {name: list(value.shape) for name, value in got.items()}
            for head in heads:
                (root / head).mkdir(exist_ok=True)
                for name, value in got.items():
                    data = value.cpu().numpy().astype("<i4").tobytes() if name == "candidate_ids" else m.floats(value)
                    (root / head / m.draft_artifact.matrix_file(case, name)).write_bytes(data)
        (root / "out").mkdir()
        plan = dict(request=dict(input="first", build="toy"), model={}, bf16_model={}, source=dict(revision=""), draft=dict(tier="bf16"))
        paths = dict(snapshot=".", draft=".", sealed={head: str(root / head) for head in heads})
        with patch.object(fmt, "matrix_shapes", side_effect=lambda case: shapes[case["name"]]), \
                patch.dict(m.controller.BODIES, toy={head: ("candle-cuda", "bf16", "mode") for head in heads}), \
                patch.object(m.draft, "target_checkpoint", return_value=(dict(text_config={}, vision_config={}), self.target, {}, None)), \
                patch.object(m.draft, "draft_checkpoint", return_value=self.weights), \
                patch.object(torch.cuda, "memory_allocated", return_value=1), patch.object(rules, "roles", return_value=roles):
            return m.draft_campaign(plan, paths, root / "out")

    def test_two_heads_share_one_embedding(self):
        roles = ("s", "v0", "a-1001", "d2-3101", "control-window")
        for heads in (("one",), ("one", "two")):
            child, device = self.campaign(heads, roles)
            self.assertTrue(child["reproduced"])
            self.assertEqual(list(device["seconds"]), list(roles))

    def test_an_unused_target_tensor_stops_the_campaign_after_two_outputs(self):
        for name, value in (("model.language_model.embed_tokens.extra", 1), ("lm_head.extra", 2)):
            self.target[name] = self.target["lm_head.weight"]
            with patch.object(self.model, "write_draft", wraps=self.model.write_draft) as written, self.assertRaisesRegex(ValueError, "every paired target tensor"):
                self.campaign(("one", "two"), ("s", "v0", "a-1001"))
            self.assertEqual({call.args[0].name for call in written.call_args_list} - {"check"}, {"s", "v0"})
            del self.target[name]
        # A head that skips its own tensor is found although the other head read it.
        nets = {"bf16": {head: type("Net", (), dict(used=used)) for head, used in (("one", {"embed", "lm_head.weight"}), ("two", {"embed"}))}}
        with self.assertRaises(ValueError):
            self.model.check_used(nets, {"embed": 0, "lm_head.weight": 0})

    def test_every_variant_and_control_changes_the_output_it_names(self):
        case = self.cases[1]
        v0, _ = self.output("v0", case, None)
        ids = v0["candidate_ids"]
        rows = {}
        for role in ("s", "a-1001", "d2-3101", "d2-3104", *("control-" + name for name in rules.CONTROLS["draft"])):
            rows[role], net = self.output(role, case, ids)
            changed = {name for name, matrix in rows[role].items() if not self.torch.equal(matrix.float(), v0[name].float())}
            self.assertTrue(changed, role)
            self.assertEqual(net.used, set(self.weights))
        def first(role, *names):
            return [not self.torch.equal(rows[role][name], v0[name]) for name in names]
        self.assertEqual(first("control-projection-skip", "layer1_residual", "layer2_attn_post", "layer2_mlp_post"), [False, False, True])
        self.assertEqual(first("control-no-previous-row", "layer2_residual", "layer3_attn_post", "layer3_mlp_pre"), [False, False, True])
        self.assertEqual(first("control-one-head", "layer1_residual", "layer2_q_rope", "layer2_attn_post"), [False, False, True])
        self.assertEqual(first("control-conv-group", "layer3_residual", "layer4_attn_pre"), [False, True])
        group = rows["control-conv-group"]["layer4_attn_pre"] != v0["layer4_attn_pre"]
        self.assertEqual({int(i) // 16 for i in group.any(0).nonzero()}, {0})
        self.assertEqual(first("control-block-position", "context_fc", "layer0_context_k_rope", "layer0_q_norm", "layer0_q_rope"),
                         [False, False, False, True])
        self.assertEqual(first("control-context-row", "context_fc", "raw_embeddings"), [True, False])
        self.assertEqual(first("control-window", "layer0_q_rope", "layer0_context_v", "layer0_attn_post"), [False, False, True])
        self.assertEqual(first("control-rope-bf16", "layer0_q_norm", "layer0_context_k_rope"), [False, True])

    def test_the_difference_flag_is_true_for_every_real_control_and_false_for_v0(self):
        shapes, units = {}, art.units
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for case in self.cases:
                ids = None
                for role in ("v0", *("control-" + name for name in rules.CONTROLS["draft"])):
                    got, _ = self.output(role, case, ids)
                    ids = got["candidate_ids"] if ids is None else ids
                    heads = {"bf16": {key: got.pop(key) for key in ("raw_logits", "candidate_ids", "selector_scores", "actual_selector_scores")}}
                    shapes[case["name"]] = {name: list(matrix.shape) for name, matrix in {**got, **heads["bf16"]}.items() if name != "actual_selector_scores"}
                    with patch.object(fmt, "matrix_shapes", return_value=shapes[case["name"]]):
                        self.model.write_draft(root / role, case, got, heads)
            v0 = art.locate(root, "draft", "v0", "bf16")
            with patch.object(fmt, "matrix_shapes", side_effect=lambda case: shapes[case["name"]]), patch.dict(units._cache, clear=True):
                for name in rules.CONTROLS["draft"]:
                    role = "control-" + name
                    self.assertIs(units.differs("draft", role, art.locate(root, "draft", role, "bf16"), v0), True, name)
                    self.assertIs(units.differs("draft", role, v0, v0), False, name)

    def test_every_output_scores_the_sealed_candidates(self):
        case = self.cases[0]
        ids = self.torch.arange(16).expand(3, 16).clone()
        got, _ = self.output("a-1001", case, ids)
        rows = got["block_hidden"]
        senders = self.torch.cat((self.torch.full((1, 16), case["anchor"]), ids[:-1]))
        pred = self.weights["candidate_selector.predecessor_codebook"][senders].float()
        succ = self.weights["candidate_selector.successor_codebook"][ids].float()
        edges = self.torch.einsum("rsk,rk,rtk->rst", pred, got["selector_hidden"], succ)
        expected = edges + got["raw_logits"].gather(1, ids)[:, None, :]
        self.torch.testing.assert_close(got["selector_scores"], expected.flatten(1), rtol=1e-4, atol=1e-4)
        self.assertEqual(len(rows), 3)

    def test_second_taps_and_context_row(self):
        torch = self.torch
        positions = torch.arange(0, 4)
        second = self.model.Draft(self.weights, "bf16", "v0", "second").taps(positions)
        p, layer, f = 3, 25, 6
        self.assertEqual(second[p, 2, f].item(), ((19*p + 29*layer + 11*f + (p*f) % 89) % 257 - 128) / 128)
        plain = self.model.Draft(self.weights, "bf16", "v0", "first").taps(positions)
        self.assertEqual(plain[p, 2, f].item(), ((17*p + 31*layer + 13*f + (p*f) % 97) % 257 - 128) / 128)
        shifted = self.model.Draft(self.weights, "bf16", "control-context-row", "first").taps(positions)
        self.assertTrue(torch.equal(shifted[0], plain[0]))
        self.assertTrue(torch.equal(shifted[1:], plain[:-1]))

    def test_written_files_match_the_report_inventory(self):
        case_rows = {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for case in self.cases:
                got, _ = self.output("v0", case, None)
                heads = {"bf16": {key: got.pop(key) for key in ("raw_logits", "candidate_ids", "selector_scores", "actual_selector_scores")}}
                shapes = {name: list(matrix.shape) for name, matrix in {**got, **heads["bf16"]}.items() if name != "actual_selector_scores"}
                case_rows[case["name"]] = shapes
                with patch.object(fmt, "matrix_shapes", return_value=shapes):
                    self.model.write_draft(root / "raw/v0", case, got, heads)
            with patch.object(fmt, "matrix_shapes", side_effect=lambda case: case_rows[case["name"]]):
                expected = art.output_files("draft")
            lookup = art.locate(root / "raw", "draft", "v0", "bf16")
            self.assertEqual({path.resolve() for path in (root / "raw").rglob("*") if path.is_file()},
                             {lookup(name).resolve() for name in expected})
            for name, size in expected.items():
                self.assertTrue(size is None or lookup(name).stat().st_size == size, name)

    def test_quantized_projections_match_the_sealed_class(self):
        torch, model = self.torch, self.model
        n, k = 300, 512
        x = self.random(3, k).bfloat16()
        packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
        stored = {"int4": {"fc.weight_packed": packed, "fc.weight_scale": (self.random(n, k // 256, seed=2).abs() + .1).half(),
                           "fc.weight_offset": self.random(n, k // 256, seed=3).half()},
                  "nvfp4": {"fc.weight": packed, "fc.weight_scale": torch.randint(40, 80, (n, k // 16), dtype=torch.uint8),
                            "fc.weight_scale_2": torch.tensor(.01)}}
        for tier, weights in stored.items():
            with patch.object(fmt, "expected_draft", return_value={"fc.weight": ["BF16", [n, k]]}):
                sealed = model.draft.OriginalDraft(weights, tier).linear(x, "fc")
                self.assertTrue(torch.equal(model.Draft(weights, tier, "v0", "first").linear(x, "fc"), sealed), tier)
                shadow = model.Draft(weights, tier, "s", "first").linear(x.float(), "fc")
                self.assertEqual(shadow.dtype, torch.float32)
                self.assertTrue(torch.equal(shadow.bfloat16(), sealed), tier)


class DecoderControls(Child):
    """Controls of the decoder classes on synthetic operands."""

    def test_split_projection_rounds_two_halves(self):
        torch, F = self.torch, self.torch.nn.functional
        x, w = self.random(2, 64).bfloat16(), self.random(3, 64, seed=1).bfloat16()
        with self.model.SplitSum():
            got = F.linear(x, w)
        self.assertTrue(torch.equal(got, F.linear(x[:, :32], w[:, :32]) + F.linear(x[:, 32:], w[:, 32:])))

    def test_the_negated_gradient_belongs_to_two_factors(self):
        self.assertEqual(self.model.FLIPPED, tuple(name for name in self.model.spec.factors() if ".layers.0.self_attn.k_proj." in name))

    def test_one_head_is_removed_before_the_projection(self):
        value = self.torch.ones(1, 4096)
        kept = self.model.without_head(value)
        self.assertEqual(kept.sum().item(), 4096 - 128)
        self.assertEqual(kept[0, 7 * 128:8 * 128].abs().sum().item(), 0)

    def test_each_control_edits_the_net_it_names(self):
        spec, torch = self.model.spec, self.torch
        config = dict(text_config={}, vision_config={})
        slots = {spec.LANG + "layers." + suffix: (None, None, .5) for suffix in spec.TARGETS}

        def adapter(role):
            with patch.object(self.model.variants.CLASSES["adapter"], "__init__",
                              lambda net, *args: net.__dict__.update(slots=dict(slots), mode="w4a8-q4kv", dtype=args[2])):
                return self.model.build("adapter", role, (config, {}, "int4", "w4a8-q4kv", {}, slots), channel=5)

        down = self.model.DOWN_51
        self.assertTrue(all(value[2] == -.5 for value in adapter("control-lora-negated").slots.values()))
        self.assertEqual([name for name, value in adapter("control-lora-skip").slots.items() if value[2] == 0], [down])
        scaled = adapter("control-lora-scale").slots
        self.assertEqual({name: value[2] for name, value in scaled.items()},
                         {spec.LANG + "layers." + suffix: alpha / rank for suffix, (_, _, rank, alpha) in spec.TARGETS.items()})
        self.assertEqual(adapter("control-kv-unquantized").mode, "w4a8-bf16kv")
        self.assertEqual(adapter("control-one-channel").channel, 5)
        self.assertEqual(adapter("control-projection-skip").skipped, self.model.SKIPPED["adapter"])
        self.assertEqual((adapter("a-1010").seed, adapter("a-1010").steps), (rules.schedule(1010), None))
        self.assertEqual(adapter("s").dtype, torch.float32)
        with self.assertRaisesRegex(ValueError, "unknown adapter control"):
            adapter("control-window")
        slots.popitem()
        with self.assertRaisesRegex(ValueError, "all eight adapter targets"):
            adapter("control-lora-negated")


class ToyDecoder(Child):
    """The two decoder classes on the four-layer synthetic checkpoint of the BF16 reference."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        torch, bf16 = cls.torch, cls.model.bf16
        for module in (bf16, cls.model.quant, cls.model.training):
            device = patch.object(module, "DEVICE", torch.device("cpu"))
            device.start()
            cls.addClassCleanup(device.stop)
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        config = json.loads((bf16.FIXTURES / "geometry.json").read_bytes())["publisher"]["bf16"]["config"]
        with patch.object(torch.cuda, "memory_allocated", return_value=0):
            cls.config, cls.weights = bf16.checkpoint(Path(folder.name) / "tiny", bf16.tiny_checkpoint(Path(folder.name) / "tiny", config))
        cls.lang = cls.model.spec.LANG + "layers."
        cls.names = [cls.lang + suffix for suffix in ("1.self_attn.k_proj", "3.mlp.down_proj")]

    def setUp(self):
        dense = {name: ["BF16", list(weight.shape)] for name, weight in self.weights.items()}
        targets = {name.removeprefix(self.lang): (None, None, 4, 8) for name in self.names}
        for change in (patch.object(self.model.quant.fmt, "expand", return_value=dense), patch.object(self.model.spec, "TARGETS", targets),
                       patch.object(self.model, "SKIPPED", dict.fromkeys(rules.KINDS, self.lang + "2.mlp.down_proj")),
                       patch.object(self.model, "HEAD", dict.fromkeys(rules.KINDS, self.lang + "2.self_attn.o_proj")),
                       patch.object(self.model, "HEAD_WIDTH", 8), patch.object(self.model, "DOWN_51", self.names[1])):
            change.start()
            self.addCleanup(change.stop)

    def factors(self):
        result = {}
        for index, name in enumerate(self.names):
            out, inner = self.weights[name + ".weight"].shape
            result[name] = self.random(4, inner, seed=index), self.random(out, 4, seed=9 + index), .5
        return result

    def adapter(self, role, channel=None, dtype=None):
        case = dict(name="toy", media=[], input_ids=list(range(20, 60)), forced_ids=[7, 8], position_ids=list(range(42)))
        net = self.model.build("adapter", role, (self.config, self.weights, "bf16", "native-bf16kv", {}, self.factors()), channel=channel)
        net.capture = True
        net.dtype = dtype or net.dtype
        with self.torch.inference_mode(), self.model.patched(net):
            rows = net.forward(case)
        return rows["logits"].tobytes(), {name: {key: row.copy() for key, row in planes.items()} for name, planes in net.witnesses.items()}, case

    def test_adapter_v0_reproduces_the_sealed_class(self):
        for role, dtype in (("v0", self.torch.bfloat16), ("s", self.torch.float32)):
            logits, witnesses, case = self.adapter(role)
            sealed = self.model.adapter.AdaptedReference(self.config, self.weights, dtype, "bf16", "native-bf16kv", {}, self.factors())
            sealed.capture = True
            with self.torch.inference_mode():
                self.assertEqual(sealed.forward(case)["logits"].tobytes(), logits)
            for name in self.names:
                for plane, row in sealed.witnesses[name].items():
                    self.assertEqual(row.tobytes(), witnesses[name][plane].tobytes())

    def test_adapter_variants_and_controls(self):
        shadow, _, _ = self.adapter("s")
        for role in ("a-1002", "b-2099", "d1-3003", "d2-3101", "d2-3104"):
            # A toy sum is so short that BF16 hides its order.
            self.assertTrue(self.adapter(role, dtype=self.torch.float32)[0] != shadow, role)
        logits, plain, _ = self.adapter("v0")
        for role in ("control-" + name for name in rules.CONTROLS["adapter"] if name != "kv-unquantized"):
            other, witnesses, _ = self.adapter(role, channel=5)
            self.assertEqual(other == logits, role == "control-wrong-row", role)
            base = witnesses[self.names[1]]["base"]
            if role == "control-one-channel":
                self.assertEqual(base[0, 5], 0)
                changed = (base != plain[self.names[1]]["base"]).nonzero()[1].tolist()
                self.assertEqual(changed, [5])
            if role == "control-wrong-row":
                self.assertNotEqual(base.tobytes(), plain[self.names[1]]["base"].tobytes())
            if role == "control-lora-skip":
                self.assertFalse(witnesses[self.names[1]]["residual"].any())
                self.assertTrue(witnesses[self.names[0]]["residual"].any())
            if role == "control-lora-negated":
                self.assertEqual((-witnesses[self.names[0]]["residual"]).tobytes(), plain[self.names[0]]["residual"].tobytes())

    def gradients(self, role):
        """Two checkpointed blocks and their backward, like the training decoder runs them."""
        torch = self.torch
        net = self.model.build("training", role, (self.config, self.weights), dict(adapted=False))
        net.slots = {name: (a.requires_grad_(), b.requires_grad_(), scale) for name, (a, b, scale) in self.factors().items()}
        if role == "control-gradient-negated":
            next(iter(net.slots.values()))[0].register_hook(torch.neg)
        leaves = [leaf for a, b, _ in net.slots.values() for leaf in (a, b)]
        hidden = (self.random(20, 96) * .5).to(net.dtype)
        with self.model.patched(net):
            for index in (1, 2, 3):
                hidden = self.model.training.recompute(net.block, hidden, torch.arange(20), index, use_reentrant=False, preserve_rng_state=False)
            grads = torch.autograd.grad((hidden.float() * self.random(20, 96, seed=5)).sum(), leaves)
        return hidden.detach().float(), grads

    def test_training_variants_repeat_and_stay_near_the_reference(self):
        torch = self.torch
        for suffix, close in (("", 3e-1), ("-fp32", 1e-3)):
            hidden, grads = self.gradients("s" if suffix else "v0")
            for role in ("d1-3001", "d2-3101", "d2-3104"):
                first, second = self.gradients(role + suffix), self.gradients(role + suffix)
                for left, right in zip((first[0], *first[1]), (second[0], *second[1])):
                    self.assertTrue(torch.equal(left, right), role)
                self.assertFalse(all(torch.equal(a, b) for a, b in zip(grads, first[1])))
                for left, right in zip(first[1], grads):
                    self.assertLess(((left - right).norm() / right.norm()).item(), close, role + suffix)

    def test_training_controls_change_what_they_name(self):
        torch = self.torch
        hidden, grads = self.gradients("v0")
        for name in ("rope-bf16", "gate-detached", "position-gap", "projection-skip", "one-head", "split-sum"):
            other, changed = self.gradients("control-" + name)
            self.assertEqual(torch.equal(other, hidden), name == "gate-detached", name)
            self.assertFalse(all(torch.equal(a, b) for a, b in zip(grads, changed)), name)
        net = self.model.build("training", "control-split-sum-one", (self.config, self.weights), dict(adapted=False))
        self.assertEqual(net.split, self.lang + "26.")


if __name__ == "__main__":
    unittest.main()
