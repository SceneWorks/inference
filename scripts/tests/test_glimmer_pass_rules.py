"""The locked v3 pass rules on synthetic numbers. No model, no torch and no GPU."""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_units as units
from scripts.ci import glimmer_second_inputs as inputs, glimmer_training_contract as contract

# Amendment 1 changed the build condition of section 10.2, and added the control flag, what follows a false one, and the rehearsal that a
# campaign needs. The disclosure in section 1 says who decided that. The first locked version was
# 0ab83bc3b51f43731158e1e678ce11d5dc24082a2b99220d86def50db7f333da.
DOCUMENT_SHA256 = "1cb79cca16b7dd3b41fc7d8ee24623a9e25b97a284f7c1cc8c8253bb892c5c6e"
INF = math.inf


def info(score="worst", *, field=None, level=True, peak=1., rms=1., v0_same=False):
    return dict(score=score, field=field, level=level, peak=peak, rms=rms, v0_same=v0_same)


def frozen(kind="draft", *, scale=1., limits=None, table=None):
    table = table or dict(a=info(), b=info(level=False))
    entries = {name: dict(score=unit["score"], level=unit["level"], exact=False, floor=[.001] * 3, scale=[scale] * 3)
               for name, unit in table.items()}
    return dict(units=table, scales=entries, limits=limits or {name: 5. for name in rules.CEILINGS[kind]})


def measured(value, same=False, zero=False, width=3):
    return [[value] * width, same, zero]


class Statistic(unittest.TestCase):
    def test_hand_computed_distances(self):
        # S = (3, 4), x = (4, 4): e = (1, 0), c = 28/25, x - cS = (0.64, -0.48).
        peak, rmse, direction = rules.distances([4., 4.], [3., 4.])
        self.assertEqual((peak, rmse), (1., math.sqrt(.5)))
        self.assertAlmostEqual(direction, math.sqrt((.64**2 + .48**2) / 2), places=15)

    def test_a_pure_scale_or_sign_error_is_seen_by_max_and_rmse_only(self):
        s = [1., -2., 3.]
        for factor in (2., -1.):
            peak, rmse, direction = rules.distances([factor * v for v in s], s)
            self.assertEqual(peak, abs(factor - 1) * 3)
            self.assertAlmostEqual(rmse, abs(factor - 1) * math.sqrt(14 / 3))
            self.assertAlmostEqual(direction, 0., places=15)

    def test_an_all_zero_reference(self):
        self.assertEqual(rules.distances([0., 0.], [0., 0.]), [0., 0., 0.])
        peak, rmse, direction = rules.distances([3., 4.], [0., 0.])
        self.assertEqual((peak, rmse, direction), (4., math.sqrt(12.5), math.sqrt(12.5)))

    def test_missing_and_nonfinite_values_refuse(self):
        for bad in ([1.], [1., math.nan], [1., INF], [-INF, 1.]):
            with self.assertRaises(rules.Refused):
                rules.distances(bad, [1., 2.])

    def test_numpy_and_plain_paths_agree(self):
        rng = random.Random(7)
        s, x = ([rng.gauss(0, 1) for _ in range(5000)] for _ in range(2))
        raw = [rules.pack(values) for values in (s, x)]
        a = rules.distances(units.plain(raw[1]), units.plain(raw[0]))
        if units.numpy() is None:
            self.skipTest("numpy is absent")
        rows = [units.numpy().frombuffer(data, "<f4").astype("f8") for data in raw]
        for left, right in zip(a, units.distances(rows[1], rows[0]), strict=True):
            self.assertAlmostEqual(left, right, delta=1e-12 * left)

    def test_floors_of_every_score(self):
        f = 32 * 2**-23
        self.assertEqual(rules.floors("rows", 4., 1.), [4 * f] * 3)
        self.assertEqual(rules.floors("factors", .5, 1.), [f / 2] * 3)
        self.assertEqual(rules.floors("scalars", .5, .5, "sft.loss"), [f])
        self.assertEqual(rules.floors("scalars", 3., 3., "sft.loss"), [3 * f])
        self.assertEqual(rules.floors("scalars", .5, .5, "sft.norm"), [f / 2])
        self.assertEqual(rules.floors("scalars", .5, .5, "grpo.clip_scale"), [f / 2])
        self.assertEqual(rules.floors("worst", 8., 2.), [8 / 512, 2 / 512, 2 / 512])

    def test_scale_is_the_root_mean_square_and_reports_the_largest_share(self):
        errors = {"a-1": dict(u=[[3., .03, 0.], False, False]), "a-2": dict(u=[[4., .04, 0.], False, False])}
        entry = rules.derive_scales(dict(u=info(peak=1., rms=1.)), errors)["u"]
        self.assertEqual(entry["scale"], [math.sqrt(12.5), math.sqrt(.00125), 1 / 512])
        self.assertAlmostEqual(entry["share"][0], 16 / 25)
        self.assertIsNone(entry["share"][2])

    def test_scalars_of_one_field_pool_only_scales_above_their_floor(self):
        table = {name: info("scalars", field=field, level=False) for name, field in
                 (("k[0]", "grpo.kl"), ("k[1]", "grpo.kl"), ("k[2]", "grpo.kl"), ("l[0]", "sft.loss"))}
        row = {"k[0]": [[.3], False, False], "k[1]": [[.4], False, False], "k[2]": [[0.], False, False],
               "l[0]": [[.7], False, False]}
        scales = rules.derive_scales(table, {"a-1": row})
        self.assertAlmostEqual(scales["k[0]"]["scale"][0], math.sqrt(.125))
        self.assertEqual(scales["k[0]"]["scale"], scales["k[1]"]["scale"])
        self.assertEqual(scales["k[2]"]["scale"], [rules.TRAINING_FLOOR])
        self.assertAlmostEqual(scales["l[0]"]["scale"][0], .7)

    def test_an_exact_unit_accepts_only_identical_bytes(self):
        table = dict(u=info(v0_same=True), v=info())
        a = {"a-1": dict(u=measured(0., True), v=measured(1.)), "a-2": dict(u=measured(0., True), v=measured(1.))}
        scales = rules.derive_scales(table, a)
        self.assertTrue(scales["u"]["exact"])
        limits = dict(units=table, scales=scales, limits=dict(worst=5., level=5.))
        good = rules.grade("draft", limits, dict(u=measured(0., True), v=measured(1.)))
        self.assertFalse(good["refused"])
        # A changed byte refuses even where the numerical distance is zero (minus zero).
        bad = rules.grade("draft", limits, dict(u=measured(0., False), v=measured(1.)))
        self.assertTrue(bad["refused"])
        self.assertEqual(bad["exact_units_changed"], ["u"])
        self.assertEqual(bad["scores"]["worst"]["value"], "infinite")
        # One changed byte in A or V0 makes the unit an ordinary one.
        self.assertFalse(rules.derive_scales(dict(table, u=info()), a)["u"]["exact"])
        a["a-2"]["u"] = measured(0., False)
        self.assertFalse(rules.derive_scales(table, a)["u"]["exact"])

    def test_the_largest_ratio_decides_and_equality_passes(self):
        base = frozen()
        errors = dict(a=measured(1.), b=[[1., 1., 5.], False, False])
        result = rules.grade("draft", base, errors)
        self.assertFalse(result["refused"])
        self.assertEqual(result["scores"]["worst"], dict(value=5., unit="b", metric="dir"))
        errors["b"][0][2] = math.nextafter(5., 6.)
        result = rules.grade("draft", base, errors)
        self.assertEqual((result["refused"], result["exceeded"]), (True, ["worst"]))
        self.assertEqual([(row["unit"], row["metric"]) for row in result["over_limit"]], [("b", "dir")])

    def test_level_is_the_mean_rmse_ratio_of_named_units_above_their_floor(self):
        table = dict(a=info(), b=info(), c=info(level=False), d=info(), e=info())
        value = frozen(table=table)
        value["scales"]["d"]["scale"] = [.001] * 3  # On its floor.
        value["scales"]["e"]["exact"] = True
        errors = dict(a=[[9., 2., 9.], False, False], b=[[9., 4., 9.], False, False], c=measured(100.), d=measured(.001),
                      e=measured(0., True))
        self.assertEqual(rules.scores("draft", value["scales"], errors)["level"]["value"], 3.)

    def test_an_all_zero_native_unit_refuses(self):
        result = rules.grade("draft", frozen(limits=dict(worst=50., level=50.)), dict(a=measured(1., zero=True), b=measured(1.)))
        self.assertEqual((result["refused"], result["reasons"]), (True, ["all-zero unit: a"]))
        both = frozen(table=dict(a=info(peak=0., rms=0.), b=info()))
        self.assertFalse(rules.grade("draft", both, dict(a=measured(0., zero=True), b=measured(1.)))["refused"])

    def test_a_missing_unit_or_file_refuses(self):
        self.assertIn("missing unit", rules.grade("draft", frozen(), dict(a=measured(1.)))["reasons"])
        self.assertTrue(rules.grade("draft", frozen(), None, ["missing file"])["refused"])
        with self.assertRaises(ValueError):
            rules.grade("draft", frozen(), None)

    def test_fp32_limit_floor_and_exact_bytes(self):
        value = frozen("training", limits=dict(rows=5.), table=dict(a=info("rows"), b=info("rows")))
        limit = rules.FP32_LIMIT
        self.assertAlmostEqual(limit, 2**-16 * math.sqrt(19968 / 2) * 10, places=15)
        self.assertFalse(rules.grade_fp32(value, dict(a=measured(limit), b=measured(0.)))["refused"])
        self.assertTrue(rules.grade_fp32(value, dict(a=measured(math.nextafter(limit, 1.)), b=measured(0.)))["refused"])
        value["scales"]["a"]["floor"] = [.5] * 3
        self.assertFalse(rules.grade_fp32(value, dict(a=measured(.5), b=measured(0.)))["refused"])
        value["scales"]["b"]["exact"] = True
        self.assertTrue(rules.grade_fp32(value, dict(a=measured(0.), b=measured(0., False)))["refused"])
        self.assertTrue(rules.grade_fp32(value, dict(a=measured(0.)))["refused"])


class Schedule(unittest.TestCase):
    def test_seeds_and_output_counts_match_the_document(self):
        expected = dict(first=((1001, 1032), (2001, 2199), (3001, 3016), (3101, 3132), (4001, 4032)),
                        second=((5001, 5032), (5101, 5299), (5301, 5316), (5401, 5432), (5501, 5532)))
        for which, ranges in expected.items():
            for name, (first, last) in zip(("a", "b", "d1", "d2", "f"), ranges, strict=True):
                self.assertEqual(rules.seeds("training", name, which), tuple(range(first, last + 1)))
        self.assertEqual(rules.seeds("adapter", "b")[-1], 2099)
        self.assertEqual(rules.seeds("adapter", "b", "second"), tuple(range(5101, 5200)))
        for kind, mode, count in (("training", "", 379), ("draft", "", 289), ("adapter", "native-bf16kv", 188),
                                  ("adapter", "w4a8-q4kv", 189)):
            for which in rules.INPUTS:
                found = rules.roles(kind, mode, which)
                self.assertEqual((len(found), len(set(found))), (count, count))

    def test_seeds_are_disjoint_and_fresh(self):
        every = [seed for which in rules.INPUTS for name in rules.SEEDS[which] for seed in rules.seeds("training", name, which)]
        self.assertEqual(len(every), len(set(every)))
        self.assertGreater(min(every), 8)

    def test_prefill_schedule_and_structural_tiles(self):
        self.assertEqual([rules.schedule(seed) for seed in (1001, 1008, 1009, 2001, 3101)], [1, 8, 1, 1, 5])
        self.assertEqual([rules.tile_count(seed) for seed in (3101, 3102, 3103, 3104, 3105, 3132)], [4, 8, 16, 32, 4, 32])
        self.assertEqual(rules.tiles(10, 4), [3, 3, 2, 2])
        self.assertEqual(rules.tiles(3, 8), [1, 1, 1])
        self.assertEqual(rules.tiles(32, 32), [1] * 32)

    def test_published_rows(self):
        kept = rules.published("training")
        self.assertEqual(len(kept), 2 + 8 + 8 + 16 + 16 + 8 + 18)
        self.assertIn("d1-3008-fp32", kept)
        self.assertNotIn("a-1009", kept)
        self.assertEqual(len(rules.published("draft")), 2 + 32 + 8)

    def test_every_required_control_names_its_checks(self):
        both, fp32, only = ("bf16", "fp32"), ("fp32",), rules.CONTROLS
        self.assertEqual({name: need for name, need in only["training"].items() if need == both},
                         dict.fromkeys(("gate-detached", "lora-negated", "gradient-negated", "projection-skip"), both))
        self.assertEqual({name for name, need in only["training"].items() if need == fp32},
                         {"rope-bf16", "lora-scale", "position-gap", "one-head"})
        self.assertEqual({name for name, need in only["draft"].items() if need is None}, {"conv-group", "window"})
        self.assertEqual({name for name, need in only["adapter"].items() if need is None}, {"one-head", "kv-unquantized"})
        self.assertNotIn("kv-unquantized", rules.controls("adapter", "w4a8-bf16kv"))

    def test_units_match_the_document(self):
        training, draft, adapter = (units.table(kind) for kind in rules.KINDS)
        count = lambda table, score: sum(unit.score == score for unit in table.values())
        self.assertEqual([count(training, score) for score in ("rows", "factors", "scalars")], [17, 128, 30])
        self.assertEqual(sum(unit.level for unit in training.values()), 17 + 32)
        self.assertEqual((len(draft), len(adapter)), (1991, 16))
        self.assertTrue(all(unit.level for unit in draft.values()))
        from scripts.ci import glimmer_variants_artifact as variants
        zeros = {key: [0.] * math.prod(item["shape"]) for key, item in contract.layout().items()}
        self.assertEqual(list(training), [name for name, *_ in variants.units([zeros])])


class Order(unittest.TestCase):
    table = dict(u=info())

    def errors(self, name, value=1.):
        return {f"{name}-{seed}": dict(u=measured(value)) for seed in rules.seeds("adapter", name)}

    def campaign(self):
        return rules.Campaign("adapter", self.table)

    def test_nothing_is_read_before_its_step(self):
        campaign = self.campaign()
        for role in ("b-2001", "d1-3001", "d2-3101", "control-wrong-row"):
            with self.assertRaises(rules.CampaignInvalid):
                campaign.admit(role)
        with self.assertRaises(rules.CampaignInvalid):
            campaign.limit(self.errors("b"))
        campaign.scale(self.errors("a"))
        campaign.admit("b-2001")
        with self.assertRaises(rules.CampaignInvalid):
            campaign.admit("d1-3001")
        with self.assertRaises(rules.CampaignInvalid):
            campaign.seal(lambda _: "sha")
        campaign.limit(self.errors("b", 3.))
        with self.assertRaises(rules.CampaignInvalid):
            campaign.admit("control-wrong-row")
        with self.assertRaises(rules.CampaignInvalid):
            campaign.frozen()
        self.assertEqual(campaign.seal(lambda document: json.dumps(document, allow_nan=False) and "sha"), "sha")
        campaign.admit("d1-3001")
        self.assertEqual(campaign.frozen()["limits"], dict(worst=3.))
        for again in (lambda: campaign.scale(self.errors("a")), lambda: campaign.limit(self.errors("b")),
                      lambda: campaign.seal(lambda _: "sha")):
            with self.assertRaises(rules.CampaignInvalid):
                again()

    def test_a_set_must_have_exactly_its_seeds(self):
        errors = self.errors("a")
        errors.pop("a-1032")
        with self.assertRaises(rules.CampaignInvalid):
            self.campaign().scale(errors)

    def test_a_refused_variant_in_a_undefines_the_scale(self):
        campaign = self.campaign()
        self.assertIsNone(campaign.scale({**self.errors("a"), "a-1003": "nonfinite value"}))
        campaign.seal(lambda _: "sha")
        self.assertIn("a-1003", campaign.failures[0])
        with self.assertRaises(rules.CampaignInvalid):
            campaign.frozen()

    def test_a_refused_variant_in_b_makes_the_limit_infinite(self):
        campaign = self.campaign()
        campaign.scale(self.errors("a"))
        self.assertEqual(campaign.limit({**self.errors("b"), "b-2003": "check failed"}), dict(worst=INF))
        document = campaign.document()
        self.assertEqual(document["limits"], dict(worst="infinite"))
        self.assertEqual(len(document["b_by_schedule"]), 8)
        self.assertIn("infinite", document["b_by_schedule"]["3"]["worst"])


class Validation(unittest.TestCase):
    def arguments(self, kind="draft", mode="", **changes):
        d = {f"{name}-{seed}": False for name in ("d1", "d2") for seed in rules.seeds(kind, name)}
        need = rules.controls(kind, mode)
        value = dict(limits={name: 1. for name in rules.CEILINGS[kind]}, v0_refused=False, d=dict(d), old_d=dict(d), mode=mode,
                     controls_refused={name: {check: True for check in checks or ("comparison",)} for name, checks in need.items()},
                     old_controls=dict.fromkeys(need, False))
        if kind == "training":
            value["f"] = {f"f-{seed}": False for seed in rules.seeds(kind, "f")}
        value.update(changes)
        return kind, value

    def failed(self, kind="draft", mode="", **changes):
        kind, value = self.arguments(kind, mode, **changes)
        result = rules.validate(kind, **value)
        self.assertEqual(result["valid"], not result["failed_conditions"])
        return result["failed_conditions"]

    def refuse(self, field, count, names=("d1", "d2"), kind="draft"):
        value = self.arguments(kind)[1][field]
        for role in [role for role in value if role.startswith(names)][:count]:
            value[role] = True
        return value

    def test_a_clean_campaign_is_valid(self):
        for kind in rules.KINDS:
            self.assertEqual(self.failed(kind), [])

    def test_condition_1_false_refusals(self):
        self.assertEqual(self.failed(d=self.refuse("d", 3)), [])
        self.assertEqual(self.failed(d=self.refuse("d", 4)), ["false_refusals"])
        self.assertEqual(self.failed(d=self.refuse("d", 4, ("d2",))), ["false_refusals"])
        self.assertEqual(self.failed(v0_refused=True), ["false_refusals"])

    def test_condition_2_needs_every_named_half(self):
        for kind in rules.KINDS:
            for name, checks in rules.controls(kind).items():
                for check in checks or ():
                    refused = self.arguments(kind)[1]["controls_refused"]
                    refused[name][check] = False
                    self.assertEqual(self.failed(kind, controls_refused=refused), ["controls"], (kind, name, check))
        refused = self.arguments()[1]["controls_refused"]
        refused["window"]["comparison"] = False
        self.assertEqual(self.failed(controls_refused=refused), [])

    def test_condition_3_old_rule(self):
        value = self.arguments()[1]
        value["controls_refused"]["window"]["comparison"] = False
        value["old_controls"]["window"] = True
        changes = {key: value[key] for key in ("controls_refused", "old_controls")}
        self.assertEqual(self.failed(**changes, old_d=self.refuse("old_d", 2)), ["old_rule"])
        kind, value = self.arguments(**changes, old_d=self.refuse("old_d", 3))
        result = rules.validate(kind, **value)
        self.assertTrue(result["valid"])
        self.assertEqual((result["conditions"]["old_rule"]["note"], result["conditions"]["old_rule"]["refused_only_by_old_rule"]),
                         ("old rule not discriminating", ["window"]))

    def test_condition_4_fp32_variants(self):
        self.assertEqual(self.failed("training", f=self.refuse("f", 1, "f-", "training")), ["fp32_variants"])

    def test_condition_5_ceilings(self):
        for kind, ceilings in rules.CEILINGS.items():
            for name, ceiling in ceilings.items():
                limits = dict(self.arguments(kind)[1]["limits"], **{name: ceiling})
                self.assertEqual(self.failed(kind, limits=limits), [])
                for above in (math.nextafter(ceiling, INF), INF):
                    self.assertEqual(self.failed(kind, limits=dict(limits, **{name: above})), ["ceilings"])
        self.assertEqual(rules.CEILINGS, dict(training=dict(rows=10., factors=10., scalars=30., level=1.5),
                                              draft=dict(worst=8., level=1.5), adapter=dict(worst=8.)))

    def test_incomplete_evidence_is_never_validated(self):
        for field in ("d", "old_d", "controls_refused", "old_controls"):
            value = dict(self.arguments()[1][field])
            value.popitem()
            with self.assertRaises(rules.CampaignInvalid):
                self.failed(**{field: value})
        with self.assertRaises(rules.CampaignInvalid):
            self.failed("training", f={})

    def test_the_first_line_names_a_failure(self):
        kind, value = self.arguments(v0_refused=True)
        self.assertTrue(rules.first_line("draft bf16", rules.validate(kind, **value)).startswith("RULE FAILED for draft bf16: false_refusals."))


class SecondInputs(unittest.TestCase):
    def test_the_recorded_permission_covers_exactly_this_input(self):
        # The owner granted this in chat. Changing the file needs their new word and a change of this test.
        record = inputs.permission(ROOT)
        self.assertEqual((record["granted_on"], record["token_ids_sha256"], record["limit_seeds"], record["purpose"]),
                         ("2026-12-25", inputs.TRAINING_SHA256, list(range(1, 9)), inputs.PURPOSE))
        self.assertIn('the owner answered "Sure"', record["statement"])
        self.assertIn("It covers no other data and no other training.", record["statement"])
        self.assertEqual({key for key, value in inputs.training_contract("second").items() if value != contract.contract()[key]}, {"token_ids"})

    def test_without_the_file_the_second_input_is_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(inputs.PermissionMissing):
            inputs.training_contract("second", Path(temporary))

    def test_a_permission_must_cover_exactly_this_input(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / inputs.PERMISSION
            path.parent.mkdir(parents=True)
            good = dict(schema=inputs.PERMISSION_SCHEMA, granted_by="synthetic test owner", granted_on="2000-01-01",
                        token_ids_sha256=inputs.TRAINING_SHA256, limit_seeds=list(range(1, 9)), purpose=inputs.PURPOSE, statement="synthetic")
            path.write_text(json.dumps(good), encoding="utf-8")
            job = inputs.training_contract("second", root)
            self.assertEqual({key for key in job if job[key] != contract.contract()[key]}, {"token_ids"})
            for key, value in (("token_ids_sha256", "0" * 64), ("granted_by", " "), ("granted_on", "today"), ("purpose", "any"),
                               ("limit_seeds", list(range(1, 8))), ("limit_seeds", "1-8")):
                path.write_text(json.dumps(dict(good, **{key: value})), encoding="utf-8")
                with self.assertRaises(inputs.PermissionMissing):
                    inputs.permission(root)
            del good["limit_seeds"]
            path.write_text(json.dumps(good), encoding="utf-8")
            with self.assertRaises(inputs.PermissionMissing):
                inputs.permission(root)

    def test_fixed_hashes(self):
        tokens = inputs.training_tokens()
        self.assertEqual((len(tokens), rules.token_digest(tokens)), (170, "e429c24d305a8a2518050989930a34851de4247b67c9a6254f8d8342c93442ab"))
        case = inputs.adapter_case("second")
        self.assertEqual(rules.token_digest(case["input_ids"] + case["forced_ids"]),
                         "49c54e490549bfe12e518477ed5a362febf495acdd65f4c610e5d4d833aaf05d")
        self.assertEqual([item["anchor"] for item in inputs.draft_cases("second")], [1133, 6304, 200022])
        self.assertEqual([{**item, "anchor": 0} for item in inputs.draft_cases("second")],
                         [{**item, "anchor": 0} for item in inputs.draft_cases("first")])


class Portable(unittest.TestCase):
    def test_sealed_numbers_use_no_function_that_differs_between_hosts(self):
        """`**` calls the C pow. Only + - * /, sqrt and fsum are rounded correctly on every host."""
        import ast
        tree = ast.parse((ROOT / "scripts/ci/glimmer_pass_rules.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                # Whole powers of two are exact integers, without libm.
                self.assertTrue(isinstance(node.left, ast.Constant) and type(node.left.value) is int, node.lineno)
                self.assertFalse(isinstance(node.right, ast.UnaryOp), node.lineno)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                self.assertIn(node.attr, ("sqrt", "fsum", "isfinite", "isinf", "inf"), node.lineno)

    def test_the_constants_kept_their_values(self):
        self.assertEqual((rules.TRAINING_FLOOR, rules.FORWARD_FLOOR), (32 * 2.**-23, 2.**-9))
        self.assertEqual(rules.FP32_LIMIT, 2.**-16 * math.sqrt(19968 / 2) * 10)
        self.assertEqual(rules.FP32_LIMIT.hex(), "0x1.f3998f1b1886cp-7")


class Rehearsal(unittest.TestCase):
    def test_its_seeds_are_in_no_table_of_the_document(self):
        document = set(range(1, 9))
        for which in rules.INPUTS:
            for kind in rules.KINDS:
                for name in ("a", "b", "d1", "d2", "f"):
                    document |= set(rules.seeds(kind, name, which))
        for kind in rules.KINDS:
            used = {seed for name in ("a", "b", "d1", "d2", "f") for seed in rules.seeds(kind, name, rules.REHEARSAL)}
            self.assertFalse(used & document)

    def test_its_report_and_uploads_are_as_large_as_those_of_a_campaign(self):
        for kind, mode in (("training", ""), ("draft", "all"), ("adapter", "native-bf16kv"), ("adapter", "w4a8-q4kv")):
            for made in (rules.roles, rules.published):
                self.assertEqual(len(made(kind, mode, "first")), len(made(kind, mode, rules.REHEARSAL)), (kind, made.__name__))

    def test_it_covers_every_tile_count_and_control(self):
        found = {}
        for kind, mode in (("training", ""), ("draft", ""), ("adapter", "native-bf16kv"), ("adapter", "w4a8-q4kv")):
            names = rules.child_roles(kind, mode, "first", True)
            self.assertEqual(len(names), len(set(names)))
            d2 = [int(name[3:]) for name in names if name.startswith("d2-") and not name.endswith("-fp32")]
            self.assertEqual([rules.tile_count(seed) for seed in d2], [4, 8, 16, 32])
            self.assertEqual({name for name in names if name.startswith("control-")},
                             {name for name in rules.roles(kind, mode) if name.startswith("control-")})
            self.assertEqual(sum(name.endswith("-fp32") and name.startswith("d2-") for name in names), 1)
            found[kind, mode] = len(names)
        self.assertTrue(all(10 <= count <= 30 for count in found.values()), found)

    def test_the_eight_limit_runs_belong_to_the_second_training_input_only(self):
        eight = tuple(f"v-{seed}" for seed in range(1, 9))
        request = dict(kind="training", mode="native-bf16kv", input="second")
        self.assertEqual(rules.report_roles(request)[-8:], eight)
        self.assertEqual(rules.child_roles("training", "", "second")[-8:], eight)
        for kind, which in (("training", "first"), ("draft", "second"), ("adapter", "second")):
            self.assertEqual(rules.limit_roles(kind, which), ())
        self.assertFalse(set(eight) & set(rules.roles("training", "", "second")))


class Locked(unittest.TestCase):
    def test_the_document_is_unchanged(self):
        self.assertEqual(hashlib.sha256((ROOT / rules.METHOD).read_bytes()).hexdigest(), DOCUMENT_SHA256)

    def test_every_number_of_the_rules_is_in_their_own_file(self):
        """That file belongs to the closure that a rehearsal and the limits bind."""
        text = (ROOT / "scripts/ci/glimmer_pass_rules.py").read_text(encoding="utf-8")
        self.assertNotRegex(text, r"(?m)^\s*(from|import) scripts")
        from scripts.ci import glimmer_training_fp32
        self.assertEqual(glimmer_training_fp32.LIMIT, rules.FP32_LIMIT)


if __name__ == "__main__":
    unittest.main()
