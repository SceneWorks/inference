"""Metadata and handcrafted little-endian rows only."""
from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import nemochonk_compare as comparator
from scripts.ci import nemochonk_oracle as oracle
from scripts.ci import nemochonk_proof as proof
from scripts.ci import nemochonk_reference as publisher


class Compare(unittest.TestCase):
    def setUp(self):
        self.reference = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.native = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Retain the top-k boundary and expert format, shrink only the learned rows.
        widths = dict.fromkeys(comparator.GROUPS, 4)
        widths.update(weights=10, experts=10, indices=2048)
        self.enterContext(patch.object(proof, "WIDTHS", widths))
        self.enterContext(patch.object(publisher, "WIDTHS", widths))
        self.inputs = [dict(name="short", ids=[1, 3]), dict(name="boundary", ids=[1] * 2049)]
        self.enterContext(patch.object(proof, "frozen_cases", return_value=self.inputs))
        self.execution = self.enterContext(patch.object(proof, "verify_execution"))
        self.pins = dict(backend="mlx", reference_source_sha="a" * 40, native_source_sha="b" * 40)
        config = (proof.ROOT / proof.MANIFEST).parents[1] / "config"
        (self.reference / "LICENSE.md").write_bytes((config / "LICENSE.md").read_bytes())
        self.pins["schedule"] = dict(mode="prefill", chunks={"short": [2], "boundary": [2049]})
        self.build()

    def build(self, *, edit_row=None, edit_reference=None, edit_native=None):
        reference = oracle.provenance()
        reference["cases"] = self.rows(self.reference)
        reference["rows_sha256"] = proof.digest(self.reference / "rows.f32le")
        if edit_reference:
            edit_reference(reference)
        (self.reference / "reference.json").write_bytes(proof.canonical(reference))
        sha = proof.digest(self.reference / "reference.json")
        self.pins["reference_sha256"] = sha
        receipt = dict(source_sha=self.pins["reference_source_sha"], run_id=7, run_attempt=1,
                       policy=proof.POLICY, reference_files=proof.closure(), supervision={},
                       reference_sha256=sha, rows_sha256=reference["rows_sha256"])
        (self.reference / "receipt.json").write_bytes(proof.canonical(receipt))
        receipt_hash = proof.digest(self.reference / "receipt.json")
        self.pins["reference_receipt_sha256"] = receipt_hash
        binding = dict(implementation="mlx", source_sha=self.pins["native_source_sha"],
                       schedule=self.pins["schedule"], reference_sha256=sha,
                       reference_receipt_sha256=receipt_hash)
        native = {k: reference[k] for k in comparator.IDENTITIES}
        native.update(**binding, cases=self.rows(self.native, edit_row),
                      rows_sha256=proof.digest(self.native / "rows.f32le"))
        if edit_native:
            edit_native(native)
        (self.native / "native.json").write_bytes(proof.canonical(native))
        self.pins["native_sha256"] = proof.digest(self.native / "native.json")

        sealed = dict(**binding, native_sha256=self.pins["native_sha256"], rows_sha256=native["rows_sha256"])
        (self.native / "receipt.json").write_bytes(proof.canonical(sealed))
        self.pins["native_receipt_sha256"] = proof.digest(self.native / "receipt.json")

    def rows(self, directory, edit=None):
        cases = []
        with (directory / "rows.f32le").open("wb") as stream:
            for i, prompt in enumerate(self.inputs):
                values = {name: [1.0] * width for name, width in proof.WIDTHS.items()}
                length = min(len(prompt["ids"]), 2048)
                values.update(experts=list(range(10)), weights=[0.316] * 10, logits=[3, 1, 1, 1],
                              indices=list(range(length)) + [-1] * (2048 - length))
                if edit:
                    edit(i, values)
                offsets = {}
                for key, row in values.items():
                    offsets[key] = dict(offset_bytes=stream.tell(), elements=len(row))
                    stream.write(struct.pack(f"<{len(row)}f", *row))
                cases.append(dict(**prompt, greedy_id=values["logits"].index(max(values["logits"])), rows=offsets))
        return cases

    def compare(self):
        return comparator.compare(self.reference, self.native, **self.pins)

    def test_match_under_frozen_per_row_limits_and_unordered_sparse_membership(self):
        def edit(i, row):
            row["indices"][:2] = [1, 0]
            row["logits"][1] += 0.01
            row["weights"][:2] = [0.306, 0.326]
        self.build(edit_row=edit)
        result = self.compare()
        self.assertEqual(list(result["cases"]), ["short", "boundary"])
        for metrics in result["cases"].values():
            self.assertEqual(set(metrics), set(comparator.GROUPS))
            self.assertAlmostEqual(metrics["weights"]["max_abs"], 0.01)
            self.assertAlmostEqual(metrics["logits"]["relative_l2"], 0.01 / (12 ** 0.5))
        self.execution.assert_called_once()

    def test_frozen_sources_and_digests_are_external_checks(self):
        for field, substitute in (("reference_sha256", "0"*64), ("native_sha256", "0"*64),
                                  ("reference_receipt_sha256", "0"*64), ("native_receipt_sha256", "0"*64),
                                  ("reference_source_sha", "c"*40), ("native_source_sha", "d"*40),
                                  ("backend", "candle-cuda")):
            with self.subTest(field=field), patch.dict(self.pins, {field: substitute}), self.assertRaises(ValueError):
                self.compare()
        for key in ("publisher", "checkpoint", "sha256", "oracle_files", "oracle_sha256", "rows_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.build(edit_reference=lambda evidence: evidence.update({key: "changed"}))
                self.compare()
        for key in (*comparator.IDENTITIES, "rows_sha256", "implementation", "reference_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.build(edit_native=lambda evidence: evidence.update({key: "changed"}))
                self.compare()

    def test_prefill_cannot_replay_as_another_schedule(self):
        for schedule in (
            dict(mode="incremental", chunks={"short": [1, 1], "boundary": [1] * 2049}),
            dict(mode="chunked", chunks={"short": [1, 1], "boundary": [2048, 1]}),
            dict(mode="restored", chunks={"short": [1, 1], "boundary": [2048, 1]},
                 restore_after={"short": 1, "boundary": 2048}),
        ):
            with self.subTest(mode=schedule["mode"]), patch.dict(self.pins, schedule=schedule):
                with self.assertRaisesRegex(ValueError, "schedule"):
                    self.compare()
                self.build()
                self.assertEqual(self.compare()["schedule"], schedule)
            self.build()
        for schedule in (
            dict(mode="prefill", chunks={"short": [1, 1], "boundary": [2049]}),
            dict(mode="chunked", chunks={"short": [True, 1], "boundary": [2048, 1]}),
            dict(mode="incremental", chunks={"short": [2], "boundary": [2049]}),
            dict(mode="restored", chunks={"short": [1, 1], "boundary": [2048, 1]},
                 restore_after={"short": 1, "boundary": 2047}),
        ):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                comparator._schedule(schedule, self.inputs)

    def test_reject_constant_logits_and_same_file_alias_even_with_matching_hashes(self):
        with self.assertRaisesRegex(ValueError, "logits"):
            self.build(edit_row=lambda _, row: row.update(logits=[1] * 4))
            self.compare()
        self.build()
        binary = self.native / "rows.f32le"
        binary.unlink()
        binary.hardlink_to(self.reference / "rows.f32le")
        with self.assertRaisesRegex(ValueError, "alias"):
            self.compare()

    def test_layout_and_teacher_inventory_are_exact(self):
        for edit in (
            lambda cases: cases.pop(),
            lambda cases: cases.reverse(),
            lambda cases: cases[1].update(name="short"),
            lambda cases: cases[0]["ids"].__setitem__(0, True),
            lambda cases: cases[0]["rows"].pop("indices"),
            lambda cases: cases[1]["rows"].update(foreign={}),
            lambda cases: cases[1]["rows"]["logits"].update(elements=3),
            lambda cases: cases[0]["rows"]["sparse"].update(offset_bytes=0),
            lambda cases: cases[0]["rows"]["router"].update(offset_bytes=True),
            lambda cases: cases[1].update(greedy_id=False),
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.build(edit_native=lambda evidence: edit(evidence["cases"]))
                self.compare()

    def test_byte_changes_without_identity_change_are_rejected(self):
        for change in ("cut", "append", "bit", "duplicate"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.build()
                path = self.native / "rows.f32le"
                data = path.read_bytes()
                if change == "duplicate":
                    path = self.native / "native.json"
                    path.write_bytes(b'{"source_sha":"bad",' + path.read_bytes()[1:])
                    self.pins["native_sha256"] = proof.digest(path)
                else:
                    path.write_bytes({"cut": data[:-1], "append": data + b"!", "bit": b"!" + data[1:]}[change])
                self.compare()

    def test_exact_discrete_outputs_and_finite_payload(self):
        for row, i, pos, x in (
            ("experts", 0, 0, 10), ("experts", 1, 1, 1.5), ("experts", 1, 1, 0),
            ("indices", 1, 0, 2048), ("indices", 0, 0, 2), ("indices", 0, 1, 0.5),
            ("logits", 1, 1, 4), ("router", 0, 0, float("nan")), ("sparse", 1, 0, float("inf")),
        ):
            with self.subTest(row=row, i=i, x=x), self.assertRaises(ValueError):
                self.build(edit_row=lambda case, rows: rows[row].__setitem__(pos, x) if case == i else None)
                self.compare()

    def test_no_averaging_over_layer_or_case_and_first_miss_reports_location(self):
        for key in comparator.GROUPS:
            def bad(i, rows):
                if i == 1:
                    if key == "weights":
                        rows[key][:2] = [0.296, 0.336]
                    else:
                        rows[key][0] += 1.5
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"boundary/{key}"):
                self.build(edit_row=bad)
                self.compare()

    def test_zero_norm_and_each_frozen_metric_is_independently_binding(self):
        limits = proof.read(proof.DATA + "rules.json")["learned"]["logits"]
        metrics = comparator._metrics
        self.assertEqual(metrics([0], [0], limits, "r")["relative_l2"], 0)
        for expected, observed, diagnostic in [
            ([0], [1e-32], "zero"), ([1], [0], "zero"),
            ([1], [1.051], "relative_l2"), ([100], [101.001], "max_abs"),
            ([1, 0], [1, 0.064], "relative_l2"),
        ]:
            with self.subTest(diagnostic=diagnostic), self.assertRaisesRegex(ValueError, diagnostic):
                metrics(expected, observed, limits, "r")
        self.assertEqual(metrics([100], [101], limits, "r")["max_abs"], 1)
        with self.assertRaisesRegex(ValueError, "cosine"):
            metrics([1, 0], [1, 0.064], {"min_cosine": 0.998}, "r")
