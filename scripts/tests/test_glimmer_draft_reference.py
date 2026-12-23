"""Portable metadata, route, identity and comparison-policy checks; no learned work."""
import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

from scripts.ci import glimmer_draft_reference as controller
from scripts.ci import glimmer_draft_reference_artifact as artifact
from scripts.ci import glimmer_draft_reference_formats as fmt
from scripts.ci import glimmer_quant_reference as quant

SOURCE = "a" * 40


class DraftReferenceTest(unittest.TestCase):
    def test_manifest_and_independent_geometry(self):
        manifest = json.loads((fmt.ROOT / fmt.DRAFT_MANIFEST).read_bytes())
        for tier, count in fmt.COUNTS.items():
            model = fmt.pinned_draft(tier, manifest)
            self.assertEqual(model["tensor_count"], count)
            self.assertEqual(model["live_tensor_bytes"], fmt.PAYLOAD[tier])
            self.assertEqual(model["tier"], tier)
            corrupt = copy.deepcopy(manifest)
            next(row for row in corrupt["drafts"] if row["tier"] == tier)["revision"] = SOURCE
            with self.assertRaises(ValueError):
                fmt.pinned_draft(tier, corrupt)

    def test_all_pairs_and_modes(self):
        accepted = set()
        for build, backends in fmt.PAIRINGS.items():
            for backend in backends:
                for mode in fmt.TARGET_MODES[build]:
                    request = dict(selection=controller.SELECTION, source_sha=SOURCE, download_missing=True,
                                   policy="glimmer-draft-gpu0-v1", backend=backend, build=build, mode=mode,
                                   draft_tier=fmt.DRAFT_PAIRING[build])
                    controller.exact_request(request, SOURCE)
                    accepted.add((backend, build))
                    for key, invalid in (("draft_tier", "q8"), ("policy", "auto"), ("mode", "auto"), ("download_missing", False)):
                        with self.assertRaises(ValueError):
                            controller.exact_request(dict(request, **{key: invalid}), SOURCE)
        self.assertEqual(len(accepted), 7)
        with self.assertRaises(ValueError):
            fmt.exact_pair("mlx", "nvfp4", "mixed-bf16kv", "nvfp4")
        with self.assertRaises(ValueError):
            fmt.exact_pair("candle-cuda", "mlx_q8", "native-bf16kv", "bf16")

    def test_case_geometry_and_output_inventory(self):
        self.assertEqual(fmt.context_positions(fmt.CASES[-1]), [13, 1036, 2059])
        self.assertEqual(fmt.CASES[-1]["context_end"] - fmt.context_positions(fmt.CASES[-1])[0], fmt.WINDOW - 1)
        self.assertEqual(fmt.CASES[0]["block_rows"], 16)
        self.assertEqual(fmt.CASES[1]["block_rows"], 5)
        self.assertLess(fmt.CASES[0]["proposal_depth"], 15)
        for case in fmt.CASES:
            shapes = fmt.matrix_shapes(case)
            self.assertEqual(shapes["raw_logits"], [case["block_rows"] - 1, fmt.VOCAB])
            self.assertEqual(shapes["selector_scores"], [case["block_rows"] - 1, 256])
            self.assertEqual(len(shapes), 68)
            self.assertTrue(all(fmt.limits_for(k) for k in shapes if k != "candidate_ids"))
        self.assertEqual(len(artifact.inventory()), 3 + 3 * 68)
        self.assertEqual(artifact.input_contract()["taps"], "deterministic_body_only")

    def test_explicit_route_and_quant_route_preservation(self):
        path = fmt.ROOT / controller.CALLER_WORKFLOW
        text = path.read_text()
        self.assertEqual(controller.caller_fragment(text)["profile"], controller.SELECTION)
        self.assertEqual(quant.caller_route_fragment(text)["profile"], quant.SELECTION)
        draft_clause = "        github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-draft-reference' &&"
        independent_clause = "        github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-coexist-probe' &&\n        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||\n"
        coexist = text.replace(draft_clause, independent_clause + draft_clause)
        self.assertEqual(controller.caller_fragment(text), controller.caller_fragment(coexist))
        self.assertEqual(quant.caller_route_fragment(text), quant.caller_route_fragment(coexist))
        with self.assertRaises(ValueError):
            controller.caller_fragment(text.replace("inputs.profile == 'glimmer-draft-reference'", "inputs.profile == 'all'"))
        with self.assertRaises(ValueError):
            controller.caller_fragment(text.replace("cancel-in-progress: false", "cancel-in-progress: true"))
        with self.assertRaises(ValueError):
            controller.caller_fragment(text.replace("./.github/workflows/glimmer-draft-reference.yml", "./other.yml"))
        for build, tier in fmt.DRAFT_PAIRING.items():
            files, target, draft, _ = controller.closure(build, tier)
            self.assertIn(controller.ROUTE_KEY, files)
            self.assertEqual(target["build"], build)
            self.assertEqual(draft["tier"], tier)

    def test_static_matrix_policy_rejects_invalid_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            a, b = Path(work) / "a", Path(work) / "b"
            a.write_bytes(struct.pack("<2f", 1., 2.))
            b.write_bytes(struct.pack("<2f", 1., 2.))
            self.assertEqual(artifact.compare_native_matrix(a, b, [1, 2], "raw_embeddings")["relative_rmse"], 0.)
            b.write_bytes(struct.pack("<2f", 1., 3.))
            with self.assertRaises(ValueError):
                artifact.compare_native_matrix(a, b, [1, 2], "raw_embeddings")
            b.write_bytes(struct.pack("<2f", 1., float("nan")))
            with self.assertRaises(ValueError):
                artifact.compare_native_matrix(a, b, [1, 2], "raw_embeddings")
            with self.assertRaises(ValueError):
                artifact.compare_native_matrix(a, b, [1, 3], "raw_embeddings")

    def test_selector_reader_seals_raw_codebook_source_before_and_after(self):
        # Header/bit-pattern fixture, no model or learned module execution.
        header = json.dumps({"candidate_selector.predecessor_codebook": {"dtype": "BF16", "shape": [3, 2], "data_offsets": [0, 12]},
                             "candidate_selector.successor_codebook": {"dtype": "BF16", "shape": [3, 2], "data_offsets": [12, 24]}}).encode()
        data = struct.pack("<Q", len(header)) + header + struct.pack("<12H", *([0x3f80, 0x4000] * 3 + [0x4040, 0x4080] * 3))
        model = dict(tier="bf16", header=dict(size=len(header), sha256=fmt.sha(header)),
                     sha256={"model.safetensors": fmt.sha(data)})
        with tempfile.TemporaryDirectory() as work, mock.patch.multiple(fmt, VOCAB=3, RANK=2), \
                mock.patch.object(fmt, "pinned_draft", return_value=model), mock.patch.object(fmt, "check_draft_headers"):
            root = Path(work)
            file = root / "model.safetensors"
            file.write_bytes(data)
            (root / "receipt.json").write_text(json.dumps(dict(request=dict(draft_tier="bf16"), draft=model)))
            with artifact.SelectorCodebooks(root, root) as books:
                books.require_reference(root)
                self.assertEqual(books.row("predecessor", 2), (1., 2.))
                self.assertEqual(books.row("successor", 0), (3., 4.))
                with self.assertRaises(ValueError):
                    books.row("successor", 3)
            with self.assertRaisesRegex(ValueError, "source differs"):
                with artifact.SelectorCodebooks(root, root) as books:
                    file.write_bytes(data[:-2] + b"xx")
            with self.assertRaisesRegex(ValueError, "source differs"):
                with artifact.SelectorCodebooks(root, root):
                    self.fail("changed original bytes opened")

    def test_ambiguous_candidate_requires_independent_actual_score_axes(self):
        # Tiny metadata and raw arithmetic fixture only. The competing candidates
        # differ by much less than the frozen unary error bound. Forced canonical
        # scores alone cannot qualify the actual native table.
        case = dict(name="fixture", anchor=1)
        shapes = {"raw_logits": [2, 4], "candidate_ids": [2, 2], "selector_hidden": [2, 2], "selector_scores": [2, 4]}
        pred = {0: (1., 2.), 1: (3., 4.), 2: (5., 6.)}
        succ = {0: (7., 8.), 1: (9., 10.), 2: (11., 12.)}
        books = mock.Mock(spec=artifact.SelectorCodebooks)
        books.row.side_effect = lambda direction, token: (pred if direction == "predecessor" else succ)[token]
        with tempfile.TemporaryDirectory() as work, mock.patch.multiple(fmt, CASES=(case,), TOPK=2, VOCAB=4, RANK=2), \
                mock.patch.object(fmt, "matrix_shapes", return_value=shapes):
            ref, native = Path(work)/"ref", Path(work)/"native"
            ref.mkdir()
            native.mkdir()
            def write_matrix(root, name, values, code="f"):
                (root / artifact.matrix_file(case, name)).write_bytes(struct.pack(f"<{len(values)}{code}", *values))
            for root in (ref, native):
                write_matrix(root, "selector_hidden", [1., 2., 2., 3.])
                write_matrix(root, "selector_scores", [1., 2., 3., 4., 5., 6., 7., 8.])
            write_matrix(ref, "raw_logits", [10., 9., 8.99, 1., 5., 4., 1., 0.])
            write_matrix(native, "raw_logits", [10., 8.99, 9., 1., 5., 4., 1., 0.])
            write_matrix(ref, "candidate_ids", [0, 1, 0, 1], "i")
            write_matrix(native, "candidate_ids", [0, 2, 0, 1], "i")
            self.assertEqual(artifact.compare_candidates(ref, native / artifact.matrix_file(case, "raw_logits"),
                native / artifact.matrix_file(case, "candidate_ids"), case), 1)
            with self.assertRaisesRegex(ValueError, "missing or foreign"):
                artifact.compare_native_case(ref, native, case["name"], books)
            axes_name, scores_name = artifact.actual_selector_files(case)
            axes = native / axes_name
            scores = native / scores_name
            correct = [95., 138., 95., 138., 67., 82., 219., 274.]
            scores.write_bytes(struct.pack("<8f", *correct))
            axes.write_text(json.dumps(dict(senders=[[1, 1], [2, 0]], receivers=[[0, 2], [0, 1]])))
            with self.assertRaisesRegex(ValueError, "axes differ"):
                artifact.compare_native_case(ref, native, case["name"], books)
            axes.write_text(json.dumps(dict(senders=[[1, 1], [0, 2]], receivers=[[0, 2], [0, 1]])))
            scores.write_bytes(struct.pack("<8f", *([138., 95.] + correct[2:])))
            with self.assertRaisesRegex(ValueError, "score does not match"):
                artifact.compare_native_case(ref, native, case["name"], books)
            scores.write_bytes(struct.pack("<8f", *correct))
            result = artifact.compare_native_case(ref, native, case["name"], books)
            self.assertEqual(result["ambiguous_candidate_rows"], 1)
            self.assertEqual(result["actual_selector"], dict(rows=2, score_axis_max_bound_fraction=0.))


if __name__ == "__main__":
    unittest.main()
