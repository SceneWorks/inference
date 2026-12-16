"""Header, routing and layout checks for the Mochi proof. No learned execution."""
import hashlib
import itertools
import json
from pathlib import Path
import struct
import unittest

from scripts.ci.ms_pair import fixture


def unpack(row):
    _, _, blocks = row
    return [v for v, in struct.iter_unpack("<f", b"".join(blocks))]


class VideoFixtureTests(unittest.TestCase):
    def test_source_depth(self):
        mochi = fixture._header("mochi")["geometry"]["transformer/model.safetensors"]
        self.assertIn("transformer_blocks.0.attn1.to_add_out.weight", mochi)
        self.assertNotIn("transformer_blocks.1.attn1.to_add_out.weight", mochi)
        self.assertIn("transformer_blocks.1.norm1_context.linear_1.weight", mochi)
        self.assertEqual(fixture._retained("transformer_blocks.47.attn1.to_k.weight"),
                         "transformer_blocks.1.attn1.to_k.weight")

    def test_retired_svd_variants_are_not_registered(self):
        # SW-F407 retired SVD; no case, header row or probe may still describe it.
        self.assertEqual(set(fixture.CASES.values()), {"mochi"})
        self.assertEqual(set(json.loads((fixture.HERE / "headers.json").read_bytes())), {"mochi"})
        self.assertFalse(list(fixture.HERE.glob("*svd*")))
        self.assertFalse((fixture.HERE / "aux_shapes.json").exists())
        for variant in ("mlx-svd", "cuda-svd"):
            with self.assertRaises(ValueError):
                fixture._inputs(variant)

    def test_mochi_condition_rows_are_distinct_and_masked(self):
        inputs = fixture._inputs("mochi")
        self.assertEqual(unpack(inputs["mask"]), [1.] * 13 + [0.] * 243 + [1.] * 37 + [0.] * 219)
        rows = inputs["context"][2]
        first = next(rows)
        positive = next(itertools.islice(rows, 255, None))
        self.assertNotEqual(hashlib.sha256(first).digest(), hashlib.sha256(positive).digest())
        self.assertNotEqual(positive, bytes(len(positive)))

    def test_cases_bind_schedule_endpoints_and_actual_evaluation_events(self):
        for name, variant in fixture.CASES.items():
            spec = fixture.case_spec(name)
            settings = spec["settings"]
            self.assertEqual(spec["outer_steps"], 4)
            self.assertEqual(variant, "mochi")
            self.assertEqual(len(spec["trace"]), 4)
            self.assertEqual(settings["sigma_bits"][::4], [0, fixture._bits(1)])

    def test_base_and_candidate_share_the_same_registered_public_denoise_probe(self):
        root = Path(__file__).resolve().parents[2]
        for backend in ("mlx", "candle-cuda"):
            model = "mochi"
            render = lambda arm: fixture.overlay_source("candidate", backend, model, arm,
                                                         lambda revision, path: (root / path).read_bytes())
            blob = render("base")
            self.assertEqual(blob, render("head"))
            self.assertEqual(blob.count(b'#[ignore = "model inference; explicit model-proof workflow"]'), 1)
            self.assertNotIn(b"unsafe", blob)
        with self.assertRaisesRegex(ValueError, "unregistered"):
            fixture.overlay_source("candidate", "mlx", "svd", "head", lambda *_: b"")
