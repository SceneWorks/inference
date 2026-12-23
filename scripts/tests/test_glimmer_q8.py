"""Offline Glimmer artifact checks. No learned forward, network or full weights."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

from scripts.release import glimmer_q8 as q


SHA = "a" * 40
ENV = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_ACTIONS="true", GLIMMER_PROFILE="glimmer-q8",
           GITHUB_REPOSITORY="SceneWorks/inference", GITHUB_SHA=SHA)
REQUEST = dict(source_sha=SHA, backend="both", publish=False)
NAME = "model-00001-of-00001.safetensors"
BIAS = "model.vision_tower.layers.0.attn.k_proj.bias"
W = "lm_head.weight"
BF16 = {W: ["BF16", [2, 64]], BIAS: ["BF16", [2]]}
WIDTH = {"U32": 4, "U8": 1, "BF16": 2}


def snapshot(root, forms):
    root.mkdir(exist_ok=True)
    header, payload = {}, bytearray()
    for name, (dtype, shape) in forms.items():
        begin = len(payload)
        payload.extend((b"z" if name == BIAS else b"x") * math.prod(shape) * WIDTH[dtype])
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[begin, len(payload)])
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    (root / NAME).write_bytes(len(data).to_bytes(8, "little") + data + payload)
    q.write(root / q.INDEX, dict(metadata=dict(total_size=len(payload)), weight_map=dict.fromkeys(forms, NAME)))


class GlimmerQ8(unittest.TestCase):
    def test_only_explicit_cpu_preparation_on_exact_revision(self):
        wf = yaml.safe_load((q.ROOT / ".github/workflows/real-weights.yml").read_bytes())
        inputs = wf[True]["workflow_dispatch"]["inputs"]
        self.assertIn("glimmer-q8", inputs["profile"]["options"])
        self.assertEqual(inputs["glimmer_q8_request"]["default"], "{}")
        job = wf["jobs"]["glimmer-q8"]
        self.assertEqual(job["needs"], "validate-selection")
        self.assertEqual(job["if"], "github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-q8'")
        self.assertEqual(job["runs-on"], ["self-hosted", "macOS", "ARM64", "rw-llm"])
        self.assertEqual(job["env"]["GLIMMER_Q8_REQUEST"], "${{ inputs.glimmer_q8_request }}")
        self.assertEqual(job["steps"][-1]["with"]["path"],
                         "${{ runner.temp }}/glimmer-q8-${{ github.run_id }}-${{ github.run_attempt }}")
        with mock.patch.object(q, "repository_identity", return_value={"revision": SHA, "tree": SHA}) as identity:
            def plan(**changes):
                return q.plan(dict(ENV, GLIMMER_Q8_REQUEST=json.dumps(REQUEST | changes)))
            valid = plan()
            identity.assert_called_once_with(SHA)
            self.assertFalse(valid["publish"])
            self.assertEqual(valid["model"]["revision"], "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
            self.assertEqual(len(valid["model"]["sha256"]), 21)
            for change in (dict(source_sha="b"*40), dict(backend="cuda"), dict(publish=1),
                           dict(publish="false"), dict(source="INT4"), dict(repo="third-party/model")):
                with self.assertRaises(ValueError):
                    plan(**change)
            for change in (dict(GITHUB_EVENT_NAME="push"), dict(GLIMMER_PROFILE="all"),
                           dict(GITHUB_REPOSITORY="foreign/inference")):
                with self.assertRaises(ValueError):
                    q.plan(dict(ENV, GLIMMER_Q8_REQUEST=json.dumps(REQUEST)) | change)

    def test_every_original_name_shape_and_dtype_and_full_q8_payload(self):
        geometry = q.read(q.ROOT / "crates/llm/testdata/glimmer/geometry.json")["publisher"]["bf16"]
        for backend in q.QUANT:
            records = q.precision(backend)["tensors"]
            self.assertEqual(len(records), 1436)
            lines = [f"{name}\t{r['source'][0]}\t{json.dumps(r['source'][1], separators=(',', ':'))}\n"
                     for name, r in sorted(records.items())]
            self.assertEqual(hashlib.sha256("".join(lines).encode()).hexdigest(), geometry["name_dtype_shape_sha256"])
            parts = {k: v for row in records.values() for k, v in row["stored"].items()}
            self.assertEqual(len(parts), 2872 if backend == "mlx" else 1436)
            self.assertEqual(sum(WIDTH[d] * math.prod(s) for d, s in parts.values()), 31_708_092_416)
            for name in (W, "model.language_model.embed_tokens.weight",
                         "model.language_model.layers.51.self_attn.gate_proj.weight",
                         "model.vision_tower.layers.49.attn.v_proj.weight",
                         "model.vision_tower.layers.49.mlp.fc2.weight"):
                self.assertFalse(records[name]["retained"])
            for name in (BIAS, "model.vision_adapter.fc1.weight", "model.vision_projection.weight",
                         "model.vision_tower.patch_embedder.position_embedding_table.weight",
                         "model.vision_tower.patch_embedder.patch_embedding.weight"):
                self.assertTrue(records[name]["retained"])

    def test_sealed_origin_and_retained_bytes_for_both_native_formats(self):
        for backend, packed in (
                ("candle", {W: ["U8", [2, 2, 34]]}),
                ("mlx", {W: ["U32", [2, 16]], "lm_head.scales": ["BF16", [2, 1]],
                         "lm_head.biases": ["BF16", [2, 1]]})):
            records = {W: dict(source=BF16[W], retained=False, stored=packed),
                       BIAS: dict(source=BF16[BIAS], retained=True, stored={BIAS: BF16[BIAS]})}
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(q, "PAYLOAD_BYTES", 140), \
                    mock.patch.object(q, "precision", return_value=dict(tensors=records)), \
                    mock.patch.object(q, "EXTRA", {"LICENSE": hashlib.sha256(b"terms").hexdigest()}):
                source, output = Path(tmp)/"bf16", Path(tmp)/"q8"
                snapshot(source, BF16)
                snapshot(output, {**packed, BIAS: BF16[BIAS]})
                q.write(source / "config.json", {"model_type": "muse_glimmer"})
                (source / "LICENSE").write_bytes(b"terms")
                hashes = {p.name: q.publisher.file_digests(p)[1] for p in source.iterdir()}
                doc = dict(model=dict(repo="publisher/base", revision=SHA, sha256=hashes),
                           source=dict(revision=SHA, tree=SHA))
                digests = q.documents(output, source, backend, doc, "b"*64)
                origin = q.read(output / q.ORIGIN)
                self.assertEqual(origin["backend"], backend)
                self.assertEqual(origin["build"], backend + "_q8")
                self.assertEqual(origin["tier"], "q8")
                self.assertEqual(origin["source_repo"], "publisher/base")
                self.assertEqual(origin["source_revision"], SHA)
                self.assertEqual(origin["source_config_sha256"], hashes["config.json"])
                self.assertEqual(origin["source_index_sha256"], hashes[q.INDEX])
                self.assertEqual(origin["files"], q.files({k: v for k, v in digests.items() if k != q.ORIGIN}))
                self.assertEqual(q.read(output / "config.json")["quantization"], q.QUANT[backend])
                path = output / NAME
                path.write_bytes(path.read_bytes()[:-1] + b"!")
                with self.assertRaisesRegex(ValueError, "retained BF16"):
                    q.verify_data(source, output, records, {NAME})

    def test_foreign_index_duplicate_shape_offset_and_truncation_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / NAME
            snapshot(root, BF16)
            data = path.read_bytes()
            for bad in (data[:-1], data + b"!", data.replace(b"[2, 64]", b"[4, 32]"),
                        data.replace(b"[0, 256]", b"[1, 257]"), data.replace(b"BF16", b"F16 "),
                        data.replace(b'"shape": ', b'"dtype": ')):
                self.assertNotEqual(data, bad)
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    q.inventory(root, BF16, {NAME}, 260)
            path.write_bytes(data)
            index = q.read(root / q.INDEX)
            index["weight_map"][W] = "../foreign.safetensors"
            q.write(root / q.INDEX, index)
            with self.assertRaises(ValueError):
                q.inventory(root, BF16, {NAME}, 260)

    def test_existing_and_anonymous_remote_must_be_exact(self):
        target = "SceneWorks/muse-glimmer-1.5-30b-mlx-q8"
        files = {NAME: (123, "f"*64, "b"*40)}
        row = SimpleNamespace(rfilename=NAME, size=123, lfs={"sha256": "f"*64})
        head = SimpleNamespace(id=target, private=False, gated=False, siblings=[row])
        q.check_destination(target, head, files)
        for extra in [dict(id=target.lower()), dict(private=True), dict(gated=True),
                      dict(siblings=[SimpleNamespace(rfilename="other")])]:
            with self.assertRaises(ValueError):
                q.check_destination(target, SimpleNamespace(**(vars(head) | extra)), files)
        remote = {NAME: {"size": 123, "lfs": {"size": 123, "sha256": "f"*64}}}
        with mock.patch.dict(sys.modules, {"huggingface_hub": mock.Mock()}), \
                mock.patch.object(q.publisher, "repository_head", return_value=head), \
                mock.patch.object(q.publisher, "publish", return_value={"revision": SHA}), \
                mock.patch.object(q, "pinned_manifest", return_value=("", b"", remote)):
            self.assertEqual(q.publish("mlx", Path("candidate"), files),
                             dict(build="mlx_q8", repository=target, revision=SHA, files=q.files(files)))
            remote[NAME]["lfs"]["sha256"] = "e"*64
            with self.assertRaisesRegex(ValueError, "published"):
                q.publish("mlx", Path("candidate"), files)
