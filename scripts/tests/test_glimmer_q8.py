"""Offline Glimmer artifact checks. No learned forward, network or full weights."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

from scripts.ci import stage_pinned_hub_snapshots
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
        self.assertEqual(job["runs-on"], """${{ fromJSON(toJSON(fromJSON(inputs.glimmer_q8_request).publish) == 'true' && '["self-hosted","macOS","ARM64","rw-llm","cv-validation"]' || '["self-hosted","macOS","ARM64","rw-llm"]') }}""")
        self.assertEqual(job["env"]["GLIMMER_Q8_REQUEST"], "${{ inputs.glimmer_q8_request }}")
        self.assertEqual(job["steps"][-1]["with"]["path"],
                         "${{ runner.temp }}/glimmer-q8-${{ github.run_id }}-${{ github.run_attempt }}")
        with mock.patch.object(q, "repository_identity", return_value={"revision": SHA, "tree": SHA}) as identity:
            def plan(**changes):
                return q.plan(dict(ENV, GLIMMER_Q8_REQUEST=json.dumps(REQUEST | changes)))
            self.assertEqual(plan(backend="mlx", publish=True)["backend"], "mlx")
            v3 = plan(backend="mlx", publish=True, recipe=q.MLX_V3)
            self.assertEqual(v3["candidate"], dict(repository=q.MLX_V3_REPOSITORY,
                            payload_bytes=q.MLX_V3_PAYLOAD_BYTES, max_shard_payload_bytes=q.MLX_V3_MAX_SHARD_PAYLOAD,
                            scratch_required_bytes=q.MLX_V3_STREAM_BYTES))
            self.assertEqual(plan(backend="mlx", publish=False, recipe=q.MLX_V3)["candidate"]["scratch_required_bytes"],
                             q.MLX_V3_OUTPUT_BYTES)
            for alterations in (dict(backend="candle", recipe=q.MLX_V3), dict(backend="both", recipe=q.MLX_V3),
                                dict(backend="mlx", recipe="foreign"), dict(backend="mlx", recipe=None)):
                with self.assertRaises(ValueError):
                    plan(**alterations)
            identity.reset_mock()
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
            self.assertEqual(sum(WIDTH[d] * math.prod(s) for d, s in parts.values()), q.PAYLOAD_BYTES[backend])
            for name in (W, "model.language_model.embed_tokens.weight"):
                self.assertEqual(records[name]["retained"], backend == "candle")
                if backend == "candle":
                    self.assertEqual(records[name]["stored"], {name: ["BF16", [202048, 6656]]})
            self.assertEqual(records["model.language_model.layers.51.self_attn.gate_proj.weight"]["retained"],
                             backend == "candle")
            for name in ("model.vision_tower.layers.49.attn.v_proj.weight",
                         "model.vision_tower.layers.49.mlp.fc2.weight"):
                self.assertEqual(records[name]["retained"], backend == "candle")
            for name in (BIAS, "model.vision_adapter.fc1.weight", "model.vision_projection.weight",
                         "model.vision_tower.patch_embedder.position_embedding_table.weight",
                         "model.vision_tower.patch_embedder.patch_embedding.weight"):
                self.assertTrue(records[name]["retained"])

    def test_exact_candle_expansion_and_mlx_affine_precision_maps(self):
        mlx = q.precision("mlx")
        self.assertEqual(q.QUANT["mlx"], {"bits": 8, "group_size": 32})
        encoded = (json.dumps(mlx, sort_keys=True, separators=(",", ":")) + "\n").encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         "1e553cd47338be56dc94f06e61400f162a0251f7ae6644f3f19d31cdd7a29c90")
        spec = q.precision("candle")
        encoded = (json.dumps(spec, sort_keys=True, separators=(",", ":")) + "\n").encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         "d61c3adac93b40c6a2d9b9184f61a0d6280e18f9610836699db01d8a31db2c83")
        candle = spec["tensors"]
        expected = {f"model.language_model.layers.{layer}.mlp.{kind}_proj.weight"
                    for layer in range(52) for kind in ("gate", "up")}
        self.assertEqual({k for k, v in candle.items() if not v["retained"]}, expected)
        changed = {k for k, v in mlx["tensors"].items() if v["retained"] != candle[k]["retained"]}
        vision = {k for k in changed if k.startswith("model.vision_tower.layers.")}
        self.assertEqual(len(vision), 300)
        retained = {f"model.language_model.layers.{layer}.{kind}_proj.weight"
                    for layer in range(52) for kind in ("self_attn.q", "self_attn.k", "self_attn.v",
                                                         "self_attn.gate", "self_attn.o", "mlp.down")}
        self.assertEqual(changed - vision, retained | {W, "model.language_model.embed_tokens.weight"})
        for name, spec in mlx["tensors"].items():
            if not spec["retained"]:
                rows, cols = spec["source"][1]
                stem = name.removesuffix(".weight")
                self.assertEqual(spec["stored"], {name: ["U32", [rows, cols // 4]],
                    stem + ".scales": ["BF16", [rows, cols // 32]], stem + ".biases": ["BF16", [rows, cols // 32]]})
        for name, spec in candle.items():
            if spec["retained"]:
                self.assertEqual(spec["stored"], {name: spec["source"]})
            else:
                self.assertTrue(name.startswith("model.language_model.layers."))
                rows, cols = spec["source"][1]
                self.assertEqual(spec["stored"], {name: ["U8", [rows, cols // 32, 34]]})

    def test_mlx_v3_retains_only_the_original_residual_writers(self):
        original = q.precision("mlx")
        candidate = q.precision("mlx", q.MLX_V3)
        expected = {f"model.language_model.layers.{layer}.{target}.weight" for layer in range(52)
                    for target in ("self_attn.o_proj", "mlp.down_proj")}
        self.assertEqual({name for name, row in candidate["tensors"].items() if row != original["tensors"][name]}, expected)
        for name in expected:
            self.assertEqual(candidate["tensors"][name], dict(source=original["tensors"][name]["source"], retained=True,
                                                            stored={name: original["tensors"][name]["source"]}))
        self.assertEqual((candidate["packed"], candidate["retained"], candidate["packed_values"], candidate["retained_values"]),
                         (614, 822, 21_372_665_856, 8_403_960_832))
        payload = sum(math.prod(shape)*WIDTH[dtype] for row in candidate["tensors"].values() for dtype, shape in row["stored"].values())
        self.assertEqual(payload, q.MLX_V3_PAYLOAD_BYTES)
        encoded = (json.dumps(candidate, sort_keys=True, separators=(",", ":")) + "\n").encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), "1364ee18042986e3da21b8fa2723eeddb3507ff1a7bec4331b04982f0db2d933")
        self.assertEqual(q.destination("mlx", q.MLX_V3), "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v3")
        self.assertEqual(q.destination("mlx", None), "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v2")
        self.assertEqual(q.MLX_V3_MAX_SHARD_PAYLOAD, 3_692_322_816)
        self.assertLess(q.MLX_V3_STREAM_BYTES, 40_439_783_424)
        self.assertGreater(q.MLX_V3_OUTPUT_BYTES, 40_439_783_424)
        ambient = {"GLIMMER_Q8_RECIPE": "foreign", "GLIMMER_Q8_STREAM": "foreign", "MLX_NATIVE_TEST": "pinned"}
        self.assertEqual(q.pack_environment(ambient, None, False), {"MLX_NATIVE_TEST": "pinned"})
        self.assertEqual(q.pack_environment(ambient, q.MLX_V3, True),
                         {"GLIMMER_Q8_RECIPE": q.MLX_V3, "GLIMMER_Q8_STREAM": "1", "MLX_NATIVE_TEST": "pinned"})

    def test_sealed_origin_and_retained_bytes_for_both_native_formats(self):
        layer = "model.language_model.layers.0.mlp.gate_proj.weight"
        for backend, head in (
                ("candle", {W: BF16[W]}),
                ("mlx", {W: ["U32", [2, 16]], "lm_head.scales": ["BF16", [2, 2]],
                         "lm_head.biases": ["BF16", [2, 2]]})):
            records = {W: dict(source=BF16[W], retained=backend == "candle", stored=head),
                       BIAS: dict(source=BF16[BIAS], retained=True, stored={BIAS: BF16[BIAS]})}
            if backend == "candle":
                records[layer] = dict(source=BF16[W], retained=False, stored={layer: ["U8", [2, 2, 34]]})
                for key in ("model.vision_tower.layers.0.attn.k_proj.weight",
                            "model.language_model.layers.0.self_attn.q_proj.weight",
                            "model.language_model.layers.51.mlp.down_proj.weight"):
                    records[key] = dict(source=BF16[W], retained=True, stored={key: BF16[W]})
            with tempfile.TemporaryDirectory() as tmp, mock.patch.object(q, "PAYLOAD_BYTES", {"candle": 1164, "mlx": 148}), \
                    mock.patch.object(q, "precision", return_value=dict(tensors=records)), \
                    mock.patch.object(q, "EXTRA", {"LICENSE": hashlib.sha256(b"terms").hexdigest()}):
                source, output = Path(tmp)/"bf16", Path(tmp)/"q8"
                snapshot(source, {k: r["source"] for k, r in records.items()})
                snapshot(output, {k: v for row in records.values() for k, v in row["stored"].items()})
                q.write(source / "config.json", {"model_type": "muse_glimmer"})
                (source / "LICENSE").write_bytes(b"terms")
                hashes = {p.name: q.publisher.file_digests(p)[1] for p in source.iterdir()}
                doc = dict(model=dict(repo="publisher/base", revision=SHA, sha256=hashes),
                           source=dict(revision=SHA, tree=SHA))
                digests = q.documents(output, source, backend, doc)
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
                data = bytearray(path.read_bytes())
                # Corrupt each retained tensor in turn, including attention and MLP down.
                start = 8 + int.from_bytes(data[:8], "little")
                header = json.loads(data[8:start])
                for key, record in records.items():
                    if not record["retained"]:
                        continue
                    offset = start + header[key]["data_offsets"][1] - 1
                    data[offset] ^= 1
                    path.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, "retained BF16"):
                        q.verify_data(source, output, records, {NAME}, backend)
                    data[offset] ^= 1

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
        target = "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v2"
        files = {NAME: (123, "f"*64, "b"*40)}
        row = SimpleNamespace(rfilename=NAME, size=123, lfs={"sha256": "f"*64})
        head = SimpleNamespace(id=target, sha=SHA, private=False, gated=False, siblings=[row])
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
            for suffix in ("", "-v2", "-v3"):
                head.id = "SceneWorks/muse-glimmer-1.5-30b-candle-q8" + suffix
                with self.assertRaisesRegex(ValueError, "destination"):
                    q.publish("candle", Path("candidate"), files)
            head.id = "SceneWorks/muse-glimmer-1.5-30b-candle-q8-v4"
            self.assertEqual(q.publish("candle", Path("candidate"), files),
                             dict(build="candle_q8", repository=head.id, revision=SHA, files=q.files(files)))
            head.id = target
            remote[NAME]["lfs"]["sha256"] = "e"*64
            with self.assertRaisesRegex(ValueError, "published"):
                q.publish("mlx", Path("candidate"), files)

    def test_mlx_native_preflight_precedes_hub_and_leaves_candle_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache = root / "cache"
            cache.mkdir()
            env = dict(DEV_HOST_ROOT=tmp, CARGO_TARGET_DIR=str(root / "build"), TMPDIR=tmp,
                       MODEL_PROOF_HUB_ROOT=str(cache), RUNNER_TEMP=tmp, GITHUB_RUN_ID="1")
            doc = dict(backend="mlx", model=dict(repo="publisher/base", revision=SHA), publish=False)
            missing = SimpleNamespace(returncode=1, stdout="", stderr="no archive")
            with (mock.patch.dict(os.environ, env), mock.patch.object(q, "plan", return_value=doc),
                  mock.patch.object(q, "runner_hub_cache", return_value=cache),
                  mock.patch.object(stage_pinned_hub_snapshots, "stage", side_effect=RuntimeError("stage")) as stage,
                  mock.patch.object(q.subprocess, "run", return_value=missing) as run):
                os.environ["GITHUB_RUN_ATTEMPT"] = "1"
                with self.assertRaisesRegex(ValueError, "Metal Toolchain missing"):
                    q.main()
                self.assertEqual(run.call_args.args[0], ["xcrun", "-sdk", "macosx", "metal", "--version"])
                stage.assert_not_called()
                run.reset_mock()
                doc["backend"] = "candle"
                os.environ["GITHUB_RUN_ATTEMPT"] = "2"
                with self.assertRaisesRegex(RuntimeError, "stage"):
                    q.main()
                run.assert_not_called()

    def test_mlx_refuses_a_changed_cached_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "libmlx.a").write_bytes(b"foreign")
            result = SimpleNamespace(returncode=0, stdout=f"PMETAL_MLX_PREBUILT_DIR={root}\n"
                                     f"PMETAL_METALLIB_PATH={root}/mlx.metallib\n")
            with mock.patch.object(q.subprocess, "run", return_value=result):
                with self.assertRaisesRegex(ValueError, "libmlx.a"):
                    q.mlx_environment({}, root)

    def test_one_candidate_output_size_includes_only_payload_and_metadata(self):
        self.assertEqual(len(q.CANDLE_SHARDS), 12)
        self.assertEqual(sum(size for size, _ in q.CANDLE_SHARDS.values()), 46_594_999_032)
        self.assertEqual(q.STREAM_BYTES, 4_874_139_376 + 64 * 1024**2)
        self.assertLess(q.STREAM_BYTES, 40_439_783_424)  # Measured secondary scratch in run 51272880202.
        for backend, payload in (("candle", 46_594_820_096), ("mlx", 33_564_436_480)):
            self.assertEqual(q.OUTPUT_BYTES[backend], payload + 64 * 1024**2)
            self.assertLessEqual(q.OUTPUT_BYTES[backend], 52_250_152_960)  # Free bytes in run 51217479333.

    def test_check_local_scratch_after_build_and_recover_committed_upload(self):
        """Replay a manual run with a cached Hub, synthetic packer and simulated Hub commit."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cache, scratch, target = root / "cache", root / "host/tmp", root / "host/build"
            scratch.mkdir(parents=True)
            binary = target / "release/examples/prepare_glimmer_mlx_q8"
            binary.parent.mkdir(parents=True)
            source = stage_pinned_hub_snapshots.snapshot_dir(cache, "publisher/base", SHA)
            source.parent.mkdir(parents=True)
            snapshot(source, BF16)
            q.write(source / "config.json", {"model_type": "muse_glimmer"})
            hashes = {p.name: q.publisher.file_digests(p)[1] for p in source.iterdir()}
            doc = dict(model=dict(repo="publisher/base", revision=SHA, sha256=hashes), backend="mlx",
                       publish=True, source=dict(revision=SHA, tree=SHA))
            staged = {q.SLOT: dict(repository="publisher/base", revision=SHA, subfolder="", path=str(source),
                                   status="hub_content_verified", file_versions=dict(q.hub.snapshot_versions(source, hashes)))}
            env = dict(DEV_HOST_ROOT=str(root / "host"), CARGO_TARGET_DIR=str(target), TMPDIR=str(scratch),
                       MODEL_PROOF_HUB_ROOT=str(cache), RUNNER_TEMP=str(root), GITHUB_RUN_ID="1")
            packed = {W: ["U32", [2, 16]], "lm_head.scales": ["BF16", [2, 2]], "lm_head.biases": ["BF16", [2, 2]]}
            records = {W: dict(source=BF16[W], retained=False, stored=packed),
                       BIAS: dict(source=BF16[BIAS], retained=True, stored={BIAS: BF16[BIAS]})}
            repo = "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v2"
            head = SimpleNamespace(id=repo, private=False, gated=False, siblings=[], sha="c"*40)
            remote = {}
            events = []

            cell = root / "prebuilt"
            cell.mkdir()
            pins = {}
            for filename in q.MLX_FILES:
                (cell / filename).write_bytes(filename.encode())
                pins[filename] = hashlib.sha256(filename.encode()).hexdigest()

            def run(command, **kwargs):
                if command[0] == str(q.ROOT / "scripts/fetch-prebuilt-mlx.sh"):
                    self.assertEqual(command[1:], ["--deployment-target", "26.2", "--build-type", "Release"])
                    return SimpleNamespace(returncode=0, stdout=f"PMETAL_MLX_PREBUILT_DIR={cell}\n"
                                           f"PMETAL_METALLIB_PATH={cell}/mlx.metallib\n")
                self.assertEqual(kwargs["env"]["PMETAL_MLX_PREBUILT_DIR"], str(cell))
                self.assertEqual(kwargs["env"]["PMETAL_METALLIB_PATH"], str(cell / "mlx.metallib"))
                if command[0] == "cargo":
                    self.assertEqual(command[-3:], ["mlx-llm", "--example", binary.name])
                    events.append("build")
                    binary.write_bytes(f"metallib slot {os.environ['GITHUB_RUN_ATTEMPT']}".encode())
                else:
                    events.append("pack")
                    self.assertEqual(command[:2], [binary, source])
                    snapshot(command[-1], {**packed, BIAS: BF16[BIAS]})

            def commit(destination, local, prefixes, message, **kwargs):
                self.assertEqual(destination, repo)
                for name, (size, digest, _) in kwargs["digests"].items():
                    remote[name] = dict(size=size, lfs=dict(size=size, sha256=digest))
                    head.siblings.append(SimpleNamespace(rfilename=name, **remote[name]))
                return dict(revision=head.sha)

            def capacity(path):
                if path == cache:
                    return SimpleNamespace(free=1024**4)
                self.assertEqual(path, scratch)
                events.append("space")
                # Check the real output bound even though the synthetic shard is tiny.
                free = {"1": 33_631_545_343, "2": 52_250_152_960}.get(os.environ["GITHUB_RUN_ATTEMPT"], 33_631_545_344)
                return SimpleNamespace(free=free)

            with mock.patch.dict(os.environ, env), mock.patch.object(q, "plan", return_value=doc), \
                    mock.patch.object(q, "runner_hub_cache", return_value=cache), \
                    mock.patch.object(stage_pinned_hub_snapshots, "stage", return_value=staged) as stage, \
                    mock.patch.object(q, "MLX_FILES", pins), mock.patch.object(q.shutil, "disk_usage", side_effect=capacity), \
                    mock.patch.object(q.subprocess, "run", side_effect=run), \
                    mock.patch.object(q, "precision", return_value=dict(tensors=records)), \
                    mock.patch.object(q, "PAYLOAD_BYTES", {"mlx": 148}), mock.patch.object(q, "EXTRA", {}), \
                    mock.patch.dict(sys.modules, {"huggingface_hub": mock.Mock()}), \
                    mock.patch.object(q.publisher, "repository_head", return_value=head), \
                    mock.patch.object(q.publisher, "publish", side_effect=commit) as upload, \
                    mock.patch.object(q, "pinned_manifest", side_effect=[OSError("offline"), ("", b"", remote)]) as readback:
                os.environ["GITHUB_RUN_ATTEMPT"] = "1"
                with self.assertRaisesRegex(ValueError, "Glimmer Q8 needs"):
                    q.main()
                stage.assert_called_once_with(
                    {q.SLOT: dict(repository="publisher/base", revision=SHA, subfolder="")}, cache, seal_slots={q.SLOT})
                self.assertEqual(events, ["build", "space"])
                upload.assert_not_called()
                os.environ["GITHUB_RUN_ATTEMPT"] = "2"
                with self.assertRaisesRegex(OSError, "offline"):
                    q.main()
                first = root / "glimmer-q8-1-2/mlx"
                self.assertFalse((first / "build.json").exists())
                self.assertEqual(q.read(first.parent / "mlx-native.json")["sha256"], pins)
                self.assertFalse((first.parent / "candle").exists())
                os.environ["GITHUB_RUN_ATTEMPT"] = "3"
                with mock.patch("builtins.print"):
                    q.main()
                retry = root / "glimmer-q8-1-3/mlx"
                self.assertNotEqual(q.read(first / "candidate.json")["producer_sha256"],
                                    q.read(retry / "candidate.json")["producer_sha256"])
                self.assertEqual((first / q.ORIGIN).read_bytes(), (retry / q.ORIGIN).read_bytes())
                self.assertEqual(q.read(retry / "build.json")["revision"], head.sha)
                self.assertEqual(readback.call_args_list, [mock.call(repo, head.sha)] * 2)
                self.assertEqual(events[2:], ["build", "space", "pack"] * 2)
                head.siblings[0].size += 1
                os.environ["GITHUB_RUN_ATTEMPT"] = "4"
                with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                    q.main()
                upload.assert_called_once()
                self.assertEqual(list(scratch.iterdir()), [])


class StreamFixture:
    """A two-shard CPU fixture uses the actual pipe protocol, publisher and final readback."""
    backend = "candle"
    recipe = None

    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        cache, target = root / "hub", root / "build"
        self.scratch, self.output = root / "scratch", root / "glimmer-q8-1-1" / self.backend
        self.scratch.mkdir()
        src = stage_pinned_hub_snapshots.snapshot_dir(cache, "publisher/base", SHA)
        src.parent.mkdir(parents=True)
        self.template = root / "template"
        is_mlx = self.backend == "mlx"
        self.retained_key = "model.language_model.layers.51.mlp.down_proj.weight" if is_mlx else BIAS
        dense = {W: BF16[W], self.retained_key: BF16[W] if is_mlx else BF16[BIAS]}
        packed = {W: ["U32", [2, 16]], "lm_head.scales": ["BF16", [2, 2]], "lm_head.biases": ["BF16", [2, 2]]} if is_mlx else {W: ["U8", [2, 2, 34]]}
        self.parts = {W: "a.safetensors", self.retained_key: "b.safetensors"}
        records = {W: dict(source=dense[W], retained=False, stored=packed),
                   self.retained_key: dict(source=dense[self.retained_key], retained=True, stored={self.retained_key:dense[self.retained_key]})}
        payload, max_shard = 0, 0
        for folder, layout in ((src, {name: {name: form} for name, form in dense.items()}),
                               (self.template, {name: row["stored"] for name, row in records.items()})):
            total = 0
            bindings = {}
            for key, filename in self.parts.items():
                forms = layout[key]
                snapshot(folder, forms)
                (folder / NAME).rename(folder / filename)
                size = sum(math.prod(shape)*WIDTH[dtype] for dtype, shape in forms.values())
                total += size
                bindings.update(dict.fromkeys(forms, filename))
                if folder == self.template:
                    max_shard = max(max_shard, size)
            q.write(folder / q.INDEX, dict(metadata=dict(total_size=total), weight_map=bindings))
            if folder == self.template:
                payload = total
        q.write(src / "config.json", {})
        self.pins = {name: q.publisher.file_digests(self.template / name)[:2] for name in self.parts.values()}
        hashes = {p.name: q.publisher.file_digests(p)[1] for p in src.iterdir()}
        doc = dict(model=dict(repo="publisher/base", revision=SHA, sha256=hashes), backend=self.backend,
                   publish=True, source=dict(revision=SHA, tree=SHA))
        if is_mlx:
            doc["recipe"] = self.recipe
        staged = {q.SLOT: dict(repository="publisher/base", revision=SHA, subfolder="", path=str(src),
                               status="hub_content_verified", file_versions=dict(q.hub.snapshot_versions(src, hashes)))}
        self.binary = target / "release/examples" / f"prepare_glimmer_{self.backend}_q8"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_text(f"""
import os, shutil, sys
from pathlib import Path
src, out = Path({str(self.template)!r}), Path(sys.argv[-1])
assert os.environ['GLIMMER_Q8_STREAM'] == '1'
assert os.environ.get('GLIMMER_Q8_RECIPE') == {self.recipe!r}
if {is_mlx!r}: assert os.environ['MLX_NATIVE_TEST'] == 'pinned'
out.mkdir()
for shard in sorted(src.glob('*.safetensors')):
    dest = out / shard.name
    shutil.copyfile(shard, dest)
    print(shard.name, flush=True)
    assert input() == shard.name and not dest.exists()
shutil.copyfile(src / '{q.INDEX}', out / '{q.INDEX}')
""", encoding="utf-8")
        # Use the interpreter explicitly so the pipe fixture also works on
        # non-POSIX test hosts and temporary directories mounted noexec.
        spawn = q.subprocess.Popen
        self.enterContext(mock.patch.object(q.subprocess, "Popen",
                          side_effect=lambda cmd, **kw: spawn([sys.executable, *cmd], **kw)))
        env = dict(DEV_HOST_ROOT=str(root), CARGO_TARGET_DIR=str(target), TMPDIR=str(self.scratch),
                   MODEL_PROOF_HUB_ROOT=str(cache), RUNNER_TEMP=str(root), GITHUB_RUN_ID="1", GITHUB_RUN_ATTEMPT="1")
        hub = mock.Mock()
        hub.CommitOperationAdd.side_effect = SimpleNamespace
        self.api = hub.HfApi.return_value
        self.api.whoami.return_value = {"name": "publisher"}
        self.repo, self.remote = q.destination(self.backend, self.recipe), {}
        self.head = SimpleNamespace(id=self.repo, sha=SHA, private=False, gated=False, siblings=[])
        self.api.model_info.return_value = self.head
        self.api.preupload_lfs_files.side_effect = self.stage
        self.api.create_commit.side_effect = self.commit
        errors = SimpleNamespace(FileDuplicationError=ValueError, HfHubHTTPError=RuntimeError)
        self.enterContext(mock.patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.errors": errors}))
        self.enterContext(mock.patch.dict(os.environ, env))
        self.enterContext(mock.patch.multiple(q, PAYLOAD_BYTES={"candle": payload}, EXTRA={}, CANDLE_SHARDS=self.pins,
                         plan=lambda env: doc, precision=lambda backend, recipe=None: dict(tensors=records),
                         runner_hub_cache=lambda env: cache, pinned_manifest=self.readback))
        if is_mlx:
            self.enterContext(mock.patch.multiple(q, MLX_V3_PAYLOAD_BYTES=payload, MLX_V3_MAX_SHARD_PAYLOAD=max_shard,
                                                 mlx_environment=lambda env, out: dict(env, MLX_NATIVE_TEST="pinned")))
        self.enterContext(mock.patch.object(q.hub, "stage", return_value=staged))
        self.enterContext(mock.patch.object(q.subprocess, "run"))
        self.stream_bytes = q.MLX_V3_STREAM_BYTES if is_mlx else q.STREAM_BYTES
        self.space = self.enterContext(mock.patch.object(q.shutil, "disk_usage", return_value=SimpleNamespace(free=self.stream_bytes)))

    def stage(self, repo_id, repo_type, additions, free_memory):
        op, = additions
        self.assertEqual((repo_id, repo_type, free_memory), (self.repo, "model", True))
        path = Path(op.path_or_fileobj)
        self.assertEqual(list(path.parent.glob("*.safetensors")), [path])
        size, sha, _ = q.publisher.file_digests(path)
        op.upload_info = SimpleNamespace(size=size, sha256=bytes.fromhex(sha))
        op.path_or_fileobj = b""

    def commit(self, repo_id, repo_type, operations, commit_message, parent_commit):
        self.assertEqual((repo_id, repo_type, parent_commit), (self.repo, "model", SHA))
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.assertTrue((self.output / "candidate.json").is_file())
        for op in operations:
            key = op.path_in_repo
            if key in self.pins:
                self.assertEqual(op.path_or_fileobj, b"")
                size, sha = self.pins[key]
            else:
                size, sha, _ = q.publisher.file_digests(Path(op.path_or_fileobj))
            self.remote[key] = dict(size=size, lfs=dict(size=size, sha256=sha))
            self.head.siblings.append(SimpleNamespace(rfilename=key, **self.remote[key]))
        self.head.sha = "b"*40
        return SimpleNamespace(oid=self.head.sha)

    def readback(self, repo, revision):
        self.assertEqual((repo, revision), (self.repo, self.head.sha))
        return "", b"", self.remote

class CandleStreamTests(StreamFixture, unittest.TestCase):
    def test_single_commit_after_all_acks_and_exact_immutable_retry(self):
        q.main()
        row = q.read(self.output / "build.json")
        self.assertEqual({r["path"] for r in row["files"]}, set(self.pins) | {
            q.INDEX, "config.json", "README.md", q.ORIGIN, q.PRECISION})
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        q.main()
        self.api.create_commit.assert_called_once()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.assertFalse(list(self.scratch.iterdir()))

    def test_refuses_bad_index_after_all_preuploads(self):
        index = q.read(self.template / q.INDEX)
        index["weight_map"][W] = self.parts[BIAS]
        q.write(self.template / q.INDEX, index)
        with self.assertRaisesRegex(ValueError, "index census"):
            q.main()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.api.create_commit.assert_not_called()

    def test_refuses_unconfirmed_preupload(self):
        self.api.preupload_lfs_files.side_effect = None
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            q.main()
        self.api.create_commit.assert_not_called()
        self.assertFalse(list(self.scratch.iterdir()))

    def test_retained_bytes_checked_even_if_digest_agrees(self):
        path = self.template / self.parts[BIAS]
        path.write_bytes(path.read_bytes()[:-1] + b"!")
        self.pins[path.name] = q.publisher.file_digests(path)[:2]
        with self.assertRaisesRegex(ValueError, "retained BF16"):
            q.main()
        self.api.preupload_lfs_files.assert_called_once()
        self.api.create_commit.assert_not_called()

    def test_wrong_packed_bytes_refused(self):
        path = self.template / self.parts[W]
        path.write_bytes(path.read_bytes()[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "rebuild differs"):
            q.main()
        self.api.preupload_lfs_files.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_no_commit_on_insufficient_space_or_late_nonzero_exit(self):
        self.space.return_value = SimpleNamespace(free=q.STREAM_BYTES-1)
        with self.assertRaisesRegex(ValueError, "Glimmer Q8 needs"):
            q.main()
        self.api.preupload_lfs_files.assert_not_called()
        self.space.return_value.free += 1
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        self.binary.write_text(self.binary.read_text(encoding="utf-8") + "sys.exit(1)\n", encoding="utf-8")
        with self.assertRaises(q.subprocess.CalledProcessError):
            q.main()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.api.create_commit.assert_not_called()

    def test_timeout_kills_packer_and_cleans_stage(self):
        self.binary.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        with mock.patch.object(q.threading, "Timer", side_effect=lambda _, kill: SimpleNamespace(
                start=kill, cancel=lambda: None)), self.assertRaises(q.subprocess.CalledProcessError):
            q.main()
        self.api.create_commit.assert_not_called()
        self.assertFalse(list(self.scratch.iterdir()))

    def test_refuses_changed_source_even_after_confirmed_preuploads(self):
        with mock.patch.object(q.hub, "snapshot_versions", return_value={}):
            with self.assertRaisesRegex(ValueError, "producer or source changed"):
                q.main()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.api.create_commit.assert_not_called()

    def test_no_transfer_to_foreign_repo_or_on_missing_authentication(self):
        self.api.whoami.return_value = {}
        with self.assertRaisesRegex(ValueError, "authenticated publisher"):
            q.main()
        self.api.create_repo.assert_not_called()
        self.api.whoami.return_value = {"name": "publisher"}
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        self.head.siblings.append(SimpleNamespace(rfilename="foreign"))
        with self.assertRaisesRegex(ValueError, "foreign Candle shards"):
            q.main()
        self.api.preupload_lfs_files.assert_not_called()
        self.api.create_commit.assert_not_called()


class MlxV3StreamTests(StreamFixture, unittest.TestCase):
    backend = "mlx"
    recipe = q.MLX_V3

    def test_single_commit_after_verified_shards_and_immutable_retry(self):
        q.main()
        row = q.read(self.output / "build.json")
        self.assertEqual(row["repository"], q.MLX_V3_REPOSITORY)
        self.assertEqual(row["build"], "mlx_q8")
        self.assertEqual({r["path"] for r in row["files"]}, set(self.pins) | {
            q.INDEX, "config.json", "README.md", q.ORIGIN, q.PRECISION})
        origin = q.read(self.output / q.ORIGIN)
        self.assertEqual(origin["recipe"], q.MLX_V3_RECIPE)
        self.assertEqual(origin["command"], "GLIMMER_Q8_RECIPE=mlx-q8-v3 prepare_glimmer_mlx_q8 <source> <output>")
        self.assertFalse(list(self.output.glob("*.safetensors")))
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        q.main()
        self.api.create_commit.assert_called_once()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.assertFalse(list(self.scratch.iterdir()))

    def test_retained_original_writer_corruption_prevents_commit(self):
        path = self.template / self.parts[self.retained_key]
        path.write_bytes(path.read_bytes()[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "retained BF16"):
            q.main()
        self.api.preupload_lfs_files.assert_called_once()
        self.api.create_commit.assert_not_called()

    def test_existing_destination_shard_mismatch_is_not_overwritten(self):
        q.main()
        row = next(s for s in self.head.siblings if s.rfilename == self.parts[W])
        row.lfs["sha256"] = "b"*64
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        with self.assertRaisesRegex(ValueError, "refusing to overwrite existing shard"):
            q.main()
        self.api.create_commit.assert_called_once()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)

    def test_wrong_shard_bound_and_insufficient_scratch_prevent_upload(self):
        self.space.return_value.free = self.stream_bytes-1
        with self.assertRaisesRegex(ValueError, "Glimmer Q8 needs"):
            q.main()
        self.api.preupload_lfs_files.assert_not_called()
        self.space.return_value.free = self.stream_bytes
        os.environ["GITHUB_RUN_ATTEMPT"] = "2"
        with mock.patch.object(q, "MLX_V3_MAX_SHARD_PAYLOAD", q.MLX_V3_MAX_SHARD_PAYLOAD+1):
            with self.assertRaisesRegex(ValueError, "streamed shard bound"):
                q.main()
        q.subprocess.Popen.assert_not_called()
        self.api.preupload_lfs_files.assert_not_called()
        self.api.create_commit.assert_not_called()

    def test_invalid_final_index_cannot_commit(self):
        index = q.read(self.template / q.INDEX)
        index["weight_map"][W] = self.parts[self.retained_key]
        q.write(self.template / q.INDEX, index)
        with self.assertRaisesRegex(ValueError, "index census"):
            q.main()
        self.assertEqual(self.api.preupload_lfs_files.call_count, 2)
        self.api.create_commit.assert_not_called()
