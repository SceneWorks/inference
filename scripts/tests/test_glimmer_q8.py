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
        self.assertEqual(job["runs-on"], ["self-hosted", "macOS", "ARM64", "rw-llm"])
        self.assertEqual(job["env"]["GLIMMER_Q8_REQUEST"], "${{ inputs.glimmer_q8_request }}")
        self.assertEqual(job["steps"][-1]["with"]["path"],
                         "${{ runner.temp }}/glimmer-q8-${{ github.run_id }}-${{ github.run_attempt }}")
        with mock.patch.object(q, "repository_identity", return_value={"revision": SHA, "tree": SHA}) as identity:
            def plan(**changes):
                return q.plan(dict(ENV, GLIMMER_Q8_REQUEST=json.dumps(REQUEST | changes)))
            self.assertEqual(plan(backend="mlx", publish=True)["backend"], "mlx")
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
            doc = dict(backend="mlx", model=dict(repo="publisher/base", revision=SHA))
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
