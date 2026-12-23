#!/usr/bin/env python3
"""Build verified SceneWorks Q8 snapshots of Meta's pinned Glimmer 1.5 BF16 release.

Only the manual real-weights.yml glimmer-q8 profile invokes main. Its JSON request
names the exact inference source_sha, backend (candle, mlx or both) and publish
(boolean). An explicit MLX v3 recipe retains the decoder residual writers.
No user-selected checkpoint, destination, binary or device. Both native
quantizers run on CPU. Pack one candidate at a time and keep only metadata as
Actions evidence. A publication includes its immutable revision in build.json,
ready for release/glimmer-official-manifest.json. This is not a runtime proof.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import glimmer_reference, publish_hf_tiers as publisher, stage_pinned_hub_snapshots as hub
from scripts.ci.model_inference_proofs import prepare_build, repository_identity
from scripts.ci.pinned_hub_source import pinned_file_identity, pinned_manifest
from scripts.release.ensure_model_snapshot import runner_hub_cache
from scripts.release.qwen4_tiers import same_bytes

SCHEMA = ROOT / "crates/contracts/core-llm/src/glimmer"
INDEX = "model.safetensors.index.json"
ORIGIN = "SOURCE_REVISION.json"
PRECISION = "PRECISION.json"
SLOT = "GLIMMER_BF16_DIR"
EXTRA = {
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "USAGE_POLICY.md": "d04f6dc1bba1bdef906c089b0e1b773dbdcc2189165f8ee776ba8f54081056af",
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "processor_config.json": "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8",
    "generation_config.json": "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
}
MLX_GROUP = 32
QUANT = {"candle": {"bits": 8, "storage": "ggml"}, "mlx": {"bits": 8, "group_size": MLX_GROUP}}
MLX_AFFINE_RECIPE = (
    "Each row group of 32 uses FP32 intermediates. Set s=max((max-min)/255,1e-7). "
    "If abs(min)>abs(max), edge=min, else edge=max and negate s. For q=RNE(edge/s), "
    "if q is nonzero set s=edge/q and b=edge, else b=0. Store clamp(RNE((x-b)/s),0,255) "
    "low byte first in U32, four codes per word, then BF16 scales s and biases b. "
    "RNE rounds to nearest with ties to even."
)
RECIPE = {
    "candle": "Candle CPU Q8_0 v4. Pack only the decoder MLP gate and up projections in all 52 layers. "
              "Keep all attention and MLP down projections, the entire vision tower, "
              "untied token embedding and output head in BF16. "
              "Each packed row block of 32 values stores a little-endian FP16 scale "
              "followed by 32 signed bytes. Compute d=max(abs(x))/127 in FP32. Round x*(1/d) "
              "to nearest, ties away from zero. Use inverse zero for d=0.",
    "mlx": "MLX CPU affine Q8 v2. " + MLX_AFFINE_RECIPE,
}
REPOSITORIES = {"candle": "SceneWorks/muse-glimmer-1.5-30b-candle-q8-v4",
                "mlx": "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v2"}
PAYLOAD_BYTES = {"candle": 46_594_820_096, "mlx": 33_564_436_480}
# Candidate producer only. Legacy MLX requests retain the immutable v2 layout.
MLX_V3 = "mlx-q8-v3"
MLX_V3_REPOSITORY = "SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v3"
MLX_V3_RECIPE = ("MLX CPU affine Q8 v3. Retain the original BF16 attention output and MLP down projection "
                 "weights in all 52 decoder layers. Pack every other v2 packed matrix on the same affine grid. "
                 + MLX_AFFINE_RECIPE)
MLX_V3_PAYLOAD_BYTES = 40_852_170_752
MLX_V3_MAX_SHARD_PAYLOAD = 3_692_322_816
# One candidate, no shard-sized scratch copies. The 64 MiB allowance
# covers the 28,244,791 bytes of publisher sidecars, <2 MiB for shard headers,
# index, config, card and records, temporary JSON writes and filesystem padding.
# The Hub stager accounts for its own volume independently.
OUTPUT_BYTES = {backend: size + 64 * 1024**2 for backend, size in PAYLOAD_BYTES.items()}
MLX_V3_OUTPUT_BYTES = MLX_V3_PAYLOAD_BYTES + 64 * 1024**2
MLX_V3_STREAM_BYTES = MLX_V3_MAX_SHARD_PAYLOAD + 64 * 1024**2

# Independent byte-for-byte rebuild check against the authenticated, unpublished
# full Candle v4 pack (run 51274304019/1, artifact 17638524802). This supplements
# the source, index, header, retained-byte and precision checks below.
CANDLE_SHARDS = {
    "model-00001-of-00012.safetensors": (2_689_663_072, "41240c4da286d682b966d4fb1cf333b73f21804e4fb8fabebead22dfa55d1be0"),
    "model-00002-of-00012.safetensors": (4_534_084_168, "84dd744a0ec74dfff34f7b537efba9f380f371bbb12fddad8f69975efa002e97"),
    "model-00003-of-00012.safetensors": (3_905_111_016, "98119e7d628772d42932ff175be13de9e98bc2b4b0c5ef00e25aba4ab7c03b9d"),
    "model-00004-of-00012.safetensors": (3_859_263_344, "8f7454e5f6c003c11e40b7492f35ffccd91249c382e1890b18021e0d1bfb1372"),
    "model-00005-of-00012.safetensors": (3_734_663_048, "ba3bde010c1d20c0cfcd0f0c15f20a21c76cc1d4dbcac83faf3663c42f421c8b"),
    "model-00006-of-00012.safetensors": (3_905_111_088, "d94ccf8d7c0c965dc8b3bffa49e6bab4bb203c1bcd99bf506fcb2b4ba94f70dc"),
    "model-00007-of-00012.safetensors": (3_859_263_368, "05d1fad3317bcee7ff27b6687eb7c382d0f827d41b1eda21bfa553210a724367"),
    "model-00008-of-00012.safetensors": (3_734_663_048, "b7d03c9cf1edad459a6fa99e8bfa2e22937d900e0850c05bd9eb7e0fb542ddd9"),
    "model-00009-of-00012.safetensors": (3_905_111_088, "8717202f8299f87abb4cb845e0408175c04dfed6c18b975922006c15a19940e5"),
    "model-00010-of-00012.safetensors": (3_859_263_368, "9aeab1b6535976cba093e3474a4774f97e022caf239242aa3c531d16a2f4550f"),
    "model-00011-of-00012.safetensors": (3_734_663_048, "42ae9913940377e15a3a730accc05ae7425aa4c13d0c40ce20c17aadd92043de"),
    "model-00012-of-00012.safetensors": (4_874_139_376, "a4883877f24d1f99dec1b0863065f2ff3f6503781167360ee184273e2fb4b439"),
}
STREAM_BYTES = max(size for size, _ in CANDLE_SHARDS.values()) + 64 * 1024**2


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in Glimmer metadata")
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def write(path, value):
    data = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    temporary = path.with_suffix(".partial")
    temporary.write_bytes(data)
    temporary.replace(path)


def plan(env):
    request = json.loads(env["GLIMMER_Q8_REQUEST"], object_pairs_hook=unique)
    if (env.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or env.get("GITHUB_ACTIONS") != "true"
            or env.get("GITHUB_REPOSITORY") != "SceneWorks/inference" or env.get("GLIMMER_PROFILE") != "glimmer-q8"
            or not isinstance(request, dict) or set(request) not in ({"source_sha", "backend", "publish"},
                                                                      {"source_sha", "backend", "publish", "recipe"})
            or request["source_sha"] != env["GITHUB_SHA"] or type(request["publish"]) is not bool
            or request["backend"] not in ("both", *QUANT)
            or ("recipe" in request and (request["backend"] != "mlx" or request["recipe"] != MLX_V3))):
        raise ValueError("expected a manual glimmer-q8 dispatch with exact source_sha, backend, publish and optional MLX v3 recipe")
    source = repository_identity(request["source_sha"])
    model = glimmer_reference.pinned_build(read(ROOT / glimmer_reference.MODEL_FILES))
    model["sha256"].update(EXTRA)
    document = dict(source=source, model=model, **request)
    if request.get("recipe") == MLX_V3:
        document["candidate"] = dict(repository=MLX_V3_REPOSITORY, payload_bytes=MLX_V3_PAYLOAD_BYTES,
                                     max_shard_payload_bytes=MLX_V3_MAX_SHARD_PAYLOAD,
                                     scratch_required_bytes=MLX_V3_STREAM_BYTES if request["publish"] else MLX_V3_OUTPUT_BYTES)
    return document


def mlx_v3(backend, recipe):
    if recipe is None:
        return False
    if backend != "mlx" or recipe != MLX_V3:
        raise ValueError("unsupported Glimmer Q8 recipe")
    return True


def payload_bytes(backend, recipe):
    return MLX_V3_PAYLOAD_BYTES if mlx_v3(backend, recipe) else PAYLOAD_BYTES[backend]


def destination(backend, recipe):
    return MLX_V3_REPOSITORY if mlx_v3(backend, recipe) else REPOSITORIES[backend]


def recipe_text(backend, recipe):
    return MLX_V3_RECIPE if mlx_v3(backend, recipe) else RECIPE[backend]


def pack_environment(env, recipe, stream):
    result = dict(env)
    result.pop("GLIMMER_Q8_RECIPE", None)
    result.pop("GLIMMER_Q8_STREAM", None)
    if recipe is not None:
        result["GLIMMER_Q8_RECIPE"] = recipe
    if stream:
        result["GLIMMER_Q8_STREAM"] = "1"
    return result


def precision(backend, recipe=None):
    """Cross-check both publisher QAD maps independently of the Rust selector."""
    dense, int4, nv = (read(SCHEMA / f"{name}.json") for name in ("bf16", "int4", "nvfp4"))
    v3 = mlx_v3(backend, recipe)
    result = {}
    packed = retained = packed_values = retained_values = 0
    for key, (dtype, shape) in dense.items():
        keep = int4.get(key) == dense[key]
        if keep != (nv.get(key) == dense[key]) or dtype != "BF16":
            raise ValueError(f"inconsistent publisher precision for {key}")
        # Pack the two projections of the normalized MLP input.
        # Preserve attention and both residual outputs without Q8_1 input rounding.
        if backend == "candle" and key not in (
                "model.language_model.layers.{}.mlp.gate_proj.weight",
                "model.language_model.layers.{}.mlp.up_proj.weight"):
            keep = True
        if v3 and key in ("model.language_model.layers.{}.self_attn.o_proj.weight",
                          "model.language_model.layers.{}.mlp.down_proj.weight"):
            keep = True
        count = 1 if "{}" not in key else 50 if ".vision_tower." in key else 52
        for layer in range(count):
            name = key.format(layer)
            if keep:
                retained += 1
                retained_values += math.prod(shape)
                parts = {name: [dtype, shape]}
            else:
                packed += 1
                packed_values += math.prod(shape)
                rows, cols = shape
                if cols % 64 or not name.endswith(".weight"):
                    raise ValueError(f"unaligned Glimmer Q8 matrix {name}")
                if backend == "mlx":
                    stem = name.removesuffix(".weight")
                    parts = {name: ["U32", [rows, cols // 4]],
                             stem + ".scales": ["BF16", [rows, cols // MLX_GROUP]],
                             stem + ".biases": ["BF16", [rows, cols // MLX_GROUP]]}
                else:
                    parts = {name: ["U8", [rows, cols // 32, 34]]}
            result[name] = dict(source=[dtype, shape], retained=keep, stored=parts)
    census = {"candle": (104, 1332, 13_822_328_832, 15_954_297_856),
              "mlx": (718, 718, 29_701_505_024, 75_121_664)}
    expected = (614, 822, 21_372_665_856, 8_403_960_832) if v3 else census[backend]
    if (packed, retained, packed_values, retained_values) != expected:
        raise ValueError("wrong Glimmer Q8 precision census")
    return dict(backend=backend, recipe=recipe_text(backend, recipe), packed=packed, retained=retained,
                packed_values=packed_values, retained_values=retained_values, tensors=result)


def inventory(root, expected, shards, size, *, ready=None, verify=None):
    """Validate every extent, key and index binding before using any byte offset."""
    if ready is None and {p.name for p in root.glob("*.safetensors")} != shards:
        raise ValueError("Glimmer shard census mismatch")
    seen = {}
    remaining = set(shards)
    total = 0
    for shard in sorted(shards) if ready is None else ready:
        if shard not in remaining:
            raise ValueError("duplicate or foreign Glimmer shard")
        remaining.remove(shard)
        path = root / shard
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 2**20 or length % 8:
                raise ValueError("invalid Glimmer header size")
            header = json.loads(f.read(length), object_pairs_hook=unique)
        header.pop("__metadata__", None)
        offset = 0
        for name, row in sorted(header.items(), key=lambda row: row[1]["data_offsets"][0]):
            if name in seen or name not in expected:
                raise ValueError(f"duplicate or misplaced tensor {name}")
            dtype, shape = expected[name]
            end = offset + math.prod(shape) * {"U8": 1, "U32": 4, "BF16": 2}[dtype]
            if row != dict(dtype=dtype, shape=shape, data_offsets=[offset, end]):
                raise ValueError(f"Glimmer header mismatch for {name}")
            seen[name] = dict(file=shard, data_offsets=row["data_offsets"], start=8 + length + offset)
            offset = end
        if offset + 8 + length != path.stat().st_size:
            raise ValueError(f"incomplete or trailing payload in {shard}")
        total += offset
        if verify:
            verify(path, {name: seen[name] for name in header})
    if remaining or seen.keys() != expected.keys() or total != size:
        raise ValueError("incomplete Glimmer tensor census")
    index = read(root / INDEX)
    if (index["metadata"]["total_size"] != total or set(index["weight_map"].values()) != shards
            or index["weight_map"] != {name: row["file"] for name, row in seen.items()}):
        raise ValueError("Glimmer shard or index census mismatch")
    return seen


def source_inventory(snapshot, records, shards, backend, recipe):
    dense = {name: row["source"] for name, row in records.items()}
    source = inventory(snapshot, dense, shards, sum(math.prod(shape)*2 for _, shape in dense.values()))
    if mlx_v3(backend, recipe):
        # Independently derive the largest output shard from the pinned original
        # tensor placements before the pipe allows the first upload.
        sizes = dict.fromkeys(shards, 0)
        for name, row in records.items():
            sizes[source[name]["file"]] += sum(math.prod(shape)*{"U32": 4, "BF16": 2}[dtype]
                                              for dtype, shape in row["stored"].values())
        if max(sizes.values()) != MLX_V3_MAX_SHARD_PAYLOAD:
            raise ValueError("wrong MLX v3 streamed shard bound")
    return source


def verify_data(snapshot, folder, records, shards, backend, *, recipe=None, ready=None, consume=None, source=None):
    stored = {part: form for row in records.values() for part, form in row["stored"].items()}
    if source is None:
        source = source_inventory(snapshot, records, shards, backend, recipe)

    def verify(path, result):
        names = [name for name in records if source[name]["file"] == path.name]
        if result.keys() != {part for name in names for part in records[name]["stored"]}:
            raise ValueError(f"Glimmer shard changed for {path.name}")
        for name in names:
            if records[name]["retained"] and not same_bytes((snapshot, folder), (source[name], result[name])):
                raise ValueError(f"retained BF16 bytes changed for {name}")
        if consume:
            consume(path)

    inventory(folder, stored, shards, payload_bytes(backend, recipe), ready=ready, verify=verify)


def documents(folder, snapshot, backend, document, *, upload=None, binary=None, env=None):
    model = document["model"]
    recipe = document.get("recipe")
    spec = precision(backend, recipe)
    shards = {key for key in model["sha256"] if key.endswith(".safetensors")}
    if upload:
        upload.pack(binary, snapshot, folder, spec["tensors"], shards, env=env)
    wanted = {INDEX} if upload else shards | {INDEX}
    if {p.name for p in folder.iterdir()} != wanted or any(p.is_symlink() for p in folder.iterdir()):
        raise ValueError("unexpected Glimmer Q8 preparer output")
    if not upload:
        verify_data(snapshot, folder, spec["tensors"], shards, backend, recipe=recipe)
    for name, sha in EXTRA.items():
        shutil.copyfile(snapshot / name, folder / name)
        if publisher.file_digests(folder / name)[1] != sha:
            raise ValueError(f"wrong Glimmer {name}")
    write(folder / PRECISION, spec)
    config = read(snapshot / "config.json")
    if "quantization" in config or "quantization_config" in config:
        raise ValueError("expected dense Glimmer source")
    write(folder / "config.json", {**config, "quantization": QUANT[backend]})
    card = f"""---
license: apache-2.0
base_model: {model['repo']}
---
# Muse Glimmer 1.5 30B for SceneWorks ({backend} Q8)

SceneWorks converted the [Meta BF16 release](https://huggingface.co/{model['repo']}/tree/{model['revision']}).
This snapshot requires a compatible {backend} Glimmer Q8 reader. Runtime qualification is separate.

{recipe_text(backend, recipe)} See [PRECISION.json](PRECISION.json) for every modified matrix and retained BF16 tensor,
and [SOURCE_REVISION.json](SOURCE_REVISION.json) for source and producer revisions.

See the [license](LICENSE) and Meta's [usage policy](USAGE_POLICY.md). Verify quality and safety for your application.
"""
    (folder / "README.md").write_bytes(card.encode())
    digests = {p.name: publisher.file_digests(p) for p in sorted(folder.iterdir())}
    if upload:
        digests.update(upload.digests)
    command = f"prepare_glimmer_{backend}_q8 <source> <output>"
    if recipe is not None:
        command = f"GLIMMER_Q8_RECIPE={recipe} {command}"
    record = dict(schema_version=1, source_repo=model["repo"], source_revision=model["revision"],
                  source_config_sha256=model["sha256"]["config.json"], source_index_sha256=model["sha256"][INDEX],
                  source_files=model["sha256"], backend=backend, tier="q8", build=backend+"_q8",
                  producer="SceneWorks/inference", producer_revision=document["source"]["revision"],
                  producer_tree=document["source"]["tree"],
                  cargo_lock_sha256=hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest(),
                  command=command, recipe=recipe_text(backend, recipe),
                  license="Apache-2.0", usage_policy="USAGE_POLICY.md", files=files(digests))
    write(folder / ORIGIN, record)
    digests[ORIGIN] = publisher.file_digests(folder / ORIGIN)
    return digests


def files(digests):
    return [dict(path=key, size=size, sha256=sha) for key, (size, sha, _) in sorted(digests.items())]


def destination_files(repo, head):
    if head.id != repo or head.private is not False or head.gated is not False:
        raise ValueError("expected the public, ungated SceneWorks destination")
    return {row.rfilename: row for row in head.siblings or [] if row.rfilename != ".gitattributes"}


def check_destination(repo, head, digests):
    remote = destination_files(repo, head)
    if remote and (remote.keys() != digests.keys() or
                   any(not publisher.matches(remote[k], *v) for k, v in digests.items())):
        raise ValueError(f"refusing to overwrite existing contents of {repo}")
    return bool(remote)


class ShardPublication:
    """Hold preuploaded LFS operations until the entire sealed candidate is verified."""

    def __init__(self, backend, recipe=None):
        from huggingface_hub import HfApi
        if backend != "candle" and not mlx_v3(backend, recipe):
            raise ValueError("stream publication is reserved for Candle and the MLX v3 candidate")
        self.backend, self.recipe = backend, recipe
        self.fixed_shards = CANDLE_SHARDS if backend == "candle" else None
        self.repo = destination(backend, recipe)
        self.api = HfApi()
        if not self.api.whoami().get("name"):
            raise ValueError("an authenticated publisher is required")
        self.head = publisher.repository_head(self.api, self.repo)
        self.remote = destination_files(self.repo, self.head)
        if self.fixed_shards and self.remote and any(not publisher.matches(self.remote.get(k), size, sha, "")
                                                    for k, (size, sha) in self.fixed_shards.items()):
            raise ValueError("existing destination has foreign Candle shards")
        self.existing = bool(self.remote)
        self.operations = {}
        self.digests = {}
        self.shards = set()

    def stage(self, path):
        from huggingface_hub import CommitOperationAdd
        digest = publisher.file_digests(path)
        if self.fixed_shards is not None and digest[:2] != self.fixed_shards[path.name]:
            raise ValueError(f"Candle rebuild differs for {path.name}")
        if self.existing:
            if not publisher.matches(self.remote.get(path.name), *digest):
                raise ValueError(f"refusing to overwrite existing shard {path.name}")
        else:
            op = CommitOperationAdd(path_in_repo=path.name, path_or_fileobj=str(path))
            self.api.preupload_lfs_files(repo_id=self.repo, repo_type="model", additions=[op], free_memory=True)
            # Hub 1.20.1 releases the path only for an uploaded, nonignored LFS object.
            if op.path_or_fileobj != b"" or (op.upload_info.size, op.upload_info.sha256.hex()) != digest[:2]:
                raise ValueError(f"unconfirmed {self.backend} preupload for {path.name}")
            self.operations[path.name] = op
        self.digests[path.name] = digest
        path.unlink()

    def pack(self, binary, snapshot, folder, records, shards, *, env=None):
        if self.fixed_shards is not None and shards != self.fixed_shards.keys():
            raise ValueError("wrong Candle source shard set")
        self.shards = set(shards)
        source = source_inventory(snapshot, records, shards, self.backend, self.recipe)
        command = [binary, snapshot, folder]
        with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              env=pack_environment(os.environ if env is None else env, self.recipe, True), text=True) as child:
            def ready():
                for line in child.stdout:
                    name = line.removesuffix("\n")
                    if name not in shards or folder.is_symlink() or (folder / name).is_symlink():
                        raise ValueError(f"unexpected {self.backend} packer output")
                    yield name
                    child.stdin.write(name + "\n")
                    child.stdin.flush()
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, command)

            timeout = threading.Timer(7200, child.kill)
            timeout.start()
            try:
                verify_data(snapshot, folder, records, shards, self.backend, recipe=self.recipe,
                            ready=ready(), consume=self.stage, source=source)
            finally:
                timeout.cancel()
                if child.poll() is None:
                    child.kill()


def publish(backend, folder, digests, upload=None, *, recipe=None):
    from huggingface_hub import HfApi
    repo = destination(backend, recipe)
    head = upload.head if upload else publisher.repository_head(HfApi(), repo)
    if check_destination(repo, head, digests):
        # A prior run might have committed successfully but lost its readback.
        revision = head.sha
    else:
        local = {key: folder / key for key in digests}
        if upload and (upload.repo != repo or upload.digests.keys() != upload.shards or upload.operations.keys() != upload.shards):
            raise ValueError(f"missing {backend} preupload")
        receipt = publisher.publish(repo, local, [], "Publish Glimmer 1.5 Q8 from Meta BF16",
                                    digests=digests, head=head, preuploaded=upload.operations if upload else None)
        revision = receipt["revision"]
    # Read anonymously at the immutable commit, including files omitted by a wildcard download.
    _, _, remote = pinned_manifest(repo, revision)
    if set(remote) - {".gitattributes"} != digests.keys():
        raise ValueError("unexpected Glimmer Q8 publication contents")
    for key, (size, sha, blob) in digests.items():
        entry = pinned_file_identity(key, remote[key])
        digest = sha if entry["kind"] == "lfs_sha256" else blob
        if entry["bytes"] != size or entry["digest"] != digest:
            raise ValueError(f"published Glimmer Q8 file mismatch for {key}")
    return dict(build=backend+"_q8", repository=repo, revision=revision, files=files(digests))


# SceneWorks/mlx-rs prebuilt-11d0ff7c81e6, aarch64-apple-darwin, Release,
# deployment target 26.2, accelerate-metal. Check cache hits as well as fresh
# downloads, including the native manifest's full source revision and key.
MLX_FILES = {
    "libmlx.a": "5c6939779e89a668f83bb9719ed8f6b163ed6d0ac5d8bd40d36b46dd1d8204d2",
    "libmlxc.a": "c7ab463efac6b921136286b813e1e1ec1f33e88f67e686add3a3917500f502ce",
    "mlx.metallib": "09336da65b3e8fc60e9d07e9ecec1115df638e42b8b20ce8706d83946539879d",
    "pmetal-mlx-prebuilt.txt": "5a385ac65aef7005f6ce9a034bb60533b40f08004abca137fc410f8f5fca1952",
}


def mlx_environment(env, out):
    """Resolve the native release build before staging the large BF16 snapshot."""
    native = dict(env, PMETAL_MLX_PREBUILT_REPO="SceneWorks/mlx-rs")
    native.pop("PMETAL_MLX_PREBUILT_CACHE", None)
    cell = dict(backend="mlx", cargo_profile="release", deployment_target="26.2")
    result = prepare_build(cell, native)
    if result["prebuilt"] == "source fallback":
        if subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], env=native).returncode:
            raise ValueError("pinned MLX Release archive unavailable and Xcode Metal Toolchain missing")
    else:
        folder = Path(native["PMETAL_MLX_PREBUILT_DIR"])
        if Path(native["PMETAL_METALLIB_PATH"]) != folder / "mlx.metallib":
            raise ValueError("unexpected Glimmer MLX metallib path")
        for name, expected in MLX_FILES.items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"wrong pinned Glimmer MLX Release file: {name}")
        result["sha256"] = MLX_FILES
    write(out / "mlx-native.json", result)
    return native


def main():
    env = os.environ
    doc = plan(env)
    model = doc["model"]
    cache = runner_hub_cache({}).resolve(strict=True)
    if hub.resolve_hub_root(env).resolve() != cache:
        raise ValueError("requires the fleet Hub cache")
    scratch = Path(env["TMPDIR"]).resolve(strict=True)
    dev_host = Path(env["DEV_HOST_ROOT"]).resolve(strict=True)
    if (not scratch.is_relative_to(dev_host) or not Path(env["CARGO_TARGET_DIR"]).resolve().is_relative_to(dev_host)
            or scratch.is_relative_to(cache)):
        raise ValueError("requires dev-host scratch")
    out = Path(env["RUNNER_TEMP"]) / f"glimmer-q8-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}"
    out.mkdir()
    write(out / "request.json", doc)
    recipe = doc.get("recipe")
    candle = ShardPublication("candle") if doc["publish"] and doc["backend"] in ("candle", "both") else None
    mlx = mlx_environment(env, out) if doc["backend"] in ("mlx", "both") else None
    mlx_upload = ShardPublication("mlx", recipe) if doc["publish"] and recipe == MLX_V3 else None
    pin = dict(repository=model["repo"], revision=model["revision"], subfolder="")
    staged = hub.stage({SLOT: pin}, cache, seal_slots={SLOT})[SLOT]
    if (staged["status"] != "hub_content_verified" or any(staged[key] != value for key, value in pin.items())
            or not model["sha256"].keys() <= staged["file_versions"].keys()):
        raise ValueError("incomplete or mismatched Glimmer source")
    snapshot = Path(staged["path"])
    write(out / "staged.json", staged)
    for backend in QUANT if doc["backend"] == "both" else [doc["backend"]]:
        example = f"prepare_glimmer_{backend}_q8"
        cargo = ["cargo", "build", "--locked", "--release", "-p", backend+"-llm", "--example", example]
        build_env = mlx if backend == "mlx" else env
        subprocess.run(cargo, cwd=ROOT, check=True, env=build_env)
        binary = Path(env["CARGO_TARGET_DIR"]) / "release/examples" / example
        digest = publisher.file_digests(binary)[1]
        evidence = out / backend
        evidence.mkdir()
        # Cargo and the Hub may use other volumes. Check this output directory
        # after the build and again for the next candidate after cleanup.
        free = shutil.disk_usage(scratch).free
        upload = candle if backend == "candle" else mlx_upload
        if recipe == MLX_V3:
            required = MLX_V3_STREAM_BYTES if upload else MLX_V3_OUTPUT_BYTES
        else:
            required = STREAM_BYTES if upload else OUTPUT_BYTES[backend]
        if free < required:
            raise ValueError(f"{backend} Glimmer Q8 needs {required} bytes in {scratch}, only {free} free")
        with tempfile.TemporaryDirectory(dir=scratch, prefix="glimmer-q8-") as work:
            folder = Path(work) / "candidate"
            if not upload:
                subprocess.run([binary, snapshot, folder], cwd=ROOT, check=True, timeout=7200,
                               env=pack_environment(build_env, recipe, False))
            digests = documents(folder, snapshot, backend, doc, upload=upload, binary=binary, env=build_env)
            if (dict(hub.snapshot_versions(snapshot, staged["file_versions"])) != staged["file_versions"]
                    or publisher.file_digests(binary)[1] != digest or plan(env) != doc):
                raise ValueError("Glimmer Q8 producer or source changed")
            for name in (ORIGIN, PRECISION, INDEX, "config.json", "README.md"):
                shutil.copyfile(folder / name, evidence / name)
            # MLX embeds slot-local paths. The executable digest belongs to
            # this run. The published receipt binds the stable source and lock.
            write(evidence / "candidate.json", dict(command=cargo, producer_sha256=digest, files=files(digests)))
            if doc["publish"]:
                release = publish(backend, folder, digests, upload, recipe=recipe)
                write(evidence / "build.json", release)
                print(f"Verified {release['repository']}@{release['revision']}", flush=True)


if __name__ == "__main__":
    main()
