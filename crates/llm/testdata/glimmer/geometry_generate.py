#!/usr/bin/env python3
"""Reproduce the tensor-free Muse Glimmer 1.5 metadata and geometry fixtures.

Supply a directory containing the publisher config/index/tokenizer files, a
merged JSON dictionary of safetensors header entries per revision (headers.json),
and the two pinned reference source files (vllm.py, processor.py). Header entries
can be obtained by reading bytes 0..7 and 8..(7 + header_length) of each safetensors
shard named in its index. No tensor data, PyTorch, CUDA or network is needed by
this script. Calls into the reference are restricted to its pure geometry methods.

    python geometry_generate.py /path/to/reference [--check]

Requires CPython 3.14.7, NumPy 2.4.3 and Pillow 12.3.0 (the original generation
versions). The fixtures use the publisher image resampling setting (PIL Lanczos).
SGLang's GPU image processor substitutes bicubic; its CPU video path uses Lanczos.
"""

import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import PIL
from PIL import Image


TIERS = {
    "bf16": ("bf16", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"),
    "int4": ("INT4", "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"),
    "nvfp4": ("NVFP4", "10be8b0abc62ea899ac715f7d9ad29517b203604"),
}
VLLM = {
    "repo": "vllm-project/vllm",
    "revision": "db427dc2d09f1f655bbf4bd5ef5b84e1c4cdd6d9",
    "files": {
        "vllm/model_executor/models/muse_glimmer.py": "c34c2ba0b44c83d5ae13054b2b475a511894e5cf10a4ad6e85924fcec402fa38",
        "tests/models/multimodal/generation/test_muse_vision_encoders.py": "4bd96b7752fcb73be561c1e73fec55e7a0b5fa977ada2bfc549d5b296fc7799d",
    },
}
SGLANG = {
    "repo": "sgl-project/sglang",
    "revision": "fe4a794aaf700b3800eaa78a699262dc09740e81",
    "files": {
        "python/sglang/srt/configs/muse_glimmer_processing.py": "c88be871217c53da5b8b11e53ea38e261280af9af95bddcc45a7cc69a545c179",
    },
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def compact(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def extract_functions(path, expected_sha, names):
    source = path.read_bytes()
    assert sha(source) == expected_sha, path
    tree = ast.parse(source)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in functions) == sorted(names)
    for node in functions:
        # Pure NumPy reference methods have no need for decorators or model imports.
        node.decorator_list = []
    namespace = {"np": np, "math": math, "itertools": itertools}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def publisher_metadata(root):
    result = {}
    for tier, (directory, revision) in TIERS.items():
        path = root / directory
        headers = read_json(path / "headers.json")
        index = read_json(path / "model.safetensors.index.json")["weight_map"]
        assert set(headers) == set(index)
        dtype_counts = {}
        lines = []
        for name, entry in sorted(headers.items()):
            dtype, shape = entry["dtype"], entry["shape"]
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
            lines.append(f"{name}\t{dtype}\t{compact(shape)}\n")
        files = ["headers.json", "model.safetensors.index.json", "config.json", "processor_config.json", "generation_config.json"]
        files += {"int4": ["packed_quant_config.json", "qat_quantization_spec.json"], "nvfp4": ["hf_quant_config.json", "qat_quantization_spec.json"]}.get(tier, [])
        result[tier] = {
            "repo": "meta-models/Muse-Glimmer-1.5-30B" + ("" if tier == "bf16" else "-" + directory),
            "revision": revision,
            "sha256": {name: sha((path / name).read_bytes()) for name in files},
            "tensor_count": len(lines),
            "dtype_counts": dtype_counts,
            # UTF-8 lines sorted by tensor name, with no offsets or shard order.
            "name_dtype_shape_sha256": sha("".join(lines).encode()),
            "config": read_json(path / "config.json"),
            "processor": read_json(path / "processor_config.json"),
            "generation": read_json(path / "generation_config.json"),
        }
    return result


def pixels(height, width, seed):
    y, x, c = np.indices((height, width, 3), dtype=np.uint32)
    return ((17 * y + 13 * x + 31 * c + 53 * seed + (y // 3 % 2) * 103 + (x // 7 % 2) * 67) % 256).astype(np.uint8)


def patches(frames, output_height, output_width):
    # Publisher config requires RGB, Lanczos, scale 1/255 and mean/std 0.5.
    # Pixel codes remain uint8 until the independently generated normalization
    # lookup in the manifest. Transpose follows the pinned reference patchify.
    resized = np.stack([
        np.asarray(Image.fromarray(frame, mode="RGB").resize((output_width, output_height), Image.Resampling.LANCZOS))
        for frame in frames
    ]).transpose(0, 3, 1, 2)
    height, width = output_height // 14, output_width // 14
    if len(resized) % 2:
        resized = np.concatenate([resized, resized[-1:]], axis=0)
    return resized.reshape(-1, 2, 3, height, 14, width, 14).transpose(0, 3, 5, 1, 2, 4, 6).copy().tobytes()


def media_fixture(height, width, seeds, video, smart_resize, output):
    frames = [pixels(height, width, seed) for seed in seeds]
    out_h, out_w = smart_resize(height, width, 56 if video else 28, 256 if video else 4096)
    grid = [out_h // 14, out_w // 14]
    patch_input = frames if video else frames * 2
    data = patches(patch_input, out_h, out_w)
    output_name = "geometry_video_patches.bin" if video else "geometry_image_patches.bin"
    output[output_name] = data
    return {
        "input_hw": [height, width],
        "source_seeds": seeds,
        "source_rgb_sha256": [sha(frame.tobytes()) for frame in frames],
        "grid_hw": grid,
        "tokens_per_group": math.prod(grid) // (16 if video else 4),
        "patches_per_group": math.prod(grid),
        "patch_bytes": output_name,
        "patch_sha256": sha(data),
    }


def generate(root):
    vllm = extract_functions(root / "vllm.py", next(iter(VLLM["files"].values())), {"_smart_resize", "_get_sparse_permutation", "_get_pos_emb_layout"})
    sglang = extract_functions(root / "processor.py", next(iter(SGLANG["files"].values())), {"get_aspect_ratio_preserving_size"})
    smart_resize = vllm["_smart_resize"]
    smart_resize_sglang = sglang["get_aspect_ratio_preserving_size"]
    geometry = {"publisher": publisher_metadata(root), "vllm": VLLM, "sglang": SGLANG}
    geometry["generator_versions"] = {"python": ".".join(map(str, sys.version_info[:3])), "numpy": np.__version__, "pillow": PIL.__version__}
    geometry["tolerances"] = {"position_atol": 5e-5, "position_rtol": 0, "learned_batching_atol": 1e-4, "learned_batching_rtol": 1e-4, "normalized_image_atol": 2e-7, "normalized_video_atol": 0}
    geometry["settings"] = {
        "vision_position_table_hw": [32, 32], "window_hw": [32, 32], "use_ij_pos_encoding": True, "align_corners": False, "padding_mode": "zeros",
        "image_resize": "PIL.Image.Resampling.LANCZOS", "video_resize": "PIL.Image.Resampling.LANCZOS (CPU)", "color": "RGB8", "normalization": "(float32(pixel) / 255 - 0.5) / 0.5", "video_rounding": "bfloat16, round-to-nearest-even",
        "patch_layout": "group, grid_y, grid_x, temporal, channel, patch_y, patch_x", "patch_size": 14, "temporal_patch_size": 2,
        "image_max_tokens": 4096, "video_max_tokens_per_pair": 256, "image_spatial_merge": 2, "video_spatial_merge": 4, "video_sampling_fps": 2, "max_sampled_frames": 600,
    }
    # Exercise exact token cap, non-square tie cases, boundary grids, and
    # aspect-preserving downscaling in each modality with the same inputs.
    geometry["resize_cases"] = []
    for h, w in [(1, 1), (24, 32), (57, 58), (45, 60), (39, 71), (61, 93), (448, 448), (475, 927), (1792, 1792), (2160, 3840), (3840, 2160)]:
        for video in [False, True]:
            tile, cap = (56, 256) if video else (28, 4096)
            out_h, out_w = smart_resize(h, w, tile, cap)
            assert (out_h, out_w) == smart_resize_sglang(h, w, tile, cap)
            geometry["resize_cases"].append({"input_hw": [h, w], "video": video, "grid_hw": [out_h // 14, out_w // 14], "tokens": out_h * out_w // tile**2})

    output = {}
    position_bytes = bytearray()
    geometry["position_cases"] = []
    ref = SimpleNamespace(use_ij_pos_encoding=True, pos_emb_height=32, pos_emb_width=32)
    for h, w in [(6, 10), (32, 32), (34, 66)]:
        permutation, lengths = vllm["_get_sparse_permutation"](ref, h, w)
        indices, weights = vllm["_get_pos_emb_layout"](ref, h, w)
        offset = len(position_bytes)
        # One row per patch with four little-endian u16 indices followed by
        # four little-endian f32 bilinear weights. Tests compare all rows.
        rows = np.empty(h * w, dtype=[("indices", "<u2", (4,)), ("weights", "<f4", (4,))])
        rows["indices"], rows["weights"] = indices.T, weights.T
        position_bytes.extend(rows.tobytes())
        geometry["position_cases"].append({"grid_hw": [h, w], "position_byte_offset": offset, "window_lengths": lengths, "window_order_sha256_le_u32": sha(permutation.astype("<u4").tobytes())})
    output["geometry_positions.bin"] = bytes(position_bytes)
    geometry["position_bytes_sha256"] = sha(position_bytes)

    geometry["image"] = media_fixture(39, 71, [0], False, smart_resize, output)
    video = media_fixture(61, 93, [1, 2, 3], True, smart_resize, output)
    # Round the original normalized float32 values into fp32 and bf16 exactly.
    # For each raw patch byte, the tests use this lookup to compare every feature.
    normalized = (np.arange(256, dtype=np.float32) / np.float32(255) - np.float32(0.5)) / np.float32(0.5)
    bits = normalized.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    geometry["normalized_f32_bits"] = bits.tolist()
    geometry["normalized_video_bf16_as_f32_bits"] = rounded.tolist()

    timestamps = [0.25, 0.92, 2.75]
    group_timestamps = timestamps[::2]
    time_texts = [f"Time: {time:.1f}s" for time in group_timestamps]
    video.update({"timestamps_seconds": timestamps, "groups_frame_indices": [[0, 1], [2, 2]], "group_timestamps_seconds": group_timestamps, "group_timestamp_text": time_texts, "test_timestamp_token_ids": [11, 12]})
    geometry["video"] = video

    tokenizer_path = root / "bf16" / "tokenizer.json"
    special = {x["content"]: x["id"] for x in read_json(tokenizer_path)["added_tokens"]}
    geometry["publisher"]["bf16"]["sha256"]["tokenizer.json"] = sha(tokenizer_path.read_bytes())
    image_id, video_id = special["<|patch|>"], special["<|video|>"]
    prompt = [41, special["<|image_start|>"], *([image_id] * geometry["image"]["tokens_per_group"]), special["<|image_end|>"], 42, special["<|vid_start|>"]]
    ranges = [[2, 2 + geometry["image"]["tokens_per_group"]]]
    for group, token in enumerate(video["test_timestamp_token_ids"]):
        prompt.append(token)
        ranges.append([len(prompt), len(prompt) + video["tokens_per_group"]])
        prompt.extend([video_id] * video["tokens_per_group"])
        prompt.append(special["<|vid_end|>" if group == 1 else "<|vid_frame_separator|>"])
    prompt.append(43)
    geometry["prompt"] = {"input_ids": [41, image_id, 42, video_id, 43], "expanded_ids": prompt, "media_token_ranges": ranges}

    geometry["sample_cases"] = []
    for total, fps in [(1, 24.0), (8, 30.0), (73, 12.0), (1000, 1.0), (17, 1.5)]:
        # Mirrors the pinned vLLM/SGLang _sample_video_indices pure linspace
        # algorithm, expressed as rational arithmetic to avoid torch models.
        n = min(max(2, int(total * 2 / fps)), 600, total)
        n = max(2, n // 2 * 2)
        indices = [i * (total - 1) // (n - 1) for i in range(n)]
        geometry["sample_cases"].append({"total_frames": total, "fps": fps, "indices": indices, "timestamps_seconds": [i / fps for i in indices]})

    output["geometry.json"] = (json.dumps(geometry, indent=2, sort_keys=True) + "\n").encode()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in generate(args.reference).items():
        path = Path(__file__).parent / name
        if args.check:
            assert path.read_bytes() == data, name
        else:
            path.write_bytes(data)
        print(f"{name}: {len(data)} bytes sha256={sha(data)}")


if __name__ == "__main__":
    main()
