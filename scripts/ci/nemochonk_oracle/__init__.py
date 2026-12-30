"""SW-7713 manual-only, independent portable publisher math for Windows CUDA."""

import hashlib
import json
import os
from pathlib import Path
from uuid import UUID

from scripts.ci import nemochonk_reference as publisher

from .weights import Checkpoint, preflight

HERE = Path(__file__).resolve().parent
GIB = 1 << 30


def prompts():
    """Frozen Mistral Common render, including RGB planes after upstream resize."""
    data = json.loads((HERE / "inputs.json").read_bytes())
    chat = json.loads((publisher.DATA / "chat_goldens.json").read_bytes())
    expected = {row["name"]: row["tokens"] for row in chat["cases"]}
    names = json.loads((publisher.DATA / "rules.json").read_bytes())["publisher_cases"]
    cases = data["cases"]
    if (
        data["chat_sha256"] != publisher.digest(publisher.DATA / "chat_goldens.json")
        or data["tekken_sha256"] != chat["tekken_sha256"]
        or [case["name"] for case in cases] != names
        or names[-4:] != [f"prefix_{n}" for n in range(2047, 2051)]
    ):
        raise ValueError("Stale publisher inputs")
    for case in cases:
        name = case["name"]
        ids = case["ids"]
        if name.startswith("prefix_"):
            length = int(name.split("_")[1])
            if len(ids) != length or ids != cases[-1]["ids"][:length]:
                raise ValueError("Bad frozen prefix")
        elif ids != expected[name]:
            raise ValueError("Prompt differs from the publisher tokenizer")
        if any(
            type(i) is not int or not 0 <= i < publisher.WIDTHS["logits"] for i in ids
        ):
            raise ValueError("Invalid frozen token")
    return cases


def provenance():
    source = json.loads((HERE / "sources.json").read_bytes())
    publisher_metadata = json.loads((publisher.DATA / "publisher.json").read_bytes())
    if source["revision"] != publisher_metadata["revision"] or any(
        digest != publisher_metadata["vllm"].get(path, digest)
        for path, digest in source["files"].items()
    ):
        raise ValueError("Oracle sources differ from publisher pins")
    files = {
        path.name: publisher.digest(path)
        for path in HERE.iterdir()
        if path.suffix in {".py", ".json"}
    }
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    paths = [
        Path(__file__),
        Path(publisher.__file__),
        publisher.MANIFEST,
        publisher.DATA / "chat_goldens.json",
        publisher.DATA / "rules.json",
        publisher.DATA / "math_goldens.json",
    ]
    return {
        "implementation": "portable-pytorch",
        "oracle_files": files,
        "oracle_sha256": hashlib.sha256(payload).hexdigest(),
        "sha256": {p.name: publisher.digest(p) for p in paths},
        "checkpoint": json.loads(publisher.MANIFEST.read_bytes()),
        "publisher": publisher_metadata,
    }


def select_device(torch, device_uuid):
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise RuntimeError("Expected a single visible guarded CUDA device")
    info = torch.cuda.get_device_properties(0)
    actual = "GPU-" + str(UUID(bytes=bytes(info.uuid.bytes)))
    if (
        device_uuid != actual
        or (info.major, info.minor) != (12, 0)
        or info.total_memory < 94 * GIB
        or torch.version.cuda != "13.0"
        or str(torch.__version__) != "2.11.0+cu130"
    ):
        raise RuntimeError("CUDA device or runtime differs from the registered worker")
    torch.cuda.set_per_process_memory_fraction(16 * GIB / info.total_memory, 0)
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    return {
        "device_uuid": actual,
        "capability": [info.major, info.minor],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": info.name,
        "tf32": False,
        "device_bytes": info.total_memory,
    }


def write_case(stream, case, rows, index):
    from array import array

    if set(rows) != set(publisher.WIDTHS):
        raise ValueError("Missing reference rows")
    values = {}
    for key in publisher.WIDTHS:
        tensor = rows[key][index]
        if tensor.device.type != "cuda" or tensor.device.index != 0:
            raise ValueError(f"Unexpected execution device for {key}")
        values[key] = tensor.float().cpu().reshape(-1).tolist()
    logits = values["logits"]
    token = logits.index(max(logits))
    publisher.validate_rows(case["name"], values, token, case["ids"])
    offsets = {}
    for name, vector in values.items():
        offsets[name] = {"offset_bytes": stream.tell(), "elements": len(vector)}
        stream.write(array("f", vector).tobytes())
    return {
        "name": case["name"],
        "ids": case["ids"],
        "greedy_id": token,
        "rows": offsets,
    }


def profile_batching(w, config, cases, packed, torch, device):
    """Measure the publisher's own shape sensitivity. Never alter the release rows."""
    from .decoder import prefill
    from .vision import embeddings

    controls = {}
    for i, case in enumerate(cases[:6]):
        tokens = len(case["ids"])
        prompt = embeddings(w, [case])
        rows = prefill(w, config, prompt, [tokens], torch.tensor([tokens - 1], device=device))
        observed = {}
        for name, tensor in rows.items():
            actual = tensor[0].double()
            expected = packed[name][i].double()
            if not torch.isfinite(actual).all():
                raise ValueError(f"nonfinite singleton {name}")
            if name in ("experts", "indices"):
                observed[name] = {"same_order": torch.equal(actual, expected),
                                  "same_members": torch.equal(actual.sort().values, expected.sort().values)}
            else:
                diff = actual - expected
                observed[name] = {
                    "relative_l2": float(diff.norm() / expected.norm().clamp_min(1e-30)),
                    "cosine": float(torch.nn.functional.cosine_similarity(actual, expected, dim=0)),
                    "max_abs": float(diff.abs().max()),
                }
        observed["same_greedy"] = bool(rows["logits"][0].argmax() == packed["logits"][i].argmax())
        controls[case["name"]] = observed
        print("NEMOCHONK_BATCH_CONTROL", case["name"], json.dumps(observed, allow_nan=False), flush=True)
    return controls


def capture(snapshot, output_dir, device_uuid):
    """Called by the supervised Windows child of model-inference-proofs only."""
    if (
        os.name != "nt"
        or os.environ.get("GITHUB_ACTIONS") != "true"
        or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or os.environ.get("CUDA_VISIBLE_DEVICES") != device_uuid
    ):
        raise RuntimeError("The manual Windows GPU1 dispatcher is required")
    import torch

    from .decoder import prefill
    from .vision import embeddings

    evidence = provenance()
    evidence.update(select_device(torch, device_uuid))
    snapshot = Path(snapshot).resolve(strict=True)
    locations = preflight(snapshot)
    config = json.loads((snapshot / "params.json").read_bytes())
    cases = prompts()
    # Pack only independent requests. Each prefix endpoint uses its own causal
    # state, selected indices and next-token distribution in the 2,050-row pass.
    requests = cases[:-4] + cases[-1:]
    lengths = [len(row["ids"]) for row in requests]
    start = sum(lengths[:-1])
    endpoints = [sum(lengths[: i + 1]) - 1 for i in range(len(lengths) - 1)]
    endpoints.extend(start + len(row["ids"]) - 1 for row in cases[-4:])
    device = torch.device("cuda", 0)
    with torch.inference_mode(), Checkpoint(locations, torch, device) as weights:
        x = embeddings(weights, requests)
        rows = prefill(
            weights, config, x, lengths, torch.tensor(endpoints, device=device)
        )
        evidence["single_request_control"] = profile_batching(weights, config, cases, rows, torch, device)
        torch.cuda.synchronize(device)
        evidence.update(
            bytes_read=weights.read_bytes,
            tensors_read=len(weights.loaded),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    output = Path(output_dir)
    output.mkdir(exist_ok=True, parents=True)
    binary = output / "rows.f32le"
    with binary.open("xb") as stream:
        evidence["cases"] = [
            write_case(stream, row, rows, i) for i, row in enumerate(cases)
        ]
    evidence["rows_sha256"] = publisher.digest(binary)
    if evidence["rows_sha256"] != "fe8c0f679d1a045ca2eecc72f8e3949377a1ac3d645e0f977930575ed73d9416":
        raise ValueError("packed publisher control does not reproduce the released baseline")
    with (output / "reference.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
