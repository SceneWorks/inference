"""Immutable Glimmer release inventory and clean consumer. No device work in preparation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from scripts.ci import glimmer_model_snapshot as snapshots
from scripts.ci import glimmer_quant_reference_formats as formats, glimmer_reference
from scripts.release.glimmer_q8 import read

PROBE = "scripts/release/glimmer_runtime_consumer/main.rs"
OFFICIAL = "release/glimmer-official-manifest.json"
SUPPLEMENT = snapshots.SUPPLEMENT
DRAFTS = "release/glimmer-draft-manifest.json"
EVIDENCE = "release/glimmer-evidence.json"
PEFT = "crates/llm/testdata/glimmer/peft"
CASES = "crates/llm/testdata/glimmer/training"
ORIGINS = snapshots.ORIGINS
BUILDS = ORIGINS | {"mlx_q8", "candle_q8"}
PROVIDERS = {"mlx": "mlx-llama", "candle": "candle-llama"}
ROUTES = {"mlx": "mlx", "candle": "candle-cuda"}
# The builds and modes that the consumer proof of a tag loads. INT4 runs with its adapter. On MLX no adapter result
# is recorded for the default INT4 mode, so main.rs selects this one explicitly.
CONSUMERS = {"mlx": dict(q8=("mlx_q8", "native-bf16kv"), int4=("int4", "w4a8-bf16kv")),
             "candle": dict(q8=("candle_q8", "w8a16-bf16kv"), int4=("int4", "w4a8-q4kv"))}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def positive(value):
    return type(value) is int and value > 0


def files_by_name(rows):
    require(isinstance(rows, list) and rows, "empty Glimmer file inventory")
    files = {}
    for row in rows:
        name = row["path"]
        require(set(row) == {"path", "size", "sha256"} and positive(row["size"])
                and re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
                and re.fullmatch(r"[A-Za-z0-9._-]+", name) and name not in (".", "..")
                and name not in files, "invalid or duplicate Glimmer file")
        files[name] = row
    return files


def inventory(root: Path):
    doc = read(root / EVIDENCE)
    # These four are optional. The runtime admission never reads them.
    require(set(doc) - {"step_proofs", "attention_proofs", "older_mac_proofs", "layer_proofs"} == {"schema_version", "license", "base_manifest_sha256", "draft_manifest_sha256",
                         "supplemental_manifest_sha256", "hub_attributes", "publisher_docs", "adapters", "qualifications", "training_qualifications"}
            and type(doc["schema_version"]) is int and doc["schema_version"] == 1
            and doc["license"] == "Apache-2.0" and isinstance(doc["qualifications"], list)
            and isinstance(doc["training_qualifications"], list)
            and doc["base_manifest_sha256"] == file_sha(root / OFFICIAL)
            and doc["draft_manifest_sha256"] == file_sha(root / DRAFTS)
            and doc["supplemental_manifest_sha256"] == file_sha(root / SUPPLEMENT) == snapshots.SUPPLEMENT_SHA256,
            "unsealed Glimmer companion inventory")
    manifest, drafts = read(root / OFFICIAL), read(root / DRAFTS)
    builds = {b["build"]: b for b in manifest["builds"]}
    assistants = {a["tier"]: a for a in drafts["drafts"]}
    require(manifest["schema_version"] == drafts["schema_version"] == 1
            and len(manifest["builds"]) == len(BUILDS) and builds.keys() == BUILDS
            and len(drafts["drafts"]) == len(ORIGINS)
            and assistants.keys() == doc["publisher_docs"].keys() == doc["adapters"].keys() == ORIGINS,
            "missing, foreign or duplicate Glimmer builds")
    # The tagged base must be the one sealed by the shared native inventory.
    supplement = read(root / SUPPLEMENT)
    require(supplement["base_manifest_sha256"] == doc["base_manifest_sha256"]
            and doc["hub_attributes"]["path"] == ".gitattributes", "wrong Glimmer publisher inventory")
    sidecars = files_by_name(supplement["publisher_sidecars"])
    sealed = {name: (root / name).read_bytes() for name in (DRAFTS, SUPPLEMENT, EVIDENCE, PROBE)}
    from scripts.ci import glimmer_training_contract as training
    for name in ("supervised_job.json", "grpo_job.json"):
        sealed[f"{CASES}/{name}"] = training.read_input(f"training/{name}", root)
    for tier, draft in assistants.items():
        expected = builds[tier]["repository"] + "-assistant"
        licenses = files_by_name(draft["license_and_usage_files"])
        files_by_name(draft["files"] + draft["license_and_usage_files"])
        require(draft["repository"] == expected and re.fullmatch("[a-f0-9]{40}", draft["revision"])
                and draft["license"] == "apache-2.0"
                and licenses == {name: sidecars[name] for name in ("LICENSE", "USAGE_POLICY.md")},
                "wrong assistant license or immutable source")
        adapter = doc["adapters"][tier]
        inputs = []
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            path = f"{PEFT}/{tier}/{name}"
            data = sealed[path] = (root / path).read_bytes()
            inputs.append(dict(path=path, size=len(data), sha256=hashlib.sha256(data).hexdigest()))
        pair = "".join(f"{Path(item['path']).name}={item['sha256']}\n" for item in inputs)
        digest = "sha256:" + hashlib.sha256(pair.encode()).hexdigest()
        require(adapter == {"digest": digest, "files": inputs}
                and digest == builds[tier]["reference_adapter_digest"],
                "unsealed or mismatched Glimmer PEFT reference")
    for key, build in builds.items():
        model = snapshots.staged_model(key)
        require((model["repo"], model["revision"]) == (build["repository"], build["revision"]),
                "wrong native Glimmer source")
        rows = [dict(path=name, sha256=digest, size=model["file_sizes"][name])
                for name, digest in model["sha256"].items()]
        rows += [doc["hub_attributes"], *doc["publisher_docs"].get(key, [])]
        files_by_name(rows)
        origin = builds[key if key in ORIGINS else "bf16"]
        builds[key] = {**build, "files": rows, "subfolder": "", "license": doc["license"],
                       "total_bytes": sum(row["size"] for row in rows),
                       "source": {k: origin[k] for k in ("repository", "revision")}}
    return doc, builds, assistants, sealed


def consumer_rows(doc, rows, trainers, backend, *, preflight=False):
    """The recorded row of each consumer case. A tag without one of them, or without the trainer, could never pass."""
    from scripts.ci.glimmer_adapted_q8 import NATIVE_FIDELITY
    route, found, missing = ROUTES[backend], {}, []
    for tier, (key, mode) in CONSUMERS[backend].items():
        row = rows.get((route, key, mode, None, doc["adapters"][key]["digest"] if tier == "int4" else None))
        if not row or row.get("fidelity_status", NATIVE_FIDELITY) != NATIVE_FIDELITY:
            found[tier] = None
            missing.append(f"{key} {mode}" + (" adapter" if tier == "int4" else ""))
        else:
            found[tier] = row
    if route not in trainers:
        missing.append("trainer")
    require(preflight or not missing, f"unqualified Glimmer consumer on {route}, not recorded: " + ", ".join(missing))
    return found


def prepare(root: Path, backend: str, *, preflight: bool):
    from scripts.release.glimmer_qualification import validate
    doc, builds, assistants, sealed = inventory(root)
    qualified, trainers, _ = validate(doc, assistants)
    evidence = consumer_rows(doc, qualified, trainers, backend, preflight=preflight)
    snapshots = {tier: dict(builds[key], backend=backend, mode=mode, provider=PROVIDERS[backend],
                            adapter=doc["adapters"][key] if tier == "int4" else None,
                            qualification=None if preflight else evidence[tier])
                 for tier, (key, mode) in CONSUMERS[backend].items()}
    return snapshots, sealed


def check_seals(root, plan):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    require(commit == plan["runtime"]["commit"] and file_sha(root / OFFICIAL) == plan["official_manifest_sha256"]
            and all(file_sha(root / name) == digest for name, digest in plan["sealed_files"].items()),
            "tagged Glimmer proof inputs changed after preparation")


def invocation(root, binary, snapshot, build, output):
    key = build["build"]
    require(build["qualification"], "metadata-only Glimmer input cannot run")
    if key.endswith("_q8"):
        manifest = read(root / OFFICIAL)
        selected = formats.pinned_model(key, manifest)
        producer = formats.verify_q8_documents(
            key, read(snapshot / "PRECISION.json"), read(snapshot / "SOURCE_REVISION.json"),
            read(snapshot / "config.json"), glimmer_reference.pinned_build(manifest), selected)
        formats.verify_q8_producer(producer, "HEAD", selected)
        adapter = digest = "-"
    else:
        require(key == "int4", "unexpected Glimmer consumer tier")
        adapter = str(root / PEFT / key)
        digest = build["adapter"]["digest"]
    return [str(binary), str(snapshot), key, adapter, digest, str(root / CASES), str(output)]


def verify_model_receipt(model, build, hardware):
    from scripts.ci import glimmer_training_contract as training
    rows = files_by_name(build["files"])
    expected = dict(base=training.contract()["base"], supervised="invalid_steps", grpo="invalid_steps")
    require(json.dumps(model.get("training"), sort_keys=True) == json.dumps(expected, sort_keys=True),
            "missing release trainer eligibility and refusal proof")
    require(model["passed"] is True and positive(model["pid"])
            and model["provider"] == build["provider"] and model["backend"] == build["backend"]
            and model["source"] == build["source"] and model["mode"] == build["mode"]
            and model["family"] == "muse_glimmer" and model["build"] == build["build"]
            and model["tokenizer_sha256"] == rows["tokenizer.json"]["sha256"]
            and model["template_sha256"] == rows["chat_template.jinja"]["sha256"]
            and model["settings"] == dict(reasoning_effort="low", sampling="greedy",
                                         speculative="off", max_new_tokens=2048, prefix_cache_bytes=1 << 30),
            "wrong loaded Glimmer model, provider or controls")
    mlx = build["backend"] == "mlx"
    storage = (("mlx_q8" if mlx else "ggml") if build["build"].endswith("_q8") else
               ("glimmer-int4-w4a8" if mlx else "glimmer_int4"))
    load = model["load"]
    projection = load.get("projection")
    require(isinstance(projection, dict), "missing decoder projection census")
    require(load["repository"] == build["repository"] and load["revision"] == build["revision"]
            and load["config_sha256"] == rows["config.json"]["sha256"]
            and load["fallbacks"] == [] and (load["cuda_graphs"] is None if mlx else load["cuda_graphs"] is False)
            and projection["kind"] == storage and positive(projection["count"])
            and positive(projection["params"]) and positive(projection["resident_bytes"]),
            "unverified source, load fallback or mismatched native projection format")
    if build["build"] == "candle_q8":
        retained = load.get("retained")
        require(not mlx and model["mode"] == "w8a16-bf16kv"
                and projection == dict(kind="ggml", count=104, params=13_822_328_832, resident_bytes=14_686_224_384)
                and retained == dict(kind="dense", count=313, params=12_686_229_504, resident_bytes=25_372_459_008)
                and all(positive(retained[key]) for key in ("count", "params", "resident_bytes")),
                "wrong Candle W8A16 decoder projection census")
    elif build["build"] == "mlx_q8":
        retained = load.get("retained")
        require(mlx and model["mode"] == "native-bf16kv"
                and projection == dict(kind="mlx_q8", count=313, params=18_179_719_168, resident_bytes=20_452_184_064)
                and retained == dict(kind="dense", count=104, params=8_328_839_168, resident_bytes=16_657_678_336)
                and all(positive(retained[key]) for key in ("count", "params", "resident_bytes")),
                "wrong MLX Q8 decoder projection census")
    else:
        require("retained" not in load and projection["count"] >= 52 * 8 + 1,
                "incomplete or substituted Glimmer projection census")
    adapter, expected = model["adapter"], build["adapter"]
    if expected:
        require(adapter and adapter["adapter_digest"] == expected["digest"]
                and adapter["config_sha256"] == expected["files"][0]["sha256"]
                and adapter["weights_sha256"] == expected["files"][1]["sha256"]
                and adapter["base_config_sha256"] == rows["config.json"]["sha256"]
                and adapter["base_model_name_or_path"] == build["repository"]
                and positive(adapter["mapped_projection_count"]), "wrong or absent loaded adapter")
    else:
        require(adapter is None, "unexpected adapter on Glimmer Q8")
    first, second = model["call"], model["continuation"]
    for turn in (first, second):
        require(turn["tool_completion"] == "complete" and turn["finish"] == "stop"
                and all(positive(turn[k]) for k in ("prompt_tokens", "generated_tokens", "assistant_messages",
                                                   "image_tokens", "video_tokens"))
                and turn["generated_tokens"] <= 2048 and turn["prompt_tokens"] <= 8192 - 2048
                and turn["image_tokens"] + turn["video_tokens"] < turn["prompt_tokens"],
                "incomplete multimodal tool turn")
        decode = turn["decode"]
        hits = decode["prefix_hit_tokens"]
        require(decode["path"] in ("step_model", "reference") and decode["proposer"] == "none"
                and decode["sampler"] == "device" and decode["kv_cache"] in ("growing", "static")
                and decode["attention"] in ("gqa", "decode_attention")
                and decode["fallbacks"] == [] and decode["cuda_graphs"] is False
                and decode["graph_path"] == "none" and decode["graph_reason"] in (None, "disabled")
                and positive(decode["target_forwards"]) and positive(decode["prefill_forwards"])
                and decode["target_forwards"] >= decode["prefill_forwards"]
                and decode["prefix_path"] in ("hit", "miss", "bypassed")
                and type(hits) is int and 0 <= hits <= turn["prompt_tokens"]
                and (decode["prefix_path"] == "hit") == (hits > 0)
                and (decode["prefix_path"] != "bypassed" or decode["prefix_reason"])
                and decode["fused_path"] in ("none", "fused", "mixed", "reference")
                and (decode["fused_reason"] is None or isinstance(decode["fused_reason"], str)),
                "missing native decode evidence or unexpected execution fallback")
        device = turn["device"]
        if build["backend"] == "mlx":
            require((device["backend"], device["device"]) == ("mlx", "metal")
                    and positive(device["active_bytes"]) and device["peak_bytes"] >= device["active_bytes"]
                    and hardware["guard"], "missing Metal execution")
        else:
            require((device["backend"], device["device"]) == ("candle-cuda", "cuda:0")
                    and device["uuid"] == hardware["device"]["uuid"] and device["uuid"].startswith("GPU-")
                    and len(device["compute_capability"]) == 2 and positive(device["compute_capability"][0])
                    and positive(hardware["windows_process_memory"]["dedicated_peak_bytes"]),
                    "missing CUDA execution or GPU attribution")
    require(first["calls"] == [{"name": "lookup", "arguments": {"id": 7}}]
            and second["calls"] == [] and "cobalt-5827" not in first["text"] and "cobalt-5827" in second["text"]
            and second["prompt_tokens"] > first["prompt_tokens"]
            and all(second[k] == first[k] for k in ("image_tokens", "video_tokens")),
            "wrong lookup arguments or missing ordered tool continuation")


def verify_graph(metadata, backend, source):
    for name in (backend + "-llm", "core-llm", "runtime-catalog"):
        pkg, = [p for p in metadata["packages"] if p["name"] == name]
        node, = [n for n in metadata["resolve"]["nodes"] if n["id"] == pkg["id"]]
        require(pkg["source"] == source and "model-inference-proof" not in node["features"],
                "unpublished dependency or proof-only runtime feature")
