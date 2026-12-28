#!/usr/bin/env python3
"""Manual-only native Glimmer two-anchor capture and offline receipt verification (SW-7636).

`matrix` lists the distinct loaded weight sets without reading any weights. `capture`
executes exactly two observations of one weight set, on one explicitly selected device.
`verify` recomputes the receipt from its raw records; GitHub artifact authentication is
performed by the terminal release verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.release import qwen4_acceptance as acceptance
from scripts.release.qwen4_lora import demand, dump, load, sha256

SOURCE = ROOT / "release/glimmer-official-manifest.json"
DRAFTS = ROOT / "release/glimmer-draft-manifest.json"
ADAPTERS = ROOT / "crates/llm/testdata/glimmer/peft"
IMAGE = "tests/fixtures/qwen4_sceneworks_warmup/synthetic_scene.png"
WORKFLOW = ".github/workflows/real-weights.yml"
PROFILE = "glimmer-memory-terminal"
SCHEMA = "glimmer-native-memory-two-anchor-v1"
GIB = 1024**3
BUDGET = 96
DRAFT_DEPTH = 8
MODES = {
    "bf16": ("native-bf16kv", "native-bf16kv"),
    "mlx_q8": ("native-bf16kv", "native-bf16kv"),
    "candle_q8": ("w8a16-bf16kv", "w8a16-bf16kv"),
    "int4": ("w4a16-bf16kv", "w4a8-q4kv"),
    "nvfp4": ("mixed-bf16kv", "mixed-nvfp4kv"),
}
BUILDS = {"mlx": ("bf16", "mlx_q8", "int4"), "candle-cuda": ("bf16", "candle_q8", "int4", "nvfp4")}
ENDPOINTS = ("resident", "optimized")
SHA = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def origin(build: str) -> str:
    return "bf16" if build.endswith("_q8") else build


def inventory():
    """Separate weight sets, each with two compositions. No optimization grid."""
    return [{"backend": backend, "build": build, "adapter": adapted, "draft": draft,
             "endpoints": dict(zip(ENDPOINTS, MODES[build], strict=True))}
            for backend, builds in BUILDS.items() for build in builds
            for adapted in (False, True) for draft in (False, True)]


def select(rows, key, value):
    matches = [row for row in rows if row[key] == value]
    demand(len(matches) == 1, f"expected exactly one pinned {key}={value}")
    return matches[0]


def pin(row, *, draft=False):
    files = row["files"] + (row["license_and_usage_files"] if draft else [])
    names = [file["path"] for file in files]
    demand(SHA.fullmatch(row["revision"]) and len(names) == len(set(names)) and all(
        name and Path(name).name == name and not any(c in name for c in "/\\:") and name not in (".", "..")
        and type(file["size"]) is int and file["size"] > 0 and SHA256.fullmatch(file["sha256"])
        for name, file in zip(names, files, strict=True)), "unsealed weight inventory")
    return {"repository": row["repository"], "revision": row["revision"], "files": files}


def adapter_pin(build, manifest):
    base = origin(build)
    paths = ADAPTERS / base
    names = ("adapter_config.json", "adapter_model.safetensors")
    files = {name: {"sha256": sha256(paths / name), "size": (paths / name).stat().st_size} for name in names}
    digest = "sha256:" + hashlib.sha256("".join(f"{name}={files[name]['sha256']}\n" for name in names).encode()).hexdigest()
    row = select(manifest["builds"], "build", base)
    demand(digest == row["reference_adapter_digest"], "adapter fixture differs from pinned base digest")
    return {"origin": base, "digest": digest, "files": files}


def scenario(draft: bool):
    # One fixed image + long input and fixed generation budget. Independent of model
    # replies, sampling settings and cache policy. Long enough to cross sliding KV.
    conversation = {"id": "representative", "thinking": "default", "sampling": "greedy", "seed": 0,
                    "max_new_tokens": BUDGET, "turns": [{"images": [IMAGE], "text":
                        "The following station log is context for a photo.\n" + acceptance.logbook(450) +
                        "\nWrite a 500-word detailed description of the photograph, its subject, lighting, colours and setting."}]}
    conversation["speculative"] = {"proposer": "block_draft", "depth": DRAFT_DEPTH, "verify": "linear"} if draft else "off"
    return {"conversations": [conversation]}


def estimator_identity(backend):
    # Record exact pricing/measurement source content. The release verifier can
    # distinguish a changed estimator from the still-measured raw observations.
    engine = "mlx" if backend == "mlx" else "candle"
    paths = ["crates/contracts/core-llm/src/glimmer/source.rs", "crates/contracts/core-llm/src/glimmer/draft.rs",
             "crates/contracts/core-llm/src/block_draft.rs", "crates/contracts/core-llm/src/adapter/glimmer.rs",
             f"crates/llm/{engine}-llm/src/provider.rs", f"crates/llm/{engine}-llm/examples/run_conversations.rs",
             "crates/llm/test-support/glimmer_memory.rs", "crates/contracts/core-llm/core-llm-testkit/src/conversations.rs",
             "crates/contracts/core-llm/core-llm-testkit/src/speculative.rs", "scripts/release/glimmer_memory.py"]
    if backend == "mlx":
        paths += ["crates/llm/mlx-llm/src/load_memory.rs", "crates/llm/test-support/mlx_memory.rs",
                  "crates/llm/test-support/glimmer_app_build.rs", "scripts/ci/glimmer_app_build.py",
                  "crates/llm/mlx-llm/src/provider/glimmer.rs"]
    else:
        paths += ["crates/llm/candle-llm/src/provider/glimmer.rs", "crates/llm/test-support/cuda_memory.rs"]
    return {name: sha256(ROOT / name) for name in paths}


def make_plan(source_sha, backend, build, adapter, draft, *, device_index, host_gib, device_gib):
    demand(SHA.fullmatch(source_sha) and backend in BUILDS and build in BUILDS[backend], "unsupported source/build/backend")
    demand(type(adapter) is bool and type(draft) is bool, "explicit adapter and draft booleans required")
    demand(type(host_gib) is int and 0 < host_gib <= 1024, "invalid host cap")
    if backend == "candle-cuda":
        demand(type(device_index) is int and device_index in (0, 1) and type(device_gib) is int and 0 < device_gib <= 256,
               "select one registered physical CUDA card and cap")
    else:
        demand(device_index is None and device_gib is None, "Metal does not use CUDA card settings")
    manifest = load(SOURCE)
    # Shared cold native allowlist includes publisher sidecars absent from the
    # deliberately frozen oracle inventory. Q8 uses its own exact prepared row.
    from scripts.ci import glimmer_model_snapshot as snapshots
    model = snapshots.staged_model(build)
    base = {"repository": model["repo"], "revision": model["revision"],
            "files": [{"path": name, "size": model["file_sizes"][name], "sha256": model["sha256"][name]}
                      for name in sorted(model["sha256"])]}
    return {"schema": SCHEMA, "source_sha": source_sha, "backend": backend, "build": build,
            "base": base, "native_model": model, "supplemental_manifest_sha256": snapshots.SUPPLEMENT_SHA256,
            "estimator_identity": estimator_identity(backend), "adapter": adapter_pin(build, manifest) if adapter else None,
            "draft": pin(select(load(DRAFTS)["drafts"], "tier", origin(build)), draft=True) if draft else None,
            "endpoints": dict(zip(ENDPOINTS, MODES[build], strict=True)), "geometry": scenario(draft),
            "image_sha256": sha256(ROOT / IMAGE), "device_index": device_index,
            "host_cap_bytes": host_gib * GIB, "device_cap_bytes": device_gib * GIB if device_gib else None}


def endpoint_request(plan, endpoint, snapshot, draft_path, adapter_path):
    base = plan["base"]
    return {"endpoint": endpoint, "build": plan["build"], "mode": plan["endpoints"][endpoint],
            "snapshot": str(snapshot), "repository": base["repository"], "revision": base["revision"],
            "config_sha256": select(base["files"], "path", "config.json")["sha256"],
            "draft_path": str(draft_path) if draft_path else None,
            "adapter_path": str(adapter_path) if adapter_path else None,
            "adapter_digest": plan["adapter"]["digest"] if adapter_path else None}


def stage(asset):
    from scripts.release.ensure_model_snapshot import download_snapshot, ensure_snapshot, runner_cache_snapshot, runner_hub_cache
    hub = runner_hub_cache({}).resolve()
    names = [file["path"] for file in asset["files"]]
    model = {"key": asset["repository"], "repository": asset["repository"], "revision": asset["revision"],
             "expected_files": names, "download_files": names}
    snapshot = runner_cache_snapshot(model, hub)
    ensure_snapshot(model, snapshot, download_snapshot, download_root=hub)
    for file in asset["files"]:
        path = snapshot / file["path"]
        demand(path.is_file() and path.stat().st_size == file["size"] and sha256(path) == file["sha256"],
               f"snapshot pin mismatch: {file['path']}")
    return snapshot


def command(binary, directory):
    return [str(binary), "glimmer-anchor", str(directory / "request.json"),
            str(directory / "scenario.json"), str(directory / "record.json")]


def device_identity(plan):
    if plan["backend"] == "mlx":
        return {name: subprocess.check_output(["/usr/sbin/sysctl", "-n", field], text=True, timeout=10).strip()
                for name, field in (("model", "hw.model"), ("soc", "machdep.cpu.brand_string"),
                                    ("os_build", "kern.osversion"), ("total_bytes", "hw.memsize"))}
    from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
    uuid = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == plan["device_index"])
    fields = ("uuid", "index", "name", "driver_version", "memory.total", "compute_cap")
    line = subprocess.check_output(["nvidia-smi", f"--id={uuid}", "--query-gpu=" + ",".join(fields),
                                    "--format=csv,noheader,nounits"], text=True, timeout=30).strip()
    result = dict(zip(fields, (part.strip() for part in line.split(",")), strict=True))
    demand(result["uuid"] == uuid and int(result["index"]) == plan["device_index"], "physical CUDA identity differs")
    if plan["build"] == "nvfp4":
        demand(int(result["compute_cap"].split(".")[0]) >= 12, "NVFP4 requires Blackwell")
    return result


def policy(plan, hardware):
    cuda = plan["backend"] == "candle-cuda"
    result = {"schemaVersion": 1, "backend": "windows-cuda" if cuda else "darwin-mlx", "deadlineSeconds": 7200,
              "pollMillis": 500, "termGraceMillis": 5000, "hostFreeReserveBytes": 8 * GIB,
              "childFootprintCapBytes": plan["host_cap_bytes"], "stdoutCapBytes": 2**20,
              "stderrCapBytes": 2**20, "eventCapBytes": 16 * 2**20}
    if cuda:
        result |= {"cudaDeviceUuid": hardware["uuid"], "gpuFreeReserveBytes": 6 * GIB,
                   "childGpuCapBytes": plan["device_cap_bytes"]}
    return result


def capture(plan, binary: Path, output: Path):
    from scripts.ci.model_inference_proofs import repository_identity
    from scripts.ci.sensenova_loop_assets import guarded, offline_environment
    from scripts.media_campaign_supervisor import load_policy
    demand(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
           and os.environ.get("GITHUB_REPOSITORY", "").lower() == "sceneworks/inference"
           and os.environ.get("GITHUB_WORKFLOW_REF") == f"SceneWorks/inference/{WORKFLOW}@{os.environ.get('GITHUB_REF')}"
           and os.environ.get("GITHUB_SHA") == os.environ.get("GITHUB_WORKFLOW_SHA") == plan["source_sha"],
           "capture requires the exact dedicated terminal Actions dispatch")
    inputs = load(Path(os.environ["GITHUB_EVENT_PATH"]))["inputs"]
    demand(inputs["profile"] == PROFILE and dispatch_plan(json.loads(inputs["glimmer_qualification_request"])) == plan,
           "terminal capture differs from dispatched profile request")
    source_identity = repository_identity(plan["source_sha"])
    binary_sha = sha256(binary)
    demand((plan["backend"] == "mlx" and sys.platform == "darwin") or
           (plan["backend"] == "candle-cuda" and os.name == "nt"), "capture backend does not match host")
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "plan.json", plan)
    from scripts.ci import glimmer_model_snapshot as snapshots
    snapshot = snapshots.stage(plan["native_model"])
    draft = stage(plan["draft"]) if plan["draft"] else None
    adapted = ADAPTERS / plan["adapter"]["origin"] if plan["adapter"] else None
    hardware = device_identity(plan)
    limits = policy(plan, hardware)
    env = offline_environment()
    # The device is selected by the guard, never by an inherited provider override.
    env.pop("CANDLE_LLM_DEVICE", None)
    env["GLIMMER_MEMORY_TERMINAL"] = "1"
    env[acceptance.ADMISSION_ENV] = str(plan["device_cap_bytes"] or plan["host_cap_bytes"])
    if plan["backend"] == "mlx":
        env[acceptance.MLX_LIMIT_ENV] = str(plan["host_cap_bytes"])
    for endpoint in ENDPOINTS:
        directory = output / endpoint
        directory.mkdir()
        dump(directory / "request.json", endpoint_request(plan, endpoint, snapshot, draft, adapted))
        dump(directory / "scenario.json", plan["geometry"])
        dump(directory / "policy.json", limits)
        args = command(binary, directory)
        # The native process records its own load estimate under the same guard; do
        # not hash the whole source a second time in an unguarded estimate process.
        supervision = guarded(args, plan["backend"], load_policy(directory / "policy.json"), directory, dict(env), label="capture")
        estimate = load(directory / "record.json")["load_estimate"]
        verify_estimate(estimate, plan)
        demand(sha256(binary) == binary_sha and repository_identity(plan["source_sha"]) == source_identity,
               "compiled conversation capture or checkout changed during guarded execution")
        dump(directory / "run.json", {"source_sha": plan["source_sha"], "source_identity": source_identity,
             "run_id": os.environ["GITHUB_RUN_ID"], "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
             "binary_sha256": binary_sha, "argv": args,
             "hardware": hardware, "load_estimate": estimate, "supervision": supervision,
             "engine_controls": {key: env.get(key) for key in acceptance.qwen4_lora.CUDA_SWITCHES
                                 if plan["backend"] == "candle-cuda"}})
    result = verify_pair(output)
    dump(output / "glimmer-memory-receipt.json", result)
    return result


def number(value, label, *, positive=False, integer=False):
    demand(type(value) in ((int,) if integer else (int, float)) and math.isfinite(value) and value >= 0
           and (not positive or value > 0), f"missing or invalid observed {label}")
    return value


def verify_estimate(estimate, plan):
    if plan["backend"] == "mlx":
        required = number(estimate["required_bytes"], "MLX load estimate", positive=True, integer=True)
        room = number(estimate["working_room_bytes"], "MLX estimated working room", integer=True)
        demand(required + room <= plan["host_cap_bytes"], "MLX estimate exceeds guarded host capacity")
    else:
        host = number(estimate["host_required_bytes"], "CUDA host load estimate", positive=True, integer=True)
        device = number(estimate["device_required_bytes"], "CUDA device load estimate", positive=True, integer=True)
        demand(host <= plan["host_cap_bytes"] and device <= plan["device_cap_bytes"], "CUDA estimate exceeds guard")


def fixed_selection(report, draft):
    """Every reply names its speculative selection; it must be the request's explicit one, unmoved."""
    kept = ("block_draft", DRAFT_DEPTH) if draft else ("none", 0)
    return (isinstance(report, dict) and report["adaptive"] is False and
            all(type(report[key]) is int and report[key] == 0
                for key in ("depth_changes", "proposer_switches", "lookup_cascade_steps")) and
            all((report[f"{when}_proposer"], report[f"{when}_depth"]) == kept for when in ("initial", "final")))


def observed_endpoint(directory, plan, endpoint):
    request, scenario_data, run, record, limits = [load(directory / f"{name}.json") for name in
                                                   ("request", "scenario", "run", "record", "policy")]
    expected = endpoint_request(plan, endpoint, request["snapshot"], request["draft_path"], request["adapter_path"])
    demand(request == expected and bool(request["draft_path"]) == bool(plan["draft"]) and
           bool(request["adapter_path"]) == bool(plan["adapter"]) and scenario_data == plan["geometry"], "endpoint inputs differ")
    hardware = run["hardware"]
    demand(run["source_sha"] == run["source_identity"]["revision"] == plan["source_sha"] and
           SHA.fullmatch(run["source_identity"]["tree"]) and SHA256.fullmatch(run["binary_sha256"]) and
           all(str(run[key]).isdigit() and int(run[key]) > 0 for key in ("run_id", "run_attempt")) and
           limits == policy(plan, hardware), "run/source/guard identity mismatch")
    argv = run["argv"]
    path_type = PureWindowsPath if plan["backend"] == "candle-cuda" else PurePosixPath
    demand(len(argv) == 5 and argv[1] == "glimmer-anchor" and [path_type(arg).name for arg in argv[2:]] ==
           ["request.json", "scenario.json", "record.json"] and all(path_type(arg).parent.name == endpoint for arg in argv[2:]),
           "wrong native measurement entrypoint")
    from scripts.ci.glimmer_quant_native import verify_supervision
    verify_supervision({"policy": limits}, run["supervision"], argv)
    hardware = run["hardware"]
    if plan["backend"] == "candle-cuda":
        from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
        live = record["glimmer_cuda_device"]
        demand(REGISTERED_CUDA_CARDS.get(hardware["uuid"]) == plan["device_index"] and
               live["uuid"] == live["visibility"] == hardware["uuid"] and live["ordinal"] == 0 and
               live["compute_capability"] == [int(n) for n in hardware["compute_cap"].split(".")],
               "native CUDA device differs from registered guarded physical device")
        if plan["build"] == "nvfp4":
            demand(live["compute_capability"][0] >= 12, "NVFP4 did not execute on Blackwell")
        controls = run["engine_controls"]
        from scripts.release.qwen4_lora import CUDA_SWITCHES
        demand(set(controls) == set(CUDA_SWITCHES) and controls["CANDLE_LLM_DEVICE"] in (None, "", "auto"),
               "missing CUDA execution settings")
    else:
        claim = run["supervision"]["device_claim"]
        demand(all(hardware.get(key) for key in ("model", "soc", "os_build", "total_bytes")) and
               record["metal_device"]["active_stream"] == "mlx-metal" and
               claim.get("census") == "existing yue2_precision_proof.metal_census; no universal process-coverage claim",
               "missing Metal accelerator identity or owned post-census")
        from scripts.ci.glimmer_app_build import check_record
        demand(check_record(record.get("app_build"))["chip"] == hardware["soc"], "the capture names another Mac")
        controls = record["mlx_switches"]
        demand(set(controls) == {"gdn", "pipelining", "device_sampler", "fused_rotation"} and
               all(type(state) is bool for state in controls.values()), "missing actual MLX engine settings")
    settled = record["glimmer"]
    resident = endpoint == "resident"
    want_residency = "resident" if resident else "sequential"
    demand(record["backend"] == ("candle" if plan["backend"] == "candle-cuda" else "mlx") and
           settled["build"] == plan["build"] and settled["endpoint"] == endpoint and settled["mode"] == request["mode"] and
           all(settled[key] == request[key] for key in ("repository", "revision", "config_sha256")) and
           settled["layer_residency"] == settled["offload_policy"] == want_residency and
           settled["draft_source"] == request["draft_path"] and settled["cuda_graphs"] in (False, None) and
           settled["prefix_cache_bytes"] == (GIB if resident else 0) and
           (settled["adapter"] or {}).get("adapter_digest") == request["adapter_digest"], "settled model differs from endpoint")
    demand(settled["block_draft"] == ({"source": request["draft_path"], "refusal": None} if plan["draft"] else None),
           "missing dedicated block-draft load report")
    if plan["draft"]:
        demand(type(record["glimmer_draft_max_depth"]) is int and record["glimmer_draft_max_depth"] >= DRAFT_DEPTH,
               "requested draft depth exceeds actual advertised maximum")
    else:
        demand(record["glimmer_draft_max_depth"] is None, "plain anchor attached a block draft")
    committed = record["glimmer_committed"]
    demand(committed["vision_resident"] is resident and (committed["stream"] is None) == resident and
           type(committed["prefix_cache_resident_bytes"]) is int and
           0 <= committed["prefix_cache_resident_bytes"] <= settled["prefix_cache_bytes"],
           "vision, prefix or streamed residency did not settle as requested")
    if not resident:
        stream = committed["stream"]
        demand(all(type(stream[key]) is int for key in ("layers_materialized", "view_drains", "completed_passes", "layers_in_last_pass")) and
               stream["layers_materialized"] == stream["view_drains"] == 52 * stream["completed_passes"] > 0 and
               stream["layers_in_last_pass"] == 52 and committed["prefix_cache_resident_bytes"] == 0, "incomplete optimized streaming")
    conversations = record["conversations"]
    demand(len(conversations) == 1 and conversations[0]["id"] == "representative" and conversations[0]["error"] is None and
           len(conversations[0]["replies"]) == 1, "representative scenario failed or has different geometry")
    reply = conversations[0]["replies"][0]
    sample = reply["sample"]
    demand(reply["turn"] == reply["round"] == 0 and reply["prompt_tokens"] >= 16384 and
           sample["generated_tokens"] == BUDGET and reply["finish_reason"] in ("length", "stop") and
           reply["token_ids"], "observed generation did not match the long context/token budget")
    decode = reply["decode"]
    demand(conversations[0]["speculative"] == plan["geometry"]["conversations"][0]["speculative"] and
           decode["fallbacks"] == [] and decode["speculative_demoted_at"] is None and fixed_selection(decode["adaptive_speculative"], plan["draft"]),
           "speculative mode changed or decode fell back/demoted")
    if plan["draft"]:
        demand(decode["proposer"] == "block_draft" and decode["draft_tokens"] == DRAFT_DEPTH and
               type(decode["proposed_tokens"]) is int and type(decode["accepted_tokens"]) is int and
               decode["proposed_tokens"] > 0 and 0 <= decode["accepted_tokens"] <= decode["proposed_tokens"] and
               "block_draft" in record["proposers"] and
               (decode["draft"] is None or decode["draft"]["source"] == request["draft_path"]),
               "paired draft did not execute the exact requested depth")
    else:
        demand(decode["proposer"] == "none" and decode["draft_tokens"] is None and decode["draft"] is None and
               decode["proposed_tokens"] == decode["accepted_tokens"] == 0, "plain endpoint drafted unexpectedly")
    demand(record["load_estimate"] == run["load_estimate"], "load estimator differs from captured estimate")
    verify_estimate(record["load_estimate"], plan)
    cap = plan["device_cap_bytes"] or plan["host_cap_bytes"]
    demand(record["load_admission_cap_bytes"] == record["physical_admission_cap_bytes"] == cap,
           "native load was not admitted against the guarded capacity")
    if plan["backend"] == "mlx":
        demand(record["memory"] == {"source": "mlx_allocator", "peak": "backend_high_water"} and
               len(record["memory_requests"]) == 1, "missing native MLX memory readings")
        admission = [record["memory_requests"][0]["admission_told_bytes"]]
        pool = {}
    else:
        demand(record["memory"] == {"source": "cuda_allocators_in_use", "peak": "backend_high_water"} and
               record["admission_told_bytes"][0] == cap and len(record["admission_told_bytes"]) == 2,
               "missing native CUDA memory readings")
        admission = record["admission_told_bytes"][1:]
        pool = {"conversation_pool_reserved_peak_bytes": number(record["last_request_pool_reserved_bytes_peak"],
                                                                "request pool peak", integer=True, positive=True)}
        demand(pool["conversation_pool_reserved_peak_bytes"] <= cap, "pool peak beyond the device cap")
    demand(len(admission) == 1 and type(admission[0]) is int and 0 < admission[0] <= cap,
           "missing request-time operational memory scope")
    # Use the existing observed-memory schema names but this fixture's own request budget.
    memory = {key: number(record[field], key, integer=True, positive=key != "before_load_bytes") for key, field in
              (("before_load_bytes", "device_bytes_before_load"), ("after_load_bytes", "device_bytes_after_load"),
               ("load_peak_bytes", "device_bytes_load_peak"))}
    memory["conversation_peak_bytes"] = number(sample["peak_memory_bytes"], "request peak", integer=True, positive=True)
    memory["request_before_bytes"] = number(sample["memory_before_bytes"], "request start", integer=True, positive=True)
    demand(memory["load_peak_bytes"] >= max(memory["before_load_bytes"], memory["after_load_bytes"]) and
           memory["conversation_peak_bytes"] >= memory["request_before_bytes"] and
           max(memory["load_peak_bytes"], memory["conversation_peak_bytes"]) <= cap,
           "impossible or out-of-cap allocator high-water marks")
    demand(reply["timing_source"] == "backend", "native timing breakdown was not observed")
    for key in ("ttft_ms", "prefill_ms", "decode_ms", "decode_tok_s", "wall_ms"):
        number(sample[key], key, positive=True)
    files = {str(path.relative_to(directory.parent)).replace("\\", "/"): sha256(path) for path in
             (directory / f"{name}.json" for name in ("request", "scenario", "run", "record", "policy"))}
    return {"evidence": "measured", "mode": request["mode"], "settled": settled, "committed": committed,
            "memory": memory | pool | {"load_estimate": record["load_estimate"], "load_estimate_evidence": "estimated", "load_admission_cap_bytes": record["load_admission_cap_bytes"],
                                "physical_admission_cap_bytes": record["physical_admission_cap_bytes"],
                                "requests_available_bytes": admission, "source": record["memory"],
                                "whole_process_guard": run["supervision"]},
            "latency": {"load_seconds": number(record["load_seconds"], "load time", positive=True), "timing_source": reply["timing_source"],
                        "request": sample, "decode_rate": "derived from observed token count and backend decode time"},
            "geometry": {"prompt_tokens": reply["prompt_tokens"], "generated_tokens": sample["generated_tokens"], "max_new_tokens": BUDGET},
            "device": hardware, "controls": controls,
            "source_paths": {name: request[name] for name in ("snapshot", "draft_path", "adapter_path")},
            "run_id": run["run_id"], "run_attempt": run["run_attempt"], "binary_sha256": run["binary_sha256"],
            "source_identity": run["source_identity"],
            "file_sha256": files}


def verify_pair(directory: Path) -> dict:
    plan = load(directory / "plan.json")
    expected = make_plan(plan["source_sha"], plan["backend"], plan["build"], bool(plan["adapter"]), bool(plan["draft"]),
                         device_index=plan["device_index"], host_gib=plan["host_cap_bytes"] // GIB,
                         device_gib=plan["device_cap_bytes"] // GIB if plan["device_cap_bytes"] else None)
    demand(expected == plan, "capture plan differs from pinned metadata and estimator identity")
    endpoints = {name: observed_endpoint(directory / name, plan, name) for name in ENDPOINTS}
    left, right = (endpoints[name] for name in ENDPOINTS)
    for key in ("device", "controls", "source_paths", "geometry", "run_id", "run_attempt", "binary_sha256", "source_identity"):
        demand(left[key] == right[key], f"paired anchors differ in {key}")
    return {"schema": SCHEMA, "evidence": "measured", "source_sha": plan["source_sha"], "backend": plan["backend"],
            "build": plan["build"], "base": plan["base"], "adapter": plan["adapter"], "draft": plan["draft"],
            "endpoints": endpoints, "image_sha256": plan["image_sha256"], "plan_sha256": sha256(directory / "plan.json"),
            "estimator_binding": {"source_sha": plan["source_sha"], "file_sha256": plan["estimator_identity"],
                                  "geometry": left["geometry"], "method": "two observed fits; use established estimator for other geometries/compositions",
                                  "derived_cells": "not captured; publish separately as estimated with uncertainty",
                                  "scope": "allocator start/load/request/peak and guarded process are separate scopes; estimates are not measurements"}}


def dispatch_plan(request):
    required = {"source_sha", "backend", "build", "adapter", "draft", "device_index", "host_gib", "device_gib", "download_missing"}
    demand(isinstance(request, dict) and set(request) == required and request["download_missing"] is True,
           "terminal request must bind exact source, composition, guard and allow pinned downloads")
    return make_plan(**{key: value for key, value in request.items() if key != "download_missing"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("matrix")
    verify = sub.add_parser("verify")
    verify.add_argument("directory", type=Path)
    metadata = sub.add_parser("plan")
    metadata.add_argument("--request-env", required=True)
    dispatch = sub.add_parser("dispatch")
    dispatch.add_argument("--request-env", required=True)
    dispatch.add_argument("--binary", type=Path, required=True)
    dispatch.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("capture")
    run.add_argument("--source-sha", required=True)
    run.add_argument("--backend", choices=BUILDS, required=True)
    run.add_argument("--build", choices=MODES, required=True)
    run.add_argument("--adapter", action="store_true")
    run.add_argument("--draft", action="store_true")
    run.add_argument("--device-index", type=int)
    run.add_argument("--host-gib", type=int, required=True)
    run.add_argument("--device-gib", type=int)
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "matrix":
        result = inventory()
    elif args.action in ("plan", "dispatch"):
        plan = dispatch_plan(json.loads(os.environ[args.request_env]))
        demand(plan["source_sha"] == os.environ.get("GITHUB_SHA"), "request source differs from checkout")
        result = plan if args.action == "plan" else capture(plan, args.binary.resolve(), args.output.resolve())
    elif args.action == "verify":
        result = verify_pair(args.directory)
        demand(result == load(args.directory / "glimmer-memory-receipt.json"), "published receipt differs from raw anchors")
    else:
        plan = make_plan(args.source_sha, args.backend, args.build, args.adapter, args.draft,
                         device_index=args.device_index, host_gib=args.host_gib, device_gib=args.device_gib)
        result = capture(plan, args.binary.resolve(), args.output.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
