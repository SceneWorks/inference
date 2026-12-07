#!/usr/bin/env python3
"""Pinned SW-F395 qualification inputs, independent comparison and matrix generation."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "release/qwen4-official-manifest.json"
FIXTURE = ROOT / "release/qwen4-lora-fixture.json"
TIERS = ("q4", "q8", "bf16")
BACKENDS = ("mlx", "candle")
OFFICIAL = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
CONFIG = "adapter_config.json"
WEIGHTS = "adapter_model.safetensors"
ADAPTER_ENV = "QWEN4_ADAPTER_SNAPSHOT"
IMAGE = "tests/fixtures/veda_ab/ref_fox.png"
LOGIT_IMAGE = "tests/fixtures/qwen4_sceneworks_warmup/synthetic_scene.png"
VOCAB_SIZE = 248_320
CUDA_SWITCHES = ("CUDA_DEVICE_ORDER", "CUDA_COMPUTE_CAP", "CUDA_PATH", "CANDLE_LLM_DEVICE",
                 "CANDLE_LLM_CUDA_GRAPHS", "CANDLE_LLM_CUDA_STREAM", "CANDLE_LLM_DEVICE_POSITIONS")
CODE = "41739"
PART = "KX-4417"
SHA = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
TINY_CASES = {
    "mlx-tiny": "mlx-llm/mlx_llm/provider::qwen4_tests::lora::qwen4_peft_tiny_parity_and_isolation",
    "candle-tiny": "candle-llm/candle_llm/models::qwen35::lora::tests::qwen4_lora_peft_and_runtime_candle_cuda",
}
QWEN38_CASES = {
    "mlx-micro": "mlx-llm/integration/qwen38_lora::qwen38_lora_micro_peft_parity_mlx",
    "mlx-real": "mlx-llm/integration/qwen38_lora::qwen38_27b_pi_lora_qualification_mlx",
    "candle-micro": "candle-llm/qwen38_lora/qwen38_lora_micro_peft_parity_candle",
    "candle-real": "candle-llm/qwen38_lora/qwen38_27b_pi_lora_qualification_candle_cuda",
}

# The MLX tiny case uses CPU for its independent F32 comparison and Metal for serving.
REGISTERED_DEVICES = {
    TINY_CASES["mlx-tiny"]: ("mlx-cpu", "mlx-metal"),
    TINY_CASES["candle-tiny"]: ("candle-cuda",),
    QWEN38_CASES["mlx-micro"]: ("mlx-metal",),
    QWEN38_CASES["mlx-real"]: ("mlx-metal",),
    QWEN38_CASES["candle-micro"]: ("candle-cuda",),
    QWEN38_CASES["candle-real"]: ("candle-cuda",),
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def sha256(path: Path) -> str:
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def demand(condition: Any, description: str) -> None:
    if not condition:
        raise ValueError(description)


def fixture() -> dict:
    data = load(FIXTURE)
    demand(data["base"] == {"repository": OFFICIAL, "revision": REVISION}, "fixture base is not official")
    demand(data["vocab_size"] == VOCAB_SIZE, "inconsistent released Qwen 4 vocabulary")
    adapter = data["adapter"]
    demand(SHA.fullmatch(adapter["revision"]), "adapter needs an immutable revision")
    demand(adapter["license"] == "Apache-2.0", "adapter license differs from the reviewed Apache-2.0 grant")
    expected = {CONFIG, WEIGHTS, "LICENSE", ".gitattributes", "README.md", "SHA256SUMS", "eval_results.json"}
    demand(set(adapter["files"]) == expected, "incomplete adapter file inventory")
    for entry in adapter["files"].values():
        demand(type(entry["bytes"]) is int and entry["bytes"] > 0 and SHA256.fullmatch(entry["sha256"]),
               "invalid adapter file identity")
    hashes = "".join(f"{name}={adapter['files'][name]['sha256']}\n" for name in (CONFIG, WEIGHTS))
    demand("sha256:" + hashlib.sha256(hashes.encode()).hexdigest() == adapter["digest"],
           "adapter digest does not bind both pinned files")
    return data


def check_adapter(path: Path) -> dict:
    """Check bytes against committed pins, independently of the Hub staging receipt."""
    adapter = fixture()["adapter"]
    for name, entry in adapter["files"].items():
        asset = path / name
        demand(asset.is_file() and asset.stat().st_size == entry["bytes"]
               and sha256(asset) == entry["sha256"], f"adapter checksum or size mismatch: {name}")
    config = load(path / CONFIG)
    demand((config["base_model_name_or_path"], config["revision"]) == (OFFICIAL, REVISION),
           "adapter config does not bind official base identity")
    return adapter


def check_vocab(snapshot: Path) -> None:
    config = load(snapshot / "config.json")
    demand(config.get("text_config", config).get("vocab_size") == VOCAB_SIZE,
           "snapshot logit dimension differs from the official config")


def source(backend: str, tier: str) -> dict:
    builds = [row for row in load(MANIFEST)["builds"] if row["backend"] == backend and row["build"] == tier]
    demand(len(builds) == 1 and builds[0]["source"] == fixture()["base"],
           f"expected one official source for {backend}/{tier}")
    return builds[0]


def hub(row: dict) -> str:
    return f"hub:{row['repository']}@{row['revision']}" + ("/" + row["subfolder"] if row.get("subfolder") else "")


def asset_inventory(row: dict) -> dict:
    adapter = fixture()["adapter"]
    return {
        "QWEN4_SNAPSHOT": {
            "pin": {key: row[key] for key in ("repository", "revision", "subfolder")},
            "files": {file["path"]: {"bytes": file["size"], "sha256": file["sha256"]}
                      for file in row["files"]},
        },
        ADAPTER_ENV: {
            "pin": {"repository": adapter["repository"], "revision": adapter["revision"], "subfolder": ""},
            "files": adapter["files"],
        },
    }


def stage_receipts(output: Path, plan: dict, row: dict, *, verify_payload: bool) -> dict:
    raw = output / "hub-snapshots-receipt.json"
    if not raw.is_file():
        raw = output.parent / raw.name
    staged = load(raw)["snapshots"]
    inventory = asset_inventory(row)
    paths = {"QWEN4_SNAPSHOT": plan["snapshot"], ADAPTER_ENV: plan["lora"]["adapter_path"]}
    demand(set(staged) == set(plan["hub_snapshots"]) == set(inventory), "incomplete staged snapshot slots")
    result = {}
    verified_path = raw.with_name("lora-verified-assets.json")
    if not verify_payload:
        saved = load(verified_path)
    for name, expected in inventory.items():
        pin, expected_files, path = expected["pin"], expected["files"], paths[name]
        entry = staged[name]
        demand(all(entry[key] == value for key, value in pin.items()) and plan["hub_snapshots"][name] == pin
               and entry["path"] == path and entry["status"] == "hub_content_verified"
               and SHA256.fullmatch(entry["manifest_sha256"]), f"unauthenticated Hub snapshot slot {name}")
        observed = {file["path"]: file for file in entry["files"]}
        demand(len(observed) == len(entry["files"]) and observed.keys() == expected_files.keys(),
               f"verified inventory differs from the fixture in {name}")
        for filename, file in expected_files.items():
            verified = observed[filename]
            demand(verified["bytes"] == file["bytes"], f"staged asset size differs: {filename}")
            if verified["kind"] == "lfs_sha256":
                demand(verified["digest"] == file["sha256"], f"staged asset hash differs: {filename}")
            else:
                demand(verified["kind"] == "git_blob_sha1" and SHA.fullmatch(verified["digest"]),
                       f"invalid staged asset hash: {filename}")
                if verify_payload:
                    relative = filename.removeprefix(pin["subfolder"] + "/") if pin["subfolder"] else filename
                    demand(sha256(Path(path) / relative) == file["sha256"],
                           f"staged Git asset SHA-256 differs: {filename}")
        result[name] = pin | {"path": path, "hub_manifest_sha256": entry["manifest_sha256"],
                              "status": "hub_content_verified", "files": expected_files}
    if verify_payload:
        dump(verified_path, result)
    else:
        demand(saved == result, "preflight SHA-256 inventory differs from staged snapshots")
    return result


def verify_loaded_paths(argv: list, assets: dict, *, reference: bool) -> None:
    base, adapter = assets["QWEN4_SNAPSHOT"]["path"], assets[ADAPTER_ENV]["path"]
    if reference:
        demand(argv[argv.index("--snapshot") + 1] == base and argv[argv.index("--adapter") + 1] == adapter,
               "independent interpreter was launched with different checkpoint paths")
    else:
        if "--" in argv:
            argv = argv[argv.index("--") + 1:]
        demand(argv[1] in ("lora-qualify", "lora-anchor") and argv[2:5] == [base, adapter, fixture()["adapter"]["digest"]],
               "native provider was launched with different checkpoint paths or adapter digest")


def plan_input(request: dict, profile: str) -> tuple[dict, str, dict]:
    """Return restricted legacy sizing inputs, their backend/tier, and exact asset identity."""
    tier = request["lora"]
    allowed = {"lora", "optimized_anchor", "card_free_gib", "mac_memory_gib", "memory_cap_gib",
               "mac_runner", "reference_run"}
    demand(set(request) <= allowed, "LoRA qualification uses the fixed official checkpoint and scenario")
    if tier == "reference":
        demand(profile == "qwen4-reference" and set(request) == {"lora"},
               "use qwen4-reference with an independent reference request")
        return {}, "reference", source("candle", "bf16")
    demand(isinstance(tier, str) and tier in TIERS, "lora must be reference, q4, q8 or bf16")
    demand(profile in ("qwen4-mlx", "qwen4-cuda"), "LoRA native qualification requires qwen4-mlx or qwen4-cuda")
    optimized = request.get("optimized_anchor", False)
    demand(type(optimized) is bool, "optimized_anchor must be a boolean")
    capacity = "mac_memory_gib" if profile == "qwen4-mlx" else "card_free_gib"
    if optimized:
        demand("reference_run" not in request and type(request.get(capacity)) in (int, float),
               "optimized anchor requires one physical capacity and no PEFT oracle")
    else:
        require_run(request.get("reference_run"))
        demand(capacity not in request, "restrict physical capacity in the separate optimized endpoint")
    if profile == "qwen4-mlx":
        demand("card_free_gib" not in request and request.get("mac_runner", "cv-validation") == "cv-validation",
               "qualify MLX on the cv-validation lane without CUDA card settings")
        return {k: v for k, v in request.items() if k in ("mac_memory_gib", "memory_cap_gib")} | {
            "mac_runner": "cv-validation"}, "mlx", source("mlx", tier)
    demand(not ({"mac_runner", "mac_memory_gib", "memory_cap_gib"} & set(request)),
           "qualify CUDA without Mac settings")
    return {k: v for k, v in request.items() if k == "card_free_gib"}, "candle", source("candle", tier)


def scenario() -> dict:
    schema = {
        "type": "object",
        "properties": {
            "animal": {"type": "string"},
            "inventory_code": {"type": "integer"},
            "status": {"type": "string", "enum": ["verified"]},
        },
        "required": ["animal", "inventory_code", "status"],
        "additionalProperties": False,
    }
    return {
        "logits": {
            "max_new_tokens": 1, "thinking": "off", "sampling": "greedy",
            "turns": [{"images": [LOGIT_IMAGE],
                       "text": "Identify what is in the image. Answer with a short description."}],
        },
        "conversations": [{
            "id": "adapted-chat", "thinking": "low", "max_new_tokens": 768,
            "sampling": "greedy", "speculative": "off",
            "tools": [{
                "name": "get_part_price", "description": "Look up one spare part by exact part number.",
                "parameters": {"type": "object", "properties": {"part_number": {"type": "string"}},
                               "required": ["part_number"], "additionalProperties": False},
            }],
            "tool_results": {"get_part_price": json.dumps({"inventory_code": int(CODE), "unit_price": 83.15})},
            "turns": [
                {"text": f"Call get_part_price for part {PART}. Then give me the inventory code from the result."},
                {"text": "What animal appears in this image? Include its species and the exact inventory code "
                         "we just looked up. Do not look it up again.", "images": [IMAGE],
                 "disable_tools": True},
                {"text": "State the animal and the inventory code from this chat. Add a Markdown introduction.",
                 "thinking": "off", "disable_tools": True, "schema": schema},
            ],
        }],
    }


def check_chat(record: dict) -> dict:
    cases = [row for row in record["conversations"] if row["id"] == "adapted-chat"]
    demand(len(record["conversations"]) == len(cases) == 1 and cases[0]["error"] is None,
           "adapted chat did not finish the exact conversation fixture")
    replies = cases[0]["replies"]
    rounds = [(reply["turn"], reply["round"]) for reply in replies]
    demand(rounds == [(0, 0), (0, 1), (1, 0), (2, 0)]
           and all(type(turn) is int and type(round_) is int for turn, round_ in rounds),
           "chat did not complete the expected turns and rounds in order")
    call, continuation, image, structured_reply = replies
    budget = scenario()["conversations"][0]["max_new_tokens"]
    # Native sampling counts tool-call markup even when the parser omits it from the visible stream.
    for reply in replies:
        count, tokens = reply["sample"].get("generated_tokens"), reply["token_ids"]
        demand(type(count) is int and count > 0, "chat did not generate every turn")
        demand(count <= budget, "chat exceeded its requested new-token budget")
        prompt = reply["prompt_tokens"]
        demand(type(prompt) is int and prompt > 0, "chat has no observed prompt-token count")
        demand(isinstance(tokens, list) and len(tokens) <= count
               and all(type(token) is int and 0 <= token < VOCAB_SIZE for token in tokens),
               "chat reported invalid streamed token IDs")
    tool = {"name": "get_part_price", "arguments": {"part_number": PART}}
    demand(call["tool_calls"] == [tool], "first turn did not invoke exactly the expected tool")
    demand(call["token_ids"] or not (call["text"] or call["thinking"]),
           "first reply without streamed token IDs must contain only the expected tool call")
    demand(all(reply["token_ids"] for reply in replies[1:]),
           "continuation, image and constrained replies must have streamed token IDs")
    # The frozen scenario enables thinking on the tool and image turns.
    demand(any((reply["thinking"] or "").strip() for reply in replies[:3]),
           "thinking-enabled turns emitted no reasoning")
    demand(CODE in continuation["text"] and not continuation["tool_calls"], "tool result was not consumed")
    demand(image["tool_calls"] == structured_reply["tool_calls"] == [], "tool calls appeared on a tools-disabled turn")
    image_reply = image["text"]
    demand(CODE in image_reply and re.search(r"\bfox\b", image_reply, re.I),
           "image turn did not identify the fox and recall the tool result")
    structured = json.loads(structured_reply["text"])
    demand(isinstance(structured, dict) and set(structured) == {"animal", "inventory_code", "status"}
           and type(structured["inventory_code"]) is int and structured["inventory_code"] == int(CODE)
           and structured["status"] == "verified" and isinstance(structured["animal"], str)
           and re.search(r"\bfox\b", structured["animal"], re.I) and not structured_reply["thinking"],
           "third turn did not meet its schema or continue the same chat")
    return {"thinking_tokens_observed": True, "tool_call": tool, "tool_result": int(CODE),
            "image_reply": image_reply, "constrained_reply": structured}


def vector(value: Any) -> list[float]:
    demand(isinstance(value, list) and len(value) == VOCAB_SIZE
           and all(type(item) in (int, float) and math.isfinite(item) for item in value),
           "missing or invalid full-vocabulary logits")
    return value


def metrics(left: list[float], right: list[float]) -> dict:
    demand(len(left) == len(right), "compared logit vectors have different vocabularies")
    errors = [abs(a - b) for a, b in zip(left, right)]
    return {"mean_abs_error": math.fsum(errors) / len(errors), "max_abs_error": max(errors),
            "rmse": math.sqrt(math.fsum(x * x for x in errors) / len(errors)),
            "top1_equal": max(range(len(left)), key=left.__getitem__) == max(range(len(right)), key=right.__getitem__)}


def delta(base: list[float], adapted: list[float]) -> list[float]:
    demand(len(base) == len(adapted), "base/adapted vocabularies differ")
    return [b - a for a, b in zip(base, adapted)]


def bind_sequence(reference: dict, measurement: dict) -> None:
    ids = reference["ids"]
    demand(bool(ids) and len(reference["positions"]) == 3 and all(len(p) == len(ids) for p in reference["positions"])
           and measurement["ids"] == ids and measurement["positions"] == reference["positions"],
           "runtime and independent reference used different token IDs or positions")


def reference_limits(reference: dict) -> dict:
    """Compute and freeze bounds on the independent producer before a native dispatch."""
    rules = fixture()["tolerance"]

    def bound(rounding: float) -> float:
        return rules["multiplier"] * max(rules["minimum_rounding_error"], rounding)

    result = {}
    for case in ("base", "adapted"):
        measured = metrics(vector(reference[case]["eager"]), vector(reference[case]["sdpa"]))
        rounding = measured["mean_abs_error"]
        result[case] = {"reference_rounding_mean_abs_error": rounding, "limit": bound(rounding)}
    oracle = delta(reference["base"]["sdpa"], reference["adapted"]["sdpa"])
    eager = delta(reference["base"]["eager"], reference["adapted"]["eager"])
    rounding = metrics(oracle, eager)["rmse"]
    result["adapter_delta"] = {"reference_rounding_rmse": rounding, "limit": bound(rounding)}
    return result


def native_effect(probe: dict, expected_sequence: dict) -> dict:
    for case in ("base", "adapted", "reloaded_base"):
        bind_sequence(expected_sequence, probe[case])
    base = vector(probe["base"]["logits"])
    adapted = vector(probe["adapted"]["logits"])
    restored = vector(probe["reloaded_base"]["logits"])
    effect = metrics(base, adapted)
    repeated = metrics(base, restored)
    demand(effect["rmse"] > repeated["rmse"], "adapter changed no logits beyond the unadapted repeat")
    return {"adapter_minus_base": effect, "unadapted_repeat": repeated}


def delta_correlation(left: list[float], right: list[float]) -> float:
    demand(len(left) == len(right), "adapter delta vectors have different vocabularies")
    denom = math.sqrt(math.fsum(a * a for a in left) * math.fsum(b * b for b in right))
    demand(denom > 0 and math.isfinite(denom), "non-finite or unobservable adapter delta")
    return math.fsum(a * b for a, b in zip(left, right)) / denom


def comparison(reference: dict, measured: dict) -> dict:
    bounds = reference_limits(reference)
    for case in ("base", "adapted"):
        bind_sequence(reference, measured[case])
        stats = metrics(vector(measured[case]["logits"]), vector(reference[case]["sdpa"]))
        bounds[case].update(metrics=stats, passed=stats["mean_abs_error"] <= bounds[case]["limit"])
    oracle_delta = delta(reference["base"]["sdpa"], reference["adapted"]["sdpa"])
    observed_delta = delta(measured["base"]["logits"], measured["adapted"]["logits"])
    zero = [0.] * len(oracle_delta)
    signal = metrics(oracle_delta, zero)["rmse"]
    observed_signal = metrics(observed_delta, zero)["rmse"]
    stats = metrics(observed_delta, oracle_delta)
    bounds["adapter_delta"].update(
        metrics=stats, observed_signal_rmse=observed_signal, reference_signal_rmse=signal,
        passed=signal > 0 and observed_signal > 0 and stats["rmse"] < signal
        and stats["rmse"] <= bounds["adapter_delta"]["limit"],
    )
    return bounds


def check_probes(probe: dict) -> None:
    demand(probe["adapter_digest"] == fixture()["adapter"]["digest"], "wrong loaded adapter")
    demand(bool(probe["base_tokens"]) and probe["reloaded_base_tokens"] == probe["base_tokens"]
           and probe["cold_decode_prefix_hits"] == [0, 0, 0], "unadapted reload or cold-request prefix behavior failed")
    adapted = probe["adapted_tokens"]
    demand(bool(adapted), "empty adapted output")
    path = probe["cache_and_draft"]
    prefix = path["prefix"]
    demand(prefix["cold_hit_tokens"] == 0 and prefix["warm_hit_tokens"] > 0
           and bool(prefix["cold_tokens"]) and prefix["cold_tokens"] == prefix["warm_tokens"],
           "adapted prefix cache was not reused with equivalent output")
    mtp = path["mtp"]
    demand(mtp["proposer"] == "mtp" and mtp["proposed_tokens"] > 0 and mtp["tokens"] == adapted,
           "the requested MTP did not draft with equivalent output")
    recovery = probe["recovery"]
    demand(recovery["request_refusal"] == "RequestResourceExhausted" and recovery["after_refusal"] == adapted
           and recovery["pre_cancel"] == "Canceled" and recovery["mid_stream_finish"] == "Cancelled"
           and 0 < len(recovery["partial_tokens"]) <= 3 and len(recovery["partial_tokens"]) < len(adapted)
           and adapted[:len(recovery["partial_tokens"])] == recovery["partial_tokens"]
           and recovery["after_cancellation"] == adapted,
           "adapted memory refusal or cancellation did not recover")


def request_budgets(record: dict) -> list:
    if record["backend"] == "candle":
        # The first small-card observation describes the free card before the separate load cap.
        return (record.get("admission_told_bytes") or [])[1:]
    return [request["admission_told_bytes"] for request in record.get("memory_requests", [])]


CUDA_PLACEMENT_FIELDS = ("token_embedding_on_host", "vision_encoder_loaded_at_the_end")


def check_cuda_placements(records: tuple[dict, dict], optimized: bool) -> None:
    demand(all(record.get("token_embedding_on_host") is True
               and type(record.get("vision_encoder_loaded_at_the_end")) is bool for record in records),
           "CUDA did not observe its host token embedding and vision encoder placement")
    if optimized:
        demand(all(record["vision_encoder_loaded_at_the_end"] is False for record in records),
               "CUDA optimized endpoint retained the vision encoder")


def verify_cuda_vision_pressure(record: dict, run: dict) -> None:
    probes = record.get("vision_admission_probes")
    demand(isinstance(probes, list) and len(probes) == 2 and all(isinstance(probe, dict) for probe in probes),
           "CUDA pressure must witness the image and constrained requests")
    card = run.get("card", {})
    cap = record["physical_admission_cap_bytes"]
    budgets = record["admission_told_bytes"]
    demand(type(run.get("returncode")) is int and run["returncode"] == 0 and run.get("timeout") is False
           and type(cap) is int and type(card.get("told_bytes")) is int and 0 < cap == card["told_bytes"]
           and isinstance(budgets, list) and len(budgets) == 5 and budgets[0] == cap,
           "CUDA pressure must use the existing physical card guard")
    for index, probe in zip((2, 3), probes):
        demand(type(probe.get("request_index")) is int and probe["request_index"] == index
               and type(probe.get("probe_available_bytes")) is int and probe["probe_available_bytes"] == 1
               and probe.get("probe_error") == "request_resource_exhausted"
               and type(probe.get("probe_stream_events")) is int and probe["probe_stream_events"] == 0,
               "CUDA pressure must first refuse each request at one byte before streaming")
        required, residual, settled = (probe.get(key) for key in
                                       ("required_bytes", "physical_residual_bytes", "settled_tensor_bytes"))
        demand(all(type(value) is int for value in (required, residual, settled))
               and 1 < required <= residual <= cap and 0 < settled and residual + settled == cap
               and budgets[index + 1] == required,
               "CUDA pressure request did not run at the admitted bytes within the physical card guard")
        before, refused = probe.get("vision_loaded_before_probe"), probe.get("vision_loaded_after_probe")
        demand(type(before) is bool and refused is before and probe.get("vision_loaded_after_request") is False,
               "CUDA pressure must leave vision unchanged on refusal and release it after admitted generation")


def observed_memory(record: dict, run: dict) -> dict:
    def value(name: str) -> int:
        number = record[name]
        demand(type(number) is int and number >= 0, f"missing native memory observation: {name}")
        return number
    replies = [r for c in record["conversations"] for r in c["replies"]]
    peaks = [r["sample"]["peak_memory_bytes"] for r in replies]
    demand(bool(peaks) and all(type(peak) is int and peak > 0 for peak in peaks), "missing request memory readings")
    before = value("device_bytes_before_load")
    placement = {name: record[name] for name in CUDA_PLACEMENT_FIELDS} if record["backend"] == "candle" else {}
    if "vision_admission_probes" in record:
        placement["vision_admission_probes"] = record["vision_admission_probes"]
    budget = scenario()["conversations"][0]["max_new_tokens"]
    return {
        "before_load_bytes": before,
        "after_load_bytes": value("device_bytes_after_load"),
        "load_peak_bytes": value("device_bytes_load_peak"),
        "conversation_peak_bytes": max(peaks),
        "load_estimate": record["load_estimate"],
        "load_admission_cap_bytes": record["load_admission_cap_bytes"],
        "physical_admission_cap_bytes": record["physical_admission_cap_bytes"],
        "requests_available_bytes": request_budgets(record),
        "mtp_head_loaded": "mtp" in record["proposers"],
        "prefix_cache_budget_bytes": record["load"]["prefix_cache_bytes"],
        "cuda_graphs": record["load"].get("cuda_graphs"),
        "requests": [
            {"turn": reply["turn"], "round": reply["round"], "max_new_tokens": budget}
            for reply in replies
        ],
        "observed_requests": [
            {"turn": reply["turn"], "round": reply["round"],
             "prompt_tokens": reply["prompt_tokens"], "generated_tokens": reply["sample"]["generated_tokens"]}
            for reply in replies
        ],
        "device": run.get("device") or record.get("metal_device"),
        "whole_process_guard": {key: run[key] for key in ("card", "mac", "windows_memory", "guard") if key in run},
        "scope": "Allocator readings cover this load and its conversation; the external guard covers all phases.",
    } | placement


def verified_reference(reference: dict, commit: str) -> None:
    data = fixture()
    demand(reference["schema_version"] == 1 and reference["source_sha"] == commit,
           "independent reference was produced by a different qualification source")
    demand(reference["adapter_digest"] == data["adapter"]["digest"] and reference["base_identity"] == data["base"]
           and reference["dtype"] == "bfloat16" and reference["versions"] == data["reference_versions"],
           "independent reference model, adapter, dtype or PEFT revision differs")
    require_run(reference["run_id"])
    require_run(reference["run_attempt"])
    demand(reference["tolerance"] == reference_limits(reference),
           "independent numeric tolerance does not reproduce from its frozen comparison")
    expected = asset_inventory(source("candle", "bf16"))
    assets = reference["assets"]
    demand(set(assets) == set(expected) and all(
        assets[name]["status"] == "hub_content_verified" and assets[name]["files"] == asset["files"]
        and SHA256.fullmatch(assets[name]["hub_manifest_sha256"])
        and all(assets[name][key] == value for key, value in asset["pin"].items())
        for name, asset in expected.items()), "reference asset provenance differs from official model or adapter")
    verify_loaded_paths(reference["execution"]["argv"], assets, reference=True)
    device = reference["execution"]["device"]
    demand(all(device.get(key) for key in ("name", "uuid", "driver", "total_mib", "compute_capability")),
           "missing independent reference device and driver provenance")


def anchor_memory(base: dict, adapted: dict, run: dict, optimized: bool) -> dict:
    records = (base, adapted)
    for record in records:
        load_report = record["load"]
        if optimized:
            load_cap, physical_cap = record["load_admission_cap_bytes"], record["physical_admission_cap_bytes"]
            field = "required_bytes" if record["backend"] == "mlx" else "device_required_bytes"
            full = record["load_estimate"][field]
            demand(type(load_cap) is int and type(physical_cap) is int and 0 < load_cap <= physical_cap
                   and load_cap < full, "missing distinct load-only budget and physical request guard")
            available = request_budgets(record)
            completed = sum(len(c["replies"]) for c in record["conversations"])
            demand(len(available) == completed and completed > 0
                   and all(type(value) is int and 0 < value <= physical_cap for value in available),
                   "missing request-time operational memory scope")
            demand("mtp" not in record["proposers"] and load_report["prefix_cache_bytes"] == 0
                   and any(reason.startswith("mtp: no room for the head") for reason in load_report["fallbacks"]),
                   "optimized endpoint did not omit MTP by admission and disable the prefix cache")
        else:
            demand("mtp" in record["proposers"], "resident endpoint must load the native MTP head")
    capacity = None
    if optimized:
        # Use the same physical enforcement as the existing Qwen 4 acceptance route. The
        # external sampler observes the whole job. The native receipts retain per-phase samples.
        from scripts.release import qwen4_acceptance as acceptance
        checks = []

        def expect(name, passed, observed):
            checks.append({"check": name, "passed": bool(passed), "observed": observed})

        if "card" in run:
            capacity = acceptance.check_card(adapted, run, {}, checks, expect)
        elif "mac" in run:
            capacity = [acceptance.check_mac(record, run, {}, checks, expect) for record in records]
        demand(capacity is not None and checks and all(row["passed"] for row in checks),
               f"optimized endpoint capacity was not observed under the physical guard: {checks}")
    return {
        "endpoint": "fully_optimized" if optimized else "resident_or_mandatorily_staged",
        "evidence": "measured",
        "mode": "native MTP omitted by load-only admission, prefix cache disabled" if optimized
                else "native MTP loaded, default prefix budget retained",
        "fixed_placement": ["lookup table on disk"] if adapted["backend"] == "mlx"
                           else ["lookup table on disk", "token embedding on host", "vision tower staged"],
        "capacity": capacity,
        "base": observed_memory(base, run),
        "adapted": observed_memory(adapted, run),
    }


def numerical_execution(route: str, base: dict, adapted: dict, run: dict) -> dict:
    demand(base["load"].get("cuda_graphs") == adapted["load"].get("cuda_graphs"),
           "base and adapted CUDA graph settings differ")
    if route == "candle":
        identity = {key: run["device"][key] for key in ("name", "driver", "total_mib", "compute_capability")}
        demand(all(identity.values()) and re.fullmatch(r"[0-9]+\.[0-9]+", identity["compute_capability"]),
               "missing actual CUDA device class, driver or compute capability")
        controls = run["engine_controls"]
        demand(set(controls) == set(CUDA_SWITCHES) and controls["CANDLE_LLM_DEVICE"] in (None, "", "auto"),
               "Candle device or engine controls are missing")
        result = {"hardware": identity, "controls": controls, "device_uuid": run["device"]["uuid"]}
    else:
        identity = run["metal_host"]
        demand(all(identity.get(key) for key in ("model", "soc", "os_build")) and
               base["metal_device"] == adapted["metal_device"] and adapted["metal_device"]["active_stream"] == "mlx-metal",
               "missing actual Metal stream, device class or system build")
        demand(base["mlx_switches"] == adapted["mlx_switches"]
               and set(adapted["mlx_switches"]) == {"gdn", "pipelining", "device_sampler", "fused_rotation"},
               "MLX engine settings differ")
        result = {"hardware": identity | adapted["metal_device"], "controls": adapted["mlx_switches"]}
    return result | {"graph_setting": adapted["load"].get("cuda_graphs"), "backend": route}


def same_numerics(left: dict, right: dict) -> bool:
    # Matched physical card model, memory, compute capability, and driver are interchangeable.
    return {key: value for key, value in left.items() if key != "device_uuid"} == {
        key: value for key, value in right.items() if key != "device_uuid"}


def receipt_inputs(output: Path) -> tuple[dict, dict, dict, dict, dict, list[Path]]:
    plan_file = output / "plan.json"
    plan = load(plan_file)
    route, tier = plan["lora"]["route"], plan["lora"]["mode"]
    optimized = plan["lora"]["optimized_anchor"]
    demand(route in BACKENDS and tier in TIERS, "native model identity must contain a known backend and tier")
    run_file = output / "run.json"
    run = load(run_file)
    commit = run["commit"]
    demand(isinstance(commit, str) and SHA.fullmatch(commit) and run["returncode"] == 0,
           "native run failed or has no exact dispatch revision")
    require_run(run["run_id"])
    require_run(run["run_attempt"])
    record_file, base_file = output / "record.json", output / "lora-base-record.json"
    record, base = load(record_file), load(base_file)
    row = source(route, tier)
    scenario_path = output / "scenario.json"
    demand(plan["model"] == hub(row) and plan["lora"]["base_pin"] == plan["model"]
           and plan["scenario_sha256"] == sha256(scenario_path) and load(scenario_path) == scenario(),
           "native model or scenario differs from the official qualification inputs")
    assets = stage_receipts(output, plan, row, verify_payload=False)
    verify_loaded_paths(run["argv"], assets, reference=False)
    digest = fixture()["adapter"]["digest"]
    demand(record["backend"] == base["backend"] == route
           and base["adapter_digest"] is None and record["adapter_digest"] == digest,
           "observed backend or load identity does not match the plan")
    demand((route == "mlx" and bool(record.get("metal_device")) and bool(run.get("guard")))
           or (route == "candle" and bool(run.get("device")) and run["windows_memory"]["samples"] > 0),
           "native accelerator and external guard readings were not observed")
    if route == "candle":
        check_cuda_placements((base, record), optimized)
    if any("vision_admission_probes" in observed for observed in (base, record)):
        demand(route == "candle" and optimized is True, "vision pressure is restricted to the CUDA optimized endpoint")
        for observed in (base, record):
            verify_cuda_vision_pressure(observed, run)
    receipt = {
        "schema_version": 1,
        "source_sha": commit,
        "backend": route,
        "tier": tier,
        "base": {key: row[key] for key in ("repository", "revision", "subfolder", "source")},
        "adapter_digest": digest,
        "run_id": run["run_id"],
        "run_attempt": run["run_attempt"],
        "memory": anchor_memory(base, record, run, optimized),
        "numerical_execution": numerical_execution(route, base, record, run),
    }
    stage_folder = output if (output / "hub-snapshots-receipt.json").is_file() else output.parent
    paths = [plan_file, run_file, base_file, record_file, scenario_path, stage_folder / "hub-snapshots-receipt.json",
             stage_folder / "lora-verified-assets.json"]
    return plan, run, base, record, receipt, paths


def make_receipt(output: Path) -> dict:
    plan, _, base, record, receipt, paths = receipt_inputs(output)
    base_chat = check_chat(base)
    if plan["lora"]["optimized_anchor"]:
        adapted_chat = check_chat(record)
        return receipt | {"chat": adapted_chat, "base_chat": base_chat,
                          "file_sha256": {path.name: sha256(path) for path in paths}}

    reference_file = output / "reference/lora-reference.json"
    if not reference_file.is_file():
        reference_file = output.parent / "reference/lora-reference.json"
    reference = load(reference_file)
    verified_reference(reference, receipt["source_sha"])
    demand(reference["run_id"] == plan["reference_run"], "downloaded reference does not match its requested run")
    probe_file = output / "lora-probe.json"
    probe = load(probe_file)
    chat = check_chat(record)
    check_probes(probe)
    batch = probe["batch"]
    demand(batch["expected"][0] == probe["adapted_tokens"] and all(batch["expected"])
           and batch["expected"] == batch["tokens"], "adapted batching differs from individual requests")
    effect = native_effect(probe, reference)
    parity = comparison(reference, probe) if receipt["tier"] == "bf16" else None
    if parity is not None:
        demand(all(row["passed"] for row in parity.values()), f"BF16 PEFT comparison failed: {parity}")
    return receipt | {
        "reference": {"run_id": reference["run_id"], "run_attempt": reference["run_attempt"],
                      "sha256": sha256(reference_file)},
        "file_sha256": {path.name: sha256(path) for path in paths + [probe_file]},
        "bf16_peft": parity,
        "adapter_effect": effect,
        "chat": chat,
        "base_chat": base_chat,
        "runtime_checks": {"prefix": probe["cache_and_draft"]["prefix"],
                           "mtp": probe["cache_and_draft"]["mtp"],
                           "batch": batch,
                           "recovery": probe["recovery"],
                           "base_reloaded_tokens": probe["reloaded_base_tokens"]},
    }


def summarize(output: Path) -> bool:
    result = make_receipt(output)
    dump(output / "lora-receipt.json", result)
    print(f"Accepted Qwen 4 LoRA  {result['backend']}/{result['tier']} "
          f"with official weights and adapter {result['adapter_digest']}")
    return True


def require_run(value: Any) -> None:
    demand(isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value), "invalid GitHub run/attempt identity")


def require_artifact(identity: dict) -> dict:
    demand(set(identity) == {"run_id", "run_attempt", "artifact_id", "artifact_sha256"},
           "supply the immutable GitHub run attempt, artifact ID and digest")
    for field in ("run_id", "run_attempt", "artifact_id"):
        require_run(identity[field])
    demand(SHA256.fullmatch(identity["artifact_sha256"]), "invalid GitHub artifact SHA-256")
    return identity | {"url": f"https://github.com/SceneWorks/inference/actions/runs/{identity['run_id']}"
                              f"/artifacts/{identity['artifact_id']}"}


QWEN4_WORKFLOW = ".github/workflows/real-weights.yml"
REGISTERED_WORKFLOW = ".github/workflows/model-inference-proofs.yml"


def github_api(resource: str) -> dict:
    return json.loads(subprocess.check_output(
        ["gh", "api", f"repos/SceneWorks/inference/{resource}"], cwd=ROOT, timeout=30))

# These observations come from the frozen SW-F395 dispatch. Only the verifier
# and release-side guide and consumer checks can differ at publication.
VERIFIER_REPLAY_SOURCE = "fa2eebcdd158fd58be3432f826e79021974b9f19"
VERIFIER_REPLAY_PATHS = {
    "docs/guide/qwen4-lora-serving.md",
    "scripts/release/qwen4_lora.py",
    "scripts/release/qwen4_runtime_consumer.py",
    "scripts/tests/test_qwen4_lora.py",
    "scripts/tests/test_resolve_snapshot_paths.py",
}
VERIFIER_REPLAY_SCOPE = "qwen4-verifier-only"
CUDA_PRESSURE_SCOPE = "qwen4-verifier-and-cuda-anchor"
CUDA_PRESSURE_OBSERVATION_SOURCE = "b721608f1b1a5ddad45abdb3ef01f4feda0623d9"
CUDA_PRESSURE_REPLAY_PATHS = {
    "docs/guide/qwen4-lora-serving.md", "scripts/release/qwen4_lora.py", "scripts/tests/test_qwen4_lora.py",
}
CUDA_PRESSURE_PROOF_BLOBS = {
    "crates/contracts/core-llm/core-llm-testkit/src/conversations.rs": "5c93fececda5991ada3804fe3fb19ec7886f191f",
    "crates/llm/candle-llm/examples/run_conversations.rs": "1ca65a7c1fd30a9fbad8e9f0c2a6a4916eea6cd6",
}
QWEN4_PROFILES = {"mlx": "qwen4-mlx", "candle": "qwen4-cuda"}
QWEN4_JOBS = {
    "qwen4-mlx": "qwen4 / Qwen4-35B-A3B acceptance (MLX)",
    "qwen4-cuda": "qwen4 / Qwen4-35B-A3B acceptance (Candle/CUDA)",
}
QWEN4_BUILD_STEP = "Build, play the conversations and check the record"
QWEN4_UPLOAD_STEP = "Keep the Qwen4 acceptance record"
VISIBLE_TOKEN_ERROR = "chat did not generate every turn"
FIRST_TURN_THINKING_ERROR = "first turn did not think and invoke the expected tool"
CUDA_PLACEMENT_ERROR = "CUDA did not report its mandatory staged placements"
VERIFIER_REPLAY_ERRORS = {VISIBLE_TOKEN_ERROR, FIRST_TURN_THINKING_ERROR, CUDA_PLACEMENT_ERROR}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").rstrip("\n")


def matrix_decisions(node: ast.FunctionDef) -> list[ast.AST]:
    # Replay changes ingress and adds one stricter prompt check. Preserve the
    # original row, numerical and registered-proof decisions.
    replay_metadata = {ast.dump(statement) for statement in ast.parse(
        'verifier.source(source_sha)\nclosure = verifier.source(source_sha)\n'
        'verifier_replay = closure["scope"] == VERIFIER_REPLAY_SCOPE\n'
        'verifier_replay = closure["scope"] in (VERIFIER_REPLAY_SCOPE, CUDA_PRESSURE_SCOPE)\n').body}
    initial_prompt_check = ast.dump(ast.parse(
        'demand(result["memory"][case]["observed_requests"][0]["prompt_tokens"] == '
        'low["memory"][case]["observed_requests"][0]["prompt_tokens"], '
        'f"memory endpoints used different initial prompt-token counts in {backend}/{tier}/{case}")').body[0])
    for loop in ast.walk(node):
        if isinstance(loop, ast.For):
            loop.body = [statement for statement in loop.body if ast.dump(statement) != initial_prompt_check]
    loop_index = next(index for index, statement in enumerate(node.body) if isinstance(statement, ast.For))
    preflight = [statement for statement in node.body[:loop_index] if ast.dump(statement) not in replay_metadata]
    native_loop = node.body[loop_index]
    first_check = next(index for index, statement in enumerate(native_loop.body) if isinstance(statement, ast.If))
    result = node.body[-1]
    demand(isinstance(result, ast.Return) and isinstance(result.value, ast.Dict), "invalid matrix output contract")
    fields = ast.Dict(keys=[], values=[])
    for key, value in zip(result.value.keys, result.value.values):
        if not (isinstance(key, ast.Constant) and key.value == "source_closure"):
            fields.keys.append(key)
            fields.values.append(value)
    return [*preflight, *native_loop.body[first_check:], *node.body[loop_index + 1:-1], fields]


def producer_contract(source_code: str) -> list[str]:
    # Preserve all frozen module declarations except the reviewed receipt and
    # publication verifier edits. Comparing parsed source ignores formatting.
    verifier_functions = {
        "check_chat", "observed_memory", "receipt_inputs", "require_bound_native", "check_published_source",
        "check_cuda_placements", "git", "source_closure", "matrix_decisions", "producer_contract", "actions_jobs",
        "actions_job_errors", "failed_verifier_job", "legacy_chat_error", "matches_legacy_receipt",
        "verify_cuda_vision_pressure", "native_source",
        "changed_paths", "pressure_source_closure",
    }
    verifier_constants = {
        "CUDA_PLACEMENT_FIELDS", "VERIFIER_REPLAY_SOURCE", "VERIFIER_REPLAY_PATHS", "VERIFIER_REPLAY_SCOPE",
        "QWEN4_PROFILES", "QWEN4_JOBS", "QWEN4_BUILD_STEP", "QWEN4_UPLOAD_STEP", "VISIBLE_TOKEN_ERROR",
        "FIRST_TURN_THINKING_ERROR", "CUDA_PLACEMENT_ERROR", "VERIFIER_REPLAY_ERRORS",
        "CUDA_PRESSURE_SCOPE", "CUDA_PRESSURE_PROOF_BLOBS",
        "CUDA_PRESSURE_OBSERVATION_SOURCE", "CUDA_PRESSURE_REPLAY_PATHS",
    }
    nodes = []
    seen = set()
    for node in ast.parse(source_code).body:
        if isinstance(node, ast.FunctionDef) and node.name == "matrix":
            nodes.extend(matrix_decisions(node))
        elif isinstance(node, ast.FunctionDef) and node.name in verifier_functions:
            demand(node.name not in seen, f"duplicate verifier declaration: {node.name}")
            seen.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name == "LiveProofs":
            demand(node.name not in seen, f"duplicate verifier declaration: {node.name}")
            seen.add(node.name)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in verifier_constants):
            name = node.targets[0].id
            demand(name not in seen, f"duplicate verifier declaration: {name}")
            seen.add(name)
        elif ast.dump(node) != ast.dump(ast.Import(names=[ast.alias(name="ast")])):
            nodes.append(node)
    return [ast.dump(node) for node in nodes]


def changed_paths(observed: str, candidate: str) -> list[str]:
    return sorted(filter(None, git("diff", "--name-only", "--no-renames", "-z", observed, candidate, "--").split("\0")))


def pressure_source_closure(candidate: str) -> dict:
    observed = CUDA_PRESSURE_OBSERVATION_SOURCE
    demand(git("merge-base", observed, candidate) == observed,
           "candidate does not descend from the pinned CUDA pressure observation source")
    changed = changed_paths(observed, candidate)
    demand(set(changed) <= CUDA_PRESSURE_REPLAY_PATHS,
           f"candidate changed files outside the approved CUDA pressure replay paths: {changed}")
    proof_paths = CUDA_PRESSURE_PROOF_BLOBS.keys()
    expected_blobs = list(CUDA_PRESSURE_PROOF_BLOBS.values())
    for source_sha in (observed, candidate):
        actual_blobs = git("rev-parse", *(f"{source_sha}:{path}" for path in proof_paths)).splitlines()
        demand(actual_blobs == expected_blobs, "CUDA pressure proof files differ from the reviewed Git blobs")
    return {"source_sha": observed, "source_tree": git("rev-parse", f"{observed}^{{tree}}"), "changed_paths": changed}


def source_closure(observed: str, candidate: str) -> dict:
    demand(SHA.fullmatch(observed) and SHA.fullmatch(candidate), "invalid qualification or candidate source")
    observed_tree, publication_tree = git("rev-parse", f"{observed}^{{tree}}", f"{candidate}^{{tree}}").splitlines()
    changed = []
    scope = "exact-tree"
    pressure_observation = None
    if observed_tree != publication_tree:
        demand(observed == VERIFIER_REPLAY_SOURCE and git("merge-base", observed, candidate) == observed,
               "candidate source differs from what was measured outside the reviewed verifier replay ancestry")
        changed = changed_paths(observed, candidate)
        proof_paths = CUDA_PRESSURE_PROOF_BLOBS.keys()
        demand(changed and set(changed) <= VERIFIER_REPLAY_PATHS | proof_paths,
               f"candidate source differs from what was measured outside the approved verifier paths: {changed}")
        pressure_paths = set(changed) & proof_paths
        if pressure_paths:
            demand(pressure_paths == proof_paths, "candidate CUDA pressure source must contain both reviewed proof paths")
            pressure_observation = pressure_source_closure(candidate)
        verifier = "scripts/release/qwen4_lora.py"
        if verifier in changed:
            demand(producer_contract(git("show", f"{observed}:{verifier}"))
                   == producer_contract(git("show", f"{candidate}:{verifier}")),
                   "candidate source changed the frozen Qwen 4 producer or numerical contract")
        scope = CUDA_PRESSURE_SCOPE if pressure_paths else VERIFIER_REPLAY_SCOPE
    return {"scope": scope, "observed_source_sha": observed, "observed_tree": observed_tree,
            "candidate_source_sha": candidate, "publication_tree": publication_tree, "changed_paths": changed,
            **({"pressure_observation": pressure_observation} if pressure_observation else {})}


def actions_jobs(run_id: int, attempt: int) -> list[dict]:
    endpoint = f"actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100"
    page = github_api(endpoint + "&page=1")
    jobs = page["jobs"]
    for index in range(2, (page["total_count"] + 99) // 100 + 1):
        jobs += github_api(endpoint + f"&page={index}")["jobs"]
    demand(len(jobs) == page["total_count"] and len({job["id"] for job in jobs}) == len(jobs),
           "GitHub job inventory is incomplete")
    return jobs


def actions_job_errors(job_id: int) -> tuple[list[str], str]:
    raw = subprocess.check_output(["gh", "api", f"repos/SceneWorks/inference/actions/jobs/{job_id}/logs",
                                   "--allow-escape-sequences"], cwd=ROOT, timeout=60)
    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw.decode("utf-8"))
    errors = re.findall(r"^\S+ ##\[error\]([^\r\n]+)\r?$", clean, flags=re.M)
    return errors, hashlib.sha256(raw).hexdigest()


def failed_verifier_job(run_id: int, attempt: int, profile: str) -> dict:
    failed = [job for job in actions_jobs(run_id, attempt) if job["conclusion"] not in ("success", "skipped")]
    demand(len(failed) == 1 and failed[0]["name"] == QWEN4_JOBS.get(profile)
           and failed[0]["conclusion"] == "failure", "workflow did not fail solely in the Qwen 4 acceptance job")
    job = failed[0]
    failed_steps = [step for step in job["steps"] if step["conclusion"] not in ("success", "skipped")]
    demand([step["name"] for step in failed_steps] == [QWEN4_BUILD_STEP]
           and failed_steps[0]["conclusion"] == "failure"
           and any(step["name"] == QWEN4_UPLOAD_STEP and step["conclusion"] == "success" for step in job["steps"]),
           "workflow did not fail solely in the Qwen 4 build/play/check step with a successful upload")
    errors, logs_sha = actions_job_errors(job["id"])
    verifier_errors = [error for error in errors if error != "Process completed with exit code 1."]
    demand(len(verifier_errors) == 1 and verifier_errors[0] in VERIFIER_REPLAY_ERRORS,
           "failed step did not report only a known verifier error")
    return {"github_conclusion": "failure", "verification": "replayed_legacy_verifier_failure",
            "job_id": job["id"], "failed_step": QWEN4_BUILD_STEP,
            "legacy_error": verifier_errors[0], "job_logs_sha256": logs_sha}


class LiveProofs:
    """Authenticate the read-only GitHub run and artifact records before accepting receipts."""

    def source(self, source_sha: str) -> dict:
        demand(not git("status", "--porcelain=v1", "--untracked-files=all"),
               "qualification verifier checkout must be clean")
        return source_closure(source_sha, git("rev-parse", "HEAD"))

    def artifact(self, identity: dict, archive: Path, source_sha: str, workflow: str, name: str,
                 *, replay_profile: str | None = None) -> dict:
        run_id, attempt, artifact_id = (int(identity[key]) for key in ("run_id", "run_attempt", "artifact_id"))
        run = github_api(f"actions/runs/{run_id}/attempts/{attempt}")
        artifact = github_api(f"actions/artifacts/{artifact_id}")
        demand((run["id"], run["run_attempt"], run["head_sha"], run["path"], run["event"],
                run["status"]) == (run_id, attempt, source_sha, workflow, "workflow_dispatch", "completed"),
               f"GitHub did not attest an accepted run attempt on the exact qualification source: {run_id}")
        parent = artifact["workflow_run"]
        demand((artifact["id"], artifact["name"], artifact["digest"], artifact["size_in_bytes"],
                artifact["expired"], parent["id"], parent["head_sha"]) ==
               (artifact_id, name, "sha256:" + identity["artifact_sha256"], archive.stat().st_size,
                False, run_id, source_sha), f"GitHub did not attest the exact Actions artifact: {artifact_id}")
        if run["conclusion"] == "success":
            return {"github_conclusion": "success", "verification": "archived_workflow_receipt"}
        demand(run["conclusion"] == "failure" and source_sha == VERIFIER_REPLAY_SOURCE
               and workflow == QWEN4_WORKFLOW and replay_profile in QWEN4_JOBS
               and name == f"{replay_profile}-{source_sha}-{run_id}-{attempt}",
               f"GitHub did not attest an accepted run attempt on the exact qualification source: {run_id}")
        return failed_verifier_job(run_id, attempt, replay_profile)

    def registered(self, directory: Path, staging: Path, request: dict, source_sha: str,
                   name: str, lane: str) -> None:
        from scripts.ci import model_inference_proofs as proofs

        value = proofs.request(json.dumps(request), lane)
        rows = proofs.select(proofs.load_registry(proofs.REGISTRY_PATH), value["selection"], lane,
                             value.get("configuration"))
        demand([proofs.identity(row) for row in rows] == [name], "registered declaration selected different cases")
        report = proofs.verify_artifacts(directory, staging, value, source_sha, rows, lane)
        demand(report["accepted_model_run"] is True, f"registered native proof was not accepted: {name}")


def archive_path(root: Path, entry: dict) -> Path:
    return (root / entry["archive"]).resolve()


def verified_archive(entry: dict, root: Path, destination: Path) -> tuple[Path, dict]:
    identity = require_artifact(entry["artifact"])
    archive = archive_path(root, entry)
    demand(archive.is_relative_to(root) and sha256(archive) == identity["artifact_sha256"],
           "downloaded ZIP does not match its GitHub artifact SHA-256")
    with zipfile.ZipFile(archive) as contents:
        names = [PurePosixPath(item.filename) for item in contents.infolist()]
        demand(len(names) == len(set(names)) and all(not path.is_absolute() and ".." not in path.parts
               and "\\" not in str(path) and ":" not in str(path) for path in names), "artifact ZIP paths are not relative and unique")
        contents.extractall(destination)
    directory = (destination / entry.get("directory", ".")).resolve()
    demand(directory.is_relative_to(destination.resolve()), "unsafe evidence subdirectory")
    return directory, identity


def legacy_chat_error(record: dict) -> str | None:
    # check_chat already revalidated the frozen scenario, tool, result, image and JSON.
    replies = next(case["replies"] for case in record["conversations"] if case["id"] == "adapted-chat")
    empty = [reply for reply in replies if not reply["token_ids"]]
    if empty:
        expected_tool = {"name": "get_part_price", "arguments": {"part_number": PART}}
        demand(all(reply["turn"] == 0 and expected_tool in reply["tool_calls"] for reply in empty),
               "missing legacy visible tokens are not an expected tool-only reply")
        return VISIBLE_TOKEN_ERROR
    if not any(reply["thinking"] for reply in replies if reply["turn"] == 0):
        return FIRST_TURN_THINKING_ERROR
    return None


def matches_legacy_receipt(expected: dict, actual: dict, directory: Path) -> bool:
    observed = actual["source_sha"]
    if observed not in (VERIFIER_REPLAY_SOURCE, CUDA_PRESSURE_OBSERVATION_SOURCE):
        return False
    for case, filename in (("base", "lora-base-record.json"), ("adapted", "record.json")):
        raw = load(directory / filename)
        archived = expected["memory"][case]
        current = actual["memory"][case]
        original = current["observed_requests"]
        if observed == VERIFIER_REPLAY_SOURCE:
            visible_counts = [len(reply["token_ids"]) for conversation in raw["conversations"]
                              for reply in conversation["replies"]]
            original = [request | {"generated_tokens": count}
                        for request, count in zip(original, visible_counts, strict=True)]
        if ("observed_requests" in archived or archived["requests"] != original
                or any(type(value) is not int for request in archived["requests"] for value in request.values())):
            return False
        archived["requests"] = current["requests"]
        archived["observed_requests"] = current["observed_requests"]
        if actual["backend"] == "candle" and observed == VERIFIER_REPLAY_SOURCE:
            for name in CUDA_PLACEMENT_FIELDS:
                if name not in archived:
                    archived[name] = raw[name]
    return expected == actual


def require_bound_native(directory: Path, identity: dict, source_sha: str, disposition: dict,
                         *, verifier_replay: bool, pressure_required: bool = False) -> dict:
    actual = make_receipt(directory)
    demand(actual["source_sha"] == source_sha
           and actual["run_id"] == identity["run_id"] and actual["run_attempt"] == identity["run_attempt"],
           "native evidence is from a different source or run attempt")
    memory = actual.get("memory", {})
    pressure_witnesses = tuple("vision_admission_probes" in memory.get(case, {}) for case in ("base", "adapted"))
    if pressure_required:
        demand(disposition["github_conclusion"] == "success" and actual["backend"] == "candle"
               and memory.get("endpoint") == "fully_optimized" and all(pressure_witnesses),
               "candidate CUDA optimized observation needs both pressure receipts and a successful workflow")
        disposition = disposition | {"verification": "native_cuda_pressure_on_publication_source"}
    else:
        demand(not any(pressure_witnesses), "CUDA pressure evidence is restricted to fresh optimized CUDA observations")
    path = directory / "lora-receipt.json"
    if disposition["github_conclusion"] == "success":
        expected = load(path)
        if expected != actual:
            pressure_replay = pressure_required and source_sha == CUDA_PRESSURE_OBSERVATION_SOURCE
            frozen_replay = verifier_replay and source_sha == VERIFIER_REPLAY_SOURCE
            demand((pressure_replay or frozen_replay) and matches_legacy_receipt(expected, actual, directory),
                   "native receipt does not reproduce")
            verification = "replayed_native_cuda_pressure" if pressure_replay else "replayed_archived_observations"
            disposition = disposition | {"verification": verification}
    else:
        demand(verifier_replay and disposition["verification"] == "replayed_legacy_verifier_failure" and not path.exists(),
               "an unknown failed native workflow cannot supply qualification evidence")
        run = load(directory / "run.json")
        guard_exited = (type(run["guard"]["exit"]) is int and run["guard"]["exit"] == 0
                        if actual["backend"] == "mlx" else run.get("timeout") is False)
        demand(type(run["returncode"]) is int and run["returncode"] == 0 and guard_exited,
               "native process and its guard must both have exited successfully")
        base, adapted = load(directory / "lora-base-record.json"), load(directory / "record.json")
        if (actual["backend"] == "candle" and actual["memory"]["endpoint"] == "resident_or_mandatorily_staged"
                and any(record["vision_encoder_loaded_at_the_end"] is True for record in (base, adapted))):
            error = CUDA_PLACEMENT_ERROR
        else:
            error = legacy_chat_error(base) or legacy_chat_error(adapted)
        demand(error is not None and error == disposition["legacy_error"],
               "native records do not reproduce the authenticated legacy verifier error")
    return actual | {"observation": disposition}


def registered_proof(directory: Path, artifact: dict, name: str, source_sha: str) -> dict:
    proof = load(directory / "receipt.json")
    bindings = proof["selected_bindings"]
    demand(proof["accepted"] is True and proof["source"]["revision"] == source_sha
           and proof["completed"] == 1 and bindings == [name],
           f"registered proof did not run exactly {name} on qualification source")
    expected_devices = REGISTERED_DEVICES[name]
    cases = proof["cases"]
    actual_devices = cases[0].get("actual_devices") if len(cases) == 1 else None
    demand(isinstance(actual_devices, list) and all(isinstance(device, str) for device in actual_devices)
           and sorted(actual_devices) == list(expected_devices) and cases[0]["accepted"] is True,
           f"registered proof {name} expected device witnesses {', '.join(expected_devices)}")
    device = "mlx-metal" if "mlx-metal" in expected_devices else "candle-cuda"
    return {"case": name, "device": device, "actual_devices": sorted(actual_devices), "artifact": artifact,
            "source_sha": proof["source"]["revision"], "source_tree": proof["source"]["tree"],
            "receipt_sha256": sha256(directory / "receipt.json")}


def native_source(directory: Path, source_sha: str, closure: dict) -> tuple[str, str, bool]:
    observed = load(directory / "run.json")["commit"]
    plan = load(directory / "plan.json")["lora"]
    route = plan["route"]
    cuda_optimized = route == "candle" and plan["optimized_anchor"] is True
    pressure_observation = closure.get("pressure_observation", {})
    demand(observed == source_sha or (cuda_optimized and closure["scope"] == CUDA_PRESSURE_SCOPE
           and (observed == closure["candidate_source_sha"]
                or observed == pressure_observation.get("source_sha") == CUDA_PRESSURE_OBSERVATION_SOURCE)),
           "only the exact publication candidate can supply a fresh CUDA optimized observation")
    return route, observed, cuda_optimized and observed != VERIFIER_REPLAY_SOURCE


def matrix(evidence: dict, root: Path, staging: Path, verifier: LiveProofs) -> dict:
    """Aggregate only fully observed rows. The immutable release tag binds the matrix by inclusion."""
    root = root.resolve(strict=True)
    staging = staging.resolve()
    source_sha, tag = evidence["source_sha"], evidence["release_tag"]
    demand(SHA.fullmatch(source_sha) and re.fullmatch(r"runtime-[0-9]{4}\.[0-9]{2}\.[0-9]+", tag),
           "invalid qualification revision or final release tag")
    closure = verifier.source(source_sha)
    verifier_replay = closure["scope"] in (VERIFIER_REPLAY_SCOPE, CUDA_PRESSURE_SCOPE)
    directory, reference = verified_archive(evidence["reference"], root, staging / "reference")
    verifier.artifact(reference, archive_path(root, evidence["reference"]), source_sha, QWEN4_WORKFLOW, "qwen4-reference")
    reference_path = directory / "lora-reference.json"
    reference_data = load(reference_path)
    verified_reference(reference_data, source_sha)
    demand(reference_data["run_id"] == reference["run_id"] and reference_data["run_attempt"] == reference["run_attempt"],
           "oracle producer identity differs from its GitHub run and attempt")
    reference_sha256 = sha256(reference_path)
    native = {}
    optimized = {}
    for index, entry in enumerate(evidence["native"]):
        directory, identity = verified_archive(entry, root, staging / f"native-{index}")
        route, observed, pressure_required = native_source(directory, source_sha, closure)
        profile = QWEN4_PROFILES[route]
        artifact_name = f"{profile}-{observed}-{identity['run_id']}-{identity['run_attempt']}"
        replay = verifier_replay and not pressure_required
        disposition = verifier.artifact(identity, archive_path(root, entry), observed, QWEN4_WORKFLOW,
                                        artifact_name, replay_profile=profile if replay else None)
        result = require_bound_native(directory, identity, observed, disposition,
                                      verifier_replay=replay, pressure_required=pressure_required)
        pair = result["backend"], result["tier"]
        identity = identity | {"source_sha": observed, "observation": result["observation"]}
        if result["memory"]["endpoint"] == "fully_optimized":
            demand(pair not in optimized, f"duplicate optimized row {pair}")
            optimized[pair] = {"memory": result["memory"], "artifact": identity,
                               "numerical_execution": result["numerical_execution"],
                               "receipt_file_sha256": result["file_sha256"]}
            continue
        demand({k: result["reference"][k] for k in ("run_id", "run_attempt")}
               == {k: reference[k] for k in ("run_id", "run_attempt")},
               "native row references a different PEFT oracle run attempt")
        demand(pair not in native, f"duplicate qualified row {pair}")
        native[pair] = (result, load(directory / "lora-probe.json"), identity)
    demand(set(native) == set(optimized) == {(b, tier) for b in BACKENDS for tier in TIERS},
           "each of the six builds needs both measured memory endpoints")
    demand(all(row["reference"]["sha256"] == reference_sha256 for row, _, _ in native.values()),
           "all native rows must use the exact uploaded independent reference file")
    rows = []
    for backend in BACKENDS:
        dense_receipt, dense, _ = native[backend, "bf16"]
        for tier in TIERS:
            result, probe, artifact = native[backend, tier]
            demand(same_numerics(result["numerical_execution"], dense_receipt["numerical_execution"]),
                   f"native tier {backend}/{tier} used different hardware or numerical settings")
            low = optimized[backend, tier]
            demand(same_numerics(result["numerical_execution"], low["numerical_execution"]),
                   f"memory endpoints use different devices or engine controls for {backend}/{tier}")
            for case in ("base", "adapted"):
                demand(result["memory"][case]["requests"] == low["memory"][case]["requests"],
                       f"memory endpoints used different observed request geometry in {backend}/{tier}/{case}")
                demand(result["memory"][case]["observed_requests"][0]["prompt_tokens"]
                       == low["memory"][case]["observed_requests"][0]["prompt_tokens"],
                       f"memory endpoints used different initial prompt-token counts in {backend}/{tier}/{case}")
            differences = None
            if tier != "bf16":
                for case in ("base", "adapted"):
                    bind_sequence(dense[case], probe[case])
                differences = {case: metrics(vector(probe[case]["logits"]), vector(dense[case]["logits"]))
                               for case in ("base", "adapted")}
                differences["delta_cosine_to_bf16"] = delta_correlation(
                    delta(probe["base"]["logits"], probe["adapted"]["logits"]),
                    delta(dense["base"]["logits"], dense["adapted"]["logits"]))
            rows.append({key: result[key] for key in ("backend", "tier", "base", "adapter_digest", "bf16_peft", "adapter_effect",
                                                      "numerical_execution")}
                        | {"status": "qualified", "quantized_difference_from_bf16": differences,
                           "measured_memory_endpoints": {
                               "resident_or_mandatorily_staged": result["memory"],
                               "fully_optimized": optimized[backend, tier],
                           },
                           "artifact": artifact, "receipt_file_sha256": result["file_sha256"]})
    def proofs(category: str, expected: dict) -> list[dict]:
        variants = evidence[category]
        demand(set(variants) == set(expected), f"missing required {category} bindings")
        results = []
        for key, case in expected.items():
            directory, identity = verified_archive(variants[key], root, staging / key)
            lane = "mlx" if case.startswith("mlx-llm/") else "candle-cuda"
            artifact_name = f"model-proof-{source_sha}-{lane}-{identity['run_id']}-{identity['run_attempt']}"
            verifier.artifact(identity, archive_path(root, variants[key]), source_sha, REGISTERED_WORKFLOW, artifact_name)
            verifier.registered(directory, staging, variants[key]["proof_request"], source_sha, case, lane)
            results.append(registered_proof(directory, identity, case, source_sha))
        return results

    return {
        "schema_version": 1,
        "kind": "qwen4-lora-qualification-matrix",
        "release_tag": tag,
        "qualification_source_sha": source_sha,
        "source_closure": closure,
        "official_manifest_sha256": sha256(MANIFEST),
        "adapter": fixture()["adapter"],
        "independent_reference": reference | {"file_sha256": reference_sha256,
                                               "tolerance_rule": fixture()["tolerance"],
                                               "numeric_tolerance": reference_data["tolerance"]},
        "combinations": rows,
        "all_other_combinations": "unqualified",
        "qwen4_full_target_and_isolation_proofs": proofs("tiny", TINY_CASES),
        "qwen38_regression": proofs("qwen38", QWEN38_CASES),
        "consumer_guide": "docs/guide/qwen4-lora-serving.md",
    }


def check_published_source(matrix_path: Path) -> None:
    matrix_document = load(matrix_path)
    tag, measured = matrix_document["release_tag"], matrix_document["qualification_source_sha"]
    demand(re.fullmatch(r"runtime-[0-9]{4}\.[0-9]{2}\.[0-9]+", tag) and SHA.fullmatch(measured),
           "matrix has an invalid release tag or measurement commit")
    release = github_api(f"releases/tags/{tag}")
    demand(release["tag_name"] == tag and not release["draft"], "runtime release is not published")
    assets = [asset for asset in release["assets"] if asset["name"] == "qwen4-lora-matrix.json"]
    demand(len(assets) == 1 and assets[0]["digest"] == "sha256:" + sha256(matrix_path),
           "the published matrix asset differs from the verified bytes")
    target = github_api(f"git/ref/tags/{tag}")["object"]
    if target["type"] == "tag":
        target = github_api(f"git/tags/{target['sha']}")["object"]
    demand(target["type"] == "commit" and SHA.fullmatch(target["sha"]), "published tag has no exact commit")
    recorded = matrix_document["source_closure"]
    candidate = source_closure(measured, recorded["candidate_source_sha"])
    publication = source_closure(measured, target["sha"])
    demand(candidate == recorded and candidate["publication_tree"] == publication["publication_tree"]
           and candidate.get("pressure_observation") == publication.get("pressure_observation"),
           "published runtime tree differs from the verified matrix candidate")
    print(f"{tag} at {target['sha']} binds the verified tree to observations at {measured} "
          f"under {publication['scope']}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--evidence", type=Path)
    action.add_argument("--check-published-source", type=Path, metavar="MATRIX")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_published_source:
        if args.output is not None:
            parser.error("--output applies only to matrix generation")
        check_published_source(args.check_published_source)
        return
    if args.output is None:
        parser.error("--output is required for matrix generation")
    root = args.evidence.resolve().parent
    with tempfile.TemporaryDirectory(prefix="qwen4-lora-evidence-", dir=root) as staging:
        dump(args.output, matrix(load(args.evidence), root, Path(staging), LiveProofs()))


if __name__ == "__main__":
    main()
