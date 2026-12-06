#!/usr/bin/env python3
"""Pinned SW-F395 qualification inputs, independent comparison and matrix generation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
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
    adapter = data["adapter"]
    demand(SHA.fullmatch(adapter["revision"]), "adapter needs an immutable revision")
    demand(adapter["license"] == "Apache-2.0", "adapter license differs from the reviewed Apache-2.0 grant")
    demand(set(adapter["files"]) == {CONFIG, WEIGHTS, "LICENSE"}, "incomplete adapter file inventory")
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


def source(backend: str, tier: str) -> dict:
    builds = [row for row in load(MANIFEST)["builds"] if row["backend"] == backend and row["build"] == tier]
    demand(len(builds) == 1 and builds[0]["source"] == fixture()["base"],
           f"expected one official source for {backend}/{tier}")
    return builds[0]


def hub(row: dict) -> str:
    return f"hub:{row['repository']}@{row['revision']}" + ("/" + row["subfolder"] if row.get("subfolder") else "")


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
    demand(len(cases) == 1 and cases[0]["error"] is None, "adapted chat did not finish")
    replies = cases[0]["replies"]
    groups = [[r for r in replies if r["turn"] == turn] for turn in range(3)]
    demand(all(groups) and all(r["token_ids"] for r in replies), "chat did not generate every turn")
    tool = {"name": "get_part_price", "arguments": {"part_number": PART}}
    demand(any(r["thinking"] for r in groups[0]) and any(tool in r["tool_calls"] for r in groups[0]),
           "first turn did not think and invoke the expected tool")
    demand(len(groups[0]) > 1 and CODE in groups[0][-1]["text"]
           and not groups[0][-1]["tool_calls"], "tool result was not consumed")
    image_reply = groups[1][-1]["text"]
    demand(CODE in image_reply and re.search(r"\bfox\b", image_reply, re.I),
           "image turn did not identify the fox and recall the tool result")
    structured = json.loads(groups[2][-1]["text"])
    demand(isinstance(structured, dict) and set(structured) == {"animal", "inventory_code", "status"}
           and type(structured["inventory_code"]) is int and structured["inventory_code"] == int(CODE)
           and structured["status"] == "verified" and isinstance(structured["animal"], str)
           and re.search(r"\bfox\b", structured["animal"], re.I) and not groups[2][-1]["thinking"],
           "third turn did not meet its schema or continue the same chat")
    return {"thinking_tokens_observed": True, "tool_call": tool, "tool_result": int(CODE),
            "image_reply": image_reply, "constrained_reply": structured}


def vector(value: Any) -> list[float]:
    demand(isinstance(value, list) and len(value) >= 1024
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
           and probe["identity_cold_prefix_hits"] == [0, 0, 0], "unadapted reload or cross-identity isolation failed")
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
           and recovery["partial_tokens"] > 0 and recovery["after_cancellation"] == adapted,
           "adapted memory refusal or cancellation did not recover")


def observed_memory(record: dict, run: dict) -> dict:
    def value(name: str) -> int:
        number = record[name]
        demand(type(number) is int and number >= 0, f"missing native memory observation: {name}")
        return number
    replies = [r for c in record["conversations"] for r in c["replies"]]
    peaks = [r["sample"]["peak_memory_bytes"] for r in replies]
    demand(bool(peaks) and all(type(peak) is int and peak > 0 for peak in peaks), "missing request memory readings")
    before = value("device_bytes_before_load")
    return {
        "before_load_bytes": before,
        "after_load_bytes": value("device_bytes_after_load"),
        "load_peak_bytes": value("device_bytes_load_peak"),
        "conversation_peak_bytes": max(peaks),
        "load_estimate": record["load_estimate"],
        "mtp_head_loaded": "mtp" in record["proposers"],
        "prefix_cache_budget_bytes": record["load"]["prefix_cache_bytes"],
        "cuda_graphs": record["load"].get("cuda_graphs"),
        "requests": [
            {"turn": reply["turn"], "round": reply["round"],
             "prompt_tokens": reply["prompt_tokens"], "generated_tokens": len(reply["token_ids"])}
            for reply in replies
        ],
        "device": run.get("device") or record.get("metal_device"),
        "whole_process_guard": {key: run[key] for key in ("card", "mac", "windows_memory", "guard") if key in run},
        "scope": "Allocator readings cover this load and its conversation; the external guard covers all phases.",
    }


def verified_reference(reference: dict, commit: str) -> None:
    data = fixture()
    demand(reference["schema_version"] == 1 and reference["source_sha"] == commit,
           "independent reference was produced by a different qualification source")
    demand(reference["adapter_digest"] == data["adapter"]["digest"] and reference["base_identity"] == data["base"]
           and reference["dtype"] == "bfloat16" and reference["versions"]["peft"] == data["peft"],
           "independent reference model, adapter, dtype or PEFT revision differs")
    require_run(reference["run_id"])
    require_run(reference["run_attempt"])
    demand(reference["tolerance"] == reference_limits(reference),
           "independent numeric tolerance does not reproduce from its frozen comparison")


def anchor_memory(base: dict, adapted: dict, run: dict, optimized: bool) -> dict:
    records = (base, adapted)
    for record in records:
        load_report = record["load"]
        if optimized:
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
        "mode": "native MTP omitted by admission, prefix cache disabled" if optimized
                else "native MTP loaded, default prefix budget retained",
        "fixed_placement": ["lookup table on disk"] if adapted["backend"] == "mlx"
                           else ["lookup table on disk", "token embedding on host", "vision tower staged"],
        "capacity": capacity,
        "base": observed_memory(base, run),
        "adapted": observed_memory(adapted, run),
    }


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
    staged_file = output / "hub-snapshots-receipt.json"
    if not staged_file.is_file():
        staged_file = output.parent / "hub-snapshots-receipt.json"
    stages = load(staged_file)["snapshots"]
    adapter = fixture()["adapter"]
    expected_pins = {
        "QWEN4_SNAPSHOT": {key: row[key] for key in ("repository", "revision", "subfolder")},
        ADAPTER_ENV: {"repository": adapter["repository"], "revision": adapter["revision"], "subfolder": ""},
    }
    demand(plan["hub_snapshots"] == expected_pins and stages.keys() == expected_pins.keys()
           and all(all(stages[name][key] == value for key, value in pin.items())
                   for name, pin in expected_pins.items()), "unauthenticated base or adapter Hub pin")
    digest = adapter["digest"]
    demand(record["backend"] == base["backend"] == route
           and base["adapter_digest"] is None and record["adapter_digest"] == digest,
           "observed backend or load identity does not match the plan")
    demand((route == "mlx" and bool(record.get("metal_device")) and bool(run.get("guard")))
           or (route == "candle" and bool(run.get("device")) and run["windows_memory"]["samples"] > 0),
           "native accelerator and external guard readings were not observed")
    if route == "candle":
        demand(all(observed["token_embedding_on_host"] is True
                   and observed["vision_encoder_loaded_at_the_end"] is False
                   for observed in (base, record)), "CUDA did not report its mandatory staged placements")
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
    }
    paths = [plan_file, run_file, base_file, record_file, staged_file, scenario_path]
    return plan, run, base, record, receipt, paths


def make_receipt(output: Path) -> dict:
    plan, _, _, record, receipt, paths = receipt_inputs(output)
    if plan["lora"]["optimized_anchor"]:
        check_chat(record)
        return receipt | {"file_sha256": {path.name: sha256(path) for path in paths}}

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
    for case in ("base", "adapted"):
        bind_sequence(reference, probe[case])
    parity = comparison(reference, probe) if receipt["tier"] == "bf16" else None
    if parity is not None:
        demand(all(row["passed"] for row in parity.values()), f"BF16 PEFT comparison failed: {parity}")
    return receipt | {
        "reference": {"run_id": reference["run_id"], "run_attempt": reference["run_attempt"],
                      "sha256": sha256(reference_file)},
        "file_sha256": {path.name: sha256(path) for path in paths + [probe_file]},
        "bf16_peft": parity,
        "chat": chat,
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


def verified_archive(entry: dict, root: Path, destination: Path) -> tuple[Path, dict]:
    identity = require_artifact(entry["artifact"])
    archive = (root / entry["archive"]).resolve()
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


def require_bound_native(directory: Path, identity: dict, source_sha: str) -> dict:
    expected = load(directory / "lora-receipt.json")
    actual = make_receipt(directory)
    demand(expected == actual, "native receipt does not reproduce")
    demand(actual["source_sha"] == source_sha
           and actual["run_id"] == identity["run_id"] and actual["run_attempt"] == identity["run_attempt"],
           "native evidence is from a different source or run attempt")
    return actual


def registered_proof(directory: Path, artifact: dict, name: str, source_sha: str) -> dict:
    proof = load(directory / "receipt.json")
    bindings = proof["selected_bindings"]
    demand(proof["accepted"] is True and proof["source"]["revision"] == source_sha
           and proof["completed"] == 1 and bindings == [name],
           f"registered proof did not run exactly {name} on qualification source")
    device = "mlx-metal" if name.startswith("mlx-llm/") else "candle-cuda"
    demand(len(proof["cases"]) == 1 and proof["cases"][0]["actual_devices"] == [device]
           and proof["cases"][0]["accepted"] is True, f"registered proof did not witness {device}")
    return {"case": name, "device": device, "artifact": artifact,
            "source_sha": proof["source"]["revision"], "source_tree": proof["source"]["tree"],
            "receipt_sha256": sha256(directory / "receipt.json")}


def matrix(evidence: dict, root: Path, staging: Path) -> dict:
    """Aggregate only fully observed rows. The immutable release tag binds the matrix by inclusion."""
    root = root.resolve(strict=True)
    source_sha, tag = evidence["source_sha"], evidence["release_tag"]
    demand(SHA.fullmatch(source_sha) and re.fullmatch(r"runtime-[0-9]{4}\.[0-9]{2}\.[0-9]+", tag),
           "invalid qualification revision or final release tag")
    directory, reference = verified_archive(evidence["reference"], root, staging / "reference")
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
        result = require_bound_native(directory, identity, source_sha)
        pair = result["backend"], result["tier"]
        if result["memory"]["endpoint"] == "fully_optimized":
            demand(pair not in optimized, f"duplicate optimized row {pair}")
            optimized[pair] = {"memory": result["memory"], "artifact": identity,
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
        _, dense, _ = native[backend, "bf16"]
        for tier in TIERS:
            result, probe, artifact = native[backend, tier]
            differences = None
            if tier != "bf16":
                for case in ("base", "adapted"):
                    bind_sequence(dense[case], probe[case])
                differences = {case: metrics(vector(probe[case]["logits"]), vector(dense[case]["logits"]))
                               for case in ("base", "adapted")}
            rows.append({key: result[key] for key in ("backend", "tier", "base", "adapter_digest", "bf16_peft")}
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
            results.append(registered_proof(directory, identity, case, source_sha))
        return results

    return {
        "schema_version": 1,
        "kind": "qwen4-lora-qualification-matrix",
        "release_tag": tag,
        "qualification_source_sha": source_sha,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.evidence.resolve().parent
    with tempfile.TemporaryDirectory(prefix="qwen4-lora-evidence-", dir=root) as staging:
        dump(args.output, matrix(load(args.evidence), root, Path(staging)))


if __name__ == "__main__":
    main()
