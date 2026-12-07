#!/usr/bin/env python3
"""Real-weight acceptance harness for Gemma 4 describers 31B and 26B-A4B (SW-7416).

Executes AT1 (transformers BF16 parity on a non-square image), AT3 (plain vs assistant draft vs
DFlash2 block draft vs ``auto`` speculative comparison in a single model load), and AT4 (CUDA
``card_free_gib`` and MLX ``mac_memory_gib`` tight-memory anchor probes) through ``real-weights.yml``.

Shared card-locking, memory-holding, Mac working-set, and formatting helpers are imported directly
from ``scripts/release/qwen4_acceptance.py``.

``plan`` reads ``$GEMMA4_REQUEST``, a JSON object whose keys are all optional::

    {"model": "official-31b" (default) | "official-26b-a4b"
              | "hub:<org>/<name>@<40-hex>[/<subfolder>]" | "<absolute snapshot dir>",
     "draft": optional assistant draft ("assistant-31b" | "assistant-26b-a4b"
              | "hub:<org>/<name>@<40-hex>[/<subfolder>]" | "<absolute dir>"),
     "block_draft": optional block draft ("dflash2-31b"
                    | "hub:<org>/<name>@<40-hex>[/<subfolder>]" | "<absolute dir>"),
     "speculative": "off" | "auto" | {"proposer": "draft_model" | "block_draft", ...}
                    | "compare" (runs off, assistant if staged, DFlash2 if staged, and auto in ONE load),
     "conversations": ["describe", "chat"] (default: ["describe", "chat"]),
     "scenario_file": optional relative path in this repository to play as well,
     "image_soft_token_budget": 70 | 140 | 280 | 560 (default) | 1120,
     "reference_run": optional workflow run id of `gemma4-reference` for AT1 comparison,
     "card_free_gib": float or list of floats in [4, 90] for CUDA AT4 memory anchors,
     "mac_memory_gib": float or list of floats in [16, 128] for MLX AT4 memory anchors,
     "memory_cap_gib": optional MLX guard cap in [8, 110] (default: ceil(shard_bytes) + 20 GiB, max 110),
     "local_copy": true to copy the snapshot to local scratch before running,
     "env": optional MLX run switches (`RUN_SWITCHES`),
     "mac_runner": "rw-llm" (default) or "cv-validation"}
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import local_snapshot  # noqa: E402
from scripts.release import qwen4_acceptance, speculative_bench_campaign  # noqa: E402
from scripts.release.qwen4_acceptance import (  # noqa: E402
    ADMISSION_ENV,
    CARD_TOLERANCE_BYTES,
    DEVICE_MARGIN_BYTES,
    DRIVER_NOTE,
    FAULT_DAY,
    GIB,
    HOLDER_BYTES,
    IMAGE,
    LOG_DAYS,
    MAC_RUNNERS,
    MAC_SYSTEM_BYTES,
    MLX_LIMIT_ENV,
    MLX_MARGIN_GIB,
    PART,
    PRICE,
    REFERENCE_MARGIN_BYTES,
    REFUSAL,
    RESIDENT_MARGIN_BYTES,
    RUN_SWITCHES,
    SHARED_BYTES,
    TOTAL,
    RequestError,
    absolute,
    answer,
    first_difference,
    floats,
    folder_of_size,
    in_gib,
    logbook,
    mean,
    memory_parts,
    option_text,
    parts_markdown,
    read_json,
    reference_markdown,
    run_id,
    run_on_card,
    shard_bytes,
    snapshot_of,
    step_output,
    working_set_bytes,
    write_json,
)

REQUEST_ENV = "GEMMA4_REQUEST"
SNAPSHOT_ENV = "GEMMA4_SNAPSHOT"
DRAFT_SNAPSHOT_ENV = "GEMMA4_DRAFT_SNAPSHOT"
BLOCK_DRAFT_SNAPSHOT_ENV = "GEMMA4_BLOCK_DRAFT_SNAPSHOT"
DRAFT_ENV = "RUN_CONVERSATIONS_DRAFT"
BLOCK_DRAFT_ENV = "RUN_CONVERSATIONS_BLOCK_DRAFT"

OFFICIAL_31B = "hub:google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475"
OFFICIAL_26B = "hub:google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
OFFICIAL_MODELS: dict[str, str] = {
    "official-31b": OFFICIAL_31B,
    "official-26b-a4b": OFFICIAL_26B,
}
OFFICIAL_PINS: set[str] = set(OFFICIAL_MODELS.values())

ASSISTANT_31B = "hub:google/gemma-4-31B-it-assistant@627c5ec1458b9086b841a91e0512fd31fd2fbbf1"
ASSISTANT_26B = "hub:google/gemma-4-26B-A4B-it-assistant@6e5aaaf4c42b98394530b8fda2e95cadd65c151c"
DFLASH2_31B = "hub:RedHatAI/gemma-4-31B-it-speculator.dflash2@b0cd01b4918aae6b6388272950c4f9851734674b"

DRAFT_ALIASES: dict[str, str] = {
    "assistant-31b": ASSISTANT_31B,
    "assistant-26b-a4b": ASSISTANT_26B,
}
BLOCK_DRAFT_ALIASES: dict[str, str] = {
    "dflash2-31b": DFLASH2_31B,
}

SUPPORTED_BUDGETS = (70, 140, 280, 560, 1120)
DEFAULT_BUDGET = 560
MAX_MLX_CAP_GIB = 110

#: Fallback text produced when a speculative proposer, prefix cache, or request is omitted due to
#: tight memory admission.
ADMISSION_FALLBACK = re.compile(
    r"did not fit|not admitted|insufficient.*memory|requires an estimated"
    r"|left no headroom beside the model|needs an estimated .* bytes beside",
    re.IGNORECASE,
)


def describe_conversation(budget: int = DEFAULT_BUDGET) -> dict[str, Any]:
    return {
        "id": "describe",
        "thinking": "off",
        "sampling": "greedy",
        "image_soft_token_budget": budget,
        "max_new_tokens": 256,
        "turns": [
            {
                "images": [IMAGE],
                "text": (
                    "The log below was kept at the station where this photograph was taken. It is "
                    "background only.\n\n"
                    + logbook(32)
                    + "\n\nDescribe the photograph itself in one detailed paragraph: the subject "
                    "and its pose, the colours, the light, the setting and the mood. Do not "
                    "retell the log."
                ),
            }
        ],
    }


def chat_conversation() -> dict[str, Any]:
    return {
        "id": "chat",
        "system": "You help the keeper of a remote lighthouse with the station's log and stores.",
        "thinking": "on",
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        "max_new_tokens": 4096,
        "tools": [
            {
                "name": "get_part_price",
                "description": "Look up the current unit price of one spare part by its part number.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "part_number": {
                            "type": "string",
                            "description": "The part number, for example KX-0001.",
                        }
                    },
                    "required": ["part_number"],
                },
            }
        ],
        "tool_results": {
            "get_part_price": json.dumps(
                {"part_number": PART, "unit_price": float(PRICE), "currency": "EUR", "in_stock": 6}
            )
        },
        "turns": [
            {
                "text": "This is the station's log.\n\n"
                + logbook(LOG_DAYS)
                + "\n\nThe bearing of the lamp carriage broke at some point. Find its part number "
                "in the log, look up its price with the tool, and tell me the part number and the price."
            },
            {
                "text": "We want three of them. What do they cost together, and on which day of the "
                "log did the bearing break?"
            },
        ],
    }


CONVERSATIONS = {
    "describe": describe_conversation,
    "chat": chat_conversation,
}


def read_request(environ: dict[str, str], allowed: set[str]) -> dict[str, Any]:
    """Read and validate top-level keys of ``$GEMMA4_REQUEST``."""
    try:
        request = json.loads(environ.get(REQUEST_ENV, "").strip() or "{}")
    except json.JSONDecodeError as error:
        raise RequestError(f"{REQUEST_ENV} is not JSON: {error}") from error
    if not isinstance(request, dict):
        raise RequestError(f"{REQUEST_ENV} must be a JSON object")
    unknown = set(request) - allowed - {"mac_runner"}
    if unknown:
        raise RequestError(f"{REQUEST_ENV} has unknown keys {sorted(unknown)}")
    if request.get("mac_runner", "rw-llm") not in MAC_RUNNERS:
        raise RequestError(f"mac_runner must be one of {MAC_RUNNERS}")
    return request


def _resolve_source(
    raw: Any,
    aliases: dict[str, str],
    environ: dict[str, str],
    field: str,
) -> tuple[str, str, dict[str, str] | None]:
    if not isinstance(raw, str) or any(ord(c) < 32 for c in raw):
        raise RequestError(f"{field} must be a one-line string")
    canonical = aliases.get(raw, raw)
    try:
        pin = speculative_bench_campaign.hub_pin(canonical, environ, field)
    except speculative_bench_campaign.MatrixError as error:
        raise RequestError(str(error)) from error
    if pin is None and not absolute(canonical):
        raise RequestError(
            f"{field} must be one of {sorted(aliases)}, a hub: pin, or an absolute directory, got {raw!r}"
        )
    snapshot, source = pin or (canonical, None)
    return canonical, snapshot, source


def _compare_arms(has_draft: bool, has_block_draft: bool) -> list[tuple[str, Any]]:
    arms: list[tuple[str, Any]] = [("off", "off")]
    if has_draft:
        arms.append(("draft_model", {"proposer": "draft_model", "depth": "recommended"}))
    if has_block_draft:
        arms.append(("block_draft", {"proposer": "block_draft", "depth": "recommended"}))
    arms.append(("auto", "auto"))
    return arms


def plan(environ: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the validated plan and scenario for ``$GEMMA4_REQUEST``."""
    request = read_request(
        environ,
        {
            "model",
            "draft",
            "block_draft",
            "speculative",
            "conversations",
            "scenario_file",
            "image_soft_token_budget",
            "reference_run",
            "card_free_gib",
            "mac_memory_gib",
            "memory_cap_gib",
            "local_copy",
            "env",
        },
    )
    raw_model = request.get("model", "official-31b")
    model_pin, snapshot, source = _resolve_source(raw_model, OFFICIAL_MODELS, environ, "model")

    draft_snapshot, draft_source = None, None
    if request.get("draft") is not None:
        _, draft_snapshot, draft_source = _resolve_source(
            request["draft"], DRAFT_ALIASES, environ, "draft"
        )

    block_draft_snapshot, block_draft_source = None, None
    if request.get("block_draft") is not None:
        _, block_draft_snapshot, block_draft_source = _resolve_source(
            request["block_draft"], BLOCK_DRAFT_ALIASES, environ, "block_draft"
        )

    budget = request.get("image_soft_token_budget", DEFAULT_BUDGET)
    if type(budget) is not int or budget not in SUPPORTED_BUDGETS:
        raise RequestError(f"image_soft_token_budget must be one of {SUPPORTED_BUDGETS}, got {budget!r}")

    names = request.get("conversations", list(CONVERSATIONS))
    if not isinstance(names, list) or any(name not in CONVERSATIONS for name in names):
        raise RequestError(f"conversations must be a list from {sorted(CONVERSATIONS)}")
    base_conversations = [
        describe_conversation(budget) if name == "describe" else CONVERSATIONS[name]()
        for name in names
    ]
    if "scenario_file" in request:
        path = (REPOSITORY / str(request["scenario_file"])).resolve()
        if not path.is_relative_to(REPOSITORY) or not path.is_file():
            raise RequestError(f"scenario_file {request['scenario_file']!r} is not in this repository")
        loaded = json.loads(path.read_text(encoding="utf-8"))["conversations"]
        for conv in loaded:
            if "image_soft_token_budget" not in conv and any(
                turn.get("images") for turn in conv.get("turns", [])
            ):
                conv["image_soft_token_budget"] = budget
        base_conversations += loaded
    if not base_conversations:
        raise RequestError("the request plays no conversation")
    for conversation in base_conversations:
        for turn in conversation["turns"]:
            turn["images"] = [str(REPOSITORY / image) for image in turn.get("images", [])]
            for image in turn["images"]:
                if not Path(image).is_file():
                    raise RequestError(f"image {image} does not exist")

    compare_mode = False
    compare_arms: list[str] = []
    conversations: list[dict[str, Any]]
    if "reference_run" in request:
        if "speculative" in request:
            raise RequestError(
                "a run compared with the reference decodes plainly, so it takes no speculative"
            )
        conversations = base_conversations
    elif request.get("speculative") == "compare":
        if draft_snapshot is None and block_draft_snapshot is None:
            raise RequestError(
                'speculative "compare" requires at least one of `draft` or `block_draft`'
            )
        compare_mode = True
        arms = _compare_arms(draft_snapshot is not None, block_draft_snapshot is not None)
        compare_arms = [label for label, _ in arms]
        conversations = []
        for base in base_conversations:
            for arm_label, option in arms:
                cloned = copy.deepcopy(base)
                cloned["id"] = f"{base['id']}-{arm_label}"
                cloned["speculative"] = option
                conversations.append(cloned)
    else:
        conversations = base_conversations
        for conversation in conversations:
            option = request.get("speculative", conversation.get("speculative", "auto"))
            try:
                speculative_bench_campaign._option(option, "speculative")
            except speculative_bench_campaign.MatrixError as error:
                raise RequestError(str(error)) from error
            conversation["speculative"] = option

    cap = request.get("memory_cap_gib")
    if cap is not None and (type(cap) not in (int, float) or not 8 <= cap <= MAX_MLX_CAP_GIB):
        raise RequestError(f"memory_cap_gib must be a number from 8 to {MAX_MLX_CAP_GIB}")

    sizes: dict[str, list[int | float]] = {}
    for key, least, most in (("card_free_gib", 4, 90), ("mac_memory_gib", 16, 128)):
        values = request.get(key, [])
        values = values if isinstance(values, list) else [values]
        if (
            key in request
            and not values
            or len(set(map(str, values))) != len(values)
            or any(type(gib) not in (int, float) or not least <= gib <= most for gib in values)
        ):
            raise RequestError(
                f"{key} must be a number from {least} to {most}, or a list of different ones"
            )
        if values and "reference_run" in request:
            raise RequestError(f"{key} plays conversations only, without a reference")
        if values:
            sizes[key] = values
    if len(sizes) > 1:
        raise RequestError(
            "card_free_gib is of the CUDA run and mac_memory_gib of the MLX run, so a request has one"
        )

    switches = request.get("env", {})
    if not isinstance(switches, dict) or any(
        name not in RUN_SWITCHES or value not in ("0", "1") for name, value in switches.items()
    ):
        raise RequestError(f'env sets switches of {RUN_SWITCHES} to "0" or "1"')

    if request.get("local_copy", False) not in (False, True):
        raise RequestError("local_copy must be true or false")

    document: dict[str, Any] = {
        "model": model_pin,
        "snapshot": snapshot,
        "image_soft_token_budget": budget,
        **sizes,
    }
    if draft_snapshot is not None:
        document["draft"] = draft_snapshot
    if block_draft_snapshot is not None:
        document["block_draft"] = block_draft_snapshot
    if compare_mode:
        document["compare"] = True
        document["compare_arms"] = compare_arms
    if switches:
        document["env"] = switches
    if cap is not None:
        document["memory_cap_gib"] = cap
    if request.get("local_copy") is True:
        document["local_copy"] = True
    if "reference_run" in request:
        if model_pin not in OFFICIAL_PINS or "describe" not in names:
            raise RequestError(
                "the reference is of an official Gemma 4 BF16 checkpoint's `describe` conversation"
            )
        document["reference_run"] = run_id(request, "reference_run")

    staged = {
        name: pin
        for name, pin in (
            (SNAPSHOT_ENV, source),
            (DRAFT_SNAPSHOT_ENV, draft_source),
            (BLOCK_DRAFT_SNAPSHOT_ENV, block_draft_source),
        )
        if pin
    }
    if staged:
        document |= {"asset_setup": "hub-snapshots", "hub_snapshots": staged}
    return document, {"conversations": conversations}


def total_shard_bytes(
    snapshot: Path,
    draft: Path | None = None,
    block_draft: Path | None = None,
) -> int:
    total = shard_bytes(snapshot)
    for aux in (draft, block_draft):
        if aux is not None and aux.is_dir():
            total += shard_bytes(aux)
    return total


def default_mlx_cap_gib(
    snapshot: Path,
    draft: Path | None = None,
    block_draft: Path | None = None,
) -> int:
    """Compute MLX footprint guard cap strictly from on-disk shard bytes + margin, capped at 110 GiB."""
    total = total_shard_bytes(snapshot, draft, block_draft)
    return min(MAX_MLX_CAP_GIB, -(-total // GIB) + MLX_MARGIN_GIB)


def snapshot_bytes(
    snapshot: Path,
    draft: Path | None = None,
    block_draft: Path | None = None,
) -> dict[str, Any]:
    total = total_shard_bytes(snapshot, draft, block_draft)
    return {
        "shard_bytes": total,
        "weight_bytes": total,
        "storage": local_snapshot.storage(snapshot),
    }


def _is_describe_id(conv_id: str) -> bool:
    return conv_id == "describe" or conv_id.startswith("describe-")


def _is_chat_id(conv_id: str) -> bool:
    return conv_id == "chat" or conv_id.startswith("chat-")


def _is_admission_fallback(text: str) -> bool:
    return bool(ADMISSION_FALLBACK.search(text))


def check_describe(conv_id: str, replies: list[dict[str, Any]], expect) -> None:
    if not replies:
        expect(f"{conv_id}: produced a reply", False, "no replies")
        return
    reply = replies[0]
    expect(
        f"{conv_id}: prompt includes logbook and image tokens (> 1,000)",
        reply["prompt_tokens"] > 1000,
        reply["prompt_tokens"],
    )
    expect(
        f"{conv_id}: at least 64 tokens",
        reply["sample"]["generated_tokens"] >= 64,
        reply["sample"]["generated_tokens"],
    )
    expect(f"{conv_id}: no thinking", not reply["thinking"], reply["thinking"])
    expect(
        f"{conv_id}: names the fox in the picture",
        "fox" in reply["text"].lower(),
        reply["text"],
    )


def check_chat(conv_id: str, replies: list[dict[str, Any]], expect) -> None:
    if not replies:
        expect(f"{conv_id}: produced replies", False, "no replies")
        return
    shortest = min(reply["prompt_tokens"] for reply in replies)
    expect(f"{conv_id}: every prompt is over 12,000 tokens", shortest > 12_000, shortest)
    ends = [reply["finish_reason"] for reply in replies]
    expect(f"{conv_id}: every reply ends by itself", set(ends) == {"stop"}, ends)
    for turn in (0, 1):
        thinking = [len(r["thinking"] or "") for r in replies if r["turn"] == turn]
        expect(f"{conv_id}: turn {turn} thinks", any(thinking), thinking)
    calls = [call for reply in replies if reply["turn"] == 0 for call in reply["tool_calls"]]
    wanted = {"name": "get_part_price", "arguments": {"part_number": PART}}
    expect(f"{conv_id}: calls the tool with the part number from the log", wanted in calls, calls)
    turn0 = [r["text"] for r in replies if r["turn"] == 0]
    turn1 = [r["text"] for r in replies if r["turn"] == 1]
    if turn0:
        expect(f"{conv_id}: answers with the tool's price", PRICE in turn0[-1], turn0[-1])
    if turn1:
        expect(f"{conv_id}: the next turn computes with that price", TOTAL in turn1[-1], turn1[-1])
        expect(
            f"{conv_id}: the next turn finds the day in the log",
            bool(re.search(rf"\b{FAULT_DAY}\b", turn1[-1])),
            turn1[-1],
        )


def compare_reference(
    reference: dict[str, Any],
    ours: dict[str, Any],
    tokens: list[int],
    folders: tuple[Path, Path],
    expect,
) -> dict[str, Any]:
    """Stage-by-stage AT1 parity check against transformers Gemma 4 BF16 reference."""
    ids, greedy = reference["ids"], reference["greedy"]
    expect("reference: the same token ids", ours["ids"] == ids, first_difference(ours["ids"], ids))
    expect(
        "reference: the same positions",
        ours["positions"] == reference["positions"],
        [first_difference(a, b) for a, b in zip(ours["positions"], reference["positions"])],
    )
    pixels, features = (
        [floats(folder / name) for folder in folders] for name in ("pixels.f32", "features.f32")
    )
    if len(pixels[0]) != len(pixels[1]) or len(features[0]) != len(features[1]):
        expect(
            "reference: the same number of pixel and feature values",
            False,
            [len(v) for v in (*pixels, *features)],
        )
        return {"same_tokens": False, "matched_tokens": 0, "greedy_tokens": len(greedy)}
    worst = max((abs(a - b) for a, b in zip(*pixels)), default=0.0)
    expect("reference: the same pixels", worst <= 1e-4, worst)
    denom = sum(a * a for a in features[0])
    error = (sum((a - b) ** 2 for a, b in zip(*features)) / denom) ** 0.5 if denom > 0 else 0.0
    # Both Rust backends and transformers run the Gemma 4 ViT in BF16; allow 2x transformers' own
    # BF16-vs-F32 RMS error (floor 5e-3) for SDPA/reduction order differences across CUDA and Metal.
    feature_limit = max(5e-3, 2.0 * reference["bf16_feature_error"])
    expect(
        "reference: vision features close to the float32 tower",
        error <= feature_limit,
        {
            "relative_rms_error": error,
            "transformers_bf16": reference["bf16_feature_error"],
            "limit": feature_limit,
        },
    )

    if ours["ids"] != ids:
        return {"same_tokens": False, "matched_tokens": 0, "greedy_tokens": len(greedy)}
    top, start = reference["top"], len(ids) - len(greedy) - 1
    difference = [mean([abs(a - b) for a, b in zip(*rows)]) for rows in zip(ours["at_top"], top)]
    rounding = [mean([abs(a - b) for a, b in zip(*rows)]) for rows in zip(reference["eager"], top)]
    first, end = reference["image"]
    regions = {}
    for name, positions in {
        "before the image": range(first),
        "image": range(first, end),
        "text after the image": range(end, start),
        "reply": range(start, len(ids)),
    }.items():
        if not positions:
            continue
        regions[name] = {
            "positions": len(positions),
            "mean_difference": mean([difference[i] for i in positions]),
            "transformers_eager_to_sdpa": mean([rounding[i] for i in positions]),
            "same_best_token": sum(ours["best"][i] == reference["top_ids"][i][0] for i in positions),
        }
    limit = 4 * max(1e-3, mean(rounding))
    beyond = [i for i, value in enumerate(difference) if value > limit]
    expect(
        "reference: logits within four times transformers' own rounding",
        mean(difference) <= limit,
        {
            "mean_difference": mean(difference),
            "limit": limit,
            "first_position_beyond_it": beyond[0] if beyond else None,
            "positions_beyond_it": len(beyond),
        },
    )

    step = first_difference(tokens[: len(greedy)], greedy)
    same_tokens = step is None
    matched = len(greedy) if same_tokens else step
    result: dict[str, Any] = {
        "regions": regions,
        "mean_difference": mean(difference),
        "limit": limit,
        "greedy_tokens": len(greedy),
        "matched_tokens": matched,
        "same_tokens": same_tokens,
        "difference": None,
    }
    explained = False
    if not same_tokens:
        assert step is not None
        position = start + step
        noise = max(
            abs(a - b)
            for i in range(len(greedy))
            for rows in (reference["eager"][start + i], reference["cached"][i])
            for a, b in zip(rows, top[start + i])
        )
        mine = tokens[step] if step < len(tokens) else None
        row = dict(zip(reference["top_ids"][position], top[position]))
        ours_row = dict(zip(reference["top_ids"][position], ours["at_top"][position]))
        result["difference"] = {
            "step": step,
            "position": position,
            "token": mine,
            "transformers_token": greedy[step],
            "gap_in_transformers": row.get(greedy[step], min(row.values()))
            - row.get(mine, min(row.values())),
            "gap_in_transformers_is_at_least_this": mine not in row,
            "gap_to_second_best_in_cached_decoding": reference["greedy_gaps"][step],
            "gap_here": ours["best_logit"][position]
            - ours_row.get(greedy[step], ours["best_logit"][position]),
            "largest_rounding_in_transformers_over_the_reply": noise,
        }
        explained = mine in row and result["difference"]["gap_in_transformers"] <= noise
    expect(
        f"reference: the first {len(greedy)} greedy tokens are the same, or the first different one "
        "is as close in transformers as its own rounding",
        same_tokens or explained,
        result["difference"],
    )
    return result


def check_compare(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Summarize AT3 compare arms (off, draft_model, block_draft, auto).

    Records `exact_token_match` and `first_difference_token` informatively for every non-`off`
    `describe` arm without failing the overall exit status solely on a BF16/quantized GEMV-vs-GEMM
    greedy rounding tie (each arm's completion, fallback absence, >= 64 generated tokens, and fox
    description are already enforced by `check` / `check_describe`).
    """
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for conv in record["conversations"]:
        cid = conv["id"]
        if "-" not in cid:
            continue
        base, arm = cid.rsplit("-", 1)
        if arm in ("off", "draft_model", "block_draft", "auto"):
            groups.setdefault(base, {})[arm] = conv

    rows: list[dict[str, Any]] = []
    for base, arms in groups.items():
        off_conv = arms.get("off")
        off_reply = off_conv["replies"][0] if off_conv and off_conv["replies"] else None
        off_tok_s = off_reply["sample"]["decode_tok_s"] if off_reply else None
        off_tokens = off_reply["token_ids"] if off_reply else None
        for arm, conv in arms.items():
            reply = conv["replies"][0] if conv["replies"] else None
            decode = (reply or {}).get("decode") or {}
            tok_s = (reply or {}).get("sample", {}).get("decode_tok_s")
            proposed = decode.get("proposed_tokens") or 0
            accepted = decode.get("accepted_tokens") or 0
            speedup = (tok_s / off_tok_s) if (tok_s and off_tok_s) else None
            exact_match = None
            first_diff = None
            if arm != "off" and _is_describe_id(base) and off_tokens is not None and reply is not None:
                first_diff = first_difference(reply["token_ids"], off_tokens)
                exact_match = first_diff is None
            rows.append(
                {
                    "conversation": base,
                    "arm": arm,
                    "proposer": decode.get("proposer"),
                    "decode_tok_s": tok_s,
                    "speedup_vs_off": speedup,
                    "proposed_tokens": proposed,
                    "accepted_tokens": accepted,
                    "acceptance_rate": (accepted / proposed) if proposed else None,
                    "exact_token_match": exact_match,
                    "first_difference_token": first_diff,
                }
            )
    return rows


def check_memory(record: dict[str, Any], run: dict[str, Any], expect) -> dict[str, Any] | None:
    before, after = record.get("device_bytes_before_load"), record.get("device_bytes_after_load")
    samples = [
        reply["sample"]
        for conversation in record["conversations"]
        for reply in conversation["replies"]
    ]
    readings: dict[str, Any] = {
        key: record.get(key)
        for key in ("device_bytes_before_load", "device_bytes_after_load", "device_bytes_load_peak")
    }
    for i, sample in enumerate(samples):
        readings |= {
            f"reply {i} {key}": sample.get(key)
            for key in ("memory_before_bytes", "peak_memory_bytes")
        }
    if "guard" in run:
        readings["guard"] = run["guard"]
    windows = run.get("windows_memory", {})
    if windows:
        readings |= {
            key: windows.get(key) for key in ("dedicated_peak_bytes", "shared_peak_bytes")
        }
    missing = [key for key, value in readings.items() if value is None]
    if "device" in run or "guard" in run:
        expect("memory: every reading was taken", not missing, missing)
    if missing:
        return None
    weights = run["weight_bytes"]
    reply_peaks = [sample["peak_memory_bytes"] for sample in samples]
    memory: dict[str, Any] = {
        "weights_bytes": weights,
        "other_use_before_load_bytes": before,
        "in_use_after_load_bytes": after - before,
        "resident_bytes": samples[1]["memory_before_bytes"] - before if len(samples) > 1 else None,
        "load_peak_bytes": record["device_bytes_load_peak"] - before,
        "peak_bytes": max([record["device_bytes_load_peak"], *reply_peaks]) - before
        if reply_peaks
        else None,
    }
    driver_before = record.get("driver_used_bytes_before_load", before)
    for key, name in (
        ("driver_used_bytes_after_load", "reported_by_the_driver_after_load_bytes"),
        ("driver_used_bytes_peak", "reported_by_the_driver_peak_bytes"),
    ):
        if record.get(key) is not None:
            memory[name] = record[key] - driver_before
    for key in ("dedicated", "shared"):
        if windows:
            memory[f"reported_by_windows_{key}_peak_bytes"] = windows[f"{key}_peak_bytes"]
    if memory["resident_bytes"] is not None:
        expect(
            "memory: resident memory stays within weights plus runtime margin",
            memory["resident_bytes"] <= weights + RESIDENT_MARGIN_BYTES,
            memory["resident_bytes"],
        )
    if run.get("guard"):
        memory["process_footprint_peak_bytes"] = run["guard"]["max_process_lifetime_max_bytes"]
    return memory


def answered(
    record: dict[str, Any] | None,
    refused: dict[str, str],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    described = [c["passed"] for c in checks if c["check"].startswith("describe")]
    conversations = record["conversations"] if record else []
    replies = [
        (f"{c['id']} {r['turn']}.{r['round']}", r["decode"] or {})
        for c in conversations
        for r in c["replies"]
    ]
    return {
        "loaded": record is not None,
        "refused": refused
        | {
            c["id"]: c["error"]
            for c in conversations
            if c["error"] and REFUSAL.search(c["error"])
        },
        "description_correct": all(described) if described else None,
        "proposers_loaded": list(record.get("proposers", [])) if record else [],
        "replies_speculative": [
            f"{name} ({decode.get('proposer')})"
            for name, decode in replies
            if decode.get("proposer") not in (None, "plain")
        ],
    }


def check_card(
    record: dict[str, Any] | None,
    run: dict[str, Any],
    refused: dict[str, str],
    checks: list[dict[str, Any]],
    expect,
) -> dict[str, Any]:
    card, windows = run["card"], run["windows_memory"]
    asked, before, during, after = (
        card[key] for key in ("asked_bytes", "right_before", "during", "right_after")
    )
    free = {
        "asked for": asked,
        "before the holder took its part": card["free_before_bytes"],
        "left by the holder": before["free_bytes"],
        "at the lowest during the run": during["lowest_free_bytes"],
        "after the run": after["free_bytes"],
    }
    wrong = [
        f"{free[key] / GIB:.2f} GiB were free {key}"
        for key in ("left by the holder", "after the run")
        if free[key] > asked + CARD_TOLERANCE_BYTES
    ]
    if card["told_bytes"] >= asked:
        wrong.append("Windows did not show the holder's CUDA context, so admission was told of too much")
    shared = windows.get("shared_peak_bytes")
    if record:
        seen = windows.get("dedicated_peak_bytes", 0) + (shared or 0)
        counted = shared is not None and seen >= run["weight_bytes"] * 0.85
        if not counted:
            wrong.append(f"Windows' counters showed only {seen / GIB:.2f} GiB of the model")
        expect(
            "card: Windows kept the model on the card",
            counted and shared <= SHARED_BYTES,
            shared if counted else "not measured",
        )
    if not all(c["passed"] for c in checks):
        wrong += [
            f"only {free[key] / GIB:.2f} GiB were free {key}"
            for key in ("left by the holder", "after the run")
            if free[key] < asked - CARD_TOLERANCE_BYTES
        ]
    on_card = min(before["lowest_held_on_card_bytes"], during["lowest_held_on_card_bytes"])
    if on_card < before["held_bytes"] - CARD_TOLERANCE_BYTES:
        wrong.append(
            f"Windows had only {on_card / GIB:.2f} of the holder's {before['held_bytes'] / GIB:.2f} GiB on "
            "the card, so the run could have more than was free"
        )
    expect(
        "card: the memory the run had is the one asked for; if not, run this again",
        not wrong,
        "; ".join(wrong),
    )
    return {
        **answered(record, refused, checks),
        "free_bytes": free,
        "admission_told_bytes": (record or {}).get("admission_told_bytes") or [card["told_bytes"]],
        "dedicated_peak_bytes": windows.get("dedicated_peak_bytes"),
        "shared_peak_bytes": shared,
        "run_again": bool(wrong),
    }


def check_mac(
    record: dict[str, Any] | None,
    run: dict[str, Any],
    refused: dict[str, str],
    checks: list[dict[str, Any]],
    expect,
) -> dict[str, Any]:
    mac = run["mac"]
    footprint = (run["guard"] or {}).get("max_process_lifetime_max_bytes")
    active = None
    if record:
        parts = memory_parts(record)
        active = max((row["mlx_active_bytes"] for row in parts), default=None)
        expect(
            "mac: the process stayed within the memory such a Mac has for it",
            footprint is not None and footprint <= mac["available_bytes"],
            footprint,
        )
        expect(
            "mac: MLX's arrays stayed within the GPU's working set on such a Mac",
            active is not None and active <= mac["working_set_bytes"],
            active,
        )
    told = [request["admission_told_bytes"] for request in (record or {}).get("memory_requests", [])]
    return {
        **answered(record, refused, checks),
        **mac,
        "process_footprint_peak_bytes": footprint,
        "mlx_active_peak_bytes": active,
        "admission_told_bytes": [mac["available_bytes"], *told],
    }


def check(
    record: dict[str, Any],
    run: dict[str, Any],
    reference: Path | None = None,
) -> dict[str, Any]:
    """Strict acceptance check of a finished ``record.json``."""
    checks: list[dict[str, Any]] = []

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})

    tight = bool({"card", "mac"} & set(run))
    if run.get("returncode"):
        expect("the run ended without an error", False, f"exit code {run['returncode']}")

    if not isinstance(record, dict) or not isinstance(record.get("conversations"), list) or not record["conversations"]:
        expect("record.json has a non-empty `conversations` array", False, type(record).__name__)
        return {
            "passed": False,
            "checks": checks,
            "memory": None,
            "memory_parts": [],
            "speed": [],
            "compare": [],
            "reference": None,
            "card": None,
            "mac": None,
        }

    load_fallbacks = list((record.get("load") or {}).get("fallbacks") or [])
    unexpected_load = [fb for fb in load_fallbacks if not (tight and _is_admission_fallback(fb))]
    expect("load: no unexpected fallbacks", not unexpected_load, unexpected_load)

    speed = []
    for conversation in record["conversations"]:
        name, replies = conversation["id"], conversation["replies"]
        expect(f"{name}: finished", conversation["error"] is None, conversation["error"])
        for reply in replies:
            sample = reply["sample"]
            prefilled = reply["prompt_tokens"] - (sample["prefix_hit_tokens"] or 0)
            decode = reply["decode"] or {}
            decode_fallbacks = list(decode.get("fallbacks") or [])
            unexpected_decode = [
                fb for fb in decode_fallbacks if not (tight and _is_admission_fallback(fb))
            ]
            expect(
                f"{name} {reply['turn']}.{reply['round']}: no unexpected decode fallbacks",
                not unexpected_decode,
                unexpected_decode,
            )
            reasons = [
                *decode_fallbacks,
                (decode.get("adaptive_speculative") or {}).get("plain_reason"),
            ]
            speed.append(
                {
                    "reply": f"{name} {reply['turn']}.{reply['round']}",
                    "prompt_tokens": reply["prompt_tokens"],
                    "prefilled_tokens": prefilled,
                    "generated_tokens": sample["generated_tokens"],
                    "prefill_tok_s": prefilled / (sample["prefill_ms"] / 1e3)
                    if sample["prefill_ms"]
                    else None,
                    "decode_tok_s": sample["decode_tok_s"],
                    "speculative": conversation.get("speculative"),
                    "proposer": decode.get("proposer"),
                    "proposed_tokens": decode.get("proposed_tokens"),
                    "accepted_tokens": decode.get("accepted_tokens"),
                    "paused_at_token": decode.get("speculative_demoted_at"),
                    "reasons": list(dict.fromkeys(filter(None, reasons))),
                    "peak_memory_bytes": sample["peak_memory_bytes"],
                }
            )
        if conversation["error"] is None and _is_describe_id(name):
            check_describe(name, replies, expect)
        if conversation["error"] is None and _is_chat_id(name):
            check_chat(name, replies, expect)

    compared_arms = check_compare(record)
    memory = check_memory(record, run, expect)
    compared = None
    if reference is not None:
        trace = reference.parent / "trace"
        describe_conv = next((c for c in record["conversations"] if c["id"] == "describe"), None)
        replies = describe_conv["replies"] if describe_conv else []
        traced = (trace / "sequence.json").is_file()
        expect(
            "reference: the run wrote its side of the comparison",
            traced and bool(replies),
            None,
        )
        if traced and replies:
            compared = compare_reference(
                read_json(reference / "reference.json"),
                read_json(trace / "sequence.json"),
                replies[0]["token_ids"],
                (reference, trace),
                expect,
            )

    card = check_card(record, run, {}, checks, expect) if "card" in run else None
    mac = check_mac(record, run, {}, checks, expect) if "mac" in run else None
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "memory": memory,
        "memory_parts": memory_parts(record),
        "speed": speed,
        "compare": compared_arms,
        "reference": compared,
        "card": card,
        "mac": mac,
    }


def check_refused_load(reason: str, run: dict[str, Any]) -> dict[str, Any]:
    checks = [{"check": "the model loads", "passed": False, "observed": reason}]

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})

    refused = {"load": reason}
    card = check_card(None, run, refused, checks, expect) if "card" in run else None
    mac = check_mac(None, run, refused, checks, expect) if "mac" in run else None
    return {
        "passed": False,
        "checks": checks,
        "memory": None,
        "memory_parts": [],
        "speed": [],
        "compare": [],
        "reference": None,
        "card": card,
        "mac": mac,
    }


def check_corrupt_or_missing_record(reason: str, run: dict[str, Any]) -> dict[str, Any]:
    checks = [{"check": "record.json is present and valid JSON", "passed": False, "observed": reason}]
    return {
        "passed": False,
        "checks": checks,
        "memory": None,
        "memory_parts": [],
        "speed": [],
        "compare": [],
        "reference": None,
        "card": None,
        "mac": None,
    }


def load_refusal(output: Path) -> str | None:
    logs = {"card": "run.stderr.log", "mac": "run.log"}
    run = read_json(output / "run.json")
    log = next((name for key, name in logs.items() if key in run), None)
    if log is None or (output / "record.json").is_file() or not (output / log).is_file():
        return None
    text = (output / log).read_text(encoding="utf-8", errors="replace")
    return next((line for line in text.splitlines() if REFUSAL.search(line)), None)


def markdown(summary: dict[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    card, mac, seconds = summary["card"], summary["mac"], summary["load_seconds"]
    result = "PASS" if summary["passed"] else "FAIL"
    if card:
        result += f" with {card['free_bytes']['asked for'] / GIB:g} GiB of the card free"
        result += ": RUN THIS AGAIN" if card["run_again"] else ": REFUSED" if card["refused"] else ""
    if mac:
        result += f" as a Mac with {mac['memory_bytes'] / GIB:g} GiB" + (
            ": REFUSED" if mac["refused"] else ""
        )
    lines = [
        f"## Gemma 4 acceptance: {result}",
        "",
        f"Model `{summary['model']}`, "
        + ("not loaded." if seconds is None else f"loaded in {seconds:.0f} s.")
        + f" Its storage: {local_snapshot.described(summary.get('storage'))}.",
        "",
    ]
    for item in summary["checks"]:
        lines.append(f"- {'pass' if item['passed'] else '**FAIL**'}: {item['check']}")
        if not item["passed"]:
            observed = item["observed"]
            text = (
                observed
                if isinstance(observed, str)
                else json.dumps(observed, ensure_ascii=False, default=str)
            )
            lines.append(f"  - observed: {' '.join(text.split())[:1000]}")
    if card:
        lines += _card_markdown(card, summary["speed"])
    if mac:
        lines += _mac_markdown(mac)
    if summary.get("reference"):
        lines += reference_markdown(summary["reference"])
    if summary.get("compare"):
        lines += [
            "",
            "| conversation | arm | proposer | decode tok/s | speedup vs off | accepted of drafted | greedy match |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in summary["compare"]:
            sp = "-" if row["speedup_vs_off"] is None else f"{row['speedup_vs_off']:.2f}x"
            if row["exact_token_match"] is None:
                match = "-"
            elif row["exact_token_match"]:
                match = "yes"
            elif row.get("first_difference_token") is not None:
                match = f"no (tok {row['first_difference_token']})"
            else:
                match = "no"
            lines.append(
                f"| {row['conversation']} | {row['arm']} | {row['proposer']} | "
                f"{rate(row['decode_tok_s'])} | {sp} | "
                f"{row['accepted_tokens']} of {row['proposed_tokens']} | {match} |"
            )
    if summary.get("memory"):
        lines += ["", "| device memory | GiB |", "|---|---|"]
        lines += [
            f"| {key.removesuffix('_bytes').replace('_', ' ')} | "
            f"{'not measured' if value is None else f'{value / GIB:.2f}'} |"
            for key, value in summary["memory"].items()
        ]
    if summary.get("memory_parts") and summary.get("load_estimate"):
        lines += parts_markdown(summary["memory_parts"], summary["load_estimate"])
    lines += [
        "",
        "| reply | prompt | prefilled | generated | prefill tok/s | decode tok/s | asked for | proposer | "
        "accepted of drafted | paused at token |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summary["speed"]:
        lines.append(
            f"| {row['reply']} | {row['prompt_tokens']} | {row['prefilled_tokens']} | "
            f"{row['generated_tokens']} | {rate(row['prefill_tok_s'])} | "
            f"{rate(row['decode_tok_s'])} | {option_text(row['speculative'])} | {row['proposer']} | "
            f"{row['accepted_tokens']} of {row['proposed_tokens']} | "
            f"{'-' if row['paused_at_token'] is None else row['paused_at_token']} |"
        )
    reasons = {"load": (summary.get("load") or {}).get("fallbacks", [])}
    reasons |= {row["reply"]: row["reasons"] for row in summary["speed"]}
    lines += [
        "",
        *(f"- {name}: {' '.join(text.split())}" for name, texts in reasons.items() for text in texts),
    ]
    return "\n".join(lines) + "\n"


def _card_markdown(card: dict[str, Any], speed: list[dict[str, Any]]) -> list[str]:
    lines = ["", "| on a card of this size | |", "|---|---|", f"| the model loads | {answer(card['loaded'])} |"]
    if card["loaded"]:
        lines += [
            f"| proposers loaded | {', '.join(card['proposers_loaded']) or 'none'} |",
            f"| description correct | {answer(card['description_correct'])} |",
            f"| peak on the card, GiB | {in_gib(card['dedicated_peak_bytes'])} |",
            f"| peak in system memory for the card, GiB | {in_gib(card['shared_peak_bytes'])} |",
        ]
    lines += [
        *(f"| {row['reply']}: decode tok/s | {row['decode_tok_s'] or 0:.1f} |" for row in speed),
        "| free memory told to admission, GiB | "
        f"{', '.join(map(in_gib, card['admission_told_bytes']))} |",
        *(f"| refused: {name} | {' '.join(reason.split())} |" for name, reason in card["refused"].items()),
        "",
        "| free memory of the card | GiB |",
        "|---|---|",
        *(f"| {key} | {in_gib(value)} |" for key, value in card["free_bytes"].items()),
        "",
        DRIVER_NOTE,
    ]
    return lines


def _mac_markdown(mac: dict[str, Any]) -> list[str]:
    lines = [
        "",
        "| on a Mac of this size | |",
        "|---|---|",
        f"| memory beside macOS and other programs, GiB | {in_gib(mac['available_bytes'])} |",
        f"| the GPU's working set, and MLX's limit here, GiB | {in_gib(mac['working_set_bytes'])} |",
        f"| the model loads | {answer(mac['loaded'])} |",
    ]
    if mac["loaded"]:
        lines += [
            f"| proposers loaded | {', '.join(mac['proposers_loaded']) or 'none'} |",
            f"| description correct | {answer(mac['description_correct'])} |",
            f"| highest footprint of the process, GiB | {in_gib(mac['process_footprint_peak_bytes'])} |",
            f"| highest active memory of MLX, GiB | {in_gib(mac['mlx_active_peak_bytes'])} |",
        ]
    lines += [
        "| free memory told to admission, GiB | "
        f"{', '.join(map(in_gib, mac['admission_told_bytes']))} |",
        *(f"| refused: {name} | {' '.join(reason.split())} |" for name, reason in mac["refused"].items()),
    ]
    return lines


def summarize(output: Path) -> bool:
    run = read_json(output / "run.json")
    reference, refusal = output / "reference", load_refusal(output)
    document = read_json(output / "plan.json")
    model = document["model"]
    if document.get("local_copy"):
        model += ", copied to the runner's own disk"
    record_path = output / "record.json"
    if refusal:
        record: dict[str, Any] = {"load_seconds": None, "load": None}
        checked = check_refused_load(refusal, run)
    elif not record_path.is_file():
        record = {"load_seconds": None, "load": None}
        checked = check_corrupt_or_missing_record(f"{record_path.name} is missing", run)
    else:
        try:
            loaded = read_json(record_path)
        except (OSError, json.JSONDecodeError) as error:
            record = {"load_seconds": None, "load": None}
            checked = check_corrupt_or_missing_record(f"{record_path.name} is corrupt: {error}", run)
        else:
            record = loaded if isinstance(loaded, dict) else {"load_seconds": None, "load": None}
            checked = check(loaded, run, reference if reference.is_dir() else None)
    checked["storage"] = run.get("storage")
    summary = {
        "model": model,
        "shard_bytes": run["shard_bytes"],
        "load_seconds": record.get("load_seconds"),
        "load": record.get("load"),
        "load_estimate": record.get("load_estimate"),
        **checked,
    }
    write_json(output / "summary.json", summary)
    text = markdown(summary)
    (output / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return summary["passed"]


@contextmanager
def snapshot_to_run(output: Path, scratch: Path):
    document, snapshot = read_json(output / "plan.json"), snapshot_of(output)
    if document.get("local_copy"):
        with local_snapshot.local_copy(snapshot, scratch) as folder:
            yield folder
        return
    yield snapshot


def _draft_env(document: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {}
    if "draft" in document:
        env[DRAFT_ENV] = document["draft"]
    if "block_draft" in document:
        env[BLOCK_DRAFT_ENV] = document["block_draft"]
    return env


def _draft_paths(document: dict[str, Any]) -> tuple[Path | None, Path | None]:
    draft = Path(document["draft"]) if "draft" in document else None
    block_draft = Path(document["block_draft"]) if "block_draft" in document else None
    return draft, block_draft


def run_command(output: Path, binary: Path, snapshot: Path) -> list[str]:
    command = [
        str(binary),
        "run",
        str(snapshot),
        str(output / "scenario.json"),
        str(output / "record.json"),
    ]
    if (output / "reference").is_dir():
        (output / "trace").mkdir(exist_ok=True)
        command += [str(output / "reference"), str(output / "trace")]
    return command


def finish(output: Path, returncode: int) -> bool:
    passed = summarize(output)
    return passed and returncode == 0


def cuda_required_bytes(
    estimate: dict[str, Any],
    draft: Path | None = None,
    block_draft: Path | None = None,
) -> int:
    """Card VRAM required for `run_on_card`: target estimate plus any staged draft shards and margin."""
    draft_bytes = sum(
        shard_bytes(path) for path in (draft, block_draft) if path is not None and path.is_dir()
    )
    return int(estimate["device_required_bytes"]) + draft_bytes + DEVICE_MARGIN_BYTES


def run(output: Path, snapshot: Path, binary: Path, wait_minutes: float, run_minutes: float) -> bool:
    document = read_json(output / "plan.json")
    draft_path, block_draft_path = _draft_paths(document)
    extra_env = _draft_env(document)
    saved_env = {k: os.environ.get(k) for k in extra_env}
    os.environ.update(extra_env)
    try:
        estimate = json.loads(
            subprocess.run(
                [str(binary), "estimate", str(snapshot)],
                check=True,
                stdout=subprocess.PIPE,
                encoding="utf-8",
                timeout=600,
            ).stdout
        )
        receipt = {
            "estimate": estimate,
            **snapshot_bytes(snapshot, draft_path, block_draft_path),
        }
        passed = []
        for gib in document.get("card_free_gib", []):
            folder, free = folder_of_size(output, f"card-{gib}-gib"), int(gib * GIB)
            result = run_on_card(
                "run",
                run_command(folder, binary, snapshot),
                folder,
                free + HOLDER_BYTES,
                wait_minutes,
                run_minutes,
                free,
                **receipt,
            )
            passed.append(finish(folder, result["returncode"]))
        if passed:
            return all(passed)
        result = run_on_card(
            "run",
            run_command(output, binary, snapshot),
            output,
            cuda_required_bytes(estimate, draft_path, block_draft_path),
            wait_minutes,
            run_minutes,
            **receipt,
        )
        return finish(output, result["returncode"])
    finally:
        for key, prev in saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def run_mlx(output: Path, snapshot: Path, binary: Path, run_minutes: float) -> bool:
    sizes = read_json(output / "plan.json").get("mac_memory_gib", [])
    passed = [
        run_on_mac(
            folder_of_size(output, f"mac-{gib}-gib"),
            snapshot,
            binary,
            run_minutes,
            int(gib * GIB),
        )
        for gib in sizes
    ]
    return all(passed) if passed else run_on_mac(output, snapshot, binary, run_minutes)


def run_on_mac(
    output: Path,
    snapshot: Path,
    binary: Path,
    run_minutes: float,
    memory_bytes: int | None = None,
) -> bool:
    document = read_json(output / "plan.json")
    draft_path, block_draft_path = _draft_paths(document)
    receipt = snapshot_bytes(snapshot, draft_path, block_draft_path)
    cap = document.get("memory_cap_gib") or default_mlx_cap_gib(
        snapshot, draft_path, block_draft_path
    )
    print(f"the run is stopped at a process footprint of {cap} GiB", flush=True)
    command = [
        sys.executable,
        "-I",
        str(REPOSITORY / "scripts/ci/mlx_tree_guard.py"),
        str(cap),
        str(run_minutes * 60),
        "--",
        *run_command(output, binary, snapshot),
    ]
    environ = dict(os.environ) | document.get("env", {}) | _draft_env(document)
    if memory_bytes:
        mac = receipt["mac"] = {
            "memory_bytes": memory_bytes,
            "available_bytes": memory_bytes - MAC_SYSTEM_BYTES,
            "working_set_bytes": working_set_bytes(memory_bytes),
        }
        environ |= {
            ADMISSION_ENV: str(mac["available_bytes"]),
            MLX_LIMIT_ENV: str(mac["working_set_bytes"]),
        }
    log = output / "run.log"
    with log.open("wb") as handle:
        returncode = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, env=environ
        ).returncode
    print(log.read_text(encoding="utf-8", errors="replace"), flush=True)
    write_json(
        output / "run.json",
        {
            "commit": os.environ.get("GITHUB_SHA"),
            "argv": command,
            "returncode": returncode,
            "memory_cap_gib": cap,
            "guard": speculative_bench_campaign.guard_summary(log),
            **receipt,
        },
    )
    return finish(output, returncode)


def reference_python() -> str:
    script = str(REPOSITORY / "scripts/release/gemma4_reference.py")
    subprocess.run(
        ["uv", "sync", "--locked", "--no-build", "--python", sys.executable, "--script", script],
        check=True,
    )
    python = subprocess.run(
        ["uv", "python", "find", "--script", script],
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout.strip()
    subprocess.run(
        [python, "-c", "import torch; assert torch.cuda.is_available(), torch.__version__"],
        check=True,
    )
    return python


def run_reference(output: Path, wait_minutes: float, run_minutes: float) -> bool:
    document = read_json(output / "plan.json")
    described = "describe" in [c["id"] for c in read_json(output / "scenario.json")["conversations"]]
    if document["model"] not in OFFICIAL_PINS or not described:
        raise RequestError(
            "the reference is of an official Gemma 4 BF16 checkpoint's `describe` conversation"
        )
    if "local_copy" in document:
        raise RequestError("local_copy is of a run of the engine, not of the transformers reference")
    snapshot = snapshot_of(output)
    python = reference_python()
    (output / "reference").mkdir(exist_ok=True)
    result = run_on_card(
        "transformers",
        [
            python,
            str(REPOSITORY / "scripts/release/gemma4_reference.py"),
            "--snapshot",
            str(snapshot),
            "--scenario",
            str(output / "scenario.json"),
            "--output",
            str(output / "reference"),
        ],
        output,
        shard_bytes(snapshot) + REFERENCE_MARGIN_BYTES,
        wait_minutes,
        run_minutes,
    )
    print((output / "transformers.stdout.log").read_text(encoding="utf-8", errors="replace"))
    return result["returncode"] == 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "run-mlx", "reference", "check"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in ("run", "run-mlx"):
            command.add_argument("--binary", type=Path, required=True)
            command.add_argument("--scratch", type=Path, required=True)
        if name in ("run", "reference"):
            command.add_argument("--wait-minutes", type=float, default=60)
        if name in ("run", "run-mlx", "reference"):
            command.add_argument("--run-minutes", type=float, default=90)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        if args.command == "plan":
            document, scenario = plan(dict(os.environ))
            write_json(args.output / "plan.json", document)
            write_json(args.output / "scenario.json", scenario)
            print(json.dumps(document, indent=2))
            step_output("reference_run", document.get("reference_run", ""))
            return 0
        document = {} if args.command == "check" else read_json(args.output / "plan.json")
        if args.command in ("run-mlx", "reference") and "card_free_gib" in document:
            raise RequestError("card_free_gib is of the gemma4-cuda run; a Mac has mac_memory_gib")
        if args.command in ("run", "reference") and "mac_memory_gib" in document:
            raise RequestError("mac_memory_gib is of the gemma4-mlx run; a card has card_free_gib")
        if args.command == "reference" and {"draft", "block_draft", "env"} & set(document):
            raise RequestError("draft, block_draft, and env do not apply to gemma4-reference")
        if args.command == "run" and "env" in document:
            raise RequestError("env is of the gemma4-mlx run")
        if args.command in ("run", "run-mlx"):
            binary = args.binary.resolve()
            with snapshot_to_run(args.output, args.scratch) as snapshot:
                passed = (
                    run(args.output, snapshot, binary, args.wait_minutes, args.run_minutes)
                    if args.command == "run"
                    else run_mlx(args.output, snapshot, binary, args.run_minutes)
                )
        elif args.command == "reference":
            passed = run_reference(args.output, args.wait_minutes, args.run_minutes)
        else:
            passed = summarize(args.output)
    except (RequestError, local_snapshot.CopyError) as error:
        print(f"::error::{error}")
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
