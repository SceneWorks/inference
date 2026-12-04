#!/usr/bin/env python3
"""Real-weight acceptance run of Qwen4-35B-A3B (SW-7385).

One run loads one snapshot once, plays scripted conversations against it and checks the record:

* ``describe``: one image and a long instruction, over 2,048 prompt tokens, greedy, thinking off.
* ``chat``: a logbook of over 16,000 tokens, thinking on, a tool call whose result the model must
  use, and a second turn that needs both the result and the logbook.

It also checks that the weights took the device memory their headers say and that the 41 GB n-gram
table did not, and it reports tokens per second.

``plan`` (in the workflow, before anything is downloaded) reads ``$QWEN4_REQUEST``, a JSON object
whose keys are all optional::

    {"model": "hub:<org>/<name>@<40-hex revision>[/<subfolder>]" or an absolute snapshot directory,
     "conversations": ["describe", "chat"],
     "scenario_file": "a scenario in this repository to play as well"}

``run`` (Windows/CUDA) picks a card with room for the load, plays the scenario with the
``run_conversations`` example and checks the record. ``check`` reads a finished record again.
The conversation format is documented in ``core-llm-testkit/src/conversations.rs``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import speculative_bench_campaign, veda_cuda_guard  # noqa: E402

REQUEST_ENV = "QWEN4_REQUEST"
SNAPSHOT_ENV = "QWEN4_SNAPSHOT"
OFFICIAL = "hub:Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"
GIB = 1024**3
MIB = 1024**2
#: Free memory asked for beyond what the load admits against, so the load itself never refuses a
#: card this script admitted a moment earlier.
DEVICE_MARGIN_BYTES = 1 * GIB
#: What a loaded model may hold beyond its weights: the CUDA context, kernels and rope tables.
RESIDENT_MARGIN_BYTES = 4 * GIB
IMAGE = "tests/fixtures/veda_ab/ref_fox.png"  # 1344x768, so 1,008 image tokens and no resize.

PART, PRICE, FAULT_DAY = "KX-4417", "83.15", 283
TOTAL = "249.45"  # three of them
LOG_DAYS = 480
WIND = ("a light westerly", "a steady north wind", "hardly any wind", "a hard easterly",
        "gusts from the south", "a fresh breeze off the sound", "a gale that eased by noon")
SKY = ("low grey cloud until the afternoon", "clear sky from dawn", "fog over the skerries",
       "thin snow in the morning", "long showers and a short rainbow")
WORK = ("cleaned the lower windows and oiled the door hinges",
        "counted the paraffin cans and wrote the total on the store door",
        "painted the rail on the seaward side with the last of the red lead",
        "carried coal from the landing in eleven trips",
        "reset the clock against the wireless signal",
        "repaired the gutter above the boat house with tin and two screws",
        "split driftwood and stacked it under the stair",
        "greased the winch and replaced its split pin",
        "patched the sail cover with canvas from the old awning",
        "swept the lantern room and polished the brass plates",
        "walked the path to the north beacon and cleared the drain")
PARTS = {41: "The store received two spare wicks, part KX-2290, in a damp box.",
         117: "Ordered a new gasket, part KX-3051, because the old one had gone hard.",
         FAULT_DAY: f"The bearing of the lamp carriage, part {PART}, cracked in the night and had "
                    "to be wired together until a replacement comes.",
         402: "Fitted the gasket, part KX-3051, and the pump holds pressure again.",
         431: "Sold the old chain, part KX-1188, to the ferry for its weight in iron."}


class RequestError(ValueError):
    """The dispatched request is not one this script runs."""


def logbook(days: int) -> str:
    """A deterministic keeper's log. No token of the model spans two words, so the word count
    bounds the token count from below without a tokenizer."""
    entries = []
    for day in range(1, days + 1):
        entry = (
            f"Day {day}. The morning brought {WIND[day * 5 % len(WIND)]} and "
            f"{SKY[day * 3 % len(SKY)]}. We {WORK[day * 4 % len(WORK)]}. "
            f"The glass stood at {970 + day * 17 % 61} and the lamp burned {3 + day * 7 % 9} "
            f"litres before sunrise."
        )
        entries.append(entry + (" " + PARTS[day] if day in PARTS else ""))
    return "\n".join(entries)


def describe_conversation() -> dict[str, Any]:
    return {
        "id": "describe",
        "thinking": "off",
        "sampling": "greedy",
        "max_new_tokens": 256,
        "turns": [{
            "images": [IMAGE],
            "text": (
                "The log below was kept at the station where this photograph was taken. It is "
                "background only.\n\n" + logbook(32) + "\n\nDescribe the photograph itself in one "
                "detailed paragraph: the subject and its pose, the colours, the light, the "
                "setting and the mood. Do not retell the log."
            ),
        }],
    }


def chat_conversation() -> dict[str, Any]:
    return {
        "id": "chat",
        "system": "You help the keeper of a remote lighthouse with the station's log and stores.",
        "thinking": "on",
        # The checkpoint's generation_config.json.
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "max_new_tokens": 8192,
        "tools": [{
            "name": "get_part_price",
            "description": "Look up the current unit price of one spare part by its part number.",
            "parameters": {
                "type": "object",
                "properties": {"part_number": {
                    "type": "string", "description": "The part number, for example KX-0001."}},
                "required": ["part_number"],
            },
        }],
        "tool_results": {"get_part_price": json.dumps(
            {"part_number": PART, "unit_price": float(PRICE), "currency": "EUR", "in_stock": 6})},
        "turns": [
            {"text": "This is the station's log.\n\n" + logbook(LOG_DAYS) + "\n\nThe bearing of "
                     "the lamp carriage broke at some point. Find its part number in the log, look "
                     "up its price with the tool, and tell me the part number and the price."},
            {"text": "We want three of them. What do they cost together, and on which day of the "
                     "log did the bearing break?"},
        ],
    }


CONVERSATIONS = {"describe": describe_conversation, "chat": chat_conversation}


def absolute(path: str) -> bool:
    return bool(re.match(r"^(/|[A-Za-z]:[\\/])", path))


def plan(environ: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The validated plan and scenario of ``$QWEN4_REQUEST``."""
    try:
        request = json.loads(environ.get(REQUEST_ENV, "").strip() or "{}")
    except json.JSONDecodeError as error:
        raise RequestError(f"{REQUEST_ENV} is not JSON: {error}") from error
    if not isinstance(request, dict):
        raise RequestError(f"{REQUEST_ENV} must be a JSON object")
    unknown = set(request) - {"model", "conversations", "scenario_file"}
    if unknown:
        raise RequestError(f"{REQUEST_ENV} has unknown keys {sorted(unknown)}")

    model = request.get("model", OFFICIAL)
    if not isinstance(model, str) or any(ord(c) < 32 for c in model):
        raise RequestError("model must be a one-line string")
    try:
        pin = speculative_bench_campaign.hub_pin(model, environ, "model")
    except speculative_bench_campaign.MatrixError as error:
        raise RequestError(str(error)) from error
    if pin is None and not absolute(model):
        raise RequestError(f"model must be a hub: pin or an absolute directory, got {model!r}")

    names = request.get("conversations", list(CONVERSATIONS))
    if not isinstance(names, list) or any(name not in CONVERSATIONS for name in names):
        raise RequestError(f"conversations must be a list from {sorted(CONVERSATIONS)}")
    conversations = [CONVERSATIONS[name]() for name in names]
    if "scenario_file" in request:
        path = (REPOSITORY / str(request["scenario_file"])).resolve()
        if not path.is_relative_to(REPOSITORY) or not path.is_file():
            raise RequestError(f"scenario_file {request['scenario_file']!r} is not in this repository")
        conversations += json.loads(path.read_text(encoding="utf-8"))["conversations"]
    if not conversations:
        raise RequestError("the request plays no conversation")
    for conversation in conversations:
        for turn in conversation["turns"]:
            turn["images"] = [str(REPOSITORY / image) for image in turn.get("images", [])]
            for image in turn["images"]:
                if not Path(image).is_file():
                    raise RequestError(f"image {image} does not exist")

    snapshot, source = pin or (model, None)
    document = {"model": model, "snapshot": snapshot}
    if source:
        # The shape scripts/ci/stage_pinned_hub_snapshots.py stages.
        document |= {"asset_setup": "hub-snapshots", "hub_snapshots": {SNAPSHOT_ENV: source}}
    return document, {"conversations": conversations}


def shard_bytes(snapshot: Path) -> int:
    return sum(path.stat().st_size for path in snapshot.glob("*.safetensors"))


def check(record: dict[str, Any], shards: int) -> dict[str, Any]:
    """What the record shows: ``{"passed", "checks", "memory", "speed"}``."""
    checks: list[dict[str, Any]] = []

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})

    speed = []
    for conversation in record["conversations"]:
        name, replies = conversation["id"], conversation["replies"]
        expect(f"{name}: finished", conversation["error"] is None, conversation["error"])
        for reply in replies:
            sample = reply["sample"]
            prefilled = reply["prompt_tokens"] - (sample["prefix_hit_tokens"] or 0)
            speed.append({
                "reply": f"{name} {reply['turn']}.{reply['round']}",
                "prompt_tokens": reply["prompt_tokens"],
                "prefilled_tokens": prefilled,
                "generated_tokens": sample["generated_tokens"],
                "prefill_tok_s": prefilled / (sample["prefill_ms"] / 1e3) if sample["prefill_ms"] else None,
                "decode_tok_s": sample["decode_tok_s"],
                "proposer": (reply["decode"] or {}).get("proposer"),
                "peak_memory_bytes": sample["peak_memory_bytes"],
            })
        if conversation["error"] is None and name == "describe":
            check_describe(replies, expect)
        if conversation["error"] is None and name == "chat":
            check_chat(replies, expect)
    memory = check_memory(record, shards, expect)
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "memory": memory,
            "speed": speed}


def check_describe(replies: list[dict[str, Any]], expect) -> None:
    reply = replies[0]
    expect("describe: the prompt is over 2,048 tokens", reply["prompt_tokens"] > 2048,
           reply["prompt_tokens"])
    expect("describe: at least 64 tokens", reply["sample"]["generated_tokens"] >= 64,
           reply["sample"]["generated_tokens"])
    expect("describe: no thinking", not reply["thinking"], reply["thinking"])
    # The prompt never names the animal, so the word can only come from the picture.
    expect("describe: names the fox in the picture", "fox" in reply["text"].lower(), reply["text"])


def check_chat(replies: list[dict[str, Any]], expect) -> None:
    shortest = min(reply["prompt_tokens"] for reply in replies)
    expect("chat: every prompt is over 16,000 tokens", shortest > 16_000, shortest)
    ends = [reply["finish_reason"] for reply in replies]
    expect("chat: every reply ends by itself", set(ends) == {"stop"}, ends)
    for turn in (0, 1):
        thinking = [len(r["thinking"] or "") for r in replies if r["turn"] == turn]
        expect(f"chat: turn {turn} thinks", any(thinking), thinking)
    calls = [call for reply in replies if reply["turn"] == 0 for call in reply["tool_calls"]]
    wanted = {"name": "get_part_price", "arguments": {"part_number": PART}}
    expect("chat: calls the tool with the part number from the log", wanted in calls, calls)
    first, second = ([r["text"] for r in replies if r["turn"] == turn][-1] for turn in (0, 1))
    expect("chat: answers with the tool's price", PRICE in first, first)
    expect("chat: the next turn computes with that price", TOTAL in second, second)
    expect("chat: the next turn finds the day in the log",
           re.search(rf"\b{FAULT_DAY}\b", second), second)


def check_memory(record: dict[str, Any], shards: int, expect) -> dict[str, Any] | None:
    """The device memory the model took, against the weights without the n-gram table. `None` when
    the record has no device readings (a CPU run)."""
    before, after = record["device_bytes_before_load"], record["device_bytes_after_load"]
    if before is None or after is None:
        return None
    weights = record["load_estimate"]["payload_bytes"]
    peaks = [record["device_bytes_load_peak"]] + [
        reply["sample"]["peak_memory_bytes"]
        for conversation in record["conversations"] for reply in conversation["replies"]]
    memory = {
        "weights_without_table_bytes": weights,
        "table_bytes": shards - weights,
        "other_use_before_load_bytes": before,
        "resident_bytes": after - before,
        "peak_bytes": max(peaks) - before,
    }
    expect("memory: the loaded model holds its weights and not the n-gram table",
           weights * 0.9 <= memory["resident_bytes"] <= weights + RESIDENT_MARGIN_BYTES,
           memory["resident_bytes"])
    expect("memory: the peak is below the weights plus the n-gram table",
           memory["peak_bytes"] < shards, memory["peak_bytes"])
    return memory


def markdown(summary: dict[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    lines = [f"## Qwen4 acceptance: {'PASS' if summary['passed'] else 'FAIL'}", "",
             f"Model `{summary['model']}`, loaded in {summary['load_seconds']:.0f} s.", ""]
    for item in summary["checks"]:
        lines.append(f"- {'pass' if item['passed'] else '**FAIL**'}: {item['check']}")
    if summary["memory"]:
        lines += ["", "| device memory | GiB |", "|---|---|"]
        lines += [f"| {key.removesuffix('_bytes').replace('_', ' ')} | {value / GIB:.2f} |"
                  for key, value in summary["memory"].items()]
    lines += ["", "| reply | prompt | prefilled | generated | prefill tok/s | decode tok/s | proposer |",
              "|---|---|---|---|---|---|---|"]
    for row in summary["speed"]:
        lines.append(f"| {row['reply']} | {row['prompt_tokens']} | {row['prefilled_tokens']} | "
                     f"{row['generated_tokens']} | {rate(row['prefill_tok_s'])} | "
                     f"{rate(row['decode_tok_s'])} | {row['proposer']} |")
    return "\n".join(lines) + "\n"


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(output: Path, shards: int) -> bool:
    record = read_json(output / "record.json")
    summary = {"model": read_json(output / "plan.json")["model"], "shard_bytes": shards,
               "load_seconds": record["load_seconds"], "load": record["load"],
               **check(record, shards)}
    write_json(output / "summary.json", summary)
    text = markdown(summary)
    (output / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return summary["passed"]


def claim_card(output: Path, required_bytes: int, wait_minutes: float):
    """Whichever card has the room, waiting while other jobs hold it."""
    required_mib = -(-required_bytes // MIB)
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        try:
            return veda_cuda_guard.claim_device(output, required_mib)
        except RuntimeError as error:
            if time.monotonic() >= deadline:
                raise
            print(f"waiting for a card with {required_mib} MiB free: {error}", flush=True)
            time.sleep(30)


def run(output: Path, binary: Path, wait_minutes: float, run_minutes: float) -> bool:
    from scripts.media_campaign_windows import WindowsJob

    snapshot = Path(read_json(output / "plan.json")["snapshot"])
    if not (snapshot / "config.json").is_file():
        raise RequestError(f"{snapshot} has no config.json")
    estimate = json.loads(subprocess.run(
        [str(binary), "estimate", str(snapshot)], check=True, stdout=subprocess.PIPE,
        encoding="utf-8", timeout=600).stdout)
    device, lock, baseline = claim_card(
        output, estimate["device_required_bytes"] + DEVICE_MARGIN_BYTES, wait_minutes)
    with lock:  # the host-global lock on this card, held until the process has exited
        print(f"running on GPU {device['index']} ({device['uuid']}), {device['free_mib']} MiB free",
              flush=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
        result = veda_cuda_guard.execute_owned(
            "run", [str(binary), "run", str(snapshot), str(output / "scenario.json"),
                    str(output / "record.json")],
            output, time.monotonic() + run_minutes * 60, WindowsJob)
    write_json(output / "run.json", {"commit": os.environ.get("GITHUB_SHA"), "device": device,
                                     "baseline": baseline, "estimate": estimate, **result})
    if result["returncode"] != 0:
        sys.stderr.write((output / "run.stderr.log").read_text(encoding="utf-8", errors="replace"))
        if not (output / "record.json").is_file():
            return False
    return summarize(output, shard_bytes(snapshot)) and result["returncode"] == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "check"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--binary", type=Path, required=True)
            command.add_argument("--wait-minutes", type=float, default=60)
            command.add_argument("--run-minutes", type=float, default=90)
        if name == "check":
            command.add_argument("--shard-bytes", type=int, required=True)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # a Windows runner's default cannot print a model's text
        stream.reconfigure(encoding="utf-8")
    try:
        if args.command == "plan":
            document, scenario = plan(dict(os.environ))
            write_json(args.output / "plan.json", document)
            write_json(args.output / "scenario.json", scenario)
            print(json.dumps(document, indent=2))
            return 0
        if args.command == "run":
            passed = run(args.output, args.binary.resolve(), args.wait_minutes, args.run_minutes)
        else:
            passed = summarize(args.output, args.shard_bytes)
    except RequestError as error:
        print(f"::error::{error}")
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
