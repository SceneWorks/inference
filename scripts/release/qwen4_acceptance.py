#!/usr/bin/env python3
"""Real-weight acceptance run of Qwen4-35B-A3B (SW-7385).

One run loads one snapshot once, plays scripted conversations against it and checks the record:

* ``describe``: one image and a long instruction, over 2,048 prompt tokens, greedy, thinking off.
* ``chat``: a logbook of over 16,000 tokens, thinking on, a tool call whose result the model must
  use, and a second turn that needs both the result and the logbook.

It also checks that the weights took the device memory their headers say and that the 41 GB n-gram
table did not, and it reports tokens per second.

Given what transformers made of the ``describe`` request (``reference``, a run of its own), it also
compares the two stage by stage: token ids, positions, pixels, vision features, the logits of every
position over the same tokens, and the first 64 greedy tokens.

``plan`` (in the workflow, before anything is downloaded) reads ``$QWEN4_REQUEST``, a JSON object
whose keys are all optional::

    {"model": "hub:<org>/<name>@<40-hex revision>[/<subfolder>]" or an absolute snapshot directory,
     "prepare": "q4" or "q8", to run that tier of a `hub:` model, built by this run and deleted after it,
     "local_copy": true to run from a copy on the runner's own disk, made by this run and deleted after it,
     "conversations": ["describe", "chat"],
     "scenario_file": "a scenario in this repository to play as well",
     "speculative": what every conversation drafts with, an option of the speculative benchmark: "off",
                    {"proposer": "mtp", "depth": "recommended"}, .. Without it, "auto" as the products ask
                    for, or what a conversation of the scenario file names itself,
     "reference_run": the id of the workflow run that recorded the transformers reference,
     "profile": true to time the parts of a decode step instead of playing conversations,
     "table_read_failure": true to break the n-gram table in the middle of a reply instead of playing
                           conversations (SW-7389): first its files are removed (and put back, after which a
                           short reply must succeed), then truncated; each broken reply must end with the
                           error that names the table file, and the same process must then load
                           `second_model` and reply. It changes the table files, so it runs only on a copy
                           the run owns (`prepare` or `local_copy`),
     "second_model": the model `table_read_failure` loads next, a `hub:` pin or an absolute directory
                     (by default Qwen3-VL-4B-Instruct, which the runners hold already),
     "memory_cap_gib": the process footprint at which the MLX run is stopped,
     "card_free_gib": 22.5 or [23.5, 22.5], to play the scenario with only so much of the CUDA card free,
     "mac_memory_gib": 32 or [32, 36, 48], to play the scenario as Macs with so much memory would,
     "mac_runner": the runner label an MLX job uses, "rw-llm" (the default) or "cv-validation",
     "draft": a block draft to load beside the model, a `hub:` pin or an absolute directory, at its default q8
              (MLX only, SW-F394),
     "lora": "reference" for the independent PEFT run, or "q4", "q8", "bf16" for native acceptance,
             with the PEFT reference run ID (see docs/guide/qwen4-lora-serving.md),
     "env": {"MLX_LLM_KERNEL_TRACE": "1", "MLX_LLM_GDN_KERNEL": "0", ..}, switches of the MLX run (`RUN_SWITCHES`)}

``run`` (Windows/CUDA) picks a card with room for the load, plays the scenario with the
``run_conversations`` example and checks the record, against ``<output>/reference`` when that exists.
With ``card_free_gib`` it does so once per value, in ``<output>/card-<value>-gib``, while
``cuda_card_holder.py`` holds the rest of the card. The values are what is free before the run's process
has its CUDA context, which takes some hundred MiB, as on a card of that size. Windows tells the run that
the memory the holder has is free, because it would move that away, so the run starts with
``SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES``, which caps what the model may count on, and lowers it before
each request by what it holds by then. What the summary says is what a user of such a card gets, which may
be that the model or a request is refused. Such a run fails like any other. It also fails when Windows kept
part of the model in system memory, and, as one to repeat, when another amount was free on the card.
``run-mlx`` does the same on a Mac, under ``mlx_tree_guard.py`` at the stated cap. Its summary has what the
process held part by part: the load, and the image, prompt and decode of each request.
With ``mac_memory_gib`` it does so once per value, in ``<output>/mac-<value>-gib``. The run is told that only
the memory is available which a Mac of that size has beside macOS and other programs (``MAC_SYSTEM_BYTES``),
less what the run holds by then, and MLX releases freed buffers at the GPU's working set of such a Mac, at
most 5% later than it would there. It fails where MLX's arrays pass that working set, where such a Mac is slow
and where this run's MLX waits for running work, which such a Mac does only later. Nothing holds the
rest of the memory, so a run could take more than it was told of. One that does fails.
``reference`` (Windows/CUDA) runs ``qwen4_reference.py`` on a card with room into the same directory.
``check`` reads a finished record again.
``compare-profiles --base <profile.json> --task <profile.json> --output <json>`` gives the decode speed change of
each pass of two ``"profile": true`` runs of the same request (one at the base ref, one at the task ref), and of
the table's cold and warm reads where the MLX profile timed them (SW-7389).
The conversation format is documented in ``core-llm-testkit/src/conversations.rs``.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext, suppress
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import local_snapshot, wddm_process_memory as wddm  # noqa: E402
from scripts.release import qwen4_lora  # noqa: E402
from scripts.ci.qwen38_full_tiers import headroom  # noqa: E402
from scripts.release import speculative_bench_campaign, veda_cuda_guard  # noqa: E402

REQUEST_ENV = "QWEN4_REQUEST"
SNAPSHOT_ENV = "QWEN4_SNAPSHOT"
#: Where the draft of a request with `draft` is staged, and how `run_conversations` is told of it.
DRAFT_SNAPSHOT_ENV, DRAFT_ENV = "QWEN4_DRAFT_SNAPSHOT", "RUN_CONVERSATIONS_DRAFT"
#: Where the `second_model` of a `table_read_failure` request is staged.
SECOND_SNAPSHOT_ENV = "QWEN4_SECOND_SNAPSHOT"
#: The model a `table_read_failure` run loads after the cut, unless the request names another: small, and in
#: the Hub cache of both runners already (the Iris text encoder).
SECOND_MODEL = "hub:Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"
#: The switches a request's `env` may set on the MLX run, to "0" or "1".
RUN_SWITCHES = ("MLX_LLM_KERNEL_TRACE", "MLX_LLM_GDN_KERNEL", "MLX_LLM_PIPELINING", "MLX_LLM_DEVICE_SAMPLER",
                "MLX_LLM_FUSED_ROTATION")
OFFICIAL = "hub:Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"
GIB = 1024**3
#: What `prepare_snapshot` writes for a Qwen4-35B-A3B tier, in GB, rounded up.
TIER_GB = {"q4": 34, "q8": 62}
#: The footprint at which preparing a tier with MLX is stopped. It holds one 5 GB file at a time.
PREPARE_CAP_GIB = 16
#: Free memory asked for beyond what the load admits against, so the load itself never refuses a
#: card this script admitted a moment earlier.
DEVICE_MARGIN_BYTES = 1 * GIB
#: The default cap of an MLX run beyond its weights: the caches and activations of a context over
#: 16,000 tokens, and the buffers the allocator keeps.
MLX_MARGIN_GIB = 20
#: What a model may hold beyond its weights between two requests: the MTP head, the CUDA context,
#: kernels, rope tables and the prefix cache.
RESIDENT_MARGIN_BYTES = 6 * GIB
#: What the transformers reference needs beyond its weights: the logits of the whole sequence, the
#: eager attention's scores and the float32 copy of the vision tower.
REFERENCE_MARGIN_BYTES = 12 * GIB
#: Free memory a card must have beyond what `card_free_gib` leaves, for the CUDA context of the holder.
HOLDER_BYTES = 1 * GIB
#: How far the free memory may be from the asked one for a run to be one of a card of that size.
CARD_TOLERANCE_BYTES = GIB // 2
#: `core_llm::AVAILABLE_MEMORY_OVERRIDE`.
ADMISSION_ENV = "SCENEWORKS_LLM_AVAILABLE_MEMORY_BYTES"
#: What a run may have in system memory for the card before it counts as part of the model.
SHARED_BYTES = 1 * GIB
#: How long the holder may take for a reading; the first comes after it has taken the memory.
HOLDER_SECONDS = 300
#: Runs 47446059370 and 47448870764 were of the same commit, tier and driver, with a filled card and without.
DRIVER_NOTE = (
    "The sizes `reported by the driver` below are not memory of the model. Next to a process that fills the card, "
    "Windows makes the driver's figure about twice what the model has there, also while that process keeps all "
    "of its own memory on the card. No check uses them.")
#: How long the driver may take to free the memory of a run that ended.
RELEASE_SECONDS = 30
HOLDER = REPOSITORY / "scripts/release/cuda_card_holder.py"
#: What macOS and the programs beside this one hold of a Mac's memory. A guess, on the low side for a Mac in
#: use: the idle runner of run 47456115677, with 128 GiB, had 120.3 free.
MAC_SYSTEM_BYTES = 8 * GIB
#: The GPU's working set that Metal recommends for a Mac of so many GiB, in bytes, on macOS 26 and later, as
#: llama.cpp logs it in MB of a million bytes: 25769.80 of 32 GiB (ggml-org/llama.cpp#24413), 30150.67 of 36
#: (ollama/ollama#19905), 40200.90 of 48 (ggml-org/llama.cpp#20141) and 55662.79 of 64 (ggml-org/llama.cpp#21104).
#:
#: It is where MLX 0.32 releases the freed buffers it keeps, at 95% of it (`gc_limit_` in
#: mlx/backend/metal/allocator.cpp). Past it the GPU is slow: mlx-lm warns of a model near it that "This can be
#: slow" and has macOS wire more memory, which SceneWorks does not. MLX does not stop there: it waits for running
#: work only once its arrays pass its memory limit, which is 95% of the Mac's memory there (`block_limit_`, and
#: `eval_impl` in mlx/transforms.cpp).
MAC_WORKING_SETS = {32: 25_769_800_000, 36: 30_150_670_000, 48: 40_200_900_000, 64: 55_662_790_000}
#: The part of a Mac's memory taken as its working set where it is not known: less than any of those.
MAC_WORKING_SET = 0.75
#: `MLX_LIMIT` of the MLX `run_conversations` example.
MLX_LIMIT_ENV = "RUN_CONVERSATIONS_MLX_LIMIT_BYTES"
#: A load or a request the model refused because it does not fit, as `core_llm` words it.
REFUSAL = re.compile("loading this model requires an estimated|request requires an estimated")
#: What a reply's decode record says when the MTP head is loaded and the request had no room for it.
HEAD_LEFT_OUT = "drafting with the MTP head did not fit"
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


# The labels the `runs-on` of the MLX jobs can give.
MAC_RUNNERS = ("rw-llm", "cv-validation")


def read_request(environ: dict[str, str], allowed: set[str]) -> dict[str, Any]:
    """``$QWEN4_REQUEST``, whose keys are `allowed` and the workflow's own `mac_runner`."""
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


def run_id(request: dict[str, Any], key: str) -> str:
    if not re.fullmatch(r"[0-9]+", str(request[key])):
        raise RequestError(f"{key} must be a workflow run id")
    return str(request[key])


def step_output(name: str, value: str) -> None:
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{name}={value}\n")


def plan(environ: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The validated plan and scenario of ``$QWEN4_REQUEST``."""
    request = read_request(environ, {
        "local_copy", "draft", "env", "table_read_failure", "second_model",
        "model", "prepare", "conversations", "scenario_file", "speculative", "reference_run", "profile",
        "memory_cap_gib", "card_free_gib", "mac_memory_gib", "lora", "optimized_anchor"})
    if "lora" in request:
        return plan_lora(request, environ)
    if "optimized_anchor" in request:
        raise RequestError("optimized_anchor is only an input to Qwen 4 LoRA qualification")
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

    if "reference_run" in request:
        if "speculative" in request:
            raise RequestError("a run compared with the reference decodes plainly, so it takes no speculative")
    else:
        for conversation in conversations:
            option = request.get("speculative", conversation.get("speculative", "auto"))
            try:
                speculative_bench_campaign._option(option, "speculative")
            except speculative_bench_campaign.MatrixError as error:
                raise RequestError(str(error)) from error
            conversation["speculative"] = option

    profile = request.get("profile", False)
    if type(profile) is not bool or profile and set(request) & {
            "conversations", "scenario_file", "speculative", "reference_run"}:
        raise RequestError("profile must be true or false, and a profile plays no conversation")

    failure = request.get("table_read_failure", False)
    if type(failure) is not bool:
        raise RequestError("table_read_failure must be true or false")
    if failure and set(request) & {"conversations", "scenario_file", "speculative", "reference_run", "profile",
                                   "card_free_gib", "mac_memory_gib", "draft"}:
        raise RequestError("table_read_failure plays no conversation, and takes no profile, draft or size")
    if failure and "prepare" not in request and request.get("local_copy") is not True:
        raise RequestError("table_read_failure removes and truncates the table, so it runs on a copy the run owns: "
                           "`prepare` or `local_copy`")
    if "second_model" in request and not failure:
        raise RequestError("second_model is of a table_read_failure run")
    second, second_source = (request.get("second_model", SECOND_MODEL), None) if failure else (None, None)
    if second is not None:
        if not isinstance(second, str) or any(ord(c) < 32 for c in second):
            raise RequestError("second_model must be a one-line string")
        try:
            second_pin = speculative_bench_campaign.hub_pin(second, environ, "second_model")
        except speculative_bench_campaign.MatrixError as error:
            raise RequestError(str(error)) from error
        if second_pin is None and not absolute(second):
            raise RequestError(f"second_model must be a hub: pin or an absolute directory, got {second!r}")
        second, second_source = second_pin or (second, None)

    cap = request.get("memory_cap_gib")
    if cap is not None and (type(cap) not in (int, float) or not 8 <= cap <= 110):
        raise RequestError("memory_cap_gib must be a number from 8 to 110")

    sizes = {}
    for key, least, most in (("card_free_gib", 4, 90), ("mac_memory_gib", 16, 128)):
        values = request.get(key, [])
        values = values if isinstance(values, list) else [values]
        if (key in request and not values or len(set(map(str, values))) != len(values)
                or any(type(gib) not in (int, float) or not least <= gib <= most for gib in values)):
            raise RequestError(f"{key} must be a number from {least} to {most}, or a list of different ones")
        if values and set(request) & {"reference_run", "profile"}:
            raise RequestError(f"{key} plays conversations only, without a reference or a profile")
        if values:
            sizes[key] = values
    if len(sizes) > 1:
        raise RequestError("card_free_gib is of the CUDA run and mac_memory_gib of the MLX run, so a request has one")

    draft, draft_source = request.get("draft"), None
    if draft is not None:
        if not isinstance(draft, str) or any(ord(c) < 32 for c in draft):
            raise RequestError("draft must be a one-line string")
        try:
            draft_pin = speculative_bench_campaign.hub_pin(draft, environ, "draft")
        except speculative_bench_campaign.MatrixError as error:
            raise RequestError(str(error)) from error
        if draft_pin is None and not absolute(draft):
            raise RequestError(f"draft must be a hub: pin or an absolute directory, got {draft!r}")
        draft, draft_source = draft_pin or (draft, None)
    switches = request.get("env", {})
    if not isinstance(switches, dict) or any(
            name not in RUN_SWITCHES or value not in ("0", "1") for name, value in switches.items()):
        raise RequestError(f"env sets switches of {RUN_SWITCHES} to \"0\" or \"1\"")

    snapshot, source = pin or (model, None)
    document = {"model": model, "snapshot": snapshot, **sizes}
    if draft is not None:
        document["draft"] = draft
    if switches:
        document["env"] = switches
    if profile:
        document["profile"] = True
    if failure:
        document |= {"table_read_failure": True, "second_model": second}
    if cap is not None:
        document["memory_cap_gib"] = cap
    if "prepare" in request:
        if request["prepare"] not in TIER_GB or source is None or source["subfolder"]:
            raise RequestError("prepare is q4 or q8, of a hub: pin of a whole repository")
        document["prepare"] = request["prepare"]
    if request.get("local_copy", False) is not False:
        if request["local_copy"] is not True or "prepare" in request:
            raise RequestError("local_copy must be true or false, and a prepared tier is on the local disk already")
        document["local_copy"] = True
    if "reference_run" in request:
        if model != OFFICIAL or "prepare" in request or "describe" not in names:
            raise RequestError("the reference is of the official bf16 checkpoint's `describe` conversation")
        document["reference_run"] = run_id(request, "reference_run")
    staged = {name: pin for name, pin in ((SNAPSHOT_ENV, source), (DRAFT_SNAPSHOT_ENV, draft_source),
                                          (SECOND_SNAPSHOT_ENV, second_source)) if pin}
    if staged:
        # The shape scripts/ci/stage_pinned_hub_snapshots.py stages.
        document |= {"asset_setup": "hub-snapshots", "hub_snapshots": staged}
    return document, {"conversations": conversations}


def plan_lora(request: dict, environ: dict[str, str]) -> tuple[dict, dict]:
    """Keep the existing physical memory selectors and bind the closed proof inputs."""
    sizing, route, build = qwen4_lora.plan_input(request, environ.get("QWEN4_PROFILE", ""))
    legacy = sizing | {"model": qwen4_lora.hub(build), "conversations": ["describe"], "speculative": "off"}
    document, _ = plan(environ | {REQUEST_ENV: json.dumps(legacy)})
    adapter = qwen4_lora.fixture()["adapter"]
    try:
        adapter_path, binding = speculative_bench_campaign.hub_pin(
            qwen4_lora.hub(adapter), environ, "adapter")
    except speculative_bench_campaign.MatrixError as error:
        raise RequestError(str(error)) from error
    document["hub_snapshots"][qwen4_lora.ADAPTER_ENV] = binding
    document["lora"] = {"mode": request["lora"], "route": route, "adapter_path": adapter_path,
                        "adapter_digest": adapter["digest"], "base_pin": document["model"],
                        "optimized_anchor": request.get("optimized_anchor", False)}
    if "reference_run" in request:
        document["reference_run"] = request["reference_run"]
    return document, qwen4_lora.scenario()


def lora_args(document: dict) -> list[str]:
    mode = document.get("lora")
    if mode is None:
        return []
    adapter_path = Path(mode["adapter_path"])
    adapter = qwen4_lora.check_adapter(adapter_path)
    return [str(adapter_path), adapter["digest"]]


def shard_bytes(snapshot: Path) -> int:
    return sum(path.stat().st_size for path in snapshot.glob("*.safetensors"))


def check(record: dict[str, Any], run: dict[str, Any], reference: Path | None = None) -> dict[str, Any]:
    """What the record shows: ``{"passed", "checks", "memory", "speed", "reference"}``. `run`
    has the snapshot's `shard_bytes` and `weight_bytes` and, on a Mac, the `guard`'s summary. `reference`
    is the directory of the transformers reference; the run's own files are in its sibling `trace`."""
    checks: list[dict[str, Any]] = []

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})

    if run.get("returncode"):  # the record has what it had finished
        expect("the run ended without an error", False, f"exit code {run['returncode']}")
    speed = []
    for conversation in record["conversations"]:
        name, replies = conversation["id"], conversation["replies"]
        expect(f"{name}: finished", conversation["error"] is None, conversation["error"])
        for reply in replies:
            sample = reply["sample"]
            prefilled = reply["prompt_tokens"] - (sample["prefix_hit_tokens"] or 0)
            decode = reply["decode"] or {}
            reasons = [*decode.get("fallbacks", []), (decode.get("adaptive_speculative") or {}).get("plain_reason")]
            speed.append({
                "reply": f"{name} {reply['turn']}.{reply['round']}",
                "prompt_tokens": reply["prompt_tokens"],
                "prefilled_tokens": prefilled,
                "generated_tokens": sample["generated_tokens"],
                "prefill_tok_s": prefilled / (sample["prefill_ms"] / 1e3) if sample["prefill_ms"] else None,
                "decode_tok_s": sample["decode_tok_s"],
                "speculative": conversation.get("speculative"),
                "proposer": decode.get("proposer"),
                "proposed_tokens": decode.get("proposed_tokens"),
                "accepted_tokens": decode.get("accepted_tokens"),
                "paused_at_token": decode.get("speculative_demoted_at"),
                "reasons": list(dict.fromkeys(filter(None, reasons))),
                "peak_memory_bytes": sample["peak_memory_bytes"],
            })
        if conversation["error"] is None and name == "describe":
            check_describe(replies, expect)
        if conversation["error"] is None and name == "chat":
            check_chat(replies, expect)
    if not {"card", "mac"} & set(run):  # one with room
        check_auto(record, expect)
    memory = check_memory(record, run, expect)
    compared = None
    if reference is not None:
        trace = reference.parent / "trace"
        replies = next(c for c in record["conversations"] if c["id"] == "describe")["replies"]
        traced = (trace / "sequence.json").is_file()
        expect("reference: the run wrote its side of the comparison", traced and bool(replies), None)
        if traced and replies:
            compared = compare_reference(
                read_json(reference / "reference.json"), read_json(trace / "sequence.json"),
                replies[0]["token_ids"], (reference, trace), expect)
    card = check_card(record, run, {}, checks, expect) if "card" in run else None
    mac = check_mac(record, run, {}, checks, expect) if "mac" in run else None
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "memory": memory,
            "memory_parts": memory_parts(record), "speed": speed, "reference": compared, "card": card, "mac": mac}


def check_refused_load(reason: str, run: dict[str, Any]) -> dict[str, Any]:
    """`check` of a run that has no record because the model was not loaded."""
    checks = [{"check": "the model loads", "passed": False, "observed": reason}]

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})
    refused = {"load": reason}
    card = check_card(None, run, refused, checks, expect) if "card" in run else None
    mac = check_mac(None, run, refused, checks, expect) if "mac" in run else None
    return {"passed": False, "checks": checks, "memory": None, "memory_parts": [], "speed": [], "reference": None,
            "card": card, "mac": mac}


def answered(record: dict[str, Any] | None, refused: dict[str, str], checks: list[dict[str, Any]]) -> dict[str, Any]:
    """What the model did on a machine of a stated size. `record` is `None` and `refused` has the reason when it
    was not loaded."""
    described = [c["passed"] for c in checks if c["check"].startswith("describe:")]
    conversations = record["conversations"] if record else []
    replies = [(f"{c['id']} {r['turn']}.{r['round']}", r["decode"] or {}) for c in conversations for r in c["replies"]]
    return {
        "loaded": record is not None,
        "refused": refused | {
            c["id"]: c["error"] for c in conversations if c["error"] and REFUSAL.search(c["error"])},
        "description_correct": all(described) if described else None,
        "mtp_head_loaded": record and "mtp" in record["proposers"],
        "replies_drafted_with_the_mtp_head": [name for name, decode in replies if decode.get("proposer") == "mtp"],
        "replies_without_the_loaded_mtp_head": [
            name for name, decode in replies if any(HEAD_LEFT_OUT in text for text in decode.get("fallbacks", []))],
    }


def working_set_bytes(memory_bytes: int) -> int:
    gib, rest = divmod(memory_bytes, GIB)
    return MAC_WORKING_SETS[gib] if not rest and gib in MAC_WORKING_SETS else int(memory_bytes * MAC_WORKING_SET)


def check_mac(record: dict[str, Any] | None, run: dict[str, Any], refused: dict[str, str],
              checks: list[dict[str, Any]], expect) -> dict[str, Any]:
    """What a user of a Mac of the size in `run`'s `mac` gets, and whether the run took no more than it has."""
    mac, footprint, active = run["mac"], (run["guard"] or {}).get("max_process_lifetime_max_bytes"), None
    if record:
        active = max(row["mlx_active_bytes"] for row in memory_parts(record))
        expect("mac: the process stayed within the memory such a Mac has for it",
               footprint is not None and footprint <= mac["available_bytes"], footprint)
        expect("mac: MLX's arrays stayed within the GPU's working set on such a Mac, so the run was never held back",
               active <= mac["working_set_bytes"], active)
    told = [request["admission_told_bytes"] for request in (record or {}).get("memory_requests", [])]
    return {
        **answered(record, refused, checks), **mac,
        "process_footprint_peak_bytes": footprint,
        "mlx_active_peak_bytes": active,
        "admission_told_bytes": [mac["available_bytes"], *told],
    }


def memory_parts(record: dict[str, Any]) -> list[dict[str, Any]]:
    """What the process held, moment by moment, on a Mac. The footprint and the active memory of a part are its
    highest. `cache` and `rest` are of the highest sample, and of it the footprint is `active` + `cache` + `rest`,
    but `active` there may be below the part's highest."""
    if "memory_load" not in record:
        return []
    rows = []

    def moment(when: str, reading: dict[str, int]) -> None:
        rows.append({"when": when, **reading, "sampled": reading})

    def parts(of: str, peaks: list[dict[str, Any]]) -> None:
        rows.extend({
            "when": f"{of}{peak['part']}", "footprint_bytes": peak["footprint_peak_bytes"],
            "mlx_active_bytes": peak["mlx_active_peak_bytes"], "mlx_cache_bytes": peak["mlx_cache_peak_bytes"],
            "sampled": peak["highest_sample"]} for peak in peaks)

    moment("before the load", record["memory_before_load"])
    parts("", record["memory_load"])
    moment("after the load", record["memory_after_load"])
    replies = (f"{c['id']} {r['turn']}.{r['round']}" for c in record["conversations"] for r in c["replies"])
    for request in record.get("memory_requests", []):  # which a run that died did not write
        name = "a failed request" if request["error"] else next(replies)
        moment(f"{name}: before", request["before"])
        parts(f"{name}: ", request["parts"])
        moment(f"{name}: after", request["after"])
    return rows


def check_card(record: dict[str, Any] | None, run: dict[str, Any], refused: dict[str, str],
               checks: list[dict[str, Any]], expect) -> dict[str, Any]:
    """What a user of a card with the free memory of `run`'s `card` gets, and whether the run was one of such
    a card. `record` is `None` and `refused` has the reason when the model was not loaded."""
    card, windows = run["card"], run["windows_memory"]
    asked, before, during, after = (card[key] for key in ("asked_bytes", "right_before", "during", "right_after"))
    free = {
        "asked for": asked,
        "before the holder took its part": card["free_before_bytes"],
        "left by the holder": before["free_bytes"],
        "at the lowest during the run": during["lowest_free_bytes"],
        "after the run": after["free_bytes"],
    }
    wrong = [f"{free[key] / GIB:.2f} GiB were free {key}" for key in ("left by the holder", "after the run")
             if free[key] > asked + CARD_TOLERANCE_BYTES]
    if card["told_bytes"] >= asked:
        wrong.append("Windows did not show the holder's CUDA context, so admission was told of too much")
    shared = windows.get("shared_peak_bytes")
    if record:
        seen = windows.get("dedicated_peak_bytes", 0) + (shared or 0)
        counted = shared is not None and seen >= run["weight_bytes"] * 0.9
        if not counted:
            wrong.append(f"Windows' counters showed only {seen / GIB:.2f} GiB of the model")
        expect("card: Windows kept the model on the card", counted and shared <= SHARED_BYTES,
               shared if counted else "not measured")
    # A run that works in less works in what was asked for.
    if not all(c["passed"] for c in checks):
        wrong += [f"only {free[key] / GIB:.2f} GiB were free {key}" for key in ("left by the holder", "after the run")
                  if free[key] < asked - CARD_TOLERANCE_BYTES]
    on_card = min(before["lowest_held_on_card_bytes"], during["lowest_held_on_card_bytes"])
    if on_card < before["held_bytes"] - CARD_TOLERANCE_BYTES:
        wrong.append(f"Windows had only {on_card / GIB:.2f} of the holder's {before['held_bytes'] / GIB:.2f} GiB on "
                     "the card, so the run could have more than was free")
    expect("card: the memory the run had is the one asked for; if not, run this again", not wrong, "; ".join(wrong))

    conversations = record["conversations"] if record else []
    encoder = record and record.get("vision_encoder_loaded_at_the_end")
    return {
        **answered(record, refused, checks),
        "free_bytes": free,
        # To the load, and to each request after it, which a run that died did not write.
        "admission_told_bytes": (record or {}).get("admission_told_bytes") or [card["told_bytes"]],
        "dedicated_peak_bytes": windows.get("dedicated_peak_bytes"),
        "shared_peak_bytes": shared,
        "run_again": bool(wrong),
        "token_embedding_in_system_ram": record and record.get("token_embedding_on_host"),
        # Only a reply to an image has had the encoder loaded.
        "vision_encoder_freed": None if encoder is None or "describe" not in {c["id"] for c in conversations if c["replies"]}
        else not encoder,
    }


def check_auto(record: dict[str, Any], expect) -> None:
    """Whether the replies that asked for "auto" had the MTP head. Once it is loaded and has room, auto starts
    with it and records each change, so "stayed_plain" is of a request that could not use it."""
    def had_head(decode: dict[str, Any]) -> bool:
        events = (decode.get("adaptive_speculative") or {}).get("events", [])
        return (not any(HEAD_LEFT_OUT in text for text in decode.get("fallbacks", []))
                and (decode["proposer"] == "mtp" or any(event["kind"] != "stayed_plain" for event in events)))

    asked = [c for c in record["conversations"] if c.get("speculative") == "auto"]
    without = [f"{c['id']} {r['turn']}.{r['round']}" for c in asked for r in c["replies"]
               if not had_head(r["decode"] or {"proposer": None})]
    if asked:
        expect("auto: the MTP head is loaded, and every reply used it or has auto's decision not to",
               "mtp" in record["proposers"] and not without,
               {"the model can draft with": record["proposers"], "replies without": without})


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


def floats(path: Path) -> array.array:
    values = array.array("f")  # the files are little-endian, as is every machine this runs on
    values.frombytes(path.read_bytes())
    return values


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def compare_reference(reference: dict[str, Any], ours: dict[str, Any], tokens: list[int],
                      folders: tuple[Path, Path], expect) -> dict[str, Any]:
    """Compare a run with transformers stage by stage, so a failure names the first stage that
    differs. `tokens` is the run's own greedy reply; everything else was computed over the same
    token sequence, the prompt and transformers' reply (teacher forcing)."""
    ids, greedy = reference["ids"], reference["greedy"]
    expect("reference: the same token ids", ours["ids"] == ids,
           first_difference(ours["ids"], ids))
    expect("reference: the same positions", ours["positions"] == reference["positions"],
           [first_difference(a, b) for a, b in zip(ours["positions"], reference["positions"])])
    pixels, features = ([floats(folder / name) for folder in folders]
                        for name in ("pixels.f32", "features.f32"))
    if len(pixels[0]) != len(pixels[1]) or len(features[0]) != len(features[1]):
        expect("reference: the same number of pixel and feature values", False,
               [len(v) for v in (*pixels, *features)])
        return {"same_tokens": False}
    worst = max(abs(a - b) for a, b in zip(*pixels))
    expect("reference: the same pixels", worst <= 1e-4, worst)
    error = (sum((a - b) ** 2 for a, b in zip(*features)) / sum(a * a for a in features[0])) ** 0.5
    # The features may have been rounded to BF16 on the way into the decoder, which is an error of
    # up to 0.2%; transformers runs the whole tower in BF16.
    expect("reference: vision features as close to the float32 tower as transformers' BF16 ones",
           error <= max(3e-3, reference["bf16_feature_error"]),
           {"relative_rms_error": error, "transformers_bf16": reference["bf16_feature_error"]})

    if ours["ids"] != ids:
        return {"same_tokens": False}  # different sequences: nothing below compares like with like
    top, start = reference["top"], len(ids) - len(greedy) - 1
    difference = [mean([abs(a - b) for a, b in zip(*rows)]) for rows in zip(ours["at_top"], top)]
    rounding = [mean([abs(a - b) for a, b in zip(*rows)]) for rows in zip(reference["eager"], top)]
    first, end = reference["image"]
    regions = {}
    for name, positions in {
        "before the image": range(first), "image": range(first, end),
        "text after the image": range(end, start), "reply": range(start, len(ids)),
    }.items():
        regions[name] = {
            "positions": len(positions),
            "mean_difference": mean([difference[i] for i in positions]),
            "transformers_eager_to_sdpa": mean([rounding[i] for i in positions]),
            "same_best_token": sum(ours["best"][i] == reference["top_ids"][i][0] for i in positions),
        }
    # transformers' two attention implementations differ in a quarter of the layers; another
    # library, or another GPU, rounds differently in all of them. Hence the factor, the same for CUDA
    # and Metal.
    limit = 4 * max(1e-3, mean(rounding))
    beyond = [i for i, value in enumerate(difference) if value > limit]
    expect("reference: logits within four times transformers' own rounding", mean(difference) <= limit,
           {"mean_difference": mean(difference), "limit": limit,
            "first_position_beyond_it": beyond[0] if beyond else None, "positions_beyond_it": len(beyond)})

    result = {"regions": regions, "mean_difference": mean(difference), "limit": limit,
              "greedy_tokens": len(greedy), "same_tokens": tokens[:len(greedy)] == greedy, "difference": None}
    if not result["same_tokens"]:
        step = first_difference(tokens[:len(greedy)], greedy)
        position = start + step
        noise = max(abs(a - b) for i in range(len(greedy)) for rows in
                    (reference["eager"][start + i], reference["cached"][i])
                    for a, b in zip(rows, top[start + i]))
        mine = tokens[step] if step < len(tokens) else None
        row = dict(zip(reference["top_ids"][position], top[position]))
        # Outside transformers' five best the gap is at least the one to the fifth.
        result["difference"] = {
            "step": step, "position": position, "token": mine, "transformers_token": greedy[step],
            "gap_in_transformers": row.get(greedy[step], min(row.values())) - row.get(mine, min(row.values())),
            "gap_in_transformers_is_at_least_this": mine not in row,
            "gap_to_second_best_in_cached_decoding": reference["greedy_gaps"][step],
            "gap_here": ours["best_logit"][position] - dict(
                zip(reference["top_ids"][position], ours["at_top"][position])).get(
                    greedy[step], ours["best_logit"][position]),
            "largest_rounding_in_transformers_over_the_reply": noise,
        }
        explained = mine in row and result["difference"]["gap_in_transformers"] <= noise
    expect(f"reference: the first {len(greedy)} greedy tokens are the same, or the first different one "
           "is as close in transformers as its own rounding", result["same_tokens"] or explained,
           result["difference"])
    return result


def first_difference(a: list[Any], b: list[Any]) -> int | None:
    """The first index where two lists differ, or where the shorter one ends."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def check_memory(record: dict[str, Any], run: dict[str, Any], expect) -> dict[str, Any] | None:
    """The device memory the model took, against the weights without the n-gram table. `None` when
    a reading is missing, which is an error unless the run was on the CPU."""
    before, after = record["device_bytes_before_load"], record["device_bytes_after_load"]
    samples = [reply["sample"] for conversation in record["conversations"] for reply in conversation["replies"]]
    readings = {key: record[key] for key in (
        "device_bytes_before_load", "device_bytes_after_load", "device_bytes_load_peak")}
    for i, sample in enumerate(samples):
        readings |= {f"reply {i} {key}": sample[key] for key in ("memory_before_bytes", "peak_memory_bytes")}
    if "guard" in run:
        readings["guard"] = run["guard"]
    windows = run.get("windows_memory", {})
    if windows:
        readings |= {key: windows.get(key) for key in ("dedicated_peak_bytes", "shared_peak_bytes")}
    missing = [key for key, value in readings.items() if value is None]
    if "device" in run or "guard" in run:
        expect("memory: every reading was taken", not missing, missing)
    if missing:
        return None
    weights, shards = run["weight_bytes"], run["shard_bytes"]
    replies = [sample["peak_memory_bytes"] for sample in samples]
    memory = {
        "weights_without_table_bytes": weights,
        "table_bytes": shards - weights,
        "other_use_before_load_bytes": before,
        "in_use_after_load_bytes": after - before,
        # A backend may bring weights to the device when it first uses them, so only the second request
        # starts with all of them there.
        "resident_bytes": samples[1]["memory_before_bytes"] - before if len(samples) > 1 else None,
        "load_peak_bytes": record["device_bytes_load_peak"] - before,
        # Without a reply there is only the load, and its peak is not what a request needs.
        "peak_bytes": max([record["device_bytes_load_peak"], *replies]) - before if replies else None,
    }
    # On CUDA the readings above are of what the process's tensors hold. The driver also counts the memory of
    # freed tensors, which the process keeps for reuse and another process cannot have. Under Windows its
    # figure is not of what is on the card, and Windows' own counters of the process are.
    driver_before = record.get("driver_used_bytes_before_load", before)
    for key, name in (("driver_used_bytes_after_load", "reported_by_the_driver_after_load_bytes"),
                      ("driver_used_bytes_peak", "reported_by_the_driver_peak_bytes")):
        if record.get(key) is not None:
            memory[name] = record[key] - driver_before
    for key in ("dedicated", "shared"):
        if windows:
            memory[f"reported_by_windows_{key}_peak_bytes"] = windows[f"{key}_peak_bytes"]
    if memory["resident_bytes"] is not None:
        expect("memory: after a request, the model holds its weights and not the n-gram table",
               weights * 0.9 <= memory["resident_bytes"] <= weights + RESIDENT_MARGIN_BYTES,
               memory["resident_bytes"])
    expect("memory: the peak is below the weights plus the n-gram table",
           bool(replies) and memory["peak_bytes"] < shards,
           memory["peak_bytes"] if replies else "not measured: no request ran")
    if run.get("guard"):
        # What macOS charges the process: its Metal buffers and whatever it holds on the host, but
        # not the pages of a mapped file.
        # The footprint includes the buffers MLX keeps for reuse, which are larger than a q4 table.
        memory["process_footprint_peak_bytes"] = run["guard"]["max_process_lifetime_max_bytes"]
        if shards - weights > MLX_MARGIN_GIB * GIB:
            expect("memory: the process never held the weights plus the n-gram table",
                   memory["process_footprint_peak_bytes"] < shards, memory["process_footprint_peak_bytes"])
    return memory


def markdown(summary: dict[str, Any]) -> str:
    def rate(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    card, mac, seconds = summary["card"], summary["mac"], summary["load_seconds"]
    result = "PASS" if summary["passed"] else "FAIL"
    if card:
        result += f" with {card['free_bytes']['asked for'] / GIB:g} GiB of the card free"
        result += ": RUN THIS AGAIN" if card["run_again"] else ": REFUSED" if card["refused"] else ""
    if mac:
        result += f" as a Mac with {mac['memory_bytes'] / GIB:g} GiB" + (": REFUSED" if mac["refused"] else "")
    lines = [f"## Qwen4 acceptance: {result}", "",
             f"Model `{summary['model']}`, " + ("not loaded." if seconds is None else f"loaded in {seconds:.0f} s.")
             + f" Its storage: {local_snapshot.described(summary.get('storage'))}.", ""]
    for item in summary["checks"]:
        lines.append(f"- {'pass' if item['passed'] else '**FAIL**'}: {item['check']}")
        if not item["passed"]:
            observed = item["observed"]
            text = observed if isinstance(observed, str) else json.dumps(observed, ensure_ascii=False, default=str)
            lines.append(f"  - observed: {' '.join(text.split())[:1000]}")
    if card:
        lines += card_markdown(card, summary["speed"])
    if mac:
        lines += mac_markdown(mac)
    if summary["reference"]:
        lines += reference_markdown(summary["reference"])
    if summary["memory"]:
        lines += ["", "| device memory | GiB |", "|---|---|"]
        lines += [f"| {key.removesuffix('_bytes').replace('_', ' ')} | "
                  f"{'not measured: too few requests ran' if value is None else f'{value / GIB:.2f}'} |"
                  for key, value in summary["memory"].items()]
    lines += parts_markdown(summary["memory_parts"], summary.get("load_estimate"))
    if mac:
        lines += ["", "The speeds are those of the Mac that ran this, not of one of this size."]
    lines += ["", "| reply | prompt | prefilled | generated | prefill tok/s | decode tok/s | asked for | proposer | "
              "accepted of drafted | paused at token |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary["speed"]:
        lines.append(f"| {row['reply']} | {row['prompt_tokens']} | {row['prefilled_tokens']} | "
                     f"{row['generated_tokens']} | {rate(row['prefill_tok_s'])} | "
                     f"{rate(row['decode_tok_s'])} | {option_text(row['speculative'])} | {row['proposer']} | "
                     f"{row['accepted_tokens']} of {row['proposed_tokens']} | "
                     f"{'-' if row['paused_at_token'] is None else row['paused_at_token']} |")
    reasons = {"load": (summary.get("load") or {}).get("fallbacks", [])}
    reasons |= {row["reply"]: row["reasons"] for row in summary["speed"]}
    lines += ["", *(f"- {name}: {' '.join(text.split())}" for name, texts in reasons.items() for text in texts)]
    return "\n".join(lines) + "\n"


def option_text(option: Any) -> str:
    return "-" if option is None else speculative_bench_campaign.option_key(option)


def answer(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "not known"}[value]


def in_gib(value: int | None) -> str:
    return "not measured" if value is None else f"{value / GIB:.2f}"


def answered_markdown(size: dict[str, Any]) -> list[str]:
    """The rows on what the model did on a machine of a stated size, from `answered`."""
    without, drafted = size["replies_without_the_loaded_mtp_head"], size["replies_drafted_with_the_mtp_head"]
    return [
        f"| the MTP head is loaded | {answer(size['mtp_head_loaded'])} |",
        f"| replies that drafted with it | {', '.join(drafted) or 'none'} |",
        f"| replies that had no room to draft with it | {', '.join(without) or 'none'} |",
        f"| the description is correct | {answer(size['description_correct'])} |"]


def told_markdown(size: dict[str, Any], speed: list[dict[str, Any]]) -> list[str]:
    return [
        *(f"| {row['reply']}: decode tok/s | {row['decode_tok_s'] or 0:.1f} |" for row in speed),
        "| free memory the model was told of, at the load and at each request, GiB | "
        f"{', '.join(map(in_gib, size['admission_told_bytes']))} |",
        *(f"| refused: {name} | {' '.join(reason.split())} |" for name, reason in size["refused"].items())]


def card_markdown(card: dict[str, Any], speed: list[dict[str, Any]]) -> list[str]:
    lines = ["", "| on a card of this size | |", "|---|---|", f"| the model loads | {answer(card['loaded'])} |"]
    if card["loaded"]:
        lines += [
            *answered_markdown(card),
            f"| the token embedding is in system RAM | {answer(card['token_embedding_in_system_ram'])} |",
            f"| the vision encoder was freed after the image | {answer(card['vision_encoder_freed'])} |",
            f"| peak on the card, GiB | {in_gib(card['dedicated_peak_bytes'])} |",
            f"| peak in system memory for the card, GiB | {in_gib(card['shared_peak_bytes'])} |"]
    lines += [*told_markdown(card, speed), "", "| free memory of the card | GiB |", "|---|---|"]
    lines += [f"| {key} | {in_gib(value)} |" for key, value in card["free_bytes"].items()]
    return lines + ["", DRIVER_NOTE]


def mac_markdown(mac: dict[str, Any]) -> list[str]:
    lines = ["", "| on a Mac of this size | |", "|---|---|",
             f"| memory beside macOS and other programs, GiB | {in_gib(mac['available_bytes'])} |",
             f"| the GPU's working set, and MLX's limit here, GiB | {in_gib(mac['working_set_bytes'])} |",
             f"| the model loads | {answer(mac['loaded'])} |"]
    if mac["loaded"]:
        lines += [
            *answered_markdown(mac),
            f"| highest footprint of the process, GiB | {in_gib(mac['process_footprint_peak_bytes'])} |",
            f"| highest active memory of MLX, GiB | {in_gib(mac['mlx_active_peak_bytes'])} |"]
    return lines + told_markdown(mac, [])


def parts_markdown(rows: list[dict[str, Any]], estimate: dict[str, Any] | None) -> list[str]:
    if not rows:
        return []
    lines = ["", "What the process held on the Mac, in GiB. The first three are the highest of each part. The last "
             "two are of the moment when its footprint was highest, of samples every 5 ms: freed buffers MLX kept, "
             "and everything that MLX does not count, such as buffers it gave back and the driver had not released.",
             "", "| | footprint | MLX's arrays | MLX's freed buffers | freed buffers then | the rest then |",
             "|---|---|---|---|---|---|"]
    for row in rows:
        then = row["sampled"]
        rest = then["footprint_bytes"] - then["mlx_active_bytes"] - then["mlx_cache_bytes"]
        values = (row["footprint_bytes"], row["mlx_active_bytes"], row["mlx_cache_bytes"], then["mlx_cache_bytes"], rest)
        lines.append(f"| {row['when']} | " + " | ".join(map(in_gib, values)) + " |")
    return lines + ["", f"The load is admitted at {in_gib(estimate['required_bytes'])} GiB, or without the MTP head at "
                    f"{in_gib(estimate['without_mtp_head_bytes'])}. With the head it has to leave "
                    f"{in_gib(estimate['working_room_bytes'])} GiB for a request."]


def reference_markdown(reference: dict[str, Any]) -> list[str]:
    if "regions" not in reference:
        return ["", "Not comparable with transformers: the inputs differ, see the checks."]
    difference = reference["difference"]
    lines = ["", f"Against transformers: all {reference['greedy_tokens']} greedy tokens are the same."
             if difference is None else
             f"Against transformers: the greedy tokens first differ at token {difference['step']} of "
             f"{reference['greedy_tokens']} (position {difference['position']}): "
             f"{difference['token']} instead of {difference['transformers_token']}. Logit gap between "
             f"them: {difference['gap_in_transformers']:.4f} in transformers, "
             f"{difference['gap_here']:.4f} here.",
             "", f"Mean logit difference over every position: {reference['mean_difference']:.4f}. Allowed: "
             f"{reference['limit']:.4f}, which is four times the difference between transformers' own eager "
             "and sdpa attention in this run's reference, and at least 0.004.",
             "", "| mean logit difference | positions | here | transformers eager to sdpa | same best token |",
             "|---|---|---|---|---|"]
    return lines + [
        f"| {name} | {row['positions']} | {row['mean_difference']:.4f} | "
        f"{row['transformers_eager_to_sdpa']:.4f} | {row['same_best_token']} |"
        for name, row in reference["regions"].items()]


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(output: Path) -> bool:
    run = read_json(output / "run.json")
    reference, refusal = output / "reference", load_refusal(output)
    document = read_json(output / "plan.json")
    model = document["model"] + (f", prepared as {document['prepare']}" if "prepare" in document else "")
    model += ", copied to the runner's own disk" if "local_copy" in document else ""
    if refusal:
        record, checked = {"load_seconds": None, "load": None}, check_refused_load(refusal, run)
    else:
        record = read_json(output / "record.json")
        checked = check(record, run, reference if reference.is_dir() else None)
    checked["storage"] = run.get("storage")
    summary = {"model": model, "shard_bytes": run["shard_bytes"],
               "load_seconds": record["load_seconds"], "load": record["load"],
               "load_estimate": record.get("load_estimate"), **checked}
    write_json(output / "summary.json", summary)
    text = markdown(summary)
    (output / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return summary["passed"]


def load_refusal(output: Path) -> str | None:
    """Why the model was not loaded in a run of a machine of a stated size, if it did not fit."""
    logs = {"card": "run.stderr.log", "mac": "run.log"}
    log = next((name for key, name in logs.items() if key in read_json(output / "run.json")), None)
    if log is None or (output / "record.json").is_file():
        return None
    text = (output / log).read_text(encoding="utf-8", errors="replace")
    return next((line for line in text.splitlines() if REFUSAL.search(line)), None)


def snapshot_of(output: Path) -> Path:
    snapshot = Path(read_json(output / "plan.json")["snapshot"])
    if not (snapshot / "config.json").is_file():
        raise RequestError(f"{snapshot} has no config.json")
    return snapshot


def prepare_tier(preparer: Path, source: Path, folder: Path, tier: str, wrapper: list[str] = []) -> None:
    """Write `source`'s `tier` to the new directory `folder` with the `prepare_snapshot` example. On a
    Mac it runs under the footprint guard. `wrapper` is a command to run it all with."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    headroom(folder.parent, TIER_GB[tier])
    command = [str(preparer), str(source), str(folder), tier]
    if sys.platform == "darwin":
        print(f"the preparation is stopped at a process footprint of {PREPARE_CAP_GIB} GiB", flush=True)
        command = [sys.executable, "-I", str(REPOSITORY / "scripts/ci/mlx_tree_guard.py"),
                   str(PREPARE_CAP_GIB), str(3 * 3600), "--", *command]
    started = time.monotonic()
    subprocess.run([*wrapper, *command], check=True)
    print(f"prepared {tier} in {time.monotonic() - started:.0f} s", flush=True)


@contextmanager
def snapshot_to_run(output: Path, preparer: Path, scratch: Path):
    """The directory to load: the plan's snapshot, or its copy or the tier of it to prepare, which
    live in `scratch` until the run is over."""
    document, snapshot = read_json(output / "plan.json"), snapshot_of(output)
    if document.get("local_copy"):
        with local_snapshot.local_copy(snapshot, scratch) as folder:
            yield folder
        return
    tier = document.get("prepare")
    if tier is None:
        yield snapshot
        return
    folder = scratch / tier
    try:
        prepare_tier(preparer, snapshot, folder, tier)
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextmanager
def card_with_free(device: dict[str, Any], free_bytes: int, output: Path):
    """Hold `device`'s memory but `free_bytes` while the body runs. Yields what was free, which is complete
    after the body."""
    command = [sys.executable, "-I", str(HOLDER), device["uuid"], str(free_bytes)]
    log = output / "card-holder.stderr.log"
    with log.open("wb") as errors, subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, bufsize=0) as holder:
        def reading() -> dict[str, int]:
            timer = threading.Timer(HOLDER_SECONDS, holder.kill)
            timer.start()
            try:
                line = holder.stdout.readline()
            finally:
                timer.cancel()
            if not line:
                raise RuntimeError("the process that holds the card's memory ended: "
                                   + log.read_text(encoding="utf-8", errors="replace"))
            return json.loads(line)

        def ask() -> dict[str, int]:
            with suppress(OSError):  # it ended, which `reading` reports
                holder.stdin.write(b"\n")
            return reading()

        try:
            before = reading()
            print(f"holding {before['held_bytes'] / GIB:.2f} GiB of the card, {before['free_bytes'] / GIB:.2f} GiB "
                  "are free", flush=True)
            # A process on a card of that size finds its own CUDA context taken, which takes what the holder's does.
            context = max(0, before["lowest_held_on_card_bytes"] - before["held_bytes"])
            card = {"asked_bytes": free_bytes, "free_before_bytes": device["free_mib"] * 1024**2,
                    "told_bytes": free_bytes - context, "right_before": before}
            yield card
            card["during"] = after = ask()
            released = time.monotonic() + RELEASE_SECONDS
            while after["free_bytes"] < free_bytes - CARD_TOLERANCE_BYTES and time.monotonic() < released:
                time.sleep(0.5)
                after = ask()
            card["right_after"] = after
        finally:
            holder.kill()


@contextmanager
def windows_memory(uuid: str):
    """The Job to run a process in, and the most memory Windows said this process had: `dedicated` is on the
    card, `shared` is in system memory for the card, where Windows puts what it moves away."""
    from scripts.media_campaign_windows import WindowsJob

    adapter = json.loads(subprocess.run(
        [sys.executable, "-I", str(REPOSITORY / "scripts/ci/wddm_process_memory.py"), "--cuda-uuid", uuid],
        check=True, stdout=subprocess.PIPE, encoding="utf-8", timeout=120).stdout)
    memory: dict[str, Any] = {"samples": 0}
    ended = threading.Event()

    def follow(pid: int) -> None:
        try:
            with wddm._query(adapter, pid) as dedicated, \
                    wddm._query(adapter, pid, usage="Shared Usage") as shared:
                while not ended.wait(0.1):
                    for key, read in (("dedicated_peak_bytes", dedicated), ("shared_peak_bytes", shared)):
                        try:
                            sample = read()
                        except OSError as error:  # such as when the process began or ended during the read
                            memory["last_error"] = str(error)
                            continue
                        if sample:
                            memory[key] = max(memory.get(key, 0), sample[1])
                            memory["samples"] += 1
        except OSError as error:
            memory["last_error"] = str(error)

    class Job(WindowsJob):
        def assign_and_resume(self, child: subprocess.Popen) -> None:
            super().assign_and_resume(child)
            follower.append(threading.Thread(target=follow, args=(child.pid,), daemon=True))
            follower[0].start()

    follower: list[threading.Thread] = []
    try:
        yield Job, memory
    finally:
        ended.set()
        for thread in follower:
            thread.join(10)


def run_on_card(name: str, command: list[str], output: Path, required_bytes: int, wait_minutes: float,
                run_minutes: float, free_bytes: int | None = None, **receipt: Any) -> dict[str, Any]:
    """Run `command` on whichever card has the room, with only `free_bytes` of it free if given, and leave
    `<name>.json` and its logs."""
    device, lock, baseline = speculative_bench_campaign.claim_card(output, required_bytes, wait_minutes)
    with lock:  # the host-global lock on this card, held until the process has exited
        print(f"running on GPU {device['index']} ({device['uuid']}), {device['free_mib']} MiB free",
              flush=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = device["uuid"]
        if len(command) > 1 and any(part in ("lora-qualify", "lora-anchor", "--adapter") for part in command[1:]):
            device["compute_capability"] = subprocess.check_output(
                ["nvidia-smi", f"--id={device['uuid']}", "--query-gpu=compute_cap", "--format=csv,noheader"],
                encoding="utf-8", timeout=10).strip()
            receipt["engine_controls"] = {key: os.environ.get(key) for key in qwen4_lora.CUDA_SWITCHES}
        with card_with_free(device, free_bytes, output) if free_bytes else nullcontext() as card, \
                windows_memory(device["uuid"]) as (job, memory):
            if card:
                os.environ[ADMISSION_ENV] = str(card["told_bytes"])
            try:
                result = veda_cuda_guard.execute_owned(
                    name, command, output, time.monotonic() + run_minutes * 60, job)
            finally:
                os.environ.pop(ADMISSION_ENV, None)
    receipt["windows_memory"] = memory
    if card:
        receipt["card"] = card
    result = {"commit": os.environ.get("GITHUB_SHA"), "device": device, "baseline": baseline,
              "required_bytes": required_bytes, "run_id": os.environ.get("GITHUB_RUN_ID"),
              "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"), **receipt, **result}
    write_json(output / f"{name}.json", result)
    if result["returncode"] != 0:
        sys.stderr.write((output / f"{name}.stderr.log").read_text(encoding="utf-8", errors="replace"))
    return result


def run(output: Path, snapshot: Path, binary: Path, wait_minutes: float, run_minutes: float) -> bool:
    document = read_json(output / "plan.json")
    adapter = lora_args(document)
    estimate = json.loads(subprocess.run(
        [str(binary), "lora-estimate" if adapter else "estimate", str(snapshot), *adapter],
        check=True, stdout=subprocess.PIPE,
        encoding="utf-8", timeout=600).stdout)
    receipt = {"estimate": estimate, **snapshot_bytes(snapshot)}
    passed = []
    for gib in read_json(output / "plan.json").get("card_free_gib", []):
        folder, free = folder_of_size(output, f"card-{gib}-gib"), int(gib * GIB)
        result = run_on_card("run", run_command(folder, binary, snapshot), folder, free + HOLDER_BYTES,
                             wait_minutes, run_minutes, free, **receipt)
        passed.append(finish(folder, result["returncode"]))
    if passed:
        return all(passed)
    result = run_on_card("run", run_command(output, binary, snapshot), output,
                         estimate["device_required_bytes"] + DEVICE_MARGIN_BYTES,
                         wait_minutes, run_minutes, **receipt)
    if {"profile", "table_read_failure"} & set(read_json(output / "plan.json")):
        print((output / "run.stdout.log").read_text(encoding="utf-8", errors="replace"), flush=True)
    return finish(output, result["returncode"])


def folder_of_size(output: Path, name: str) -> Path:
    """The new folder of one of a request's runs, with what it plays."""
    folder = output / name
    folder.mkdir()
    for file in ("plan.json", "scenario.json"):
        shutil.copyfile(output / file, folder / file)
    return folder


def run_command(output: Path, binary: Path, snapshot: Path) -> list[str]:
    document = read_json(output / "plan.json")
    if document.get("profile"):
        return [str(binary), "profile", str(snapshot), str(output / "profile.json")]
    if document.get("table_read_failure"):
        return [str(binary), "table-failure", str(snapshot), document["second_model"],
                str(output / TABLE_FAILURE_RECORD)]
    if "lora" in document:
        adapter = document["lora"]
        mode = "lora-anchor" if adapter["optimized_anchor"] else "lora-qualify"
        return [str(binary), mode, str(snapshot), adapter["adapter_path"],
                adapter["adapter_digest"], str(output / "scenario.json"), str(output / "record.json")]
    command = [str(binary), "run", str(snapshot), str(output / "scenario.json"), str(output / "record.json")]
    if (output / "reference").is_dir():
        (output / "trace").mkdir()
        command += [str(output / "reference"), str(output / "trace")]
    return command


def finish(output: Path, returncode: int) -> bool:
    document = read_json(output / "plan.json")
    if "lora" in document:
        return returncode == 0 and qwen4_lora.summarize(output)
    if document.get("profile"):
        return returncode == 0
    if read_json(output / "plan.json").get("table_read_failure"):
        return summarize_table_failure(output) and returncode == 0
    if returncode != 0 and not (output / "record.json").is_file() and not load_refusal(output):
        return False
    return summarize(output) and returncode == 0


#: What `run_conversations table-failure` writes (`core_llm_testkit::table_failure`).
TABLE_FAILURE_RECORD = "table-failure.json"


def summarize_table_failure(output: Path) -> bool:
    """Whether removing and then truncating the table each ended a reply with the error that names the file,
    the model replied in between, and the next model replied; writes what happened to the step summary."""
    path = output / TABLE_FAILURE_RECORD
    record = read_json(path) if path.is_file() else {"passed": False, "failures": ["the run wrote no record"]}
    before, put_back, second = (record.get(key) or {} for key in ("before_cut", "after_put_back", "second_reply"))
    lines = ["## Qwen4 lookup table removed, then truncated, in the middle of a reply (SW-7389)", "",
             f"- passed: {answer(record.get('passed'))}",
             f"- decode before the breaks: {before.get('decode_tok_s')} tokens/s"]
    for broken in record.get("breaks", []):
        reply = broken.get("reply") or {}
        lines.append(f"- {broken.get('break')} after {broken.get('streamed_tokens')} tokens "
                     f"({broken.get('tokens_after_break')} past the break): {reply.get('error', 'no error')}")
        if broken.get("break") == "remove":
            lines.append(f"- the reply after the table was put back: {put_back.get('text', put_back.get('error'))!r}")
    lines += [f"- the second model ({record.get('second_model')}): {second.get('text', second.get('error'))!r}"]
    lines += [f"- failure: {failure}" for failure in record.get("failures", [])]
    text = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return record.get("passed") is True


def run_mlx(output: Path, snapshot: Path, binary: Path, run_minutes: float) -> bool:
    sizes = read_json(output / "plan.json").get("mac_memory_gib", [])
    passed = [run_on_mac(folder_of_size(output, f"mac-{gib}-gib"), snapshot, binary, run_minutes, int(gib * GIB))
              for gib in sizes]
    return all(passed) if passed else run_on_mac(output, snapshot, binary, run_minutes)


def run_on_mac(output: Path, snapshot: Path, binary: Path, run_minutes: float,
               memory_bytes: int | None = None) -> bool:
    """Run on this Mac's GPU under the external footprint guard, which ends the process at the cap. With
    `memory_bytes`, as a Mac with so much memory would."""
    receipt, document = snapshot_bytes(snapshot), read_json(output / "plan.json")
    lora_args(document)
    cap = document.get("memory_cap_gib") or -(-receipt["weight_bytes"] // GIB) + MLX_MARGIN_GIB
    print(f"the run is stopped at a process footprint of {cap} GiB", flush=True)
    command = [sys.executable, "-I", str(REPOSITORY / "scripts/ci/mlx_tree_guard.py"), str(cap),
               str(run_minutes * 60), "--", *run_command(output, binary, snapshot)]
    environ = dict(os.environ) | document.get("env", {})
    if "draft" in document:
        environ[DRAFT_ENV] = document["draft"]
    if memory_bytes:
        mac = receipt["mac"] = {"memory_bytes": memory_bytes, "available_bytes": memory_bytes - MAC_SYSTEM_BYTES,
                                "working_set_bytes": working_set_bytes(memory_bytes)}
        environ |= {ADMISSION_ENV: str(mac["available_bytes"]), MLX_LIMIT_ENV: str(mac["working_set_bytes"])}
    if "lora" in document:
        receipt["metal_host"] = {key: subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", field], encoding="utf-8", timeout=10).strip()
            for key, field in (("model", "hw.model"), ("soc", "machdep.cpu.brand_string"),
                               ("os_build", "kern.osversion"))}
    log = output / "run.log"
    with log.open("wb") as handle:
        returncode = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=environ).returncode
    print(log.read_text(encoding="utf-8", errors="replace"), flush=True)
    write_json(output / "run.json", {
        "commit": os.environ.get("GITHUB_SHA"), "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"), "argv": command, "returncode": returncode,
        "memory_cap_gib": cap, "guard": speculative_bench_campaign.guard_summary(log), **receipt})
    return finish(output, returncode)


def snapshot_bytes(snapshot: Path) -> dict[str, Any]:
    """What `run.json` says of the snapshot a run loads: its sizes and the storage it is on."""
    return {"shard_bytes": shard_bytes(snapshot), "weight_bytes": weight_bytes(snapshot),
            "storage": local_snapshot.storage(snapshot)}


def weight_bytes(snapshot: Path) -> int:
    """The weights of a model on the device: all but the n-gram table and the MTP head."""
    total = 0
    for path in snapshot.glob("*.safetensors"):
        _, header = speculative_bench_campaign.safetensors_header(path)
        total += sum(entry["data_offsets"][1] - entry["data_offsets"][0] for name, entry in header.items()
                     if name != "__metadata__" and ".ngram_embedding." not in name and not name.startswith("mtp."))
    return total


def reference_python() -> str:
    """The interpreter of `qwen4_reference.py`'s environment: this one, with the wheels whose hashes
    its lock file has."""
    script = str(REPOSITORY / "scripts/release/qwen4_reference.py")
    subprocess.run(["uv", "sync", "--locked", "--no-build", "--python", sys.executable, "--script", script],
                   check=True)
    python = subprocess.run(["uv", "python", "find", "--script", script], check=True,
                            stdout=subprocess.PIPE, encoding="utf-8").stdout.strip()
    subprocess.run([python, "-c", "import torch; assert torch.cuda.is_available(), torch.__version__"], check=True)
    return python


def run_reference(output: Path, wait_minutes: float, run_minutes: float) -> bool:
    document = read_json(output / "plan.json")
    described = "describe" in [c["id"] for c in read_json(output / "scenario.json")["conversations"]]
    lora = document.get("lora")
    if document["model"] != OFFICIAL or "prepare" in document or (not described and lora is None):
        raise RequestError("the reference is of the official bf16 checkpoint's `describe` conversation")
    if "local_copy" in document:
        raise RequestError("local_copy is of a run of the engine, not of the transformers reference")
    snapshot = snapshot_of(output)
    adapter = lora_args(document)
    python = reference_python()  # complete before a card is claimed
    (output / "reference").mkdir()
    reference_args = ["--adapter", adapter[0]] if adapter else []
    result = run_on_card(
        "transformers",
        [python, str(REPOSITORY / "scripts/release/qwen4_reference.py"), "--snapshot", str(snapshot),
         "--scenario", str(output / "scenario.json"), "--output", str(output / "reference"), *reference_args],
        output, weight_bytes(snapshot) + REFERENCE_MARGIN_BYTES, wait_minutes, run_minutes)
    print((output / "transformers.stdout.log").read_text(encoding="utf-8", errors="replace"))
    if adapter and result["returncode"] == 0:
        evidence = output / "reference/lora-reference.json"
        reference = read_json(evidence)
        reference["assets"] = qwen4_lora.stage_receipts(
            output, document, qwen4_lora.source("candle", "bf16"), verify_payload=False)
        qwen4_lora.verify_loaded_paths(result["argv"], reference["assets"], reference=True)
        reference["execution"] = {key: result[key] for key in ("argv", "device")}
        write_json(evidence, reference)
    return result["returncode"] == 0


#: Profile passes whose table rows no earlier reply of the run read; the rest repeat a prompt already read.
COLD_PASSES = ("first request", "warm-up", "new text")


def decode_rate(entry: dict[str, Any]) -> float | None:
    """A profile pass's decode tokens per second; the first token is the prompt's."""
    seconds = entry.get("decode_seconds")
    return (entry.get("generated_tokens", 0) - 1) / seconds if seconds else None


def change(base: float | None, task: float | None) -> float | None:
    return round((task / base - 1) * 100, 2) if base and task is not None else None


def compare_profiles(base: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """The decode speed of each pass of two `profile.json` records of the same request, and, where the MLX
    profile timed them, the table's cold and warm reads, with the change from `base` to `task` in percent."""
    tasks = {(entry.get("speculative"), entry.get("pass")): entry for entry in task.get("passes", [])}
    passes = []
    for entry in base.get("passes", []):
        key = (entry.get("speculative"), entry.get("pass"))
        if key not in tasks:
            continue
        before, after = decode_rate(entry), decode_rate(tasks[key])
        # The candle profile's time in table reads per pass; none at a commit before SW-7389.
        read_before, read_after = entry.get("table_read_ms"), tasks[key].get("table_read_ms")
        passes.append({"speculative": key[0], "pass": key[1],
                       "rows": "cold" if str(key[1]).startswith(COLD_PASSES) else "warm",
                       "base_tok_s": before, "task_tok_s": after, "change_percent": change(before, after),
                       "base_table_read_ms": read_before, "task_table_read_ms": read_after,
                       "table_read_change_percent": change(read_before, read_after)})
    reads = []
    for name, entry in (base.get("table") or {}).items():
        other = (task.get("table") or {}).get(name)
        if not isinstance(entry, dict) or not isinstance(other, dict):
            continue
        for rows in ("cold", "warm"):
            before, after = entry.get(f"{rows}_ms"), other.get(f"{rows}_ms")
            reads.append({"read": name, "rows": rows, "base_ms": before, "task_ms": after,
                          "change_percent": change(before, after)})
    return {"passes": passes, "table_reads": reads}


def comparison_markdown(comparison: dict[str, Any]) -> str:
    def number(value: float | None) -> str:
        return "-" if value is None else f"{value:.2f}"
    lines = ["## Qwen4 decode speed, base against task (SW-7389)", "",
             "| speculative | pass | table rows | base tok/s | task tok/s | change % | base table ms | task table ms |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {p['speculative']} | {p['pass']} | {p['rows']} | {number(p['base_tok_s'])} | "
              f"{number(p['task_tok_s'])} | {number(p['change_percent'])} | "
              f"{number(p['base_table_read_ms'])} | {number(p['task_table_read_ms'])} |" for p in comparison["passes"]]
    if comparison["table_reads"]:
        lines += ["", "| table read | rows | base ms | task ms | change % |", "|---|---|---|---|---|"]
        lines += [f"| {r['read']} | {r['rows']} | {number(r['base_ms'])} | {number(r['task_ms'])} | "
                  f"{number(r['change_percent'])} |" for r in comparison["table_reads"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "verify-assets", "verify-reference", "run", "run-mlx", "reference", "check"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in ("run", "run-mlx"):
            command.add_argument("--binary", type=Path, required=True)
            command.add_argument("--preparer", type=Path, required=True)
            command.add_argument("--scratch", type=Path, required=True)
        if name in ("run", "reference"):
            command.add_argument("--wait-minutes", type=float, default=60)
        if name in ("run", "run-mlx", "reference"):
            command.add_argument("--run-minutes", type=float, default=90)
    compare = commands.add_parser("compare-profiles", help="the decode speed change between two profile.json "
                                  "records of the same request, at the base ref and at the task ref")
    for name in ("--base", "--task", "--output"):
        compare.add_argument(name, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare-profiles":
        comparison = compare_profiles(read_json(args.base), read_json(args.task))
        write_json(args.output, comparison)
        sys.stdout.write(comparison_markdown(comparison))
        return 0 if comparison["passes"] else 1
    for stream in (sys.stdout, sys.stderr):  # a Windows runner's default cannot print a model's text
        stream.reconfigure(encoding="utf-8")
    try:
        if args.command == "plan":
            document, scenario = plan(dict(os.environ))
            scenario_path = args.output / "scenario.json"
            write_json(scenario_path, scenario)
            if "lora" in document:
                document["scenario_sha256"] = qwen4_lora.sha256(scenario_path)
            write_json(args.output / "plan.json", document)
            print(json.dumps(document, indent=2))
            step_output("reference_run", document.get("reference_run", ""))
            return 0
        document = {} if args.command == "check" else read_json(args.output / "plan.json")
        if args.command == "verify-assets":
            if "lora" in document:
                snapshot = snapshot_of(args.output)
                lora_args(document)
                route, mode = document["lora"]["route"], document["lora"]["mode"]
                row = qwen4_lora.source("candle", "bf16") if route == "reference" else qwen4_lora.source(route, mode)
                qwen4_lora.stage_receipts(args.output, document, row, verify_payload=True)
                qwen4_lora.check_vocab(snapshot)
            return 0
        if args.command == "verify-reference":
            if "lora" in document and "reference_run" in document:
                reference = read_json(args.output / "reference/lora-reference.json")
                qwen4_lora.verified_reference(reference, os.environ["GITHUB_SHA"])
                if reference["run_id"] != document["reference_run"]:
                    raise RequestError("downloaded independent reference is another run")
            return 0
        if args.command in ("run-mlx", "reference") and "card_free_gib" in document:
            raise RequestError("card_free_gib is of the qwen4-cuda run; a Mac has mac_memory_gib")
        if args.command in ("run", "reference") and "mac_memory_gib" in document:
            raise RequestError("mac_memory_gib is of the qwen4-mlx run; a card has card_free_gib")
        if args.command in ("run", "reference") and {"draft", "env"} & set(document):
            raise RequestError("draft and env are of the qwen4-mlx run")
        if args.command in ("run", "run-mlx"):
            binary = args.binary.resolve()
            with snapshot_to_run(args.output, args.preparer.resolve(), args.scratch) as snapshot:
                passed = (run(args.output, snapshot, binary, args.wait_minutes, args.run_minutes)
                          if args.command == "run" else
                          run_mlx(args.output, snapshot, binary, args.run_minutes))
        elif args.command == "reference":
            passed = run_reference(args.output, args.wait_minutes, args.run_minutes)
        else:
            passed = summarize(args.output)
    except (ValueError, local_snapshot.CopyError) as error:
        print(f"::error::{error}")
        return 1
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
