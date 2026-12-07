# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "psutil==7.2.2",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers==5.26.0",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu132", marker = "sys_platform == 'win32'" }
# torchvision = { index = "pytorch-cu132", marker = "sys_platform == 'win32'" }
#
# [[tool.uv.index]]
# name = "pytorch-cu132"
# url = "https://download.pytorch.org/whl/cu132"
# explicit = true
# ///
"""What transformers makes of one image request to Gemma 4 31B or 26B-A4B (SW-7416, acceptance test 1).

``gemma4_acceptance.py`` runs this under its card lock and compares the Candle/CUDA and MLX Rust runs
with the result. Both Google's official checkpoints (``google/gemma-4-31B-it`` ~63 GB and
``google/gemma-4-26B-A4B-it`` ~52 GB) fit comfortably in BF16 on one 96 GiB CUDA card.

Written to ``--output``:

* ``reference.json``:
  - ``conversation``, ``budget``, ``image_size``, ``num_soft_tokens``: metadata of the request.
  - ``ids``, ``positions``: the prompt with the image expanded into ``<|image|>`` soft tokens framed
    by BOI/EOI, then the ``greedy`` tokens; their 1D positions repeated across three rows for wire
    compatibility with ``core_llm_testkit::run_reference_sequence``.
  - ``image``: the positions of the first image placeholder and of the first token after the last one.
  - ``greedy``, ``token_ids``, ``text``, ``greedy_gaps``: the tokens of cached greedy decoding (with
    thinking disabled), decoded text, and at each step the margin between the best and second-best
    logits.
  - ``top_ids``, ``top``: the five highest logits at every position, the whole sequence in one call.
  - ``eager``, ``cached``: the logits of those ids from the same weights with eager attention, and
    (for the generated part) from cached decoding. Where they differ from ``top`` is how far rounding
    alone moves this model in BF16.
  - ``bf16_feature_error``: relative RMS error of the BF16 vision tower + projector against float32.
  - ``hub_kernels``: the modules whose code came from a Hub kernel. Always empty: the run fails
    otherwise, because the reference is transformers' own Python code.
* ``pixels.f32``: the PIL-bicubic image processor's unpadded patches (little-endian float32).
* ``features.f32``: the vision tower + projector output with the same weights in float32.
"""

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import psutil
import torch
import transformers
from PIL.Image import open as open_image
from transformers import AutoModelForImageTextToText, AutoProcessor

NEW_TOKENS = 64
DEFAULT_BUDGET = 560
SUPPORTED_BUDGETS = (70, 140, 280, 560, 1120)
TOP = 5
DTYPE = torch.bfloat16


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def hub_kernels(model):
    """The modules and functions of `model` that `kernels.kernelize` gave the code of a Hub repository."""
    return [
        f"{name}: {part.__dict__['_kernel_repo']}"
        for name, module in model.named_modules()
        for part in (module, *getattr(module, "_kernel_funcs", {}).values())
        if "_kernel_repo" in part.__dict__
    ]


def load(snapshot: Path, device: str):
    # By default transformers replaces layers with compiled code from the Hub when it loads on a GPU.
    os.environ["USE_HUB_KERNELS"] = "NO"
    model, info = AutoModelForImageTextToText.from_pretrained(
        snapshot,
        dtype=DTYPE,
        device_map={"": device},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["unexpected_keys"]:
        raise SystemExit(f"the checkpoint does not load cleanly: {info}")
    if getattr(model, "use_kernels", False) or hub_kernels(model):
        raise SystemExit(f"Hub kernels replaced part of the model: {hub_kernels(model)}")
    return model.eval()


def relative_rms(values: torch.Tensor, reference: torch.Tensor) -> float:
    return ((values - reference).square().mean().sqrt() / reference.square().mean().sqrt()).item()


def build_messages(conversation: dict) -> list[dict]:
    turn = conversation["turns"][0]
    messages: list[dict] = []
    if conversation.get("system"):
        messages.append({"role": "system", "content": conversation["system"]})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": turn["text"]}],
        }
    )
    return messages


def model_inputs(model, ids: list[int], pixel_values: torch.Tensor, image_position_ids: torch.Tensor):
    input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
    image_token_id = model.config.image_token_id
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "mm_token_type_ids": (input_ids == image_token_id).to(dtype=torch.long),
        "pixel_values": pixel_values.to(device=model.device, dtype=model.dtype),
        "image_position_ids": image_position_ids.to(device=model.device, dtype=torch.long),
    }


@torch.no_grad()
def reference(model, snapshot: Path, conversation: dict, max_tokens: int, budget_override: int | None):
    turn = conversation["turns"][0]
    if (
        conversation.get("thinking") != "off"
        or conversation.get("sampling") != "greedy"
        or len(turn.get("images", [])) != 1
    ):
        raise SystemExit("the reference conversation must be greedy, without thinking, with one image")

    budget = budget_override or turn.get("image_soft_token_budget") or conversation.get("image_soft_token_budget") or DEFAULT_BUDGET
    if budget not in SUPPORTED_BUDGETS:
        raise SystemExit(f"budget must be one of {SUPPORTED_BUDGETS}, got {budget!r}")

    image_path = Path(turn["images"][0])
    image = open_image(image_path).convert("RGB")
    width, height = image.size
    if width == height:
        raise SystemExit(f"AT1 reference image must be non-square, got {width}x{height} ({image_path})")

    # PIL bicubic (`use_fast=False`) matches the Rust backends' `resize_bicubic_u8`.
    processor = AutoProcessor.from_pretrained(snapshot, use_fast=False)
    rendered = processor.apply_chat_template(
        build_messages(conversation),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    processed = processor(
        text=rendered,
        images=[image],
        return_tensors="pt",
        text_kwargs={"add_special_tokens": False},
        images_kwargs={"max_soft_tokens": budget},
    )
    ids = processed["input_ids"][0].tolist()
    bos_id = getattr(processor.tokenizer, "bos_token_id", None)
    if bos_id is not None and ids[:2] == [bos_id, bos_id]:
        raise SystemExit(f"rendered prompt has duplicate BOS tokens: {ids[:4]}")
    pixel_values = processed["pixel_values"]
    image_position_ids = processed["image_position_ids"]
    image_token_id = model.config.image_token_id
    image_positions = [idx for idx, tok in enumerate(ids) if tok == image_token_id]
    if not image_positions:
        raise SystemExit("rendered prompt contains no image placeholder tokens")
    first, end = image_positions[0], image_positions[-1] + 1
    placeholders = len(image_positions)

    # Extract unpadded patches to match Rust `preprocess_gemma4_image` layout.
    valid_mask = (image_position_ids != -1).all(dim=-1)
    unpadded_pixels = pixel_values[valid_mask].float().cpu().contiguous()

    gen_inputs = model_inputs(model, ids, pixel_values, image_position_ids)
    generated = model.generate(
        **gen_inputs,
        do_sample=False,
        max_new_tokens=max_tokens,
        return_dict_in_generate=True,
        output_logits=True,
    )
    greedy = generated.sequences[0, len(ids) :].tolist()
    steps = torch.cat(generated.logits).float()
    best = steps.topk(2).values
    decoded = processor.tokenizer.decode(greedy, skip_special_tokens=False)
    print(f"{len(ids)} prompt tokens ({placeholders} image soft tokens, budget={budget}); greedy: {decoded!r}", flush=True)

    full_ids = ids + greedy
    full_inputs = model_inputs(model, full_ids, pixel_values, image_position_ids)
    logits = model(**full_inputs, use_cache=False).logits[0]
    # In pieces: the whole sequence over Gemma 4's 262k vocabulary is several GiB in float32.
    top_pieces = [piece.float().topk(TOP) for piece in logits.split(128)]
    top_ids = torch.cat([piece.indices for piece in top_pieces])
    top = torch.cat([piece.values for piece in top_pieces])
    cached = steps.gather(1, top_ids[len(ids) - 1 : len(ids) - 1 + len(greedy)])
    del logits

    model.set_attn_implementation("eager")
    eager_logits = model(**full_inputs, use_cache=False).logits[0]
    eager_pieces = [
        piece.float().gather(1, ids_piece)
        for piece, ids_piece in zip(eager_logits.split(128), top_ids.split(128))
    ]
    eager = torch.cat(eager_pieces)
    del eager_logits

    model.set_attn_implementation("sdpa")
    pv_dev = full_inputs["pixel_values"]
    pos_dev = full_inputs["image_position_ids"]
    stored_out = model.model.get_image_features(pixel_values=pv_dev, image_position_ids=pos_dev).pooler_output
    stored = torch.cat(list(stored_out), dim=0).float()

    f32_tower = copy.deepcopy(model.model.vision_tower).float()
    f32_embed = copy.deepcopy(model.model.embed_vision).float()
    f32_pv = pixel_values.to(device=model.device, dtype=torch.float32)
    f32_hidden = f32_tower(pixel_values=f32_pv, pixel_position_ids=pos_dev).last_hidden_state
    features = f32_embed(inputs_embeds=f32_hidden).reshape(-1, stored.shape[-1])
    if features.shape != stored.shape:
        raise SystemExit(f"vision feature shape mismatch: float32 {tuple(features.shape)} vs bf16 {tuple(stored.shape)}")
    del f32_tower, f32_embed

    pos_1d = list(range(len(full_ids)))
    document = {
        "conversation": conversation["id"],
        "budget": budget,
        "image_size": [width, height],
        "num_soft_tokens": placeholders,
        "ids": full_ids,
        "positions": [pos_1d, pos_1d, pos_1d],
        "image": [first, end],
        "greedy": greedy,
        "token_ids": greedy,
        "text": decoded,
        "greedy_gaps": (best[:, 0] - best[:, 1]).tolist(),
        "top_ids": top_ids.tolist(),
        "top": top.tolist(),
        "eager": eager.tolist(),
        "cached": cached.tolist(),
        "bf16_feature_error": relative_rms(stored, features),
    }
    return document, unpadded_pixels, features


def host_memory():
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {"total_bytes": memory.total, "available_bytes": memory.available, "swap_free_bytes": swap.free}


def main():
    global DTYPE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", "--model", dest="snapshot", type=Path, required=True)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default="Describe the photograph in one detailed paragraph.")
    parser.add_argument("--budget", type=int, default=None, choices=SUPPORTED_BUDGETS)
    parser.add_argument("--max-tokens", type=int, default=NEW_TOKENS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", help="float32 checks this script on a tiny checkpoint")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    DTYPE = getattr(torch, args.dtype)

    if args.scenario is not None:
        conversation = next((c for c in read_json(args.scenario)["conversations"] if c["id"] == "describe"), None)
        if conversation is None:
            parser.error(f"{args.scenario} has no conversation `describe`")
    elif args.image is not None:
        conversation = {
            "id": "describe",
            "thinking": "off",
            "sampling": "greedy",
            "image_soft_token_budget": args.budget or DEFAULT_BUDGET,
            "max_new_tokens": args.max_tokens,
            "turns": [{"images": [str(args.image)], "text": args.prompt}],
        }
    else:
        parser.error("provide either --scenario or --image")

    args.output.mkdir(parents=True, exist_ok=True)
    host = {"before_load": host_memory()}
    print("host memory before the load:", json.dumps(host["before_load"]), flush=True)
    started = time.monotonic()
    model = load(args.snapshot, args.device)
    print(f"loaded in {time.monotonic() - started:.0f} s", flush=True)
    host["after_load"] = host_memory()
    document, pixels, features = reference(model, args.snapshot, conversation, args.max_tokens, args.budget)
    cuda = args.device.startswith("cuda")
    document |= {
        "dtype": args.dtype,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "hub_kernels": hub_kernels(model),
        "device": torch.cuda.get_device_name(args.device) if cuda else args.device,
        "device_peak_bytes": torch.cuda.max_memory_allocated(args.device) if cuda else None,
        "host_memory": host,
        "seconds": time.monotonic() - started,
    }
    for name, values in {"pixels": pixels, "features": features}.items():
        (args.output / f"{name}.f32").write_bytes(values.float().cpu().contiguous().numpy().astype("<f4").tobytes())
    text = json.dumps(document, ensure_ascii=False) + "\n"
    (args.output / "reference.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.output / 'reference.json'}", flush=True)


if __name__ == "__main__":
    main()
