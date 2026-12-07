# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "numpy==2.5.5",
#     "peft==0.22.0",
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
"""What transformers makes of one image request to Qwen4-35B-A3B (SW-7385, acceptance test 1).

``qwen4_acceptance.py`` runs this under its card lock and compares the Rust runs with the result.
The published 5.26.0 release has the same ``modeling_qwen4_moe.py`` as commit 5851118f, which the
tiny fixtures were generated with.

The weights go on one card (about 68 GiB in BF16). The 38 GiB n-gram table stays in its files: each
step reads the rows it needs through a read-only mapping, so neither the card nor the host's memory
has to hold it.

Written to ``--output``:

* ``reference.json``:
  - ``ids``, ``positions``, ``grid``: the prompt with the image expanded, then the ``greedy`` tokens;
    their M-RoPE positions (time, height, width); the image's patch grid.
  - ``image``: the positions of its first placeholder and of the first token after the last one.
  - ``greedy``, ``greedy_gaps``: the tokens of cached greedy decoding, and at each how far the second
    most likely token was behind.
  - ``top_ids``, ``top``: the five highest logits at every position, the whole sequence in one call.
  - ``eager``, ``cached``: the logits of those ids from the same weights with the other attention
    implementation, and (for the generated part) from cached decoding. Where they differ from ``top``
    is how far rounding alone moves this model in BF16.
  - ``bf16_feature_error``: relative RMS error of the BF16 vision tower against the float32 one.
  - ``hub_kernels``: the modules whose code came from a Hub kernel. Always empty: the run fails
    otherwise, because the reference is transformers' own Python code.
* ``pixels.f32``: the image processor's patches. ``features.f32``: the vision tower's output with
  the same weights in float32, which is how the Rust backends run the tower.
"""

import argparse
import copy
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import transformers
from tokenizers import Tokenizer
from torchvision.io import ImageReadMode, decode_image
from transformers import Qwen2VLImageProcessor, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe

NEW_TOKENS = 64
TOP = 5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MappedRows(torch.nn.Module):
    """The n-gram table read from the checkpoint's shards, in place of an ``nn.Embedding`` of it."""

    def __init__(self, snapshot, layer):
        super().__init__()
        self.weight = torch.empty(0, device="cpu")  # its device is where the caller sends the ids
        pattern = re.compile(rf"\.layers\.{layer}\.ple\..*\.ngram_embedding\.shard_(\d+)\.weight$")
        files = read_json(snapshot / "model.safetensors.index.json")["weight_map"]
        names = {int(match[1]): name for name in files if (match := pattern.search(name))}
        if not names or sorted(names) != list(range(len(names))):
            raise SystemExit(f"layer {layer} has no complete n-gram table in the index")
        self.parts = [self.map(snapshot / files[name], name) for _, name in sorted(names.items())]
        self.starts = np.cumsum([0] + [len(part) for part in self.parts])

    @staticmethod
    def map(path, name):
        with path.open("rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            entry = json.loads(handle.read(length))[name]
        if entry["dtype"] != "BF16":
            raise SystemExit(f"{name} is {entry['dtype']}, not BF16")
        offset = 8 + length + entry["data_offsets"][0]
        return np.memmap(path, dtype="<i2", mode="r", offset=offset, shape=tuple(entry["shape"]))

    def forward(self, ids):
        flat = ids.reshape(-1).numpy()
        if flat.size and (flat.min() < 0 or flat.max() >= self.starts[-1]):
            raise IndexError("an n-gram id is outside the table")
        rows = np.empty((flat.size, self.parts[0].shape[1]), dtype="<i2")
        part = np.searchsorted(self.starts, flat, side="right") - 1
        for index in np.unique(part):
            here = part == index
            rows[here] = self.parts[index][flat[here] - self.starts[index]]
        return torch.from_numpy(rows).view(torch.bfloat16).to(DTYPE).reshape(*ids.shape, -1)


DTYPE = torch.bfloat16


def hub_kernels(model):
    """The modules and functions of `model` that `kernels.kernelize` gave the code of a Hub repository."""
    return [
        f"{name}: {part.__dict__['_kernel_repo']}"
        for name, module in model.named_modules()
        for part in (module, *getattr(module, "_kernel_funcs", {}).values())
        if "_kernel_repo" in part.__dict__
    ]


def load(snapshot, device):
    # By default transformers replaces layers with compiled code from the Hub when it loads on a GPU.
    os.environ["USE_HUB_KERNELS"] = "NO"
    embedding = modeling_qwen4_moe.Qwen4MoeTextNGramEmbedding
    construct = embedding.__init__

    def construct_mapped(self, config, embedding_dim, layer_idx, *args, **kwargs):
        construct(self, config, embedding_dim, layer_idx, *args, **kwargs)
        self.ngram_embedding = MappedRows(snapshot, layer_idx)

    embedding.__init__ = construct_mapped
    # Groups that match no query all score 0, and which of them `topk` keeps depends on the kernel.
    # With this the first one wins, as in the Rust backends.
    modeling_qwen4_moe.select_topk_indices.__defaults__ = (True,)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        snapshot, dtype=DTYPE, device_map={"": device}, attn_implementation="sdpa", output_loading_info=True
    )
    # Transformers may name the table by its shards or as the one tensor they make up.
    unexpected = [name for name in info["unexpected_keys"] if ".ngram_embedding." not in name]
    if info["missing_keys"] or info["mismatched_keys"] or unexpected:
        raise SystemExit(f"the checkpoint does not load cleanly: {info}")
    if model.use_kernels or hub_kernels(model):
        raise SystemExit(f"Hub kernels replaced part of the model: {hub_kernels(model)}")
    return model.eval()


def model_inputs(model, ids, pixels, grid):
    ids = torch.tensor([ids], device=model.device)
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": (ids == model.config.image_token_id).int(),
        "pixel_values": pixels.to(model.device),
        "image_grid_thw": grid.to(model.device),
    }


def prompt(tokenizer, text, placeholders):
    pads = "<|image_pad|>" * placeholders
    rendered = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n<|vision_start|>{pads}<|vision_end|>{text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    return tokenizer.encode(rendered, add_special_tokens=False).ids


def relative_rms(values, reference):
    return ((values - reference).square().mean().sqrt() / reference.square().mean().sqrt()).item()


@torch.no_grad()
def reference(model, snapshot, conversation):
    turn = conversation["turns"][0]
    if conversation["thinking"] != "off" or conversation["sampling"] != "greedy" or len(turn["images"]) != 1:
        raise SystemExit("the reference conversation must be greedy, without thinking, with one image")
    processor = Qwen2VLImageProcessor.from_pretrained(snapshot)
    processed = processor(images=[decode_image(turn["images"][0], ImageReadMode.RGB)], return_tensors="pt")
    pixels, grid = processed["pixel_values"], processed["image_grid_thw"]
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer-compat" / "tokenizer.json"))
    placeholders = int(grid.prod()) // processor.merge_size**2
    ids = prompt(tokenizer, turn["text"], placeholders)
    first = ids.index(model.config.image_token_id)

    generated = model.generate(
        **model_inputs(model, ids, pixels, grid),
        do_sample=False, max_new_tokens=NEW_TOKENS, return_dict_in_generate=True, output_logits=True,
    )  # fmt: skip
    greedy = generated.sequences[0, len(ids) :].tolist()
    steps = torch.cat(generated.logits).float()
    best = steps.topk(2).values
    print(f"{len(ids)} prompt tokens; greedy: {tokenizer.decode(greedy, skip_special_tokens=False)!r}", flush=True)

    seen = {}
    text = model.model.language_model
    hook = text.register_forward_pre_hook(lambda _m, _a, kwargs: seen.update(kwargs), with_kwargs=True)
    inputs = model_inputs(model, ids + greedy, pixels, grid)
    logits = model(**inputs, use_cache=False).logits[0]
    hook.remove()
    # In pieces: the whole sequence over the vocabulary is several GiB in float32.
    top = [piece.float().topk(TOP) for piece in logits.split(256)]
    top_ids = torch.cat([piece.indices for piece in top])
    top = torch.cat([piece.values for piece in top])
    cached = steps.gather(1, top_ids[len(ids) - 1 : len(ids) - 1 + len(greedy)])
    del logits

    model.set_attn_implementation("eager")
    eager = model(**inputs, use_cache=False).logits[0].gather(1, top_ids).float()

    visual = model.model.visual
    model.set_attn_implementation("sdpa")
    run = lambda tower: tower(inputs["pixel_values"].to(tower.dtype), grid_thw=inputs["image_grid_thw"])  # noqa: E731
    stored = run(visual).pooler_output.float()
    features = run(copy.deepcopy(visual).float()).pooler_output
    document = {
        "conversation": conversation["id"],
        "ids": ids + greedy,
        "positions": seen["position_ids"][-3:, 0].tolist(),
        "grid": grid[0].tolist(),
        "image": [first, first + placeholders],
        "greedy": greedy,
        "greedy_gaps": (best[:, 0] - best[:, 1]).tolist(),
        "top_ids": top_ids.tolist(),
        "top": top.tolist(),
        "eager": eager.tolist(),
        "cached": cached.tolist(),
        "bf16_feature_error": relative_rms(stored, features),
    }
    return document, pixels, features


@torch.no_grad()
def lora_reference(model, snapshot, adapter_path, scenario, output):
    """Capture independent PEFT/Transformers logits and its own BF16 rounding on identical inputs."""
    import peft

    from qwen4_lora import check_adapter, dump, fixture, reference_limits

    adapter = check_adapter(adapter_path)
    turn = scenario["logits"]["turns"][0]
    pixels = decode_image(turn["images"][0], ImageReadMode.RGB)
    processor = Qwen2VLImageProcessor.from_pretrained(snapshot)
    processed = processor(images=[pixels], return_tensors="pt")
    grid = processed["image_grid_thw"]
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer-compat" / "tokenizer.json"))
    ids = prompt(tokenizer, turn["text"], int(grid.prod()) // processor.merge_size**2)
    inputs = model_inputs(model, ids, processed["pixel_values"], grid)

    # The published adapter was trained against Qwen4MoeForCausalLM. In the upstream
    # conditional-generation class the same decoder lives below model.language_model.
    adapted = peft.PeftModel.from_pretrained(
        model,
        adapter_path,
        key_mapping={r"^model\.layers\.": "model.language_model.layers."},
        strict_adapter_check="error",
    ).eval()
    matched = [name for name, value in adapted.named_parameters() if ".lora_" in name and "default" in name
               and value.numel()]
    if len(matched) != 260 or any(".model.language_model.layers." not in name for name in matched):
        raise RuntimeError("PEFT did not attach all 260 LoRA tensors to the Qwen 4 language decoder")

    seen = {}
    hook = model.model.language_model.register_forward_pre_hook(
        lambda _m, _a, kwargs: seen.update(kwargs), with_kwargs=True)
    try:
        def pair():
            result = {}
            for attention in ("sdpa", "eager"):
                model.set_attn_implementation(attention)
                result[attention] = adapted(**inputs, use_cache=False).logits[0, -1].float().cpu().tolist()
            return result

        with adapted.disable_adapter():
            base = pair()
        active = pair()
    finally:
        hook.remove()
    receipt = {
        "schema_version": 1,
        "source_sha": os.environ.get("GITHUB_SHA"),
        "run_id": os.environ.get("GITHUB_RUN_ID"),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
        "adapter_digest": adapter["digest"],
        "base_identity": fixture()["base"],
        "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(model.device),
        "device_peak_bytes": torch.cuda.max_memory_allocated(model.device),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "ids": ids,
        "positions": seen["position_ids"][-3:, 0].tolist(),
        "base": base,
        "adapted": active,
    }
    receipt["tolerance"] = reference_limits(receipt)
    dump(output / "lora-reference.json", receipt)


def host_memory():
    memory, swap = psutil.virtual_memory(), psutil.swap_memory()
    return {"total_bytes": memory.total, "available_bytes": memory.available, "swap_free_bytes": swap.free}


def main():
    global DTYPE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--adapter", type=Path, help="Run the pinned Qwen 4 PEFT oracle")
    parser.add_argument("--dtype", default="bfloat16", help="float32 checks this script on the tiny checkpoint")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    DTYPE = getattr(torch, args.dtype)
    scenario = read_json(args.scenario)
    conversation = next((c for c in scenario["conversations"] if c["id"] == "describe"), None)
    if conversation is None and args.adapter is None:
        parser.error(f"{args.scenario} has no conversation `describe`")

    host = {"before_load": host_memory()}
    print("host memory before the load:", json.dumps(host["before_load"]), flush=True)
    started = time.monotonic()
    model = load(args.snapshot, args.device)
    print(f"loaded in {time.monotonic() - started:.0f} s", flush=True)
    host["after_load"] = host_memory()
    if args.adapter:
        lora_reference(model, args.snapshot, args.adapter, scenario, args.output)
        return
    document, pixels, features = reference(model, args.snapshot, conversation)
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
