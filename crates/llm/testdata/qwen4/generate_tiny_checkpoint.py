# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers @ https://github.com/huggingface/transformers/archive/5851118fecbd61de76032e0b50c5e8dd4ba4b16e.tar.gz",
# ]
# ///
"""Generate a tiny random Qwen4 checkpoint and transformers' outputs for it (SW-7375).

Writes, next to this file:

* `tiny/`: `config.json`, three safetensors shards and their index. The tensor names, the BF16
  storage, the fused experts, the sharded lookup table, the I64 hash constants, the vision tower and
  the MTP head are those of `Qwen/Qwen4-35B-A3B`; the generator compares the names with the published
  index and fails on any difference. Every geometry is small and every weight random.
* `tiny_reference.safetensors`: inputs and float32 outputs for the MLX and Candle parity tests.

    uv run crates/llm/testdata/qwen4/generate_tiny_checkpoint.py

Run it by hand; it needs no GPU and downloads only `config.json` and the index. Running the tiny model
is inference, so a test that does belongs in a model-proof workflow and not in ordinary CI. Reading
the config, the hash and the lookup table is not, and ordinary tests use these files for that.

# The tiny model

Eight layers, so there are two sparse-attention layers (3 and 7) and the lookup table sits at layer 1
as published. The sparse attention keeps 3 groups of 4 tokens, so it drops groups from the 16th token on.
Norm weights are away from 0 because the published norms multiply by `1 + weight`. Weights are BF16
values, so loading them in float32 or in BF16 gives the same model.

# The reference tensors

All are unbatched. `T` is the sequence length, `S = 4 * 32` the residual streams side by side.

| tensor | shape | what it is |
| --- | --- | --- |
| `{case}.input_ids` | `[T]` | image and video placeholders included |
| `{case}.logits` | `[T, 256]` | the whole sequence in one call |
| `{case}.position_ids` | `[3, T]` | M-RoPE positions, time, height, width (media cases) |
| `{case}.pixel_values`, `{case}.grid_thw` | | flattened patches as the processor lays them out |
| `{case}.vision` | `[tokens, 32]` | the vision tower's merged output |
| `long.cached_logits` | `[T, 256]` | the same sequence, one token per call |
| `long.lookup_rows` | `[T, 4]` | table rows each token reads |
| `long.lookup` | `[T, 32]` | those rows, back to back |
| `long.ple` | `[T, S]` | what the lookup layer adds to the streams of layer 1 |
| `long.streams.{i}` | `[T, S]` | streams after layer `i`; 7 is the MTP head's input |
| `long.mixed.0` | `[T, 32]` | layer 0's attention input, mixed from the streams |
| `long.injection.0` | `[T, 4]` | how much of the block's output each stream receives |
| `long.attended.{3,7}` | `[T, T]` | 1 where the sparse attention lets a token (row) see another |
| `long.last_hidden` | `[T, 32]` | the final mixer's output, the input of `lm_head` |
| `long.mtp_logits` | `[T - 1, 256]` | MTP head given `streams.7[:-1]` and `input_ids[1:]` at positions `1..T` |

Cases: `text` (12 tokens, nothing dropped), `long` (64 tokens, groups dropped, an end of text inside),
`image` (grid 1x4x6) and `video` (grid 2x4x4, two frames, each with its own markers).
"""

import json
import math
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file
from transformers import Qwen4MoeForConditionalGeneration
from transformers.modeling_layers import MtpModel
from transformers.models.qwen4_moe import Qwen4MoeConfig, modeling_qwen4_moe

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
OUT = Path(__file__).resolve().parent
TINY = OUT / "tiny"

VOCAB, EOS, VISION_START, VISION_END, IMAGE, VIDEO = 256, 250, 251, 252, 253, 254
LAYERS, SPARSE = 8, (3, 7)


# A group that matches no query scores exactly 0, so groups often tie for the last place. Which of them
# `topk`, the default, keeps depends on the kernel; with this the first one wins on every device.
modeling_qwen4_moe.select_topk_indices.__defaults__ = (True,)


def published(name):
    path = hf_hub_download(REPO, name, revision=REVISION)
    return json.loads(Path(path).read_text())


def tiny_config():
    """The published config with small geometries, so every field it has stays covered."""
    config = published("config.json")
    config |= {
        "image_token_id": IMAGE,
        "video_token_id": VIDEO,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": VISION_END,
    }
    text = config["text_config"]
    text |= {
        "bos_token_id": EOS,
        "eos_token_id": EOS,
        "hc_lowrank": 8,
        "head_dim": 32,
        "heads_per_ngram": 2,
        "hidden_size": 32,
        "indexer_budget": 12,
        "indexer_head_dim": 16,
        "indexer_n_heads": 2,
        "layer_types": text["layer_types"][:LAYERS],
        "linear_key_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 8,
        "make_ngram_vocab_size_divisible_by": 8,
        "max_position_embeddings": 1024,
        "moe_intermediate_size": 16,
        "ngram_vocab_size_base": 500,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_hidden_layers": LAYERS,
        "ple_embed_dim": 32,
        "shared_expert_intermediate_size": 16,
        "split_ngram_parts": 4,
        "vocab_size": VOCAB,
    }
    text["rope_parameters"]["mrope_section"] = [2, 1, 1]
    config["vision_config"] |= {
        "depth": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 4,
        "num_position_embeddings": 16,
        "out_hidden_size": 32,
        "patch_size": 4,
    }
    return config


def randomize(model):
    """Give every weight an influence on the output. The library's own initialization leaves the norms
    at their neutral value and the rest too small to tell one model from another."""
    for module in model.modules():
        for name, weight in module.named_parameters(recurse=False):
            noise = torch.randn_like(weight)
            if name == "A_log":
                continue
            if isinstance(module, modeling_qwen4_moe.Qwen4MoeTextRMSNorm):
                value = 0.2 * noise
            elif name == "dt_bias" or (name == "weight" and weight.ndim == 1):
                value = 1 + 0.2 * noise
            elif weight.ndim == 1:
                value = 0.1 * noise
            elif isinstance(module, torch.nn.Embedding):
                value = noise
            else:
                value = noise / math.sqrt(weight[0].numel() if weight.ndim != 3 else weight.shape[-1])
            weight.data = value.to(torch.bfloat16).float()


def official_tensors(model, mtp, config):
    """The checkpoint's tensors under their published names and dtypes. `save_pretrained` would split
    the experts into one tensor each, which the published checkpoint does not."""
    tensors = model.state_dict()
    (table,) = [name for name in tensors if name.endswith("ngram_embedding.weight")]
    shards = tensors.pop(table).chunk(config["text_config"]["split_ngram_parts"])
    tensors |= {table.replace(".weight", f".shard_{i}.weight"): shard for i, shard in enumerate(shards)}
    for name, value in mtp.state_dict().items():
        if not name.startswith("layers.0."):
            continue
        name = name.removeprefix("layers.0.")
        for inner, outer in {
            "e_proj.": "fc_embedding.",
            "h_proj.": "fc_hidden.",
            "enorm.": "pre_fc_norm_embedding.",
            "hnorm.": "pre_fc_norm_hidden.",
            "mtp_block.": "layers.0.",
        }.items():
            if name.startswith(inner):
                name = outer + name.removeprefix(inner)
        tensors[f"mtp.{name}"] = value
    tensors = {
        name: (value.to(torch.bfloat16) if value.is_floating_point() else value).clone()
        for name, value in tensors.items()
    }

    def in_tiny(name):
        limits = {r"language_model\.layers\.(\d+)": LAYERS, r"visual\.blocks\.(\d+)": 2, r"shard_(\d+)": 4}
        return all(int(m[1]) < n for p, n in limits.items() if (m := re.search(p, name)))

    wanted = {n for n in published("model.safetensors.index.json")["weight_map"] if in_tiny(n)}
    if wanted != set(tensors):
        raise SystemExit(f"tensor names differ from the published ones: {sorted(wanted ^ set(tensors))}")
    return tensors


def save_checkpoint(tensors, config, destination=TINY):
    """Three files, with the lookup table's shards divided between the first two."""
    if destination == TINY and destination.exists():
        shutil.rmtree(destination)
    destination.mkdir()

    def file_of(name):
        if match := re.search(r"shard_(\d+)", name):
            return int(match[1]) // 2
        return 2 if name.startswith(("mtp.", "model.visual.", "lm_head.")) else len(name) % 2

    weight_map = {}
    for part in range(3):
        file = f"model-{part + 1:05}-of-00003.safetensors"
        chosen = {n: t for n, t in tensors.items() if file_of(n) == part}
        save_file(chosen, destination / file, metadata={"format": "pt"})
        weight_map |= dict.fromkeys(chosen, file)
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {"metadata": {"total_size": size}, "weight_map": dict(sorted(weight_map.items()))}
    (destination / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def cases(generator):
    def words(n):
        return torch.randint(0, EOS, (n,), generator=generator)

    def patches(grid):
        # 3 channels, 2 frames and a 4x4 patch per row.
        values = torch.randn(math.prod(grid), 3 * 2 * 4 * 4, generator=generator)
        return values.to(torch.bfloat16).float()

    def ids(*parts):
        return torch.cat([p if torch.is_tensor(p) else torch.tensor(p) for p in parts])

    long = words(64)
    long[37] = EOS
    image, video = (1, 4, 6), (2, 4, 4)
    frame = [VISION_START, *[VIDEO] * 4, VISION_END]
    return {
        "text": {"input_ids": words(12)},
        "long": {"input_ids": long},
        "image": {
            "input_ids": ids(words(5), [VISION_START, *[IMAGE] * 6, VISION_END], words(17)),
            "pixel_values": patches(image),
            "grid_thw": torch.tensor(image),
        },
        "video": {
            "input_ids": ids(words(3), [VISION_START], words(4), frame, words(4), frame, [VISION_END], words(9)),
            "pixel_values": patches(video),
            "grid_thw": torch.tensor(video),
        },
    }


def model_inputs(case):
    ids = case["input_ids"][None]
    inputs = {"input_ids": ids}
    if "grid_thw" in case:
        image = bool((ids == IMAGE).any())
        inputs["mm_token_type_ids"] = (ids == IMAGE).int() + 2 * (ids == VIDEO).int()
        inputs["pixel_values" if image else "pixel_values_videos"] = case["pixel_values"]
        inputs["image_grid_thw" if image else "video_grid_thw"] = case["grid_thw"][None]
    return inputs


class Recorder:
    """Keeps the outputs and inputs of the modules the debugging tensors come from."""

    def __init__(self, model):
        self.seen = {}
        text = model.model.language_model
        for name, module in {
            "mixed.0": text.layers[0].attn_hyper_connection,
            "lookup": text.layers[1].ple.ple_embedding,
            "lookup_rows": text.layers[1].ple.ple_embedding.ngram_embedding,
            "ple": text.layers[1].ple,
            "last_hidden": text.hyper_connection_mixer,
            "vision": model.model.visual,
            "text": text,
            **{f"streams.{i}": layer for i, layer in enumerate(text.layers)},
            **{f"attended.{i}": text.layers[i].self_attn.indexer for i in SPARSE},
        }.items():
            module.register_forward_hook(self.record(name), with_kwargs=True)

    def record(self, name):
        def hook(_module, args, kwargs, output):
            self.seen[name] = (args, kwargs, output)

        return hook

    def output(self, name):
        return self.seen[name][2]


def attended(indices, length):
    """`[T, T]` from the token indices the indexer returns, where -1 stands for nothing."""
    indices = indices[0]
    mask = torch.zeros(length, length + 1, dtype=torch.uint8)
    mask.scatter_(1, indices.where(indices >= 0, length), 1)
    return mask[:, :length]


@torch.no_grad()
def reference(model, mtp):
    recorder = Recorder(model)
    tensors = {}
    for name, case in cases(torch.Generator().manual_seed(7375)).items():
        out = {key: value.contiguous() for key, value in case.items()}
        out["logits"] = model(**model_inputs(case), use_cache=False).logits[0]
        if "grid_thw" in case:
            out["position_ids"] = recorder.seen["text"][1]["position_ids"][-3:, 0].contiguous()
            # The model replaces the tower's output with one tensor per image or video.
            out["vision"] = torch.cat(recorder.output("vision").pooler_output)
        if name == "long":
            out |= long_tensors(model, mtp, recorder, case["input_ids"])
        tensors |= {f"{name}.{key}": value for key, value in out.items()}
    return tensors


def long_tensors(model, mtp, recorder, ids):
    length = len(ids)
    mixed, _, injection = recorder.output("mixed.0")
    out = {
        "mixed.0": mixed[0],
        "injection.0": injection[0],
        "lookup_rows": recorder.seen["lookup_rows"][0][0][0],
        "lookup": recorder.output("lookup")[0],
        "ple": recorder.output("ple")[0],
        "last_hidden": recorder.output("last_hidden")[0],
        **{f"streams.{i}": recorder.output(f"streams.{i}")[0] for i in range(LAYERS)},
        **{f"attended.{i}": attended(recorder.output(f"attended.{i}"), length) for i in SPARSE},
    }
    streams = out[f"streams.{LAYERS - 1}"]
    positions = torch.arange(1, length)[None]
    hidden = mtp.forward_layer(0, streams[None, :-1], positions[None].expand(3, 1, -1), None, input_ids=ids[None, 1:])
    out["mtp_logits"] = mtp._project_to_logits(hidden)[0]

    cache, steps = None, []
    for token in ids:
        step = model(input_ids=token[None, None], cache=cache, use_cache=True)
        cache = step.cache
        steps.append(step.logits[0])
    out["cached_logits"] = torch.cat(steps)
    return {key: value.clone() for key, value in out.items()}


@torch.no_grad()
def check_sensitivity(model, tensors):
    """A parity test only means something if the parts it covers change the output."""

    def difference(a, b):
        return (a - b).abs().max().item()

    expected = tensors["long.logits"]
    inputs = {"input_ids": tensors["long.input_ids"][None]}
    if difference(expected, tensors["long.cached_logits"]) > 1e-4:
        raise SystemExit("decoding token by token gives other logits")
    text = model.model.language_model
    indexers = [text.layers[i].self_attn.indexer for i in SPARSE]
    for indexer in indexers:
        indexer.token_budget = 1 << 20
    dense = difference(expected, model(**inputs).logits[0])
    for indexer in indexers:
        indexer.token_budget = 12
    weight = text.layers[1].ple.ple_embedding.ngram_embedding.weight
    rows = weight.clone()
    weight.zero_()
    no_lookup = difference(expected, model(**inputs).logits[0])
    weight.copy_(rows)
    print(f"largest logit {expected.abs().max():.2f}; attending to everything moves one by {dense:.3f}")
    print(f"and an empty lookup table by {no_lookup:.3f}")
    if min(dense, no_lookup) < 0.1:
        raise SystemExit("the tiny model does not depend on its sparse attention or its lookup table")


def main():
    torch.manual_seed(20260)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    config = tiny_config()
    model = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(**config)).float()
    randomize(model)
    mtp = MtpModel(model, 1).float()
    randomize(mtp.layers)
    save_checkpoint(official_tensors(model, mtp, config), config)

    # Everything below comes from the files just written, as a backend will read them.
    load = {"dtype": torch.float32, "attn_implementation": "eager"}
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(TINY, output_loading_info=True, **load)
    if info["missing_keys"] or info["unexpected_keys"]:
        raise SystemExit(f"transformers does not load the checkpoint cleanly: {info}")
    mtp = MtpModel.from_pretrained(model.eval()).eval()
    tensors = reference(model, mtp)
    check_sensitivity(model, tensors)
    save_file(tensors, OUT / "tiny_reference.safetensors")


if __name__ == "__main__":
    main()
