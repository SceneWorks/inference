# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "huggingface-hub>=0.27",
#     "numpy>=2.0",
#     "pillow>=11.0",
#     "safetensors>=0.5",
#     "tokenizers>=0.21",
#     "torch>=2.5",
#     "torchvision>=0.20",
#     "transformers>=5.27.0.dev0",
# ]
# ///
"""Generate tiny random Gemma 4 (31B dense & 26B-A4B MoE) checkpoints and transformers parity fixtures (SW-7406).

Writes, next to this file:

* `tiny_tokenizer.json`: a 256-token Gemma 4 SentencePiece-BPE tokenizer preserving Gemma 4's
  control/special token IDs (`0..4`, `46..52`, `98`, `100`, `101`, `105`, `106`, `107`) and mapping
  the multimodal placeholder/delimiter tokens (`boi/image/eoi/video/boa/audio/eoa`) into `249..255`.
* `tiny_31b/`: `config.json`, `model.safetensors`, `tokenizer.json`, `processor_config.json`.
  Dense (`enable_moe_block: false`), 6 decoder layers (5 `sliding_attention` + 1 `full_attention`),
  `attention_k_eq_v: true`, `use_bidirectional_attention: "vision"`, `final_logit_softcapping: 30.0`,
  2-layer `gemma4_vision` tower (`patch_size: 16`, `pooling_kernel_size: 3`, `standardize: true`,
  `position_embedding_size: 10240`).
* `tiny_31b_reference.safetensors` & `tiny_31b_meta.json`: shared f32 reference inputs/outputs from
  `transformers` `Gemma4ForConditionalGeneration` covering `vision_non_square`, `vision_budget_alt`,
  `multi_image`, `video`, `long_context`, and `batch_pair`.
* `tiny_26b_moe/`: `config.json`, `model.safetensors`, `tokenizer.json`, `processor_config.json`.
  MoE (`enable_moe_block: true`, `num_experts: 16`, `top_k_experts: 8`, `moe_intermediate_size: 16`),
  6 decoder layers (5 `sliding_attention` + 1 `full_attention`), `gemma4_vision` tower.
* `tiny_26b_moe_reference.safetensors` & `moe_meta.json`: shared f32 reference inputs/outputs
  covering `moe_image` and `moe_routing_batch` (router logits, top-k indices/weights, MoE & MLP
  branches, full layer-0 output, and final logits).

All checkpoint tensor names are verified against the pinned Hugging Face `model.safetensors.index.json`
files for `google/gemma-4-31B-it` (`842da3794eaa`) and `google/gemma-4-26B-A4B-it` (`4d7ae4984b7d`),
and every checkpoint weight is stored rounded to `bfloat16` so BF16 (MLX) and F32/BF16 (Candle) load
the bit-identical model.

Run manually with the uv environment supporting Gemma 4:

    uv run crates/llm/testdata/gemma4/generate_tiny_checkpoint.py
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import (
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4ImageProcessor,
    Gemma4VideoProcessor,
)
from transformers.models.gemma4 import modeling_gemma4

OUT = Path(__file__).resolve().parent
TINY_31B = OUT / "tiny_31b"
TINY_26B = OUT / "tiny_26b_moe"

REPOS = {
    "31b": ("google/gemma-4-31B-it", "842da3794eaa", "google_31b_config.json"),
    "26b": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7d", "google_26b_config.json"),
}

VOCAB = 256
PAD_ID, EOS_ID, BOS_ID, UNK_ID, MASK_ID = 0, 1, 2, 3, 4
TURN_START_ID, TURN_END_ID = 105, 106
BOI_ID, IMAGE_ID, EOI_ID, VIDEO_ID, BOA_ID, AUDIO_ID, EOA_ID = 249, 250, 251, 252, 253, 254, 255

LOW_ADDED_IDS = {
    0: ("<pad>", True),
    1: ("<eos>", True),
    2: ("<bos>", True),
    3: ("<unk>", True),
    4: ("<mask>", True),
    46: ("<|tool>", True),
    47: ("<tool|>", True),
    48: ("<|tool_call>", True),
    49: ("<tool_call|>", True),
    50: ("<|tool_response>", True),
    51: ("<tool_response|>", True),
    52: ("<|\"|>", True),
    98: ("<|think|>", True),
    100: ("<|channel>", True),
    101: ("<channel|>", True),
    105: ("<|turn>", True),
    106: ("<turn|>", True),
    249: ("<|image>", True),
    250: ("<|image|>", True),
    251: ("<image|>", True),
    252: ("<|video|>", True),
    253: ("<|audio>", True),
    254: ("<|audio|>", True),
    255: ("<audio|>", True),
}

LAYERS = 6
VISION_LAYERS = 2
SLIDING_WINDOW = 1024


def published_json(repo: str, revision: str, filename: str, local_fallback: str | None = None) -> dict:
    if local_fallback is not None and (OUT / local_fallback).is_file():
        return json.loads((OUT / local_fallback).read_text())
    path = hf_hub_download(repo, filename, revision=revision)
    return json.loads(Path(path).read_text())


def build_tiny_tokenizer() -> Tokenizer:
    """Build a 256-token Gemma 4 BPE tokenizer compatible with core-llm::gemma4::load_tokenizer."""
    base = json.loads((OUT / "tokenizer_reduced.json").read_text())
    id_to_tok: dict[int, str] = {tid: content for tid, (content, _) in LOW_ADDED_IDS.items()}
    id_to_tok[107] = "\n"

    # Printable ASCII plus SentencePiece space marker `▁`.
    chars = ["▁"] + [chr(c) for c in range(0x21, 0x7F)]
    free_ids = [i for i in range(VOCAB) if i not in id_to_tok]
    assert len(free_ids) >= len(chars)
    for tid, ch in zip(free_ids, chars):
        id_to_tok[tid] = ch
    for tid in free_ids[len(chars) :]:
        id_to_tok[tid] = f"<unused_{tid}>"

    vocab = {tok: tid for tid, tok in sorted(id_to_tok.items())}
    assert len(vocab) == VOCAB and set(vocab.values()) == set(range(VOCAB))

    added_tokens = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": special,
        }
        for tid, (content, special) in sorted(LOW_ADDED_IDS.items())
    ]

    tok_doc = {
        "version": base["version"],
        "truncation": base["truncation"],
        "padding": base["padding"],
        "added_tokens": added_tokens,
        "normalizer": base["normalizer"],
        "pre_tokenizer": base["pre_tokenizer"],
        "post_processor": base["post_processor"],
        "decoder": base["decoder"],
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": "<unk>",
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": True,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": [],
        },
    }
    encoded = json.dumps(tok_doc, ensure_ascii=False, separators=(",", ":"))
    (OUT / "tiny_tokenizer.json").write_text(encoded + "\n")
    return Tokenizer.from_str(encoded)


def tiny_processor_config() -> dict:
    return {
        "image_processor": {
            "do_convert_rgb": True,
            "do_normalize": False,
            "do_rescale": True,
            "do_resize": True,
            "image_mean": [0.0, 0.0, 0.0],
            "image_processor_type": "Gemma4ImageProcessor",
            "image_seq_length": 280,
            "image_std": [1.0, 1.0, 1.0],
            "max_soft_tokens": 280,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
        },
        "image_seq_length": 280,
        "processor_class": "Gemma4Processor",
        "video_processor": {
            "do_convert_rgb": True,
            "do_normalize": True,
            "do_rescale": True,
            "do_resize": True,
            "do_sample_frames": False,
            "image_mean": [0.0, 0.0, 0.0],
            "image_std": [1.0, 1.0, 1.0],
            "max_soft_tokens": 70,
            "num_frames": 32,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "resample": 3,
            "rescale_factor": 1.0 / 255.0,
            "return_metadata": False,
            "video_processor_type": "Gemma4VideoProcessor",
        },
    }


def build_tiny_config(kind: str) -> dict:
    repo, rev, fallback = REPOS[kind]
    cfg = published_json(repo, rev, "config.json", fallback)
    cfg |= {
        "pad_token_id": PAD_ID,
        "bos_token_id": BOS_ID,
        "eos_token_id": [EOS_ID, TURN_END_ID],
        "boi_token_id": BOI_ID,
        "image_token_id": IMAGE_ID,
        "eoi_token_id": EOI_ID,
        "video_token_id": VIDEO_ID,
        "boa_token_id": BOA_ID,
        "audio_token_id": AUDIO_ID,
        "eoa_token_id": EOA_ID,
        "eoa_token_index": EOA_ID,
        "audio_config": None,
        "vision_soft_tokens_per_image": 280,
    }
    text = cfg["text_config"]
    text |= {
        "pad_token_id": PAD_ID,
        "bos_token_id": BOS_ID,
        "eos_token_id": EOS_ID,
        "hidden_size": 64,
        "num_hidden_layers": LAYERS,
        "layer_types": ["sliding_attention"] * (LAYERS - 1) + ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "head_dim": 16,
        "global_head_dim": 32,
        "sliding_window": SLIDING_WINDOW,
        "attention_k_eq_v": True,
        "use_bidirectional_attention": "vision",
        "final_logit_softcapping": 30.0,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "use_double_wide_mlp": False,
        "vocab_size": VOCAB,
        "vocab_size_per_layer_input": VOCAB,
    }
    if kind == "31b":
        text |= {
            "enable_moe_block": False,
            "intermediate_size": 128,
            "num_experts": None,
            "top_k_experts": None,
            "expert_intermediate_size": None,
        }
        pos_emb_size = 10240
    else:
        text |= {
            "enable_moe_block": True,
            "intermediate_size": 64,
            "num_experts": 16,
            "top_k_experts": 8,
            "moe_intermediate_size": 16,
        }
        pos_emb_size = 2520  # 280 * 3^2 = 2520: supports 70, 140, 280 while keeping checkpoint lean.

    cfg["vision_config"] |= {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": VISION_LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "global_head_dim": 8,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": pos_emb_size,
        "default_output_length": 280,
        "standardize": True,
        "use_clipped_linears": False,
    }
    return cfg


def randomize(model: Gemma4ForConditionalGeneration, is_moe: bool) -> None:
    """Populate parameters and persistent buffers with well-conditioned BF16-exact values.

    Gemma 4 multiplies RMSNorms directly by `weight` (no `1 + w` fold), keeps `layer_scalar`,
    `vision_tower.std_bias`, `vision_tower.std_scale`, and `router.per_expert_scale` as active
    multipliers/offsets, so each is moved away from its neutral identity (0 or 1).
    """
    layer_scalars = [0.9, 1.1, 0.95, 1.05, 0.85, 1.15]

    for module in model.modules():
        for name, weight in module.named_parameters(recurse=False):
            noise = torch.randn_like(weight)
            if isinstance(module, modeling_gemma4.Gemma4RMSNorm):
                value = 1.0 + 0.15 * noise
            elif isinstance(module, modeling_gemma4.Gemma4VisionPatchEmbedder) and name == "position_embedding_table":
                value = 0.2 * noise
            elif isinstance(module, modeling_gemma4.Gemma4TextRouter):
                if name == "scale":
                    value = 1.0 + 0.25 * noise
                elif name == "per_expert_scale":
                    value = 1.0 + 0.3 * noise
                elif name == "weight":
                    value = noise / math.sqrt(weight.shape[-1])
                else:
                    value = noise * 0.5
            elif name == "proj.weight":
                value = noise
            elif isinstance(module, torch.nn.Embedding):
                value = 0.25 * noise
            elif isinstance(module, modeling_gemma4.Gemma4TextExperts):
                value = 0.75 * noise / math.sqrt(weight.shape[-1])
            elif weight.ndim == 2:
                fan_in = weight.shape[1]
                # Keep projections well-conditioned across 6 layers so bf16 and f32 stay close without saturating softcap.
                scale = 0.85 / math.sqrt(fan_in)
                value = noise * scale
            else:
                value = 0.1 * noise
            weight.data = value.to(torch.bfloat16).float()

    # Give router.proj.weight well-scaled variance so top-8 softmax probabilities stay well-separated.
    if is_moe:
        for layer in model.model.language_model.layers:
            w = layer.router.proj.weight
            w.data = (torch.randn_like(w) * 0.8).to(torch.bfloat16).float()

    for idx, layer in enumerate(model.model.language_model.layers):
        layer.layer_scalar.data = torch.tensor([layer_scalars[idx]], dtype=torch.float32).to(torch.bfloat16).float()

    vt = model.model.vision_tower
    vt.std_bias.data = (0.35 * torch.randn_like(vt.std_bias)).to(torch.bfloat16).float()
    vt.std_scale.data = (1.0 + 0.2 * torch.randn_like(vt.std_scale)).to(torch.bfloat16).float()


def official_tensors(model: Gemma4ForConditionalGeneration, kind: str) -> dict[str, torch.Tensor]:
    """Extract state_dict in BF16 matching published HF index tensor names exactly."""
    repo, rev, _ = REPOS[kind]
    idx_path = hf_hub_download(repo, "model.safetensors.index.json", revision=rev)
    published_keys = set(json.loads(Path(idx_path).read_text())["weight_map"].keys())

    def in_tiny(name: str) -> bool:
        limits = {
            r"language_model\.layers\.(\d+)": LAYERS,
            r"vision_tower\.encoder\.layers\.(\d+)": VISION_LAYERS,
        }
        return all(int(m[1]) < lim for pat, lim in limits.items() if (m := re.search(pat, name)))

    wanted = {k for k in published_keys if in_tiny(k)}
    sd = model.state_dict()
    # Tied lm_head.weight is omitted in published safetensors checkpoints (`tie_word_embeddings: true`).
    sd.pop("lm_head.weight", None)
    tensors = {
        name: (val.to(torch.bfloat16) if val.is_floating_point() else val).clone()
        for name, val in sd.items()
    }
    if wanted != set(tensors):
        raise SystemExit(f"{kind}: tensor names differ from published index: {sorted(wanted ^ set(tensors))}")
    return tensors


def save_checkpoint(out_dir: Path, tensors: dict[str, torch.Tensor], config: dict, tokenizer_path: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    save_file(dict(sorted(tensors.items())), out_dir / "model.safetensors", metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out_dir / "processor_config.json").write_text(json.dumps(tiny_processor_config(), indent=2) + "\n")
    shutil.copy2(tokenizer_path, out_dir / "tokenizer.json")


def load_eval_model(model_dir: Path, dtype: torch.dtype) -> Gemma4ForConditionalGeneration:
    model, info = Gemma4ForConditionalGeneration.from_pretrained(
        model_dir,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    # `lm_head.weight` is tied to `model.language_model.embed_tokens.weight`.
    unexpected = [k for k in info["unexpected_keys"]]
    missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"{model_dir}: dirty load: missing={missing}, unexpected={unexpected}")
    assert torch.equal(model.lm_head.weight, model.model.language_model.embed_tokens.weight)
    return model.eval()


def make_synthetic_rgb(height: int, width: int, seed: int) -> torch.Tensor:
    """Create a structured non-square synthetic RGB uint8 tensor of shape [H, W, 3]."""
    r = torch.arange(height, dtype=torch.int64)[:, None]
    c = torch.arange(width, dtype=torch.int64)[None, :]
    ch0 = (13 * c + 5 * r + 17 * seed) % 256
    ch1 = (7 * r + 19 * c + 41 * seed) % 256
    ch2 = ((r * 3 + c * 2) * (seed + 1) + 29) % 256
    return torch.stack([ch0, ch1, ch2], dim=-1).to(torch.uint8)


def encode_prompt(tok: Tokenizer, text: str) -> torch.Tensor:
    ids = tok.encode(text, add_special_tokens=False).ids
    return torch.tensor(ids, dtype=torch.int64)


def make_mm_token_type_ids(input_ids: torch.Tensor) -> torch.Tensor:
    mm = torch.zeros_like(input_ids)
    mm[input_ids == IMAGE_ID] = 1
    mm[input_ids == VIDEO_ID] = 2
    return mm


def image_prompt_str(prefix: str, counts: list[int], suffix: str) -> str:
    body = prefix
    for i, n in enumerate(counts):
        if i > 0:
            body += " and "
        body += "<|image>" + ("<|image|>" * n) + "<image|>"
    body += suffix
    return (
        "<bos><|turn>user\n"
        + body
        + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    )


def video_prompt_str(num_frames: int, tokens_per_frame: int, question: str) -> str:
    parts = [
        f"00:{i:02d} <|image>" + ("<|video|>" * tokens_per_frame) + "<image|>"
        for i in range(num_frames)
    ]
    body = " ".join(parts) + " " + question
    return (
        "<bos><|turn>user\n"
        + body
        + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    )


def greedy_decode_steps(
    model: Gemma4ForConditionalGeneration,
    prefill_kwargs: dict,
    steps: int,
    bf16_model: Gemma4ForConditionalGeneration | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run prefill + `steps` greedy one-token-at-a-time cached decode steps."""
    out0 = model(**prefill_kwargs, use_cache=True)
    prefill_logits = out0.logits[0]
    cache = out0.cache

    if bf16_model is not None:
        bf16_kwargs = {
            k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in prefill_kwargs.items()
        }
        bf16_out0 = bf16_model(**bf16_kwargs, use_cache=True)
        bf16_cache = bf16_out0.cache
    else:
        bf16_out0 = None
        bf16_cache = None

    greedy_ids = []
    decode_logits = []
    cur_logits = prefill_logits[-1]
    bf16_cur_logits = bf16_out0.logits[0, -1] if bf16_out0 is not None else None

    for step_idx in range(steps):
        top2 = cur_logits.topk(2)
        margin = float(top2.values[0] - top2.values[1])
        next_tok = int(top2.indices[0])
        if bf16_cur_logits is not None:
            bf16_tok = int(bf16_cur_logits.argmax())
            if bf16_tok != next_tok:
                raise SystemExit(
                    f"decode step {step_idx}: f32 greedy ({next_tok}) != bf16 greedy ({bf16_tok}); margin={margin:.4f}"
                )
        if next_tok in LOW_ADDED_IDS:
            raise SystemExit(f"decode step {step_idx}: control token {next_tok} emitted")
        if margin < 0.01:
            raise SystemExit(f"decode step {step_idx}: top1-top2 margin too small ({margin:.5f})")

        step_in = torch.tensor([[next_tok]], dtype=torch.int64)
        step_out = model(input_ids=step_in, cache=cache, use_cache=True)
        cache = step_out.cache
        step_logits = step_out.logits[0, -1]
        greedy_ids.append(next_tok)
        decode_logits.append(step_logits.clone())
        cur_logits = step_logits

        if bf16_model is not None:
            bf16_step = bf16_model(input_ids=step_in, cache=bf16_cache, use_cache=True)
            bf16_cache = bf16_step.cache
            bf16_cur_logits = bf16_step.logits[0, -1]

    return prefill_logits, torch.tensor(greedy_ids, dtype=torch.int64), torch.stack(decode_logits, dim=0)


@torch.no_grad()
def generate_31b_references(
    model_f32: Gemma4ForConditionalGeneration,
    model_bf16: Gemma4ForConditionalGeneration,
    tok: Tokenizer,
) -> tuple[dict[str, torch.Tensor], dict]:
    img_proc = Gemma4ImageProcessor()
    vid_proc = Gemma4VideoProcessor()
    tensors: dict[str, torch.Tensor] = {}
    meta: dict = {"cases": {}}

    # Hook helper to capture vision_tower and embed_vision outputs cleanly.
    captured: dict[str, torch.Tensor] = {}

    def cap_vision(_mod, _args, out):
        captured["vision_output"] = out.last_hidden_state.clone()

    def cap_proj(_mod, _args, out):
        captured["projected"] = out.clone()

    h1 = model_f32.model.vision_tower.register_forward_hook(cap_vision)
    h2 = model_f32.model.embed_vision.register_forward_hook(cap_proj)

    # 1. vision_non_square (160x240 at budget 70 -> 288x480 -> 60 soft tokens)
    raw_ns = make_synthetic_rgb(160, 240, seed=1)
    pil_ns = Image.fromarray(raw_ns.numpy())
    proc_ns = img_proc(images=pil_ns, max_soft_tokens=70, return_tensors="pt")
    n_ns = int(proc_ns["num_soft_tokens_per_image"][0])
    ids_ns = encode_prompt(tok, image_prompt_str("Describe ", [n_ns], " in two words."))
    mm_ns = make_mm_token_type_ids(ids_ns)

    captured.clear()
    logits_ns, greedy_ns, dec_ns = greedy_decode_steps(
        model_f32,
        {
            "input_ids": ids_ns[None],
            "pixel_values": proc_ns["pixel_values"],
            "image_position_ids": proc_ns["image_position_ids"],
            "mm_token_type_ids": mm_ns[None],
        },
        steps=4,
        bf16_model=model_bf16,
    )
    tensors |= {
        "vision_non_square.raw_rgb": raw_ns,
        "vision_non_square.pixel_values": proc_ns["pixel_values"].contiguous(),
        "vision_non_square.image_position_ids": proc_ns["image_position_ids"].contiguous(),
        "vision_non_square.input_ids": ids_ns,
        "vision_non_square.mm_token_type_ids": mm_ns,
        "vision_non_square.vision_output": captured["vision_output"].contiguous(),
        "vision_non_square.projected": captured["projected"].contiguous(),
        "vision_non_square.logits": logits_ns.contiguous(),
        "vision_non_square.greedy_ids": greedy_ns,
        "vision_non_square.decode_logits": dec_ns.contiguous(),
    }
    meta["cases"]["vision_non_square"] = {
        "input_hw": [160, 240],
        "budget": 70,
        "resized_hw": [288, 480],
        "patch_grid": [18, 30],
        "num_soft_tokens": n_ns,
        "seq_len": len(ids_ns),
        "greedy_ids": greedy_ns.tolist(),
    }

    # Sensitivity: zeroing pixel_values must shift logits significantly.
    zero_logits = model_f32(
        input_ids=ids_ns[None],
        pixel_values=torch.zeros_like(proc_ns["pixel_values"]),
        image_position_ids=proc_ns["image_position_ids"],
        mm_token_type_ids=mm_ns[None],
        use_cache=False,
    ).logits[0]
    vision_sens = float((logits_ns - zero_logits).abs().max())
    assert vision_sens > 0.05, f"vision sensitivity too small: {vision_sens}"

    # 2. vision_budget_alt (same 160x240 image at budget 140 -> 432x672 -> 126 soft tokens)
    proc_alt = img_proc(images=pil_ns, max_soft_tokens=140, return_tensors="pt")
    n_alt = int(proc_alt["num_soft_tokens_per_image"][0])
    ids_alt = encode_prompt(tok, image_prompt_str("Describe ", [n_alt], " in two words."))
    mm_alt = make_mm_token_type_ids(ids_alt)
    captured.clear()
    logits_alt = model_f32(
        input_ids=ids_alt[None],
        pixel_values=proc_alt["pixel_values"],
        image_position_ids=proc_alt["image_position_ids"],
        mm_token_type_ids=mm_alt[None],
        use_cache=False,
    ).logits[0]
    tensors |= {
        "vision_budget_alt.image_position_ids": proc_alt["image_position_ids"].contiguous(),
        "vision_budget_alt.num_soft_tokens": torch.tensor([n_alt], dtype=torch.int64),
        "vision_budget_alt.input_ids": ids_alt,
        "vision_budget_alt.mm_token_type_ids": mm_alt,
        "vision_budget_alt.projected": captured["projected"].contiguous(),
        "vision_budget_alt.logits": logits_alt.contiguous(),
    }
    meta["cases"]["vision_budget_alt"] = {
        "input_hw": [160, 240],
        "budget": 140,
        "resized_hw": [432, 672],
        "patch_grid": [27, 42],
        "num_soft_tokens": n_alt,
        "seq_len": len(ids_alt),
        "reuses_raw_rgb_from": "vision_non_square.raw_rgb",
    }

    # 3. multi_image (two distinct aspect ratios: wide 48x96 + tall 84x48 at budget 70)
    raw_mi0 = make_synthetic_rgb(48, 96, seed=2)
    raw_mi1 = make_synthetic_rgb(84, 48, seed=3)
    proc_mi = img_proc(
        images=[Image.fromarray(raw_mi0.numpy()), Image.fromarray(raw_mi1.numpy())],
        max_soft_tokens=70,
        return_tensors="pt",
    )
    counts_mi = [int(x) for x in proc_mi["num_soft_tokens_per_image"]]
    ids_mi = encode_prompt(tok, image_prompt_str("Compare ", counts_mi, "!"))
    mm_mi = make_mm_token_type_ids(ids_mi)
    captured.clear()
    logits_mi, greedy_mi, dec_mi = greedy_decode_steps(
        model_f32,
        {
            "input_ids": ids_mi[None],
            "pixel_values": proc_mi["pixel_values"],
            "image_position_ids": proc_mi["image_position_ids"],
            "mm_token_type_ids": mm_mi[None],
        },
        steps=3,
        bf16_model=model_bf16,
    )
    # Sensitivity: disabling bidirectional vision attention changes logits inside/around image spans.
    causal_only_mi = model_f32(
        input_ids=ids_mi[None],
        pixel_values=proc_mi["pixel_values"],
        image_position_ids=proc_mi["image_position_ids"],
        mm_token_type_ids=torch.zeros_like(mm_mi)[None],
        use_cache=False,
    ).logits[0]
    bidir_sens = float((logits_mi - causal_only_mi).abs().max())
    assert bidir_sens > 0.05, f"bidirectional mask sensitivity too small: {bidir_sens}"

    tensors |= {
        "multi_image.raw_rgb_0": raw_mi0,
        "multi_image.raw_rgb_1": raw_mi1,
        "multi_image.input_ids": ids_mi,
        "multi_image.mm_token_type_ids": mm_mi,
        "multi_image.projected": captured["projected"].contiguous(),
        "multi_image.logits": logits_mi.contiguous(),
        "multi_image.greedy_ids": greedy_mi,
        "multi_image.decode_logits": dec_mi.contiguous(),
    }
    meta["cases"]["multi_image"] = {
        "input_hws": [[48, 96], [84, 48]],
        "budget": 70,
        "num_soft_tokens_per_image": counts_mi,
        "seq_len": len(ids_mi),
        "bidir_vs_causal_max_diff": bidir_sens,
        "greedy_ids": greedy_mi.tolist(),
    }

    # 4. video (3-frame 48x64 synthetic video at default 70 soft tokens per frame)
    frames_vid = torch.stack([make_synthetic_rgb(48, 64, seed=10 + i) for i in range(3)], dim=0)
    proc_vid = vid_proc(
        videos=[frames_vid.permute(0, 3, 1, 2)],
        max_soft_tokens=70,
        do_sample_frames=False,
        return_tensors="pt",
    )
    n_vid_per_frame = int(proc_vid["num_soft_tokens_per_video"][0])
    ids_vid = encode_prompt(tok, video_prompt_str(3, n_vid_per_frame, "What changes?"))
    mm_vid = make_mm_token_type_ids(ids_vid)
    captured.clear()
    logits_vid, greedy_vid, dec_vid = greedy_decode_steps(
        model_f32,
        {
            "input_ids": ids_vid[None],
            "pixel_values_videos": proc_vid["pixel_values_videos"],
            "video_position_ids": proc_vid["video_position_ids"],
            "num_frames_per_video": proc_vid["num_frames_per_video"],
            "mm_token_type_ids": mm_vid[None],
        },
        steps=3,
        bf16_model=model_bf16,
    )
    tensors |= {
        "video.frames": frames_vid,
        "video.input_ids": ids_vid,
        "video.mm_token_type_ids": mm_vid,
        "video.projected": captured["projected"].contiguous(),
        "video.logits": logits_vid.contiguous(),
        "video.greedy_ids": greedy_vid,
        "video.decode_logits": dec_vid.contiguous(),
    }
    meta["cases"]["video"] = {
        "num_frames": 3,
        "frame_hw": [48, 64],
        "budget_per_frame": 70,
        "soft_tokens_per_frame": n_vid_per_frame,
        "total_soft_tokens": 3 * n_vid_per_frame,
        "seq_len": len(ids_vid),
        "greedy_ids": greedy_vid.tolist(),
    }

    h1.remove()
    h2.remove()

    # 5. long_context (1040 tokens > sliding_window=1024)
    rng = torch.Generator().manual_seed(7406)
    pool = torch.tensor([i for i in range(5, 248) if i not in (TURN_START_ID, TURN_END_ID)], dtype=torch.int64)
    long_body = pool[torch.randint(0, len(pool), (1038,), generator=rng)]
    ids_long = torch.cat([torch.tensor([BOS_ID, TURN_START_ID], dtype=torch.int64), long_body])
    assert len(ids_long) == 1040

    out_long0 = model_f32(input_ids=ids_long[None], use_cache=True)
    last_long_logits = out_long0.logits[0, -1:].clone()
    _, greedy_long, dec_long = greedy_decode_steps(
        model_f32,
        {"input_ids": ids_long[None]},
        steps=2,
        bf16_model=model_bf16,
    )
    tensors |= {
        "long_context.input_ids": ids_long,
        "long_context.last_logits": last_long_logits.contiguous(),
        "long_context.greedy_ids": greedy_long,
        "long_context.decode_logits": dec_long.contiguous(),
    }
    meta["cases"]["long_context"] = {
        "seq_len": len(ids_long),
        "sliding_window": SLIDING_WINDOW,
        "greedy_ids": greedy_long.tolist(),
    }

    # 6. batch_pair (2 distinct requests: req0 = 64x96 image+text, req1 = shorter text-only)
    raw_bp0 = make_synthetic_rgb(64, 96, seed=4)
    proc_bp0 = img_proc(images=Image.fromarray(raw_bp0.numpy()), max_soft_tokens=70, return_tensors="pt")
    n_bp0 = int(proc_bp0["num_soft_tokens_per_image"][0])
    ids_bp0 = encode_prompt(tok, image_prompt_str("Tag ", [n_bp0], "!"))
    mm_bp0 = make_mm_token_type_ids(ids_bp0)
    ids_bp1 = encode_prompt(tok, "<bos><|turn>user\nHi!<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    mm_bp1 = torch.zeros_like(ids_bp1)

    pref_bp0, greedy_bp0, dec_bp0 = greedy_decode_steps(
        model_f32,
        {
            "input_ids": ids_bp0[None],
            "pixel_values": proc_bp0["pixel_values"],
            "image_position_ids": proc_bp0["image_position_ids"],
            "mm_token_type_ids": mm_bp0[None],
        },
        steps=3,
        bf16_model=model_bf16,
    )
    pref_bp1, greedy_bp1, dec_bp1 = greedy_decode_steps(
        model_f32,
        {"input_ids": ids_bp1[None], "mm_token_type_ids": mm_bp1[None]},
        steps=3,
        bf16_model=model_bf16,
    )

    # Verify true batched execution (left-padded) matches individual req0/req1 prefill & 3 decode steps.
    t0, t1 = len(ids_bp0), len(ids_bp1)
    pad_len = t0 - t1
    assert pad_len > 0
    b_ids = torch.cat([ids_bp0[None], torch.cat([torch.full((1, pad_len), PAD_ID), ids_bp1[None]], dim=1)], dim=0)
    b_mm = torch.cat([mm_bp0[None], torch.zeros(1, t0, dtype=torch.int64)], dim=0)
    b_mask = torch.ones(2, t0, dtype=torch.int64)
    b_mask[1, :pad_len] = 0
    b_pos = (b_mask.cumsum(-1) - 1).clamp(min=0)
    b_out = model_f32(
        input_ids=b_ids,
        pixel_values=proc_bp0["pixel_values"],
        image_position_ids=proc_bp0["image_position_ids"],
        mm_token_type_ids=b_mm,
        attention_mask=b_mask,
        position_ids=b_pos,
        use_cache=True,
    )
    batch_pref_diff = max(
        float((b_out.logits[0, -1] - pref_bp0[-1]).abs().max()),
        float((b_out.logits[1, -1] - pref_bp1[-1]).abs().max()),
    )
    assert batch_pref_diff < 1e-5, f"batch prefill diff too high: {batch_pref_diff}"
    b_cache = b_out.cache
    for step_idx in range(3):
        step_tok = torch.tensor([[int(greedy_bp0[step_idx])], [int(greedy_bp1[step_idx])]], dtype=torch.int64)
        b_mask = torch.cat([b_mask, torch.ones(2, 1, dtype=torch.int64)], dim=1)
        b_pos = torch.tensor([[t0 + step_idx], [t1 + step_idx]], dtype=torch.int64)
        b_step = model_f32(input_ids=step_tok, cache=b_cache, attention_mask=b_mask, position_ids=b_pos, use_cache=True)
        b_cache = b_step.cache
        # Confirm greedy prediction of batched step matches single-request decode logits for prior step.
        if step_idx < 2:
            assert int(b_step.logits[0, -1].argmax()) == int(greedy_bp0[step_idx + 1])
            assert int(b_step.logits[1, -1].argmax()) == int(greedy_bp1[step_idx + 1])
        step_diff = max(
            float((b_step.logits[0, -1] - dec_bp0[step_idx]).abs().max()),
            float((b_step.logits[1, -1] - dec_bp1[step_idx]).abs().max()),
        )
        assert step_diff < 1e-5, f"batch decode step {step_idx} diff: {step_diff}"

    tensors |= {
        "batch_pair.req0.raw_rgb": raw_bp0,
        "batch_pair.req0.input_ids": ids_bp0,
        "batch_pair.req0.mm_token_type_ids": mm_bp0,
        "batch_pair.req0.last_logits": pref_bp0[-1:].contiguous(),
        "batch_pair.req0.greedy_ids": greedy_bp0,
        "batch_pair.req0.decode_logits": dec_bp0.contiguous(),
        "batch_pair.req1.input_ids": ids_bp1,
        "batch_pair.req1.last_logits": pref_bp1[-1:].contiguous(),
        "batch_pair.req1.greedy_ids": greedy_bp1,
        "batch_pair.req1.decode_logits": dec_bp1.contiguous(),
    }
    meta["cases"]["batch_pair"] = {
        "req0": {
            "input_hw": [64, 96],
            "budget": 70,
            "num_soft_tokens": n_bp0,
            "seq_len": t0,
            "greedy_ids": greedy_bp0.tolist(),
        },
        "req1": {
            "seq_len": t1,
            "greedy_ids": greedy_bp1.tolist(),
        },
        "batched_vs_single_max_diff": batch_pref_diff,
    }

    return tensors, meta


@torch.no_grad()
def generate_26b_moe_references(
    model_f32: Gemma4ForConditionalGeneration,
    model_bf16: Gemma4ForConditionalGeneration,
    tok: Tokenizer,
) -> tuple[dict[str, torch.Tensor], dict]:
    img_proc = Gemma4ImageProcessor()
    tensors: dict[str, torch.Tensor] = {}
    meta: dict = {"cases": {}}

    # 1. moe_image (80x120 non-square image at budget 70 -> 60 soft tokens + 4 decode steps)
    raw_mi = make_synthetic_rgb(80, 120, seed=5)
    proc_mi = img_proc(images=Image.fromarray(raw_mi.numpy()), max_soft_tokens=70, return_tensors="pt")
    n_mi = int(proc_mi["num_soft_tokens_per_image"][0])
    ids_mi = encode_prompt(tok, image_prompt_str("Inspect ", [n_mi], "."))
    mm_mi = make_mm_token_type_ids(ids_mi)

    logits_mi, greedy_mi, dec_mi = greedy_decode_steps(
        model_f32,
        {
            "input_ids": ids_mi[None],
            "pixel_values": proc_mi["pixel_values"],
            "image_position_ids": proc_mi["image_position_ids"],
            "mm_token_type_ids": mm_mi[None],
        },
        steps=4,
        bf16_model=model_bf16,
    )

    tensors |= {
        "moe_image.raw_rgb": raw_mi,
        "moe_image.input_ids": ids_mi,
        "moe_image.mm_token_type_ids": mm_mi,
        "moe_image.logits": logits_mi.contiguous(),
        "moe_image.greedy_ids": greedy_mi,
        "moe_image.decode_logits": dec_mi.contiguous(),
    }
    meta["cases"]["moe_image"] = {
        "input_hw": [80, 120],
        "budget": 70,
        "num_soft_tokens": n_mi,
        "seq_len": len(ids_mi),
        "greedy_ids": greedy_mi.tolist(),
    }

    # 2. moe_routing_batch: [2, 8] distinct tokens -> verify distinct top-k sets & exact layer-0 intermediates.
    batch_ids = torch.tensor(
        [
            [2, 55, 62, 71, 80, 91, 112, 125],
            [2, 130, 145, 160, 175, 190, 210, 235],
        ],
        dtype=torch.int64,
    )

    cap: dict[str, torch.Tensor] = {}
    layer0 = model_f32.model.language_model.layers[0]

    def hook_l0_in(_m, args, _kw, out):
        cap["layer0_input"] = args[0].detach().clone()
        cap["layer0_output"] = out.detach().clone()

    def hook_pre_ffn(_m, args, _out):
        cap["layer0_residual_before_ffn"] = args[0].detach().clone()

    def hook_router(mod, args, out):
        x = args[0]
        normed = mod.norm(x)
        scaled = normed * mod.scale * mod.scalar_root_size
        cap["layer0_router_logits"] = mod.proj(scaled).detach().clone()
        cap["layer0_router_probs"] = out[0].detach().clone()
        cap["layer0_topk_weights"] = out[1].detach().clone()
        cap["layer0_topk_indices"] = out[2].detach().clone()

    def hook_post_mlp(_m, _args, out):
        cap["layer0_mlp_branch_out"] = out.detach().clone()

    def hook_post_moe(_m, _args, out):
        cap["layer0_moe_branch_out"] = out.detach().clone()

    hooks = [
        layer0.register_forward_hook(hook_l0_in, with_kwargs=True),
        layer0.pre_feedforward_layernorm.register_forward_hook(hook_pre_ffn),
        layer0.router.register_forward_hook(hook_router),
        layer0.post_feedforward_layernorm_1.register_forward_hook(hook_post_mlp),
        layer0.post_feedforward_layernorm_2.register_forward_hook(hook_post_moe),
    ]
    out_batch = model_f32(input_ids=batch_ids, use_cache=False)
    for h in hooks:
        h.remove()

    # Check bf16 router indices on layer 0 match f32 exactly, and verify routing margin & diversity.
    bf16_l0_idx = []
    hb = model_bf16.model.language_model.layers[0].router.register_forward_hook(
        lambda _m, _a, o: bf16_l0_idx.append(o[2].detach().cpu())
    )
    _ = model_bf16(input_ids=batch_ids, use_cache=False)
    hb.remove()
    if not torch.equal(cap["layer0_topk_indices"], bf16_l0_idx[0]):
        raise SystemExit("moe_routing_batch layer 0: f32 vs bf16 topk indices differ")

    probs = cap["layer0_router_probs"]
    sorted_probs, _ = probs.sort(dim=-1, descending=True)
    min_router_margin = float((sorted_probs[:, 7] - sorted_probs[:, 8]).min())
    unique_sets = {tuple(sorted(row.tolist())) for row in cap["layer0_topk_indices"]}
    print(
        f"moe_routing_batch: {len(unique_sets)} distinct top-8 expert sets across 16 tokens; "
        f"min top8-vs-9 prob margin = {min_router_margin:.4f}"
    )
    if len(unique_sets) < 8:
        raise SystemExit(f"expected diverse top-k expert sets across tokens, got {len(unique_sets)}")
    if min_router_margin < 5e-4:
        raise SystemExit(f"router top-k margin too narrow for bf16 parity: {min_router_margin:.6f}")

    # Sensitivity: zeroing experts.down_proj on layer 0 must move layer0_output & final logits.
    saved_down = layer0.experts.down_proj.data.clone()
    layer0.experts.down_proj.data.zero_()
    no_exp_logits = model_f32(input_ids=batch_ids, use_cache=False).logits
    layer0.experts.down_proj.data.copy_(saved_down)
    moe_sens = float((out_batch.logits - no_exp_logits).abs().max())
    assert moe_sens > 0.05, f"MoE sensitivity too small: {moe_sens}"

    tensors |= {
        "moe_routing_batch.input_ids": batch_ids,
        "moe_routing_batch.layer0_input": cap["layer0_input"].contiguous(),
        "moe_routing_batch.layer0_residual_before_ffn": cap["layer0_residual_before_ffn"].contiguous(),
        "moe_routing_batch.layer0_router_logits": cap["layer0_router_logits"].contiguous(),
        "moe_routing_batch.layer0_router_probs": cap["layer0_router_probs"].contiguous(),
        "moe_routing_batch.layer0_topk_indices": cap["layer0_topk_indices"].contiguous(),
        "moe_routing_batch.layer0_topk_weights": cap["layer0_topk_weights"].contiguous(),
        "moe_routing_batch.layer0_mlp_branch_out": cap["layer0_mlp_branch_out"].contiguous(),
        "moe_routing_batch.layer0_moe_branch_out": cap["layer0_moe_branch_out"].contiguous(),
        "moe_routing_batch.layer0_output": cap["layer0_output"].contiguous(),
        "moe_routing_batch.logits": out_batch.logits.contiguous(),
    }
    meta["cases"]["moe_routing_batch"] = {
        "batch_shape": [2, 8],
        "num_experts": 16,
        "top_k_experts": 8,
        "distinct_topk_sets": len(unique_sets),
        "min_topk_prob_margin": min_router_margin,
        "moe_ablation_max_logit_diff": moe_sens,
        "topk_indices": cap["layer0_topk_indices"].tolist(),
    }

    return tensors, meta


def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    tok = build_tiny_tokenizer()
    tok_path = OUT / "tiny_tokenizer.json"

    # Build and save tiny_31b (dense)
    torch.manual_seed(740631)
    cfg_31b = build_tiny_config("31b")
    m_31b = Gemma4ForConditionalGeneration(Gemma4Config(**cfg_31b)).float()
    randomize(m_31b, is_moe=False)
    save_checkpoint(TINY_31B, official_tensors(m_31b, "31b"), cfg_31b, tok_path)

    # Build and save tiny_26b_moe (MoE)
    torch.manual_seed(740893)
    cfg_26b = build_tiny_config("26b")
    m_26b = Gemma4ForConditionalGeneration(Gemma4Config(**cfg_26b)).float()
    randomize(m_26b, is_moe=True)
    save_checkpoint(TINY_26B, official_tensors(m_26b, "26b"), cfg_26b, tok_path)

    # Reload from written files and verify clean HF load + generate f32 references & bf16 checks.
    m_31b_f32 = load_eval_model(TINY_31B, torch.float32)
    m_31b_bf16 = load_eval_model(TINY_31B, torch.bfloat16)
    ref_31b, meta_31b = generate_31b_references(m_31b_f32, m_31b_bf16, tok)
    meta_31b["checkpoint"] = "tiny_31b"
    meta_31b["reference_file"] = "tiny_31b_reference.safetensors"
    meta_31b["tokenizer_file"] = "tiny_tokenizer.json"
    meta_31b["special_tokens"] = {
        "pad_token_id": PAD_ID,
        "eos_token_ids": [EOS_ID, TURN_END_ID],
        "bos_token_id": BOS_ID,
        "boi_token_id": BOI_ID,
        "image_token_id": IMAGE_ID,
        "eoi_token_id": EOI_ID,
        "video_token_id": VIDEO_ID,
    }
    save_file(ref_31b, OUT / "tiny_31b_reference.safetensors")
    (OUT / "tiny_31b_meta.json").write_text(json.dumps(meta_31b, indent=2) + "\n")

    m_26b_f32 = load_eval_model(TINY_26B, torch.float32)
    m_26b_bf16 = load_eval_model(TINY_26B, torch.bfloat16)
    ref_26b, meta_26b = generate_26b_moe_references(m_26b_f32, m_26b_bf16, tok)
    meta_26b["checkpoint"] = "tiny_26b_moe"
    meta_26b["reference_file"] = "tiny_26b_moe_reference.safetensors"
    meta_26b["tokenizer_file"] = "tiny_tokenizer.json"
    meta_26b["special_tokens"] = meta_31b["special_tokens"]
    save_file(ref_26b, OUT / "tiny_26b_moe_reference.safetensors")
    (OUT / "moe_meta.json").write_text(json.dumps(meta_26b, indent=2) + "\n")

    print("Successfully generated Gemma 4 tiny_31b and tiny_26b_moe fixtures.")


if __name__ == "__main__":
    main()
