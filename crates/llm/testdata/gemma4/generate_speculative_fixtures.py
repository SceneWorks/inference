# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy>=2.0",
#     "safetensors>=0.5",
#     "torch>=2.5",
#     "transformers>=5.27.0.dev0",
# ]
# ///
"""Generate tiny random Gemma 4 assistant & DFlash2 speculative draft parity fixtures (SW-7411, SW-7412, SW-7413).

Writes, next to this file:

* `tiny_31b_assistant/` (`config.json`, `generation_config.json`, `model.safetensors`),
  `tiny_31b_assistant_reference.safetensors`, `tiny_31b_assistant_meta.json`:
  Tiny `Gemma4AssistantForCausalLM` paired with `tiny_31b/` (`backbone_hidden_size=64`,
  `hidden_size=32`, 4 KV-shared layers `[sliding, sliding, sliding, full]`, exact 49 published
  tensor names of `google/gemma-4-31B-it-assistant`). Includes:
  - `vision_draft`: 4 autoregressive draft steps conditioned on `tiny_31b`'s `vision_non_square`
    prefill hidden state + `shared_kv_states`.
  - `long_context_draft`: 4 autoregressive draft steps conditioned on `tiny_31b`'s `long_context`
    (1040 tokens > `sliding_window=1024`).
  - `batch_pair_draft`: 2-request batched 4-step draft matching individual single-request runs.
  - `ordered_head`: `Gemma4AssistantMaskedEmbedder` sparse centroid routing parity reference
    (`num_centroids=16`, `centroid_intermediate_top_k=4`, matching `use_ordered_embeddings=True`).

* `tiny_26b_assistant/` (`config.json`, `generation_config.json`, `model.safetensors`),
  `tiny_26b_assistant_reference.safetensors`, `tiny_26b_assistant_meta.json`:
  Tiny `Gemma4AssistantForCausalLM` paired with `tiny_26b_moe/` (exact 49 published tensor names of
  `google/gemma-4-26B-A4B-it-assistant`), with `moe_draft` (4 steps from `moe_image`) and
  `batch_draft` (2-request left-padded batch, 4 steps).

* `tiny_31b_dflash2/` (`config.json`, `model.safetensors`),
  `tiny_31b_dflash2_reference.safetensors`, `tiny_31b_dflash2_meta.json`:
  Tiny `DFlash2DraftModel` in the Speculators schema matching
  `RedHatAI/gemma-4-31B-it-speculator.dflash2` (`aux_hidden_state_layer_ids=[1, 3, 5]`,
  `block_size=8`, `mask_token_id=4`, `sliding_window_non_causal=true`, `sliding_window=64`,
  `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=8`, `selector_top_k=4`), conditioned on
  `tiny_31b`'s `vision_non_square` decoder layer outputs `[0, 2, 4]`.

Run manually with the uv environment supporting Gemma 4 (`transformers>=5.27.0.dev0`):

    /Users/michael/.cache/uv/environments-v2/dbg-bf16-0f6094840f563587/bin/python \\
        crates/llm/testdata/gemma4/generate_speculative_fixtures.py
"""

from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import (
    Gemma4AssistantConfig,
    Gemma4AssistantForCausalLM,
    Gemma4ForConditionalGeneration,
    Gemma4TextConfig,
)
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4_assistant.modeling_gemma4_assistant import (
    Gemma4AssistantMaskedEmbedder,
)

OUT = Path(__file__).resolve().parent

PINNED_REPOS = {
    "31b_assistant": (
        "google/gemma-4-31B-it-assistant",
        "627c5ec1458b9086b841a91e0512fd31fd2fbbf1",
        "google_31b_assistant_config.json",
    ),
    "26b_assistant": (
        "google/gemma-4-26B-A4B-it-assistant",
        "6e5aaaf4c42b98394530b8fda2e95cadd65c151c",
        "google_26b_assistant_config.json",
    ),
    "31b_dflash2": (
        "RedHatAI/gemma-4-31B-it-speculator.dflash2",
        "b0cd01b4918aae6b6388272950c4f9851734674b",
        "redhat_31b_dflash2_config.json",
    ),
}

VOCAB = 256
PAD_ID, EOS_ID, BOS_ID, MASK_ID = 0, 1, 2, 4
TURN_END_ID = 106
LOW_ADDED_IDS = {0, 1, 2, 3, 4, 46, 47, 48, 49, 50, 51, 52, 98, 100, 101, 105, 106, 249, 250, 251, 252, 253, 254, 255}

ASST_LAYERS = 4
ASST_HIDDEN = 32
ASST_INTERMEDIATE = 128
ASST_CENTROIDS = 16
ASST_TOP_K = 4
ASST_STEPS = 4

DFLASH2_LAYERS = 2
DFLASH2_AUX_LAYER_IDS = [1, 3, 5]  # 1-based -> decoder layer outputs [0, 2, 4]
DFLASH2_BLOCK = 8
DFLASH2_WINDOW = 64
DFLASH2_KERNEL = 2
DFLASH2_GROUP = 16
DFLASH2_RANK = 8
DFLASH2_TOP_K = 4

CLEAR_MARGIN = 0.02

EXPECTED_ASSISTANT_KEYS = {
    "model.embed_tokens.weight",
    "model.norm.weight",
    "post_projection.weight",
    "pre_projection.weight",
    *(
        f"model.layers.{i}.{suffix}"
        for i in range(ASST_LAYERS)
        for suffix in (
            "input_layernorm.weight",
            "layer_scalar",
            "mlp.down_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "post_attention_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.q_proj.weight",
        )
    ),
}

EXPECTED_DFLASH2_KEYS = {
    "fc.weight",
    "hidden_norm.weight",
    "norm.weight",
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
    *(
        f"layers.{i}.{suffix}"
        for i in range(DFLASH2_LAYERS)
        for suffix in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
        )
    ),
}


def load_pinned_config(key: str) -> dict:
    _, _, fname = PINNED_REPOS[key]
    path = OUT / fname
    if not path.is_file():
        raise FileNotFoundError(f"Missing pinned config {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_tiny_assistant_config(kind: str, target_cfg: dict) -> dict:
    """Build a tiny Gemma4AssistantConfig JSON paired with `tiny_31b` or `tiny_26b_moe`."""
    pinned = load_pinned_config(f"{kind}_assistant")
    tc = target_cfg["text_config"]
    cfg = copy.deepcopy(pinned)
    cfg |= {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "audio_token_id": target_cfg["audio_token_id"],
        "backbone_hidden_size": tc["hidden_size"],
        "boa_token_id": target_cfg["boa_token_id"],
        "boi_token_id": target_cfg["boi_token_id"],
        "centroid_intermediate_top_k": ASST_TOP_K,
        "dtype": "bfloat16",
        "eoa_token_id": target_cfg["eoa_token_id"],
        "eoi_token_id": target_cfg["eoi_token_id"],
        "image_token_id": target_cfg["image_token_id"],
        "model_type": "gemma4_assistant",
        "num_centroids": ASST_CENTROIDS,
        "tie_word_embeddings": True,
        "use_ordered_embeddings": False,
    }
    cfg["text_config"] |= {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_k_eq_v": tc["attention_k_eq_v"],
        "bos_token_id": BOS_ID,
        "dtype": "bfloat16",
        "enable_moe_block": False,
        "eos_token_id": EOS_ID,
        "final_logit_softcapping": None,
        "global_head_dim": tc["global_head_dim"],
        "head_dim": tc["head_dim"],
        "hidden_activation": tc["hidden_activation"],
        "hidden_size": ASST_HIDDEN,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": ASST_INTERMEDIATE,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "model_type": "gemma4_text",
        "moe_intermediate_size": None,
        "num_attention_heads": tc["num_attention_heads"],
        "num_experts": None,
        "num_global_key_value_heads": tc["num_global_key_value_heads"],
        "num_hidden_layers": ASST_LAYERS,
        "num_key_value_heads": tc["num_key_value_heads"],
        "num_kv_shared_layers": ASST_LAYERS,
        "pad_token_id": PAD_ID,
        "rms_norm_eps": tc["rms_norm_eps"],
        "rope_parameters": copy.deepcopy(tc["rope_parameters"]),
        "sliding_window": tc["sliding_window"],
        "tie_word_embeddings": True,
        "top_k_experts": None,
        "use_bidirectional_attention": None,
        "use_cache": True,
        "use_double_wide_mlp": False,
        "vocab_size": tc["vocab_size"],
        "vocab_size_per_layer_input": 0,
    }
    return cfg


def assistant_generation_config() -> dict:
    return {
        "bos_token_id": BOS_ID,
        "do_sample": False,
        "eos_token_id": [EOS_ID, TURN_END_ID, 50],
        "is_assistant": True,
        "num_assistant_tokens": ASST_STEPS,
        "num_assistant_tokens_schedule": "constant",
        "pad_token_id": PAD_ID,
    }


def randomize_assistant(model: Gemma4AssistantForCausalLM, seed: int) -> dict[str, torch.Tensor]:
    """Populate assistant weights with BF16-exact values and verify against HF published names."""
    gen = torch.Generator().manual_seed(seed)
    layer_scalars = [0.9, 1.1, 0.85, 1.15]

    for module in model.modules():
        for name, weight in module.named_parameters(recurse=False):
            noise = torch.randn(weight.shape, generator=gen, dtype=torch.float32)
            if isinstance(module, modeling_gemma4.Gemma4RMSNorm):
                value = 1.0 + 0.15 * noise
            elif isinstance(module, torch.nn.Embedding):
                value = 0.6 * noise
            elif weight.ndim == 2:
                scale = 0.85 / math.sqrt(weight.shape[1])
                value = noise * scale
            else:
                value = 0.1 * noise
            weight.data = value.to(torch.bfloat16).float()

    for idx, layer in enumerate(model.model.layers):
        layer.layer_scalar.data = torch.tensor([layer_scalars[idx]], dtype=torch.float32).to(torch.bfloat16).float()

    # Keep lm_head tied to model.embed_tokens and omit lm_head.weight from saved safetensors.
    model.tie_weights()
    sd = model.state_dict()
    sd.pop("lm_head.weight", None)
    tensors = {
        k: (v.to(torch.bfloat16) if v.is_floating_point() else v).clone()
        for k, v in sd.items()
    }
    if set(tensors) != EXPECTED_ASSISTANT_KEYS:
        raise SystemExit(f"Assistant tensor mismatch: {sorted(set(tensors) ^ EXPECTED_ASSISTANT_KEYS)}")
    return tensors


def save_assistant_checkpoint(out_dir: Path, cfg_dict: dict, tensors: dict[str, torch.Tensor]) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    save_file(dict(sorted(tensors.items())), out_dir / "model.safetensors", metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    (out_dir / "generation_config.json").write_text(
        json.dumps(assistant_generation_config(), indent=2) + "\n", encoding="utf-8"
    )


def load_assistant_model(model_dir: Path, dtype: torch.dtype) -> Gemma4AssistantForCausalLM:
    model, info = Gemma4AssistantForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        attn_implementation="eager",
        output_loading_info=True,
    )
    unexpected = list(info["unexpected_keys"])
    missing = [k for k in info["missing_keys"] if k != "lm_head.weight"]
    if missing or unexpected:
        raise SystemExit(f"{model_dir}: dirty load: missing={missing}, unexpected={unexpected}")
    assert torch.equal(model.lm_head.weight, model.model.embed_tokens.weight)
    return model.eval()


def build_in_memory_assistant_pair(
    cfg: Gemma4AssistantConfig,
) -> tuple[Gemma4AssistantForCausalLM, Gemma4AssistantForCausalLM]:
    """Instantiate reusable F32 and BF16 eager-attention assistant models matching `from_pretrained`."""
    cfg_eager = copy.deepcopy(cfg)
    cfg_eager._attn_implementation = "eager"
    if cfg_eager.text_config is not None:
        cfg_eager.text_config._attn_implementation = "eager"
    asst_f32 = Gemma4AssistantForCausalLM(cfg_eager).float().eval()
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        asst_bf16 = Gemma4AssistantForCausalLM(cfg_eager).eval()
    finally:
        torch.set_default_dtype(prev_dtype)
    asst_f32.set_attn_implementation("eager")
    asst_bf16.set_attn_implementation("eager")
    return asst_f32, asst_bf16


def sync_bf16_assistant(
    asst_bf16: Gemma4AssistantForCausalLM, tensors: dict[str, torch.Tensor]
) -> None:
    payload = dict(tensors) | {"lm_head.weight": tensors["model.embed_tokens.weight"]}
    missing, unexpected = asst_bf16.load_state_dict(payload, strict=False)
    if missing or unexpected:
        raise SystemExit(f"in-memory BF16 load mismatch: missing={missing}, unexpected={unexpected}")
    asst_bf16.tie_weights()
    assert torch.equal(asst_bf16.lm_head.weight, asst_bf16.model.embed_tokens.weight)


def run_assistant_draft_steps(
    target_f32: Gemma4ForConditionalGeneration,
    asst_f32: Gemma4AssistantForCausalLM,
    asst_bf16: Gemma4AssistantForCausalLM,
    anchor_tok: torch.Tensor,
    last_hidden_state: torch.Tensor,
    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]],
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    steps: int,
) -> dict[str, torch.Tensor]:
    """Run `steps` autoregressive assistant steps from prefill state and validate F32 vs BF16 parity."""
    cap: dict[str, list[torch.Tensor]] = {"pre_proj": []}

    def hook_pre(_m, _args, out):
        cap["pre_proj"].append(out.detach().clone())

    h = asst_f32.pre_projection.register_forward_hook(hook_pre)

    # F32 trajectory
    cur_tok = anchor_tok.clone()
    cur_hidden = last_hidden_state.clone()
    inputs_embeds_list = []
    post_proj_list = []
    logits_list = []
    draft_ids_list = []

    # BF16 trajectory (uses the exact same step inputs to check BF16 kernel rounding stability,
    # and also runs full BF16 autoregressive loop to verify identical drafted tokens).
    bf16_tok = anchor_tok.clone()
    bf16_hidden = last_hidden_state.to(torch.bfloat16)
    bf16_kv = {k: (v[0].to(torch.bfloat16), v[1].to(torch.bfloat16)) for k, v in shared_kv_states.items()}

    min_margin = float("inf")
    for s in range(steps):
        emb = target_f32.get_input_embeddings()(cur_tok)
        ie = torch.cat([emb, cur_hidden], dim=-1)
        out = asst_f32(
            inputs_embeds=ie,
            position_ids=position_ids,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            use_cache=False,
        )
        step_logits = out.logits[:, -1, :]
        top2 = step_logits.topk(2, dim=-1).values
        margin = float((top2[:, 0] - top2[:, 1]).min())
        min_margin = min(min_margin, margin)
        next_tok = step_logits.argmax(dim=-1, keepdim=True)

        # BF16 parity check
        bf16_emb = target_f32.get_input_embeddings()(bf16_tok).to(torch.bfloat16)
        bf16_ie = torch.cat([bf16_emb, bf16_hidden], dim=-1)
        bf16_out = asst_bf16(
            inputs_embeds=bf16_ie,
            position_ids=position_ids,
            attention_mask=attention_mask,
            shared_kv_states=bf16_kv,
            use_cache=False,
        )
        bf16_tok = bf16_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        bf16_hidden = bf16_out.last_hidden_state
        if not torch.equal(next_tok, bf16_tok):
            h.remove()
            raise ValueError(f"step {s}: f32 {next_tok.tolist()} != bf16 {bf16_tok.tolist()} (margin={margin:.4f})")

        inputs_embeds_list.append(ie.squeeze(1).clone())
        post_proj_list.append(out.last_hidden_state.squeeze(1).clone())
        logits_list.append(step_logits.clone())
        draft_ids_list.append(next_tok.squeeze(1).clone())

        cur_tok = next_tok
        cur_hidden = out.last_hidden_state

    h.remove()
    return {
        "inputs_embeds": torch.stack(inputs_embeds_list, dim=1),  # [B, steps, 2*backbone]
        "pre_projected": torch.stack([t.squeeze(1) for t in cap["pre_proj"]], dim=1),  # [B, steps, hidden]
        "post_projected": torch.stack(post_proj_list, dim=1),  # [B, steps, backbone]
        "logits": torch.stack(logits_list, dim=1),  # [B, steps, vocab]
        "draft_ids": torch.stack(draft_ids_list, dim=1),  # [B, steps]
        "min_margin": min_margin,
    }


def check_assistant_quality(traj: dict, allow_control: bool = False) -> None:
    if traj["min_margin"] < CLEAR_MARGIN:
        raise ValueError(f"margin too small: {traj['min_margin']:.4f}")
    ids = traj["draft_ids"][0].tolist()
    if not allow_control and any(t in LOW_ADDED_IDS for t in ids):
        raise ValueError(f"control token emitted: {ids}")
    if len(set(ids)) < 3:
        raise ValueError(f"draft ids not diverse enough: {ids}")


def generate_31b_assistant_fixture() -> tuple[dict, float]:
    target_dir = OUT / "tiny_31b"
    target_cfg = json.loads((target_dir / "config.json").read_text())
    target_ref = load_file(OUT / "tiny_31b_reference.safetensors")
    target = Gemma4ForConditionalGeneration.from_pretrained(
        target_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    asst_cfg_dict = build_tiny_assistant_config("31b", target_cfg)
    asst_cfg = Gemma4AssistantConfig(**asst_cfg_dict)
    asst_cfg.validate_architecture()

    # Prefill vision_non_square once on tiny_31b to get hidden state and shared KV states.
    vis_in = {
        "input_ids": target_ref["vision_non_square.input_ids"].long()[None],
        "pixel_values": target_ref["vision_non_square.pixel_values"],
        "image_position_ids": target_ref["vision_non_square.image_position_ids"].long(),
        "mm_token_type_ids": target_ref["vision_non_square.mm_token_type_ids"].long()[None],
    }
    t_vis = target(**vis_in, output_hidden_states=True, return_shared_kv_states=True, use_cache=True)
    vis_anchor = t_vis.logits[:, -1:].argmax(dim=-1)
    vis_hidden = t_vis.hidden_states[-1][:, -1:]
    vis_pos = torch.tensor([[vis_in["input_ids"].shape[1]]], dtype=torch.long)

    # Long context prefill (1040 > sliding_window=1024).
    long_ids = target_ref["long_context.input_ids"].long()[None]
    t_long = target(input_ids=long_ids, output_hidden_states=True, return_shared_kv_states=True, use_cache=True)
    long_anchor = t_long.logits[:, -1:].argmax(dim=-1)
    long_hidden = t_long.hidden_states[-1][:, -1:]
    long_pos = torch.tensor([[long_ids.shape[1]]], dtype=torch.long)

    # Batch pair prefill (req0 multimodal 93 toks, req1 text-only 29 toks) before seed search.
    ids_bp0 = target_ref["batch_pair.req0.input_ids"].long()
    mm_bp0 = target_ref["batch_pair.req0.mm_token_type_ids"].long()
    ids_bp1 = target_ref["batch_pair.req1.input_ids"].long()
    t0, t1 = len(ids_bp0), len(ids_bp1)
    pad_len = t0 - t1
    raw_bp0 = target_ref["batch_pair.req0.raw_rgb"]
    from PIL import Image
    from transformers import Gemma4ImageProcessor

    proc_bp0 = Gemma4ImageProcessor()(images=Image.fromarray(raw_bp0.numpy()), max_soft_tokens=70, return_tensors="pt")
    t_bp0 = target(
        input_ids=ids_bp0[None],
        pixel_values=proc_bp0["pixel_values"],
        image_position_ids=proc_bp0["image_position_ids"],
        mm_token_type_ids=mm_bp0[None],
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=True,
    )
    t_bp1 = target(
        input_ids=ids_bp1[None],
        mm_token_type_ids=torch.zeros_like(ids_bp1)[None],
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=True,
    )
    b_ids = torch.stack([ids_bp0, torch.cat([torch.full((pad_len,), PAD_ID, dtype=torch.long), ids_bp1])], dim=0)
    b_mm = torch.stack([mm_bp0, torch.zeros(t0, dtype=torch.long)], dim=0)
    b_mask = torch.ones(2, t0, dtype=torch.long)
    b_mask[1, :pad_len] = 0
    b_pos = (b_mask.cumsum(-1) - 1).clamp(min=0)
    t_batch = target(
        input_ids=b_ids,
        pixel_values=proc_bp0["pixel_values"],
        image_position_ids=proc_bp0["image_position_ids"],
        mm_token_type_ids=b_mm,
        attention_mask=b_mask,
        position_ids=b_pos,
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=True,
    )
    long_mask = torch.ones(1, long_ids.shape[1] + 1, dtype=torch.long)
    bp0_anchor = t_bp0.logits[:, -1:].argmax(dim=-1)
    bp0_hidden = t_bp0.hidden_states[-1][:, -1:]
    bp0_pos = torch.tensor([[t0]], dtype=torch.long)
    bp1_anchor = t_bp1.logits[:, -1:].argmax(dim=-1)
    bp1_hidden = t_bp1.hidden_states[-1][:, -1:]
    bp1_pos = torch.tensor([[t1]], dtype=torch.long)
    b_asst_mask = torch.cat([b_mask, torch.ones(2, 1, dtype=torch.long)], dim=1)
    b_asst_pos = torch.tensor([[t0], [t1]], dtype=torch.long)
    b_anchor = t_batch.logits[:, -1:].argmax(dim=-1)
    b_hidden = t_batch.hidden_states[-1][:, -1:]

    def eval_all(a32: Gemma4AssistantForCausalLM, abf16: Gemma4AssistantForCausalLM):
        vis_t = run_assistant_draft_steps(
            target, a32, abf16, vis_anchor, vis_hidden, t_vis.shared_kv_states, vis_pos, None, ASST_STEPS
        )
        check_assistant_quality(vis_t)
        long_t = run_assistant_draft_steps(
            target, a32, abf16, long_anchor, long_hidden, t_long.shared_kv_states, long_pos, long_mask, ASST_STEPS
        )
        check_assistant_quality(long_t)
        bp0_t = run_assistant_draft_steps(
            target, a32, abf16, bp0_anchor, bp0_hidden, t_bp0.shared_kv_states, bp0_pos, None, ASST_STEPS
        )
        check_assistant_quality(bp0_t)
        bp1_t = run_assistant_draft_steps(
            target, a32, abf16, bp1_anchor, bp1_hidden, t_bp1.shared_kv_states, bp1_pos, None, ASST_STEPS
        )
        check_assistant_quality(bp1_t)
        batch_t = run_assistant_draft_steps(
            target, a32, abf16, b_anchor, b_hidden, t_batch.shared_kv_states, b_asst_pos, b_asst_mask, ASST_STEPS
        )
        if batch_t["min_margin"] < CLEAR_MARGIN:
            raise ValueError(f"batch margin too small: {batch_t['min_margin']:.4f}")
        return vis_t, long_t, bp0_t, bp1_t, batch_t

    # Pick a seed with clear margins, BF16/F32 argmax agreement, and diverse tokens across all cases.
    probe_f32, probe_bf16 = build_in_memory_assistant_pair(asst_cfg)
    seed = 741100
    while True:
        tensors = randomize_assistant(probe_f32, seed)
        sync_bf16_assistant(probe_bf16, tensors)
        try:
            eval_all(probe_f32, probe_bf16)
            break
        except ValueError:
            seed += 1

    out_dir = OUT / "tiny_31b_assistant"
    save_assistant_checkpoint(out_dir, asst_cfg_dict, tensors)
    asst_f32 = load_assistant_model(out_dir, torch.float32)
    asst_bf16 = load_assistant_model(out_dir, torch.bfloat16)
    vis_traj, long_traj, bp0_traj, bp1_traj, batch_traj = eval_all(asst_f32, asst_bf16)

    # Sensitivity checks on vision_draft: zeroing shared_kv or hidden must shift logits substantially.
    zero_kv = {k: (torch.zeros_like(v[0]), torch.zeros_like(v[1])) for k, v in t_vis.shared_kv_states.items()}
    sens_kv_logits = asst_f32(
        inputs_embeds=vis_traj["inputs_embeds"][:, :1],
        position_ids=vis_pos,
        attention_mask=None,
        shared_kv_states=zero_kv,
        use_cache=False,
    ).logits[:, -1]
    kv_sens = float((vis_traj["logits"][0, 0] - sens_kv_logits[0]).abs().max())
    assert kv_sens > 0.05, f"shared_kv sensitivity too small: {kv_sens}"

    # Verify target.generate(..., assistant_model=...) == plain greedy on text prompt.
    txt_ids = target_ref["batch_pair.req1.input_ids"].long()[None]
    gen_assisted = target.generate(txt_ids, assistant_model=asst_f32, max_new_tokens=8, do_sample=False)
    gen_plain = target.generate(txt_ids, max_new_tokens=8, do_sample=False)
    assert torch.equal(gen_assisted, gen_plain), f"generate mismatch: {gen_assisted} vs {gen_plain}"

    batch_step0_diff = max(
        float((batch_traj["logits"][0, 0] - bp0_traj["logits"][0, 0]).abs().max()),
        float((batch_traj["logits"][1, 0] - bp1_traj["logits"][0, 0]).abs().max()),
    )
    assert batch_step0_diff < 1e-5, f"31B assistant step0 batch vs single diff too high: {batch_step0_diff}"
    batch_max_diff = max(
        float((batch_traj["logits"][0] - bp0_traj["logits"][0]).abs().max()),
        float((batch_traj["logits"][1] - bp1_traj["logits"][0]).abs().max()),
    )
    assert batch_max_diff < 1e-4, f"31B assistant batch vs single diff too high: {batch_max_diff}"
    assert torch.equal(batch_traj["draft_ids"][0], bp0_traj["draft_ids"][0])
    assert torch.equal(batch_traj["draft_ids"][1], bp1_traj["draft_ids"][0])

    # Standalone Gemma4AssistantMaskedEmbedder reference (ordered_head, num_centroids=16, top_k=4).
    ord_cfg = Gemma4AssistantConfig(**(asst_cfg_dict | {"use_ordered_embeddings": True}))
    masked_embedder = Gemma4AssistantMaskedEmbedder(ord_cfg).float().eval()
    masked_embedder_bf16 = Gemma4AssistantMaskedEmbedder(ord_cfg).bfloat16().eval()
    # Grab pre-post_projection normalized hidden state of step 0 from vision_draft
    ord_hidden_cap = []
    hm = asst_f32.model.norm.register_forward_hook(lambda _m, _a, o: ord_hidden_cap.append(o.detach().clone()))
    _ = asst_f32(
        inputs_embeds=vis_traj["inputs_embeds"][:, :1],
        position_ids=vis_pos,
        attention_mask=None,
        shared_kv_states=t_vis.shared_kv_states,
        use_cache=False,
    )
    hm.remove()
    ord_hidden = ord_hidden_cap[0]  # [1, 1, 32]
    ord_seed = seed + 1000
    while True:
        ord_gen = torch.Generator().manual_seed(ord_seed)
        c_w = (torch.randn((ASST_CENTROIDS, ASST_HIDDEN), generator=ord_gen) * 0.4).to(torch.bfloat16)
        perm = torch.randperm(VOCAB, generator=ord_gen, dtype=torch.int64)
        masked_embedder.centroids.weight.data = c_w.float()
        masked_embedder.token_ordering.copy_(perm)
        masked_embedder_bf16.centroids.weight.data = c_w
        masked_embedder_bf16.token_ordering.copy_(perm)

        ord_centroid_logits = masked_embedder.centroids(ord_hidden)
        c_sorted = ord_centroid_logits.topk(ASST_TOP_K + 1, dim=-1).values
        c_gap = float(c_sorted[0, 0, ASST_TOP_K - 1] - c_sorted[0, 0, ASST_TOP_K])
        ord_topk = ord_centroid_logits.topk(ASST_TOP_K, dim=-1).indices
        ord_logits = masked_embedder(ord_hidden, asst_f32.lm_head.weight)
        l_top2 = ord_logits.topk(2, dim=-1).values
        l_gap = float(l_top2[0, 0, 0] - l_top2[0, 0, 1])

        bf16_c = masked_embedder_bf16.centroids(ord_hidden.to(torch.bfloat16))
        bf16_topk = bf16_c.topk(ASST_TOP_K, dim=-1).indices
        bf16_logits = masked_embedder_bf16(ord_hidden.to(torch.bfloat16), asst_bf16.lm_head.weight)
        if (
            c_gap >= CLEAR_MARGIN
            and l_gap >= CLEAR_MARGIN
            and torch.equal(ord_topk, bf16_topk)
            and int(ord_logits.argmax()) == int(bf16_logits.argmax())
        ):
            break
        ord_seed += 1
    ord_clusters = perm.view(ASST_CENTROIDS, VOCAB // ASST_CENTROIDS)
    ord_selected = ord_clusters[ord_topk].reshape(1, -1)

    ref_tensors = {
        "vision_draft.anchor_token_id": vis_anchor[0].contiguous(),
        "vision_draft.last_hidden_state": vis_hidden[0].contiguous(),
        "vision_draft.shared_kv.sliding_k": t_vis.shared_kv_states["sliding_attention"][0][0].contiguous(),
        "vision_draft.shared_kv.sliding_v": t_vis.shared_kv_states["sliding_attention"][1][0].contiguous(),
        "vision_draft.shared_kv.full_k": t_vis.shared_kv_states["full_attention"][0][0].contiguous(),
        "vision_draft.shared_kv.full_v": t_vis.shared_kv_states["full_attention"][1][0].contiguous(),
        "vision_draft.step_inputs_embeds": vis_traj["inputs_embeds"][0].contiguous(),
        "vision_draft.step_pre_projected": vis_traj["pre_projected"][0].contiguous(),
        "vision_draft.step_post_projected": vis_traj["post_projected"][0].contiguous(),
        "vision_draft.step_logits": vis_traj["logits"][0].contiguous(),
        "vision_draft.draft_ids": vis_traj["draft_ids"][0].contiguous(),
        "vision_draft.verified_text_greedy_ids": gen_assisted[0].contiguous(),
        "long_context_draft.anchor_token_id": long_anchor[0].contiguous(),
        "long_context_draft.last_hidden_state": long_hidden[0].contiguous(),
        "long_context_draft.step_post_projected": long_traj["post_projected"][0].contiguous(),
        "long_context_draft.step_logits": long_traj["logits"][0].contiguous(),
        "long_context_draft.draft_ids": long_traj["draft_ids"][0].contiguous(),
        "batch_pair_draft.anchor_token_ids": torch.cat(
            [bp0_traj["draft_ids"].new_tensor([int(t_bp0.logits[0, -1].argmax())]), bp1_traj["draft_ids"].new_tensor([int(t_bp1.logits[0, -1].argmax())])]
        ).contiguous(),
        "batch_pair_draft.req0.last_hidden_state": t_bp0.hidden_states[-1][0, -1:].contiguous(),
        "batch_pair_draft.req0.step_logits": bp0_traj["logits"][0].contiguous(),
        "batch_pair_draft.req0.draft_ids": bp0_traj["draft_ids"][0].contiguous(),
        "batch_pair_draft.req1.last_hidden_state": t_bp1.hidden_states[-1][0, -1:].contiguous(),
        "batch_pair_draft.req1.step_logits": bp1_traj["logits"][0].contiguous(),
        "batch_pair_draft.req1.draft_ids": bp1_traj["draft_ids"][0].contiguous(),
        "batch_pair_draft.batched_step_logits": batch_traj["logits"].contiguous(),
        "batch_pair_draft.batched_draft_ids": batch_traj["draft_ids"].contiguous(),
        "ordered_head.hidden": ord_hidden[0].contiguous(),
        "ordered_head.centroids_weight": masked_embedder.centroids.weight.detach().contiguous(),
        "ordered_head.token_ordering": perm.contiguous(),
        "ordered_head.centroid_logits": ord_centroid_logits[0].contiguous(),
        "ordered_head.topk_centroids": ord_topk[0].contiguous(),
        "ordered_head.selected_canonical": ord_selected.contiguous(),
        "ordered_head.logits": ord_logits[0].contiguous(),
    }
    save_file(ref_tensors, OUT / "tiny_31b_assistant_reference.safetensors")

    meta = {
        "pinned_source": {"repo": PINNED_REPOS["31b_assistant"][0], "revision": PINNED_REPOS["31b_assistant"][1]},
        "target_checkpoint": "tiny_31b",
        "assistant_checkpoint": "tiny_31b_assistant",
        "reference_file": "tiny_31b_assistant_reference.safetensors",
        "seed": seed,
        "shared_kv_target_layers": {"sliding_attention": 4, "full_attention": 5},
        "cases": {
            "vision_draft": {
                "target_case": "vision_non_square",
                "seq_len": int(vis_in["input_ids"].shape[1]),
                "anchor_token_id": int(vis_anchor.item()),
                "draft_ids": vis_traj["draft_ids"][0].tolist(),
                "min_top2_margin": vis_traj["min_margin"],
                "shared_kv_ablation_max_diff": kv_sens,
                "verified_text_seq": gen_assisted[0].tolist(),
            },
            "long_context_draft": {
                "target_case": "long_context",
                "seq_len": int(long_ids.shape[1]),
                "sliding_window": target_cfg["text_config"]["sliding_window"],
                "anchor_token_id": int(long_anchor.item()),
                "draft_ids": long_traj["draft_ids"][0].tolist(),
                "min_top2_margin": long_traj["min_margin"],
            },
            "batch_pair_draft": {
                "target_case": "batch_pair",
                "req0_seq_len": t0,
                "req1_seq_len": t1,
                "req0_draft_ids": bp0_traj["draft_ids"][0].tolist(),
                "req1_draft_ids": bp1_traj["draft_ids"][0].tolist(),
                "batched_vs_single_max_diff": batch_max_diff,
            },
            "ordered_head": {
                "num_centroids": ASST_CENTROIDS,
                "centroid_intermediate_top_k": ASST_TOP_K,
                "vocab_size_per_centroid": VOCAB // ASST_CENTROIDS,
                "active_vocab_count": ASST_TOP_K * (VOCAB // ASST_CENTROIDS),
                "topk_centroids": ord_topk[0].tolist(),
                "top_token_id": int(ord_logits[0, 0].argmax()),
            },
        },
    }
    (OUT / "tiny_31b_assistant_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta, batch_max_diff


def generate_26b_assistant_fixture() -> tuple[dict, float]:
    target_dir = OUT / "tiny_26b_moe"
    target_cfg = json.loads((target_dir / "config.json").read_text())
    target_ref = load_file(OUT / "tiny_26b_moe_reference.safetensors")
    target = Gemma4ForConditionalGeneration.from_pretrained(
        target_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    asst_cfg_dict = build_tiny_assistant_config("26b", target_cfg)
    asst_cfg = Gemma4AssistantConfig(**asst_cfg_dict)
    asst_cfg.validate_architecture()

    from PIL import Image
    from transformers import Gemma4ImageProcessor

    raw_mi = target_ref["moe_image.raw_rgb"]
    proc_mi = Gemma4ImageProcessor()(images=Image.fromarray(raw_mi.numpy()), max_soft_tokens=70, return_tensors="pt")
    ids_mi = target_ref["moe_image.input_ids"].long()[None]
    mm_mi = target_ref["moe_image.mm_token_type_ids"].long()[None]
    t_moe = target(
        input_ids=ids_mi,
        pixel_values=proc_mi["pixel_values"],
        image_position_ids=proc_mi["image_position_ids"],
        mm_token_type_ids=mm_mi,
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=True,
    )
    moe_anchor = t_moe.logits[:, -1:].argmax(dim=-1)
    moe_hidden = t_moe.hidden_states[-1][:, -1:]
    moe_pos = torch.tensor([[ids_mi.shape[1]]], dtype=torch.long)

    # 2-request text batch (left-padded: len 8 vs len 5) from moe_routing_batch
    req0_ids = target_ref["moe_routing_batch.input_ids"].long()[0]  # [8]
    req1_ids = target_ref["moe_routing_batch.input_ids"].long()[1, 3:]  # [5]
    t0, t1 = len(req0_ids), len(req1_ids)
    pad_len = t0 - t1
    b_ids = torch.stack([req0_ids, torch.cat([torch.full((pad_len,), PAD_ID, dtype=torch.long), req1_ids])], dim=0)
    b_mask = torch.ones(2, t0, dtype=torch.long)
    b_mask[1, :pad_len] = 0
    b_pos = (b_mask.cumsum(-1) - 1).clamp(min=0)
    t_r0 = target(input_ids=req0_ids[None], output_hidden_states=True, return_shared_kv_states=True, use_cache=True)
    t_r1 = target(input_ids=req1_ids[None], output_hidden_states=True, return_shared_kv_states=True, use_cache=True)
    t_rb = target(
        input_ids=b_ids,
        attention_mask=b_mask,
        position_ids=b_pos,
        output_hidden_states=True,
        return_shared_kv_states=True,
        use_cache=True,
    )

    r0_anchor = t_r0.logits[:, -1:].argmax(dim=-1)
    r0_hidden = t_r0.hidden_states[-1][:, -1:]
    r0_pos = torch.tensor([[t0]], dtype=torch.long)
    r1_anchor = t_r1.logits[:, -1:].argmax(dim=-1)
    r1_hidden = t_r1.hidden_states[-1][:, -1:]
    r1_pos = torch.tensor([[t1]], dtype=torch.long)
    b_asst_mask = torch.cat([b_mask, torch.ones(2, 1, dtype=torch.long)], dim=1)
    b_asst_pos = torch.tensor([[t0], [t1]], dtype=torch.long)
    rb_anchor = t_rb.logits[:, -1:].argmax(dim=-1)
    rb_hidden = t_rb.hidden_states[-1][:, -1:]

    def eval_all(a32: Gemma4AssistantForCausalLM, abf16: Gemma4AssistantForCausalLM):
        moe_t = run_assistant_draft_steps(
            target, a32, abf16, moe_anchor, moe_hidden, t_moe.shared_kv_states, moe_pos, None, ASST_STEPS
        )
        check_assistant_quality(moe_t)
        r0_t = run_assistant_draft_steps(
            target, a32, abf16, r0_anchor, r0_hidden, t_r0.shared_kv_states, r0_pos, None, ASST_STEPS
        )
        check_assistant_quality(r0_t)
        r1_t = run_assistant_draft_steps(
            target, a32, abf16, r1_anchor, r1_hidden, t_r1.shared_kv_states, r1_pos, None, ASST_STEPS
        )
        check_assistant_quality(r1_t)
        rb_t = run_assistant_draft_steps(
            target, a32, abf16, rb_anchor, rb_hidden, t_rb.shared_kv_states, b_asst_pos, b_asst_mask, ASST_STEPS
        )
        if rb_t["min_margin"] < CLEAR_MARGIN:
            raise ValueError(f"26B batch margin too small: {rb_t['min_margin']:.4f}")
        return moe_t, r0_t, r1_t, rb_t

    probe_f32, probe_bf16 = build_in_memory_assistant_pair(asst_cfg)
    seed = 741200
    while True:
        tensors = randomize_assistant(probe_f32, seed)
        sync_bf16_assistant(probe_bf16, tensors)
        try:
            eval_all(probe_f32, probe_bf16)
            break
        except ValueError:
            seed += 1

    out_dir = OUT / "tiny_26b_assistant"
    save_assistant_checkpoint(out_dir, asst_cfg_dict, tensors)
    asst_f32 = load_assistant_model(out_dir, torch.float32)
    asst_bf16 = load_assistant_model(out_dir, torch.bfloat16)
    moe_traj, r0_traj, r1_traj, rb_traj = eval_all(asst_f32, asst_bf16)
    batch_step0_diff = max(
        float((rb_traj["logits"][0, 0] - r0_traj["logits"][0, 0]).abs().max()),
        float((rb_traj["logits"][1, 0] - r1_traj["logits"][0, 0]).abs().max()),
    )
    assert batch_step0_diff < 5e-5, f"26B assistant step0 batch vs single diff too high: {batch_step0_diff}"
    batch_max_diff = max(
        float((rb_traj["logits"][0] - r0_traj["logits"][0]).abs().max()),
        float((rb_traj["logits"][1] - r1_traj["logits"][0]).abs().max()),
    )
    assert batch_max_diff < 1e-4, f"26B assistant batch vs single diff too high: {batch_max_diff}"
    assert torch.equal(rb_traj["draft_ids"][0], r0_traj["draft_ids"][0])
    assert torch.equal(rb_traj["draft_ids"][1], r1_traj["draft_ids"][0])

    # Verify target.generate(..., assistant_model=...) == plain greedy on text prompt.
    gen_assisted = target.generate(req0_ids[None], assistant_model=asst_f32, max_new_tokens=8, do_sample=False)
    gen_plain = target.generate(req0_ids[None], max_new_tokens=8, do_sample=False)
    assert torch.equal(gen_assisted, gen_plain), f"26B generate mismatch: {gen_assisted} vs {gen_plain}"

    ref_tensors = {
        "moe_draft.anchor_token_id": moe_anchor[0].contiguous(),
        "moe_draft.last_hidden_state": moe_hidden[0].contiguous(),
        "moe_draft.shared_kv.sliding_k": t_moe.shared_kv_states["sliding_attention"][0][0].contiguous(),
        "moe_draft.shared_kv.sliding_v": t_moe.shared_kv_states["sliding_attention"][1][0].contiguous(),
        "moe_draft.shared_kv.full_k": t_moe.shared_kv_states["full_attention"][0][0].contiguous(),
        "moe_draft.shared_kv.full_v": t_moe.shared_kv_states["full_attention"][1][0].contiguous(),
        "moe_draft.step_inputs_embeds": moe_traj["inputs_embeds"][0].contiguous(),
        "moe_draft.step_pre_projected": moe_traj["pre_projected"][0].contiguous(),
        "moe_draft.step_post_projected": moe_traj["post_projected"][0].contiguous(),
        "moe_draft.step_logits": moe_traj["logits"][0].contiguous(),
        "moe_draft.draft_ids": moe_traj["draft_ids"][0].contiguous(),
        "moe_draft.verified_text_greedy_ids": gen_assisted[0].contiguous(),
        "batch_draft.req0.input_ids": req0_ids.contiguous(),
        "batch_draft.req1.input_ids": req1_ids.contiguous(),
        "batch_draft.anchor_token_ids": torch.tensor(
            [int(t_r0.logits[0, -1].argmax()), int(t_r1.logits[0, -1].argmax())], dtype=torch.int64
        ),
        "batch_draft.req0.last_hidden_state": t_r0.hidden_states[-1][0, -1:].contiguous(),
        "batch_draft.req0.step_logits": r0_traj["logits"][0].contiguous(),
        "batch_draft.req0.draft_ids": r0_traj["draft_ids"][0].contiguous(),
        "batch_draft.req1.last_hidden_state": t_r1.hidden_states[-1][0, -1:].contiguous(),
        "batch_draft.req1.step_logits": r1_traj["logits"][0].contiguous(),
        "batch_draft.req1.draft_ids": r1_traj["draft_ids"][0].contiguous(),
        "batch_draft.batched_step_logits": rb_traj["logits"].contiguous(),
        "batch_draft.batched_draft_ids": rb_traj["draft_ids"].contiguous(),
    }
    save_file(ref_tensors, OUT / "tiny_26b_assistant_reference.safetensors")

    meta = {
        "pinned_source": {"repo": PINNED_REPOS["26b_assistant"][0], "revision": PINNED_REPOS["26b_assistant"][1]},
        "target_checkpoint": "tiny_26b_moe",
        "assistant_checkpoint": "tiny_26b_assistant",
        "reference_file": "tiny_26b_assistant_reference.safetensors",
        "seed": seed,
        "shared_kv_target_layers": {"sliding_attention": 4, "full_attention": 5},
        "cases": {
            "moe_draft": {
                "target_case": "moe_image",
                "seq_len": int(ids_mi.shape[1]),
                "anchor_token_id": int(moe_anchor.item()),
                "draft_ids": moe_traj["draft_ids"][0].tolist(),
                "min_top2_margin": moe_traj["min_margin"],
                "verified_text_seq": gen_assisted[0].tolist(),
            },
            "batch_draft": {
                "req0_seq_len": t0,
                "req1_seq_len": t1,
                "req0_draft_ids": r0_traj["draft_ids"][0].tolist(),
                "req1_draft_ids": r1_traj["draft_ids"][0].tolist(),
                "batched_vs_single_max_diff": batch_max_diff,
            },
        },
    }
    (OUT / "tiny_26b_assistant_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta, batch_max_diff


def build_tiny_dflash2_config() -> dict:
    pinned = load_pinned_config("31b_dflash2")
    cfg = copy.deepcopy(pinned)
    cfg |= {
        "architectures": ["DFlash2DraftModel"],
        "aux_hidden_state_layer_ids": list(DFLASH2_AUX_LAYER_IDS),
        "block_size": DFLASH2_BLOCK,
        "conv_group_size": DFLASH2_GROUP,
        "conv_kernel_size": DFLASH2_KERNEL,
        "draft_vocab_size": VOCAB,
        "dtype": "bfloat16",
        "mask_token_id": MASK_ID,
        "sample_from_anchor": False,
        "selector_rank": DFLASH2_RANK,
        "selector_top_k": DFLASH2_TOP_K,
        "sliding_window_non_causal": True,
        "speculators_config": {
            "algorithm": "dflash2",
            "default_proposal_method": "greedy",
            "proposal_methods": [
                {
                    "accept_tolerance": 0.0,
                    "proposal_type": "greedy",
                    "speculative_tokens": DFLASH2_BLOCK - 1,
                    "verifier_accept_k": 1,
                }
            ],
            "verifier": {
                "architectures": ["Gemma4ForConditionalGeneration"],
                "name_or_path": "tiny_31b",
            },
        },
        "speculators_model_type": "dflash2",
        "target_hidden_size": None,
        "tie_word_embeddings": False,
    }
    cfg["transformer_layer_config"] |= {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "head_dim": 32,
        "hidden_act": "silu",
        "hidden_size": 64,
        "intermediate_size": 128,
        "layer_types": ["sliding_attention"] * DFLASH2_LAYERS,
        "max_position_embeddings": 262144,
        # Intentionally retain RedHatAI's 28 != num_hidden_layers to catch max_window_layers assumptions.
        "max_window_layers": 28,
        "model_type": "qwen3",
        "num_attention_heads": 4,
        "num_hidden_layers": DFLASH2_LAYERS,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": DFLASH2_WINDOW,
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": VOCAB,
    }
    return cfg


def dflash2_weights(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    hidden = 64
    head_dim = 32
    heads = 4
    kv_heads = 2
    inter = 128

    def rand(*shape: int, std: float | None = None) -> torch.Tensor:
        s = std if std is not None else shape[-1] ** -0.5
        return (torch.randn(shape, generator=gen) * s).to(torch.bfloat16)

    def norm(size: int) -> torch.Tensor:
        return (1.0 + 0.2 * torch.randn(size, generator=gen)).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "fc.weight": rand(hidden, len(DFLASH2_AUX_LAYER_IDS) * hidden),
        "hidden_norm.weight": norm(hidden),
        "norm.weight": norm(hidden),
        "candidate_selector.hidden_projection.weight": rand(DFLASH2_RANK, hidden),
        "candidate_selector.predecessor_codebook": rand(VOCAB, DFLASH2_RANK, std=1.0),
        "candidate_selector.successor_codebook": rand(VOCAB, DFLASH2_RANK, std=1.0),
    }
    for i in range(DFLASH2_LAYERS):
        p = f"layers.{i}."
        tensors |= {
            p + "input_layernorm.weight": norm(hidden),
            p + "post_attention_layernorm.weight": norm(hidden),
            p + "self_attn.q_proj.weight": rand(heads * head_dim, hidden),
            p + "self_attn.k_proj.weight": rand(kv_heads * head_dim, hidden),
            p + "self_attn.v_proj.weight": rand(kv_heads * head_dim, hidden),
            p + "self_attn.o_proj.weight": rand(hidden, heads * head_dim),
            p + "self_attn.q_norm.weight": norm(head_dim),
            p + "self_attn.k_norm.weight": norm(head_dim),
            p + "mlp.gate_proj.weight": rand(inter, hidden),
            p + "mlp.up_proj.weight": rand(inter, hidden),
            p + "mlp.down_proj.weight": rand(hidden, inter),
        }
        for part in ("attention_conv", "mlp_conv"):
            tensors |= {
                f"{p}{part}.base_kernel": rand(2, DFLASH2_KERNEL, hidden, std=0.5),
                f"{p}{part}.kernel_projection.weight": rand(
                    2 * DFLASH2_KERNEL * (hidden // DFLASH2_GROUP), hidden, std=0.15
                ),
            }
    if set(tensors) != EXPECTED_DFLASH2_KEYS:
        raise SystemExit(f"DFlash2 tensor mismatch: {sorted(set(tensors) ^ EXPECTED_DFLASH2_KEYS)}")
    return tensors


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos[None, :, None, :] + rotate_half(x) * sin[None, :, None, :]


def dflash2_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, group_size: int) -> torch.Tensor:
    bsz, steps, hidden = x.shape
    taps = base.shape[0]
    groups = hidden // group_size
    blocks = x.view(bsz, steps, groups, group_size)
    out = torch.zeros_like(blocks)
    for tap in range(taps):
        if tap == 0:
            shifted = blocks
        elif tap >= steps:
            shifted = torch.zeros_like(blocks)
        else:
            pad = torch.zeros(bsz, tap, groups, group_size, dtype=x.dtype)
            shifted = torch.cat([pad, blocks[:, :-tap]], dim=1)
        coeff = base[tap].view(1, 1, groups, group_size) + delta[:, :, tap, :, None]
        out = out + shifted * coeff
    return out.view(bsz, steps, hidden)


def run_dflash2_forward(
    weights: dict[str, torch.Tensor],
    taps: torch.Tensor,
    block_embeds: torch.Tensor,
    anchor: torch.Tensor,
    lm_head_weight: torch.Tensor,
    cfg: dict,
    dtype: torch.dtype,
    context_keep: int | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Run DFlash2 forward matching `vllm` / `speculators` / `mlx-llm` / `candle-llm` semantics."""
    tl = cfg["transformer_layer_config"]
    eps = tl["rms_norm_eps"]
    hidden = tl["hidden_size"]
    heads = tl["num_attention_heads"]
    kv_heads = tl["num_key_value_heads"]
    hd = tl["head_dim"]
    gqa = heads // kv_heads
    window = tl["sliding_window"]
    causal = not cfg["sliding_window_non_causal"]
    ktaps = cfg["conv_kernel_size"]
    gs = cfg["conv_group_size"]
    top_k = cfg["selector_top_k"]
    block_len = cfg["block_size"]

    w = {k: v.to(dtype) for k, v in weights.items()}
    taps_in = taps[None].to(dtype)
    if context_keep is not None:
        taps_in = taps_in[:, -context_keep:]
    known = taps_in.shape[1]
    start_pos = taps.shape[0] - known

    ctx = rms_norm(F.linear(taps_in, w["fc.weight"]), w["hidden_norm.weight"], eps)

    inv_freq = 1.0 / (tl["rope_parameters"]["rope_theta"] ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    pos = torch.arange(start_pos, start_pos + known + block_len, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)

    mask = torch.zeros(block_len, known + block_len, dtype=torch.float32)
    for i in range(block_len):
        for j in range(known + block_len):
            keep = (i + known - j < window) if j < known else ((not causal) or (j - known <= i))
            if not keep:
                mask[i, j] = float("-inf")
    mask = mask.to(dtype)[None, None]

    x = block_embeds[None].to(dtype)
    for li in range(tl["num_hidden_layers"]):
        p = f"layers.{li}."
        res = x
        xn = rms_norm(x, w[p + "input_layernorm.weight"], eps)
        dyn = F.linear(xn, w[p + "attention_conv.kernel_projection.weight"]).view(1, block_len, 2, ktaps, -1)
        h = dflash2_conv(xn, dyn[:, :, 0], w[p + "attention_conv.base_kernel"][0], gs)

        k_ctx = rms_norm(F.linear(ctx, w[p + "self_attn.k_proj.weight"]).view(1, known, kv_heads, hd), w[p + "self_attn.k_norm.weight"], eps)
        k_ctx = apply_rope(k_ctx, cos[:known], sin[:known]).transpose(1, 2)
        v_ctx = F.linear(ctx, w[p + "self_attn.v_proj.weight"]).view(1, known, kv_heads, hd).transpose(1, 2)

        q = rms_norm(F.linear(h, w[p + "self_attn.q_proj.weight"]).view(1, block_len, heads, hd), w[p + "self_attn.q_norm.weight"], eps)
        q = apply_rope(q, cos[known:], sin[known:]).transpose(1, 2)
        k_b = rms_norm(F.linear(h, w[p + "self_attn.k_proj.weight"]).view(1, block_len, kv_heads, hd), w[p + "self_attn.k_norm.weight"], eps)
        k_b = apply_rope(k_b, cos[known:], sin[known:]).transpose(1, 2)
        v_b = F.linear(h, w[p + "self_attn.v_proj.weight"]).view(1, block_len, kv_heads, hd).transpose(1, 2)

        k = torch.cat([k_ctx, k_b], dim=2).repeat_interleave(gqa, dim=1)
        v = torch.cat([v_ctx, v_b], dim=2).repeat_interleave(gqa, dim=1)
        attn_w = (q.float() @ k.float().transpose(-2, -1)) * (hd ** -0.5) + mask.float()
        attn_out = (F.softmax(attn_w, dim=-1).to(dtype) @ v).transpose(1, 2).reshape(1, block_len, -1)
        ao = F.linear(attn_out, w[p + "self_attn.o_proj.weight"])
        x = res + dflash2_conv(ao, dyn[:, :, 1], w[p + "attention_conv.base_kernel"][1], gs)

        res = x
        xn = rms_norm(x, w[p + "post_attention_layernorm.weight"], eps)
        dyn = F.linear(xn, w[p + "mlp_conv.kernel_projection.weight"]).view(1, block_len, 2, ktaps, -1)
        h = dflash2_conv(xn, dyn[:, :, 0], w[p + "mlp_conv.base_kernel"][0], gs)
        gate = F.silu(F.linear(h, w[p + "mlp.gate_proj.weight"]))
        up = F.linear(h, w[p + "mlp.up_proj.weight"])
        mo = F.linear(gate * up, w[p + "mlp.down_proj.weight"])
        x = res + dflash2_conv(mo, dyn[:, :, 1], w[p + "mlp_conv.base_kernel"][1], gs)

    block_out = rms_norm(x, w["norm.weight"], eps)[0]
    rows = block_out[1:]
    # Gemma 4 DFlash2 does NOT apply target's final_logit_softcapping to draft unary logits.
    unary_logits = F.linear(rows.float(), lm_head_weight.to(dtype).float())
    top_vals, top_ids = unary_logits.topk(top_k, dim=-1)
    top_margin_vals = unary_logits.topk(top_k + 1, dim=-1).values

    proj_h = F.linear(rows, w["candidate_selector.hidden_projection.weight"]).float()
    pred_ids = torch.cat([anchor.view(1, 1).expand(1, top_k), top_ids[:-1]], dim=0)
    pred = w["candidate_selector.predecessor_codebook"][pred_ids].float()
    succ = w["candidate_selector.successor_codebook"][top_ids].float()
    edges = torch.einsum("lpr,lcr->lpc", pred * proj_h[:, None, :], succ)
    scores = top_vals[:, None, :] + edges

    prev = 0
    path = []
    for step in range(block_len - 1):
        idx = int(scores[step, prev].argmax())
        path.append(int(top_ids[step, idx]))
        prev = idx

    best2 = scores.topk(2, dim=-1).values
    lead = float(min((top_margin_vals[:, :-1] - top_margin_vals[:, 1:]).min(), (best2[..., 0] - best2[..., 1]).min()))
    return {
        "context": ctx[0].float(),
        "block": block_out.float(),
        "unary_logits": unary_logits.float(),
        "candidates": top_ids.int(),
        "scores": scores.float(),
        "path": torch.tensor(path, dtype=torch.int32),
    }, lead


def generate_31b_dflash2_fixture() -> dict:
    target_dir = OUT / "tiny_31b"
    target_ref = load_file(OUT / "tiny_31b_reference.safetensors")
    target = Gemma4ForConditionalGeneration.from_pretrained(
        target_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()

    # Verify aux_hidden_state_layer_ids=[1, 3, 5] equals decoder layer outputs [0, 2, 4] (pre-norm).
    layer_outs: dict[int, torch.Tensor] = {}
    hooks = [
        target.model.language_model.layers[idx - 1].register_forward_hook(
            lambda _m, _a, o, i=idx: layer_outs.setdefault(i, o.detach().clone())
        )
        for idx in DFLASH2_AUX_LAYER_IDS
    ]
    vis_in = {
        "input_ids": target_ref["vision_non_square.input_ids"].long()[None],
        "pixel_values": target_ref["vision_non_square.pixel_values"],
        "image_position_ids": target_ref["vision_non_square.image_position_ids"].long(),
        "mm_token_type_ids": target_ref["vision_non_square.mm_token_type_ids"].long()[None],
    }
    t_out = target(**vis_in, output_hidden_states=True, use_cache=False)
    for h in hooks:
        h.remove()
    for idx in DFLASH2_AUX_LAYER_IDS:
        assert torch.equal(t_out.hidden_states[idx], layer_outs[idx]), f"aux layer {idx} mismatch"

    taps = torch.cat([t_out.hidden_states[idx][0] for idx in DFLASH2_AUX_LAYER_IDS], dim=-1).contiguous()
    anchor = t_out.logits[0, -1].argmax()
    block_ids = torch.tensor([int(anchor)] + [MASK_ID] * (DFLASH2_BLOCK - 1), dtype=torch.int32)
    # CRITICAL: RedHatAI DFlash2 uses RAW unscaled embed_tokens.weight (NO sqrt(hidden_size) scaling).
    raw_embed_weight = target.model.language_model.embed_tokens.weight.detach()
    block_embeds = raw_embed_weight[block_ids.long()].contiguous()
    lm_head_weight = target.lm_head.weight.detach()

    dcfg = build_tiny_dflash2_config()
    seed = 0
    while True:
        weights = dflash2_weights(seed)
        f32_out, lead = run_dflash2_forward(weights, taps, block_embeds, anchor, lm_head_weight, dcfg, torch.float32)
        if lead > CLEAR_MARGIN and len(set(f32_out["path"].tolist())) > 3:
            bf16_out, _ = run_dflash2_forward(weights, taps, block_embeds, anchor, lm_head_weight, dcfg, torch.bfloat16)
            # Check BF16 agrees on candidate sets and greedy selector path.
            sets_match = all(set(a) == set(b) for a, b in zip(f32_out["candidates"].tolist(), bf16_out["candidates"].tolist()))
            if sets_match and torch.equal(f32_out["path"], bf16_out["path"]):
                break
        seed += 1

    # Verify sliding-window truncation (`context_rows = window - 1 = 63`) matches full context
    # (within F32 GEMM noise) while `window - 2 = 62` omits an active token.
    trunc_out, _ = run_dflash2_forward(
        weights, taps, block_embeds, anchor, lm_head_weight, dcfg, torch.float32, context_keep=DFLASH2_WINDOW - 1
    )
    trunc_diff = float((f32_out["block"] - trunc_out["block"]).abs().max())
    assert trunc_diff < 5e-5, f"window truncation diff: {trunc_diff}"
    under_out, _ = run_dflash2_forward(
        weights, taps, block_embeds, anchor, lm_head_weight, dcfg, torch.float32, context_keep=DFLASH2_WINDOW - 2
    )
    under_diff = float((f32_out["block"] - under_out["block"]).abs().max())
    assert under_diff > 0.1, f"expected window - 2 drop sensitivity, got: {under_diff}"

    # Verify raw vs sqrt(hidden)-scaled block embeddings diverge significantly (catches scaling bugs).
    scaled_out, _ = run_dflash2_forward(
        weights, taps, block_embeds * math.sqrt(64.0), anchor, lm_head_weight, dcfg, torch.float32
    )
    scale_sens = float((f32_out["block"] - scaled_out["block"]).abs().max())
    assert scale_sens > 0.5, f"embed scale sensitivity too small: {scale_sens}"

    draft_dir = OUT / "tiny_31b_dflash2"
    if draft_dir.exists():
        shutil.rmtree(draft_dir)
    draft_dir.mkdir(parents=True)
    (draft_dir / "config.json").write_text(json.dumps(dcfg, indent=2) + "\n", encoding="utf-8")
    save_file(dict(sorted(weights.items())), draft_dir / "model.safetensors", metadata={"format": "pt"})

    ref_tensors = {
        "taps": taps,
        "context": f32_out["context"].contiguous(),
        "block_ids": block_ids,
        "block_embeds": block_embeds,
        "block": f32_out["block"].contiguous(),
        "unary_logits": f32_out["unary_logits"].contiguous(),
        "candidates": f32_out["candidates"].contiguous(),
        "scores": f32_out["scores"].contiguous(),
        "path": f32_out["path"].contiguous(),
    }
    save_file(ref_tensors, OUT / "tiny_31b_dflash2_reference.safetensors")

    meta = {
        "pinned_source": {"repo": PINNED_REPOS["31b_dflash2"][0], "revision": PINNED_REPOS["31b_dflash2"][1]},
        "target_checkpoint": "tiny_31b",
        "draft_checkpoint": "tiny_31b_dflash2",
        "reference_file": "tiny_31b_dflash2_reference.safetensors",
        "target_case": "vision_non_square",
        "seq_len": int(taps.shape[0]),
        "aux_hidden_state_layer_ids": list(DFLASH2_AUX_LAYER_IDS),
        "target_decoder_layer_indices": [i - 1 for i in DFLASH2_AUX_LAYER_IDS],
        "sliding_window": DFLASH2_WINDOW,
        "context_rows": DFLASH2_WINDOW - 1,
        "block_size": DFLASH2_BLOCK,
        "mask_token_id": MASK_ID,
        "seed": seed,
        "smallest_lead": lead,
        "window_truncation_max_diff": trunc_diff,
        "scaled_embed_sensitivity": scale_sens,
        "block_ids": block_ids.tolist(),
        "candidates": f32_out["candidates"].tolist(),
        "path": f32_out["path"].tolist(),
    }
    (OUT / "tiny_31b_dflash2_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


@torch.no_grad()
def main() -> None:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    m31, d31 = generate_31b_assistant_fixture()
    print(f"tiny_31b_assistant: seed={m31['seed']} batch_diff={d31:.2e} vis_draft={m31['cases']['vision_draft']['draft_ids']}")

    m26, d26 = generate_26b_assistant_fixture()
    print(f"tiny_26b_assistant: seed={m26['seed']} batch_diff={d26:.2e} moe_draft={m26['cases']['moe_draft']['draft_ids']}")

    md, _ = (generate_31b_dflash2_fixture(), None)
    print(f"tiny_31b_dflash2: seed={md['seed']} lead={md['smallest_lead']:.4f} path={md['path']}")


if __name__ == "__main__":
    main()
