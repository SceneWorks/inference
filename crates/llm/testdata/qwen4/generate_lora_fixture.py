# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "peft==0.22.0",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers @ https://github.com/huggingface/transformers/archive/5851118fecbd61de76032e0b50c5e8dd4ba4b16e.tar.gz",
# ]
# ///
"""Produce the shared SW-7392/SW-7393 Transformers + PEFT reference on CPU.

The explicit model proof workflow is the only execution path. The two prepared
tiers are built by each backend from the same BF16 fixture so their quantized
residuals can be checked against the effective base projections. The PEFT
reference itself uses the unquantized checkpoint with f32 compute.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 7391
LENGTHS = {"short": 15, "long": 64}
LAYERS = "model.language_model.layers"
ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
GATED_DELTA = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
SHARED_EXPERT = ("gate_proj", "up_proj", "down_proj")
ROUTED_EXPERTS = ("gate_up_proj", "down_proj")
# Adopt the Qwen4 tiny parity suite's f32 limits. A mismatch in the reference's own
# cached execution must fail fixture generation and must never relax the native limit.
ORACLE_CACHE_MAX_ABS = 1e-4
NATIVE_LOGIT_MAX_ABS = 5e-4


def fixture_config(config):
    text = config["text_config"]
    text.update(
        hidden_size=256,
        head_dim=64,
        linear_key_head_dim=32,
        linear_value_head_dim=64,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=512,
    )
    text["rope_parameters"]["mrope_section"] = [4, 2, 2]
    config["vision_config"]["out_hidden_size"] = 256
    return config


def plan(config):
    text = config["text_config"]
    modules, parameters = [], []
    for i, layer_type in enumerate(text["layer_types"]):
        root = f"{LAYERS}.{i}"
        layer, projections = (
            ("self_attn", ATTENTION) if layer_type == "full_attention" else ("linear_attn", GATED_DELTA)
        )
        modules += [f"{root}.{layer}.{projection}" for projection in projections]
        modules += [f"{root}.mlp.shared_expert.{projection}" for projection in SHARED_EXPERT]
        parameters += [f"{root}.mlp.experts.{projection}" for projection in ROUTED_EXPERTS]
    group = text["indexer_compress_ratio"]
    sparse_start = (text["indexer_budget"] // group + 1) * group
    if not LENGTHS["short"] < sparse_start <= LENGTHS["long"]:
        raise ValueError("the two prompts must straddle the first sparse attention step")
    return {
        "seed": SEED,
        "lengths": LENGTHS,
        "first_sparse_token_count": sparse_start,
        "target_modules": modules,
        "target_parameters": parameters,
        "ranks": {"adapter": 2, "alternate": 3},
        "geometry": {
            key: text[key]
            for key in (
                "hidden_size",
                "head_dim",
                "moe_intermediate_size",
                "shared_expert_intermediate_size",
                "num_experts",
                "num_experts_per_tok",
                "num_hidden_layers",
            )
        },
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_base(base, config, tiny, torch):
    model = tiny.Qwen4MoeForConditionalGeneration(tiny.Qwen4MoeConfig(**config)).float()
    tiny.randomize(model)
    mtp = tiny.MtpModel(model, 1).float()
    tiny.randomize(mtp.layers)
    tensors = tiny.official_tensors(model, mtp, config)
    # Keep the target responsive to every projection while making its native MTP
    # head accurate enough to exercise accepted, as well as rejected, drafts.
    for name, value in tensors.items():
        if not name.startswith("model.visual.") and (
            name.endswith((".o_proj.weight", ".out_proj.weight", ".down_proj", ".down_proj.weight"))
            or name == "mtp.fc_hidden.weight"
        ):
            tensors[name] = (value.float() * 0.1).to(torch.bfloat16)
    for part in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up"):
        tail = f"hyper_connection_mixer.{part}.weight"
        tensors[f"mtp.{tail}"] = tensors[f"{LAYERS.rsplit('.', 1)[0]}.{tail}"].clone()
    tensors["mtp.fc_embedding.weight"] = torch.eye(config["text_config"]["hidden_size"], dtype=torch.bfloat16)
    tiny.save_checkpoint(tensors, config, base)
    tokenizer = base / "tokenizer-compat"
    tokenizer.mkdir()
    shutil.copyfile(HERE / "tiny_tokenizer.json", tokenizer / "tokenizer.json")
    write_json(base / "generation_config.json", {"eos_token_id": [241, 250]})
    files = {name.name: digest(name) for name in base.iterdir() if name.name == "config.json" or name.name.startswith("model")}
    write_json(base / "QWEN4_PROOF_BASE.json", {"source": str(base), "source_files": files, "loaded_files": files})


def load_base(base, tiny, torch):
    model, info = tiny.Qwen4MoeForConditionalGeneration.from_pretrained(
        base, dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"Transformers did not load the fixture exactly: {info}")
    return model.eval()


def write_adapter(path, base, model, rank, seed, spec, torch, peft):
    adapter = peft.get_peft_model(model, peft.LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        target_modules=spec["target_modules"],
        target_parameters=spec["target_parameters"],
    )).eval()
    generator = torch.Generator().manual_seed(seed)
    factors = 0
    for name, value in adapter.named_parameters():
        if {"lora_A", "lora_B"}.intersection(name.split(".")):
            value.copy_(torch.randn(value.shape, generator=generator) * 0.08)
            factors += 1
    targets = len(spec["target_modules"]) + len(spec["target_parameters"])
    if factors != 2 * targets:
        raise ValueError(f"PEFT found {factors} factors for {targets} targets")
    adapter.peft_config["default"].base_model_name_or_path = str(base)
    adapter.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)


def reference_logits(model, ids, torch):
    whole = model(input_ids=ids[None], use_cache=False).logits[0].float()
    cache, steps = None, []
    for token in ids:
        result = model(input_ids=token[None, None], cache=cache, use_cache=True)
        cache = result.cache
        steps.append(result.logits[0].float())
    difference = (whole - torch.cat(steps)).abs().max().item()
    return whole.contiguous(), difference


def generate(destination):
    # Import the learned implementation only on the explicit execution path.
    import generate_tiny_checkpoint as tiny
    import peft
    import torch
    from safetensors.torch import load_file, save_file

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    config = fixture_config(tiny.tiny_config())
    spec = plan(config)
    destination.mkdir()
    base = destination / "base"
    make_base(base, config, tiny, torch)
    random = torch.Generator().manual_seed(SEED + 1)
    ids = {name: torch.randint(0, tiny.EOS, (length,), generator=random) for name, length in LENGTHS.items()}
    reference = {f"{name}.input_ids": values for name, values in ids.items()}
    rounding, deltas = {}, {}
    for identity in ("base", *spec["ranks"]):
        model = load_base(base, tiny, torch)
        if identity != "base":
            path = destination / identity
            rank = spec["ranks"][identity]
            write_adapter(path, base, model, rank, SEED + rank, spec, torch, peft)
            model = peft.PeftModel.from_pretrained(
                load_base(base, tiny, torch), path, strict_adapter_check="error",
            ).eval()
            saved = load_file(path / "adapter_model.safetensors")
            reloaded = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
            if saved.keys() != reloaded.keys() or any(
                not torch.equal(weight, reloaded[name]) for name, weight in saved.items()
            ):
                raise ValueError(f"PEFT did not reload all exported factors exactly: {identity}")
        for name, values in ids.items():
            key = f"bf16.{identity}.{name}.logits"
            reference[key], rounding[key] = reference_logits(model, values, torch)
            if not torch.isfinite(reference[key]).all() or not math.isfinite(rounding[key]):
                raise ValueError(f"nonfinite PEFT oracle: {key}")
            if identity != "base":
                delta = (reference[key] - reference[f"bf16.base.{name}.logits"]).abs().max().item()
                if delta <= 0.01:
                    raise ValueError(f"{key} is insensitive to the adapter: {delta}")
                deltas[key] = delta
    if max(rounding.values()) > ORACLE_CACHE_MAX_ABS:
        raise ValueError(f"the oracle's prefill and cached logits disagree: {rounding}")
    save_file(reference, destination / "reference.safetensors")
    files = {name.relative_to(destination).as_posix(): digest(name)
             for name in sorted(destination.rglob("*")) if name.is_file()}
    write_json(destination / "receipt.json", spec | {
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "safetensors")},
        "upstream_base": f"{tiny.REPO}@{tiny.REVISION}",
        "compute_device": "cpu",
        "compute_dtype": "float32",
        "checkpoint_dtype": "bfloat16",
        "prefill_vs_cached_max_abs": rounding,
        "adapter_delta_max_abs": deltas,
        "oracle_cache_max_abs_tolerance": ORACLE_CACHE_MAX_ABS,
        "parity_max_abs_tolerance": NATIVE_LOGIT_MAX_ABS,
        "files": files,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Check geometry and selectors without loading a model")
    parser.add_argument("destination", type=Path, nargs="?")
    args = parser.parse_args()
    if args.plan:
        if args.destination is not None:
            parser.error("--plan does not write a destination")
        base_config = json.loads((HERE / "tiny/config.json").read_text(encoding="utf-8"))
        print(json.dumps(plan(fixture_config(base_config)), indent=2))
    else:
        if args.destination is None:
            parser.error("the explicit proof needs a new destination directory")
        import torch
        with torch.no_grad():
            generate(args.destination.resolve())


if __name__ == "__main__":
    main()
