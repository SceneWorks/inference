# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "peft==0.22.0",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "transformers==5.26.0",
# ]
# ///
"""Generate portable PEFT metadata and payloads. No model execution.

PEFT wraps PyTorch meta linears with the logical shapes from the publisher's
BF16 headers. Only the standalone LoRA matrices are materialized. Each QAD
checkpoint gets an independent adapter. No numerical result is asserted.
"""
import hashlib
import json
from pathlib import Path

import peft
import torch
from safetensors.torch import save_file
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = ROOT / "release/glimmer-official-manifest.json"
SHAPES = ROOT / "crates/contracts/core-llm/src/glimmer/bf16.json"
TARGETS = (
    r"model\.language_model\.layers\."
    r"(?:0\.self_attn\.(?:q|k|gate)_proj|51\.self_attn\.(?:v|o)_proj|"
    r"51\.mlp\.(?:gate|up|down)_proj)"
)


def skeleton(repo):
    # The PEFT causal-LM wrapper reads this attribute during construction.
    model = nn.Module()
    model.prepare_inputs_for_generation = None
    model.name_or_path = repo
    model.config = {"model_type": "muse_glimmer"}
    for name, (_, shape) in json.loads(SHAPES.read_text()).items():
        if not name.startswith("model.language_model.layers.{}.") or len(shape) != 2:
            continue
        for layer in range(52):
            *parents, leaf, _ = name.format(layer).split(".")
            module = model
            for part in parents:
                if not hasattr(module, part):
                    module.add_module(part, nn.Module())
                module = getattr(module, part)
            module.add_module(leaf, nn.Linear(shape[1], shape[0], bias=False, device="meta"))
    return model


def generate(build, seed):
    folder = HERE / "peft" / build["build"]
    folder.mkdir(parents=True, exist_ok=True)
    config = peft.LoraConfig(
        task_type="CAUSAL_LM", inference_mode=True, r=1, lora_alpha=2,
        use_rslora=True, target_modules=TARGETS,
        rank_pattern={r"self_attn\.gate_proj": 2},
        alpha_pattern={r"mlp\.gate_proj": 3},
    )
    wrapped = peft.get_peft_model(skeleton(build["repository"]), config, revision=build["revision"])
    state = peft.get_peft_model_state_dict(wrapped, save_embedding_layers=False)
    assert len(state) == 16 and all(t.is_meta for t in state.values())
    config.save_pretrained(folder)
    payload = {}
    for i, (key, tensor) in enumerate(sorted(state.items())):
        x = torch.arange(tensor.numel(), dtype=torch.int64)
        payload[key] = (((x * (i + 1) + seed) % 31 - 15).float() / 1024).reshape(tensor.shape)
    save_file(payload, folder / "adapter_model.safetensors", metadata={"format": "pt"})
    receipt = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        receipt.update(f"{name}={digest}\n".encode())
    print(build["build"], "sha256:" + receipt.hexdigest())


if __name__ == "__main__":
    for item in json.loads(BUILD.read_text())["builds"]:
        seed = {"bf16": 1, "int4": 7, "nvfp4": 13}.get(item["build"])
        if seed is not None:
            generate(item, seed)
