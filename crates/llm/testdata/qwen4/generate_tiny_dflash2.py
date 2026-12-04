# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "aiohttp==3.14.5",
#     "apache-tvm-ffi==0.1.11",
#     "blake3==1.0.11",
#     "cloudpickle==3.1.3",
#     "compressed-tensors==0.20.1",
#     "dill==0.4.1",
#     "einops==0.8.2",
#     "fastapi==0.165.1",
#     "gguf==0.19.0",
#     "ipython==9.19.1",
#     "jsonschema==4.26.0",
#     "msgspec==0.23.0",
#     "numpy==2.5.5",
#     "openai==2.8.0",
#     "orjson==3.13.0",
#     "packaging==26.4",
#     "partial-json-parser==0.2.1.1.post7",
#     "pillow==13.0.0",
#     "psutil==7.2.2",
#     "pybase64==1.5.2",
#     "pydantic==2.14.4",
#     "pyzmq==27.3.0",
#     "requests==2.34.2",
#     "safetensors==0.8.0",
#     "sentencepiece==0.2.3",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "tqdm==4.70.1",
#     "transformers==5.19.0",
#     "uvloop==0.23.0",
# ]
# ///
"""Generate a tiny random DFlash2 draft for the tiny Qwen4 checkpoint and SGLang's outputs for it (SW-7381).

Writes, next to this file:

* `tiny_dflash2/`: `config.json` and `model.safetensors`. The config has the fields of
  `RadixArk/Qwen4-35B-A3B-Dflash2` (revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7), also those that
  are null or false, with small geometries. Every weight is random. Nothing comes from that checkpoint.
* `tiny_dflash2_reference.safetensors`: what SGLang computes with it, in float32.

    uv run crates/llm/testdata/qwen4/generate_tiny_dflash2.py

Run it by hand, after `generate_tiny_checkpoint.py`; it reads what that script wrote and needs no GPU.

# The reference

SGLang's support for Qwen4, https://github.com/sgl-project/sglang/pull/55182, at the commit below. The
script downloads that source into a temporary folder and runs SGLang's own code from it:

* `srt/models/qwen3_vl.py`, `set_dflash_layers_to_capture`: which layers the draft's layer ids mean.
* `srt/models/qwen4_exp.py`, `_attn_mix`, with `srt/layers/hyperconnection.py`, `GatedResidual`: what is
  kept there, which is the input of that layer's attention, mixed from the four streams.
* `srt/models/dflash.py`, `DFlash2DraftModel`: everything the draft computes.
* `srt/layers/attention/torch_native_backend.py`: its attention and the causal sliding window.

What `srt/speculative/dflash_worker_v2.py` does around those is written here, because there it is part of
a running server: the store of the keys and values, the loop that fills it from the context rows, and the
positions. Triton has no build for macOS, so it and two folders
of CUDA kernels written with it are empty stand-ins; nothing here calls them.

# The reference tensors

The target's 64 tokens are `long` of `tiny_reference.safetensors`.

| tensor | shape | what it is |
| --- | --- | --- |
| `taps` | `[64, 3 * 32]` | the target's rows for the draft, in the order of its layer ids |
| `context` | `[64, 32]` | those rows projected and normalized |
| `block_ids` | `[8]` | the token after the 64, then 7 times the mask token |
| `block` | `[8, 32]` | the draft's output rows |
| `candidates` | `[7, 4]` | the tokens the target's head scores highest, best first, per drafted position |
| `scores` | `[7, 4, 4]` | the selector's score of each candidate after each previous one |
| `path` | `[7]` | the tokens a greedy walk takes |
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys
import tarfile
import tempfile
import types
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

# The reference compiles small functions; run them as written.
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch
import torch._dynamo
import torch._inductor.compile_fx
import torch._inductor.config
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config

SGLANG = "b69214f35e86050e9e7663fefb0836c2b630b323"
OUT = Path(__file__).resolve().parent
DRAFT = OUT / "tiny_dflash2"

HIDDEN, VOCAB, LAYERS, HEADS, KV_HEADS, HEAD_DIM = 32, 256, 2, 4, 2, 32
# Id 0 keeps what layer 1 reads, which includes that layer's lookup. 2 and 6 feed the sparse layers.
TARGET_LAYER_IDS = [0, 2, 6]
BLOCK, WINDOW, MASK = 8, 20, 249
KERNEL, GROUP, RANK, TOP_K = 2, 16, 8, 4
# MLX runs a draft in BF16. A seed counts only if no choice is closer than that can tell apart.
CLEAR_LEAD = 0.02


class Stub(types.ModuleType):
    __path__ = []
    __version__ = "0"

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return MagicMock(name=name)


class CudaKernels(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    names = ("triton", "sglang.kernels.ops.mamba", "sglang.kernels.ops.attention.fla")

    def find_spec(self, name, path, target=None):
        if any(name == stub or name.startswith(stub + ".") for stub in self.names):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Stub(spec.name)

    def exec_module(self, module):
        pass


def import_sglang(folder):
    """Download SGLang's Python source and make it importable."""
    archive = Path(folder) / "sglang.tgz"
    urllib.request.urlretrieve(f"https://codeload.github.com/sgl-project/sglang/tar.gz/{SGLANG}", archive)
    prefix = f"sglang-{SGLANG}/python/"
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if m.name.startswith(prefix + "sglang/")]
        tar.extractall(folder, members, filter="data")
    sys.path.insert(0, str(Path(folder) / prefix))
    sys.meta_path.insert(0, CudaKernels())
    from sglang.srt.runtime_context import get_parallel

    get_parallel().override_permanently(tp_size=1, tp_rank=0, tp_group=None)


def config():
    rope = {"partial_rotary_factor": 1.0, "rope_theta": 10000000, "rope_type": "default", "use_fope": False}
    return {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_sink_bias": False,
        "block_size": BLOCK,
        "dflash_config": {
            "attention_mode": "gqa",
            "attention_sink_bias": False,
            "attention_value_scale": None,
            "block_size": BLOCK,
            "conv_group_size": GROUP,
            "conv_kernel_size": KERNEL,
            "final_logit_softcapping": None,
            "mask_token_id": MASK,
            "num_target_layers": None,
            "output_multiplier": 1.0,
            "projector_type": None,
            "selector_rank": RANK,
            "selector_top_k": TOP_K,
            "target_layer_ids": TARGET_LAYER_IDS,
        },
        "dtype": "bfloat16",
        "has_embed_tokens": False,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "intermediate_size": 64,
        "is_causal": True,
        "layer_types": ["sliding_attention"] * LAYERS,
        "max_position_embeddings": 1024,
        "model_type": "qwen3",
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV_HEADS,
        "num_target_layers": None,
        "rms_norm_eps": 1e-06,
        "rope_parameters": rope,
        "rope_scaling": rope,
        "rope_theta": 10000000,
        "sliding_window": WINDOW,
        "tie_word_embeddings": False,
        "use_gemma_norm": False,
        "use_sliding_window": True,
        "vocab_size": VOCAB,
    }


def weights(seed):
    """Random BF16 weights under the published names, large enough that every part changes the output."""
    generator = torch.Generator().manual_seed(seed)

    def random(*shape, std=None):
        std = std or shape[-1] ** -0.5
        return (torch.randn(shape, generator=generator) * std).to(torch.bfloat16)

    def norm(size):
        return (1 + 0.2 * torch.randn(size, generator=generator)).to(torch.bfloat16)

    tensors = {
        "fc.weight": random(HIDDEN, len(TARGET_LAYER_IDS) * HIDDEN),
        "hidden_norm.weight": norm(HIDDEN),
        "norm.weight": norm(HIDDEN),
        "candidate_selector.hidden_projection.weight": random(RANK, HIDDEN),
        "candidate_selector.predecessor_codebook": random(VOCAB, RANK, std=1.0),
        "candidate_selector.successor_codebook": random(VOCAB, RANK, std=1.0),
    }
    for i in range(LAYERS):
        layer = f"layers.{i}."
        tensors |= {
            layer + "input_layernorm.weight": norm(HIDDEN),
            layer + "post_attention_layernorm.weight": norm(HIDDEN),
            layer + "self_attn.q_proj.weight": random(HEADS * HEAD_DIM, HIDDEN),
            layer + "self_attn.k_proj.weight": random(KV_HEADS * HEAD_DIM, HIDDEN),
            layer + "self_attn.v_proj.weight": random(KV_HEADS * HEAD_DIM, HIDDEN),
            layer + "self_attn.o_proj.weight": random(HIDDEN, HEADS * HEAD_DIM),
            layer + "self_attn.q_norm.weight": norm(HEAD_DIM),
            layer + "self_attn.k_norm.weight": norm(HEAD_DIM),
            layer + "mlp.gate_proj.weight": random(64, HIDDEN),
            layer + "mlp.up_proj.weight": random(64, HIDDEN),
            layer + "mlp.down_proj.weight": random(HIDDEN, 64),
        }
        for part in ("attention_conv", "mlp_conv"):
            tensors |= {
                f"{layer}{part}.base_kernel": random(2, KERNEL, HIDDEN, std=0.5),
                f"{layer}{part}.kernel_projection.weight": random(2 * KERNEL * HIDDEN // GROUP, HIDDEN, std=0.1),
            }
    return tensors


def target_taps(target, reference):
    """What SGLang keeps of the target for this draft, one block of columns per layer id."""
    from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
    from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
    from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

    def attention_input(layer, streams):
        hc = HyperConnectionConfig(
            hc_count=4, hidden_size=HIDDEN, params_dtype=torch.float32, hc_lowrank=8, hc_per_branch_norm=True
        )
        mixer = GatedResidual(hc)
        prefix = f"model.language_model.layers.{layer}.attn_hyper_connection."
        mixer.load_state_dict({k.removeprefix(prefix): v for k, v in target.items() if k.startswith(prefix)})
        decoder_layer = SimpleNamespace(
            attn_hyper_connection=mixer,
            ple=object() if layer == 1 else None,
            _add_ple_embedding=lambda streams: streams + reference["long.ple"],
            _hc_norms=None,
        )
        return Qwen4ExpLayerExtensionMixin._attn_mix(decoder_layer, streams)[0]

    # The same code has to give transformers' input of layer 0, whose four streams are the embeddings.
    embeddings = target["model.language_model.embed_tokens.weight"][reference["long.input_ids"]]
    torch.testing.assert_close(
        attention_input(0, embeddings.repeat(1, 4)), reference["long.mixed.0"], rtol=0, atol=1e-5
    )

    kept = []
    model = SimpleNamespace(
        pp_group=SimpleNamespace(is_last_rank=True),
        model=SimpleNamespace(set_dflash_layers_to_capture=kept.extend),
    )
    Qwen3VLForConditionalGeneration.set_dflash_layers_to_capture(model, TARGET_LAYER_IDS)
    return torch.cat([attention_input(i, reference[f"long.streams.{i - 1}"]) for i in kept], dim=-1)


class Store:
    """The keys and values of one sequence, where SGLang's attention looks for them."""

    def __init__(self, rows):
        shape = (rows, KV_HEADS, HEAD_DIM)
        self.layers = [(torch.zeros(shape), torch.zeros(shape)) for _ in range(LAYERS)]

    def write(self, layer_id, rows, key, value):
        self.layers[layer_id][0][rows] = key.view(-1, KV_HEADS, HEAD_DIM)
        self.layers[layer_id][1][rows] = value.view(-1, KV_HEADS, HEAD_DIM)

    def layer(self, layer_id):
        return SimpleNamespace(store=lambda _, loc, key, value: self.write(layer_id, loc.loc, key, value))

    def read(self, layer_id):
        key, value = self.layers[layer_id]
        return SimpleNamespace(key=lambda: key, value=lambda: value)


def run_draft(draft, context, block):
    """One proposal: the context rows' keys and values, then the block behind them."""
    from sglang.srt.layers.attention.torch_native_backend import TorchNativeAttnBackend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    known, total = len(context), len(context) + BLOCK
    positions = torch.arange(total)
    store = Store(total)
    for layer in draft.layers:
        attention = layer.self_attn
        key, value = attention.kv_proj_only(context)
        key = attention.apply_k_rope(positions[:known], attention.apply_k_norm(key))
        store.write(attention.attn.layer_id, positions[:known], key, value)

    class Backend(TorchNativeAttnBackend):
        kv_layers = store

        def __init__(self):
            self.req_to_token_pool = SimpleNamespace(req_to_token=positions[None])
            self.runner_ids = self.swa_out_cache_loc = None

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        global_num_token_non_padded_cpu=None,
        out_cache_loc=positions[known:],
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([total]),
        extend_prefix_lens=torch.tensor([known]),
        extend_seq_lens=torch.tensor([BLOCK]),
        encoder_lens=None,
    )
    with forward_context(ForwardContext(attn_backend=Backend())):
        return draft(None, positions[known:], batch, input_embeds=block).hidden_states


def propose(tensors, target, taps, anchor):
    """The reference tensors, and the smallest lead of a choice the draft makes over the next best one."""
    from sglang.srt.models.dflash import DFlash2DraftModel

    draft = DFlash2DraftModel(Qwen3Config(**config()))
    draft.load_weights((name, weight.float()) for name, weight in tensors.items())
    draft.lm_head = SimpleNamespace(weight=target["lm_head.weight"], tp_size=1, org_vocab_size=VOCAB)

    context = draft.project_target_hidden(taps)
    block_ids = torch.tensor([anchor] + [MASK] * (BLOCK - 1))
    block = run_draft(draft, context, target["model.language_model.embed_tokens.weight"][block_ids])
    # `_selector_lattice` in the worker: the anchor's row drafts nothing.
    candidates, logits = draft.compute_candidates(block[1:])
    scores = draft.candidate_selector.build_lattice(
        candidate_ids=candidates[None],
        unary_logits=logits[None],
        hidden_states=block[None, 1:],
        anchor_token_ids=anchor[None],
    )
    path, _ = draft.candidate_selector.sample_path(
        candidate_ids=candidates[None],
        scores=scores,
        uniforms=torch.zeros(1, BLOCK - 1),
        temperatures=torch.ones(1),
        greedy_mask=torch.tensor([True]),
    )

    logits = (block[1:] @ target["lm_head.weight"].T).topk(TOP_K + 1, dim=-1).values
    best = scores[0].topk(2, dim=-1).values
    lead = min((logits[:, :-1] - logits[:, 1:]).min(), (best[..., 0] - best[..., 1]).min())
    return {
        "taps": taps,
        "context": context,
        "block_ids": block_ids.int(),
        "block": block,
        "candidates": candidates.int(),
        "scores": scores[0],
        "path": path[0].int(),
    }, float(lead)


@torch.no_grad()
def main():
    target = {}
    for shard in sorted((OUT / "tiny").glob("*.safetensors")):
        target |= {k: v.float() if v.is_floating_point() else v for k, v in load_file(shard).items()}
    reference = load_file(OUT / "tiny_reference.safetensors")
    reference = {k: v.long() if k.endswith("input_ids") else v for k, v in reference.items()}

    with tempfile.TemporaryDirectory() as folder:
        import_sglang(folder)
        taps = target_taps(target, reference)
        anchor = reference["long.logits"][-1].argmax()
        seed = 0
        while True:
            tensors = weights(seed)
            out, lead = propose(tensors, target, taps, anchor)
            # A path of one token over and over would say little about the walk.
            if lead > CLEAR_LEAD and len(set(out["path"].tolist())) > 3:
                break
            seed += 1

    DRAFT.mkdir(exist_ok=True)
    (DRAFT / "config.json").write_text(json.dumps(config(), indent=2) + "\n")
    save_file(tensors, DRAFT / "model.safetensors", metadata={"format": "pt"})
    save_file({k: v.contiguous() for k, v in out.items()}, OUT / "tiny_dflash2_reference.safetensors")
    print("seed", seed, "smallest lead", lead)
    for name in ("block_ids", "candidates", "path"):
        print(name, out[name].tolist())


if __name__ == "__main__":
    main()
