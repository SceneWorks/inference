"""Manual proof child only. Record the publisher's unmodified eager prefill."""

import hashlib
import json
import math
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "crates/llm/testdata/nemochonk"
MANIFEST = ROOT / "crates/contracts/core-llm/src/nemochonk/snapshot/manifest.json"


WIDTHS = {
    "gdp_first": 3072,
    "gdp_last": 3072,
    "sparse": 3072,
    "router": 512,
    "experts": 10,
    "weights": 10,
    "indices": 2048,
    "logits": 262144,
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_inputs(snapshot, package):
    """Verify the local publisher files before loading or recording any case."""
    manifest = json.loads(MANIFEST.read_bytes())
    for entry in manifest["shards"] + manifest["sidecars"]:
        path = snapshot / entry["name"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Bad snapshot file {entry['name']}")
    publisher = json.loads((DATA / "publisher.json").read_bytes())
    for name, expected in publisher["vllm"].items():
        if digest(package / name) != expected:
            raise ValueError(f"Publisher implementation drift in {name}")
    chat = json.loads((DATA / "chat_goldens.json").read_bytes())
    if version("mistral-common") != chat["mistral_common"]:
        raise ValueError("Unexpected Mistral tokenizer")
    return {
        "publisher": publisher,
        "checkpoint": manifest,
        "sha256": {
            path.name: digest(path)
            for path in (
                Path(__file__),
                MANIFEST,
                DATA / "chat_goldens.json",
                DATA / "rules.json",
                DATA / "math_goldens.json",
            )
        },
    }


def prompts(snapshot):
    """Use frozen teacher inputs. Prefixes of one nonperiodic string cross top-k."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from PIL import Image

    data = json.loads((DATA / "chat_goldens.json").read_bytes())
    cases = {row["name"]: row for row in data["cases"]}
    names = json.loads((DATA / "rules.json").read_bytes())["publisher_cases"]
    for name in names:
        if name.startswith("prefix_"):
            continue
        row = cases[name]
        prompt = {"prompt_token_ids": row["tokens"]}
        if row["images"]:
            images = []
            for part in row["request"]["messages"][0]["content"]:
                if part["type"] == "image":
                    spec = part["image"]
                    size = (spec["width"], spec["height"])
                    images.append(Image.new("RGB", size, tuple(spec["rgb"])))
            prompt["multi_modal_data"] = {"image": images}
        yield row["name"], prompt

    tokenizer = MistralTokenizer.from_file(str(snapshot / "tekken.json"))
    text = "".join(f" Row {i} contains {i * 37 % 1021} items.\n" for i in range(512))
    ids = tokenizer.instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)
    for length in (2047, 2048, 2049, 2050):
        yield f"prefix_{length}", {"prompt_token_ids": ids[:length]}


def install(model, length, rows, handles):
    """Attach to a single, in-process vLLM worker for exactly one prefill."""
    from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_topk

    lm = getattr(model, "language_model", model)
    core = lm.model

    def save(name, tensor):
        if name in rows or tensor.shape[0] != length or not tensor.is_cuda:
            raise ValueError(f"Expected a single CUDA prefill for {name}")
        rows[name] = tensor[-1].detach().float().cpu().reshape(-1)

    def route(gate, args, out):
        logits = out[0] if isinstance(out, tuple) else out
        save("router", logits)
        weights, ids = sigmoid_bias_topk(logits, gate_bias, 10, 3.16, "score")
        save("experts", ids)
        save("weights", weights)

    def sparse(module, args, out):
        save("sparse", out)
        # Only the in-flight block owns this scratch buffer until the next indexer.
        save("indices", core.topk_indices_buffer[:length])

    def logits(module, args, out):
        if out.shape != (1, 262144) or not out.is_cuda or "logits" in rows:
            raise ValueError("Expected one complete next-token distribution")
        rows["logits"] = out[0].detach().float().cpu()

    # The decoder combines adjacent mixer/FFN operations into one block.
    block = core.layers[3]
    gate_bias = block.mlp.router_biases
    for module, hook in [
        (core.layers[0].self_attn, lambda m, a, out: save("gdp_first", out)),
        (core.layers[-1].self_attn, lambda m, a, out: save("gdp_last", out)),
        (block.self_attn, sparse),
        (block.mlp.gate, route),
        (lm.logits_processor, logits),
    ]:
        handles.append(module.register_forward_hook(hook))


def validate_rows(name, rows, token, ids):
    """Apply the same checks to publisher, portable and decoded float32 rows."""
    if set(rows) != set(WIDTHS):
        raise ValueError(f"Incomplete {name} reference")
    for key, width in WIDTHS.items():
        values = rows[key]
        if len(values) != width or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid {name}/{key} reference")
    logits = rows["logits"]
    if type(token) is not int or token != logits.index(max(logits)):
        raise ValueError("Greedy output differs from raw logits")
    experts, weights = rows["experts"], rows["weights"]
    if (len(set(experts)) != 10 or any(x != int(x) or not 0 <= x < 512 for x in experts)
            or min(weights) < 0 or abs(sum(weights) - 3.16) > 0.00002):
        raise ValueError("Bad expert selection or normalization")
    positions = [x for x in rows["indices"] if x != -1]
    if (len(positions) != min(len(ids), 2048) or len(set(positions)) != len(positions)
            or -1 in rows["indices"][:len(positions)]
            or any(x != int(x) or not 0 <= x < len(ids) for x in positions)):
        raise ValueError("Bad sparse membership or non-causal position")


def record(llm, name, prompt, stream):
    from vllm import SamplingParams

    ids = list(prompt["prompt_token_ids"])
    rows = {}
    handles = []
    try:
        llm.apply_model(lambda model: install(model, len(ids), rows, handles))
        params = SamplingParams(temperature=0, max_tokens=1, detokenize=False)
        (result,) = llm.generate([prompt], params, use_tqdm=False)
    finally:
        for handle in handles:
            handle.remove()
    if not result.finished or result.prompt_token_ids != ids:
        raise ValueError(f"Incomplete or retokenized case {name}")
    (token,) = result.outputs[0].token_ids
    validate_rows(name, {key: values.tolist() for key, values in rows.items()}, token, ids)
    locations = {}
    for key, width in WIDTHS.items():
        values = rows[key]
        locations[key] = {"offset_bytes": stream.tell(), "elements": width}
        stream.write(values.numpy().astype("<f4", copy=False).tobytes())
    return {"name": name, "ids": ids, "greedy_id": token, "rows": locations}


def capture(llm, snapshot, output_dir):
    """Called only by a guarded model-inference-proofs worker after model load."""
    import torch
    import vllm

    snapshot = Path(snapshot).resolve(strict=True)
    config = llm.llm_engine.vllm_config
    if (
        Path(llm.model_config.model).resolve(strict=True) != snapshot
        or Path(llm.model_config.tokenizer).resolve(strict=True) != snapshot
        or vllm.envs.VLLM_ENABLE_V1_MULTIPROCESSING
        or llm.model_config.max_model_len < 2051
        or not llm.model_config.enforce_eager
        or config.parallel_config.world_size != 1
        or config.cache_config.enable_prefix_caching
        or config.scheduler_config.max_num_seqs != 1
        or config.scheduler_config.max_num_batched_tokens < 2050
        or config.speculative_config is not None
    ):
        raise ValueError(
            "Expected one eager publisher worker with fresh, complete prefills"
        )
    evidence = verify_inputs(snapshot, Path(vllm.__file__).parent)
    evidence.update(
        device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        model_dtype=str(llm.model_config.dtype),
        cache_dtype=str(config.cache_config.cache_dtype),
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    binary = output / "rows.f32le"
    with binary.open("xb") as stream:
        evidence["cases"] = [
            record(llm, name, prompt, stream) for name, prompt in prompts(snapshot)
        ]
    names = [case["name"] for case in evidence["cases"]]
    if names != json.loads((DATA / "rules.json").read_bytes())["publisher_cases"]:
        raise ValueError("Incomplete publisher case inventory")
    evidence["rows_sha256"] = digest(binary)
    with (output / "reference.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as manifest:
        json.dump(evidence, manifest, allow_nan=False, indent=2)
        manifest.write("\n")
