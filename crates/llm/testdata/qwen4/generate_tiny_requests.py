# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "pillow==13.0.0",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers @ https://github.com/huggingface/transformers/archive/5851118fecbd61de76032e0b50c5e8dd4ba4b16e.tar.gz",
# ]
# ///
"""Generate an image request and a video request to the tiny Qwen4 checkpoint (SW-7377).

Writes, next to this file:

* `tiny_tokenizer.json`: the published pre-tokenizer over a vocabulary of single characters that fits
  the tiny model, with Qwen4's control tokens at the ids the tiny config gives them.
* `tiny_requests.safetensors`: the pictures, the prompt and transformers' float32 logits.

The pictures go through transformers' own image and video processors, and are sized so that neither
resizes them. The prompts are written out here as `chat_goldens.json` shows the format.

    uv run crates/llm/testdata/qwen4/generate_tiny_requests.py

Run it by hand, after `generate_tiny_checkpoint.py`; it reads the checkpoint that script wrote.

| tensor | shape | what it is |
| --- | --- | --- |
| `{case}.frames` | `[F, height, width, 3]` | RGB8; one frame for the image |
| `{case}.input_ids` | `[T]` | the prompt, with one placeholder per merged patch |
| `{case}.logits` | `[T, 256]` | the whole prompt in one call |
| `{case}.greedy` | `[16]` | the most likely token, 16 times over |
"""

import json

import torch
from generate_tiny_checkpoint import EOS, IMAGE, OUT, TINY, VIDEO, VISION_END, VISION_START, model_inputs
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import Qwen2VLImageProcessor, Qwen3VLVideoProcessor, Qwen4MoeForConditionalGeneration

CONTROL = {
    "<|im_start|>": 240,
    "<|im_end|>": 241,
    "<tool_call>": 242,
    "</tool_call>": 243,
    "<think>": 244,
    "</think>": 245,
    "<|endoftext|>": EOS,
    "<|vision_start|>": VISION_START,
    "<|vision_end|>": VISION_END,
    "<|image_pad|>": IMAGE,
    "<|video_pad|>": VIDEO,
}
PATCHES = {"patch_size": 4, "temporal_patch_size": 2, "merge_size": 2}


def tokenizer():
    published = json.loads((OUT / "tokenizer.json").read_text())
    single = [chr(c) for c in range(0x21, 0x7F)] + ["Ġ", "Ċ"]
    vocab = {token: i for i, token in enumerate(single)}
    # The model can produce any id, so each one decodes to something.
    taken = set(CONTROL.values())
    vocab |= {f"<{i}>": i for i in range(len(single), 256) if i not in taken}
    published["model"] |= {"vocab": vocab | CONTROL, "merges": []}
    published["added_tokens"] = [
        token | {"id": CONTROL[token["content"]]}
        for token in published["added_tokens"]
        if token["content"] in CONTROL
    ]
    text = json.dumps(published, ensure_ascii=False, separators=(",", ":"))
    (OUT / "tiny_tokenizer.json").write_text(text + "\n")
    return Tokenizer.from_str(text)


def prompt(content):
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def picture(height, width, shift):
    rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    channels = [7 * columns + 31 * shift, 5 * rows + 2 * columns, 3 * rows * (shift + 1)]
    return (torch.stack(channels, -1) % 256).to(torch.uint8)


def image_request():
    frames = picture(32, 40, 10)[None]
    processor = Qwen2VLImageProcessor(
        **PATCHES, size={"shortest_edge": 64, "longest_edge": 1 << 24}, image_mean=[0.5] * 3, image_std=[0.5] * 3
    )
    out = processor(images=[frames[0].permute(2, 0, 1)], return_tensors="pt")
    grid = out["image_grid_thw"][0]
    pads = "<|image_pad|>" * (int(grid.prod()) // 4)
    text = f"Describe <|vision_start|>{pads}<|vision_end|> in two words."
    return frames, text, out["pixel_values"], grid


def video_request():
    frames = torch.stack([picture(32, 32, shift) for shift in range(9, 13)])
    # The published pixel bounds.
    processor = Qwen3VLVideoProcessor(
        **PATCHES, size={"shortest_edge": 4096, "longest_edge": 25165824}, image_mean=[0.5] * 3, image_std=[0.5] * 3
    )
    out = processor(videos=[frames.permute(0, 3, 1, 2)], do_sample_frames=False, return_tensors="pt")
    grid = out["video_grid_thw"][0]
    pads = "<|video_pad|>" * (int(grid[1:].prod()) // 4)
    # Half a second apart: the first two frames average 0.25 seconds, the last two 1.25.
    marked = "".join(f"<{t:.1f} seconds><|vision_start|>{pads}<|vision_end|>" for t in (0.25, 1.25))
    return frames, f"<|vision_start|>{marked}<|vision_end|>What changes?", out["pixel_values_videos"], grid


REWORD = "change the question or the picture"


def check_steady(name, model, logits, expected):
    """Two attention groups can score so close that rounding decides which one is kept, and that moves
    logits by far more than rounding does. No other implementation can match such a prompt."""
    text = model.model.language_model
    worst = 0.0
    for seed in range(16):
        noise = torch.Generator().manual_seed(seed)

        def disturb(_module, args, kwargs):
            embeds = kwargs["inputs_embeds"]
            kwargs["inputs_embeds"] = embeds + 1e-6 * torch.randn(embeds.shape, generator=noise)
            return args, kwargs

        hook = text.register_forward_pre_hook(disturb, with_kwargs=True)
        worst = max(worst, (logits() - expected).abs().max().item())
        hook.remove()
    print(f"{name}: changing the embeddings by 1e-6 moves a logit by at most {worst:.1e}")
    if worst > 3e-4:
        raise SystemExit(f"{name}: the attention's choice of groups is too close to call; {REWORD}")


@torch.no_grad()
def main():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    encoder = tokenizer()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        TINY, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tensors = {}
    for name, (frames, text, pixels, grid) in {"image": image_request(), "video": video_request()}.items():
        ids = torch.tensor(encoder.encode(prompt(text), add_special_tokens=False).ids)

        def logits(ids):
            case = {"input_ids": ids, "pixel_values": pixels, "grid_thw": grid}
            return model(**model_inputs(case), use_cache=False).logits[0]

        expected, reply = logits(ids), ids
        check_steady(name, model, lambda: logits(ids), expected)
        for _ in range(16):
            best = logits(reply)[-1].topk(2)
            token = best.indices[:1]
            if int(token) in CONTROL.values() or best.values[0] - best.values[1] < 0.01:
                raise SystemExit(f"{name}: a control token or a close call in the reply; {REWORD}")
            reply = torch.cat([reply, token])
        greedy = reply[len(ids) :]
        print(name, grid.tolist(), len(ids), "tokens;", encoder.decode(greedy.tolist(), skip_special_tokens=False))
        tensors |= {
            f"{name}.frames": frames,
            f"{name}.input_ids": ids,
            f"{name}.logits": expected.contiguous(),
            f"{name}.greedy": greedy.contiguous(),
        }
    save_file(tensors, OUT / "tiny_requests.safetensors")


if __name__ == "__main__":
    main()
