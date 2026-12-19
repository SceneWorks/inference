"""Kolors IP-Adapter-Plus golden — reference for the image-conditioning parity (sc-3098).

`Kwai-Kolors/Kolors-IP-Adapter-Plus` = CLIP-ViT-L/14-336 image tower → the IP-Adapter "plus"
Resampler (`image_proj.*`, 16×2048 tokens) → decoupled cross-attention. This dumps the two
torch-checkable components so the Rust port can isolate each:

 - `pixels` — the CLIP-preprocessed reference image (NHWC [1,336,336,3]): shortest-side bicubic
   resize to 336, center-crop, `[0,255]→[0,1]`, CLIP mean/std (the `CLIPImageProcessor` recipe,
   done manually to avoid the torchvision dep). The Rust `preprocess_clip_image_sized(.,336)` must
   reproduce it.
 - `penultimate` — transformers `CLIPVisionModelWithProjection` `hidden_states[-2]` ([1,577,1024]),
   the input the Resampler consumes. The Rust `ClipVisionEncoder::penultimate` must match.
 - `tokens` — the Resampler output ([1,16,2048]) from a faithful torch port of the Tencent
   IP-Adapter `Resampler` (dim 2048, depth 4, dim_head 64, heads 12 — pinned by the on-disk shapes),
   loaded from the checkpoint's `image_proj.*`. The Rust `Resampler::forward(penultimate)` must match.

Also bundles `image` (raw u8 reference, f32 [0,1] [H,W,3]) for the Rust preprocess check.

Run in a CPU reference environment: python tools/dump_kolors_ip_adapter_golden.py
Output: mlx-gen-kolors/tests/fixtures/kolors_ip_adapter_golden.safetensors
"""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage
from safetensors import safe_open
from safetensors.torch import save_file

from _paths import fixture, hf_hub_cache

from transformers import CLIPVisionModelWithProjection

H = W = 512
CROP = 336
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def snapshot() -> Path:
    base = hf_hub_cache() / "models--Kwai-Kolors--Kolors-IP-Adapter-Plus" / "snapshots"
    revision = "5c72aa86cd8d9d23ff406d293c5473820e09e1d9"
    root = base / revision
    for file in ("image_encoder/model.safetensors", "ip_adapter_plus_general.safetensors"):
        if not (root / file).is_file():
            raise SystemExit(f"Provision Kwai-Kolors/Kolors-IP-Adapter-Plus@{revision}: missing {file}")
    return root


# ---- the Tencent IP-Adapter "plus" Resampler (faithful port; the layout mlx-gen-sdxl reuses) ----
def reshape_tensor(x, heads):
    bs, length, _ = x.shape
    return x.view(bs, length, heads, -1).transpose(1, 2)


class PerceiverAttention(nn.Module):
    def __init__(self, dim, dim_head, heads):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner = dim_head * heads
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_kv = nn.Linear(dim, inner * 2, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x, latents):
        x = self.norm1(x)
        latents = self.norm2(latents)
        b, l, _ = latents.shape
        q = self.to_q(latents)
        kv = self.to_kv(torch.cat((x, latents), dim=-2))
        k, v = kv.chunk(2, dim=-1)
        q, k, v = (reshape_tensor(t, self.heads) for t in (q, k, v))
        scale = 1.0 / math.sqrt(math.sqrt(self.dim_head))
        weight = (q * scale) @ (k * scale).transpose(-2, -1)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = weight @ v
        out = out.transpose(1, 2).reshape(b, l, -1)
        return self.to_out(out)


def feed_forward(dim, mult=4):
    inner = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim), nn.Linear(dim, inner, bias=False), nn.GELU(), nn.Linear(inner, dim, bias=False)
    )


class Resampler(nn.Module):
    def __init__(self, dim, depth, dim_head, heads, num_queries, embedding_dim, output_dim, ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.zeros(1, num_queries, dim))
        self.proj_in = nn.Linear(embedding_dim, dim)
        self.proj_out = nn.Linear(dim, output_dim)
        self.norm_out = nn.LayerNorm(output_dim)
        self.layers = nn.ModuleList(
            [nn.ModuleList([PerceiverAttention(dim, dim_head, heads), feed_forward(dim, ff_mult)]) for _ in range(depth)]
        )

    def forward(self, x):
        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
        return self.norm_out(self.proj_out(latents))


def make_ref_pixels() -> np.ndarray:
    """A deterministic 512² RGB reference image (uint8)."""
    yy, xx = np.mgrid[0:H, 0:W]
    r = (xx * 255 // (W - 1)).astype(np.uint8)
    g = (yy * 255 // (H - 1)).astype(np.uint8)
    b = ((xx ^ yy) % 256).astype(np.uint8)
    img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    img[160:352, 160:352] = np.array([40, 200, 220], dtype=np.uint8)
    return img


def clip_preprocess(pixels: np.ndarray) -> np.ndarray:
    """CLIPImageProcessor: shortest-side bicubic→336, center-crop 336, /255, CLIP mean/std → NCHW."""
    pil = PILImage.fromarray(pixels, "RGB")
    iw, ih = pil.size
    scale = CROP / min(iw, ih)
    rw, rh = max(round(iw * scale), CROP), max(round(ih * scale), CROP)
    pil = pil.resize((rw, rh), PILImage.BICUBIC)
    left, top = (rw - CROP) // 2, (rh - CROP) // 2
    pil = pil.crop((left, top, left + CROP, top + CROP))
    arr = np.asarray(pil).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD  # HWC
    return arr.transpose(2, 0, 1)[None]  # NCHW [1,3,336,336]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(fixture('mlx-gen-kolors/tests/fixtures/kolors_ip_adapter_golden.safetensors')))
    args = parser.parse_args()
    torch.set_num_threads(2)
    snap = snapshot()
    pixels = make_ref_pixels()
    nchw = clip_preprocess(pixels)

    enc, loading = CLIPVisionModelWithProjection.from_pretrained(
        snap / "image_encoder", torch_dtype=torch.float32, local_files_only=True,
        output_loading_info=True,
    )
    for kind in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(kind):
            raise ValueError(f"vision checkpoint {kind}: {loading[kind]}")
    enc.eval()
    out = enc(torch.tensor(nchw), output_hidden_states=True)
    penultimate = out.hidden_states[-2]  # [1,577,1024]

    # Load only the Resampler tensors. The separately learned cross-attention tensors do
    # not participate in the component reference.
    ip_path = snap / "ip_adapter_plus_general.safetensors"
    with safe_open(ip_path, framework="pt", device="cpu") as source:
        image_proj = {
            key.removeprefix("image_proj."): source.get_tensor(key)
            for key in source.keys() if key.startswith("image_proj.")
        }
    resampler = Resampler(
        dim=2048, depth=4, dim_head=64, heads=12, num_queries=16, embedding_dim=1024, output_dim=2048
    ).to(torch.float32)
    resampler.load_state_dict(image_proj, strict=True)
    resampler.eval()
    tokens = resampler(penultimate.float())  # [1,16,2048]

    tensors = {
        "image": torch.from_numpy(pixels.astype(np.float32) / 255.0),
        "pixels": torch.from_numpy(nchw).permute(0, 2, 3, 1).contiguous(),
        "penultimate": penultimate.detach().cpu().contiguous(),
        "tokens": tokens.detach().cpu().contiguous(),
    }
    meta = {
        "crop": str(CROP), "h": str(H), "w": str(W),
        "reference": "Kwai-Kolors/Kolors-IP-Adapter-Plus@5c72aa86cd8d9d23ff406d293c5473820e09e1d9",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.output, metadata=meta)
    print(f"wrote {args.output}")
    print(f"  penultimate {tuple(tensors['penultimate'].shape)} tokens {tuple(tensors['tokens'].shape)}")


if __name__ == "__main__":
    main()
