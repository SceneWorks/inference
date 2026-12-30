"""Pixtral image computation from the frozen upstream pixel planes."""

import base64
import zlib

import torch
import torch.nn.functional as F

from .precision import linear, rms


def rotary_grid(height, width, device):
    # Pixtral splits alternating frequencies by axis, then concatenates Y and X.
    freq = 10000.0 ** (
        -torch.arange(0, 128, 2, dtype=torch.float32, device=device) / 128
    )
    y = torch.outer(torch.arange(height, device=device).float(), freq[::2])
    x = torch.outer(torch.arange(width, device=device).float(), freq[1::2])
    theta = torch.cat([y.repeat_interleave(width, dim=0), x.repeat(height, 1)], dim=-1)
    return theta[:, None, :].cos(), theta[:, None, :].sin()


def rotate(x, cosine, sine):
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return (
        torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1)
        .flatten(-2)
        .bfloat16()
    )


def image_features(w, image):
    channels, height, width = image["shape"]
    if channels != 3 or height % 28 or width % 28 or not 0 < max(height, width) <= 1540:
        raise ValueError("Invalid Pixtral grid")
    data = zlib.decompress(base64.b64decode(image["pixels_zlib_base64"], validate=True))
    if len(data) != 4 * channels * height * width:
        raise ValueError("Wrong number of pixels")
    pixels = torch.frombuffer(bytearray(data), dtype=torch.float32).view(
        channels, height, width
    )
    pixels = pixels.to(w.device, dtype=torch.bfloat16)
    emb = F.conv2d(pixels[None], w("vision_encoder.patch_conv.weight"), stride=14)
    h, w_grid = emb.shape[-2:]
    rotation = rotary_grid(h, w_grid, pixels.device)
    x = rms(emb[0].flatten(1).T, w("vision_encoder.ln_pre.weight"))
    for index in range(30):
        path = f"vision_encoder.transformer.layers.{index}"
        normed = rms(x, w(path + ".attention_norm.weight"))
        q, k, v = [
            linear(w, normed, path + ".attention.w" + suffix).reshape(-1, 16, 128)
            for suffix in "qkv"
        ]
        q = rotate(q, *rotation)
        k = rotate(k, *rotation)
        scores = (
            torch.bmm(q.transpose(0, 1).float(), k.permute(1, 2, 0).float()) / 128**0.5
        )
        mixed = torch.bmm(scores.softmax(-1).bfloat16(), v.transpose(0, 1))
        x = x + linear(w, mixed.transpose(0, 1).flatten(1), path + ".attention.wo")
        x_normed = rms(x, w(path + ".ffn_norm.weight"))
        ffn = path + ".feed_forward"
        gate = F.silu(linear(w, x_normed, ffn + ".w1"))
        x = x + linear(w, gate * linear(w, x_normed, ffn + ".w3"), ffn + ".w2")

    # Publisher patch merger uses F.unfold (channels before the four neighbors).
    x = rms(x, w("pre_mm_projector_norm.weight"))
    grid = x.T.reshape(1, 2048, h, w_grid)
    patches = F.unfold(grid, kernel_size=2, stride=2)[0].T
    merged = linear(w, patches, "patch_merger.merging_layer")
    projected = linear(w, merged, "vision_language_adapter.w_in")
    return linear(
        w, F.gelu(projected, approximate="tanh"), "vision_language_adapter.w_out"
    )


def embeddings(w, cases):
    ids = [token for case in cases for token in case["ids"]]
    # The input embedding is a row lookup; keep the LM head and the rest of
    # the vocabulary off the GPU until their own use.
    unique = sorted(set(ids))
    remap = {token: slot for slot, token in enumerate(unique)}
    table = torch.cat([w("tok_embeddings.weight", i, i + 1) for i in unique])
    hidden = table[torch.tensor([remap[i] for i in ids], device=w.device)]
    images = [image_features(w, im) for case in cases for im in case["images"]]
    if images:
        positions = [pos for pos, token in enumerate(ids) if token == 10]
        features = torch.cat(images)
        if len(positions) != features.size(0):
            raise ValueError("Image embeddings differ from the frozen marker count")
        hidden[positions] = features
    return hidden
