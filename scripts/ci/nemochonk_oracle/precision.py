"""Block quantization in logical (unswizzled) order. No backend kernels."""

import torch
import torch.nn.functional as F


def rms(x, weight, eps=1e-5):
    value = x.float()
    return (
        value * (value.square().mean(-1, keepdim=True) + eps).rsqrt() * weight.float()
    ).bfloat16()


def e4m3(x, group=32, scales=None):
    """Run E4M3FN round-to-nearest with a supplied or dynamic UE8M0 scale."""
    blocks = x.float().unflatten(-1, (-1, group))
    if scales is None:
        # The fused publisher kernels round amax/448 upward to a power of two.
        # Exponent zero encodes the zero-block sentinel. Avoid division by zero.
        raw = blocks.abs().amax(-1) / 448.0
        exponent = ((raw.view(torch.int32) + 0x7FFFFF) >> 23).clamp(0, 254)
        scales = (exponent << 23).view(torch.float32)
    factor = scales.unsqueeze(-1)
    normalized = blocks / torch.where(factor == 0, 1.0, factor)
    packed = normalized.clamp(-448, 448).to(torch.float8_e4m3fn)
    return (packed.float() * factor).flatten(-2).to(x.dtype)


def linear(weights, x, stem):
    """Consolidated BF16 plus qscale_weight triggers both W8 and A8 rounding."""
    w = weights(stem + ".weight")
    scale = stem + ".qscale_weight"
    if scale in weights.locations:
        w = e4m3(w, scales=weights(scale))
        x = e4m3(x)
    return F.linear(x, w)


def expert_weight(weights, stem):
    """Transport MXFP4 stores the first E2M1 lane in the low nibble."""
    packed = weights(stem + ".weight")
    exponent = weights(stem + ".weight_scale")
    # Interpret the UE8M0 exponent as the high bits of the positive fp32 scale.
    scales = (exponent.int() << 23).view(torch.float32)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1)
    if weights.fp4_table is None:
        weights.fp4_table = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=packed.device,
            dtype=torch.float32,
        )
    table = weights.fp4_table
    values = table[codes.long()].reshape(*scales.shape, 32)
    return (values * scales.unsqueeze(-1)).flatten(-2).bfloat16()
