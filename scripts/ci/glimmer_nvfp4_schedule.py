"""Diagnostic-only changes of independent CUDA row scheduling (no model equation changes)."""
from contextlib import contextmanager
import struct


def static_first(stop, window):
    """Candle StepKvCache retains W-1 plus the admitted 256-row prefill block.

    The chronological view can include masked positions before the first
    legal key, even for a one-token query. Keep that physical reduction width.
    """
    return max(0, stop - (window - 1 + 256)) if window else 0


def causal_prefixes(torch, q, k, v, positions, window, lengths, *, static_attention=False):
    """The reference causal attention equation over the observed native query chunks."""
    tokens, heads, dim = q.shape
    if tokens != sum(lengths):
        raise ValueError('wrong chunked attention geometry')
    kv = k.shape[1]
    out = torch.empty_like(q)
    start = 0
    for rows in lengths:
        stop = start + rows
        if static_attention:
            # Candle attend_llm_gqa flattens groups then query rows.
            first = static_first(stop, window)
            query = q[start:stop].transpose(0, 1).contiguous()
            key = k[first:stop].transpose(0, 1).contiguous()
            value = v[first:stop].transpose(0, 1).contiguous()
        else:
            first = max(0, start + 1 - window) if window else 0
            query = q[start:stop].reshape(rows, kv, heads // kv, dim).transpose(0, 1)
            key = k[first:stop].transpose(0, 1)
            value = v[first:stop].transpose(0, 1)
        query = query.reshape(kv, -1, dim).float()
        key = key.float()
        scores = torch.bmm(query, key.transpose(1, 2)).mul_(dim ** -0.5)
        delta = positions[start:stop, None] - positions[None, first:stop]
        blocked = delta < 0
        if window:
            blocked |= delta >= window
        if static_attention:
            scores.view(kv, heads // kv, rows, stop - first).masked_fill_(blocked[None, None], -1e30)
        else:
            scores.view(kv, rows, heads // kv, stop - first).masked_fill_(blocked[None, :, None, :], -float('inf'))
        result = torch.bmm(scores.softmax(-1), value.float())
        if static_attention:
            out[start:stop] = result.view(heads, rows, dim).transpose(0, 1)
        else:
            out[start:stop] = result.view(kv, rows, heads // kv, dim).transpose(0, 1).reshape(rows, heads, dim)
        start = stop
    return out.flatten(1)


@contextmanager
def chunked_reference(module, lengths, predictors, *, static_attention=False):
    """Reuse the stored-weight/reference formulas; change only their row scheduling.

    Linear row tiles reuse exactly the same decoded weight matrix. The final
    predictor head runs once per token as in the native last-logit entry point.
    This context only runs in the explicit, guarded independent diagnostic.
    """
    torch = module.torch
    original_linear = module.F.linear
    original_rms = module.rms
    original_attention = module.causal_attention

    def split(value):
        count = value.shape[0]
        if count == sum(lengths):
            return value.split(lengths, dim=0)
        if count == predictors:
            return value.split(1, dim=0)
        raise ValueError('foreign independent operand row geometry')

    def linear(value, weight, bias=None):
        return torch.cat([original_linear(part, weight, bias) for part in split(value)], dim=0)

    def rms(value, eps, weight=None, offset=0):
        return torch.cat([original_rms(part, eps, weight, offset) for part in split(value)], dim=0)

    def attention(query, key, value, positions, window):
        return causal_prefixes(torch, query, key, value, positions, window, lengths,
                               static_attention=static_attention)

    try:
        module.F.linear = linear
        module.rms = rms
        module.causal_attention = attention
        yield
    finally:
        module.F.linear = original_linear
        module.rms = original_rms
        module.causal_attention = original_attention


def warp_sum(values):
    """Pairwise CUDA lane-zero sum for 32 lane partials."""
    for half in (16, 8, 4, 2, 1):
        values = values[..., :half] + values[..., half:2 * half]
    return values[..., 0]


def vendor_sum(torch, squares):
    """Source-derived candle reduce.cu FP32 strided RMS accumulation."""
    rows, width = squares.shape
    block = 1024 if width >= 1024 else 32
    partial = torch.zeros((rows, block), device=squares.device, dtype=torch.float32)
    for start in range(0, width, block):
        part = squares[:, start:start + block]
        partial[:, :part.shape[1]] += part
    warps = warp_sum(partial.reshape(rows, block // 32, 32))
    return warp_sum(warps) if block > 32 else warps[:, 0]


def vector_sum(torch, squares):
    """PyTorch 2.11 full-schema contiguous FP32 mean reduction order.

    For these exact width/row geometries one warp handles a row, with four
    independent accumulators for contiguous vector loads and a decreasing
    shuffle-down combination. The probe is confined to those geometries.
    """
    rows, width = squares.shape
    if width not in (128, 6656) or rows < 215:
        raise ValueError('unsupported full-schema mean reduction geometry')
    vectors = squares.reshape(rows, width // 4, 4)
    partial = torch.zeros((rows, 32, 4), device=squares.device, dtype=torch.float32)
    for start in range(0, width // 4, 32):
        part = vectors[:, start:start + 32]
        partial[:, :part.shape[1], :] += part
    combined = partial[:, :, 0] + partial[:, :, 1] + partial[:, :, 2] + partial[:, :, 3]
    return warp_sum(combined)


def rms_reductions(torch, value, weight, eps, width):
    """Compare the actual source-level mean orders on captured BF16 inputs.

    The BF16 squares are exactly representable in FP32 before accumulation.
    Use a tensor divisor for true division (not scalar reciprocal rewriting)
    and separately model the reference's rounded per-width mean multiplier.
    These are diagnostic reconstructions, not native intermediate receipts.
    """
    x = value.float().reshape(-1, width)
    squares = x.square()
    native_sum = vendor_sum(torch, squares)
    full_sum = vector_sum(torch, squares)
    inv = struct.unpack('<f', struct.pack('<f', 1. / width))[0]
    mean_div = native_sum / torch.full_like(native_sum, width)
    mean_mul = native_sum * inv
    mean_vector = full_sum * inv

    def normalized(mean):
        result = x * torch.rsqrt(mean.unsqueeze(-1) + eps)
        if weight is not None:
            result *= weight.float() + 1
        return result.to(value.dtype)

    return dict(vendor=normalized(mean_div), vendor_mean_mul=normalized(mean_mul),
                vector=normalized(mean_vector), mean_div=mean_div, mean_mul=mean_mul,
                vendor_sum=native_sum, vector_sum=full_sum)
