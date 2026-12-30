"""Portable ML5 Householder recurrence, DSA selection and non-positional MQA."""

import math

import torch
import torch.nn.functional as F

from .precision import e4m3, linear, rms


def delta_scan(q, keys, values, log_decay, beta):
    """Solve the causal delta-rule updates in FP32, in blocks of 16 tokens.

    For normalized keys and initial state S, the innovation at expanded step i
    is beta_i (v_i - k_i^T exp(g_i) S - sum_{j<i} exp(g_i-g_j) k_i^T k_j r_j).
    g is cumulative within this block. The strictly lower terms move to the
    left of the triangular solve. Only the third update reads the query.
    """
    t, heads, steps, width = keys.shape
    state = keys.new_zeros((heads, width, values.size(-1)), dtype=torch.float32)
    output = []
    for start in range(0, t, 16):
        end = min(start + 16, t)
        query = q[start:end].transpose(0, 1).float() / math.sqrt(width)
        key = keys[start:end].transpose(0, 1).flatten(1, 2).float()
        value = values[start:end].transpose(0, 1).flatten(1, 2).float()
        rate = beta[start:end].transpose(0, 1).flatten(1, 2).unsqueeze(-1)
        g = log_decay[start:end].T.cumsum(1).repeat_interleave(steps, dim=1)
        relative = (g[:, :, None] - g[:, None, :]).clamp_max(0).exp()
        pair = torch.bmm(key, key.transpose(1, 2))
        lower = (rate * pair * relative).tril(-1)
        residual = value - torch.bmm(key, state) * g.exp().unsqueeze(-1)
        innovation = torch.linalg.solve_triangular(
            lower, rate * residual, upper=False, unitriangular=True
        )
        end_steps = slice(steps - 1, None, steps)
        scores = torch.bmm(query, key.transpose(1, 2))
        scores = scores * relative[:, end_steps]
        # A token's row i reads steps 0 through (i+1)*steps-1 inclusively.
        col = torch.arange(key.size(1), device=key.device)
        row = torch.arange(end - start, device=key.device)
        scores = scores.masked_fill(col[None] >= (row[:, None] + 1) * steps, 0)
        base = torch.bmm(query, state) * g[:, end_steps].exp().unsqueeze(-1)
        output.append((base + torch.bmm(scores, innovation)).transpose(0, 1))
        tail = (g[:, -1:] - g).exp().unsqueeze(-1)
        state = state * g[:, -1:, None].exp() + torch.bmm(
            key.transpose(1, 2), tail * innovation
        )
    return torch.cat(output, 0).bfloat16()


def delta_product(w, x, path, lengths):
    qkv = []
    for name in ("q", "k", "v"):
        projected = linear(w, x, path + ".w" + name)
        kernels = w(f"{path}.{name}_conv1d.weight").float().unsqueeze(1)
        # The width-four FIR and the delta state both restart at request boundaries.
        mixed = []
        for part in projected.split(lengths):
            result = F.conv1d(
                part.T.float().unsqueeze(0), kernels, padding=3, groups=len(kernels)
            )
            mixed.append(F.silu(result[0, :, : len(part)].T).bfloat16())
        qkv.append(torch.cat(mixed))
    q, k, v = qkv
    q = q.reshape(-1, 24, 128)
    k = k.reshape(-1, 24, 3, 128)
    v = v.reshape(-1, 24, 3, 64)
    q = q.float() * (q.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    k = k.float() * (k.float().square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    beta = linear(w, x, path + ".w_beta").reshape(-1, 24, 3).float().sigmoid()
    dt = linear(w, x, path + ".w_decay").float() + w(path + ".decay.dt_bias").float()
    g = -w(path + ".decay.A_log").float().exp() * F.softplus(dt)
    sequences = zip(*(a.split(lengths) for a in (q, k, v, g, beta)), strict=True)
    output = torch.cat([delta_scan(*part) for part in sequences])
    gate = linear(w, x, path + ".wo_gate").float().reshape_as(output)
    # mamba2 applies the gate before normalizing independent value heads.
    gated = output.float() * F.silu(gate)
    o = rms(gated, w(path + ".o_norm.weight").reshape(24, 64))
    return linear(w, o.flatten(1), path + ".wo")


def index_positions(w, x, path, limit):
    # The score head reads the same unnormalized input as Wk.
    def normalized(y, name):
        key = path + "." + name
        return F.layer_norm(
            y.float(),
            (y.shape[-1],),
            w(key + ".weight").float(),
            w(key + ".bias").float(),
            eps=1e-6,
        ).bfloat16()

    query = linear(w, normalized(x, "q_input_norm"), path + ".wq_b").view(-1, 4, 128)
    key = normalized(linear(w, x, path + ".wk"), "k_norm")
    factors = linear(w, x, path + ".weights_proj").float() / math.sqrt(128 * 4)
    scores = torch.matmul(e4m3(query, 128).float(), e4m3(key, 128).float().T)
    ranked = (scores.relu() * factors.unsqueeze(-1)).sum(1)
    positions = torch.arange(len(x), device=x.device)
    ranked.masked_fill_(positions[None] > positions[:, None], -torch.inf)
    # A packed batch can cross the index budget before an earlier observed
    # prefix does. Keep masked future slots at the tail of each recorded row.
    chosen = ranked.topk(min(len(x), limit), dim=1, sorted=True)
    return chosen.indices.masked_fill(~chosen.values.isfinite(), -1)


def sparse_mqa(w, x, path, lengths, endpoints):
    q = linear(w, x, path + ".wq").view(-1, 16, 256)
    k = e4m3(linear(w, x, path + ".wk"), 128)
    v = e4m3(linear(w, x, path + ".wv"), 128)
    outputs, selections = [], []
    start = 0
    for length in lengths:
        span = slice(start, start + length)
        indices = index_positions(w, x[span], path + ".indexer", 2048)
        # The largest guarded input is 2,050, so masking a dense score matrix
        # with the exact sparse membership avoids a repeated KV gather per head.
        mask = torch.zeros((length, length + 1), dtype=torch.bool, device=x.device)
        mask.scatter_(1, indices.masked_fill(indices < 0, length), True)
        scores = torch.matmul(q[span].transpose(0, 1).float(), k[span].float().T) / 16
        probs = scores.masked_fill(~mask[:, :length], -torch.inf).softmax(-1).bfloat16()
        outputs.append((probs @ v[span]).transpose(0, 1).flatten(1))
        selected = (
            endpoints[(endpoints >= start) & (endpoints < start + length)] - start
        )
        selections.append(
            F.pad(indices[selected], (0, 2048 - indices.shape[1]), value=-1)
        )
        start += length
    return linear(w, torch.cat(outputs), path + ".wo"), torch.cat(selections)
