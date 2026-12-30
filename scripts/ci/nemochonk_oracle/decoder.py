"""Wide streams and the two feed-forward paths of the publisher's ML5 trunk."""

import torch
import torch.nn.functional as F

from .mixers import delta_product, sparse_mqa
from .precision import e4m3, expert_weight, linear, rms


def mix(streams, logit):
    weights = logit.float().sigmoid().to(streams.dtype)
    return (streams.float() * weights.float()[None, :, None]).sum(1).bfloat16()


def read(w, streams, path):
    x = mix(streams, w(path + "_connection.reader.read_logit"))
    return rms(x, w(path + "_norm.weight"))


def write(w, streams, update, path):
    writer = path + "_connection.writer."
    write_gate = 2 * w(writer + "write_logit").float().sigmoid()
    keep = 1 - 0.1 * (-w(writer + "discount.retention_logit").float()).sigmoid()
    return (
        streams.float() * keep[:, None] + update.float()[:, None] * write_gate[:, None]
    ).bfloat16()


def activation(x):
    clamped = (16 * torch.tanh(x.float() / 16)).bfloat16()
    return F.relu(clamped).square()


def feed_forward(w, x, path):
    return linear(w, activation(linear(w, x, path + ".w1")), path + ".w2")


def route(w, x, path):
    logits = F.linear(x.float(), w(path + ".gate.weight").float())
    scores = logits.sigmoid()
    ranking = scores + w(path + ".router_biases")
    # Stable descending order gives the smaller expert number a tied position.
    ids = ranking.argsort(dim=-1, descending=True, stable=True)[:, :10]
    selected = scores.gather(1, ids)
    weights = selected / selected.sum(-1, keepdim=True) * 3.16
    return logits, ids, weights


def experts(w, path, latent, ids, weights):
    """Sort dispatches once and unpack only the two matrices of one live expert."""
    assignments = ids.flatten()
    order = assignments.argsort(stable=True)
    counts = assignments.bincount(minlength=512).tolist()
    dispatched = latent.index_select(0, order // ids.size(1))
    results = torch.empty_like(dispatched)
    cursor = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        prefix = f"{path}.experts.{expert}."
        batch = dispatched.narrow(0, cursor, count)
        projected = F.linear(e4m3(batch), expert_weight(w, prefix + "w1"))
        y = F.linear(e4m3(activation(projected)), expert_weight(w, prefix + "w2"))
        results.index_copy_(0, order.narrow(0, cursor, count), y)
        cursor += count
    # Reduce in selection order without concurrent additions into a token slot.
    selected = results.view(*ids.shape, latent.shape[1])
    return (weights.unsqueeze(-1) * selected.float()).sum(1).bfloat16()


def moe(w, path, shortcut, normed_ffn):
    logits, ids, weights = route(w, shortcut, path)
    latent = linear(w, shortcut, path + ".routed_expert_down_proj")
    hidden = experts(w, path, latent, ids, weights)
    hidden = rms(hidden, w(path + ".routed_expert_norm.weight"))
    routed = linear(w, hidden, path + ".routed_expert_up_proj")
    shared = feed_forward(w, normed_ffn, path + ".shared_experts")
    return routed.float() + shared.float(), (logits, ids, weights)


def prefill(w, config, hidden, lengths, endpoints):
    """All shorter long-context prompts are literal prefixes of one causal pass."""
    rows = {}
    streams = hidden[:, None].expand(-1, 3, -1)
    pattern = config["hybrid_layer_pattern"]
    for index, symbol in enumerate(pattern):
        if symbol not in "M*":
            continue
        path = f"layers.{index}"
        attention = path + ".attention"
        x = read(w, streams, attention)
        if symbol == "M":
            update = delta_product(w, x, attention, lengths)
            if index == 0 or index == pattern.rindex("M"):
                key = "gdp_first" if index == 0 else "gdp_last"
                rows[key] = update[endpoints]
        else:
            update, indices = sparse_mqa(w, x, attention, lengths, endpoints)
            if index == pattern.index("*"):
                rows["sparse"] = update[endpoints]
                rows["indices"] = indices
        # Both shortcut branches consume a read of the pre-mixer streams.
        ffn = pattern[index + 1]
        if ffn == "E":
            shortcut = mix(streams, w(path + ".shortcut_moe_reader.read_logit"))
            shortcut = rms(shortcut, w(path + ".shortcut_moe_pre_norm.weight"))
        streams = write(w, streams, update, attention)
        if ffn == "-":
            dense = f"layers.{index + 1}.ffn"
            update = feed_forward(w, read(w, streams, dense), dense + ".ffn")
        elif ffn == "E":
            dense = path + ".ffn"
            update, binding = moe(w, path, shortcut, read(w, streams, dense))
            if index == pattern.index("*"):
                for name, tensor in zip(
                    ("router", "experts", "weights"), binding, strict=True
                ):
                    rows[name] = tensor[endpoints]
        else:
            continue
        streams = write(w, streams, update, dense)
    final = mix(streams[endpoints], w("wide_residual_readout.read_logit"))
    x = rms(final, w("norm.weight")).float()
    # Accumulate the publisher's FP32 unembedding in contiguous vocabulary slices.
    rows["logits"] = torch.cat(
        [
            F.linear(x, w("output.weight", start, start + 16384).float())
            for start in range(0, config["vocab_size"], 16384)
        ],
        dim=1,
    )
    return rows
