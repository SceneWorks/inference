"""Independent scalar cases, using no model code or tensor libraries."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

DATA = Path(__file__).parent
CONFIG = DATA.parents[2] / "contracts/core-llm/src/nemochonk/config/params.json"


def route(moe):
    # sigmoid_bias_topk: bias changes the ranking but not the selected weights.
    count = moe["num_experts"]
    active = moe["num_experts_per_tok"]
    logits = [-5.0] * count
    bias = [0.0] * count
    for i in range(active + 2):
        logits[(17 + i * 37) % count] = 2.0 - i / 4
    # Promote a cold expert and demote the otherwise best one. Tie across K.
    bias[-1], bias[17] = 0.95, -1.0
    logits[17 + 10 * 37] = logits[17 + 9 * 37]
    scores = [1.0 / (1.0 + math.exp(-x)) for x in logits]
    ids = sorted(range(count), key=lambda i: -(scores[i] + bias[i]))[:active]
    scale = moe["routed_scale"] / sum(scores[i] for i in ids)
    return {
        "logits": logits,
        "bias": bias,
        "ids": ids,
        "weights": [scores[i] * scale for i in ids],
    }


def recurrent(gdp):
    # gdp._expand_householder_updates: the first step decays, the last reads.
    # One active row and two coordinates in the publisher's [64,128] state.
    # Use unit basis keys to isolate recurrence from the normalization kernel.
    state = [0.5, -0.25]
    records = []
    for t in range(6):
        query = [0, 1] if t % 2 else [1, 0]
        log_decay = -math.log(2) * (1 + t % 2)
        state = [s * math.exp(log_decay) for s in state]
        steps = []
        for j in range(gdp["num_householder"]):
            column = (j + t) % 2
            key = [0, 1] if column else [1, 0]
            value = ((5 * t + 3 * j) % 9 - 4) / 4
            beta = [0.25, 0.75, 0.5][j]
            state[column] += beta * (value - state[column])
            steps.append({"k": key, "v": value, "beta": beta})
        records.append(
            {
                "q": query,
                "g": log_decay,
                "updates": steps,
                "state": state.copy(),
                "output": sum(a * b for a, b in zip(state, query))
                / math.sqrt(gdp["qk_head_dim"]),
            }
        )
    return {
        "initial_state": [0.5, -0.25],
        "tokens": records,
        "chunks": [[6], [3, 1, 2], [1] * 6],
    }


def sparse(topk):
    # The input is an already reduced indexer score array in request order.
    # Unique integer scores are exactly representable as f32. Hash the sorted
    # membership to avoid imposing an order on the publisher's unsorted top-k.
    scores = [(i * 1531 + 79) % 2053 for i in range(topk + 2)]
    traces = []
    for length in range(topk - 1, topk + 3):
        selected = sorted(range(length), key=scores.__getitem__, reverse=True)[:topk]
        canonical = b"".join(struct.pack("<I", i) for i in sorted(selected))
        traces.append(
            {
                "length": length,
                "selected": len(selected),
                "excluded": sorted(set(range(length)) - set(selected)),
                "sha256": hashlib.sha256(canonical).hexdigest(),
            }
        )
    return {
        "scores": scores,
        "chunks": [[2050], [2047, 1, 1, 1], [1024, 1024, 2]],
        "traces": traces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    params = json.loads(CONFIG.read_bytes())
    result = {
        "params_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "publisher_sha256": hashlib.sha256(
            (DATA / "publisher.json").read_bytes()
        ).hexdigest(),
        "routing": route(params["moe"]),
        "gdp": recurrent(params["gdp"]),
        "sparse": sparse(params["dsa"]["topk"]),
    }
    path = DATA / "math_goldens.json"
    output = (
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    if args.check:
        if path.read_bytes() != output:
            raise SystemExit("Scalar reference changed")
    else:
        path.write_bytes(output)


if __name__ == "__main__":
    main()
