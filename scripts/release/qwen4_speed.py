#!/usr/bin/env python3
"""Decode speed of Qwen4-35B-A3B against Qwen3.8-27B on describer requests (SW-7385, acceptance test 3).

``matrix`` prints the document for the ``decode_bench_matrix`` input of ``real-weights.yml``, profile
``decode-speedups-bench`` (``--lane cuda``) or ``decode-speedups-bench-mlx`` (``--lane mlx``)::

    python3 scripts/release/qwen4_speed.py matrix --lane mlx --tier q8 \\
        --qwen4 hub:<org>/<name>@<revision>/q8 > matrix.json
    gh workflow run real-weights.yml --ref <branch> \\
        -f profile=decode-speedups-bench-mlx -f decode_bench_matrix="$(cat matrix.json)"

One matrix is one tier: the two models at that tier as SceneWorks ships them, each decoding the
``describer_json`` prompts as a describe job does (JSON constraint, temperature 0.4, thinking off)
without speculation, with ``auto``, and with the MTP head and the block draft at their recommended
and at their largest depth. Qwen3.8 also runs its other block draft, DSpine.

``verdict`` reads the downloaded artifact directories of any number of those runs. Per backend and
tier it compares the mean decode rate of Qwen4 with ``auto``, which is what a request gets, with the
fastest setting of Qwen3.8, and exits 1 unless Qwen4 is faster everywhere and every row finished. It
says which storage each model was on.

Qwen4 reads its n-gram table from its files while it decodes, and the hub folder of the Macs is a network
share, so its row of an ``mlx`` matrix runs from a copy on the runner's disk. Qwen3.8 is in memory once loaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import local_snapshot  # noqa: E402
from scripts.release import speculative_bench_campaign as campaign  # noqa: E402

TIERS = ("q4", "q8", "bf16")
QWEN4_OFFICIAL = "hub:Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"
QWEN4_DFLASH2 = "hub:RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
# The pins of SceneWorks' `vision_describe_qwen3_8_27b` catalog entry.
QWEN38 = {
    "mlx": "hub:SceneWorks/qwen3.8-27b-abliterated-mlx@310a42a672353c6465a69a243a2b8339320ec991",
    "cuda": "hub:SceneWorks/qwen3.8-27b-abliterated-candle@f76e0088020724953fd129a0004fa78bd9fee8cc",
}
QWEN38_BF16 = "hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@739e3c5b89849f6c238ce1e5b70008612ae42cdd"
QWEN38_DFLASH2 = "hub:SceneWorks/qwen3.8-27b-dflash2@9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9"
QWEN38_DSPINE = "hub:SceneWorks/qwen3.8-27b-dspine-b16@8e450d7faf38238b64580163a7d3dd7e44af759d"
#: The memory cap of an MLX row: the weights on the device, rounded up to a GiB, plus 20 for the draft,
#: the caches and the buffers the allocator keeps.
MEMORY_CAP_GIB = {"qwen4": {"q4": 41, "q8": 57, "bf16": 88}, "qwen38": {"q4": 37, "q8": 48, "bf16": 72}}
MTP, BLOCK = ([{"proposer": proposer, "depth": depth, "verify": "linear"} for depth in ("recommended", "max")]
              for proposer in ("mtp", "block_draft"))


def matrix(lane: str, tier: str, qwen4: str, draft: str, process_repeats: int) -> dict[str, Any]:
    def row(name: str, model: str, snapshot: str, draft: str, options: list[Any]) -> dict[str, Any]:
        mac = {"memory_cap_gib": MEMORY_CAP_GIB[model][tier]} if lane == "mlx" else {}
        if lane == "mlx" and model == "qwen4":
            mac["local_copy"] = True
        return {
            "id": f"{name}-{tier}", "model": model, "snapshot": snapshot, "draft": draft, "runs": ["epic"],
            "process_repeats": process_repeats, "prompt_set": "describer_json", "constraint": "json",
            "sampling": {"temperature": 0.4, "top_p": 0.9}, "thinking": "off", "options": options, **mac,
        }

    qwen38 = QWEN38_BF16 if tier == "bf16" else f"{QWEN38[lane]}/{tier}-full"
    return {
        **({"runner": "cv-validation"} if lane == "mlx" else {}),
        "rows": [
            row("qwen4", "qwen4", qwen4, draft, ["off", "auto", *MTP, *BLOCK]),
            row("qwen38", "qwen38", qwen38, QWEN38_DFLASH2, ["off", "auto", *MTP, *BLOCK]),
            row("qwen38-dspine", "qwen38", qwen38, QWEN38_DSPINE, ["off", *BLOCK]),
        ],
    }


def verdict(directories: list[Path]) -> dict[str, Any]:
    report = campaign.paths_report(directories)
    rates: dict[tuple[str, str], dict[str, dict[str, list[float]]]] = {}
    storages: dict[tuple[str, str], dict[str, set[str]]] = {}
    problems = report["refusals"] + [f"not finished: {item}" for item in report["incomplete"]]
    for entry in report["entries"]:
        rate = entry["measurement"]["decode_tok_s"]
        if rate is None:
            continue
        path, asked = entry["path"], entry["requested"]
        if isinstance(asked, dict) and entry["ran"] != asked["proposer"]:
            problems.append(f"{entry['row']} {entry['prompt_id']}: {path} ran {entry['ran']}: "
                            f"{'; '.join(entry['fallbacks']) or 'no reason given'}")
            continue
        key = entry["group"]["backend"], entry["row"].rsplit("-", 1)[1]
        storages.setdefault(key, {}).setdefault(entry["group"]["model"], set()).add(
            local_snapshot.described(entry.get("storage")))
        rates.setdefault(key, {}).setdefault(entry["group"]["model"], {}).setdefault(path, []).append(rate)
    comparisons = []
    for (backend, tier), models in sorted(rates.items()):
        means = {model: {path: sum(v) / len(v) for path, v in paths.items()} for model, paths in models.items()}
        comparison: dict[str, Any] = {"backend": backend, "tier": tier, "mean_decode_tok_s": means,
                                      "storage": {model: sorted(read) for model, read in storages[backend, tier].items()}}
        if "auto" in means.get("qwen4", {}) and means.get("qwen38"):
            best = max(means["qwen38"], key=means["qwen38"].get)
            comparison |= {"qwen38_best": best, "ratio": means["qwen4"]["auto"] / means["qwen38"][best]}
        else:
            problems.append(f"{backend} {tier}: no rate for Qwen4 with auto, or none for Qwen3.8")
        comparisons.append(comparison)
    return {"passed": bool(comparisons) and not problems and all(c["ratio"] > 1 for c in comparisons),
            "comparisons": comparisons, "problems": problems}


def markdown(result: dict[str, Any]) -> str:
    lines = [f"## Qwen4 against Qwen3.8 on describer requests: {'PASS' if result['passed'] else 'FAIL'}"]
    for item in result["comparisons"]:
        lines += ["", f"### {item['backend']}, {item['tier']}", ""]
        if "ratio" in item:
            lines += [f"Qwen4 with `auto` decodes at {item['ratio']:.2f} times the rate of Qwen3.8 with "
                      f"`{item['qwen38_best']}`.", ""]
        lines += [f"- {name} storage: {'; '.join(item['storage'][model])}"
                  for model, name in (("qwen4", "Qwen4"), ("qwen38", "Qwen3.8")) if model in item["storage"]] + [""]
        lines += ["| setting | Qwen4 tok/s | Qwen3.8 tok/s |", "|---|---|---|"]
        means = item["mean_decode_tok_s"]
        for path in sorted({path for paths in means.values() for path in paths}):
            cells = [f"{means[m][path]:.1f}" if path in means.get(m, {}) else "-" for m in ("qwen4", "qwen38")]
            lines.append(f"| {path} | {' | '.join(cells)} |")
    lines += ["", *(f"- {problem}" for problem in result["problems"])] if result["problems"] else []
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("matrix")
    command.add_argument("--lane", choices=("cuda", "mlx"), required=True)
    command.add_argument("--tier", choices=TIERS, required=True)
    command.add_argument("--qwen4", help="the prepared snapshot of a q4 or q8 tier, as the matrix names one "
                                         "(hub:<org>/<name>@<revision>[/<folder>] or an absolute path)")
    command.add_argument("--draft", default=QWEN4_DFLASH2, help="Qwen4's DFlash2 draft")
    command.add_argument("--process-repeats", type=int, default=1)
    command = commands.add_parser("verdict")
    command.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "matrix":
        if args.tier != "bf16" and not args.qwen4:
            parser.error("--qwen4 is required for a q4 or q8 tier")
        print(json.dumps(matrix(args.lane, args.tier, args.qwen4 or QWEN4_OFFICIAL, args.draft,
                                args.process_repeats), separators=(",", ":")))
        return 0
    result = verdict(args.directories)
    sys.stdout.reconfigure(encoding="utf-8")
    print(markdown(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
