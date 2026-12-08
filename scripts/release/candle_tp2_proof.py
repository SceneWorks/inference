#!/usr/bin/env python3
"""Driver for the dispatch-only 2-GPU Candle/CUDA TP=2 real-weight proof (`SW-7362`).

Validates the JSON request passed via `CANDLE_TP2_REQUEST` (reusing `real-weights.yml`'s
`qwen4_request` JSON input carrier so the workflow stays within GitHub's 25-input cap),
resolves snapshot directories, and executes `crates/llm/candle-llm/tests/qwen35_tp2_proof.rs`
under `CUDA_VISIBLE_DEVICES=0,1` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ALLOWED_KEYS = {
    "qwen38_27b_snapshot",
    "qwen4_snapshot",
    "draft_snapshot",
    "decode_tokens",
    "min_scaling",
    "run_qwen38_27b",
    "run_qwen4",
    "tp_transport",
}


def parse_request(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise SystemExit("CANDLE_TP2_REQUEST must be a JSON object")
    unknown = sorted(set(data) - ALLOWED_KEYS)
    if unknown:
        raise SystemExit(
            f"CANDLE_TP2_REQUEST has unsupported keys: {unknown}; allowed: {sorted(ALLOWED_KEYS)}"
        )
    return data


def resolve_snapshot(explicit: str, env_fallback: str, label: str) -> str:
    candidate = (explicit or os.environ.get(env_fallback, "")).strip()
    if not candidate:
        raise SystemExit(
            f"Missing snapshot path for {label}: set `{label}` in JSON request or `{env_fallback}`"
        )
    path = Path(candidate)
    if not path.is_dir():
        raise SystemExit(f"Snapshot directory for {label} does not exist: {path}")
    return str(path)


def run_test(test_name: str, env: dict[str, str], log_path: Path) -> None:
    cmd = [
        "cargo",
        "test",
        "--locked",
        "--release",
        "-p",
        "candle-llm",
        "--features",
        "cuda",
        "--test",
        "qwen35_tp2_proof",
        test_name,
        "--",
        "--exact",
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]
    print(f"+ {' '.join(cmd)}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        log_file.write(proc.stdout)
        sys.stdout.write(proc.stdout)
        sys.stdout.flush()
    if proc.returncode != 0:
        raise SystemExit(f"TP=2 proof test `{test_name}` failed with exit code {proc.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Evidence output directory")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    req = parse_request(os.environ.get("CANDLE_TP2_REQUEST", ""))
    run_qwen38 = bool(req.get("run_qwen38_27b", True))
    run_qwen4 = bool(req.get("run_qwen4", False))
    if not run_qwen38 and not run_qwen4:
        raise SystemExit("At least one of `run_qwen38_27b` or `run_qwen4` must be true")

    base_env = os.environ.copy()
    base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    base_env["CUDA_VISIBLE_DEVICES"] = "0,1"
    if "decode_tokens" in req:
        base_env["CANDLE_TP2_DECODE_TOKENS"] = str(int(req["decode_tokens"]))
    if "min_scaling" in req:
        base_env["CANDLE_TP2_MIN_SCALING"] = str(float(req["min_scaling"]))
    if req.get("draft_snapshot"):
        base_env["CANDLE_TP2_DRAFT_SNAPSHOT"] = str(req["draft_snapshot"])
    if req.get("tp_transport"):
        base_env["CANDLE_LLM_TP_TRANSPORT"] = str(req["tp_transport"])

    summary: dict[str, object] = {
        "cuda_visible_devices": base_env["CUDA_VISIBLE_DEVICES"],
        "tests": [],
    }

    if run_qwen38:
        snap = resolve_snapshot(
            str(req.get("qwen38_27b_snapshot", "")),
            "CANDLE_TP2_DEFAULT_QWEN38_27B_SNAPSHOT",
            "qwen38_27b_snapshot",
        )
        report_path = out_dir / "qwen38_27b_tp2_proof.json"
        env = base_env.copy()
        env["CANDLE_TP2_QWEN38_27B_SNAPSHOT"] = snap
        env["CANDLE_TP2_PROOF_OUT"] = str(report_path)
        run_test(
            "qwen38_27b_bf16_tp2_parity_speculative_and_scaling",
            env,
            out_dir / "qwen38_27b_tp2_proof.log",
        )
        summary["tests"].append(
            {
                "name": "qwen38_27b_bf16_tp2_parity_speculative_and_scaling",
                "report": str(report_path),
            }
        )

    if run_qwen4:
        snap = resolve_snapshot(
            str(req.get("qwen4_snapshot", "")),
            "CANDLE_TP2_DEFAULT_QWEN4_SNAPSHOT",
            "qwen4_snapshot",
        )
        report_path = out_dir / "qwen4_35b_a3b_tp2_proof.json"
        env = base_env.copy()
        env["CANDLE_TP2_QWEN4_SNAPSHOT"] = snap
        env["CANDLE_TP2_QWEN4_PROOF_OUT"] = str(report_path)
        run_test(
            "qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs",
            env,
            out_dir / "qwen4_35b_a3b_tp2_proof.log",
        )
        summary["tests"].append(
            {
                "name": "qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs",
                "report": str(report_path),
            }
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
