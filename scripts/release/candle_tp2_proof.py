#!/usr/bin/env python3
"""Driver for the dispatch-only 2-GPU Candle/CUDA TP=2 real-weight proof (`SW-7362`).

Two subcommands mirror `scripts/release/qwen4_acceptance.py`:

* ``plan --output <dir>`` validates ``CANDLE_TP2_REQUEST`` (reusing `real-weights.yml`'s
  `qwen4_request` JSON input carrier so the workflow stays within GitHub's 25-input cap),
  resolves pinned ``hub:<org>/<name>@<40-hex>[/<subfolder>]`` snapshots under
  ``MODEL_PROOF_HUB_ROOT`` (or explicit absolute directories), and writes ``<dir>/plan.json``
  with ``"asset_setup": "hub-snapshots"`` and ``"hub_snapshots"`` for
  ``scripts/ci/stage_pinned_hub_snapshots.py``.
* ``run --output <dir>`` reads ``<dir>/plan.json``, acquires the host-global per-card GPU locks
  (``<UUID>.lock`` in the host-global folder ``_gpu_lock_dir`` names) for BOTH physical GPUs in
  deterministic ascending ``(uuid, index)`` order with bounded wait/retry, and executes
  ``crates/llm/candle-llm/tests/qwen35_tp2_proof.rs`` with ``--features cuda,model-inference-proof``
  under ``CUDA_VISIBLE_DEVICES=0,1`` and ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, releasing both locks
  cleanly in ``finally``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import file_lock  # noqa: E402
from scripts.release import speculative_bench_campaign, veda_cuda_guard  # noqa: E402

REQUEST_ENV = "CANDLE_TP2_REQUEST"

# Default pinned Hub snapshots (staged under MODEL_PROOF_HUB_ROOT by stage_pinned_hub_snapshots.py).
DEFAULT_QWEN38_27B_SNAPSHOT = (
    "hub:huihui-ai/Huihui-Qwen3.8-27B-abliterated@739e3c5b89849f6c238ce1e5b70008612ae42cdd"
)
DEFAULT_QWEN38_DRAFT_SNAPSHOT = (
    "hub:SceneWorks/qwen3.8-27b-dflash2@9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9"
)
DEFAULT_QWEN4_SNAPSHOT = (
    "hub:SceneWorks/qwen4-35b-a3b-heretic-candle@9a1d3dffbce02341d25fde2cd36f4ce930945864/bf16"
)

ALLOWED_KEYS = {
    "qwen38_27b_snapshot",
    "qwen4_snapshot",
    "draft_snapshot",
    "decode_tokens",
    "min_scaling",
    "run_qwen38_27b",
    "run_qwen4",
    "tp_transport",
    "gpu_wait_seconds",
    "min_free_mib",
}

ALLOWED_TRANSPORTS = frozenset({"auto", "p2p", "pinned", "nccl"})

DEFAULT_GPU_WAIT_SECONDS = 3600.0
DEFAULT_GPU_POLL_SECONDS = 15.0
# Minimum free VRAM (high_card_mib, low_card_mib) required before starting a 2-GPU TP=2 proof so
# transient desktop workloads on WDDM cannot force shared-RAM paging during TP=1 or TP=2 phases.
DEFAULT_QWEN38_MIN_FREE_MIB = (66 * 1024, 38 * 1024)
DEFAULT_QWEN4_MIN_FREE_MIB = (80 * 1024, 48 * 1024)


class RequestError(ValueError):
    """The dispatched TP=2 proof request is malformed or unsupported."""


def _absolute(path: str) -> bool:
    return bool(re.match(r"^(/|[A-Za-z]:[\\/])", path))


def parse_request(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RequestError(f"{REQUEST_ENV} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise RequestError(f"{REQUEST_ENV} must be a JSON object")
    unknown = sorted(set(data) - ALLOWED_KEYS)
    if unknown:
        raise RequestError(
            f"{REQUEST_ENV} has unsupported keys: {unknown}; allowed: {sorted(ALLOWED_KEYS)}"
        )
    return data


def _resolve_spec(
    raw_value: Any,
    environ: dict[str, str],
    label: str,
    *,
    optional: bool = False,
) -> tuple[str | None, dict[str, str] | None]:
    if raw_value is None:
        if optional:
            return None, None
        raise RequestError(f"{label} must be a hub: pin or an absolute directory, got null")
    if not isinstance(raw_value, str):
        raise RequestError(f"{label} must be a string, got {type(raw_value).__name__}")
    value = raw_value.strip()
    if not value:
        if optional:
            return None, None
        raise RequestError(f"{label} must not be empty")
    if any(ord(c) < 32 for c in value):
        raise RequestError(f"{label} must be a one-line string")
    try:
        pin = speculative_bench_campaign.hub_pin(value, environ, label)
    except speculative_bench_campaign.MatrixError as error:
        raise RequestError(str(error)) from error
    if pin is not None:
        return pin
    if not _absolute(value):
        raise RequestError(
            f"{label} must be a hub:<org>/<name>@<40-hex>[/<subfolder>] pin or an absolute "
            f"directory, got {value!r}"
        )
    return value, None


def build_plan(environ: dict[str, str]) -> dict[str, Any]:
    """Validate ``CANDLE_TP2_REQUEST`` and construct the ``plan.json`` document.

    Emits ``"asset_setup": "hub-snapshots"`` and ``"hub_snapshots"`` whenever any selected model
    or draft uses a ``hub:`` pin so ``scripts/ci/stage_pinned_hub_snapshots.py`` can stage them
    into ``MODEL_PROOF_HUB_ROOT``.
    """
    req = parse_request(environ.get(REQUEST_ENV, ""))

    run_qwen38 = req.get("run_qwen38_27b", True)
    run_qwen4 = req.get("run_qwen4", False)
    if type(run_qwen38) is not bool:
        raise RequestError("run_qwen38_27b must be a boolean")
    if type(run_qwen4) is not bool:
        raise RequestError("run_qwen4 must be a boolean")
    if not run_qwen38 and not run_qwen4:
        raise RequestError("At least one of `run_qwen38_27b` or `run_qwen4` must be true")

    options: dict[str, Any] = {}
    if "decode_tokens" in req:
        val = req["decode_tokens"]
        if type(val) is not int or val <= 0:
            raise RequestError("decode_tokens must be a positive integer")
        options["decode_tokens"] = val
    if "min_scaling" in req:
        val = req["min_scaling"]
        if type(val) not in (int, float) or val <= 0:
            raise RequestError("min_scaling must be a positive number")
        options["min_scaling"] = float(val)
    if "tp_transport" in req:
        val = req["tp_transport"]
        if not isinstance(val, str) or val.strip().lower() not in ALLOWED_TRANSPORTS:
            raise RequestError(
                f"tp_transport must be one of {sorted(ALLOWED_TRANSPORTS)}, got {val!r}"
            )
        options["tp_transport"] = val.strip().lower()
    if "gpu_wait_seconds" in req:
        val = req["gpu_wait_seconds"]
        if type(val) not in (int, float) or val <= 0:
            raise RequestError("gpu_wait_seconds must be a positive number")
        options["gpu_wait_seconds"] = float(val)
    if "min_free_mib" in req:
        val = req["min_free_mib"]
        if (
            not isinstance(val, list)
            or len(val) != 2
            or any(type(v) is not int or v < 0 for v in val)
        ):
            raise RequestError(
                "min_free_mib must be a 2-element array of non-negative integers [high_mib, low_mib]"
            )
        options["min_free_mib"] = [max(val[0], val[1]), min(val[0], val[1])]

    snapshots: dict[str, str] = {}
    hub_snapshots: dict[str, dict[str, str]] = {}

    if run_qwen38:
        q38_raw = (
            req["qwen38_27b_snapshot"]
            if "qwen38_27b_snapshot" in req
            else (
                environ.get("CANDLE_TP2_DEFAULT_QWEN38_27B_SNAPSHOT", "").strip()
                or DEFAULT_QWEN38_27B_SNAPSHOT
            )
        )
        q38_path, q38_pin = _resolve_spec(q38_raw, environ, "qwen38_27b_snapshot")
        assert q38_path is not None
        snapshots["CANDLE_TP2_QWEN38_27B_SNAPSHOT"] = q38_path
        if q38_pin is not None:
            hub_snapshots["CANDLE_TP2_QWEN38_27B_SNAPSHOT"] = q38_pin

        draft_raw = (
            req["draft_snapshot"]
            if "draft_snapshot" in req
            else DEFAULT_QWEN38_DRAFT_SNAPSHOT
        )
        draft_path, draft_pin = _resolve_spec(
            draft_raw, environ, "draft_snapshot", optional=True
        )
        if draft_path is not None:
            snapshots["CANDLE_TP2_DRAFT_SNAPSHOT"] = draft_path
        if draft_pin is not None:
            hub_snapshots["CANDLE_TP2_DRAFT_SNAPSHOT"] = draft_pin

    if run_qwen4:
        q4_raw = (
            req["qwen4_snapshot"]
            if "qwen4_snapshot" in req
            else (
                environ.get("CANDLE_TP2_DEFAULT_QWEN4_SNAPSHOT", "").strip()
                or DEFAULT_QWEN4_SNAPSHOT
            )
        )
        q4_path, q4_pin = _resolve_spec(q4_raw, environ, "qwen4_snapshot")
        assert q4_path is not None
        snapshots["CANDLE_TP2_QWEN4_SNAPSHOT"] = q4_path
        if q4_pin is not None:
            hub_snapshots["CANDLE_TP2_QWEN4_SNAPSHOT"] = q4_pin

    document: dict[str, Any] = {
        "run_qwen38_27b": run_qwen38,
        "run_qwen4": run_qwen4,
        "snapshots": snapshots,
        "options": options,
    }
    if hub_snapshots:
        document["asset_setup"] = "hub-snapshots"
        document["hub_snapshots"] = hub_snapshots
    return document


def _gpu_lock_dir(environ: dict[str, str], lock_dir: Path | None = None) -> Path:
    if lock_dir is not None:
        return lock_dir
    public = environ.get("PUBLIC", "").strip()
    if not public:
        raise RuntimeError(
            "PUBLIC environment variable is required to locate the host-global GPU lock directory "
            "(%PUBLIC%\\SceneWorks\\gpu-locks)"  # dev-host: allow-path host-global GPU lock folder shared with veda_cuda_guard.py; every holder must use the same path
        )
    return Path(public) / "SceneWorks" / "gpu-locks"


def _release_locks(handles: list[Any], *, is_windows: bool | None = None) -> None:
    for handle in reversed(handles):
        try:
            file_lock.unlock_handle(handle, is_windows=is_windows)
        except OSError:
            pass
        finally:
            try:
                handle.close()
            except OSError:
                pass


@contextmanager
def claim_two_gpus(
    out_dir: Path,
    environ: dict[str, str],
    *,
    wait_seconds: float = DEFAULT_GPU_WAIT_SECONDS,
    poll_seconds: float = DEFAULT_GPU_POLL_SECONDS,
    min_free_mib: tuple[int, int] | None = None,
    lock_dir: Path | None = None,
    inventory_fn: Callable[[Path | None, str, float | None], tuple[list[dict], list[list[str]]]]
    | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    is_windows: bool | None = None,
):
    """Acquire host-global per-card UUID locks for BOTH physical GPUs in deterministic ascending
    ``(uuid, index)`` order, with bounded wait/retry, atomic rollback on partial contention, and
    optional free-VRAM admission gating.

    Uses the exact same ``<UUID>.lock`` 1-byte OS lock (in ``_gpu_lock_dir``) as
    ``scripts/release/veda_cuda_guard.py`` so single-GPU jobs on ``MICHAEL-TRX50`` cannot collide
    with a 2-GPU TP=2 run.
    """
    locks_root = _gpu_lock_dir(environ, lock_dir)
    locks_root.mkdir(parents=True, exist_ok=True)
    reader = inventory_fn or veda_cuda_guard.inventory
    deadline = monotonic() + wait_seconds
    attempt = 0
    required_free: tuple[int, int] | None = None
    if min_free_mib is not None:
        a, b = int(min_free_mib[0]), int(min_free_mib[1])
        required_free = (max(a, b), min(a, b))

    while True:
        attempt += 1
        try:
            devices, processes = reader(out_dir, "tp2-admission", deadline)
        except (RuntimeError, TimeoutError, subprocess.TimeoutExpired) as error:
            if monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for dual-GPU inventory after {wait_seconds:.0f}s: {error}"
                ) from error
            print(f"waiting for dual-GPU inventory (attempt {attempt}): {error}", flush=True)
            sleep(poll_seconds)
            continue

        if len(devices) < 2:
            raise RuntimeError(
                f"2-GPU TP=2 proof requires at least 2 physical CUDA GPUs, found {len(devices)}"
            )

        selected = sorted(devices, key=lambda d: d["index"])[:2]
        # Deterministic ascending (uuid, index) lock order prevents AB/BA deadlock across runners.
        ordered = sorted(selected, key=lambda d: (str(d["uuid"]), int(d["index"])))

        acquired: list[Any] = []
        contended_uuid: str | None = None
        try:
            for dev in ordered:
                lock_path = locks_root / f'{dev["uuid"]}.lock'
                handle = lock_path.open("a+b")
                try:
                    if handle.seek(0, 2) == 0:
                        handle.write(b"0")
                        handle.flush()
                    if not file_lock.try_lock_handle(handle, is_windows=is_windows):
                        handle.close()
                        contended_uuid = str(dev["uuid"])
                        break
                except BaseException:
                    handle.close()
                    raise
                acquired.append(handle)
        except BaseException:
            _release_locks(acquired, is_windows=is_windows)
            raise

        if contended_uuid is not None:
            # Release any already-acquired lock immediately so we never hold 1 GPU while waiting
            # for the other (prevents both deadlock and single-GPU job starvation).
            _release_locks(acquired, is_windows=is_windows)
            if monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {wait_seconds:.0f}s waiting for dual-GPU locks "
                    f"(contended on {contended_uuid}; needed {[d['uuid'] for d in ordered]})"
                )
            print(
                f"waiting for both physical GPUs ({[d['uuid'] for d in ordered]}); "
                f"{contended_uuid} is held by another CI job (attempt {attempt})",
                flush=True,
            )
            sleep(poll_seconds)
            continue

        if required_free is not None:
            need_high, need_low = required_free
            sorted_free = sorted((int(d.get("free_mib") or 0) for d in selected), reverse=True)
            if sorted_free[0] < need_high or sorted_free[1] < need_low:
                # Release both locks immediately while waiting for transient desktop VRAM to clear.
                _release_locks(acquired, is_windows=is_windows)
                actual = ", ".join(
                    f"gpu{d['index']}={d.get('free_mib')} MiB" for d in selected
                )
                if monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out after {wait_seconds:.0f}s waiting for dual-GPU free VRAM "
                        f"(have {actual}; required >= ({need_high}, {need_low}) MiB)"
                    )
                print(
                    f"waiting for dual-GPU free VRAM (have {actual}; "
                    f"required >= ({need_high}, {need_low}) MiB; attempt {attempt})",
                    flush=True,
                )
                sleep(poll_seconds)
                continue
            # Ensure visible CUDA ordinal 0 has >= need_high free VRAM for the TP=1 reference phase.
            if int(selected[0].get("free_mib") or 0) < need_high:
                selected = [selected[1], selected[0]]

        claim: dict[str, Any] = {
            "mechanism": "existing PUBLIC/SceneWorks/gpu-locks UUID lock (dual-GPU ascending order)",
            "lock_dir": str(locks_root),
            "lock_order_uuids": [str(d["uuid"]) for d in ordered],
            "selected_gpus": [
                {
                    "index": int(d["index"]),
                    "uuid": str(d["uuid"]),
                    "name": str(d.get("name", "")),
                    "total_mib": d.get("total_mib"),
                    "free_mib": d.get("free_mib"),
                }
                for d in selected
            ],
            "processes_at_claim": processes,
            "attempts": attempt,
        }
        if required_free is not None:
            claim["min_free_mib"] = list(required_free)
        (out_dir / "tp2-gpu-claim.json").write_text(
            json.dumps(claim, indent=2) + "\n", encoding="utf-8"
        )
        try:
            yield claim
        finally:
            _release_locks(acquired, is_windows=is_windows)
        return


def _verify_snapshot_dir(env_name: str, plan_path: str, environ: dict[str, str]) -> str:
    candidate = (environ.get(env_name, "").strip() or plan_path).strip()
    if not candidate:
        raise RuntimeError(f"Missing resolved snapshot directory for {env_name}")
    path = Path(candidate)
    if not path.is_dir():
        raise RuntimeError(f"Snapshot directory for {env_name} does not exist: {path}")
    return str(path)


_LIBTEST_SUMMARY_RE = re.compile(
    r"test result:\s+ok\.\s+(?P<passed>\d+)\s+passed;\s+(?P<failed>\d+)\s+failed;"
    r"\s+(?P<ignored>\d+)\s+ignored;"
)


def validate_proof_output(
    test_name: str,
    lines: list[str],
    *,
    report_path: Path | None = None,
    expected_backend: str = "candle-cuda",
) -> dict[str, Any]:
    """Enforce the manual model-proof contract on a `qwen35_tp2_proof` child's output."""
    summaries = []
    body_count = 0
    observed_devices: set[str] = set()
    missing_prereqs: list[str] = []
    expected_body = f"MODEL_INFERENCE_BODY_COMPLETED {test_name}"
    device_prefix = f"MODEL_INFERENCE_DEVICE {test_name} "
    missing_prefix = f"MODEL_INFERENCE_PREREQUISITE_MISSING {test_name}"

    for raw in lines:
        line = raw.strip()
        m = _LIBTEST_SUMMARY_RE.search(line)
        if m:
            summaries.append(
                (int(m.group("passed")), int(m.group("failed")), int(m.group("ignored")))
            )
        if line == expected_body:
            body_count += 1
        elif line.startswith(device_prefix):
            backend = line[len(device_prefix) :].strip()
            if backend:
                observed_devices.add(backend)
        elif line.startswith(missing_prefix):
            missing_prereqs.append(line)

    if missing_prereqs:
        raise SystemExit(
            f"TP=2 proof `{test_name}` reported missing prerequisite: {missing_prereqs[0]}"
        )
    if len(summaries) != 1 or summaries[0] != (1, 0, 0):
        raise SystemExit(
            f"TP=2 proof `{test_name}` expected exactly one libtest summary `(1 passed, 0 failed, 0 ignored)`, got {summaries!r}"
        )
    if body_count != 1:
        raise SystemExit(
            f"TP=2 proof `{test_name}` expected exactly one `{expected_body}` marker, got {body_count}"
        )
    if expected_backend not in observed_devices:
        raise SystemExit(
            f"TP=2 proof `{test_name}` did not observe expected device `{expected_backend}` "
            f"(observed={sorted(observed_devices)!r})"
        )
    if report_path is not None:
        if not report_path.is_file():
            raise SystemExit(
                f"TP=2 proof `{test_name}` did not write required report JSON at {report_path}"
            )
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(
                f"TP=2 proof `{test_name}` wrote invalid JSON report at {report_path}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or not payload:
            raise SystemExit(
                f"TP=2 proof `{test_name}` wrote empty/non-object JSON report at {report_path}"
            )

    return {
        "passed": 1,
        "body_count": body_count,
        "observed_devices": sorted(observed_devices),
    }


def run_test(
    test_name: str,
    env: dict[str, str],
    log_path: Path,
    *,
    report_path: Path | None = None,
) -> dict[str, Any]:
    child_env = env.copy()
    child_env["MODEL_INFERENCE_CASE_FQN"] = test_name
    cmd = [
        "cargo",
        "test",
        "--locked",
        "--release",
        "-p",
        "candle-llm",
        "--features",
        "cuda,model-inference-proof",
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
    captured_lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            captured_lines.append(line)
            log_file.write(line)
            log_file.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
        returncode = proc.wait()
    if returncode != 0:
        raise SystemExit(f"TP=2 proof test `{test_name}` failed with exit code {returncode}")
    return validate_proof_output(test_name, captured_lines, report_path=report_path)


def cmd_plan(out_dir: Path, environ: dict[str, str]) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_doc = build_plan(environ)
    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan_doc, indent=2), flush=True)
    return 0


def cmd_run(out_dir: Path, environ: dict[str, str]) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "plan.json"
    if plan_path.is_file():
        plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        plan_doc = build_plan(environ)
        plan_path.write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")

    run_qwen38 = bool(plan_doc.get("run_qwen38_27b", True))
    run_qwen4 = bool(plan_doc.get("run_qwen4", False))
    plan_snapshots: dict[str, str] = plan_doc.get("snapshots", {})
    options: dict[str, Any] = plan_doc.get("options", {})
    wait_seconds = float(options.get("gpu_wait_seconds", DEFAULT_GPU_WAIT_SECONDS))
    if "min_free_mib" in options:
        raw_min = options["min_free_mib"]
        min_free_mib = (int(raw_min[0]), int(raw_min[1]))
    else:
        min_free_mib = DEFAULT_QWEN4_MIN_FREE_MIB if run_qwen4 else DEFAULT_QWEN38_MIN_FREE_MIB

    verified_snapshots = {
        env_name: _verify_snapshot_dir(env_name, path, environ)
        for env_name, path in plan_snapshots.items()
    }

    with claim_two_gpus(
        out_dir, environ, wait_seconds=wait_seconds, min_free_mib=min_free_mib
    ) as claim:
        visible = ",".join(str(gpu["index"]) for gpu in claim["selected_gpus"])
        base_env = environ.copy()
        base_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        base_env["CUDA_VISIBLE_DEVICES"] = visible
        if "decode_tokens" in options:
            base_env["CANDLE_TP2_DECODE_TOKENS"] = str(int(options["decode_tokens"]))
        if "min_scaling" in options:
            base_env["CANDLE_TP2_MIN_SCALING"] = str(float(options["min_scaling"]))
        if "tp_transport" in options:
            base_env["CANDLE_LLM_TP_TRANSPORT"] = str(options["tp_transport"])
        if "CANDLE_TP2_DRAFT_SNAPSHOT" in verified_snapshots:
            base_env["CANDLE_TP2_DRAFT_SNAPSHOT"] = verified_snapshots["CANDLE_TP2_DRAFT_SNAPSHOT"]

        summary: dict[str, Any] = {
            "cuda_visible_devices": visible,
            "claimed_gpus": claim["selected_gpus"],
            "lock_order_uuids": claim["lock_order_uuids"],
            "tests": [],
        }

        if run_qwen38:
            report_path = out_dir / "qwen38_27b_tp2_proof.json"
            env = base_env.copy()
            env["CANDLE_TP2_QWEN38_27B_SNAPSHOT"] = verified_snapshots[
                "CANDLE_TP2_QWEN38_27B_SNAPSHOT"
            ]
            env["CANDLE_TP2_PROOF_OUT"] = str(report_path)
            proof_evidence = run_test(
                "qwen38_27b_bf16_tp2_parity_speculative_and_scaling",
                env,
                out_dir / "qwen38_27b_tp2_proof.log",
                report_path=report_path,
            )
            summary["tests"].append(
                {
                    "name": "qwen38_27b_bf16_tp2_parity_speculative_and_scaling",
                    "report": str(report_path),
                    "proof_evidence": proof_evidence,
                }
            )

        if run_qwen4:
            report_path = out_dir / "qwen4_35b_a3b_tp2_proof.json"
            env = base_env.copy()
            env["CANDLE_TP2_QWEN4_SNAPSHOT"] = verified_snapshots["CANDLE_TP2_QWEN4_SNAPSHOT"]
            env["CANDLE_TP2_QWEN4_PROOF_OUT"] = str(report_path)
            proof_evidence = run_test(
                "qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs",
                env,
                out_dir / "qwen4_35b_a3b_tp2_proof.log",
                report_path=report_path,
            )
            summary["tests"].append(
                {
                    "name": "qwen4_35b_a3b_bf16_tp2_parity_speculative_and_graphs",
                    "report": str(report_path),
                    "proof_evidence": proof_evidence,
                }
            )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_plan = subparsers.add_parser("plan", help="Validate request and emit plan.json")
    p_plan.add_argument("--output", required=True, help="Evidence output directory")

    p_run = subparsers.add_parser("run", help="Acquire dual-GPU locks and run TP=2 proof tests")
    p_run.add_argument("--output", required=True, help="Evidence output directory")

    args = parser.parse_args(argv)
    out_dir = Path(args.output)
    environ = dict(os.environ)

    try:
        if args.command == "plan":
            return cmd_plan(out_dir, environ)
        if args.command == "run":
            return cmd_run(out_dir, environ)
        raise RequestError(f"Unsupported command: {args.command}")
    except (RequestError, RuntimeError, TimeoutError) as error:
        print(f"candle_tp2_proof rejected: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
