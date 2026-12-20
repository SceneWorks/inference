"""One reviewed, expiring WDDM desktop-context exception for the YuE2 CUDA controls.

The artifact is a pinned owner-window receipt, not a process-name allowlist. A
fresh probe must still establish the same process and device, zero sampled
engine activity, and no rise in its device residency. Missing data refuses.
"""
from __future__ import annotations

import base64
import csv
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import model_proof_cuda_primitives as primitives

RUN_ID = "37145909196"
BASELINE_ENGINE_SHA = "4127a675fc8575555e029e01b7f6867488880a8f"
BASELINE_CONTROL_SHA = "e538120368ac279cc42176c44f9d88fa5af9c9b4"
BASELINE_DIGEST = "d67f8d2c7cd79040bbe48ada71e6e27722237a3316bf622e69808ca341f77a2c"
BASELINE_RUNNER = "cuda-windows"
WINDOW = timedelta(hours=12)
# The owner approved these limits for the process-free GPU0 route. NVML memory
# utilization measures traffic; memory.used is separately bounded by capacity.
EMPTY_GPU0_PERCENT_LIMIT = 5
# Default (shared-host/shared-gpu1) admission on GPU1: this much free memory plus the
# quiet-card window of veda_cuda_guard.stable_window. Foreign actors never refuse.
SHARED_GPU1_MIN_FREE_MIB = 16 * 1024
SHARED_GPU1_UUID = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe"
SHARED_GPU1_PCI = "00000000:C1:00.0"


def require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(why)


class SharedGpu1NotAdmissible(RuntimeError):
    """Valid selected-card evidence that is not admissible now (free memory or quiet window)."""


def cuda_guard():
    """The hash-pinned vendored guard: its stable_window holds the shared quiet-card thresholds."""
    return primitives.component("veda_cuda_guard.py", primitives.GUARD_SHA)


def shared_gpu1_refusal(window: list[dict]) -> str | None:
    """Default GPU1 admission over one chronological sampling window.

    Each sample with a free counter needs SHARED_GPU1_MIN_FREE_MIB free; the window must
    be quiet and stable (veda_cuda_guard.stable_window). Returns the refusal reason or None.
    """
    admit = lambda device, _rows: (device.get("free_mib") is None or
                                   device["free_mib"] >= SHARED_GPU1_MIN_FREE_MIB)
    check, state = cuda_guard().stable_window(admit, samples=len(window))
    for device in window:
        if not check(device, []):
            reason = state["reason"]
            if device.get("free_mib") is not None and device["free_mib"] < SHARED_GPU1_MIN_FREE_MIB:
                reason = f"{device['free_mib']} MiB free < {SHARED_GPU1_MIN_FREE_MIB} MiB required"
            return reason
    return None


def read_json(directory: Path, name: str) -> dict:
    value = json.loads((directory / f"{name}.json").read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"{name} is not an object")
    return value


def artifact_digest(directory: Path) -> str:
    files = sorted(directory.iterdir())
    require(files and all(item.is_file() and item.suffix == ".json" for item in files),
            "reviewed receipt contains missing or unexpected files")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(item.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _gpu_row(directory: Path, name: str, *, has_free: bool,
             utilization_percent_limit: int = 0, index: int = 0,
             with_util: bool = False) -> dict:
    sample = read_json(directory, name)
    require(sample.get("exitCode") == 0, f"{name} unavailable")
    rows = [next(csv.reader([line], skipinitialspace=True)) for line in sample.get("output", [])]
    rows = [row for row in rows if row and row[0].strip() == str(index)]
    require(len(rows) == 1 and len(rows[0]) == (10 if has_free else 9), f"{name} GPU{index} ambiguous")
    row = [field.strip() for field in rows[0]]
    require(row[1].startswith("GPU-") and re.fullmatch(r"[0-9A-Fa-f:.]{12,}", row[2]) is not None,
            f"{name} GPU{index} identity invalid")
    numbers = row[5:]
    require(all(re.fullmatch(r"[0-9]+", value) for value in numbers), f"{name} telemetry unavailable")
    total, used = int(row[5]), int(row[6])
    free = int(row[7]) if has_free else None
    util = [int(value) for value in row[8 if has_free else 7:]]
    require(total > 0 and 0 <= used <= total and (free is None or 0 < free <= total),
            f"{name} invalid memory")
    require(all(value <= utilization_percent_limit for value in util),
            f"{name} selected GPU activity exceeds approved limit")
    value = {"uuid": row[1], "pci": row[2].lower().lstrip("0"), "totalMiB": total,
             "usedMiB": used, "freeMiB": free}
    if with_util:
        value.update(gpuPercent=util[0], memoryPercent=util[1])
    return value


def _pmon(directory: Path, name: str, pid: int) -> None:
    sample = read_json(directory, name)
    require(sample.get("exitCode") == 0, f"{name} unavailable")
    _pmon_output(sample.get("output", []), name, pid)


def _pmon_output(output: list[str], name: str, pid: int) -> None:
    columns = None
    processes = set()
    compute_rows = 0
    for line in output:
        fields = line.split()
        if line.startswith("#"):
            if "pid" in fields and "type" in fields:
                columns = {field: index - 1 for index, field in enumerate(fields) if index > 0}
            continue
        if not fields:
            continue
        require(columns is not None and all(key in columns for key in ("gpu", "pid", "type")),
                f"{name} missing typed pmon header")
        require(all(key in columns for key in ("sm", "mem", "enc", "dec", "jpg", "ofa")),
                f"{name} missing utilization columns")
        require(len(fields) > max(columns[key] for key in ("gpu", "pid", "type")), f"{name} truncated row")
        gpu, proc, kind = (fields[columns[key]] for key in ("gpu", "pid", "type"))
        require(gpu == "0", f"{name} wrong physical GPU")
        if proc == "-" and kind == "-":
            continue
        require(proc.isdigit() and kind in ("C", "C+G", "G"), f"{name} unknown process type")
        for metric in ("sm", "mem", "enc", "dec", "jpg", "ofa"):
            require(len(fields) > columns[metric], f"{name} truncated utilization")
            value = fields[columns[metric]]
            if value == "-":
                continue  # Unsupported pmon telemetry still needs valid Windows counters.
            require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value) is not None and float(value) == 0,
                    f"{name} active or invalid {metric} utilization")
        if kind != "G":
            processes.add((int(proc), kind))
            compute_rows += 1
    require(columns is not None and compute_rows == 1 and processes == {(pid, "C+G")},
            f"{name} mixed/compute process set changed: {sorted(processes)}")


def _compute_apps(directory: Path, name: str, pid: int) -> None:
    sample = read_json(directory, name)
    require(sample.get("exitCode") == 0, f"{name} unavailable")
    rows = [next(csv.reader([line], skipinitialspace=True)) for line in sample.get("output", [])]
    require(len(rows) == 1 and len(rows[0]) == 3 and rows[0][0].strip().isdigit() and
            rows[0][1].strip() and int(rows[0][0]) == pid,
            f"{name} compute process set changed or ambiguous")


def _counters(directory: Path, epoch: int, pid: int, luid: str, *, baseline: bool) -> dict:
    value = read_json(directory, f"windows-counters-{epoch}")
    require(value.get("targetPid") == pid, "counter target PID changed")
    counters = {row.get("counter"): row for row in value.get("counters", [])}
    require(len(counters) == len(value.get("counters", [])), "duplicate Windows counter path")
    expected = {
        "engine": r"\GPU Engine(*)\Utilization Percentage",
        "processDedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "processShared": r"\GPU Process Memory(*)\Shared Usage",
        "processCommitted": r"\GPU Process Memory(*)\Total Committed",
        "adapterDedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapterShared": r"\GPU Adapter Memory(*)\Shared Usage",
        "adapterCommitted": r"\GPU Adapter Memory(*)\Total Committed",
    }
    if baseline:
        expected.pop("adapterShared")
        expected.pop("adapterCommitted")
    result = {}
    for key, path in expected.items():
        row = counters.get(path)
        require(isinstance(row, dict) and "error" not in row, f"{path} missing or unsupported")
        prefix = f"pid_{pid}_{luid}_" if key.startswith(("engine", "process")) else f"{luid}_"
        samples = [sample for sample in row.get("samples", [])
                   if sample.get("instance", "").lower().startswith(prefix)]
        require(samples and all(str(sample.get("status")) == "0" for sample in samples),
                f"{path} target status missing or invalid")
        require(all(type(sample.get("cookedValue")) in (int, float) and
                    math.isfinite(sample["cookedValue"]) and sample["cookedValue"] >= 0
                    for sample in samples), f"{path} target value invalid")
        if key == "engine":
            result[key] = {sample["instance"].lower(): sample["cookedValue"] for sample in samples}
            require(len(result[key]) == len(samples) and all(value == 0 for value in result[key].values()),
                    "selected process GPU engine active or ambiguous")
        else:
            require(len(samples) == 1, f"{path} target adapter ambiguous")
            result[key] = samples[0]["cookedValue"]
    return result


def summarize(directory: Path, *, baseline: bool, pid: int, engine_sha: str, control_sha: str) -> dict:
    manifest = read_json(directory, "manifest")
    expected_runner = BASELINE_RUNNER if baseline else os.environ.get("RUNNER_NAME")
    require(manifest.get("completed") is True and manifest.get("targetPid") == pid and
            manifest.get("engineSha") == engine_sha and manifest.get("controlSha") == control_sha and
            expected_runner in ("cuda-windows", "cuda-windows-2") and
            manifest.get("runner") == expected_runner, "diagnostic manifest/source/runner mismatch")
    catalog = read_json(directory, "windows-counter-catalog")
    listed = {item.get("name"): item for item in catalog.get("sets", [])}
    require(len(listed) == len(catalog.get("sets", [])), "duplicate Windows counter set")
    for name, paths in {
        "GPU Engine": {r"\GPU Engine(*)\Utilization Percentage"},
        "GPU Process Memory": {r"\GPU Process Memory(*)\Dedicated Usage",
                               r"\GPU Process Memory(*)\Shared Usage",
                               r"\GPU Process Memory(*)\Total Committed"},
        "GPU Adapter Memory": {r"\GPU Adapter Memory(*)\Dedicated Usage"},
    }.items():
        item = listed.get(name)
        require(isinstance(item, dict) and "error" not in item and paths.issubset(set(item.get("paths", []))),
                f"{name} counter catalog incomplete")
    before, after = (read_json(directory, f"process-{when}") for when in ("before", "after"))
    identity = (before.get("pid"), before.get("name"), before.get("executablePath"), before.get("creationDate"))
    require(identity[0] == pid and all(identity[1:]) and
            identity == (after.get("pid"), after.get("name"), after.get("executablePath"), after.get("creationDate")),
            "target process PID/start/image changed")
    adapter = read_json(directory, "cuda-adapter-map")
    devices = adapter.get("devices", [])
    require(adapter.get("cuInit") == adapter.get("cuDeviceGetCount") == 0 and
            len(devices) == 1 and devices[0].get("ordinal") == 0 and
            devices[0].get("cuDeviceGet") == devices[0].get("cuDeviceGetPCIBusId") ==
            devices[0].get("cuDeviceGetLuid") == 0 and devices[0].get("nodeMask") == 1,
            "selected CUDA device mapping unavailable")
    raw_luid = bytes.fromhex(devices[0]["luidBytes"].replace("-", ""))
    require(len(raw_luid) == 8, "CUDA adapter LUID invalid")
    luid = f"luid_0x{int.from_bytes(raw_luid[4:], 'little'):08x}_0x{int.from_bytes(raw_luid[:4], 'little'):08x}"
    gpu = [_gpu_row(directory, f"gpu-sample-{index}", has_free=not baseline) for index in range(3)]
    require(all(row["uuid"] == gpu[0]["uuid"] and row["pci"] == gpu[0]["pci"] and
                row["totalMiB"] == gpu[0]["totalMiB"] and row["usedMiB"] == gpu[0]["usedMiB"] and
                row["freeMiB"] == gpu[0]["freeMiB"] for row in gpu), "selected GPU identity/residency changed")
    require(devices[0]["pciBusId"].lower().lstrip("0") == gpu[0]["pci"],
            "NVML GPU0 does not map to CUDA ordinal0/LUID")
    for index in range(3):
        mode = read_json(directory, f"driver-mode-{index}")
        require(mode.get("exitCode") == 0, "WDDM mode unavailable")
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in mode.get("output", [])]
        rows = [row for row in rows if row and row[0].strip() == "0"]
        require(len(rows) == 1 and rows[0][1].strip() == gpu[0]["uuid"] and
                rows[0][2].strip() == "WDDM", "selected GPU is not verified WDDM")
        _pmon(directory, f"pmon-0-{index}", pid)
        _compute_apps(directory, f"compute-apps-0-{index}", pid)
    if not baseline:
        _pmon(directory, "pmon-0-final", pid)
    for name in ("gpu-before-cuda-properties", "gpu-after-cuda-properties"):
        sample = read_json(directory, name)
        require(sample.get("exitCode") == 0, f"{name} unavailable")
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in sample.get("output", [])]
        rows = [row for row in rows if row and row[0].strip() == "0"]
        require(len(rows) == 1 and len(rows[0]) == 5 and
                rows[0][1].strip() == gpu[0]["uuid"] and
                rows[0][2].strip().lower().lstrip("0") == gpu[0]["pci"] and
                rows[0][3].strip().isdigit() and int(rows[0][3]) == gpu[0]["usedMiB"] and
                rows[0][4].strip() == "0", f"{name} selected device changed or active")
    counters = [_counters(directory, index, pid, luid, baseline=baseline) for index in range(3)]
    require(all(row == counters[0] for row in counters), "counter engine set or residency changed")
    require(len(counters[0]["engine"]) > 0, "selected process has no valid GPU engine set")
    return {"identity": identity, "uuid": gpu[0]["uuid"], "pci": gpu[0]["pci"],
            "luid": luid, "gpu": gpu[0], "counters": counters[0],
            "completedUtc": manifest.get("completedUtc")}


def validate_current(current: dict, baseline: dict) -> None:
    for key in ("identity", "uuid", "pci", "luid"):
        require(current[key] == baseline[key], f"reviewed {key} changed")
    require(set(current["counters"]["engine"]) == set(baseline["counters"]["engine"]),
            "reviewed GPU engine counter set changed")
    require(current["counters"]["engine"] and
            all(value == 0 for value in current["counters"]["engine"].values()),
            "selected process GPU engine active")
    require(current["gpu"]["totalMiB"] == baseline["gpu"]["totalMiB"] and
            current["gpu"]["usedMiB"] <= baseline["gpu"]["usedMiB"],
            "selected device memory rose over reviewed baseline")
    for key in ("processDedicated", "processShared", "processCommitted", "adapterDedicated"):
        require(current["counters"][key] <= baseline["counters"][key],
                f"{key} rose over reviewed baseline")


def check_window(completed_utc: str, now: datetime) -> None:
    completed = parse_completed_utc(completed_utc)
    require(completed <= now <= completed + WINDOW, "reviewed owner window expired or not yet open")


def parse_completed_utc(completed_utc: str) -> datetime:
    # PowerShell writes 100-ns ticks; datetime retains microseconds. Truncate
    # the seventh digit so the expiration is conservative by at most 0.9 us.
    match = re.fullmatch(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6})\dZ", completed_utc)
    require(match is not None, "reviewed owner completion timestamp invalid")
    return datetime.fromisoformat(match.group(1) + "+00:00")


def check_dispatch(run_id: str | None, engine_sha: str | None,
                   control_sha: str | None, github_sha: str | None) -> None:
    require(run_id == RUN_ID, "no reviewed owner-window run selected")
    require(bool(engine_sha) and re.fullmatch(r"[0-9a-f]{40}", engine_sha) is not None and
            control_sha == github_sha and bool(control_sha) and
            re.fullmatch(r"[0-9a-f]{40}", control_sha) is not None,
            "reviewed source/control SHA mismatch")


def verify_artifact(directory: Path) -> None:
    require(directory.is_dir() and artifact_digest(directory) == BASELINE_DIGEST,
            "reviewed diagnostic artifact digest mismatch")


def check_device_selection(platform: str, visible: str | None, order: str | None) -> None:
    require(platform == "nt" and visible == "0" and order == "PCI_BUS_ID",
            "reviewed context requires Windows and PCI-ordered CUDA GPU0")


def check_empty_dispatch() -> None:
    """The no-process route has no desktop receipt or borrowed 12-hour clock."""
    check_device_selection(os.name, os.environ.get("CUDA_VISIBLE_DEVICES"),
                           os.environ.get("CUDA_DEVICE_ORDER"))
    require(not os.environ.get("YUE2_IDLE_CONTEXT_RUN_ID"),
            "empty GPU0 route cannot select a desktop-context receipt")
    require(re.fullmatch(r"[0-9a-f]{40}", os.environ.get("EXPECTED_ENGINE_SHA", "")) is not None and
            re.fullmatch(r"[0-9a-f]{40}", os.environ.get("EXPECTED_CONTROL_SHA", "")) is not None and
            os.environ.get("EXPECTED_CONTROL_SHA") == os.environ.get("GITHUB_SHA") and
            os.environ.get("GITHUB_REPOSITORY") == "SceneWorks/inference" and
            os.environ.get("GITHUB_JOB") == "cuda" and
            os.environ.get("GITHUB_RUN_ATTEMPT") == "1" and
            os.environ.get("YUE2_CUDA_SCHEDULING_MODE", "shared-host") in
            ("shared-host", "gpu0-with-reviewed-gpu1") and
            os.environ.get("RUNNER_NAME") in ("cuda-windows", "cuda-windows-2"),
            "empty GPU0 source/control/runner identity unavailable")


def reviewed_baseline() -> tuple[dict, Path]:
    check_device_selection(os.name, os.environ.get("CUDA_VISIBLE_DEVICES"),
                           os.environ.get("CUDA_DEVICE_ORDER"))
    check_dispatch(os.environ.get("YUE2_IDLE_CONTEXT_RUN_ID"),
                   os.environ.get("EXPECTED_ENGINE_SHA"),
                   os.environ.get("EXPECTED_CONTROL_SHA"), os.environ.get("GITHUB_SHA"))
    path = os.environ.get("YUE2_IDLE_CONTEXT_RECEIPT_DIR") or (
        str(Path(os.environ["RUNNER_TEMP"]) / "yue2-reviewed-idle-context")
        if os.environ.get("RUNNER_TEMP") else "")
    require(bool(path), "reviewed receipt path missing")
    directory = Path(path)
    verify_artifact(directory)
    baseline = summarize(directory, baseline=True, pid=38212,
                         engine_sha=BASELINE_ENGINE_SHA, control_sha=BASELINE_CONTROL_SHA)
    check_window(baseline["completedUtc"], datetime.now(timezone.utc))
    return baseline, directory


def require_remaining_window(seconds: int) -> tuple[dict, Path]:
    """Refuse before weight load unless the owned deadline and postflight fit."""
    baseline, directory = reviewed_baseline()
    completed = parse_completed_utc(baseline["completedUtc"])
    require(datetime.now(timezone.utc) + timedelta(seconds=seconds) <= completed + WINDOW,
            "reviewed owner window cannot cover bounded run and postflight")
    return baseline, directory


def diagnostic_file_pairs(directory: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Retain the original probe bytes and an exact decoded view of those bytes."""
    files = {item.name: item.read_bytes() for item in sorted(directory.iterdir()) if item.is_file()}
    return ({name: data.decode("utf-8-sig") for name, data in files.items()},
            {name: base64.b64encode(data).decode("ascii") for name, data in files.items()})


def empty_probe_names() -> set[str]:
    names = {"manifest.json", "process-before.json", "process-after.json",
             "windows-counter-catalog.json", "cuda-adapter-map.json",
             "gpu-before-cuda-properties.json", "gpu-after-cuda-properties.json",
             "pmon-0-final.json"}
    for index in range(3):
        names.update({f"gpu-sample-{index}.json", f"driver-mode-{index}.json",
                      f"windows-counters-{index}.json"})
        for gpu in (0, 1):
            names.update({f"pmon-{gpu}-{index}.json", f"compute-apps-{gpu}-{index}.json"})
    require(len(names) == 29, "empty-device probe inventory definition changed")
    return names


def _pmon_empty(output: list[str], name: str) -> None:
    columns = None
    for line in output:
        fields = line.split()
        if fields and fields[0] == "#":
            if "pid" in fields and "type" in fields:
                require(columns is None, f"{name} has duplicate typed pmon columns")
                columns = {field: index - 1 for index, field in enumerate(fields) if index > 0}
            else:
                require(columns is not None, f"{name} lacks typed pmon columns")
            continue
        if fields:
            require(columns is not None and all(key in columns for key in ("gpu", "pid", "type")) and
                    len(fields) > max(columns.values()) and fields[columns["gpu"]] == "0" and
                    fields[columns["pid"]] == fields[columns["type"]] == "-" and
                    all(value == "-" or index == columns["gpu"] for index, value in enumerate(fields)),
                    f"{name} has a process or ambiguous GPU0 row")
    require(columns is not None, f"{name} lacks typed pmon columns")


def _empty_smi(directory: Path, name: str) -> dict:
    value = read_json(directory, name)
    require(value.get("exitCode") == 0 and isinstance(value.get("output"), list),
            f"{name} unavailable")
    return value


def _empty_gpu0_summary(directory: Path) -> dict:
    """Validate every device/process family from a fresh, process-free probe."""
    manifest = read_json(directory, "manifest")
    require(manifest.get("completed") is True and manifest.get("targetPid") == 0 and
            manifest.get("selectedGpuIndex", 0) == 0 and
            manifest.get("engineSha") == os.environ.get("EXPECTED_ENGINE_SHA") and
            manifest.get("controlSha") == os.environ.get("GITHUB_SHA") and
            manifest.get("runner") == os.environ.get("RUNNER_NAME"),
            "empty-device probe source, runner or target changed")
    for name in ("process-before", "process-after"):
        process = read_json(directory, name)
        require(process.get("pid") == 0 and process.get("status") == "no-target-process",
                f"{name} is not process-free")
    catalog = read_json(directory, "windows-counter-catalog")
    listed = {row.get("name"): row for row in catalog.get("sets", [])}
    required_catalog = {
        "GPU Engine": {r"\GPU Engine(*)\Utilization Percentage"},
        "GPU Process Memory": {r"\GPU Process Memory(*)\Dedicated Usage",
                               r"\GPU Process Memory(*)\Shared Usage",
                               r"\GPU Process Memory(*)\Total Committed"},
        "GPU Adapter Memory": {r"\GPU Adapter Memory(*)\Dedicated Usage",
                               r"\GPU Adapter Memory(*)\Shared Usage",
                               r"\GPU Adapter Memory(*)\Total Committed"},
    }
    require(catalog.get("targetPid") == 0 and len(listed) == len(catalog.get("sets", [])) == 3 and
            all(isinstance(listed.get(name), dict) and "error" not in listed[name] and
                paths.issubset(set(listed[name].get("paths", [])))
                for name, paths in required_catalog.items()),
            "empty-device Windows counter catalog unavailable")
    adapter = read_json(directory, "cuda-adapter-map")
    devices = adapter.get("devices", [])
    require(adapter.get("cuInit") == adapter.get("cuDeviceGetCount") == 0 and
            len(devices) == 1 and devices[0].get("ordinal") == 0 and
            devices[0].get("cuDeviceGet") == devices[0].get("cuDeviceGetPCIBusId") ==
            devices[0].get("cuDeviceGetLuid") == 0 and devices[0].get("nodeMask") == 1,
            "empty-device CUDA ordinal/PCI/LUID mapping unavailable")
    raw_luid = bytes.fromhex(devices[0]["luidBytes"].replace("-", ""))
    require(len(raw_luid) == 8, "empty-device LUID invalid")
    luid = f"luid_0x{int.from_bytes(raw_luid[4:], 'little'):08x}_0x{int.from_bytes(raw_luid[:4], 'little'):08x}"
    gpu = [_gpu_row(directory, f"gpu-sample-{index}", has_free=True,
                    utilization_percent_limit=EMPTY_GPU0_PERCENT_LIMIT)
           for index in range(3)]
    # The owner's GPU0 allocation is bound to the authenticated physical card,
    # even when a reboot changes its Windows adapter LUID.
    require(gpu[0]["uuid"] == "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0" and
            gpu[0]["pci"] == "00000000:21:00.0".lstrip("0"),
            "empty-device probe selected a different physical GPU0")
    require(gpu[0]["usedMiB"] * 100 <= gpu[0]["totalMiB"] * EMPTY_GPU0_PERCENT_LIMIT and
            all(row == gpu[0] for row in gpu) and
            devices[0]["pciBusId"].lower().lstrip("0") == gpu[0]["pci"],
            "empty-device GPU0 identity/residency changed or exceeded approved capacity")
    for index in range(3):
        mode = _empty_smi(directory, f"driver-mode-{index}")
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in mode["output"]]
        rows = [row for row in rows if row and row[0].strip() == "0"]
        require(len(rows) == 1 and rows[0][1].strip() == gpu[0]["uuid"] and
                rows[0][2].strip() == "WDDM", "empty-device driver mode changed")
        _pmon_empty(_empty_smi(directory, f"pmon-0-{index}")["output"], f"pmon-0-{index}")
        require(not any(line.strip() for line in _empty_smi(directory, f"compute-apps-0-{index}")["output"]),
                "empty-device compute application appeared")
    _pmon_empty(_empty_smi(directory, "pmon-0-final")["output"], "pmon-0-final")
    for name in ("gpu-before-cuda-properties", "gpu-after-cuda-properties"):
        sample = _empty_smi(directory, name)
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in sample["output"]]
        rows = [row for row in rows if row and row[0].strip() == "0"]
        require(len(rows) == 1 and len(rows[0]) == 5 and rows[0][1].strip() == gpu[0]["uuid"] and
                rows[0][2].strip().lower().lstrip("0") == gpu[0]["pci"] and
                rows[0][3].strip().isdigit() and int(rows[0][3]) == gpu[0]["usedMiB"] and
                rows[0][4].strip().isdigit() and
                int(rows[0][4]) <= EMPTY_GPU0_PERCENT_LIMIT,
                f"{name} changed or exceeded approved utilization")
    counters = []
    expected = {
        "engine": r"\GPU Engine(*)\Utilization Percentage",
        "processDedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "processShared": r"\GPU Process Memory(*)\Shared Usage",
        "processCommitted": r"\GPU Process Memory(*)\Total Committed",
        "adapterDedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapterShared": r"\GPU Adapter Memory(*)\Shared Usage",
        "adapterCommitted": r"\GPU Adapter Memory(*)\Total Committed",
    }
    for index in range(3):
        value = read_json(directory, f"windows-counters-{index}")
        rows = {row.get("counter"): row for row in value.get("counters", [])}
        require(value.get("targetPid") == 0 and len(rows) == len(value.get("counters", [])),
                "empty-device counter rows ambiguous")
        result = {}
        for key, path in expected.items():
            row = rows.get(path)
            require(isinstance(row, dict) and "error" not in row,
                    f"empty-device {path} unavailable")
            require(isinstance(row.get("samples"), list),
                    f"empty-device {path} samples unavailable")
            samples = [sample for sample in row["samples"]
                       if luid in sample.get("instance", "").lower()]
            require(all(str(sample.get("status")) == "0" and
                        type(sample.get("cookedValue")) in (int, float) and
                        math.isfinite(sample["cookedValue"]) and sample["cookedValue"] >= 0
                        for sample in samples), f"empty-device {path} invalid")
            if key.startswith("adapter"):
                require(len(samples) == 1, f"empty-device {path} adapter ambiguous")
                result[key] = (samples[0]["instance"].lower(), samples[0]["cookedValue"])
            else:
                instances = [sample["instance"].lower() for sample in samples]
                require(len(set(instances)) == len(instances),
                        f"empty-device {path} process instances ambiguous")
                if key == "engine":
                    require(all(sample["cookedValue"] <= EMPTY_GPU0_PERCENT_LIMIT
                                for sample in samples),
                            f"empty-device {path} process active")
                    # WDDM may enumerate low-activity rows under different
                    # process instances between samples; retain all raw rows.
                    result[key] = "within-owner-approved-utilization-limit"
                else:
                    # Keep full raw rows and validate all of them above. WDDM
                    # may enumerate zero-byte processes between epochs; only
                    # actual selected-LUID allocations must remain identical.
                    result[key] = sorted((sample["instance"].lower(), sample["cookedValue"])
                                         for sample in samples if sample["cookedValue"] != 0)
        counters.append(result)
    require(all(row == counters[0] for row in counters),
            "empty-device Windows adapter/process counters changed")
    return {"physicalMode": "empty-gpu0",
            "ownerApprovedNvmlAndEngineUtilizationPercentLimit": EMPTY_GPU0_PERCENT_LIMIT,
            "ownerApprovedResidentCapacityPercentLimit": EMPTY_GPU0_PERCENT_LIMIT,
            "uuid": gpu[0]["uuid"],
            "pci": gpu[0]["pci"], "luid": luid, "gpu": gpu[0], "counters": counters[0]}


def census_empty_device(initial_pmon: str) -> tuple[str, bool]:
    check_empty_dispatch()
    _pmon_empty(initial_pmon.splitlines(), "initial pmon")
    with tempfile.TemporaryDirectory(prefix="yue2-empty-gpu0-") as root:
        output = Path(root)
        script = Path(__file__).with_name("yue2_cuda_context_diagnostic.ps1")
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                   "-File", str(script), "-TargetPid", "0", "-OutputDirectory", str(output),
                   "-EngineSha", os.environ["EXPECTED_ENGINE_SHA"], "-ControlSha", os.environ["GITHUB_SHA"]]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=180)
        files, raw_files = diagnostic_file_pairs(output)
        raw = {"physicalMode": "empty-gpu0", "initialPmon": initial_pmon,
               "commandExit": result.returncode, "diagnosticFiles": files,
               "diagnosticFileBytesB64": raw_files}
        try:
            require(result.returncode == 0, f"empty-device read-only probe failed: {result.stderr.strip()}")
            require(set(files) == set(raw_files) == empty_probe_names(),
                    "empty-device raw file inventory incomplete")
            raw["validatedDevice"] = _empty_gpu0_summary(output)
            return json.dumps(raw, sort_keys=True), True
        except Exception as error:
            raw["refusal"] = str(error)
            return json.dumps(raw, sort_keys=True), False


def check_shared_gpu1_dispatch() -> None:
    """Bind logical CUDA 0 to the owner's physical GPU1 allocation."""
    require(os.name == "nt" and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and
            not os.environ.get("YUE2_IDLE_CONTEXT_RUN_ID") and
            os.environ.get("YUE2_CUDA_SCHEDULING_MODE", "shared-host") in ("shared-host", "shared-gpu1") and
            os.environ.get("GITHUB_REPOSITORY") == "SceneWorks/inference" and
            os.environ.get("GITHUB_JOB") in ("cuda", "cuda_diagnostic") and
            os.environ.get("GITHUB_RUN_ATTEMPT") == "1" and
            os.environ.get("RUNNER_NAME") in ("cuda-windows", "cuda-windows-2") and
            re.fullmatch(r"[0-9a-f]{40}", os.environ.get("EXPECTED_ENGINE_SHA", "")) is not None and
            os.environ.get("EXPECTED_CONTROL_SHA") == os.environ.get("GITHUB_SHA") and
            re.fullmatch(r"[0-9a-f]{40}", os.environ.get("GITHUB_SHA", "")) is not None,
            "shared GPU1 dispatch/source/physical selection unavailable")


def _shared_gpu1_pmon(output: list[str], name: str) -> list[dict]:
    columns = None
    rows = []
    seen = set()
    for line in output:
        fields = line.split()
        if fields and fields[0] == "#":
            if "pid" in fields and "type" in fields:
                require(columns is None, f"{name} duplicate typed header")
                columns = {field: index - 1 for index, field in enumerate(fields) if index > 0}
            else:
                require(columns is not None, f"{name} lacks typed header")
            continue
        if not fields:
            continue
        require(columns is not None and all(key in columns for key in
                ("gpu", "pid", "type", "sm", "mem", "enc", "dec", "jpg", "ofa")) and
                len(fields) > max(columns.values()) and fields[columns["gpu"]] == "1",
                f"{name} ambiguous physical GPU1 pmon row")
        pid, kind = fields[columns["pid"]], fields[columns["type"]]
        require((pid == kind == "-") or (pid.isdigit() and int(pid) > 0 and
                kind in ("C", "C+G", "G")), f"{name} unknown actor")
        if pid == "-":
            require(all(value == "-" for index, value in enumerate(fields)
                        if index != columns["gpu"]), f"{name} ambiguous idle row")
            continue
        require(int(pid) not in seen, f"{name} duplicate actor PID")
        seen.add(int(pid))
        for key in ("sm", "mem", "enc", "dec", "jpg", "ofa"):
            value = fields[columns[key]]
            require(value == "-" or (re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value) is not None and
                    float(value) <= 100), f"{name} invalid actor utilization")
        rows.append({"pid": int(pid), "type": kind})
    require(columns is not None, f"{name} lacks typed pmon header")
    return rows


def _shared_gpu1_summary(directory: Path, *, admission: bool) -> dict:
    """Complete selected-card proof; foreign actor activity is evidence, not an owner PID."""
    manifest = read_json(directory, "manifest")
    require(manifest.get("completed") is True and manifest.get("targetPid") == 0 and
            manifest.get("selectedGpuIndex") == 1 and
            manifest.get("engineSha") == os.environ.get("EXPECTED_ENGINE_SHA") and
            manifest.get("controlSha") == os.environ.get("GITHUB_SHA") and
            manifest.get("runner") == os.environ.get("RUNNER_NAME"),
            "shared GPU1 probe source, runner or target changed")
    for name in ("process-before", "process-after"):
        process = read_json(directory, name)
        require(process.get("pid") == 0 and process.get("status") == "no-target-process",
                f"{name} is not a TargetPid0 observation")
    catalog = read_json(directory, "windows-counter-catalog")
    expected = {
        "engine": r"\GPU Engine(*)\Utilization Percentage",
        "processDedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "processShared": r"\GPU Process Memory(*)\Shared Usage",
        "processCommitted": r"\GPU Process Memory(*)\Total Committed",
        "adapterDedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapterShared": r"\GPU Adapter Memory(*)\Shared Usage",
        "adapterCommitted": r"\GPU Adapter Memory(*)\Total Committed",
    }
    listed = {row.get("name"): row for row in catalog.get("sets", [])}
    require(catalog.get("targetPid") == 0 and len(listed) == len(catalog.get("sets", [])) == 3 and
            all(isinstance(listed.get(name), dict) and "error" not in listed[name] and
                set(paths).issubset(set(listed[name].get("paths", []))) for name, paths in {
                    "GPU Engine": [expected["engine"]],
                    "GPU Process Memory": [expected[key] for key in
                                           ("processDedicated", "processShared", "processCommitted")],
                    "GPU Adapter Memory": [expected[key] for key in
                                           ("adapterDedicated", "adapterShared", "adapterCommitted")],
                }.items()), "shared GPU1 counter catalog unavailable")
    adapter = read_json(directory, "cuda-adapter-map")
    devices = adapter.get("devices", [])
    require(adapter.get("cuInit") == adapter.get("cuDeviceGetCount") == 0 and
            len(devices) == 1 and devices[0].get("ordinal") == 0 and
            devices[0].get("cuDeviceGet") == devices[0].get("cuDeviceGetPCIBusId") ==
            devices[0].get("cuDeviceGetLuid") == 0 and devices[0].get("nodeMask") == 1 and
            devices[0].get("pciBusId", "").lower().lstrip("0") == SHARED_GPU1_PCI.lower().lstrip("0"),
            "logical CUDA0 does not map to physical GPU1 PCI")
    raw_luid = bytes.fromhex(devices[0]["luidBytes"].replace("-", ""))
    require(len(raw_luid) == 8, "shared GPU1 LUID invalid")
    luid = f"luid_0x{int.from_bytes(raw_luid[4:], 'little'):08x}_0x{int.from_bytes(raw_luid[:4], 'little'):08x}"
    selected = []
    actors = []
    window = []
    for index in range(3):
        gpu = _gpu_row(directory, f"gpu-sample-{index}", has_free=True,
                       utilization_percent_limit=100, index=1, with_util=True)
        require(gpu["uuid"] == SHARED_GPU1_UUID and
                gpu["pci"] == SHARED_GPU1_PCI.lower().lstrip("0"),
                "selected physical GPU1 UUID/PCI changed")
        window.append({"used_mib": gpu["usedMiB"], "free_mib": gpu["freeMiB"],
                       "total_mib": gpu["totalMiB"], "utilization_percent": gpu["gpuPercent"]})
        mode = _empty_smi(directory, f"driver-mode-{index}")
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in mode["output"]]
        rows = [row for row in rows if row and row[0].strip() == "1"]
        require(len(rows) == 1 and len(rows[0]) >= 3 and rows[0][1].strip() == SHARED_GPU1_UUID and
                rows[0][2].strip() == "WDDM", "selected GPU1 driver identity changed")
        actors.append(_shared_gpu1_pmon(_empty_smi(directory, f"pmon-1-{index}")["output"],
                                        f"pmon-1-{index}"))
        apps = _empty_smi(directory, f"compute-apps-1-{index}")["output"]
        require(all(len(next(csv.reader([line], skipinitialspace=True))) == 3 and
                    next(csv.reader([line], skipinitialspace=True))[0].strip().isdigit()
                    for line in apps if line.strip()), "selected GPU1 compute-apps row ambiguous")
        value = read_json(directory, f"windows-counters-{index}")
        counter_rows = {row.get("counter"): row for row in value.get("counters", [])}
        require(value.get("targetPid") == 0 and len(counter_rows) == len(value.get("counters", [])) and
                set(expected.values()).issubset(counter_rows),
                "selected GPU1 seven-family counter set changed")
        for key, path in expected.items():
            row = counter_rows[path]
            require(isinstance(row, dict) and "error" not in row and
                    isinstance(row.get("samples"), list), f"selected GPU1 {key} unavailable")
            require(all(isinstance(sample, dict) and str(sample.get("status")) == "0" and
                        type(sample.get("cookedValue")) in (int, float) and
                        math.isfinite(sample["cookedValue"]) and sample["cookedValue"] >= 0
                        for sample in row["samples"]), f"selected GPU1 {key} invalid")
            samples = [sample for sample in row["samples"]
                       if (luid in str(sample.get("instance", "")).lower() or
                        luid in str(sample.get("path", "")).lower())]
            category, metric = path[1:].split("(*)\\", 1)
            counter_pattern = re.compile(
                rf"^\\\\[^\\]+\\{re.escape(category)}\(([^()]+)\)\\{re.escape(metric)}$",
                re.IGNORECASE)
            names = []
            identities = []
            for sample in samples:
                name = sample.get("instance")
                require(isinstance(name, str) and luid in name.lower(),
                        f"selected GPU1 {key} instance/LUID invalid")
                names.append(name.lower())
                full_path = sample.get("path")
                if full_path is None:
                    identities.append(None)
                    continue
                require(isinstance(full_path, str) and
                        (match := counter_pattern.fullmatch(full_path)) is not None,
                        f"selected GPU1 {key} counter path invalid")
                path_name = match.group(1).lower()
                require(path_name == name.lower() or
                        re.fullmatch(re.escape(name.lower()) + r"#[1-9][0-9]*", path_name) is not None,
                        f"selected GPU1 {key} counter path/instance mismatch")
                identities.append(full_path.lower())
            counts = Counter(names)
            require(all(identity is not None for name, identity in zip(names, identities)
                        if counts[name] > 1),
                    f"selected GPU1 {key} duplicate instance without full path")
            require(len([identity for identity in identities if identity is not None]) ==
                    len(set(identity for identity in identities if identity is not None)),
                    f"selected GPU1 {key} duplicate counter path")
            if key.startswith("adapter"):
                require(len(samples) == 1, f"selected GPU1 {key} adapter missing")
        selected.append(gpu)
    for name in ("gpu-before-cuda-properties", "gpu-after-cuda-properties"):
        sample = _empty_smi(directory, name)
        rows = [next(csv.reader([line], skipinitialspace=True)) for line in sample["output"]]
        rows = [row for row in rows if row and row[0].strip() == "1"]
        require(len(rows) == 1 and len(rows[0]) == 5 and rows[0][1].strip() == SHARED_GPU1_UUID and
                rows[0][2].strip().lower().lstrip("0") == SHARED_GPU1_PCI.lower().lstrip("0") and
                rows[0][3].strip().isdigit() and rows[0][4].strip().isdigit() and
                int(rows[0][4]) <= 100, f"{name} selected GPU1 changed")
        require(int(rows[0][3]) <= selected[0]["totalMiB"], f"{name} selected GPU1 invalid memory")
        window.append({"used_mib": int(rows[0][3]), "free_mib": None,
                       "total_mib": selected[0]["totalMiB"], "utilization_percent": int(rows[0][4])})
    actors.append(_shared_gpu1_pmon(_empty_smi(directory, "pmon-0-final")["output"],
                                    "pmon-0-final"))
    if admission:
        # Foreign actors, resident models and Windows engine counters are evidence only.
        refusal = shared_gpu1_refusal(window)
        if refusal is not None:
            raise SharedGpu1NotAdmissible(f"selected GPU1 not admissible: {refusal}")
    return {"physicalMode": "shared-gpu1", "admission": admission, "uuid": SHARED_GPU1_UUID,
            "pci": SHARED_GPU1_PCI, "luid": luid, "cudaOrdinal": 0, "physicalIndex": 1,
            "minFreeMiB": SHARED_GPU1_MIN_FREE_MIB,
            "admissionRule": "free memory floor plus quiet stable window; foreign actors recorded only",
            "windowUsedMiB": [sample["used_mib"] for sample in window],
            "baselineUsedMiB": window[-1]["used_mib"],
            "gpu": selected, "observedActors": actors}


class SharedGpu1Lock:
    """Host-global PUBLIC/SceneWorks/gpu-locks/<GPU1 UUID>.lock: the CI-to-CI mutex.

    Same file and byte lock as veda_cuda_guard.claim_device and the model-proof claims.
    """

    def __init__(self, directory: Path | None = None, locker=None, sleep=time.sleep,
                 poll_seconds: float = 5.0):
        self.directory = directory
        self.locker = locker
        self.sleep = sleep
        self.poll_seconds = poll_seconds
        self.handle = None

    def acquire(self, deadline: float, notice: dict) -> None:
        if self.handle is not None:
            return
        if self.locker is None:
            import msvcrt  # type: ignore[import-not-found]
            self.locker = msvcrt
        directory = self.directory or Path(os.environ["PUBLIC"]) / "SceneWorks" / "gpu-locks"
        directory.mkdir(parents=True, exist_ok=True)
        while True:
            handle = (directory / f"{SHARED_GPU1_UUID}.lock").open("a+b")
            try:
                if handle.seek(0, 2) == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                self.locker.locking(handle.fileno(), self.locker.LK_NBLCK, 1)
                self.handle = handle
                return
            except OSError:
                handle.close()
            except BaseException:
                handle.close()
                raise
            require(time.monotonic() < deadline,
                    f"{SHARED_GPU1_UUID}: UUID lock still held by another CI job at the admission deadline")
            primitives.wait_notice(notice, f"{SHARED_GPU1_UUID}: UUID lock held by another CI job")
            self.sleep(min(self.poll_seconds, max(0.0, deadline - time.monotonic())))

    def release(self) -> None:
        if self.handle is not None:
            handle, self.handle = self.handle, None
            primitives.unlock(handle, self.locker)

    def pause(self, seconds: float, deadline: float, notice: dict) -> None:
        """Let other CI jobs that fit use the card while this one waits, then retake the lock."""
        self.release()
        self.sleep(seconds)
        self.acquire(deadline, notice)


def census_shared_gpu1(*, admission: bool) -> tuple[str, bool]:
    check_shared_gpu1_dispatch()
    with tempfile.TemporaryDirectory(prefix="yue2-shared-gpu1-") as root:
        output = Path(root)
        script = Path(__file__).with_name("yue2_cuda_context_diagnostic.ps1")
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                   "-File", str(script), "-TargetPid", "0", "-OutputDirectory", str(output),
                   "-EngineSha", os.environ["EXPECTED_ENGINE_SHA"], "-ControlSha", os.environ["GITHUB_SHA"],
                   "-SelectedGpuIndex", "1"]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=180)
        files, raw_files = diagnostic_file_pairs(output)
        raw = {"physicalMode": "shared-gpu1", "admission": admission,
               "commandExit": result.returncode, "diagnosticFiles": files,
               "diagnosticFileBytesB64": raw_files}
        try:
            require(result.returncode == 0, f"shared GPU1 read-only probe failed: {result.stderr.strip()}")
            require(set(files) == set(raw_files) == empty_probe_names(),
                    "shared GPU1 raw file inventory incomplete")
            raw["validatedDevice"] = _shared_gpu1_summary(output, admission=admission)
            return json.dumps(raw, sort_keys=True), True
        except Exception as error:
            raw["refusal"] = str(error)
            if isinstance(error, SharedGpu1NotAdmissible):
                raw["retryableAdmission"] = True
            return json.dumps(raw, sort_keys=True), False


def census_mixed_context(pid: int, initial_pmon: str) -> tuple[str, bool]:
    baseline, _ = reviewed_baseline()
    require(pid == baseline["identity"][0], "unreviewed mixed-context PID")
    _pmon_output(initial_pmon.splitlines(), "initial pmon", pid)
    runtime_engine_sha = os.environ["EXPECTED_ENGINE_SHA"]
    with tempfile.TemporaryDirectory(prefix="yue2-cuda-guard-") as root:
        output = Path(root)
        script = Path(__file__).with_name("yue2_cuda_context_diagnostic.ps1")
        command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                   "-File", str(script), "-TargetPid", str(pid), "-OutputDirectory", str(output),
                   "-EngineSha", runtime_engine_sha, "-ControlSha", os.environ["GITHUB_SHA"]]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=180)
        diagnostic_files, diagnostic_file_bytes = diagnostic_file_pairs(output)
        raw = {"initialPmon": initial_pmon, "reviewedBaseline": baseline,
               "commandExit": result.returncode,
               "diagnosticFiles": diagnostic_files,
               "diagnosticFileBytesB64": diagnostic_file_bytes}
        try:
            require(result.returncode == 0, f"fresh WDDM counter probe failed: {result.stderr.strip()}")
            current = summarize(output, baseline=False, pid=pid, engine_sha=runtime_engine_sha,
                                control_sha=os.environ["GITHUB_SHA"])
            validate_current(current, baseline)
            # The baseline may expire during a long app job; enforce at every call.
            check_window(baseline["completedUtc"], datetime.now(timezone.utc))
            return json.dumps(raw, sort_keys=True), True
        except Exception as error:
            raw["refusal"] = str(error)
            return json.dumps(raw, sort_keys=True), False
