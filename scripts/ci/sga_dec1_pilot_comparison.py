#!/usr/bin/env python3
"""Production-shape base-vs-head Dec 1 pilot comparison (Supra2 + FLUX.3 Klein)."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import flux1_comparison as paired
from scripts.ci import model_inference_proofs as proof
from scripts.ci import sga_adapter_comparison as source_pair
from scripts.ci import sga_terminal_comparison as terminal
from scripts.ci.flux1_pair.fixture import sha
from scripts.ci.model_proof_resources import (
    SELECTION_REFUSAL,
    choose_card,
    claim_chosen_card,
    execution_claim,
    planned_card_policy,
    record_selection_refusal,
    require_claimed_card,
)
from scripts.ci.sga_paired_performance import (
    CEILING,
    INTERVAL_COVERAGE,
    PAIRS,
    compare_peaks,
    compare_timing,
)
from scripts.ci.wan_adapter_tier1_fixture import unique_object
from scripts.ci.z_image_tier1_fixture import cuda_receipt, replace_once
from scripts.media_campaign_supervisor import load_policy

SELECTION = "sga-dec1-pilots"
PROTOCOL = "sga-dec1-pilots-v1"
ASSET_SETUP = "sga-dec1-pilot-comparison"
BASELINE_DIR = "sga-dec1-baseline"
BASE = "89c06f33a51d72ae7104db7cf2eacd80273e93a4"
ARMS = ("base", "head")
PROFILES = ("supra2", "flux3")
PACKAGES = {
    ("mlx", "supra2"): "mlx-gen-supra2",
    ("candle-cuda", "supra2"): "candle-gen-supra2",
    ("mlx", "flux3"): "mlx-gen-flux3",
    ("candle-cuda", "flux3"): "candle-gen-flux3",
}
CRATE_FAMILY = {"mlx": "mlx-gen", "candle-cuda": "candle-gen"}
DEVICE_KEY = {"candle-cuda": "cuda_device_uuid", "mlx": "runner"}
ORDER = (("base", "head"), ("head", "base"))
SAMPLES = (
    *((f"warmup-{arm}", arm) for arm in ARMS),
    *((f"pair-{pair}-{arm}", arm) for pair in range(1, PAIRS + 1) for arm in ORDER[(pair - 1) % 2]),
)
PREFLIGHT_SECONDS = 180
# Thermal-settling pause between consecutive fresh child runs on Apple Silicon laptops
# for the 5.55B BF16 FLUX.3 workload (~6s sustained max TDP per sample), preventing
# mid-pair thermal clock steps (+17% knee in back-to-back run 47289201075; 15s in run
# 47294827038 passed seconds_per_step at [1.0000, 1.0023] and left a residual 6th-pass
# knee at 1.02009 on end_to_end_seconds).
INTER_SAMPLE_COOLDOWN_SECONDS = {("mlx", "flux3"): 30.0}
GIB = 2**30
MIB = 2**20
POOL_CAP_BYTES = {"supra2": 16 * GIB, "flux3": 36 * GIB}
SEED = 2026_1201
UUID_PATTERN = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

SUPRA2_CONFIG = {
    "latent_channels": 4,
    "latent_size": 64,
    "patch": 2,
    "d_model": 1152,
    "depth": 24,
    "num_heads": 16,
    "mlp_hidden": 4608,
    "ctx_dim": 768,
    "ctx_len": 120,
    "freq_dim": 256,
}
SUPRA2_STEPS = 8
SUPRA2_GUIDANCE_BITS = struct.unpack("<I", struct.pack("<f", 3.0))[0]

FLUX3_CONFIG = {
    "hidden": 3072,
    "heads": 24,
    "depth": 5,
    "depth_single": 28,
    "mlp_ratio": 3.0,
    "axes_dim": [32, 32, 32, 32],
    "theta": 10000.0,
    "image_in_channels": 128,
    "image_cond_in_channels": 128,
    "text_in_channels": 20480,
    "out_modes": ["image"],
    "vec_in_dim": None,
    "image_rope_scale": 0.5,
    "flow_map": True,
}
FLUX3_STEPS = 4
FLUX3_ALPHA_BITS = struct.unpack("<I", struct.pack("<f", 6.93))[0]
FLUX3_PAG_LAYERS = [0, 2, 5, 10]
EXPECTED_DEVICE = {"mlx": "mlx-metal:0", "candle-cuda": "candle-cuda:0"}
EXPECTED_WORK_SCOPES = {
    "supra2": ("denoise",),
    "flux3": ("denoise", "forward", "forward_pag"),
}
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PilotProfile:
    """Thin profile adapter providing the target crate name for source_pair.build."""

    name: str

    def package(self, backend):
        return PACKAGES[backend, self.name]


def validate_request(backend, request):
    if backend not in DEVICE_KEY or not isinstance(request, dict):
        raise ValueError("select a supported backend and JSON object request for Dec 1 pilots")
    allowed = {"selection", "profile"}
    if backend == "mlx":
        allowed_sets = (allowed | {"runner"},)
    else:
        allowed_sets = (allowed, allowed | {"cuda_device_uuid"})
    if set(request) not in allowed_sets:
        raise ValueError("unexpected or missing request keys for Dec 1 pilot comparison")
    if request["selection"] != SELECTION:
        raise ValueError("Dec 1 pilot script requires selection='sga-dec1-pilots'")
    if not isinstance(request["profile"], str) or request["profile"] not in PROFILES:
        raise ValueError("Dec 1 pilot profile must be 'supra2' or 'flux3'")
    if backend == "mlx":
        if request["runner"] != "nax":
            raise ValueError("MLX Dec 1 pilot requires runner='nax'")
    elif "cuda_device_uuid" in request:
        uuid = request["cuda_device_uuid"]
        if not isinstance(uuid, str) or not UUID_PATTERN.fullmatch(uuid):
            raise ValueError("CUDA Dec 1 pilot requires an exact physical GPU UUID")
    return PilotProfile(request["profile"])


def policy_for(backend, profile_name, request):
    deadline = 300 if profile_name == "supra2" else 600
    if backend == "mlx":
        reserve = 4 * GIB if profile_name == "supra2" else 8 * GIB
        footprint = 24 * GIB if profile_name == "supra2" else 48 * GIB
        return {
            "schemaVersion": 1,
            "backend": "darwin-mlx",
            "deadlineSeconds": deadline,
            "pollMillis": 250,
            "termGraceMillis": 5000,
            "hostFreeReserveBytes": reserve,
            "childFootprintCapBytes": footprint,
            "stdoutCapBytes": MIB,
            "stderrCapBytes": MIB,
            "eventCapBytes": 4 * MIB,
        }
    named = {"cudaDeviceUuid": request["cuda_device_uuid"]} if "cuda_device_uuid" in request else {}
    footprint = 32 * GIB if profile_name == "supra2" else 56 * GIB
    gpu_cap = 20 * GIB if profile_name == "supra2" else 42 * GIB
    return {
        "schemaVersion": 1,
        "backend": "windows-cuda",
        **named,
        "deadlineSeconds": deadline,
        "pollMillis": 1000,
        "termGraceMillis": 5000,
        "hostFreeReserveBytes": 8 * GIB,
        "gpuFreeReserveBytes": 4 * GIB,
        "childFootprintCapBytes": footprint,
        "childGpuCapBytes": gpu_cap,
        "stdoutCapBytes": MIB,
        "stderrCapBytes": MIB,
        "eventCapBytes": 4 * MIB,
    }


def settings_contract(profile_name, backend, pool_cap_bytes):
    cuda_settings = (
        {"pool_cap_bytes": pool_cap_bytes, "cublas_workspace": ":4096:8"}
        if backend == "candle-cuda"
        else {}
    )
    if profile_name == "supra2":
        return {
            "profile": "supra2",
            "package": PACKAGES[backend, "supra2"],
            "config": SUPRA2_CONFIG,
            "latent_grid": [64, 64],
            "image_tokens": 1024,
            "text_tokens": 120,
            "steps": SUPRA2_STEPS,
            "guidance": 3.0,
            "compute_dtype": "F32",
            "seed": SEED,
            "deterministic_weights": "in-memory fixed seed",
            **cuda_settings,
        }
    return {
        "profile": "flux3",
        "package": PACKAGES[backend, "flux3"],
        "config": FLUX3_CONFIG,
        "latent_grid": [64, 64],
        "image_tokens": 4096,
        "text_tokens": 80,
        "steps": FLUX3_STEPS,
        "alpha": 6.93,
        "pag_layers": FLUX3_PAG_LAYERS,
        "compute_dtype": "BF16",
        "seed": SEED,
        "deterministic_weights": "in-memory fixed seed BF16",
        "inter_sample_cooldown_seconds": INTER_SAMPLE_COOLDOWN_SECONDS.get((backend, "flux3"), 0.0),
        **cuda_settings,
    }


def overlay_builder(profile_name, pool_cap_bytes=None):
    """Build identical overlay bytes for both base and head checkouts."""
    common = (HERE / "sga_dec1_common.rs.in").read_bytes()

    def build_overlay(_read, _arm, backend, binary):
        stem = "mlx" if backend == "mlx" else "candle"
        probe = (HERE / f"sga_dec1_{profile_name}_{stem}.rs.in").read_bytes()
        probe = replace_once(probe, b"// __SGA_DEC1_COMMON__", common)
        if backend == "candle-cuda":
            if pool_cap_bytes is None:
                raise ValueError("CUDA Dec 1 overlay requires pool_cap_bytes")
            receipt = replace_once(
                cuda_receipt(),
                b"(0, 10 * 2_u64.pow(30))",
                f"(0, {pool_cap_bytes})".encode(),
            )
            probe = replace_once(probe, b"// __SGA_CUDA_RECEIPT__", receipt)
        pkg = PACKAGES[backend, profile_name]
        family = CRATE_FAMILY[backend]
        return {f"crates/media/{family}/{pkg}/src/bin/{binary}.rs": probe}

    return build_overlay


def plan(backend, request, head):
    profile = validate_request(backend, request)
    candidate = proof.repository_identity(head)
    if (
        head == BASE
        or subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, head], cwd=ROOT, timeout=30
        ).returncode != 0
    ):
        raise ValueError("Dec 1 pilot head must descend strictly from pre-SW-F347 baseline")
    policy = policy_for(backend, profile.name, request)
    with TemporaryDirectory(prefix="sga-dec1-policy-") as directory:
        checked = Path(directory) / "policy.json"
        proof.write_json(checked, planned_card_policy(policy))
        load_policy(checked)
    pool_cap_bytes = POOL_CAP_BYTES[profile.name] if backend == "candle-cuda" else None
    make_overlay = overlay_builder(profile.name, pool_cap_bytes)
    overlays = {
        arm: source_pair.overlay_identity(make_overlay(None, arm, backend, source_pair.PROOF_BIN))
        for arm in ARMS
    }
    if overlays["base"] != overlays["head"]:
        raise ValueError("Dec 1 pilot overlay identity must match between base and head")
    runner = proof.NAX_ROUTES[request["runner"]]["labels"] if backend == "mlx" else proof.RUNNERS[backend]
    return {
        "protocol": PROTOCOL,
        "schema": 1,
        "selection": SELECTION,
        "runner": runner,
        "backend": backend,
        "asset_setup": ASSET_SETUP,
        "request": request,
        "policy": policy,
        "settings": settings_contract(profile.name, backend, pool_cap_bytes),
        "comparison": {
            "numerics": (
                "bit-exact raw f32 LE output SHA-256 identity (head == base) across warmups and 6 alternating pairs"
                if profile.name == "supra2"
                else "bit-exact raw f32-cast LE output SHA-256 identity (denoise, forward, forward_pag) across warmups and 6 alternating pairs"
            ),
            "warmup": list(ARMS),
            "cache": "fresh child process per sample with identical deterministic in-memory initialization",
            "pairs": PAIRS,
            "order": [list(pair) for pair in ORDER],
            "time_ceiling": CEILING,
            "peak_ceiling": CEILING,
            "median_interval": "min/max exact sign interval",
            "interval_coverage": INTERVAL_COVERAGE,
            "child_deadline_seconds": policy["deadlineSeconds"],
        },
        "base": {"revision": BASE, "tree": paired.git(ROOT, "rev-parse", BASE + "^{tree}")},
        "head": candidate,
        "overlay_sha256": overlays,
        "expected_samples": [name for name, _ in SAMPLES],
    }


def verify_preflight_dict(row, profile_name, backend):
    if not isinstance(row, dict):
        raise ValueError("Dec 1 pilot preflight must be a JSON object")
    if profile_name == "supra2":
        expected = {
            "profile": "supra2",
            "backend": backend,
            "config": SUPRA2_CONFIG,
            "steps": SUPRA2_STEPS,
            "guidance_bits": SUPRA2_GUIDANCE_BITS,
            "seed": SEED,
        }
        if (
            set(row) != expected.keys() | {"param_count"}
            or any(row[k] != v for k, v in expected.items())
            or type(row["param_count"]) is not int
            or row["param_count"] <= 0
        ):
            raise ValueError("supra2 preflight metadata differs from frozen pilot contract")
        return row
    expected = {
        "profile": "flux3",
        "backend": backend,
        "config": FLUX3_CONFIG,
        "latent_grid": [64, 64],
        "image_tokens": 4096,
        "text_tokens": 80,
        "steps": FLUX3_STEPS,
        "alpha_bits": FLUX3_ALPHA_BITS,
        "pag_layers": FLUX3_PAG_LAYERS,
        "compute_dtype": "BF16",
        "seed": SEED,
    }
    bits = row.get("schedule_bits")
    if (
        set(row) != expected.keys() | {"param_count", "schedule_bits"}
        or any(row[k] != v for k, v in expected.items())
        or type(row["param_count"]) is not int
        or row["param_count"] <= 0
        or not isinstance(bits, list)
        or len(bits) != FLUX3_STEPS + 1
        or type(bits[-1]) is not int
        or bits[-1] != 0
        or any(type(b) is not int or not 0 < b < 0x7F800000 for b in bits[:-1])
        or bits[0] != 0x3F800000
        or any(earlier <= later for earlier, later in zip(bits, bits[1:]))
    ):
        raise ValueError("flux3 preflight metadata differs from frozen pilot contract")
    return row


def verify_preflight(stdout, profile_name, backend):
    prefix = "SGA_DEC1_PILOT_PREFLIGHT "
    matches = [line for line in stdout.splitlines() if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError("missing unique Dec 1 pilot preflight marker")
    row = json.loads(matches[0][len(prefix):], object_pairs_hook=unique_object)
    return verify_preflight_dict(row, profile_name, backend)


def _require_sha256(value, label):
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"invalid SHA-256 digest for {label}")


def _require_timing(timing, deadline_seconds):
    if not isinstance(timing, dict) or set(timing) != {"seconds_per_step", "end_to_end_seconds"}:
        raise ValueError("Dec 1 pilot timing must contain seconds_per_step and end_to_end_seconds")
    per_step = timing["seconds_per_step"]
    e2e = timing["end_to_end_seconds"]
    for val in (per_step, e2e):
        if (
            type(val) not in (int, float)
            or not math.isfinite(val)
            or val <= 0
            or val > deadline_seconds
        ):
            raise ValueError("Dec 1 pilot timing must be finite, positive and within deadline")
    if per_step > e2e:
        raise ValueError("seconds_per_step cannot exceed end_to_end_seconds")
    return {"seconds_per_step": float(per_step), "end_to_end_seconds": float(e2e)}


def observe(stdout, result_path, profile_name, backend, deadline_seconds):
    marker = f"SGA_DEC1_PILOT_COMPLETE {profile_name}"
    if stdout.splitlines().count(marker) != 1:
        raise ValueError(f"missing unique completion marker {marker!r}")
    row = json.loads(result_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(row, dict):
        raise ValueError("Dec 1 pilot result.json must be a JSON object")
    plan_row = verify_preflight_dict(row.get("plan"), profile_name, backend)
    diagnostics = row.get("diagnostics")
    if (
        not isinstance(diagnostics, dict)
        or diagnostics.get("finite_checked") is not True
        or diagnostics.get("param_count") != plan_row["param_count"]
    ):
        raise ValueError("Dec 1 pilot diagnostics lack finite/param verification")
    timing = _require_timing(row.get("timing"), deadline_seconds)
    device = EXPECTED_DEVICE[backend]
    expected_observations = {scope: [device] for scope in EXPECTED_WORK_SCOPES[profile_name]}
    if profile_name == "supra2":
        if set(row) != {"plan", "sample", "progress", "output_sha256", "timing", "diagnostics"}:
            raise ValueError("unexpected supra2 result keys")
        expected_sample = {
            "dtype": "F32",
            "device": device,
            "device_observations": expected_observations,
            "output_shape": [1, 4, 64, 64],
            "output_numel": 4 * 64 * 64,
        }
        if row["sample"] != expected_sample or row["progress"] != list(range(1, SUPRA2_STEPS + 1)):
            raise ValueError("supra2 sample shape, device observations or progress differs from contract")
        _require_sha256(row["output_sha256"], "supra2.output_sha256")
        return {
            "identity": {
                "plan": plan_row,
                "sample": row["sample"],
                "progress": row["progress"],
                "output_sha256": row["output_sha256"],
            },
            "timing": timing,
        }
    expected_keys = {
        "plan",
        "sample",
        "progress",
        "denoise_sha256",
        "forward_sha256",
        "pag_sha256",
        "output_sha256",
        "timing",
        "diagnostics",
    }
    if set(row) != expected_keys:
        raise ValueError("unexpected flux3 result keys")
    expected_sample = {
        "compute_dtype": "BF16",
        "denoise_dtype": "F32",
        "forward_dtype": "BF16",
        "pag_dtype": "BF16",
        "device": device,
        "device_observations": expected_observations,
        "denoise_shape": [4096, 128],
        "pag_shape": [4096, 128],
    }
    if row["sample"] != expected_sample or row["progress"] != list(range(1, FLUX3_STEPS + 1)):
        raise ValueError("flux3 sample shape, device observations, dtype or progress differs from contract")
    for key in ("denoise_sha256", "forward_sha256", "pag_sha256", "output_sha256"):
        _require_sha256(row[key], f"flux3.{key}")
    if row["forward_sha256"] == row["pag_sha256"]:
        raise ValueError("flux3 PAG perturbation must alter velocity output")
    combined = hashlib.sha256(
        f"{row['denoise_sha256']}:{row['forward_sha256']}:{row['pag_sha256']}".encode()
    ).hexdigest()
    if row["output_sha256"] != combined:
        raise ValueError("flux3 combined output_sha256 does not match component digests")
    return {
        "identity": {
            "plan": plan_row,
            "sample": row["sample"],
            "progress": row["progress"],
            "denoise_sha256": row["denoise_sha256"],
            "forward_sha256": row["forward_sha256"],
            "pag_sha256": row["pag_sha256"],
            "output_sha256": row["output_sha256"],
        },
        "timing": timing,
    }


def read_sample(name, directory, profile, contract, *, upload=False):
    def file(leaf):
        return directory / (f"{name}.{leaf}" if upload else leaf)

    guard = terminal.load_json(file("supervisor.json"))
    source_pair.validate_guard(guard, contract["policy"])
    peaks = {"host_process_bytes": guard["peak_host_bytes"]}
    if contract["backend"] == "candle-cuda":
        pool = terminal.load_json(file("cuda-pool.json"))
        source_pair.validate_cuda_pool(file("cuda-pool.json"), guard, contract["policy"])
        peaks.update(
            cuda_process_bytes=guard["peak_gpu_bytes"],
            cuda_pool_used_bytes=pool["poolUsedHighBytes"],
            cuda_pool_reserved_bytes=pool["poolReservedHighBytes"],
        )
    stdout = file("stdout.log").read_text(encoding="utf-8")
    readback = observe(
        stdout,
        file("result.json"),
        profile.name,
        contract["backend"],
        contract["policy"]["deadlineSeconds"],
    )
    return {**readback, "peaks": peaks}


def summarize(observations, preflight):
    if list(observations) != [name for name, _ in SAMPLES]:
        raise ValueError("Dec 1 pilot decision requires every frozen sample in exact order")
    reference = observations["warmup-base"]
    if reference["identity"]["plan"] != preflight:
        raise ValueError("Dec 1 pilot runtime changed compiled preflight plan")
    for name, row in observations.items():
        if row["identity"] != reference["identity"]:
            raise ValueError(f"Dec 1 pilot failed bit-exact identity at {name} (head != base)")
        if (
            row["timing"].keys() != reference["timing"].keys()
            or row["peaks"].keys() != reference["peaks"].keys()
        ):
            raise ValueError(f"Dec 1 pilot metric keys differed at {name}")
    metrics = {}
    for domain, compare in (("timing", compare_timing), ("peaks", compare_peaks)):
        metrics[domain] = {}
        for field in sorted(reference[domain]):
            base_vals, head_vals = (
                [observations[f"pair-{pair}-{arm}"][domain][field] for pair in range(1, PAIRS + 1)]
                for arm in ARMS
            )
            metrics[domain][field] = compare(base_vals, head_vals)
    statuses = {item["status"] for domain in metrics.values() for item in domain.values()}
    status = "fail" if "fail" in statuses else "inconclusive" if "inconclusive" in statuses else "pass"
    return {"status": status, "fidelity": reference["identity"], **metrics}


def _sample_limits(policy):
    limits = {**paired.retained_log_limits(policy), "result.json": source_pair.RESULT_LIMIT}
    if policy["backend"] == "windows-cuda":
        limits["cuda-pool.json"] = 4096
    return limits


def execute(args, contract, profile):
    env = os.environ.copy()
    cuda = args.backend == "candle-cuda"
    proof.require_host(args.backend, env, "hosted" if cuda else "nax")
    if env.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted":
        raise ValueError("Dec 1 pilot comparisons require the self-hosted real-weights lane")
    identity = source_pair.attempt_identity(env)
    tmp = Path(env["RUNNER_TEMP"])
    work_root = source_pair.attempt_work_root(env, args.backend)
    artifact = proof.owned_output(args.output, tmp)
    receipt = {**contract, **identity, "accepted": False, "arms": {}, "files": {}}
    proof.write_json(artifact / "receipt.json", receipt)
    work = work_root / f"sga-dec1-pilot-{identity['run_id']}-{identity['run_attempt']}"
    baseline = ROOT / BASELINE_DIR
    sources = {"base": baseline, "head": ROOT}
    proof.unlinked_path(work, work_root)
    work.mkdir()
    try:
        if paired.git(baseline, "rev-parse", "HEAD") != BASE:
            raise ValueError("Dec 1 pilot baseline checkout does not match the workflow pin")
        policy_path = work / "policy.json"
        proof.write_json(policy_path, planned_card_policy(contract["policy"]))
        policy = load_policy(policy_path)
        child_env = {
            key: value for key, value in env.items() if not proof.SENSITIVE_ENVIRONMENT.search(key)
        }
        child_env["CARGO_INCREMENTAL"] = "0"
        if cuda:
            child_env.update(
                CUDA_VISIBLE_DEVICES=policy.cuda_device_uuid,
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
                SCENEWORKS_CUDA_PROOF_POOL_BYTES=str(contract["settings"]["pool_cap_bytes"]),
            )
        else:
            child_env["MACOSX_DEPLOYMENT_TARGET"] = "26.2"
        make_overlay = overlay_builder(
            profile.name,
            contract["settings"].get("pool_cap_bytes") if cuda else None,
        )
        executables, preflight_rows = {}, []
        for arm, origin in sources.items():
            arm_env = child_env.copy()
            binary, receipt["arms"][arm] = source_pair.build(
                work,
                origin,
                arm,
                contract,
                profile,
                arm_env,
                release=True,
                cuda_features="cuda",
                source_overlay=make_overlay,
            )
            executables[arm] = (binary, arm_env)
            preflight = subprocess.run(
                [str(binary), "--preflight"],
                cwd=work / arm,
                encoding="utf-8",
                check=True,
                env=dict(arm_env, CUDA_VISIBLE_DEVICES=""),
                capture_output=True,
                timeout=PREFLIGHT_SECONDS,
            )
            if len(preflight.stdout.encode("utf-8")) > source_pair.RESULT_LIMIT:
                raise ValueError("Dec 1 pilot preflight exceeded its retained metadata limit")
            preflight_rows.append(verify_preflight(preflight.stdout, profile.name, args.backend))
            receipt["arms"][arm]["preflight_stdout"] = preflight.stdout
        if preflight_rows[0] != preflight_rows[1]:
            raise ValueError("Dec 1 pilot source arms resolved different preflight metadata")
        if source_pair.compiler_identity(receipt["arms"]["base"]) != source_pair.compiler_identity(
            receipt["arms"]["head"]
        ):
            raise ValueError("Dec 1 pilot source arms have different compiler identities")

        claim_dir = work / "claim"
        claim_dir.mkdir()
        claim_deadline = last_child_start = budget = None
        if cuda:
            reserve = paired.RELEASE_RESERVE_SECONDS + (policy.term_grace_millis + policy.poll_millis) / 1000
            budget = (len(SAMPLES) + 1) * policy.deadline_seconds + reserve
            claim_deadline = time.monotonic() + budget
            last_child_start = claim_deadline - reserve - policy.deadline_seconds
        payload, selection = choose_card(
            contract["policy"], work, deadline_monotonic=last_child_start
        )
        if selection is not None:
            receipt["cuda_card_selection"] = selection
        bound = {}

        def bind(chosen):
            bound["ran"] = terminal.ran_contract(contract, receipt.get("cuda_card_selection"))
            proof.write_json(policy_path, bound["ran"]["policy"])
            bound["policy"] = load_policy(policy_path)
            receipt["hardware"] = paired.hardware(args.backend, bound["policy"])
            if cuda:
                receipt["hardware"]["capability"] = terminal.require_sm120(chosen["cudaDeviceUuid"])
                for _, arm_env in executables.values():
                    arm_env["CUDA_VISIBLE_DEVICES"] = chosen["cudaDeviceUuid"]

        def claim_policy(chosen):
            if budget is None:
                return bound["policy"]
            proof.write_json(claim_dir / "policy.json", dict(chosen, deadlineSeconds=budget))
            return load_policy(claim_dir / "policy.json")

        bind(payload)
        observations = {}
        limits = _sample_limits(contract["policy"])
        with claim_chosen_card(
            args.backend,
            contract["policy"],
            payload,
            selection,
            claim_dir,
            env,
            claim_policy=claim_policy,
            rebind=bind,
            record=receipt,
            claim_with=execution_claim,
            original_deadline_monotonic=claim_deadline,
        ) as claim:
            policy, ran = bound["policy"], bound["ran"]
            receipt["physical_claim"] = claim
            cooldown = float(contract["settings"].get("inter_sample_cooldown_seconds", 0.0))
            for index, (name, arm) in enumerate(SAMPLES):
                if index > 0 and cooldown > 0.0:
                    time.sleep(cooldown)
                binary, arm_env = executables[arm]
                run = work / name
                try:
                    paired.invoke(
                        binary,
                        work / arm,
                        run,
                        arm_env,
                        policy,
                        env,
                        last_child_start=last_child_start,
                    )
                    for leaf, cap in limits.items():
                        if leaf != "guard.jsonl":
                            source_pair.bounded_owned_file(run / leaf, work, cap)
                    observations[name] = read_sample(name, run, profile, ran)
                finally:
                    receipt["files"].update(terminal.collect_sample(name, run, limits, artifact, work))
        if claim.get("post_execution_verified") is not True:
            raise ValueError("Dec 1 pilot physical resource release verification failed")
        receipt["comparison_result"] = summarize(observations, preflight_rows[0])
        if receipt["comparison_result"]["status"] != "pass":
            raise ValueError("Dec 1 pilot comparison status is " + receipt["comparison_result"]["status"])
        receipt["accepted"] = True
    except BaseException as error:
        receipt["failure"] = proof.redact(str(error), env)[:4096]
        record_selection_refusal(receipt, error)
        raise
    finally:
        try:
            paired.remove_source_worktrees(work, sources)
            if not cuda:
                paired.remove_work(work, work_root)
        except (OSError, ValueError, subprocess.SubprocessError):
            receipt["accepted"] = False
            receipt["cleanup_failed"] = True
            raise
        finally:
            proof.write_json(artifact / "receipt.json", receipt)


def verify(args, contract, profile):
    tmp = Path(os.environ["RUNNER_TEMP"])
    receipt = terminal.load_json(
        source_pair.bounded_owned_file(args.output / "receipt.json", tmp, source_pair.MIB)
    )
    if (
        any(
            receipt.get(key) != value
            for key, value in {**contract, **source_pair.attempt_identity(os.environ)}.items()
        )
        or type(receipt.get("accepted")) is not bool
    ):
        raise ValueError("Dec 1 pilot receipt differs from the current exact plan or attempt")
    if (
        terminal.ran_contract(
            contract,
            receipt.get("cuda_card_selection"),
            receipt.get(SELECTION_REFUSAL),
            unstarted=not receipt["accepted"] and "physical_claim" not in receipt,
        )
        is None
        and (receipt["accepted"] or "physical_claim" in receipt or receipt["files"])
    ):
        raise ValueError("a refused card selection cannot report a claim, child files or acceptance")
    limits = _sample_limits(contract["policy"])
    allowed = {f"{name}.{leaf}": cap for name, _ in SAMPLES for leaf, cap in limits.items()}
    if {item.name for item in args.output.iterdir()} != {"receipt.json", *receipt["files"]}:
        raise ValueError("unexpected Dec 1 pilot upload files")
    for name, item in receipt["files"].items():
        if name not in allowed or item["path"] != name:
            raise ValueError("unexpected Dec 1 pilot artifact position")
        path = source_pair.bounded_owned_file(args.output / name, tmp, allowed[name])
        if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError("Dec 1 pilot upload artifact changed")
    if not receipt["accepted"]:
        return
    required = set(allowed) - {f"{name}.guard.jsonl" for name, _ in SAMPLES}
    if not required <= receipt["files"].keys() or receipt["physical_claim"].get("post_execution_verified") is not True:
        raise ValueError("accepted Dec 1 pilot receipt lacks complete supervised sample evidence")
    if set(receipt.get("arms", {})) != set(ARMS):
        raise ValueError("accepted Dec 1 pilot receipt lacks both compiled arms")
    preflight_rows = []
    for arm in ARMS:
        build = receipt["arms"][arm]
        terminal.verify_build(contract, arm, build)
        preflight_rows.append(verify_preflight(build["preflight_stdout"], profile.name, args.backend))
    if preflight_rows[0] != preflight_rows[1]:
        raise ValueError("retained Dec 1 pilot arms resolved different preflight metadata")
    if source_pair.compiler_identity(receipt["arms"]["base"]) != source_pair.compiler_identity(
        receipt["arms"]["head"]
    ):
        raise ValueError("Dec 1 pilot compiler identity changed between arms")
    ran = terminal.ran_contract(contract, receipt.get("cuda_card_selection"), receipt.get(SELECTION_REFUSAL))
    if ran is None:
        raise ValueError("a refused card selection cannot report accepted Dec 1 pilot samples")
    if "cuda_card_selection" in receipt:
        require_claimed_card(receipt["physical_claim"], ran["policy"])
    observations = {name: read_sample(name, args.output, profile, ran, upload=True) for name, _ in SAMPLES}
    verified = summarize(observations, preflight_rows[0])
    if verified != receipt["comparison_result"] or verified["status"] != "pass":
        raise ValueError("Dec 1 pilot upload does not reproduce its acceptance decision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--verify-artifacts", action="store_true")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--request-env", required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env], object_pairs_hook=unique_object)
    profile = validate_request(args.backend, request)
    contract = plan(args.backend, request, args.expected_sha)
    if args.plan:
        print(json.dumps(contract, sort_keys=True))
    elif args.output is None:
        parser.error("a fresh attempt-owned proof directory is required")
    elif args.verify_artifacts:
        verify(args, contract, profile)
    else:
        execute(args, contract, profile)


if __name__ == "__main__":
    main()
