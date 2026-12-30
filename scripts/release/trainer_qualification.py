#!/usr/bin/env python3
"""Independent CPU reader, regrader, and controlled-storage evidence manager for SW-F413 trainer qualification.

Retains compact, versioned, regradable evidence for Glimmer and Qwen4 on MLX and Candle CUDA
beyond GitHub Actions artifact expiry (under DEV_HOST_ROOT controlled storage), binds hashes
to actual loaded bytes, source, executable, device, replay inputs and rule version, validates
relevant source diffs without expiring unrelated proofs, and reports qualification by family,
backend and objective so a broken backend can never hide behind another backend's score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EVIDENCE_SCHEMA = "trainer-qualification-evidence-v1"
RULE_VERSION = "sw-f413-trainer-qualification-rules-v1"
MATRIX_SCHEMA = "trainer-qualification-matrix-v1"
STORAGE_INDEX_SCHEMA = "trainer-qualification-storage-index-v1"
HISTORICAL_GLIMMER_TRAINING_SCHEMA = "glimmer-native-training-receipt-v2"

FAMILIES = ("glimmer", "qwen4")
BACKENDS = ("mlx", "candle-cuda")
OBJECTIVES = ("numerical", "supervised", "grpo")

BACKEND_REQUIRED_DEVICE = {
    "mlx": "mlx-metal",
    "candle-cuda": "candle-cuda",
}

NATIVE_FIDELITY = "native-fidelity"
REFERENCE_PARITY_ONLY = "reference-parity-only"
FIDELITY_STATUSES = (NATIVE_FIDELITY, REFERENCE_PARITY_ONLY)

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TAGGED_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# Matches crates/llm/test-support/training_audit.rs::AuditTolerances::f32_strict()
F32_TOLERANCES = {
    "scalar_abs": 2e-4,
    "scalar_rel": 2e-4,
    "kl_abs": 2e-4,
    "kl_rel": 5e-3,
    "grad_abs": 2e-2,
    "grad_rel": 7e-2,
    "grad_min_cosine": 0.995,
    "moment_abs": 1e-3,
    "moment_rel": 2e-2,
    "master_abs": 2e-2,
    "master_rel": 7e-2,
    "master_delta_min_cosine": 0.995,
    "fd_abs": 2e-3,
    "fd_rel": 2e-2,
    "kl_grad_diff_abs": 5e-4,
    "kl_grad_diff_rel": 2e-2,
    "kl_grad_diff_min_cosine": 0.999,
}

# Matches crates/llm/test-support/training_audit.rs::AuditTolerances::bf16_strict()
BF16_TOLERANCES = {
    "scalar_abs": 2.5e-2,
    "scalar_rel": 3e-2,
    "kl_abs": 1e-2,
    "kl_rel": 0.25,
    "grad_abs": 0.12,
    "grad_rel": 0.35,
    "grad_min_cosine": 0.60,
    "moment_abs": 5e-2,
    "moment_rel": 0.35,
    "master_abs": 0.12,
    "master_rel": 0.55,
    "master_delta_min_cosine": None,
    "fd_abs": 5e-2,
    "fd_rel": 0.25,
    "kl_grad_diff_abs": 8e-2,
    "kl_grad_diff_rel": 0.35,
    "kl_grad_diff_min_cosine": 0.90,
}

# Matches crates/llm/test-support/learning_and_resume.rs::SUPERVISED_PREREG
SUPERVISED_PREREG = {
    "min_ce_drop": 0.05,
    "min_preference_gain": 0.05,
    "max_frozen_control_drift": 1e-4,
    "min_update_steps": 3,
}

# Matches crates/llm/test-support/learning_and_resume.rs::GRPO_PREREG
GRPO_PREREG = {
    "min_expected_reward_gain": 0.015,
    "min_odds_ratio_gain": 1.05,
    "max_frozen_control_drift": 1e-4,
    "max_replay_logprob_err": 2e-3,
    "min_update_steps": 3,
}

RESUME_MAX_LOSS_DIFF = 1e-4
RESUME_MAX_TENSOR_DIFF = 1e-4
MAX_REPLAY_INPUT_BYTES = 64 * 1024 * 1024

# Registered SW-F413 manual proofs in scripts/ci/model-inference-proofs.json
TRAINER_QUALIFICATION_PROOFS = {
    ("glimmer", "mlx", "numerical"): {
        "binding": "mlx-llm/mlx_llm/models::qwen35::training::glimmer::tests::mlx_glimmer_tiny_independent_two_step_audit_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("glimmer", "mlx", "supervised"): {
        "binding": "mlx-llm/mlx_llm/models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_supervised_learning_export_resume_and_controls_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("glimmer", "mlx", "grpo"): {
        "binding": "mlx-llm/mlx_llm/models::qwen35::training::glimmer::learning_and_resume::mlx_glimmer_grpo_learning_export_resume_and_controls_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("glimmer", "candle-cuda", "numerical"): {
        "binding": "candle-llm/candle_llm/models::llama::glimmer_training::proof::candle_glimmer_tiny_independent_two_step_audit_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
    ("glimmer", "candle-cuda", "supervised"): {
        "binding": "candle-llm/candle_llm/models::llama::glimmer_training::learning_and_resume::candle_glimmer_supervised_learning_export_resume_and_controls_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
    ("glimmer", "candle-cuda", "grpo"): {
        "binding": "candle-llm/candle_llm/models::llama::glimmer_training::learning_and_resume::candle_glimmer_grpo_learning_export_resume_and_controls_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
    ("qwen4", "mlx", "numerical"): {
        "binding": "mlx-llm/mlx_llm/models::qwen35::training::tests::mlx_qwen4_tiny_independent_two_step_audit_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("qwen4", "mlx", "supervised"): {
        "binding": "mlx-llm/mlx_llm/learning_and_resume_tests::mlx_qwen4_supervised_learning_export_resume_and_controls_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("qwen4", "mlx", "grpo"): {
        "binding": "mlx-llm/mlx_llm/learning_and_resume_tests::mlx_qwen4_grpo_learning_export_resume_and_controls_proof",
        "backend": "mlx",
        "configuration": None,
    },
    ("qwen4", "candle-cuda", "numerical"): {
        "binding": "candle-llm/candle_llm/models::qwen35::training::tests::candle_qwen4_tiny_independent_two_step_audit_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
    ("qwen4", "candle-cuda", "supervised"): {
        "binding": "candle-llm/candle_llm/learning_and_resume_tests::candle_qwen4_supervised_learning_export_resume_and_controls_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
    ("qwen4", "candle-cuda", "grpo"): {
        "binding": "candle-llm/candle_llm/learning_and_resume_tests::candle_qwen4_grpo_learning_export_resume_and_controls_proof",
        "backend": "candle-cuda",
        "configuration": "source-fixed-candle-cuda",
    },
}

_BINDING_TO_SCOPE = {
    (spec["binding"], spec["backend"]): key
    for key, spec in TRAINER_QUALIFICATION_PROOFS.items()
}

# Source-diff relevance rules: exact prefixes/files that invalidate a (family, backend) proof.
# Unrelated paths (e.g., docs, media crates, opposite backend crate, opposite family testdata)
# never expire unaffected proofs.
SHARED_RELEVANT_EXACT = frozenset({
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "crates/llm/test-support/training_audit.rs",
    "crates/llm/test-support/learning_and_resume.rs",
    "crates/llm/test-support/qualification_evidence.rs",
    "scripts/release/trainer_qualification.py",
})

SHARED_RELEVANT_PREFIXES = (
    "crates/contracts/core-llm/src/training",
    "crates/contracts/core-llm/src/adapter",
    "crates/kernels/",
)

FAMILY_RELEVANT_PREFIXES = {
    "glimmer": (
        "crates/llm/testdata/glimmer/",
        "release/glimmer-official-manifest.json",
        "scripts/release/glimmer_training.py",
    ),
    "qwen4": (
        "crates/llm/testdata/qwen4/",
        "release/qwen4-official-manifest.json",
        "release/qwen4-lora-fixture.json",
        "scripts/release/qwen4_lora.py",
    ),
}

# Backend + family scoped crate paths. Shared backend infrastructure (e.g., Cargo.toml, lib.rs,
# primitives/lora) affects both families on that backend; family-specific training modules affect
# only their own family on that backend.
BACKEND_SHARED_PREFIXES = {
    "mlx": (
        "crates/llm/mlx-llm/Cargo.toml",
        "crates/llm/mlx-llm/src/lib.rs",
        "crates/llm/mlx-llm/src/primitives/",
        "crates/llm/mlx-llm/src/models/qwen35/training.rs",
        "crates/llm/mlx-llm/src/models/qwen35/training/supervised.rs",
        "crates/llm/mlx-llm/src/models/qwen35/training/grpo.rs",
    ),
    "candle-cuda": (
        "crates/llm/candle-llm/Cargo.toml",
        "crates/llm/candle-llm/src/lib.rs",
        "crates/llm/candle-llm/src/primitives/",
    ),
}

BACKEND_FAMILY_PREFIXES = {
    ("mlx", "glimmer"): (
        "crates/llm/mlx-llm/src/models/qwen35/training/glimmer",
        "crates/llm/mlx-llm/src/models/glimmer",
        "crates/llm/mlx-llm/src/primitives/glimmer_lora.rs",
        "crates/llm/mlx-llm/src/provider/glimmer",
    ),
    ("mlx", "qwen4"): (
        "crates/llm/mlx-llm/src/models/qwen35.rs",
        "crates/llm/mlx-llm/src/models/qwen35/training/tests.rs",
        "crates/llm/mlx-llm/src/learning_and_resume_tests.rs",
        "crates/llm/mlx-llm/src/models/qwen35/qwen4",
        "crates/llm/mlx-llm/src/provider/qwen4",
    ),
    ("candle-cuda", "glimmer"): (
        "crates/llm/candle-llm/src/models/llama.rs",
        "crates/llm/candle-llm/src/models/llama/glimmer",
    ),
    ("candle-cuda", "qwen4"): (
        "crates/llm/candle-llm/src/models/qwen35.rs",
        "crates/llm/candle-llm/src/models/qwen35/training",
        "crates/llm/candle-llm/src/models/qwen35/lora",
        "crates/llm/candle-llm/src/models/qwen35/qwen4",
        "crates/llm/candle-llm/src/learning_and_resume_tests.rs",
    ),
}


def demand(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_relpath(rel: str) -> PurePosixPath:
    demand(isinstance(rel, str) and bool(rel) and "\\" not in rel and ":" not in rel,
           f"unsafe relative path: {rel!r}")
    p = PurePosixPath(rel)
    demand(not p.is_absolute() and ".." not in p.parts and all(part not in ("", ".") for part in p.parts),
           f"path traversal or non-normalized relative path forbidden: {rel!r}")
    return p


def _ensure_no_symlink_under(root: Path, target: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"symlink root forbidden under controlled storage: {root}")
    resolved_root = root.resolve()
    current = target
    while True:
        if current.is_symlink():
            raise ValueError(f"symlink path forbidden under controlled storage: {current}")
        if current.resolve() == resolved_root:
            return
        if current == current.parent:
            raise ValueError(f"path escapes controlled storage root: {target}")
        current = current.parent


def _reject_any_symlink_in_tree(root: Path) -> None:
    if root.is_symlink():
        raise ValueError(f"symlink path forbidden: {root}")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in (*dirnames, *filenames):
            p = base / name
            if p.is_symlink():
                raise ValueError(f"symlink path forbidden under {root}: {p}")


def classify_proof_binding(binding: str, backend: str) -> tuple[str, str, str] | None:
    """Return (family, backend, objective) if binding is a registered SW-F413 trainer proof."""
    return _BINDING_TO_SCOPE.get((binding, backend))


# ---------------------------------------------------------------------------
# Controlled storage beyond Actions expiry (dev-host compliant)
# ---------------------------------------------------------------------------

def controlled_storage_root(env: dict[str, str] | None = None, override: Path | None = None) -> Path:
    """Resolve controlled storage root from explicit override, TRAINER_QUALIFICATION_EVIDENCE_DIR, or DEV_HOST_ROOT.

    Never hardcodes machine-local paths; derives storage under DEV_HOST_ROOT/campaigns/inference/trainer-qualification.
    """
    if override is not None:
        return override
    source_env = os.environ if env is None else env
    explicit = source_env.get("TRAINER_QUALIFICATION_EVIDENCE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    dev_host_root = source_env.get("DEV_HOST_ROOT", "").strip()
    demand(bool(dev_host_root), "DEV_HOST_ROOT or TRAINER_QUALIFICATION_EVIDENCE_DIR is required for controlled storage")
    return Path(dev_host_root) / "campaigns" / "inference" / "trainer-qualification"


def persist_evidence_bundle(
    bundle: dict[str, Any],
    storage_root: Path,
    *,
    campaign_id: str,
    replay_files: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Persist a compact, versioned evidence bundle and its replay inputs into controlled storage."""
    demand(isinstance(campaign_id, str) and CAMPAIGN_ID_RE.fullmatch(campaign_id),
           f"invalid campaign_id: {campaign_id!r}")
    family = bundle.get("family")
    backend = bundle.get("backend")
    objective = bundle.get("objective")
    demand(family in FAMILIES and backend in BACKENDS and objective in OBJECTIVES,
           "bundle must declare valid family, backend and objective before persistence")
    demand(isinstance(bundle.get("binding_digest"), str) and SHA256_RE.fullmatch(bundle["binding_digest"]),
           "bundle must carry a valid binding_digest before persistence")

    if storage_root.is_symlink():
        raise ValueError("controlled storage root cannot be a symlink")
    storage_root.mkdir(parents=True, exist_ok=True)
    if storage_root.is_symlink():
        raise ValueError("controlled storage root cannot be a symlink")

    raw_bytes = canonical_bytes(bundle)
    bundle_sha = hashlib.sha256(raw_bytes).hexdigest()
    target_dir = storage_root / campaign_id / "evidence" / family / backend / objective / bundle_sha[:16]
    _ensure_no_symlink_under(storage_root, target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_symlink_under(storage_root, target_dir)

    evidence_path = target_dir / "evidence.json"
    sha_path = target_dir / "evidence.json.sha256"
    _ensure_no_symlink_under(storage_root, evidence_path)
    _ensure_no_symlink_under(storage_root, sha_path)
    evidence_path.write_bytes(raw_bytes)
    sha_path.write_text(f"{bundle_sha}  evidence.json\n", encoding="utf-8", newline="\n")

    replay_spec = bundle.get("replay_inputs", {})
    if replay_files is not None:
        demand(isinstance(replay_spec, dict), "bundle replay_inputs must be a mapping")
        replay_dir = target_dir / "replay_inputs"
        _ensure_no_symlink_under(storage_root, replay_dir)
        replay_dir.mkdir(parents=True, exist_ok=True)
        for name, meta in replay_spec.items():
            demand(isinstance(meta, dict) and "relpath" in meta, f"replay input {name!r} missing relpath")
            rel = _safe_relpath(meta["relpath"])
            demand(name in replay_files, f"missing replay input payload bytes for {name!r}")
            payload = replay_files[name]
            demand(isinstance(payload, (bytes, bytearray)), f"replay input payload for {name!r} must be bytes")
            demand(len(payload) <= MAX_REPLAY_INPUT_BYTES, f"replay input {name!r} exceeds size cap")
            actual_sha = hashlib.sha256(payload).hexdigest()
            demand(len(payload) == meta.get("bytes") and actual_sha == meta.get("sha256"),
                   f"replay input {name!r} bytes or sha256 differ from declared binding")
            dest = replay_dir / Path(*rel.parts)
            _ensure_no_symlink_under(storage_root, dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _ensure_no_symlink_under(storage_root, dest)
            dest.write_bytes(payload)

    index_path = storage_root / campaign_id / "storage-index.json"
    _ensure_no_symlink_under(storage_root, index_path)
    if index_path.exists():
        index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        demand(index_doc.get("schema") == STORAGE_INDEX_SCHEMA, "corrupt controlled storage index schema")
    else:
        index_doc = {"schema": STORAGE_INDEX_SCHEMA, "campaign_id": campaign_id, "entries": []}

    rel_dir = target_dir.relative_to(storage_root).as_posix()
    entry = {
        "family": family,
        "backend": backend,
        "objective": objective,
        "rule_version": bundle.get("rule_version"),
        "source_sha": bundle.get("source", {}).get("revision"),
        "binding_digest": bundle["binding_digest"],
        "evidence_sha256": bundle_sha,
        "relative_dir": rel_dir,
    }
    entries = [e for e in index_doc["entries"] if e.get("evidence_sha256") != bundle_sha]
    entries.append(entry)
    index_doc["entries"] = sorted(entries, key=lambda e: (e["family"], e["backend"], e["objective"], e["evidence_sha256"]))
    index_path.write_text(
        json.dumps(index_doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return entry | {"evidence_dir": str(target_dir)}


def load_evidence_bundle(bundle_dir: Path, *, storage_root: Path | None = None) -> dict[str, Any]:
    """Load and authenticate a retained evidence bundle and its replay inputs from controlled storage."""
    check_root = storage_root if storage_root is not None else bundle_dir
    _ensure_no_symlink_under(check_root, bundle_dir)
    evidence_path = bundle_dir / "evidence.json"
    sha_path = bundle_dir / "evidence.json.sha256"
    _ensure_no_symlink_under(check_root, evidence_path)
    _ensure_no_symlink_under(check_root, sha_path)
    demand(evidence_path.is_file() and sha_path.is_file(), f"missing evidence.json or sha256 seal in {bundle_dir}")
    expected_line = sha_path.read_text(encoding="utf-8").strip()
    expected_sha = expected_line.split()[0] if expected_line else ""
    demand(SHA256_RE.fullmatch(expected_sha), "invalid evidence.json.sha256 format")
    actual_sha = file_sha256(evidence_path)
    demand(actual_sha == expected_sha, "tampered evidence.json: digest mismatch against evidence.json.sha256")
    bundle = json.loads(evidence_path.read_text(encoding="utf-8"))
    demand(isinstance(bundle, dict), "evidence.json must contain a JSON object")

    replay_spec = bundle.get("replay_inputs")
    if isinstance(replay_spec, dict) and replay_spec:
        replay_dir = bundle_dir / "replay_inputs"
        _ensure_no_symlink_under(check_root, replay_dir)
        demand(replay_dir.is_dir(), f"missing replay_inputs directory in {bundle_dir}")
        for name, meta in replay_spec.items():
            demand(isinstance(meta, dict) and "relpath" in meta, f"invalid replay input metadata: {name}")
            rel = _safe_relpath(meta["relpath"])
            file_path = replay_dir / Path(*rel.parts)
            _ensure_no_symlink_under(check_root, file_path)
            demand(file_path.is_file(), f"missing replay input file on disk: {rel}")
            size = file_path.stat().st_size
            digest = file_sha256(file_path)
            demand(size == meta.get("bytes") and digest == meta.get("sha256"),
                   f"tampered replay input file on disk: {name}")
    return bundle


# ---------------------------------------------------------------------------
# Cryptographic binding seal
# ---------------------------------------------------------------------------

BINDING_FIELDS = (
    "schema",
    "rule_version",
    "family",
    "backend",
    "objective",
    "source",
    "executable",
    "device",
    "loaded_bytes",
    "replay_inputs",
)


def compute_binding_digest(bundle: dict[str, Any]) -> str:
    payload = {field: value for field, value in bundle.items() if field != "binding_digest"}
    return canonical_sha256(payload)


def seal_evidence_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    sealed = dict(bundle)
    sealed["binding_digest"] = compute_binding_digest(sealed)
    return sealed


# ---------------------------------------------------------------------------
# Independent CPU numerical and learning math primitives
# ---------------------------------------------------------------------------

def _as_float_list(value: Any, label: str) -> list[float]:
    demand(isinstance(value, list) and len(value) > 0 and all(is_number(x) for x in value),
           f"{label} must be a non-empty list of finite numbers")
    return [float(x) for x in value]


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(math.fsum(x * x for x in vec))


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    demand(len(a) == len(b) and len(a) > 0, "vector length mismatch")
    return max(abs(x - y) for x, y in zip(a, b))


def _rel_l2_diff(a: list[float], b: list[float]) -> float:
    demand(len(a) == len(b) and len(a) > 0, "vector length mismatch")
    diff = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)))
    ref = _l2_norm(b)
    return diff / max(ref, 1e-12)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    demand(len(a) == len(b) and len(a) > 0, "vector length mismatch")
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return math.fsum(x * y for x, y in zip(a, b)) / (na * nb)


def _check_scalar(label: str, observed: Any, expected: Any, abs_tol: float, rel_tol: float, errors: list[str]) -> None:
    if not (is_number(observed) and is_number(expected)):
        errors.append(f"{label}: non-finite or missing scalar")
        return
    obs, exp = float(observed), float(expected)
    diff = abs(obs - exp)
    limit = max(abs_tol, rel_tol * abs(exp))
    if diff > limit:
        errors.append(f"{label}: diff {diff:.6g} exceeds limit {limit:.6g} (obs={obs:.6g}, exp={exp:.6g})")


def _check_vector(
    label: str,
    observed: Any,
    expected: Any,
    abs_tol: float,
    rel_tol: float,
    min_cosine: float | None,
    errors: list[str],
) -> None:
    try:
        obs = _as_float_list(observed, f"{label}.observed")
        exp = _as_float_list(expected, f"{label}.expected")
    except ValueError as exc:
        errors.append(str(exc))
        return
    if len(obs) != len(exp):
        errors.append(f"{label}: length mismatch ({len(obs)} vs {len(exp)})")
        return
    mad = _max_abs_diff(obs, exp)
    rel = _rel_l2_diff(obs, exp)
    if mad > abs_tol and rel > rel_tol:
        errors.append(f"{label}: max_abs={mad:.6g} > {abs_tol:.6g} and rel_l2={rel:.6g} > {rel_tol:.6g}")
    if min_cosine is not None and _l2_norm(exp) > 1e-8:
        cos = _cosine_similarity(obs, exp)
        if cos < min_cosine:
            errors.append(f"{label}: cosine {cos:.6g} < {min_cosine:.6g}")


# ---------------------------------------------------------------------------
# Section validators & independent CPU regrader (AC1 & AC2)
# ---------------------------------------------------------------------------

def _validate_bindings(
    bundle: dict[str, Any],
    *,
    expected_family: str | None,
    expected_backend: str | None,
    expected_objective: str | None,
    expected_rule_version: str,
    expected_source_sha: str | None,
    errors: list[str],
) -> None:
    if bundle.get("schema") != EVIDENCE_SCHEMA:
        errors.append(f"unsupported evidence schema: {bundle.get('schema')!r}")
    if bundle.get("rule_version") != expected_rule_version:
        errors.append(f"stale or mismatched rule_version: {bundle.get('rule_version')!r} != {expected_rule_version!r}")

    family = bundle.get("family")
    backend = bundle.get("backend")
    objective = bundle.get("objective")
    if family not in FAMILIES:
        errors.append(f"unknown family: {family!r}")
    if backend not in BACKENDS:
        errors.append(f"unknown backend: {backend!r}")
    if objective not in OBJECTIVES:
        errors.append(f"unknown objective: {objective!r}")

    if expected_family is not None and family != expected_family:
        errors.append(f"swapped family: got {family!r}, expected {expected_family!r}")
    if expected_backend is not None and backend != expected_backend:
        errors.append(f"swapped backend: got {backend!r}, expected {expected_backend!r}")
    if expected_objective is not None and objective != expected_objective:
        errors.append(f"swapped objective: got {objective!r}, expected {expected_objective!r}")

    # Source binding
    source = bundle.get("source")
    if not isinstance(source, dict):
        errors.append("missing source binding")
    else:
        rev = source.get("revision")
        tree = source.get("tree")
        closure_sha = source.get("source_closure_sha256")
        if not (isinstance(rev, str) and SHA40_RE.fullmatch(rev)):
            errors.append("invalid source.revision")
        if not (isinstance(tree, str) and SHA40_RE.fullmatch(tree)):
            errors.append("invalid source.tree")
        if not (isinstance(closure_sha, str) and SHA256_RE.fullmatch(closure_sha)):
            errors.append("invalid source.source_closure_sha256")
        if expected_source_sha is not None and rev != expected_source_sha:
            errors.append(f"stale source revision: {rev!r} != {expected_source_sha!r}")

    # Executable binding
    exe = bundle.get("executable")
    if not isinstance(exe, dict):
        errors.append("missing executable binding")
    else:
        if not (isinstance(exe.get("sha256"), str) and SHA256_RE.fullmatch(exe["sha256"])):
            errors.append("invalid executable.sha256")
        for key in ("package", "target", "fqn", "cargo_profile"):
            if not (isinstance(exe.get(key), str) and exe[key].strip()):
                errors.append(f"missing executable.{key}")
        feats = exe.get("cargo_features")
        if not (isinstance(feats, list) and "model-inference-proof" in feats):
            errors.append("executable.cargo_features must include model-inference-proof")
        expected_proof = TRAINER_QUALIFICATION_PROOFS.get((family, backend, objective))
        if (
            expected_proof is not None
            and all(isinstance(exe.get(k), str) and exe[k].strip() for k in ("package", "target", "fqn"))
        ):
            actual_binding = f"{exe['package']}/{exe['target']}/{exe['fqn']}"
            if actual_binding != expected_proof["binding"]:
                errors.append(
                    f"swapped executable binding: got {actual_binding!r}, expected {expected_proof['binding']!r}"
                )

    # Device binding
    device = bundle.get("device")
    if not isinstance(device, dict):
        errors.append("missing device binding")
    else:
        if device.get("backend") != backend:
            errors.append(f"device.backend mismatch: {device.get('backend')!r} != {backend!r}")
        actual_devices = device.get("actual_devices")
        required_dev = BACKEND_REQUIRED_DEVICE.get(backend)
        if not (isinstance(actual_devices, list) and actual_devices and all(isinstance(d, str) for d in actual_devices)):
            errors.append("missing device.actual_devices")
        elif required_dev and required_dev not in actual_devices:
            errors.append(f"device witness mismatch: {required_dev} absent from {actual_devices}")
        if not (isinstance(device.get("hardware_id"), str) and device["hardware_id"].strip()):
            errors.append("missing device.hardware_id")

    # Actual loaded bytes binding
    loaded = bundle.get("loaded_bytes")
    if not isinstance(loaded, dict) or not loaded:
        errors.append("missing loaded_bytes binding")
    else:
        for slot, meta in loaded.items():
            if not (isinstance(slot, str) and slot and isinstance(meta, dict)
                    and is_int(meta.get("bytes")) and meta["bytes"] > 0
                    and isinstance(meta.get("sha256"), str) and SHA256_RE.fullmatch(meta["sha256"])
                    and isinstance(meta.get("path"), str) and meta["path"].strip()):
                errors.append(f"invalid loaded_bytes entry: {slot!r}")

    # Replay inputs binding
    replay = bundle.get("replay_inputs")
    if not isinstance(replay, dict) or not replay:
        errors.append("missing replay_inputs binding")
    else:
        for name, meta in replay.items():
            if not (isinstance(name, str) and name and isinstance(meta, dict)
                    and is_int(meta.get("bytes")) and meta["bytes"] > 0
                    and isinstance(meta.get("sha256"), str) and SHA256_RE.fullmatch(meta["sha256"])):
                errors.append(f"invalid replay_inputs entry: {name!r}")
            else:
                try:
                    _safe_relpath(meta.get("relpath", ""))
                except ValueError as exc:
                    errors.append(str(exc))

    # Cryptographic binding digest (tamper detection)
    recorded_digest = bundle.get("binding_digest")
    if not (isinstance(recorded_digest, str) and SHA256_RE.fullmatch(recorded_digest)):
        errors.append("missing or malformed binding_digest")
    else:
        try:
            recomputed = compute_binding_digest(bundle)
            if recomputed != recorded_digest:
                errors.append("tampered evidence: binding_digest does not match canonical bindings")
        except (TypeError, ValueError) as exc:
            errors.append(f"cannot compute binding_digest: {exc}")


def _regrade_numerical_precision_half(
    label: str,
    half: Any,
    tol: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    if not isinstance(half, dict):
        errors.append(f"missing {label} numerical evidence")
        return {}
    ref = half.get("reference")
    if not isinstance(ref, dict):
        errors.append(f"missing {label}.reference numerical expectations")
        return {}

    # 1. Loss terms (total, supervised/policy, kl)
    obs_loss = half.get("loss_terms")
    ref_loss = ref.get("loss_terms")
    if not (isinstance(obs_loss, dict) and isinstance(ref_loss, dict) and obs_loss and obs_loss.keys() == ref_loss.keys()):
        errors.append(f"{label}: missing or mismatched loss_terms")
    else:
        for key in sorted(ref_loss):
            is_kl = "kl" in key.lower()
            _check_scalar(
                f"{label}.loss_terms.{key}",
                obs_loss[key],
                ref_loss[key],
                tol["kl_abs"] if is_kl else tol["scalar_abs"],
                tol["kl_rel"] if is_kl else tol["scalar_rel"],
                errors,
            )

    # 2. Gradients
    obs_grads = half.get("gradients")
    ref_grads = ref.get("gradients")
    if not (isinstance(obs_grads, dict) and isinstance(ref_grads, dict) and obs_grads and obs_grads.keys() == ref_grads.keys()):
        errors.append(f"{label}: missing or mismatched gradients")
    else:
        for key in sorted(ref_grads):
            _check_vector(
                f"{label}.gradients.{key}",
                obs_grads[key],
                ref_grads[key],
                tol["grad_abs"],
                tol["grad_rel"],
                tol["grad_min_cosine"],
                errors,
            )

    # 3. Optimizer state (step, m, v, master, prev_master + master_delta)
    obs_opt = half.get("optimizer_state")
    ref_opt = ref.get("optimizer_state")
    if not (isinstance(obs_opt, dict) and isinstance(ref_opt, dict)):
        errors.append(f"{label}: missing optimizer_state")
    else:
        if not (is_int(obs_opt.get("step")) and obs_opt.get("step") == ref_opt.get("step") and obs_opt["step"] >= 1):
            errors.append(f"{label}: optimizer_state.step mismatch or invalid")
        for field, abs_k, rel_k in (
            ("m", "moment_abs", "moment_rel"),
            ("v", "moment_abs", "moment_rel"),
            ("master", "master_abs", "master_rel"),
        ):
            o_map = obs_opt.get(field)
            r_map = ref_opt.get(field)
            if not (isinstance(o_map, dict) and isinstance(r_map, dict) and o_map and o_map.keys() == r_map.keys()):
                errors.append(f"{label}: missing or mismatched optimizer_state.{field}")
                continue
            for key in sorted(r_map):
                _check_vector(
                    f"{label}.optimizer_state.{field}.{key}",
                    o_map[key],
                    r_map[key],
                    tol[abs_k],
                    tol[rel_k],
                    None,
                    errors,
                )

        prev_map = obs_opt.get("prev_master")
        if prev_map is None:
            prev_map = ref_opt.get("prev_master")
        o_master = obs_opt.get("master")
        r_master = ref_opt.get("master")
        if not (
            isinstance(prev_map, dict)
            and isinstance(o_master, dict)
            and isinstance(r_master, dict)
            and prev_map
            and prev_map.keys() == r_master.keys()
            and o_master.keys() == r_master.keys()
        ):
            errors.append(f"{label}: missing or mismatched optimizer_state.prev_master")
        else:
            for key in sorted(r_master):
                try:
                    prev_vec = _as_float_list(prev_map[key], f"{label}.optimizer_state.prev_master.{key}")
                    obs_vec = _as_float_list(o_master[key], f"{label}.optimizer_state.master.{key}")
                    exp_vec = _as_float_list(r_master[key], f"{label}.optimizer_state.master.{key}")
                except ValueError as exc:
                    errors.append(str(exc))
                    continue
                if not (len(prev_vec) == len(obs_vec) == len(exp_vec)):
                    errors.append(f"{label}.optimizer_state.master_delta.{key}: length mismatch")
                    continue
                obs_delta = [a - p for a, p in zip(obs_vec, prev_vec)]
                exp_delta = [e - p for e, p in zip(exp_vec, prev_vec)]
                _check_vector(
                    f"{label}.optimizer_state.master_delta.{key}",
                    obs_delta,
                    exp_delta,
                    tol["master_abs"],
                    tol["master_rel"],
                    tol["master_delta_min_cosine"],
                    errors,
                )

    # 4. Central difference directional derivative check
    cd = half.get("central_diff")
    if not isinstance(cd, dict):
        errors.append(f"{label}: missing central_diff directional derivative check")
    else:
        _check_scalar(f"{label}.central_diff", cd.get("analytic"), cd.get("finite_diff"),
                      tol["fd_abs"], tol["fd_rel"], errors)

    # 5. KL gradient difference check
    kl_gd = half.get("kl_grad_diff")
    if not isinstance(kl_gd, dict):
        errors.append(f"{label}: missing kl_grad_diff check")
    else:
        _check_vector(
            f"{label}.kl_grad_diff",
            kl_gd.get("observed"),
            kl_gd.get("expected"),
            tol["kl_grad_diff_abs"],
            tol["kl_grad_diff_rel"],
            tol["kl_grad_diff_min_cosine"],
            errors,
        )

    return {"checked": True, "loss_keys": sorted(obs_loss) if isinstance(obs_loss, dict) else []}


def _regrade_numerical(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    numerical = bundle.get("numerical")
    if not isinstance(numerical, dict):
        errors.append("missing numerical evidence payload")
        return {}
    precision_mode = numerical.get("precision_mode")
    if precision_mode is None or precision_mode == "both":
        bf16_summary = _regrade_numerical_precision_half("numerical.bf16", numerical.get("bf16"), BF16_TOLERANCES, errors)
        fp32_summary = _regrade_numerical_precision_half("numerical.fp32", numerical.get("fp32"), F32_TOLERANCES, errors)
    elif precision_mode == "bf16":
        bf16_summary = _regrade_numerical_precision_half("numerical.bf16", numerical.get("bf16"), BF16_TOLERANCES, errors)
        fp32_summary = (
            _regrade_numerical_precision_half("numerical.fp32", numerical.get("fp32"), F32_TOLERANCES, errors)
            if numerical.get("fp32") is not None
            else {"checked": False}
        )
    elif precision_mode == "fp32":
        fp32_summary = _regrade_numerical_precision_half("numerical.fp32", numerical.get("fp32"), F32_TOLERANCES, errors)
        bf16_summary = (
            _regrade_numerical_precision_half("numerical.bf16", numerical.get("bf16"), BF16_TOLERANCES, errors)
            if numerical.get("bf16") is not None
            else {"checked": False}
        )
    else:
        errors.append(f"unsupported numerical.precision_mode: {precision_mode!r}")
        bf16_summary = {}
        fp32_summary = {}

    controls = numerical.get("mutation_controls")
    if not isinstance(controls, list) or not controls:
        errors.append("missing numerical.mutation_controls")
    else:
        seen = set()
        for row in controls:
            if not (isinstance(row, dict) and isinstance(row.get("control"), str) and row["control"]
                    and isinstance(row.get("rejected"), bool)
                    and is_number(row.get("observed_metric")) and is_number(row.get("threshold"))):
                errors.append(f"malformed mutation control entry: {row!r}")
                continue
            seen.add(row["control"])
            if row["rejected"] is not True:
                errors.append(f"failed mutation control: {row['control']} was not rejected")
            if float(row["observed_metric"]) <= float(row["threshold"]):
                errors.append(f"mutation control {row['control']} observed_metric did not exceed threshold")
        if len(seen) < 2:
            errors.append("numerical.mutation_controls must verify at least two distinct surviving mutations")
    return {"bf16": bf16_summary, "fp32": fp32_summary}


def _regrade_exported_adapter(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    adapter = bundle.get("exported_adapter")
    if not isinstance(adapter, dict):
        errors.append("missing exported_adapter evidence")
        return {}
    digest = adapter.get("digest")
    if not (isinstance(digest, str) and TAGGED_SHA256_RE.fullmatch(digest)):
        errors.append("invalid exported_adapter.digest")
    files = adapter.get("files")
    if not isinstance(files, dict) or not files:
        errors.append("missing exported_adapter.files")
    else:
        for fname, meta in files.items():
            if not (isinstance(meta, dict) and is_int(meta.get("bytes")) and meta["bytes"] > 0
                    and isinstance(meta.get("sha256"), str) and SHA256_RE.fullmatch(meta["sha256"])):
                errors.append(f"invalid exported_adapter.files[{fname!r}]")
    if adapter.get("loaded_for_scoring") is not True:
        errors.append("exported adapter was not loaded for independent held-out scoring")
    if bundle.get("family") == "qwen4" and adapter.get("source_bound_consumption") is not True:
        errors.append("qwen4 exported adapter lacks source-bound consumption on the audited build")
    return {"digest": digest}


def _regrade_resume_evidence(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    resume = bundle.get("resume_evidence")
    if not isinstance(resume, dict):
        errors.append("missing resume_evidence")
        return {}
    unint = resume.get("uninterrupted")
    res = resume.get("resumed")
    if not (isinstance(unint, dict) and isinstance(res, dict)):
        errors.append("resume_evidence requires both uninterrupted and resumed trajectories")
        return {}
    if not (is_int(res.get("cancel_after_step")) and res["cancel_after_step"] >= 1):
        errors.append("resume_evidence.resumed.cancel_after_step must be >= 1")
    if not (isinstance(res.get("checkpoint_sha256"), str) and SHA256_RE.fullmatch(res["checkpoint_sha256"])):
        errors.append("invalid resume_evidence.resumed.checkpoint_sha256")
    u_rng = unint.get("rng_cursor_sha256")
    r_rng = res.get("rng_cursor_sha256")
    if not (isinstance(u_rng, str) and SHA256_RE.fullmatch(u_rng)):
        errors.append("invalid resume_evidence.uninterrupted.rng_cursor_sha256")
    if not (isinstance(r_rng, str) and SHA256_RE.fullmatch(r_rng)):
        errors.append("invalid resume_evidence.resumed.rng_cursor_sha256")
    if isinstance(u_rng, str) and isinstance(r_rng, str) and SHA256_RE.fullmatch(u_rng) and SHA256_RE.fullmatch(r_rng):
        if u_rng != r_rng:
            errors.append("resume trajectory divergence in rng_cursor_sha256")
    u_next = unint.get("next_sample_id")
    r_next = res.get("next_sample_id")
    if not (isinstance(u_next, str) and u_next.strip()):
        errors.append("invalid resume_evidence.uninterrupted.next_sample_id")
    if not (isinstance(r_next, str) and r_next.strip()):
        errors.append("invalid resume_evidence.resumed.next_sample_id")
    if isinstance(u_next, str) and u_next.strip() and isinstance(r_next, str) and r_next.strip():
        if u_next != r_next:
            errors.append(f"resume trajectory divergence in next_sample_id: {u_next!r} != {r_next!r}")
    for key in ("final_adapter_sha256", "final_optimizer_sha256"):
        u_val, r_val = unint.get(key), res.get(key)
        if not (isinstance(u_val, str) and SHA256_RE.fullmatch(u_val)
                and isinstance(r_val, str) and SHA256_RE.fullmatch(r_val)):
            errors.append(f"invalid resume_evidence.{key}")
        elif u_val != r_val:
            errors.append(f"resume trajectory divergence in {key}")

    max_loss_diff: float | None = None
    try:
        u_losses = _as_float_list(unint.get("step_losses"), "resume.uninterrupted.step_losses")
        r_losses = _as_float_list(res.get("step_losses"), "resume.resumed.step_losses")
        if len(u_losses) != len(r_losses):
            errors.append("resume step_losses length mismatch")
        else:
            max_loss_diff = _max_abs_diff(u_losses, r_losses)
            if max_loss_diff > RESUME_MAX_LOSS_DIFF:
                errors.append(f"resume step_losses diverged: max_abs={max_loss_diff:.6g} > {RESUME_MAX_LOSS_DIFF}")
    except ValueError as exc:
        errors.append(str(exc))

    for field in ("final_master", "final_m", "final_v"):
        u_map, r_map = unint.get(field), res.get(field)
        if not (isinstance(u_map, dict) and isinstance(r_map, dict) and u_map and u_map.keys() == r_map.keys()):
            errors.append(f"resume_evidence.{field} missing or key mismatch")
            continue
        for k in sorted(u_map):
            try:
                uv = _as_float_list(u_map[k], f"resume.uninterrupted.{field}.{k}")
                rv = _as_float_list(r_map[k], f"resume.resumed.{field}.{k}")
                if len(uv) != len(rv):
                    errors.append(f"resume.{field}.{k}: length mismatch")
                else:
                    d = _max_abs_diff(uv, rv)
                    if d > RESUME_MAX_TENSOR_DIFF:
                        errors.append(f"resume.{field}.{k} diverged: max_abs={d:.6g} > {RESUME_MAX_TENSOR_DIFF}")
            except ValueError as exc:
                errors.append(str(exc))
    return {
        "max_loss_diff": max_loss_diff if max_loss_diff is not None and math.isfinite(max_loss_diff) else None,
        "uninterrupted_rng_cursor_sha256": u_rng if isinstance(u_rng, str) else None,
        "resumed_rng_cursor_sha256": r_rng if isinstance(r_rng, str) else None,
        "uninterrupted_next_sample_id": u_next if isinstance(u_next, str) else None,
        "resumed_next_sample_id": r_next if isinstance(r_next, str) else None,
    }


def _regrade_supervised(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    heldout = bundle.get("heldout_measurements")
    if not isinstance(heldout, dict):
        errors.append("missing heldout_measurements for supervised objective")
        return {}
    per_ex = heldout.get("per_example")
    if not isinstance(per_ex, list) or not per_ex:
        errors.append("missing heldout_measurements.per_example")
        return {}

    base_ces, adapted_ces, base_margins, adapted_margins = [], [], [], []
    for idx, row in enumerate(per_ex):
        if not (isinstance(row, dict) and isinstance(row.get("example_id"), str) and row["example_id"]
                and all(is_number(row.get(k)) for k in ("base_ce", "adapted_ce", "base_margin", "adapted_margin"))):
            errors.append(f"malformed supervised per_example[{idx}]")
            continue
        base_ces.append(float(row["base_ce"]))
        adapted_ces.append(float(row["adapted_ce"]))
        base_margins.append(float(row["base_margin"]))
        adapted_margins.append(float(row["adapted_margin"]))

    metrics: dict[str, Any] = {}
    if base_ces:
        recomputed_base_ce = math.fsum(base_ces) / len(base_ces)
        recomputed_adapted_ce = math.fsum(adapted_ces) / len(adapted_ces)
        recomputed_ce_drop = recomputed_base_ce - recomputed_adapted_ce
        recomputed_pref_gain = (math.fsum(adapted_margins) / len(adapted_margins)) - (
            math.fsum(base_margins) / len(base_margins)
        )
        _check_scalar("heldout.base_ce", heldout.get("base_ce"), recomputed_base_ce, 1e-6, 1e-6, errors)
        _check_scalar("heldout.adapted_ce", heldout.get("adapted_ce"), recomputed_adapted_ce, 1e-6, 1e-6, errors)
        if recomputed_ce_drop < SUPERVISED_PREREG["min_ce_drop"]:
            errors.append(f"supervised held-out CE drop {recomputed_ce_drop:.6g} < {SUPERVISED_PREREG['min_ce_drop']}")
        if recomputed_pref_gain < SUPERVISED_PREREG["min_preference_gain"]:
            errors.append(
                f"supervised preference gain {recomputed_pref_gain:.6g} < {SUPERVISED_PREREG['min_preference_gain']}"
            )
        metrics.update(ce_drop=recomputed_ce_drop, preference_gain=recomputed_pref_gain)

    drift = heldout.get("frozen_control_drift")
    if not is_number(drift) or abs(float(drift)) > SUPERVISED_PREREG["max_frozen_control_drift"]:
        errors.append(f"supervised frozen_control_drift {drift!r} exceeds {SUPERVISED_PREREG['max_frozen_control_drift']}")
    steps = heldout.get("update_steps")
    if not is_int(steps) or steps < SUPERVISED_PREREG["min_update_steps"]:
        errors.append(f"supervised update_steps {steps!r} < {SUPERVISED_PREREG['min_update_steps']}")

    controls = bundle.get("learning_controls")
    required_controls = (
        "frozen_control_passed",
        "memorization_control_rejected",
        "tampered_optimizer_resume_rejected",
        "reset_rng_resume_rejected",
    )
    if not isinstance(controls, dict):
        errors.append("missing supervised learning_controls")
    else:
        for key in required_controls:
            if controls.get(key) is not True:
                errors.append(f"failed learning control: {key}")

    metrics["adapter"] = _regrade_exported_adapter(bundle, errors)
    metrics["resume"] = _regrade_resume_evidence(bundle, errors)
    return metrics


def _rewarded_odds(prob: float) -> float:
    p_clamped = min(max(prob, 1e-9), 1.0 - 1e-9)
    return p_clamped / (1.0 - p_clamped)


def _regrade_grpo(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    heldout = bundle.get("heldout_measurements")
    if not isinstance(heldout, dict):
        errors.append("missing heldout_measurements for grpo objective")
        return {}
    per_ex = heldout.get("per_example")
    if not isinstance(per_ex, list) or not per_ex:
        errors.append("missing heldout_measurements.per_example")
        return {}

    base_rewards, adapted_rewards, replay_errs = [], [], []
    base_odds, adapted_odds = [], []
    for idx, row in enumerate(per_ex):
        if not (isinstance(row, dict) and isinstance(row.get("example_id"), str) and row["example_id"]
                and all(is_number(row.get(k)) for k in (
                    "base_reward", "adapted_reward", "base_logprob", "adapted_logprob", "replay_logprob"
                ))):
            errors.append(f"malformed grpo per_example[{idx}]")
            continue
        if "base_rewarded_prob" in row or "adapted_rewarded_prob" in row:
            bp = row.get("base_rewarded_prob")
            ap = row.get("adapted_rewarded_prob")
            if not (is_number(bp) and is_number(ap) and 0.0 <= float(bp) <= 1.0 and 0.0 <= float(ap) <= 1.0):
                errors.append(f"malformed grpo rewarded probabilities at per_example[{idx}]")
                continue
            base_p, adapted_p = float(bp), float(ap)
        else:
            base_lp = float(row["base_logprob"])
            adapted_lp = float(row["adapted_logprob"])
            if base_lp > 1e-9 or adapted_lp > 1e-9:
                errors.append(f"invalid positive grpo logprob at per_example[{idx}]")
                continue
            base_p = math.exp(min(base_lp, 0.0))
            adapted_p = math.exp(min(adapted_lp, 0.0))
        base_rewards.append(float(row["base_reward"]))
        adapted_rewards.append(float(row["adapted_reward"]))
        base_odds.append(_rewarded_odds(base_p))
        adapted_odds.append(_rewarded_odds(adapted_p))
        replay_errs.append(abs(float(row["adapted_logprob"]) - float(row["replay_logprob"])))

    metrics: dict[str, Any] = {}
    if base_rewards:
        recomputed_base_r = math.fsum(base_rewards) / len(base_rewards)
        recomputed_adapted_r = math.fsum(adapted_rewards) / len(adapted_rewards)
        reward_gain = recomputed_adapted_r - recomputed_base_r
        mean_base_odds = math.fsum(base_odds) / len(base_odds)
        mean_adapted_odds = math.fsum(adapted_odds) / len(adapted_odds)
        odds_ratio_gain = mean_adapted_odds / max(mean_base_odds, 1e-9)
        max_replay_err = max(replay_errs)

        _check_scalar("heldout.base_expected_reward", heldout.get("base_expected_reward"), recomputed_base_r, 1e-6, 1e-6, errors)
        _check_scalar("heldout.adapted_expected_reward", heldout.get("adapted_expected_reward"), recomputed_adapted_r, 1e-6, 1e-6, errors)
        _check_scalar("heldout.max_replay_logprob_err", heldout.get("max_replay_logprob_err"), max_replay_err, 1e-6, 1e-6, errors)
        if reward_gain < GRPO_PREREG["min_expected_reward_gain"]:
            errors.append(f"grpo expected_reward_gain {reward_gain:.6g} < {GRPO_PREREG['min_expected_reward_gain']}")
        if odds_ratio_gain < GRPO_PREREG["min_odds_ratio_gain"]:
            errors.append(f"grpo odds_ratio_gain {odds_ratio_gain:.6g} < {GRPO_PREREG['min_odds_ratio_gain']}")
        if max_replay_err > GRPO_PREREG["max_replay_logprob_err"]:
            errors.append(f"grpo max_replay_logprob_err {max_replay_err:.6g} > {GRPO_PREREG['max_replay_logprob_err']}")
        metrics.update(expected_reward_gain=reward_gain, odds_ratio_gain=odds_ratio_gain, max_replay_logprob_err=max_replay_err)

    drift = heldout.get("frozen_control_drift")
    if not is_number(drift) or abs(float(drift)) > GRPO_PREREG["max_frozen_control_drift"]:
        errors.append(f"grpo frozen_control_drift {drift!r} exceeds {GRPO_PREREG['max_frozen_control_drift']}")
    steps = heldout.get("update_steps")
    if not is_int(steps) or steps < GRPO_PREREG["min_update_steps"]:
        errors.append(f"grpo update_steps {steps!r} < {GRPO_PREREG['min_update_steps']}")

    # Policy traces (distinct fresh rollouts per step, progressing policy)
    traces = bundle.get("policy_traces")
    if not isinstance(traces, list) or len(traces) < GRPO_PREREG["min_update_steps"]:
        errors.append("missing or insufficient grpo policy_traces")
    else:
        seen_rollouts: set[str] = set()
        prev_adapter: str | None = None
        for idx, trace in enumerate(traces, 1):
            if not (isinstance(trace, dict)
                    and is_int(trace.get("step")) and trace["step"] == idx
                    and isinstance(trace.get("policy_adapter_sha256"), str)
                    and SHA256_RE.fullmatch(trace["policy_adapter_sha256"])
                    and isinstance(trace.get("rollout_bundle_sha256"), str)
                    and SHA256_RE.fullmatch(trace["rollout_bundle_sha256"])
                    and is_int(trace.get("group_size")) and trace["group_size"] >= 2
                    and trace.get("fresh_rollout") is True
                    and all(is_number(trace.get(k)) for k in ("mean_reward", "reward_std", "kl_term", "policy_loss"))):
                errors.append(f"malformed grpo policy_trace at step {idx}")
                continue
            if trace["rollout_bundle_sha256"] in seen_rollouts:
                errors.append(f"reused rollout bundle in grpo policy_trace step {idx}")
            seen_rollouts.add(trace["rollout_bundle_sha256"])
            if prev_adapter is not None and trace["policy_adapter_sha256"] == prev_adapter:
                errors.append(f"stale policy adapter in grpo policy_trace step {idx}")
            prev_adapter = trace["policy_adapter_sha256"]

    controls = bundle.get("learning_controls")
    required_controls = (
        "frozen_control_passed",
        "flat_reward_control_rejected",
        "permuted_reward_control_rejected",
        "tampered_optimizer_resume_rejected",
        "reset_rng_resume_rejected",
    )
    if not isinstance(controls, dict):
        errors.append("missing grpo learning_controls")
    else:
        for key in required_controls:
            if controls.get(key) is not True:
                errors.append(f"failed learning control: {key}")

    metrics["adapter"] = _regrade_exported_adapter(bundle, errors)
    metrics["resume"] = _regrade_resume_evidence(bundle, errors)
    return metrics


def _regrade_fidelity_claim(bundle: dict[str, Any], errors: list[str]) -> dict[str, Any] | None:
    claim = bundle.get("fidelity_claim")
    if claim is None:
        return None
    if not isinstance(claim, dict):
        errors.append("malformed fidelity_claim")
        return None
    status = claim.get("fidelity_status")
    ref_parity = claim.get("reference_parity")
    nat_fidelity = claim.get("native_fidelity")
    if status not in FIDELITY_STATUSES:
        errors.append(f"unsupported fidelity_status: {status!r}")
    if type(ref_parity) is not bool or type(nat_fidelity) is not bool:
        errors.append("fidelity_claim requires boolean reference_parity and native_fidelity")
    else:
        if ref_parity is not True:
            errors.append("unsupported fidelity claim: reference_parity failed")
        if status == NATIVE_FIDELITY and nat_fidelity is not True:
            errors.append("unsupported fidelity claim: cannot claim native-fidelity when native_fidelity is False")
        if status == REFERENCE_PARITY_ONLY and nat_fidelity is True:
            errors.append("inconsistent fidelity claim: native_fidelity is True but status is reference-parity-only")
    q8_bound = claim.get("q8_uncertainty_bound")
    if q8_bound is not None:
        if not (isinstance(q8_bound, dict) and is_number(q8_bound.get("measured_drift"))
                and is_number(q8_bound.get("bound")) and type(q8_bound.get("bounded")) is bool):
            errors.append("malformed fidelity_claim.q8_uncertainty_bound")
        else:
            measured, limit = float(q8_bound["measured_drift"]), float(q8_bound["bound"])
            if measured > limit or q8_bound["bounded"] is not True:
                errors.append(f"unsupported fidelity claim: CUDA Q8 uncertainty {measured:.6g} exceeds bound {limit:.6g}")
    return {"fidelity_status": status, "reference_parity": ref_parity, "native_fidelity": nat_fidelity}


def regrade_evidence(
    bundle: dict[str, Any],
    *,
    expected_family: str | None = None,
    expected_backend: str | None = None,
    expected_objective: str | None = None,
    expected_rule_version: str = RULE_VERSION,
    expected_source_sha: str | None = None,
) -> dict[str, Any]:
    """Independently regrade one compact trainer qualification evidence bundle on CPU."""
    if not isinstance(bundle, dict):
        return {
            "accepted": False,
            "reasons": ["absent or non-object evidence bundle"],
            "family": expected_family,
            "backend": expected_backend,
            "objective": expected_objective,
            "rule_version": expected_rule_version,
            "binding_digest": None,
            "metrics": {},
        }

    errors: list[str] = []
    _validate_bindings(
        bundle,
        expected_family=expected_family,
        expected_backend=expected_backend,
        expected_objective=expected_objective,
        expected_rule_version=expected_rule_version,
        expected_source_sha=expected_source_sha,
        errors=errors,
    )

    objective = bundle.get("objective")
    metrics: dict[str, Any] = {}
    if objective == "numerical":
        metrics = _regrade_numerical(bundle, errors)
    elif objective == "supervised":
        metrics = _regrade_supervised(bundle, errors)
    elif objective == "grpo":
        metrics = _regrade_grpo(bundle, errors)

    fidelity = _regrade_fidelity_claim(bundle, errors)
    if fidelity is not None:
        metrics["fidelity_claim"] = fidelity

    return {
        "accepted": not errors,
        "reasons": errors,
        "family": bundle.get("family"),
        "backend": bundle.get("backend"),
        "objective": objective,
        "rule_version": bundle.get("rule_version"),
        "source_sha": (bundle.get("source") or {}).get("revision") if isinstance(bundle.get("source"), dict) else None,
        "binding_digest": bundle.get("binding_digest"),
        "metrics": metrics,
    }


def require_regraded(bundle: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    grade = regrade_evidence(bundle, **kwargs)
    if not grade["accepted"]:
        raise ValueError("trainer qualification refused: " + "; ".join(grade["reasons"]))
    return grade


# ---------------------------------------------------------------------------
# Relevant source-diff validation & proof reuse (AC2 & AC3)
# ---------------------------------------------------------------------------

def is_path_relevant(family: str, backend: str, path: str) -> bool:
    """Return True iff changing `path` can affect trainer qualification for `(family, backend)`."""
    demand(family in FAMILIES and backend in BACKENDS, f"unknown scope: {(family, backend)!r}")
    norm = path.replace("\\", "/").lstrip("./")
    if norm in SHARED_RELEVANT_EXACT:
        return True
    if any(norm.startswith(prefix) for prefix in SHARED_RELEVANT_PREFIXES):
        return True
    if any(norm.startswith(prefix) for prefix in FAMILY_RELEVANT_PREFIXES[family]):
        return True
    if any(norm.startswith(prefix) for prefix in BACKEND_SHARED_PREFIXES[backend]):
        return True
    if any(norm.startswith(prefix) for prefix in BACKEND_FAMILY_PREFIXES[(backend, family)]):
        return True
    return False


def classify_source_relevance(family: str, backend: str, changed_paths: list[str] | set[str]) -> dict[str, Any]:
    """Partition changed paths into relevant vs unrelated for `(family, backend)`."""
    ordered = sorted(set(changed_paths))
    relevant = [p for p in ordered if is_path_relevant(family, backend, p)]
    unrelated = [p for p in ordered if p not in relevant]
    reusable = len(relevant) == 0
    reason = (
        "no relevant source changes; proof reusable"
        if reusable
        else f"relevant source changed for {family}/{backend}: {', '.join(relevant[:5])}"
    )
    return {
        "family": family,
        "backend": backend,
        "reusable": reusable,
        "relevant_changed_paths": relevant,
        "unrelated_changed_paths": unrelated,
        "reason": reason,
    }


def git_changed_paths(observed_sha: str, candidate_sha: str, root: Path = ROOT) -> list[str]:
    demand(SHA40_RE.fullmatch(observed_sha) and SHA40_RE.fullmatch(candidate_sha),
           "source revisions must be 40-hex commit SHAs")
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", observed_sha, candidate_sha], cwd=root)
    demand(anc.returncode == 0, f"observed source {observed_sha} is not an ancestor of candidate {candidate_sha}")
    out = subprocess.check_output(
        ["git", "diff", "--name-only", "--no-renames", "-z", observed_sha, candidate_sha, "--"],
        cwd=root,
    )
    return sorted(p for p in out.decode("utf-8").split("\0") if p)


def validate_trial_branch_reuse(
    bundle: dict[str, Any],
    candidate_sha: str,
    *,
    changed_paths: list[str] | None = None,
    is_ancestor: bool | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Validate whether a retained evidence bundle can be reused on `candidate_sha`."""
    demand(isinstance(candidate_sha, str) and SHA40_RE.fullmatch(candidate_sha),
           f"invalid candidate_sha: {candidate_sha!r}")
    grade = require_regraded(bundle)
    observed_sha = grade["source_sha"]
    family = grade["family"]
    backend = grade["backend"]
    if observed_sha == candidate_sha:
        return {
            "disposition": "fresh",
            "reusable": True,
            "observed_sha": observed_sha,
            "candidate_sha": candidate_sha,
            "relevance": classify_source_relevance(family, backend, []),
            "grade": grade,
        }
    if changed_paths is None:
        paths = git_changed_paths(observed_sha, candidate_sha, root=root)
    else:
        if is_ancestor is False:
            raise ValueError(f"observed source {observed_sha} is not an ancestor of candidate {candidate_sha}")
        paths = list(changed_paths)
    relevance = classify_source_relevance(family, backend, paths)
    if not relevance["reusable"]:
        raise ValueError(f"stale evidence for {family}/{backend}/{grade['objective']}: {relevance['reason']}")
    return {
        "disposition": "reused",
        "reusable": True,
        "observed_sha": observed_sha,
        "candidate_sha": candidate_sha,
        "relevance": relevance,
        "grade": grade,
    }


# ---------------------------------------------------------------------------
# Source-bound Qwen4 adapter consumption on the audited build (AC3)
# ---------------------------------------------------------------------------

def verify_qwen4_adapter_consumption(
    record: dict[str, Any] | None,
    *,
    backend: str,
    expected_source_sha: str,
    expected_adapter_digest: str | None = None,
) -> dict[str, Any]:
    """Verify source-bound Qwen4 adapter consumption on the audited build for one backend."""
    if expected_adapter_digest is None:
        from scripts.release import qwen4_lora
        expected_adapter_digest = qwen4_lora.fixture()["adapter"]["digest"]

    errors: list[str] = []
    if not isinstance(record, dict):
        return {"accepted": False, "backend": backend, "reasons": ["missing Qwen4 adapter consumption evidence"]}

    if record.get("backend") != backend:
        errors.append(f"swapped Qwen4 adapter consumption backend: {record.get('backend')!r} != {backend!r}")
    if record.get("source_sha") != expected_source_sha:
        errors.append(f"Qwen4 adapter consumption source mismatch: {record.get('source_sha')!r} != {expected_source_sha!r}")
    if record.get("adapter_digest") != expected_adapter_digest:
        errors.append("Qwen4 adapter consumption digest does not match pinned official adapter")
    if record.get("consumed_on_audited_build") is not True:
        errors.append("Qwen4 adapter was not consumed on the audited build")
    loaded = record.get("loaded_bytes")
    if not isinstance(loaded, dict) or not loaded:
        errors.append("missing Qwen4 adapter loaded_bytes proof")
    else:
        for name, meta in loaded.items():
            if not (isinstance(meta, dict) and is_int(meta.get("bytes")) and meta["bytes"] > 0
                    and isinstance(meta.get("sha256"), str) and SHA256_RE.fullmatch(meta["sha256"])):
                errors.append(f"invalid Qwen4 adapter loaded_bytes[{name!r}]")
    return {
        "accepted": not errors,
        "backend": backend,
        "source_sha": record.get("source_sha"),
        "adapter_digest": record.get("adapter_digest"),
        "reasons": errors,
    }


# ---------------------------------------------------------------------------
# Per-family / per-backend / per-objective qualification matrix (AC3)
# ---------------------------------------------------------------------------

def load_campaign_bundles(bundles_dir: Path) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """Load all retained evidence bundles under `bundles_dir`, keeping every candidate per cell."""
    if bundles_dir.is_symlink():
        raise ValueError(f"symlinked bundles_dir forbidden: {bundles_dir}")
    bundles: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    if not bundles_dir.is_dir():
        return bundles
    _reject_any_symlink_in_tree(bundles_dir)
    for ev_path in sorted(bundles_dir.rglob("evidence.json")):
        bundle = load_evidence_bundle(ev_path.parent, storage_root=bundles_dir)
        key = (bundle.get("family"), bundle.get("backend"), bundle.get("objective"))
        if all(isinstance(x, str) for x in key):
            bundles.setdefault(key, []).append(bundle)
    return bundles


def _evaluate_cell_candidate(
    bundle: dict[str, Any],
    *,
    family: str,
    backend: str,
    objective: str,
    candidate_sha: str,
    changed_paths_by_source: dict[str, list[str]] | None,
) -> tuple[int, dict[str, Any]]:
    """Evaluate one candidate bundle for a cell and return (priority_rank, cell_record).

    Lower priority_rank is preferred:
      0 = valid fresh evidence for candidate_sha
      1 = valid reusable ancestor evidence
      2 = regraded valid evidence that is stale for candidate_sha
      3 = rejected/invalid evidence
    """
    grade = regrade_evidence(
        bundle,
        expected_family=family,
        expected_backend=backend,
        expected_objective=objective,
    )
    if not grade["accepted"]:
        return (
            3,
            {
                "status": "failed",
                "accepted": False,
                "disposition": "rejected",
                "source_sha": grade["source_sha"],
                "binding_digest": grade["binding_digest"],
                "reasons": grade["reasons"],
            },
        )

    observed_sha = grade["source_sha"]
    try:
        if observed_sha == candidate_sha or changed_paths_by_source is None:
            changed = None
        elif observed_sha not in changed_paths_by_source or changed_paths_by_source[observed_sha] is None:
            raise ValueError(
                f"missing changed_paths_by_source entry for observed source {observed_sha}"
            )
        else:
            changed = changed_paths_by_source[observed_sha]
        reuse = validate_trial_branch_reuse(bundle, candidate_sha, changed_paths=changed)
        disposition = reuse["disposition"]
        rank = 0 if disposition == "fresh" else 1
        return (
            rank,
            {
                "status": "passed",
                "accepted": True,
                "disposition": disposition,
                "source_sha": observed_sha,
                "binding_digest": grade["binding_digest"],
                "reasons": [],
            },
        )
    except ValueError as exc:
        return (
            2,
            {
                "status": "stale",
                "accepted": False,
                "disposition": "stale",
                "source_sha": observed_sha,
                "binding_digest": grade["binding_digest"],
                "reasons": [str(exc)],
            },
        )


def build_qualification_matrix(
    bundles: dict[tuple[str, str, str], dict[str, Any] | list[dict[str, Any]]],
    *,
    candidate_sha: str,
    changed_paths_by_source: dict[str, list[str]] | None = None,
    qwen4_adapter_consumption: dict[str, dict[str, Any]] | None = None,
    expected_qwen4_adapter_digest: str | None = None,
    historical_receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the full family x backend x objective qualification matrix.

    Enforces strict isolation: a broken backend can NEVER hide behind another backend's score.
    When multiple bundles exist for the same cell, evaluates all candidates and prefers valid
    fresh or reusable evidence over stale or rejected bundles regardless of hash sort order.
    """
    demand(isinstance(candidate_sha, str) and SHA40_RE.fullmatch(candidate_sha),
           f"invalid candidate_sha: {candidate_sha!r}")

    cells: dict[str, dict[str, dict[str, Any]]] = {}
    backend_status: dict[str, dict[str, Any]] = {
        backend: {"accepted": True, "failed_cells": [], "missing_cells": []}
        for backend in BACKENDS
    }
    family_status: dict[str, dict[str, Any]] = {}
    reused_cells: list[str] = []
    fresh_cells: list[str] = []
    missing_cells: list[str] = []
    failed_cells: list[str] = []

    qwen4_consumption_reports: dict[str, dict[str, Any]] = {}
    for backend in BACKENDS:
        rec = (qwen4_adapter_consumption or {}).get(backend)
        rep = verify_qwen4_adapter_consumption(
            rec,
            backend=backend,
            expected_source_sha=candidate_sha,
            expected_adapter_digest=expected_qwen4_adapter_digest,
        )
        qwen4_consumption_reports[backend] = rep
        if not rep["accepted"]:
            backend_status[backend]["accepted"] = False
            backend_status[backend]["failed_cells"].append(f"qwen4/{backend}/adapter-consumption")
            failed_cells.append(f"qwen4/{backend}/adapter-consumption")

    for family in FAMILIES:
        cells[family] = {}
        fam_ok = True
        for backend in BACKENDS:
            cells[family][backend] = {}
            for objective in OBJECTIVES:
                cell_id = f"{family}/{backend}/{objective}"
                raw_entry = bundles.get((family, backend, objective))
                if raw_entry is None:
                    candidates: list[dict[str, Any]] = []
                elif isinstance(raw_entry, list):
                    candidates = list(raw_entry)
                else:
                    candidates = [raw_entry]

                if not candidates:
                    cells[family][backend][objective] = {
                        "status": "missing",
                        "accepted": False,
                        "disposition": "missing",
                        "reasons": [f"absent evidence for {cell_id}"],
                    }
                    missing_cells.append(cell_id)
                    backend_status[backend]["accepted"] = False
                    backend_status[backend]["missing_cells"].append(cell_id)
                    fam_ok = False
                    continue

                evaluated = [
                    _evaluate_cell_candidate(
                        candidate,
                        family=family,
                        backend=backend,
                        objective=objective,
                        candidate_sha=candidate_sha,
                        changed_paths_by_source=changed_paths_by_source,
                    )
                    for candidate in candidates
                ]
                evaluated.sort(
                    key=lambda item: (
                        item[0],
                        item[1].get("binding_digest") or "",
                        item[1].get("source_sha") or "",
                    )
                )
                _, chosen = evaluated[0]
                cells[family][backend][objective] = chosen
                if chosen["accepted"]:
                    if chosen["disposition"] == "reused":
                        reused_cells.append(cell_id)
                    else:
                        fresh_cells.append(cell_id)
                else:
                    failed_cells.append(cell_id)
                    backend_status[backend]["accepted"] = False
                    backend_status[backend]["failed_cells"].append(cell_id)
                    fam_ok = False

        if family == "qwen4" and not all(qwen4_consumption_reports[b]["accepted"] for b in BACKENDS):
            fam_ok = False
        family_status[family] = {"accepted": fam_ok}

    broken_backends = sorted(b for b, info in backend_status.items() if not info["accepted"])
    accepted = not broken_backends and all(info["accepted"] for info in family_status.values())

    return {
        "schema": MATRIX_SCHEMA,
        "rule_version": RULE_VERSION,
        "candidate_sha": candidate_sha,
        "accepted": accepted,
        "broken_backends": broken_backends,
        "backends": backend_status,
        "families": family_status,
        "qwen4_adapter_consumption": qwen4_consumption_reports,
        "cells": cells,
        "fresh_cells": sorted(fresh_cells),
        "reused_cells": sorted(reused_cells),
        "missing_cells": sorted(missing_cells),
        "failed_cells": sorted(failed_cells),
        "historical_receipts": list(historical_receipts or []),
    }


def render_markdown_summary(matrix: dict[str, Any]) -> str:
    """Render a concise Markdown summary by family, backend and objective for workflow summaries."""
    lines = [
        "### SW-F413 Trainer Qualification Matrix (Family / Backend / Objective)",
        "",
        f"Candidate `{matrix['candidate_sha']}` | Rule `{matrix['rule_version']}` | Accepted: **{matrix['accepted']}**",
    ]
    if matrix["broken_backends"]:
        lines.append(
            f"**Broken backends (cannot hide behind passing backends):** {', '.join(f'`{b}`' for b in matrix['broken_backends'])}"
        )
    lines += [
        "",
        "| Family | Backend | Objective | Status | Source Reuse | Reasons |",
        "|---|---|---|---|---|---|",
    ]
    for family in FAMILIES:
        for backend in BACKENDS:
            for objective in OBJECTIVES:
                cell = matrix["cells"][family][backend][objective]
                reason = "; ".join(cell.get("reasons", [])) or "-"
                reason = reason.replace("|", "\\|")
                lines.append(
                    f"| `{family}` | `{backend}` | `{objective}` | `{cell['status']}` | `{cell['disposition']}` | {reason} |"
                )
    lines += [
        "",
        "#### Source-bound Qwen4 Adapter Consumption (Audited Build)",
        "",
        "| Backend | Accepted | Adapter Digest | Reasons |",
        "|---|---|---|---|",
    ]
    for backend in BACKENDS:
        rep = matrix["qwen4_adapter_consumption"][backend]
        reason = "; ".join(rep.get("reasons", [])) or "-"
        reason = reason.replace("|", "\\|")
        lines.append(
            f"| `{backend}` | `{rep['accepted']}` | `{rep.get('adapter_digest') or '-'}` | {reason} |"
        )
    return "\n".join(lines) + "\n"


def render_workflow_case_breakdown(cases: list[dict[str, Any]], backend: str) -> str | None:
    """Render a per-family/backend/objective Markdown breakdown for SW-F413 cases executed in model-inference-proofs."""
    classified: list[tuple[str, str, str, dict[str, Any]]] = []
    for case in cases:
        binding = case.get("binding", "")
        scope = classify_proof_binding(binding, backend)
        if scope is not None:
            classified.append((*scope, case))
    if not classified:
        return None
    failed = [item for item in classified if not item[3].get("accepted")]
    lines = [
        "",
        "### Trainer Qualification Breakdown (Family / Backend / Objective)",
        "",
        f"Executed lane `{backend}`: {len(classified) - len(failed)}/{len(classified)} accepted.",
        "",
        "| Family | Backend | Objective | Actual Devices | Accepted |",
        "|---|---|---|---|---|",
    ]
    for family, b, objective, case in sorted(classified, key=lambda x: (x[0], x[1], x[2])):
        devices = ",".join(case.get("actual_devices", [])) or "-"
        lines.append(f"| `{family}` | `{b}` | `{objective}` | `{devices}` | `{case.get('accepted')}` |")
    if failed:
        lines.append("")
        lines.append(f"**Backend `{backend}` has failing trainer qualification objectives and cannot be marked qualified.**")
    return "\n".join(lines) + "\n"


def retain_workflow_evidence(
    evidence_dir: Path,
    storage_root: Path,
    *,
    campaign_id: str,
) -> list[dict[str, Any]]:
    """Scan a manual workflow's owned evidence directory and retain any valid trainer-qualification bundles."""
    retained: list[dict[str, Any]] = []
    if evidence_dir.is_symlink():
        raise ValueError(f"symlinked evidence_dir forbidden: {evidence_dir}")
    if not evidence_dir.is_dir():
        return retained
    _reject_any_symlink_in_tree(evidence_dir)
    for candidate in sorted(evidence_dir.rglob("trainer-qualification-evidence.json")):
        _ensure_no_symlink_under(evidence_dir, candidate)
        bundle = json.loads(candidate.read_text(encoding="utf-8"))
        require_regraded(bundle)
        replay_dir = candidate.parent / "replay_inputs"
        replay_spec = bundle.get("replay_inputs")
        replay_files: dict[str, bytes] | None = None
        if isinstance(replay_spec, dict) and replay_spec:
            _ensure_no_symlink_under(evidence_dir, replay_dir)
            demand(replay_dir.is_dir(), f"missing replay_inputs directory: {replay_dir}")
            replay_files = {}
            for name, meta in replay_spec.items():
                rel = _safe_relpath(meta["relpath"])
                src = replay_dir / Path(*rel.parts)
                _ensure_no_symlink_under(evidence_dir, src)
                demand(src.is_file(), f"missing replay input file: {src}")
                replay_files[name] = src.read_bytes()
        retained.append(persist_evidence_bundle(bundle, storage_root, campaign_id=campaign_id, replay_files=replay_files))
    return retained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_regrade = sub.add_parser("regrade", help="Independently regrade one evidence bundle on CPU")
    p_regrade.add_argument("--bundle", type=Path, required=True)
    p_regrade.add_argument("--storage-root", type=Path)
    p_regrade.add_argument("--family", choices=FAMILIES)
    p_regrade.add_argument("--backend", choices=BACKENDS)
    p_regrade.add_argument("--objective", choices=OBJECTIVES)
    p_regrade.add_argument("--expected-sha")

    p_retain = sub.add_parser("retain", help="Persist valid workflow trainer evidence into controlled storage")
    p_retain.add_argument("--evidence-dir", type=Path, required=True)
    p_retain.add_argument("--campaign-id", required=True)
    p_retain.add_argument("--storage-root", type=Path)

    p_matrix = sub.add_parser("matrix", help="Build and report the family/backend/objective qualification matrix")
    p_matrix.add_argument("--bundles-dir", type=Path, required=True)
    p_matrix.add_argument("--candidate-sha", required=True)
    p_matrix.add_argument("--qwen4-consumption", type=Path)
    p_matrix.add_argument("--changed-paths-json", type=Path)
    p_matrix.add_argument("--json-out", type=Path)
    p_matrix.add_argument("--markdown-out", type=Path)

    args = parser.parse_args(argv)
    if args.command == "regrade":
        if args.bundle.is_symlink():
            raise ValueError(f"symlinked bundle path forbidden: {args.bundle}")
        if args.bundle.is_dir():
            bundle = load_evidence_bundle(args.bundle, storage_root=args.storage_root or args.bundle)
        else:
            if args.storage_root is not None:
                _ensure_no_symlink_under(args.storage_root, args.bundle)
            bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
        grade = regrade_evidence(
            bundle,
            expected_family=args.family,
            expected_backend=args.backend,
            expected_objective=args.objective,
            expected_source_sha=args.expected_sha,
        )
        print(json.dumps(grade, indent=2, sort_keys=True))
        return 0 if grade["accepted"] else 1

    if args.command == "retain":
        root = controlled_storage_root(override=args.storage_root)
        entries = retain_workflow_evidence(args.evidence_dir, root, campaign_id=args.campaign_id)
        print(json.dumps({"storage_root": str(root), "retained": entries}, indent=2, sort_keys=True))
        return 0

    if args.command == "matrix":
        bundles = load_campaign_bundles(args.bundles_dir)
        qwen4_cons = json.loads(args.qwen4_consumption.read_text(encoding="utf-8")) if args.qwen4_consumption else None
        changed_map = json.loads(args.changed_paths_json.read_text(encoding="utf-8")) if args.changed_paths_json else None
        mat = build_qualification_matrix(
            bundles,
            candidate_sha=args.candidate_sha,
            changed_paths_by_source=changed_map,
            qwen4_adapter_consumption=qwen4_cons,
        )
        md = render_markdown_summary(mat)
        if args.json_out:
            args.json_out.write_text(
                json.dumps(mat, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
        if args.markdown_out:
            args.markdown_out.write_text(md, encoding="utf-8", newline="\n")
        print(md)
        return 0 if mat["accepted"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
