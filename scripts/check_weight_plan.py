#!/usr/bin/env python3
"""SW-6993 / WGT-1 / REG-1 / DEC-6 structural guard: declarative WeightPlan coverage & remap hygiene.

Pure source/structural check (zero model execution, zero GPU, zero builds, zero measurement gates):
1. Every active media/audio provider crate registered in `mlx-gen-catalog`, `candle-gen-catalog`,
   or `candle-audio-catalog` (excluding documented embedder-only crates that register no
   `RouteRecord`) must own and wire a declarative `src/weight_plan.rs` (or `src/weight_plan/mod.rs`)
   module referencing `WeightPlan` and `ComponentPlan` in non-comment production code.
2. No standalone ad-hoc family remap file (`comfyui.rs`, `ldm.rs`, `native_remap.rs`, `gguf.rs`)
   under `crates/media/**` or `crates/audio/**` may bypass declarative `weight_plan`:
   - its owning crate must carry a valid declarative `weight_plan` module, and
   - its non-comment production code must reference `weight_plan` / `KeyRules` /
     `execute_*_weight_lifecycle` / `execute_audio_*_lifecycle` / `compile_*_component_source`
     (the three caller-driven retained facades whose sibling `loader.rs` / `pipeline.rs` drives
     `execute_*_weight_lifecycle` are explicitly verified against their caller).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from check_attention_op import (  # noqa: E402
    IGNORED_DIR_PARTS,
    cfg_test_spans,
    strip_comments_and_strings,
)

ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_DIR_PARTS = IGNORED_DIR_PARTS | {"_vendor", "tests", "examples", "benches"}

CATALOGS: tuple[tuple[str, str, str], ...] = (
    (
        "crates/media/mlx-gen/mlx-gen-catalog/src/lib.rs",
        "mlx_gen_",
        "crates/media/mlx-gen",
    ),
    (
        "crates/media/candle-gen/candle-gen-catalog/src/lib.rs",
        "candle_gen_",
        "crates/media/candle-gen",
    ),
    (
        "crates/audio/candle-audio-catalog/src/lib.rs",
        "candle_audio_",
        "crates/audio",
    ),
)

# Embedder-only crates registered via `register_image_embedder` / `register_text_embedder` rather
# than `RouteRecord`. Guarded against staleness: if either ever registers a `RouteRecord`, this
# check fails so it cannot hide an unmigrated generator route.
EMBEDDER_ONLY_CRATES = frozenset({"mlx-gen-clip", "candle-gen-clip"})

# Remap / single-file dialect filenames that must never regress into unmigrated ad-hoc loaders.
REMAP_FILENAMES = frozenset({"comfyui.rs", "ldm.rs", "native_remap.rs", "gguf.rs"})

# Production-code markers proving a compatibility facade routes through declarative WeightPlan.
WEIGHT_PLAN_FACADE_RE = re.compile(
    r"\b(?:weight_plan|KeyRules|execute_mlx_weight_lifecycle|execute_candle_weight_lifecycle"
    r"|execute_audio_weight_lifecycle|execute_audio_weight_lifecycle_for_paths"
    r"|execute_audio_weight_lifecycle_tracked|execute_audio_checkpoint_lifecycle"
    r"|execute_audio_pth_weight_lifecycle|execute_yue2_safetensors_lifecycle"
    r"|compile_mlx_component_source|compile_candle_component_source"
    r"|compile_audio_component_source)\b"
)

# Existing retained facades whose crate's sibling loader/pipeline wraps them inside
# `execute_*_weight_lifecycle`. Each entry is verified against its sibling caller.
CALLER_DRIVEN_RETAINED_FACADES: dict[str, tuple[str, str]] = {
    "crates/media/candle-gen/candle-gen-z-image/src/comfyui.rs": (
        "crates/media/candle-gen/candle-gen-z-image/src/pipeline.rs",
        "execute_candle_weight_lifecycle",
    ),
    "crates/media/mlx-gen/mlx-gen-z-image/src/comfyui.rs": (
        "crates/media/mlx-gen/mlx-gen-z-image/src/loader.rs",
        "execute_mlx_weight_lifecycle",
    ),
    "crates/media/mlx-gen/mlx-gen-krea/src/native_remap.rs": (
        "crates/media/mlx-gen/mlx-gen-krea/src/loader.rs",
        "execute_mlx_weight_lifecycle",
    ),
}

MOD_WEIGHT_PLAN_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?\bmod\s+weight_plan\s*(?:;|\{)"
)
WEIGHT_PLAN_TYPE_RE = re.compile(r"\bWeightPlan\b")
COMPONENT_PLAN_TYPE_RE = re.compile(r"\bComponentPlan\b")
REGISTER_ROUTE_RE = re.compile(r"\.\s*register_route\s*\(")


def _prod_code(text: str) -> str:
    """Return comment/string-stripped production code with `#[cfg(test)]` items masked."""
    code = strip_comments_and_strings(text)
    if "cfg" not in text or "test" not in text:
        return code
    spans = cfg_test_spans(code)
    if not spans:
        return code
    chars = list(code)
    for start, end in spans:
        for idx in range(start, min(end, len(chars))):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def _weight_plan_files(crate_dir: Path) -> list[Path]:
    single = crate_dir / "src" / "weight_plan.rs"
    if single.is_file():
        return [single]
    mod_file = crate_dir / "src" / "weight_plan" / "mod.rs"
    if mod_file.is_file():
        return sorted((crate_dir / "src" / "weight_plan").rglob("*.rs"))
    return []


def _check_crate_weight_plan(crate_dir: Path, crate_name: str, root: Path) -> list[str]:
    violations: list[str] = []
    rel_crate = crate_dir.relative_to(root).as_posix()
    plan_files = _weight_plan_files(crate_dir)
    if not plan_files:
        violations.append(
            f"{rel_crate}: [missing-weight-plan] active provider crate `{crate_name}` must define "
            "`src/weight_plan.rs` (or `src/weight_plan/mod.rs`) with declarative `WeightPlan` / "
            "`ComponentPlan` definitions (SW-6993 / WGT-1 / DEC-6)"
        )
        return violations

    combined_prod = "\n".join(_prod_code(p.read_text(encoding="utf-8")) for p in plan_files)
    if not WEIGHT_PLAN_TYPE_RE.search(combined_prod) or not COMPONENT_PLAN_TYPE_RE.search(
        combined_prod
    ):
        rel_plan = plan_files[0].relative_to(root).as_posix()
        violations.append(
            f"{rel_plan}: [incomplete-weight-plan] `{crate_name}` weight_plan module must "
            "reference both `WeightPlan` and `ComponentPlan` in production code (SW-6993 / WGT-1)"
        )

    lib_rs = crate_dir / "src" / "lib.rs"
    if lib_rs.is_file():
        lib_prod = _prod_code(lib_rs.read_text(encoding="utf-8"))
        if not MOD_WEIGHT_PLAN_RE.search(lib_prod):
            rel_lib = lib_rs.relative_to(root).as_posix()
            violations.append(
                f"{rel_lib}: [unwired-weight-plan] `{crate_name}` defines `weight_plan` on disk "
                "but does not declare `mod weight_plan` in `src/lib.rs` (SW-6993 / WGT-1)"
            )
    return violations


def _find_owning_crate_dir(path: Path, root: Path) -> Path | None:
    for parent in path.parents:
        if parent == root:
            return None
        if (parent / "Cargo.toml").is_file() or (parent / "src").is_dir():
            if parent.name.startswith(("mlx-gen-", "candle-gen-", "candle-audio-")):
                return parent
    return None


def check(root: Path = ROOT) -> list[str]:
    """Scan `root` for declarative WeightPlan coverage and ad-hoc remap regressions."""
    violations: list[str] = []

    # 1. Every active provider crate registered in MLX / Candle media & audio catalogs (plus
    #    crate-API audio providers listed in `CRATE_API_PROVIDERS`) must own a valid declarative
    #    `weight_plan` module (`SW-6993`, `SW-7018`).
    for catalog_rel, crate_prefix, crates_base_rel in CATALOGS:
        catalog_path = root / catalog_rel
        if not catalog_path.is_file():
            continue
        prod = _prod_code(catalog_path.read_text(encoding="utf-8"))
        pattern = re.compile(rf"\b({crate_prefix}[a-z0-9_]+)(?:::[a-z0-9_]+)*::register_[a-z0-9_]+\s*\(")
        discovered = {m.group(1).replace("_", "-") for m in pattern.finditer(prod)}
        crate_api = re.search(r"\bpub\s+const\s+CRATE_API_PROVIDERS\b[^;]*;", prod)
        if crate_api:
            for m in re.finditer(rf"\b({crate_prefix}[a-z0-9_]+)::", crate_api.group(0)):
                discovered.add(m.group(1).replace("_", "-"))
        registered_crates = sorted(discovered)
        for crate_name in registered_crates:
            crate_dir = root / crates_base_rel / crate_name
            if not crate_dir.is_dir():
                continue
            if crate_name in EMBEDDER_ONLY_CRATES:
                # Staleness guard: embedder-only exemption breaks immediately if a route is added.
                for rs in sorted((crate_dir / "src").rglob("*.rs")):
                    if REGISTER_ROUTE_RE.search(_prod_code(rs.read_text(encoding="utf-8"))):
                        rel_rs = rs.relative_to(root).as_posix()
                        violations.append(
                            f"{rel_rs}: [stale-embedder-exemption] `{crate_name}` is listed in "
                            "`EMBEDDER_ONLY_CRATES` but registers a `RouteRecord` — add "
                            "`src/weight_plan.rs` and remove the exemption"
                        )
                continue
            violations.extend(_check_crate_weight_plan(crate_dir, crate_name, root))

    # 2. No standalone ad-hoc family remap file (`comfyui.rs`, `ldm.rs`, `native_remap.rs`,
    #    `gguf.rs`) under `crates/media` or `crates/audio` may bypass declarative `weight_plan`.
    for scan_root in (root / "crates" / "media", root / "crates" / "audio"):
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*.rs")):
            rel_parts = path.relative_to(root).parts
            if any(part in EXCLUDED_DIR_PARTS for part in rel_parts):
                continue
            if path.name not in REMAP_FILENAMES:
                continue
            rel = path.relative_to(root).as_posix()
            crate_dir = _find_owning_crate_dir(path, root)
            if crate_dir is None:
                continue
            if not _weight_plan_files(crate_dir):
                violations.append(
                    f"{rel}: [adhoc-remap-bypass] remap file `{path.name}` in `{crate_dir.name}` "
                    "has no sibling `src/weight_plan.rs` — migrate dialect rules into declarative "
                    "`WeightPlan` (SW-6993 / WGT-1 / DEC-6)"
                )
                continue

            prod = _prod_code(path.read_text(encoding="utf-8"))
            if WEIGHT_PLAN_FACADE_RE.search(prod):
                continue

            caller_spec = CALLER_DRIVEN_RETAINED_FACADES.get(rel)
            if caller_spec is not None:
                caller_rel, marker = caller_spec
                caller_path = root / caller_rel
                if caller_path.is_file() and marker in _prod_code(
                    caller_path.read_text(encoding="utf-8")
                ):
                    continue
                violations.append(
                    f"{rel}: [adhoc-remap-bypass] retained compatibility facade expected caller "
                    f"`{caller_rel}` to invoke `{marker}` (SW-6993 / WGT-1 / DEC-6)"
                )
                continue

            violations.append(
                f"{rel}: [adhoc-remap-bypass] standalone remap file `{path.name}` does not "
                "reference `weight_plan` / `KeyRules` / `execute_*_weight_lifecycle` — do not add "
                "or regrow ad-hoc family loaders outside declarative `WeightPlan` "
                "(SW-6993 / WGT-1 / DEC-6)"
            )

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="repository root to scan (defaults to this checkout)",
    )
    args = parser.parse_args()
    violations = check(args.root)
    for violation in violations:
        print(violation, file=sys.stderr)
    if not violations:
        print(
            "WeightPlan structural guard OK "
            "(all active MLX/Candle media and audio provider crates declare WeightPlan; "
            "0 unmigrated ad-hoc remap files)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
