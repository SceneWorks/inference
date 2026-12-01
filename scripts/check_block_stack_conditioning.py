#!/usr/bin/env python3
"""SW-7010 / ENG-12 / COMP-3 / COMP-5 / MEM-4 / DEC-6 structural guard for BlockStack,
shared conditioning modules, and equivalent R3/R4 admission.

Enforces single-owner transformer block stacks (`BlockStack` / `MlxBlockStack` / `CandleBlockStack`),
single-owner shared conditioning injectors (`RefBundle`, `ControlNetResidualInjector`,
`VaceHintInjector`, `DecoupledExtraKvInjector`, `ReferenceTokenConcatenator`), removal of all
per-family `block_stream.rs` files, no raw family `run_windowed(` loops outside `BlockStack` and the
closed documented non-DiT/auxiliary allowlist, and `FeatureClass::Equivalent`-only R3/R4 admission —
using pure static source inspection with zero Cargo builds or model execution.

Four classes of regressions are rejected:
1. `no-family-block-stream-file`: reintroducing any `block_stream.rs` file or production
   `mod block_stream;` declaration under `crates/media/**` (`COMP-3`).
2. `single-owner-block-stack-and-conditioning`: defining `struct BlockStack`, `struct MlxBlockStack`,
   `struct CandleBlockStack`, `struct RefBundle`, `struct ControlNetResidualInjector`,
   `struct VaceHintInjector`, `struct DecoupledExtraKvInjector`, or
   `struct ReferenceTokenConcatenator` outside their canonical single-owner files (`COMP-3`, `COMP-5`).
3. `no-raw-family-block-window-loop`: calling `run_windowed(` in production code outside canonical
   `BlockStack` / `block_window` / `block_residency` owners and the closed documented non-DiT /
   auxiliary branch allowlist (`COMP-3`).
4. `equivalent-r3-r4-admission`: weakening `BoundedAttentionFeature::class` or
   `BlockResidencyFeature::class` away from `FeatureClass::Equivalent`, or weakening
   `qualify_r3_attention_candidate` / `select_equivalent_r3_admission` /
   `qualify_r4_block_window_candidate` / `select_equivalent_r4_admission` away from
   `FeatureClass::Equivalent` qualification (`MEM-4`, `DEC-8`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from check_attention_op import matching_brace, rust_production_mask  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIR_PARTS = frozenset(
    {"vendor", "_vendor", "tests", "examples", "benches", "target", ".git"}
)

MOD_BLOCK_STREAM_DECL = re.compile(r"\bmod\s+block_stream\s*;")

# Canonical single-owner files per shared BlockStack / conditioning type (`COMP-3`, `COMP-5`).
CANONICAL_OWNERS: dict[str, frozenset[str]] = {
    "BlockStack": frozenset({"crates/contracts/gen-core/src/block_stack.rs"}),
    "MlxBlockStack": frozenset({"crates/layers/mlx-layers/src/block_stack.rs"}),
    "CandleBlockStack": frozenset({"crates/layers/candle-layers/src/block_stack.rs"}),
    "RefBundle": frozenset({"crates/contracts/gen-core/src/conditioning_module.rs"}),
    "ControlNetResidualInjector": frozenset(
        {
            "crates/media/mlx-gen/src/conditioning.rs",
            "crates/media/candle-gen/candle-gen/src/conditioning.rs",
        }
    ),
    "VaceHintInjector": frozenset(
        {
            "crates/media/mlx-gen/src/conditioning.rs",
            "crates/media/candle-gen/candle-gen/src/conditioning.rs",
        }
    ),
    "DecoupledExtraKvInjector": frozenset(
        {
            "crates/media/mlx-gen/src/conditioning.rs",
            "crates/media/candle-gen/candle-gen/src/conditioning.rs",
        }
    ),
    "ReferenceTokenConcatenator": frozenset(
        {
            "crates/media/mlx-gen/src/conditioning.rs",
            "crates/media/candle-gen/candle-gen/src/conditioning.rs",
        }
    ),
}

CANONICAL_STRUCT_DEF = re.compile(
    r"\bstruct\s+("
    + "|".join(re.escape(name) for name in sorted(CANONICAL_OWNERS))
    + r")\b"
)

RUN_WINDOWED_CALL = re.compile(r"\brun_windowed\s*\(")

# Canonical `BlockStack` / block-window owners plus the closed documented non-DiT / auxiliary
# seams that legitimately call `run_windowed(`.
ALLOWED_RUN_WINDOWED_FILES = frozenset(
    {
        # Canonical block-stack & backend window drivers
        "crates/contracts/gen-core/src/block_stack.rs",
        "crates/contracts/gen-core/src/block_window.rs",
        "crates/media/mlx-gen/src/block_residency.rs",
        "crates/media/candle-gen/candle-gen/src/block_window.rs",
        # Closed documented non-DiT / auxiliary branch seams:
        # - Shared L2 T5 encoder tower
        "crates/media/mlx-gen/src/towers/t5.rs",
        # - SenseNova dual-path Mixture-of-Transformers (MoT) backbone
        "crates/media/mlx-gen/mlx-gen-sensenova/src/qwen3.rs",
        # - Z-Image Fun-ControlNet auxiliary control branch (non-base-DiT hint stream)
        "crates/media/mlx-gen/mlx-gen-z-image/src/control_transformer.rs",
        "crates/media/candle-gen/candle-gen-z-image/src/control.rs",
    }
)


def _iter_rust_files(base: Path, root: Path) -> list[tuple[str, Path]]:
    if not base.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for path in sorted(base.rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part in IGNORED_DIR_PARTS for part in parts):
            continue
        out.append((rel, path))
    return out


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _check_equivalent_r3_r4_admission(root: Path) -> list[str]:
    violations: list[str] = []

    feature_path = root / "crates/contracts/gen-core/src/feature.rs"
    if feature_path.is_file():
        mask = rust_production_mask(feature_path.read_text(encoding="utf-8"))
        for feature_type in ("BoundedAttentionFeature", "BlockResidencyFeature"):
            impl_match = re.search(
                rf"\bimpl\s+FeatureSpec\s+for\s+{feature_type}\b",
                mask,
            )
            if impl_match is None:
                violations.append(
                    f"crates/contracts/gen-core/src/feature.rs: [equivalent-r3-r4-admission] "
                    f"missing `impl FeatureSpec for {feature_type}` (MEM-4 / DEC-8)"
                )
                continue
            brace = mask.find("{", impl_match.end())
            if brace < 0:
                continue
            impl_body = mask[brace : matching_brace(mask, brace) + 1]
            class_match = re.search(
                r"\bfn\s+class\s*\(\s*&self\s*\)\s*->\s*FeatureClass\s*\{",
                impl_body,
            )
            if class_match is None:
                violations.append(
                    f"crates/contracts/gen-core/src/feature.rs: [equivalent-r3-r4-admission] "
                    f"`{feature_type}` must implement `fn class(&self) -> FeatureClass` (MEM-4 / DEC-8)"
                )
                continue
            c_open = class_match.end() - 1
            c_body = impl_body[c_open : matching_brace(impl_body, c_open) + 1]
            if "FeatureClass::Equivalent" not in c_body:
                violations.append(
                    f"crates/contracts/gen-core/src/feature.rs: [equivalent-r3-r4-admission] "
                    f"`{feature_type}::class` must return `FeatureClass::Equivalent` (MEM-4 / DEC-8)"
                )

    pricing_path = root / "crates/contracts/gen-core/src/memory_strategy/pricing.rs"
    if pricing_path.is_file():
        mask = rust_production_mask(pricing_path.read_text(encoding="utf-8"))
        checks: tuple[tuple[str, tuple[str, ...]], ...] = (
            (
                "qualify_r3_attention_candidate",
                (
                    "FeatureClass::Equivalent",
                    "changes_quantization_tier",
                    "alters_recipe_trajectory",
                    "MemoryStrategySupport::Implemented",
                ),
            ),
            (
                "select_equivalent_r3_admission",
                (
                    "MemoryStrategy::BoundedAttention",
                    "MemoryStrategySupport::Implemented",
                    "qualify_r3_attention_candidate",
                ),
            ),
            (
                "qualify_r4_block_window_candidate",
                (
                    "FeatureClass::Equivalent",
                    "changes_quantization_tier",
                    "alters_recipe_trajectory",
                    "is_streamable",
                    "MemoryStrategySupport::Implemented",
                ),
            ),
            (
                "select_equivalent_r4_admission",
                (
                    "is_streamable",
                    "MemoryStrategy::BoundedTransformerResidency",
                    "MemoryStrategySupport::Implemented",
                    "qualify_r4_block_window_candidate",
                ),
            ),
        )
        for fn_name, required_tokens in checks:
            fn_match = re.search(rf"\bpub\s+fn\s+{fn_name}\b", mask)
            if fn_match is None:
                violations.append(
                    f"crates/contracts/gen-core/src/memory_strategy/pricing.rs: [equivalent-r3-r4-admission] "
                    f"missing `{fn_name}` guard (MEM-4 / DEC-8)"
                )
                continue
            brace = mask.find("{", fn_match.end())
            if brace < 0:
                continue
            body = mask[brace : matching_brace(mask, brace) + 1]
            for token in required_tokens:
                if token not in body:
                    violations.append(
                        f"crates/contracts/gen-core/src/memory_strategy/pricing.rs: [equivalent-r3-r4-admission] "
                        f"`{fn_name}` must enforce `{token}` (MEM-4 / DEC-8)"
                    )

    return violations


def check(root: Path = ROOT) -> list[str]:
    """Return structural violations for BlockStack, conditioning modules, and R3/R4 admission."""
    violations: list[str] = []

    # 1. `no-family-block-stream-file`: zero `block_stream.rs` files anywhere under `crates/media/`.
    media_root = root / "crates/media"
    if media_root.is_dir():
        for path in sorted(media_root.rglob("block_stream.rs")):
            rel = path.relative_to(root).as_posix()
            parts = rel.split("/")
            if any(part in IGNORED_DIR_PARTS for part in parts):
                continue
            violations.append(
                f"{rel}: [no-family-block-stream-file] per-family `block_stream.rs` must not exist; "
                "use shared `BlockStack` / backend residency instead (COMP-3)"
            )

    # Scan all production Rust files under `crates/`.
    for rel, path in _iter_rust_files(root / "crates", root):
        raw = path.read_text(encoding="utf-8")
        mask = rust_production_mask(raw)

        # 1b. Reject reintroducing `mod block_stream;` under `crates/media/`.
        if rel.startswith("crates/media/"):
            m_mod = MOD_BLOCK_STREAM_DECL.search(mask)
            if m_mod is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m_mod.start())}: [no-family-block-stream-file] "
                    "`mod block_stream;` declaration forbidden under `crates/media/` (COMP-3)"
                )

        # 2. `single-owner-block-stack-and-conditioning`
        for m_struct in CANONICAL_STRUCT_DEF.finditer(mask):
            sym = m_struct.group(1)
            allowed = CANONICAL_OWNERS[sym]
            if rel not in allowed:
                owners_fmt = ", ".join(sorted(allowed))
                violations.append(
                    f"{rel}:{_line_no(mask, m_struct.start())}: [single-owner-block-stack-and-conditioning] "
                    f"`struct {sym}` must live only in its canonical owner ({owners_fmt}) (COMP-3 / COMP-5)"
                )

        # 3. `no-raw-family-block-window-loop`
        if rel not in ALLOWED_RUN_WINDOWED_FILES:
            for m_rw in RUN_WINDOWED_CALL.finditer(mask):
                # Skip trait/fn definitions (`fn run_windowed(`)
                prefix = mask[max(0, m_rw.start() - 12) : m_rw.start()]
                if re.search(r"\bfn\s+$", prefix):
                    continue
                violations.append(
                    f"{rel}:{_line_no(mask, m_rw.start())}: [no-raw-family-block-window-loop] "
                    "direct `run_windowed(` call outside `BlockStack` and documented non-DiT allowlist (COMP-3)"
                )

    # 4. `equivalent-r3-r4-admission`
    violations.extend(_check_equivalent_r3_r4_admission(root))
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
            "BlockStack, conditioning & R3/R4 guard OK "
            "(no family block_stream.rs, single-owner BlockStack/conditioning, "
            "no raw family run_windowed loops, FeatureClass::Equivalent R3/R4 admission)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
