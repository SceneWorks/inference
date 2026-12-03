#!/usr/bin/env python3
"""SW-7013 / SW-7014 / ENG-13 / E1 / MEM-1 / MEM-2 / MEM-5 / DEC-6 structural guard for
route-derived memory contracts and retired `MemoryRequestScope` / legacy scope-behavior APIs.

Enforces single-owner route-derived memory contract construction
(`crates/contracts/gen-core/src/route/memory_derive.rs`), complete removal of legacy fixture /
surface-resolver / resident-only registration APIs, complete retirement of `MemoryRequestScope`,
`MemoryBehaviorRegistration`, and legacy scope/behavior shims, zero hand-authored
`MemoryProviderContract` / `MemoryStrategyCapability` / `MemoryStrategySupport` construction inside
`crates/media/**` production code, and `RouteStructure::memory_contract` coverage on every
memory-bound route — using pure static source inspection with zero Cargo builds or model execution.

Four classes of regressions are rejected:
1. `legacy-memory-fixture-api`: reintroducing any removed `MemoryContractFixtureRegistration`,
   `MemoryContractSurfaceResolverRegistration`, `ResidentOnlyMemoryContractRegistration`,
   `register_*fixture*`, `register_resident_only_memory_contract`, `with_memory_fixture*`,
   `with_memory_surface_resolver*`, `with_resident_only_memory*`, or
   `*_registrations()` API symbol in production Rust code under `crates/`.
2. `legacy-memory-scope-api`: reintroducing `MemoryRequestScope`, `delegate_memory_request_scope`,
   `MemoryBehaviorRegistration`, `with_memory_behavior*`, `register_memory_behavior`,
   `begin_memory_strategy_request`, `begin_planned_memory_strategy_request`, or retired request
   scope / behavior shims in production Rust code under `crates/` (`SW-7014` / `MEM-1` / `MEM-5`).
3. `hand-authored-provider-contract`: constructing `MemoryProviderContract { ... }`,
   `MemoryStrategyCapability { ... }`, `.support = ...`, `support: MemoryStrategySupport::...`,
   non-comparison/non-pattern `MemoryStrategySupport::{Implemented,Missing,StructurallyNotApplicable}`
   expressions, or unallowlisted `MemoryProviderContract::compatibility_default(...)` calls inside
   `crates/media/**` production code (`MEM-2`).
4. `single-owner-memory-derivation` / `route-memory-contract-derivation`: defining
   `derive_memory_contract*` outside `crates/contracts/gen-core/src/route/memory_derive.rs`,
   weakening `ProviderRegistry::memory_contract_surfaces()` away from `route_record` +
   `derive_memory_contract`, or attaching `.with_*memory*` bindings in a `crates/media/**` crate
   or `RouteRecord` literal without `memory_contract: Some(...)`.
5. `per-family-ios-pricing`: any `ios_pricing*` file/directory, `mod ios_pricing` declaration,
   per-family `fn ios_pricing*` definition, or production `IosPricing {` / `IosPricing::default()`
   construction inside `crates/media/mlx-gen/mlx-gen-*/src/**` (`MEM-6` / `DEC-6` / `SW-7015`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from check_attention_op import matching_brace, rust_production_mask, strip_comments_and_strings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIR_PARTS = frozenset(
    {"vendor", "_vendor", "tests", "examples", "benches", "target", ".git"}
)

CANONICAL_MEMORY_DERIVE = "crates/contracts/gen-core/src/route/memory_derive.rs"
CANONICAL_REGISTRY_PROVIDERS = "crates/contracts/gen-core/src/registry/providers.rs"

FORBIDDEN_LEGACY_FIXTURE_SYMBOLS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sym, re.compile(rf"\b{re.escape(sym)}\b"))
    for sym in (
        "MemoryContractFixtureRegistration",
        "MemoryContractSurfaceResolverRegistration",
        "ResidentOnlyMemoryContractRegistration",
        "register_memory_contract_fixture",
        "register_memory_contract_surface_resolver",
        "register_resident_only_memory_contract",
        "with_memory_fixture",
        "with_memory_fixture_registration",
        "with_memory_surface_resolver",
        "with_memory_surface_resolver_registration",
        "with_resident_only_memory",
        "with_resident_only_memory_registration",
        "memory_contract_fixture_registrations",
        "memory_contract_surface_resolver_registrations",
        "resident_only_memory_contract_registrations",
    )
)

FORBIDDEN_LEGACY_SCOPE_SYMBOLS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (sym, re.compile(rf"\b{re.escape(sym)}\b"))
    for sym in (
        "MemoryRequestScope",
        "delegate_memory_request_scope",
        "MemoryBehaviorRegistration",
        "MemoryBehaviorBeginRequest",
        "with_memory_behavior",
        "with_memory_behavior_registration",
        "register_memory_behavior",
        "memory_behavior_registrations",
        "begin_memory_strategy_request",
        "begin_planned_memory_strategy_request",
        "generate_planned_with_execution_report",
        "generate_with_scoped_execution_report",
        "generate_video_planned_with_execution_report",
        "LegacyScopePhaseObserver",
        "ReferenceScope",
        "ScopeLifecycleRecorder",
        "VideoScope",
        "CandleRequestScopeCore",
        "CandleRequestScopeConfig",
        "MlxRequestScopeCore",
        "MlxRequestScopeConfig",
        "profile_memory_behavior_registration",
        "standard_begin_request",
        "registered_begin_request",
        "run_request_scoped",
    )
) + (
    ("RenderRun::new", re.compile(r"\bRenderRun::new\b")),
    ("fn configure_decode", re.compile(r"\bfn\s+configure_decode\b")),
)

STRUCT_LITERAL_START = re.compile(r"\b(MemoryStrategyCapability|MemoryProviderContract)\s*\{")
DOT_SUPPORT_ASSIGN = re.compile(r"\.\s*support\s*=(?!=)")
FIELD_SUPPORT_INIT = re.compile(
    r"\bsupport\s*:\s*(?:[A-Za-z_][A-Za-z0-9_]*::)*MemoryStrategySupport\b"
)
SUPPORT_VARIANT = re.compile(
    r"(?:\b[A-Za-z_][A-Za-z0-9_]*::)*"
    r"MemoryStrategySupport::(?:Implemented|Missing|StructurallyNotApplicable)\b"
)
COMPAT_DEFAULT_CALL = re.compile(
    r"(?:\b[A-Za-z_][A-Za-z0-9_]*::)*MemoryProviderContract::compatibility_default\s*\("
)

# Closed, staleness-checked allowlist of non-contract resident-only fallbacks in `crates/media/**`.
COMPATIBILITY_DEFAULT_ALLOWLIST: dict[str, str] = {
    "crates/media/candle-gen/candle-gen-sdxl/src/lib.rs": (
        "resident-only compatibility fallback inside `memory_strategy_safety_check` when `self.memory_contract` is `None`"
    ),
    "crates/media/mlx-gen/mlx-gen-pulid/src/pulid_flux.rs": (
        "resident-only fallback inside `PulidFlux::new` for direct FLUX construction without an attached contract"
    ),
}

DERIVE_FN_DEF = re.compile(
    r"\bfn\s+(derive_memory_contract(?:_with_overrides|_surfaces)?)\b"
)
WITH_MEMORY_BINDING = re.compile(
    r"\.\s*with_(?:composed_)?memory(?:_registration|_execution|_execution_registration)?\s*\("
)
ROUTE_RECORD_LITERAL = re.compile(r"\b(?:[A-Za-z_][A-Za-z0-9_]*::)*RouteRecord\s*\{")
MEMORY_CONTRACT_SOME = re.compile(r"\bmemory_contract\s*:\s*Some\s*\(")
MEMORY_CONTRACT_NONE = re.compile(r"\bmemory_contract\s*:\s*None\b")
MEMORY_CONTRACT_MUT_SOME = re.compile(r"\.\s*memory_contract\s*=\s*Some\s*\(")
MOD_IOS_PRICING_DECL = re.compile(r"\bmod\s+ios_pricing\b")
FN_IOS_PRICING_DEF = re.compile(r"\bfn\s+ios_pricing[A-Za-z0-9_]*\b")
IOS_PRICING_CONSTRUCTION = re.compile(r"\bIosPricing\s*(?:\{|::default\s*\()")


def _iter_rust_files(base: Path, root: Path) -> list[tuple[str, Path]]:
    if not base.is_dir():
        return []
    out: list[tuple[str, Path]] = []
    for path in sorted(base.rglob("*.rs")):
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part in IGNORED_DIR_PARTS for part in parts):
            continue
        if path.name == "tests.rs" or path.name.endswith("_tests.rs"):
            continue
        out.append((rel, path))
    return out


def _line_no(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _is_return_type_brace(mask: str, ident_pos: int) -> bool:
    """Return True when `ident {` is a function return type rather than a struct literal."""
    stmt_start = max(
        mask.rfind(";", 0, ident_pos),
        mask.rfind("{", 0, ident_pos),
        mask.rfind("}", 0, ident_pos),
    )
    prefix = mask[stmt_start + 1 : ident_pos]
    return "->" in prefix


def _enclosing_call_name(mask: str, pos: int) -> str | None:
    """Return the identifier/macro immediately before the innermost open `(` wrapping `pos`."""
    depth = 0
    for i in range(pos - 1, -1, -1):
        ch = mask[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                head = mask[max(0, i - 32) : i].rstrip()
                m = re.search(r"([A-Za-z_][A-Za-z0-9_]*!?)$", head)
                return m.group(1) if m else None
            depth -= 1
    return None


def _is_match_arm_pattern(mask: str, start: int, end: int) -> bool:
    """Return True if `[start, end)` sits inside a `match` arm pattern before `=>`."""
    # Look ahead until the next `=>`, `;`, `=`, or unbalanced `{`/`}` at our depth.
    paren_depth = 0
    brace_depth = 0
    i = end
    n = len(mask)
    found_arrow = False
    while i < n and i - end < 240:
        ch = mask[i]
        if ch in "([":
            paren_depth += 1
        elif ch in ")]":
            if paren_depth == 0:
                # Could close `Some(...)` before `=>`! Stop scanning parens only if unmatched with inner.
                paren_depth = -1
            else:
                paren_depth -= 1
        elif ch == "{":
            if paren_depth <= 0:
                break
            brace_depth += 1
        elif ch == "}":
            if brace_depth == 0:
                break
            brace_depth -= 1
        elif ch == ";":
            break
        elif mask.startswith("=>", i) and brace_depth == 0:
            found_arrow = True
            break
        elif mask[i] == "=" and not mask.startswith("==", i) and not mask.startswith("!=", i - 1):
            break
        i += 1
    if not found_arrow:
        return False

    # Reject constructed expressions inside match arms (i.e. after `=>`, `=`, `return`, `:`).
    before = mask[max(0, start - 80) : start].rstrip()
    # Unwrap `Some(` if our token sits inside `Some(MemoryStrategySupport::...)`.
    if before.endswith("("):
        before = before[:-1].rstrip()
        if before.endswith("Some"):
            before = before[:-4].rstrip()
    if re.search(r"(?:=>|[^=!<>]=|:\s*|return\s*)$", before) and not before.endswith("::"):
        return False
    return True


def _is_read_only_support_usage(mask: str, start: int, end: int) -> bool:
    """Return True if a `MemoryStrategySupport::{Implemented,Missing,...}` token is read-only."""
    before = mask[max(0, start - 80) : start].rstrip()
    after = mask[end : min(len(mask), end + 40)].lstrip()
    if before.endswith(("==", "!=")) or after.startswith(("==", "!=")):
        return True
    # `matches!(expr, pat)`
    enclosing = _enclosing_call_name(mask, start)
    if enclosing == "matches!" or (
        enclosing == "Some" and _enclosing_call_name(mask, start - 5) == "matches!"
    ):
        return True
    # Walk parens upward to check if wrapped inside `matches!(...)`.
    p_depth = 0
    for idx in range(start - 1, max(-1, start - 200), -1):
        ch = mask[idx]
        if ch == ")":
            p_depth += 1
        elif ch == "(":
            if p_depth == 0:
                head = mask[max(0, idx - 16) : idx].rstrip()
                if head.endswith("matches!"):
                    return True
            else:
                p_depth -= 1
    if _is_match_arm_pattern(mask, start, end):
        return True
    return False


def _crate_key(rel: str) -> str | None:
    parts = rel.split("/")
    if len(parts) >= 4 and parts[0] == "crates" and parts[1] == "media" and parts[2] in (
        "mlx-gen",
        "candle-gen",
    ):
        if parts[3] == "src":
            return f"{parts[1]}/{parts[2]}"
        return f"{parts[1]}/{parts[2]}/{parts[3]}"
    if len(parts) >= 3 and parts[0] == "crates" and parts[1] == "audio":
        return f"{parts[1]}/{parts[2]}"
    return None


def _check_canonical_owners(root: Path) -> list[str]:
    violations: list[str] = []

    derive_path = root / CANONICAL_MEMORY_DERIVE
    if not derive_path.is_file():
        violations.append(
            f"{CANONICAL_MEMORY_DERIVE}: [single-owner-memory-derivation] "
            "canonical route memory-derivation file is missing (`SW-7013` / `ENG-13`)"
        )
    else:
        mask = rust_production_mask(derive_path.read_text(encoding="utf-8"))
        for fn_name in (
            "derive_memory_contract",
            "derive_memory_contract_with_overrides",
            "derive_memory_contract_surfaces",
        ):
            if re.search(rf"\bpub\s+fn\s+{fn_name}\b", mask) is None:
                violations.append(
                    f"{CANONICAL_MEMORY_DERIVE}: [single-owner-memory-derivation] "
                    f"missing canonical `pub fn {fn_name}`"
                )

    providers_path = root / CANONICAL_REGISTRY_PROVIDERS
    if providers_path.is_file():
        mask = rust_production_mask(providers_path.read_text(encoding="utf-8"))
        fn_match = re.search(r"\bpub\s+fn\s+memory_contract_surfaces\b", mask)
        if fn_match is None:
            violations.append(
                f"{CANONICAL_REGISTRY_PROVIDERS}: [single-owner-memory-derivation] "
                "missing `ProviderRegistry::memory_contract_surfaces`"
            )
        else:
            brace = mask.find("{", fn_match.end())
            if brace >= 0:
                body = mask[brace : matching_brace(mask, brace) + 1]
                for required in ("route_record", "derive_memory_contract"):
                    if required not in body:
                        violations.append(
                            f"{CANONICAL_REGISTRY_PROVIDERS}: [single-owner-memory-derivation] "
                            f"`memory_contract_surfaces` must derive through `{required}`"
                        )
    return violations


def check(root: Path = ROOT) -> list[str]:
    """Return structural violations for SW-7013 route-derived memory contracts."""
    violations: list[str] = []
    seen_compat_default: set[str] = set()
    crate_with_memory: dict[str, str] = {}
    crate_with_spec: set[str] = set()

    for rel, path in _iter_rust_files(root / "crates", root):
        raw = path.read_text(encoding="utf-8")
        mask = rust_production_mask(raw)

        # 1. `legacy-memory-fixture-api`: zero occurrences in any production file under `crates/`.
        for sym, pat in FORBIDDEN_LEGACY_FIXTURE_SYMBOLS:
            m = pat.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [legacy-memory-fixture-api] "
                    f"removed legacy fixture/resolver/resident-only API `{sym}` must stay deleted (`MEM-2`)"
                )

        # 1b. `legacy-memory-scope-api`: zero occurrences of retired MemoryRequestScope /
        # MemoryBehaviorRegistration / scope-shim APIs in any production file under `crates/`.
        for sym, pat in FORBIDDEN_LEGACY_SCOPE_SYMBOLS:
            m = pat.search(mask)
            if m is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m.start())}: [legacy-memory-scope-api] "
                    f"retired request-scope/behavior API `{sym}` must stay deleted (`SW-7014` / `ENG-13`)"
                )

        # 3a. Single-owner `derive_memory_contract*` definitions.
        for m_fn in DERIVE_FN_DEF.finditer(mask):
            if rel != CANONICAL_MEMORY_DERIVE:
                violations.append(
                    f"{rel}:{_line_no(mask, m_fn.start())}: [single-owner-memory-derivation] "
                    f"`{m_fn.group(1)}` must only live in `{CANONICAL_MEMORY_DERIVE}` (`SW-7013`)"
                )

        if not rel.startswith(("crates/media/", "crates/audio/")):
            continue

        # 2. `hand-authored-provider-contract` in `crates/media/**` and `crates/audio/**`
        # production code (`MEM-2`, `SW-7018`).
        for m_lit in STRUCT_LITERAL_START.finditer(mask):
            if _is_return_type_brace(mask, m_lit.start()):
                continue
            violations.append(
                f"{rel}:{_line_no(mask, m_lit.start())}: [hand-authored-provider-contract] "
                f"provider code must not construct `{m_lit.group(1)}` directly; derive from `RouteMemoryContractSpec` (`MEM-2`)"
            )

        m_dot = DOT_SUPPORT_ASSIGN.search(mask)
        if m_dot is not None:
            violations.append(
                f"{rel}:{_line_no(mask, m_dot.start())}: [hand-authored-provider-contract] "
                "provider code must not mutate `.support = ...` directly (`MEM-2`)"
            )

        m_fld = FIELD_SUPPORT_INIT.search(mask)
        if m_fld is not None:
            violations.append(
                f"{rel}:{_line_no(mask, m_fld.start())}: [hand-authored-provider-contract] "
                "provider code must not initialize `support: MemoryStrategySupport::...` directly (`MEM-2`)"
            )

        for m_sup in SUPPORT_VARIANT.finditer(mask):
            if not _is_read_only_support_usage(mask, m_sup.start(), m_sup.end()):
                violations.append(
                    f"{rel}:{_line_no(mask, m_sup.start())}: [hand-authored-provider-contract] "
                    f"non-comparison `{m_sup.group(0)}` in provider production code (`MEM-2`)"
                )

        for m_compat in COMPAT_DEFAULT_CALL.finditer(mask):
            if rel in COMPATIBILITY_DEFAULT_ALLOWLIST:
                seen_compat_default.add(rel)
            else:
                violations.append(
                    f"{rel}:{_line_no(mask, m_compat.start())}: [hand-authored-provider-contract] "
                    "`MemoryProviderContract::compatibility_default(...)` is forbidden in provider production code outside the documented fallback allowlist (`MEM-2`)"
                )

        # 3b. Route derivation coverage across `crates/media/**`.
        crate = _crate_key(rel)
        m_bind = WITH_MEMORY_BINDING.search(mask)
        if crate is not None and m_bind is not None:
            crate_with_memory.setdefault(crate, f"{rel}:{_line_no(mask, m_bind.start())}")
        if crate is not None and (
            MEMORY_CONTRACT_SOME.search(mask) is not None
            or MEMORY_CONTRACT_MUT_SOME.search(mask) is not None
        ):
            crate_with_spec.add(crate)

        for m_rr in ROUTE_RECORD_LITERAL.finditer(mask):
            if _is_return_type_brace(mask, m_rr.start()):
                continue
            brace = m_rr.end() - 1
            try:
                close = matching_brace(mask, brace)
            except ValueError:
                continue
            body = mask[brace : close + 1]
            is_audio_route = rel.startswith("crates/audio/")
            if not is_audio_route and WITH_MEMORY_BINDING.search(body) is None:
                continue
            if MEMORY_CONTRACT_SOME.search(body) is None or MEMORY_CONTRACT_NONE.search(body) is not None:
                violations.append(
                    f"{rel}:{_line_no(mask, m_rr.start())}: [route-memory-contract-derivation] "
                    "`RouteRecord` must declare `memory_contract: Some(...)` (`E1` / `MEM-1` / `SW-7018`)"
                )

    for crate, site in sorted(crate_with_memory.items()):
        if crate not in crate_with_spec:
            violations.append(
                f"{site}: [route-memory-contract-derivation] "
                f"`{crate}` attaches memory bindings without declaring `memory_contract: Some(...)` on a `RouteRecord` (`E1` / `MEM-1`)"
            )

    if root == ROOT or (root / "crates/media").is_dir():
        for allowed_rel in sorted(COMPATIBILITY_DEFAULT_ALLOWLIST):
            if allowed_rel not in seen_compat_default and (root / allowed_rel).is_file():
                violations.append(
                    f"{allowed_rel}: [hand-authored-provider-contract] "
                    "stale `COMPATIBILITY_DEFAULT_ALLOWLIST` entry (no `compatibility_default` call found); delete it so the guard tightens"
                )

    if (root / "crates/contracts/gen-core").is_dir():
        violations.extend(_check_canonical_owners(root))
    violations.extend(_check_no_per_family_ios_pricing(root))
    return violations


def _check_no_per_family_ios_pricing(root: Path) -> list[str]:
    """Enforce DEC-6 / MEM-6 / SW-7015: zero per-family `ios_pricing*` files, `mod ios_pricing`,
    `fn ios_pricing*`, or production `IosPricing` construction in `mlx-gen-*/src/**`."""
    mlx_gen_root = root / "crates/media/mlx-gen"
    if not mlx_gen_root.is_dir():
        return []
    violations: list[str] = []
    for family_dir in sorted(mlx_gen_root.iterdir()):
        if not family_dir.is_dir() or not family_dir.name.startswith("mlx-gen-"):
            continue
        src_dir = family_dir / "src"
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.rglob("*")):
            rel = entry.relative_to(root).as_posix()
            if "ios_pricing" in entry.name:
                violations.append(
                    f"{rel}: [per-family-ios-pricing] per-family `ios_pricing` path is forbidden (`MEM-6` / `DEC-6`)"
                )
                continue
            if entry.is_file() and entry.suffix == ".rs":
                raw = entry.read_text(encoding="utf-8")
                stripped = strip_comments_and_strings(raw)
                m = MOD_IOS_PRICING_DECL.search(stripped)
                if m is not None:
                    violations.append(
                        f"{rel}:{_line_no(stripped, m.start())}: [per-family-ios-pricing] per-family `mod ios_pricing` declaration is forbidden (`MEM-6` / `DEC-6`)"
                    )
                rel_parts = entry.relative_to(src_dir).parts
                if (
                    any(part in IGNORED_DIR_PARTS for part in rel_parts)
                    or entry.name == "tests.rs"
                    or entry.name.endswith("_tests.rs")
                ):
                    continue
                prod_mask = rust_production_mask(raw)
                for m_fn in FN_IOS_PRICING_DEF.finditer(prod_mask):
                    violations.append(
                        f"{rel}:{_line_no(prod_mask, m_fn.start())}: [per-family-ios-pricing] "
                        f"per-family `{m_fn.group(0)}` definition is forbidden in production code (`MEM-6` / `DEC-6`)"
                    )
                for m_ctor in IOS_PRICING_CONSTRUCTION.finditer(prod_mask):
                    if m_ctor.group(0).endswith("{") and _is_return_type_brace(prod_mask, m_ctor.start()):
                        continue
                    violations.append(
                        f"{rel}:{_line_no(prod_mask, m_ctor.start())}: [per-family-ios-pricing] "
                        "per-family `IosPricing` construction is forbidden in production code (`MEM-6` / `DEC-6`)"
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
            "Memory contracts guard OK "
            "(no legacy fixtures, no retired request-scope/behavior APIs, "
            "no hand-authored provider contracts, single-owner RouteRecord derivation)"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
