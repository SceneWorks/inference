#!/usr/bin/env python3
"""SW-6987 / DEC-6 / TOOL-4 structural guard: production eval/sync routes through `ExecPolicy`.

Every production MLX evaluation/synchronization call and every production Candle device
synchronization call across family and LLM crates must route through the single canonical backend
execution policy owner. The rehomed shared Qwen3-VL modules are scanned with their backend's
family crates:

- MLX:    `crates/layers/mlx-layers/src/exec_policy.rs` (`MlxExecPolicy` / `mlx_gen::exec_policy`)
- Candle: `crates/layers/candle-layers/src/exec_policy.rs` (`CandleExecPolicy` / `candle_gen::exec_policy`)

This is a pure source scan (no build, no GPU). Comments, string/char literals, `vendor/`,
`_vendor/`, `tests/`, `examples/`, `benches/`, `tests.rs` / `*_tests.rs` files, inline
`#[cfg(test)]` / `#[cfg(all(..., test, ...))]` items, and out-of-line modules exclusively declared
under `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` (or transitively from test-only modules) are
excluded before scanning so tests and documentation never false-positive.

Two classes of regressions are rejected:
1. `mlx-direct-eval`: direct MLX evaluation/synchronization calls or imports under
   `crates/media/mlx-gen/mlx-gen-*` and `crates/llm/mlx-llm`:
   - `transforms::eval(` / `transforms::async_eval(` / `transforms::eval_pending_loads(`
   - `eval_pending_loads(`
   - `Array::eval(` / `mlx_rs::Array::eval(`
   - `mlx_synchronize(` (or `use mlx_sys::mlx_synchronize`)
   - `use mlx_rs::transforms::{eval, async_eval, eval_pending_loads, *, self as ...}` and
     `use mlx_rs::transforms as ...` imports
   - zero-arg tensor `.eval()` (argument-bearing non-tensor `.eval(arg)` calls such as
     `schedule.eval(step)` are allowed)
2. `candle-direct-sync`: direct Candle synchronization calls under
   `crates/media/candle-gen/candle-gen-*` and `crates/llm/candle-llm`:
   - any `::synchronize(` whose path does not end with `ExecPolicy` / `CandleExecPolicy` /
     `MlxExecPolicy` (blocking `Device::synchronize(`, aliased `Dev::synchronize(`,
     `<Device>::synchronize(`, etc.)
   - `.synchronize()` on any receiver other than an explicit `CandleExecPolicy::...(...)` /
     `MlxExecPolicy::...(...)` constructor call (and `ExecPolicy::synchronize(...)` UFCS calls)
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

MLX_OWNER = "crates/layers/mlx-layers/src/exec_policy.rs"
CANDLE_OWNER = "crates/layers/candle-layers/src/exec_policy.rs"
CANONICAL_OWNERS = frozenset({MLX_OWNER, CANDLE_OWNER})

MLX_SCAN_GLOBS = (
    "crates/media/mlx-gen/mlx-gen-*",
    "crates/media/mlx-gen/src/qwen3_vl",
    "crates/llm/mlx-llm",
)
CANDLE_SCAN_GLOBS = (
    "crates/media/candle-gen/candle-gen-*",
    "crates/media/candle-gen/candle-gen/src/qwen3_vl",
    "crates/llm/candle-llm",
)
EXCLUDED_DIR_PARTS = IGNORED_DIR_PARTS | {"_vendor"}

# Out-of-line module / include! extraction for resolving `#[cfg(test)] mod foo;` files.
MOD_DECL_RE = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?\bmod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*;"
)
PATH_ATTR_RE = re.compile(r'#\s*\[\s*path\s*=\s*"([^"]+)"\s*\]')
INCLUDE_MACRO_RE = re.compile(r'\binclude!\s*\(\s*"([^"]+)"\s*\)')

# Direct MLX eval / async_eval / eval_pending_loads / mlx_synchronize bans.
MLX_DIRECT_BANS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "transforms::eval(",
        re.compile(r"(?<![A-Za-z0-9_])(?:mlx_rs::)?transforms::eval\s*\("),
    ),
    (
        "transforms::async_eval(",
        re.compile(r"(?<![A-Za-z0-9_])(?:mlx_rs::)?transforms::async_eval\s*\("),
    ),
    (
        "eval_pending_loads(",
        re.compile(r"(?<![A-Za-z0-9_.])(?:(?:mlx_rs::)?transforms::)?eval_pending_loads\s*\("),
    ),
    (
        "Array::eval(",
        re.compile(r"(?<![A-Za-z0-9_])(?:mlx_rs::)?Array::eval\s*\("),
    ),
    (
        "mlx_synchronize(",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:mlx_sys::)?mlx_synchronize\s*\("
            r"|\buse\s+mlx_sys::(?:mlx_synchronize\b|\{[^;]*\bmlx_synchronize\b)"
        ),
    ),
    (
        "use mlx_rs::transforms::{eval|async_eval|eval_pending_loads}",
        re.compile(
            r"\buse\s+(?:mlx_rs::)?transforms\s+as\b"
            r"|\buse\s+mlx_rs::\{[^;]*\btransforms\s+as\b"
            r"|\buse\s+(?:mlx_rs::)?transforms::"
            r"(?:(?:eval|async_eval|eval_pending_loads)\b|\*"
            r"|\{[^;]*(?:\b(?:eval|async_eval|eval_pending_loads)\b|\bself\s+as\b|(?<=[{,\s])\*))"
            r"|\buse\s+mlx_rs::\{[^;]*\btransforms::"
            r"(?:(?:eval|async_eval|eval_pending_loads)\b|\*"
            r"|\{[^;]*(?:\b(?:eval|async_eval|eval_pending_loads)\b|\bself\s+as\b|(?<=[{,\s])\*))"
        ),
    ),
    (
        ".eval()",
        re.compile(r"\.\s*eval\s*\(\s*\)"),
    ),
)

# Direct Candle synchronization bans.
CANDLE_DEVICE_SYNC_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)\s*)?::\s*synchronize\s*\("
)
ALLOWED_SYNC_PATH_NAMES = frozenset({"ExecPolicy", "CandleExecPolicy", "MlxExecPolicy"})
CANDLE_METHOD_SYNC_RE = re.compile(r"\.\s*synchronize\s*\(\s*\)")
EXEC_POLICY_CTOR_PREFIX = re.compile(
    r"(?:^|[^A-Za-z0-9_])(?:[A-Za-z0-9_]+::)*(?:CandleExecPolicy|MlxExecPolicy)::[A-Za-z_][A-Za-z0-9_]*\s*$"
)


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _is_exec_policy_receiver(mask: str, dot_pos: int) -> bool:
    """Return True iff `.synchronize()` is invoked directly on an `*ExecPolicy::...(...)` call."""
    pos = dot_pos - 1
    while pos >= 0 and mask[pos].isspace():
        pos -= 1
    if pos < 0 or mask[pos] != ")":
        return False
    depth = 0
    while pos >= 0:
        c = mask[pos]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return bool(EXEC_POLICY_CTOR_PREFIX.search(mask[:pos]))
        pos -= 1
    return False


def _is_test_filename(path: Path) -> bool:
    return path.stem == "tests" or path.stem.endswith("_tests")


def _resolve_child_files(parent: Path, raw_slice: str, code_slice: str) -> set[Path]:
    """Resolve out-of-line `mod foo;`, `#[path = "..."] mod foo;`, and `include!("...")` targets."""
    resolved: set[Path] = set()
    mod_dir = parent.parent if parent.name in ("lib.rs", "main.rs", "mod.rs") else parent.parent / parent.stem

    for m in INCLUDE_MACRO_RE.finditer(raw_slice):
        # Confirm the `include!` itself is not inside a comment/string by checking `code_slice`.
        if code_slice[m.start() : m.start() + 8].startswith("include!"):
            candidate = (parent.parent / m.group(1)).resolve()
            if candidate.is_file():
                resolved.add(candidate)

    for m in MOD_DECL_RE.finditer(code_slice):
        mod_name = m.group(1)
        # Check for a `#[path = "..."]` attribute attached to this `mod` item.
        prefix_start = max(0, m.start() - 256)
        prefix_raw = raw_slice[prefix_start : m.start()]
        prefix_code = code_slice[prefix_start : m.start()]
        # Restrict lookback to the contiguous attribute/whitespace run immediately before `mod`.
        last_sep = max(prefix_code.rfind(";"), prefix_code.rfind("{"), prefix_code.rfind("}"))
        if last_sep >= 0:
            prefix_raw = prefix_raw[last_sep + 1 :]
        path_matches = list(PATH_ATTR_RE.finditer(prefix_raw))
        if path_matches:
            rel_path = path_matches[-1].group(1)
            for base in (parent.parent, mod_dir):
                candidate = (base / rel_path).resolve()
                if candidate.is_file():
                    resolved.add(candidate)
                    break
            continue

        for candidate in (mod_dir / f"{mod_name}.rs", mod_dir / mod_name / "mod.rs"):
            if candidate.is_file():
                resolved.add(candidate.resolve())
                break

    return resolved


def _mask_cfg_test_from_code(code: str) -> str:
    """Mask `#[cfg(test)]` / `#[cfg(all(..., test, ...))]` items from comment/string-stripped code."""
    spans = cfg_test_spans(code)
    if not spans:
        return code
    chars = list(code)
    for start, end in spans:
        for idx in range(start, min(end, len(chars))):
            if chars[idx] != "\n":
                chars[idx] = " "
    return "".join(chars)


def _collect_crate_rust_files(crate_dir: Path, root: Path, fast_tokens: tuple[str, ...]) -> list[tuple[Path, str]]:
    """Return `(path, production_mask)` for candidate production `.rs` files in `crate_dir`."""
    all_files: list[Path] = []
    for path in sorted(crate_dir.rglob("*.rs")):
        rel_parts = path.relative_to(root).parts
        if any(part in EXCLUDED_DIR_PARTS for part in rel_parts):
            continue
        all_files.append(path)

    if not all_files:
        return []

    raw_by_resolved: dict[Path, str] = {}
    code_by_resolved: dict[Path, str] = {}
    mask_by_resolved: dict[Path, str] = {}
    test_only_roots: set[Path] = set()
    test_declared_children: set[Path] = set()

    def get_code(res: Path) -> str:
        code = code_by_resolved.get(res)
        if code is None:
            code = strip_comments_and_strings(raw_by_resolved[res])
            code_by_resolved[res] = code
        return code

    def get_mask(res: Path) -> str:
        mask = mask_by_resolved.get(res)
        if mask is None:
            raw = raw_by_resolved[res]
            code = get_code(res)
            mask = _mask_cfg_test_from_code(code) if ("cfg" in raw and "test" in raw) else code
            mask_by_resolved[res] = mask
        return mask

    for path in all_files:
        res = path.resolve()
        text = path.read_text(encoding="utf-8")
        raw_by_resolved[res] = text
        if _is_test_filename(path):
            test_only_roots.add(res)
            continue
        # Only parse `#[cfg(test)]` child module declarations when the file can possibly have one.
        if "cfg" in text and "test" in text and ("mod " in text or "include!" in text):
            code = get_code(res)
            for start, end in cfg_test_spans(code):
                lookback_start = max(0, start - 256)
                pre_code = code[lookback_start:start]
                last_sep = max(pre_code.rfind(";"), pre_code.rfind("{"), pre_code.rfind("}"))
                span_start = lookback_start + last_sep + 1 if last_sep >= 0 else lookback_start
                test_declared_children |= _resolve_child_files(
                    path, text[span_start:end], code[span_start:end]
                )

    # Transitively mark modules declared inside test-only files as test-only.
    test_only: set[Path] = set(test_only_roots) | test_declared_children
    queue = list(test_only)
    while queue:
        cur = queue.pop()
        raw = raw_by_resolved.get(cur)
        if raw is None or ("mod " not in raw and "include!" not in raw):
            continue
        code = get_code(cur)
        for child in _resolve_child_files(cur, raw, code):
            if child not in test_only:
                test_only.add(child)
                queue.append(child)

    # A file referenced from unmasked production code in any non-test file is never excluded.
    prod_referenced: set[Path] = set()
    if test_only - test_only_roots:
        for path in all_files:
            res = path.resolve()
            if res in test_only:
                continue
            raw = raw_by_resolved[res]
            if "mod " not in raw and "include!" not in raw:
                continue
            prod_referenced |= _resolve_child_files(path, raw, get_mask(res))

    excluded = (test_only - prod_referenced) | test_only_roots
    results: list[tuple[Path, str]] = []
    for path in all_files:
        res = path.resolve()
        if res in excluded:
            continue
        raw = raw_by_resolved[res]
        if not any(tok in raw for tok in fast_tokens):
            continue
        results.append((path, get_mask(res)))
    return results


def _iter_target_crates(root: Path, globs: tuple[str, ...]) -> list[Path]:
    crates: list[Path] = []
    seen: set[Path] = set()
    for pattern in globs:
        for base in sorted(root.glob(pattern)):
            if not base.is_dir():
                continue
            res = base.resolve()
            if res not in seen:
                seen.add(res)
                crates.append(base)
    return crates


def check(root: Path = ROOT) -> list[str]:
    """Scan `root` for direct MLX eval/sync and Candle synchronize calls outside `ExecPolicy`."""
    violations: list[str] = []

    # 1. MLX family crates + mlx-llm.
    for crate_dir in _iter_target_crates(root, MLX_SCAN_GLOBS):
        for path, mask in _collect_crate_rust_files(
            crate_dir, root, fast_tokens=("eval", "mlx_synchronize", "transforms")
        ):
            rel = path.relative_to(root).as_posix()
            if rel in CANONICAL_OWNERS:
                continue
            for label, pattern in MLX_DIRECT_BANS:
                for m in pattern.finditer(mask):
                    line = _line_number(mask, m.start())
                    violations.append(
                        f"{rel}:{line}: [mlx-direct-eval] forbidden `{label}` outside "
                        f"`{MLX_OWNER}` - route MLX eval/sync through `MlxExecPolicy` / "
                        "`mlx_gen::exec_policy`"
                    )

    # 2. Candle family crates + candle-llm.
    for crate_dir in _iter_target_crates(root, CANDLE_SCAN_GLOBS):
        for path, mask in _collect_crate_rust_files(
            crate_dir, root, fast_tokens=("synchronize",)
        ):
            rel = path.relative_to(root).as_posix()
            if rel in CANONICAL_OWNERS:
                continue
            for m in CANDLE_DEVICE_SYNC_RE.finditer(mask):
                path_name = m.group(1)
                if path_name in ALLOWED_SYNC_PATH_NAMES:
                    continue
                token = f"{path_name}::synchronize(" if path_name else "::synchronize("
                line = _line_number(mask, m.start())
                violations.append(
                    f"{rel}:{line}: [candle-direct-sync] forbidden `{token}` "
                    f"outside `{CANDLE_OWNER}` - route Candle synchronization through "
                    "`CandleExecPolicy` / `ExecPolicy::synchronize`"
                )
            for m in CANDLE_METHOD_SYNC_RE.finditer(mask):
                if _is_exec_policy_receiver(mask, m.start()):
                    continue
                line = _line_number(mask, m.start())
                violations.append(
                    f"{rel}:{line}: [candle-direct-sync] forbidden `.synchronize()` outside "
                    f"`{CANDLE_OWNER}` - route Candle synchronization through "
                    "`CandleExecPolicy` / `ExecPolicy::synchronize`"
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
            "ExecPolicy guard OK "
            f"(owners: {MLX_OWNER}, {CANDLE_OWNER})"
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
