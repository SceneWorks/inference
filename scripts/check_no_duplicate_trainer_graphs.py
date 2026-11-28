#!/usr/bin/env python3
"""SW-6989 / WGT-4 / DEC-6 structural guard: no duplicate trainer graph files.

Every family trainer must train directly through its shared inference transformer under
`OpMode::Composable` rather than maintaining a second hand-duplicated `dit_train.rs` or
`train_dit.rs` copy under `crates/media/**` or `crates/llm/**`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_SUBTREES = ("crates/media", "crates/llm")
IGNORED_DIR_PARTS = frozenset({"vendor", "_vendor", "target", ".git"})
FORBIDDEN_FILENAMES = frozenset({"dit_train.rs", "train_dit.rs"})
FORBIDDEN_DIR_NAMES = frozenset({"dit_train", "train_dit"})


def check(root: Path = ROOT) -> list[str]:
    """Return violations for any forbidden duplicate trainer graph file or directory module."""
    violations: list[str] = []
    for sub in SCAN_SUBTREES:
        base = root / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.rs")):
            rel_parts = path.relative_to(root).parts
            if any(part in IGNORED_DIR_PARTS for part in rel_parts):
                continue
            bad_dir = next((part for part in rel_parts[:-1] if part in FORBIDDEN_DIR_NAMES), None)
            if path.name in FORBIDDEN_FILENAMES or bad_dir is not None:
                rel = path.relative_to(root).as_posix()
                offender = bad_dir if bad_dir is not None else path.name
                violations.append(
                    f"{rel}: [duplicate-trainer-graph] forbidden duplicate trainer graph module "
                    f"`{offender}` - train through the shared inference transformer under "
                    "`OpMode::Composable` (SW-6989 / WGT-4)"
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
        print("Duplicate trainer graph guard OK (0 forbidden dit_train.rs / train_dit.rs files)")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
