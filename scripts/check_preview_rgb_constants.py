#!/usr/bin/env python3
"""Check that both native preview projectors use the same fitted RGB coefficients."""

import ast
import math
import re
import sys
from pathlib import Path

# SANA has two distinct VAE fits; the remaining families have one each.
FITS = {
    "flux": (("RGB", 16),),
    "flux2": (("RGB", 32),),
    "sana": (("BASE_RGB", 32), ("SPRINT_RGB", 32)),
    "sd3": (("RGB", 16),),
    "sdxl": (("RGB", 4),),
    "z-image": (("RGB", 16),),
    "qwen-image": (("RGB", 16),),
}


def coefficients(source: str, name: str, rows: int | None):
    matches = re.findall(rf"\bconst\s+{name}\s*:[^=]+?=\s*(\[.*?\]);", source, re.S)
    if len(matches) != 1:
        raise ValueError(f"expected one literal {name} declaration, found {len(matches)}")
    value = ast.literal_eval(matches[0])

    def rgb(row):
        return isinstance(row, list) and len(row) == 3 and all(
            type(item) in (float, int) and math.isfinite(item) for item in row
        )

    if rows is None:
        valid = rgb(value)
    else:
        valid = isinstance(value, list) and len(value) == rows and all(rgb(row) for row in value)
    if not valid:
        raise ValueError(f"{name} has an unexpected shape or non-finite value")
    return value


def check(root: Path) -> list[str]:
    violations = []
    for family, fits in FITS.items():
        paths = [root / f"crates/media/{lane}-gen/{lane}-gen-{family}/src/preview.rs" for lane in ("mlx", "candle")]
        try:
            sources = [path.read_text(encoding="utf-8") for path in paths]
            for prefix, channels in fits:
                for suffix, rows in (("FACTORS", channels), ("BIAS", None)):
                    name = f"{prefix}_{suffix}"
                    mlx, candle = [coefficients(source, name, rows) for source in sources]
                    if mlx != candle:
                        violations.append(f"{family}: {name} differs between MLX and Candle")
        except (OSError, ValueError, SyntaxError) as error:
            violations.append(f"{family}: {error}")
    return violations


if __name__ == "__main__":
    errors = check(Path(__file__).resolve().parents[1])
    for error in errors:
        print(error, file=sys.stderr)
    sys.exit(bool(errors))
