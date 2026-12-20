#!/usr/bin/env python3
"""SW-6062: load the operator's PRIVATE RefMod identity-asset location on this runner, masked.

    refmod_asset_config.py <config file> [--require]

The identity stills are personal images and both repositories are public, so their location is
never a workflow input, a repository variable or a logged value. Each runner that may take the
lane carries its own JSON config file, `{"asset_root": "...", "selection": "..."}` (`selection`
defaults to `<asset_root>/selection.json`; a leading `~` expands to this runner's home). This script
reads it, emits `::add-mask::` for both values BEFORE exporting them through `$GITHUB_ENV` as
`MINIMAX_H3_REFMOD_ASSETS` / `MINIMAX_H3_REFMOD_SELECTION`, and prints only whether a config was
found on which runner. Without a config the lane uses synthetic plates (exit 0), unless
`--require` is given (exit 1 with an actionable message). Nothing here reads the images.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def expand(value: str) -> str:
    return str(Path.home() / value[2:]) if value.startswith("~/") else value  # dev-host: allow-path the operator's private config may name paths in this runner's home


def load(config: Path) -> tuple[str, str]:
    data = json.loads(config.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("asset_root"), str) or not data["asset_root"]:
        raise ValueError("the asset config must be a JSON object with a non-empty asset_root")
    root = expand(data["asset_root"])
    selection = expand(data.get("selection") or str(Path(root) / "selection.json"))
    if not Path(root).is_dir():
        raise ValueError("the configured asset_root is not a directory on this runner")
    if not Path(selection).is_file():
        raise ValueError("the configured selection manifest is not a file on this runner")
    return root, selection


def main(argv: list[str]) -> int:
    if not argv or len(argv) > 2 or (len(argv) == 2 and argv[1] != "--require"):
        print(__doc__, file=sys.stderr)
        return 2
    config, require = Path(expand(argv[0])), len(argv) == 2
    runner = os.environ.get("RUNNER_NAME", "this runner")
    if not config.is_file():
        if require:
            print(f"::error::no private RefMod asset config on {runner}: place the operator's copy of the "
                  "selected images on this runner and write the config file the workflow names "
                  "(MLX: read in place; CUDA: a private transfer). Nothing is downloaded.", flush=True)
            return 1
        print(f"no private RefMod asset config on {runner}: the tests use synthetic plates", flush=True)
        return 0
    try:
        root, selection = load(config)
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(f"::error::private RefMod asset config on {runner} is unusable: {error}", flush=True)
        return 1
    for value in (root, selection):
        print(f"::add-mask::{value}", flush=True)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as out:
        out.write(f"MINIMAX_H3_REFMOD_ASSETS={root}\nMINIMAX_H3_REFMOD_SELECTION={selection}\n")
    print(f"private RefMod asset config loaded on {runner} (location masked)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
