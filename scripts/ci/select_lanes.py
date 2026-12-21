#!/usr/bin/env python3
"""Select CI lanes from changed paths, including downstream dependencies."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import PurePosixPath
from typing import Iterable


LANES = (
    "workspace",
    "contracts",
    "candle_cpu",
    "macos_metal",
    "ios_build",
    "ios_simulator",
    "windows_cuda",
    "docs",
    "release",
    "real_weights",
)


# A manual-only profile, not a path-selected lane: it is never part of LANES, so `--all`, path
# selection and `--only` can never turn it on. Only `--moss-cuda-unit` selects it (and nothing else).
MANUAL_PROFILE = "moss_cuda_unit"


def _under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(f"{prefix}/")


def _is_sa3_reference_fixture(path: str) -> bool:
    """Whether *path* is inside one of the committed SA3 reference-artifact roots."""
    parts = PurePosixPath(path).parts
    if len(parts) < 4 or ".." in parts or parts[:2] != ("docs", "migration"):
        return False
    fixture_root = parts[2]
    return fixture_root == "sa3-reference" or (
        fixture_root.startswith("sa3-") and fixture_root.endswith("-reference")
    )


# The workspace crates `runtime-ios` compiles for an iOS target (`cargo tree -p runtime-ios --target
# aarch64-apple-ios`), plus the bundle itself. A change under any of them can change what the iOS
# cross-build compiles or the metallib it emits, so it selects the `ios_build` lane. The mlx-rs pin
# (Cargo.toml / Cargo.lock), `.cargo/`, scripts/ci and the workflows already select every lane.
# test_select_lanes asserts the live `cargo tree -p runtime-ios` graph, and the device harness's
# (`ios-host/smoke`, every feature), are subsets of this set, so a new iOS dependency cannot be left
# out silently (over-selecting is harmless).
IOS_BOUND_PATHS = (
    "crates/bundles/runtime-ios",
    "crates/bundles/runtime-catalog",
    "crates/contracts/core-llm",
    "crates/contracts/gen-core",
    "crates/contracts/gen-core-checkpoint",
    "crates/contracts/gen-core-family",
    "crates/contracts/gen-core-iris",
    "crates/contracts/gen-core-memory-wan",
    "crates/contracts/gen-core-nag-policy",
    "crates/contracts/gen-core-pag-policy",
    "crates/contracts/gen-core-tokenizer",
    "crates/contracts/gen-core-train",
    "crates/layers/mlx-layers",
    "crates/llm/mlx-llm",
    "crates/media/mlx-gen/mlx-gen-anima",
    "crates/media/mlx-gen/mlx-gen-ios-catalog",
    "crates/media/mlx-gen/mlx-gen-iris",
    "crates/media/mlx-gen/mlx-gen-pid",
    "crates/media/mlx-gen/mlx-gen-qwen-image",
    "crates/media/mlx-gen/mlx-gen-sana",
    "crates/media/mlx-gen/mlx-gen-sdxl",
    "crates/media/mlx-gen/mlx-gen-wan",
    "crates/media/mlx-gen/mlx-gen-z-image",
)


def _is_ios_bound(path: str) -> bool:
    if any(_under(path, prefix) for prefix in IOS_BOUND_PATHS):
        return True
    # `crates/media/mlx-gen` is the mlx-gen crate itself AND the parent of every provider crate;
    # only its own files (not a sibling provider's) are on the iOS graph.
    if _under(path, "crates/media/mlx-gen"):
        rest = PurePosixPath(path).parts[3:]
        return not (len(rest) > 1 and rest[0].startswith("mlx-gen-"))
    return False


# The device and simulator builds compile the same crates for the same architecture and OS; only
# `target_abi = "sim"` code, the SDK MLX is built with and the linked platform differ. Platform-neutral
# Rust has none of those, so the device build alone proves it compiles. `ios_simulator` is therefore
# off for a change confined to these paths, and a pull request then skips the simulator build (every
# other event still runs it). test_select_lanes asserts they hold no simulator-specific code.
SIMULATOR_NEUTRAL_PATHS = (
    "crates/bundles/runtime-catalog",
    "crates/contracts",
)

# The scripts that can affect the simulator build; every other script is tooling it never runs.
SIMULATOR_SCRIPTS = (
    "scripts/ci/assert_metallib_triple.sh",
    "scripts/ci/select_lanes.py",
    "scripts/ios",
)


def _is_simulator_neutral(path: str) -> bool:
    if _under(path, "scripts"):
        return not any(_under(path, script) for script in SIMULATOR_SCRIPTS)
    return any(_under(path, prefix) for prefix in SIMULATOR_NEUTRAL_PATHS)


def _all(lanes: dict[str, bool], *, ios_simulator: bool = True) -> None:
    for lane in lanes:
        if lane != "ios_simulator" or ios_simulator:
            lanes[lane] = True


def only_lanes(names: Iterable[str]) -> dict[str, bool]:
    """Exactly the named lanes: an operator's manual dispatch scoped to them.

    Unlike path selection this does not add ``workspace`` unless it is named, so a dispatch runs
    what was asked for and nothing else (in particular, no macOS lane unless one is named).
    """
    selected = set(names)
    unknown = selected - set(LANES)
    if not selected or unknown:
        raise ValueError(f"unknown or empty lane selection: {sorted(unknown)}")
    return {lane: lane in selected for lane in LANES}


def select_lanes(paths: Iterable[str], force_all: bool = False) -> dict[str, bool]:
    """Return the minimal safe lane set for the supplied repository paths."""
    lanes = {lane: False for lane in LANES}
    lanes["workspace"] = True  # Cheap and foundational; never skip graph validation.

    if force_all:
        _all(lanes)
        return lanes

    normalized = sorted(
        {
            PurePosixPath(path.strip().replace("\\", "/")).as_posix().removeprefix("./")
            for path in paths
            if path.strip()
        }
    )
    if not normalized:
        _all(lanes)
        return lanes

    for path in normalized:
        if _is_ios_bound(path):
            lanes["ios_build"] = True
            if not _is_simulator_neutral(path):
                lanes["ios_simulator"] = True

        # `ios-host/` is the explicit root-workspace device-harness package
        # plus the Xcode host app. `ios_build` cross-builds and iOS-Clippies the harness; its
        # weights-free unit tests and host Clippy ride `macos_metal`. No shipped crate depends on
        # it, so no other lane can observe a change here.
        if _under(path, "ios-host"):
            lanes.update(ios_build=True, ios_simulator=True, macos_metal=True)
            continue

        # SA3's non-ignored parity/oracle targets read committed safetensors/JSON artifacts from
        # these migration subdirectories. A fixture-only edit is executable Rust test input, not a
        # prose-only change, and must exercise every platform that builds the Candle audio family.
        if _is_sa3_reference_fixture(path):
            lanes.update(
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                docs=True,
            )
            continue

        if path.startswith("docs/") or path in {
            ".github/CODEOWNERS",
            ".gitignore",
            "AGENTS.md",
            "CLAUDE.md",
            "CONTRIBUTING.md",
            "README.md",
            "SECURITY.md",
        }:
            lanes["docs"] = True
            continue

        if path in {"LICENSE", "advisory-ignores.toml", "deny.toml"}:
            lanes["release"] = True
            continue

        if _under(path, "release") or _under(path, "scripts/release"):
            lanes["release"] = True
            lanes["docs"] = True
            continue

        if _under(path, "scripts/ci") or _under(path, ".github/workflows"):
            _all(lanes, ios_simulator=not _is_simulator_neutral(path))
            continue

        if path in {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml"} or _under(
            path, ".cargo"
        ):
            _all(lanes)
            continue

        if _under(path, "crates/contracts/core-llm"):
            lanes.update(
                contracts=True,
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
            )
            continue

        # gen-core's sibling contract crates (sc-27316: the Iris TCP transport, the H3 host
        # telemetry, and the family/feature crates split out of gen-core) are consumed by the same
        # backends, so they select the same lanes.
        if any(
            _under(path, f"crates/contracts/{crate}")
            for crate in (
                "gen-backend",
                "gen-core",
                "gen-core-testkit",
                "gen-core-checkpoint",
                "gen-core-dist",
                "gen-core-family",
                "gen-core-flux3",
                "gen-core-h3",
                "gen-core-image",
                "gen-core-iris",
                "gen-core-kandinsky-imagesr",
                "gen-core-ltx",
                "gen-core-memory-wan",
                "gen-core-moss-image",
                "gen-core-nag-policy",
                "gen-core-pag-policy",
                "gen-core-telemetry",
                "gen-core-tokenizer",
                "gen-core-train",
            )
        ):
            lanes.update(
                contracts=True,
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
            )
            continue

        if _under(path, "crates/bundles/runtime-catalog"):
            lanes.update(
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
                release=True,
            )
            continue

        # runtime-ios is MLX like runtime-macos: its host build/tests run on the macOS Metal lane,
        # and its iOS cross-compile on `ios_build` (selected above).
        if _under(path, "crates/bundles/runtime-macos") or _under(
            path, "crates/bundles/runtime-ios"
        ):
            lanes.update(macos_metal=True, real_weights=True, release=True)
            continue

        if _under(path, "crates/bundles/runtime-cpu"):
            lanes.update(candle_cpu=True, real_weights=True, release=True)
            continue

        if _under(path, "crates/bundles/runtime-cuda"):
            lanes.update(windows_cuda=True, real_weights=True, release=True)
            continue

        if _under(path, "crates/media/gen-model-flux3") or _under(
            path, "crates/media/gen-model-supra2"
        ):
            lanes.update(
                contracts=True,
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
            )
            continue

        # The shared low-precision kernels (sc-24135) and Candle layer primitives (SW-6955) are
        # consumed by both Candle engines, so a change there exercises every lane either engine
        # builds on.
        if (
            _under(path, "crates/llm/candle-llm")
            or _under(path, "crates/media/candle-gen")
            or _under(path, "crates/kernels")
            or _under(path, "crates/layers/candle-layers")
        ):
            lanes.update(
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
            )
            continue

        # The Candle audio family (sc-12835) is candle-classified: it builds and runs on the
        # CPU, macOS (candle audio rides every bundle incl. mlx), and CUDA lanes.
        if _under(path, "crates/audio"):
            lanes.update(
                candle_cpu=True,
                macos_metal=True,
                windows_cuda=True,
                real_weights=True,
            )
            continue

        if (
            _under(path, "crates/llm/mlx-llm")
            or _under(path, "crates/media/mlx-gen")
            or _under(path, "crates/layers/mlx-layers")
        ):
            lanes.update(macos_metal=True, real_weights=True)
            continue

        if _under(path, "scripts"):
            _all(lanes, ios_simulator=not _is_simulator_neutral(path))
            continue

        # New top-level code/build paths must fail safe until explicitly classified.
        _all(lanes, ios_simulator=not _is_simulator_neutral(path))

    if any(path.endswith("Cargo.toml") for path in normalized):
        lanes["release"] = True
    return lanes


def changed_paths(base: str, head: str) -> list[str]:
    if not base or set(base) == {"0"}:
        return []
    result = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=ACDMRTUXB", base, head],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return result.stdout.splitlines()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--paths", nargs="*", help="changed paths supplied directly")
    source.add_argument("--all", action="store_true", help="select every lane")
    source.add_argument(
        "--only",
        nargs="+",
        choices=LANES,
        metavar="LANE",
        help="select exactly these lanes (a manual dispatch scoped to them)",
    )
    source.add_argument(
        "--moss-cuda-unit",
        action="store_true",
        help="select only the manual MOSS CUDA unit profile; every path-selected lane is off",
    )
    parser.add_argument("--base", help="base Git revision")
    parser.add_argument("--head", default="HEAD", help="head Git revision")
    parser.add_argument("--github-output", help="append key=value outputs to this file")
    args = parser.parse_args()

    paths = args.paths
    if paths is None and not args.all and not args.only and not args.moss_cuda_unit:
        if not args.base:
            parser.error("provide --paths, --base, --all or --only")
        paths = changed_paths(args.base, args.head)

    if args.moss_cuda_unit:
        lanes = {lane: False for lane in LANES}
    elif args.only:
        lanes = only_lanes(args.only)
    else:
        lanes = select_lanes(paths or [], force_all=args.all)
    print(json.dumps(lanes, sort_keys=True))
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as output:
            for lane, selected in lanes.items():
                output.write(f"{lane}={'true' if selected else 'false'}\n")
            output.write(f"{MANUAL_PROFILE}={'true' if args.moss_cuda_unit else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
