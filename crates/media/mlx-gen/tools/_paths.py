"""Shared path helpers for the dev-only golden-dump scripts.

Keeps the scripts portable across machines/users: output fixtures are derived from the repo
root (this file's location), never a hardcoded home-directory path, and the model snapshot
honors the standard Hugging Face cache (``HF_HUB_CACHE`` / ``HF_HOME``, else the Hugging Face
library default).

Machine-specific inputs (reference checkouts, reference venvs, model folders) come from env vars
read through ``require_env`` / ``model_dir`` and never have a default. Scratch space comes from
``scratch_dir`` (honors ``TMPDIR``). Nothing here reads or writes SceneWorks app data.

The scripts are run directly (``python tools/dump_*.py``), so ``tools/`` is on ``sys.path`` and
``from _paths import fixture`` resolves.
"""

from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

# tools/_paths.py -> the repo root is one directory up.
REPO_ROOT = Path(__file__).resolve().parents[1]


def fixture(rel: str) -> str:
    """Absolute path to a repo-relative output/fixture file.

    e.g. ``fixture("mlx-gen-z-image/tests/fixtures/z_latents.safetensors")``.
    """
    return str(REPO_ROOT / rel)


def hf_hub_cache() -> Path:
    """The Hugging Face hub cache dir, honoring ``HF_HUB_CACHE`` / ``HF_HOME``.

    Falls back to the Hugging Face library default location.
    """
    if cache := os.environ.get("HF_HUB_CACHE"):
        return Path(cache)
    if home := os.environ.get("HF_HOME"):
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"  # dev-host: allow-path Hugging Face library default when HF_HUB_CACHE/HF_HOME are unset


def mflux_asset(name: str) -> str:
    """Absolute path to a bundled ``mflux`` asset (e.g. ``flux2_klein_edit.jpg``).

    Resolved from the installed ``mflux`` package via ``importlib.resources`` so it is portable
    across machines — never a hardcoded home-directory path. Override the assets directory with
    ``MFLUX_ASSETS_DIR`` (e.g. a source checkout). Raises ``FileNotFoundError`` with an actionable
    message if the asset can't be located, rather than silently pointing at a missing absolute path.
    """
    if override := os.environ.get("MFLUX_ASSETS_DIR"):
        path = Path(override) / name
    else:
        try:
            from importlib.resources import files

            path = Path(str(files("mflux") / "assets" / name))
        except (ModuleNotFoundError, AttributeError) as exc:
            raise FileNotFoundError(
                f"mflux asset {name!r}: the 'mflux' package is not importable ({exc}). "
                "Run from the reference venv, or set MFLUX_ASSETS_DIR to the mflux assets dir."
            ) from exc
    if not path.is_file():
        raise FileNotFoundError(
            f"mflux asset {name!r} not found at {path}. "
            "Set MFLUX_ASSETS_DIR to the directory that holds it."
        )
    return str(path)


def require_env(name: str, hint: str) -> str:
    """Value of the required env var ``name``, or a hard error with an actionable ``hint``.

    For machine-specific inputs that have no portable default (e.g. a reference-repo checkout path).
    Avoids baking a per-user default into the script.
    """
    if value := os.environ.get(name):
        return value
    raise SystemExit(f"{name} is required: {hint}")


def user_path(value: str | os.PathLike) -> Path:
    """``Path(value)`` with a leading ``~`` expanded (for paths a caller typed or exported)."""
    return Path(value).expanduser()  # dev-host: allow-path expands the caller-supplied path, no fixed location


def model_dir(name: str, purpose: str) -> Path:
    """Model/checkpoint folder from the required env var ``name`` (never a default).

    Replaces lookups under SceneWorks app data: the caller points the env var at a folder on the
    model share or any other location. ``purpose`` says what the folder must contain.
    """
    return user_path(require_env(name, purpose))


def scratch_dir(prefix: str) -> Path:
    """A fresh scratch folder (honors ``TMPDIR``). Pass an explicit CLI arg to keep outputs."""
    return Path(tempfile.mkdtemp(prefix=f"{prefix}-"))


def uv_cache_dir() -> Path:
    """uv's cache dir: ``UV_CACHE_DIR`` if set, else uv's own default."""
    if cache := os.environ.get("UV_CACHE_DIR"):
        return Path(cache)
    return Path.home() / ".cache" / "uv"  # dev-host: allow-path uv's standard cache default when UV_CACHE_DIR is unset


def find_mlx_video_src() -> str:
    """Directory that contains the ``mlx_video/`` package.

    ``MLX_VIDEO_SRC`` wins; otherwise the first ``mlx_video`` found in uv's archive cache
    (``uv_cache_dir()/archive-v0/*/mlx_video``).
    """
    if env := os.environ.get("MLX_VIDEO_SRC"):
        return str(user_path(env))
    for cand in sorted(glob.glob(str(uv_cache_dir() / "archive-v0" / "*" / "mlx_video"))):
        return str(Path(cand).parent)
    raise SystemExit("Set MLX_VIDEO_SRC to the dir containing `mlx_video/`.")


def uv_archive(archive_hash: str) -> str:
    """Path of a uv archive entry (e.g. the pinned ``mlx_vlm`` / ``mlx_lm`` sources) by hash."""
    return str(uv_cache_dir() / "archive-v0" / archive_hash)


def hf_snapshot(repo_id: str, *, revision: str | None = None) -> Path:
    """Snapshot folder of ``repo_id`` (``org/name``) in the Hugging Face hub cache.

    With no ``revision`` the lexicographically last snapshot wins (deterministic). Raises
    ``FileNotFoundError`` naming the cache searched when the repo is not cached.
    """
    base = hf_hub_cache() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if revision:
        snap = base / revision
        if not snap.is_dir():
            raise FileNotFoundError(f"{repo_id}@{revision} not in {base} (set HF_HUB_CACHE)")
        return snap
    snaps = sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []
    if not snaps:
        raise FileNotFoundError(f"no snapshot of {repo_id} under {base} (set HF_HUB_CACHE)")
    return snaps[-1]
