"""Where the files of a model lie, and a copy of them on the runner's own disk for one run.

The hub folder of a runner can be a network share, as `/Volumes/Models` of the Macs is. A model that
reads from its files while it decodes, as Qwen4 reads its n-gram table, is then measured with the
network. `storage` says where the files are, so that a figure can name it, and `local_copy` puts them on
the disk of a folder as long as a run needs them.
"""

from __future__ import annotations

import os
import plistlib
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from scripts.ci.qwen38_full_tiers import RESERVE_GB, free_gb

CHUNK_BYTES = 64 << 20
DF_LINE = re.compile(r"(.+?)\s+\d+\s+\d+\s+-?\d+\s+\d+%\s+(/.*)")


class CopyError(OSError):
    """The local copy was not made."""


def storage(snapshot: Path) -> dict[str, str]:
    """What kind of storage the weights of `snapshot` are on, and where it is mounted. A hub snapshot
    links to its files, so this is about what the first of them links to. It never fails: a figure
    without it is still a figure."""
    path = os.path.realpath(next(iter(sorted(Path(snapshot).glob("*.safetensors"))), snapshot))
    try:
        return _windows_storage(path) if sys.platform == "win32" else _unix_storage(path)
    except (OSError, ValueError, subprocess.SubprocessError, plistlib.InvalidFileException) as error:
        print(f"the storage of {path} is not known: {error}", flush=True)
        return {"kind": "unknown storage", "mount": os.path.splitdrive(path)[0]}


def _output(*command: str) -> bytes:
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout


def _unix_storage(path: str) -> dict[str, str]:
    line = _output("df", "-P", path).decode("utf-8", errors="replace").splitlines()[-1]
    match = DF_LINE.fullmatch(line)
    if not match:
        raise ValueError(f"df printed {line!r}")
    device, mount = match.groups()
    if device.startswith("//") or ":" in device:  # //user@host/share, host:/export
        return {"kind": "network share", "mount": mount}
    if sys.platform != "darwin":
        return {"kind": "local disk", "mount": mount}
    disk = plistlib.loads(_output("diskutil", "info", "-plist", device))
    kind = f"{'internal' if disk.get('Internal') else 'external'} {'SSD' if disk.get('SolidState') else 'disk'}"
    return {"kind": kind, "mount": mount}


def _windows_storage(path: str) -> dict[str, str]:
    import ctypes

    drive = os.path.splitdrive(path)[0]
    if drive.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(f"{drive}\\") == 4:  # DRIVE_REMOTE
        return {"kind": "network share", "mount": drive}
    bus = _output("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                  f"(Get-Partition -DriveLetter {drive[0]} | Get-Disk).BusType").decode("ascii", errors="replace")
    return {"kind": f"local {bus.strip()} disk".replace("  ", " "), "mount": drive}


def described(storage: dict[str, Any] | None) -> str:
    """`storage` in words."""
    if not storage:
        return "not recorded"
    text = f"{storage['kind']} ({storage['mount']})"
    return text + (f", copied there from {described(storage['copied_from'])}" if "copied_from" in storage else "")


@contextmanager
def local_copy(snapshot: Path, scratch: Path):
    """A copy of `snapshot` in the folder `scratch`, under its own name, removed whatever happens. It
    holds the files a hub snapshot links to."""
    sizes = {path.relative_to(snapshot): path.stat().st_size
             for path in sorted(Path(snapshot).rglob("*")) if path.is_file()}
    total, folder = sum(sizes.values()), Path(scratch) / Path(snapshot).name
    need, free = -(-total // 10**9), free_gb(Path(scratch))
    if free - need < RESERVE_GB:
        raise CopyError(f"no local copy of {snapshot}: it has {need} GB and {RESERVE_GB} GB must stay free, "
                        f"and {scratch} has {free} GB free")
    print(f"copying {need} GB from {snapshot} to {folder}, which has {free} GB free", flush=True)
    folder.mkdir(parents=True)
    started = time.monotonic()
    try:
        for name, size in sizes.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            _copy(Path(snapshot) / name, folder / name)
            written = (folder / name).stat().st_size
            if written != size:
                raise CopyError(f"the copy of {Path(snapshot) / name} has {written} bytes, not {size}")
        print(f"copied {total / 10**9:.1f} GB in {time.monotonic() - started:.0f} s", flush=True)
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _copy(source: Path, target: Path) -> None:
    """Copy a file. On a Mac the copy does not stay in memory, so that the run reads it from the disk."""
    with source.open("rb", buffering=0) as reader, target.open("xb", buffering=0) as writer:
        if sys.platform == "darwin":
            import fcntl

            fcntl.fcntl(writer, fcntl.F_NOCACHE, 1)
        while chunk := reader.read(CHUNK_BYTES):
            view = memoryview(chunk)
            while view:
                view = view[writer.write(view):]
