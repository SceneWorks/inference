#!/usr/bin/env python3
"""Copy the model files a job reads to local disk when the Hugging Face cache is a network mount.

    hub=$(stage_snapshots_locally.py --hub HUB --dest DIR --copy REPO/snapshots/REV GLOB... [--copy ...])

Prints the hub cache the job should read. That is HUB itself when every selected file already sits on
a local filesystem, and DIR after a copy otherwise. Progress goes to stderr.

A Mac whose `HF_HOME` is an SMB share reads about 150 MB/s, and staged residency reads the whole text
encoder and DiT again for every render (SW-7368). Whether a file is local comes from the mount table
(macOS marks every local filesystem `local`; smbfs, nfs, afpfs and webdav lack it), never from the
runner's name.

The copy has regular files, the cache's links resolved, at the same `models--*/snapshots/<rev>/` paths.
It refuses to start without room for the files plus `--reserve-gb`. Every file's size is checked, and
the bytes read are hashed on the way and compared with the cache's blob name, which is the file's
SHA-256 (large files) or git blob SHA-1 (small ones). A file outside `blobs/` has no such name, so only
its size is checked.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CHUNK = 16 << 20
GB = 10**9


def parse_mounts(listing):
    """`[(mount point, filesystem type, is local)]` from macOS `mount` output."""
    rows = re.findall(r"^.* on (/.*) \(([^()]*)\)$", listing, re.MULTILINE)
    parsed = []
    for point, options in rows:
        kind, *flags = options.split(", ")
        parsed.append((point, kind, "local" in flags))
    return parsed


def filesystem(path, mounts):
    """The `(mount point, type, is local)` row holding the absolute, link-free `path`."""
    holding = [row for row in mounts if row[0] == "/" or f"{path}/".startswith(f"{row[0]}/")]
    if not holding:
        raise RuntimeError(f"no mounted filesystem holds {path}")
    return max(holding, key=lambda row: len(row[0]))


def select(hub, copies):
    """`[(path under the hub, resolved source)]` for every `(snapshot, globs)`; each glob must match."""
    chosen = {}
    for snapshot, globs in copies:
        for pattern in globs:
            matches = [path for path in sorted((hub / snapshot).glob(pattern)) if path.is_file()]
            if not matches:
                raise RuntimeError(f"{pattern} matches no file under {hub / snapshot}")
            for path in matches:
                chosen[path.relative_to(hub)] = path.resolve()
    return sorted(chosen.items())


def copy_verified(source, target):
    """Copy `source` to `target`, checking the size and, for a cache blob, the content hash."""
    size = source.stat().st_size
    digest = None
    if source.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{64}", source.name):
        digest = hashlib.sha256()
    elif source.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{40}", source.name):
        digest = hashlib.sha1(b"blob %d\0" % size, usedforsecurity=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(CHUNK):
            writer.write(chunk)
            if digest is not None:
                digest.update(chunk)
    written = target.stat().st_size
    if written != size:
        raise RuntimeError(f"{target} holds {written} bytes; {source} holds {size}")
    if digest is not None and digest.hexdigest() != source.name:
        raise RuntimeError(f"{source} hashes to {digest.hexdigest()}, not to its blob name")


def stage(hub, dest, copies, reserve_bytes, mounts, free_bytes, report):
    """The hub cache to read: `hub`, or `dest` after copying the selected files there."""
    files = select(hub, copies)
    remote = {filesystem(str(source), mounts) for _, source in files}
    remote = sorted(row for row in remote if not row[2])
    if not remote:
        report(f"{hub}: every file is on a local filesystem; nothing copied")
        return hub
    where = ", ".join(f"{point} ({kind})" for point, kind, _ in remote)
    point, kind, local = filesystem(str(dest), mounts)
    if not local:
        raise RuntimeError(f"cannot stage {where}: {dest} is itself on {point} ({kind})")
    total = sum(source.stat().st_size for _, source in files)
    if free_bytes < total + reserve_bytes:
        raise RuntimeError(
            f"cannot stage {where}: {dest} has {free_bytes / GB:.0f} GB free, and the copy needs "
            f"{total / GB:.0f} GB plus {reserve_bytes / GB:.0f} GB in reserve"
        )
    report(f"copying {len(files)} files, {total / GB:.1f} GB, from {where} to {dest}; "
           f"{free_bytes / GB:.0f} GB free")
    started = time.monotonic()
    for relative, source in files:
        copy_verified(source, dest / relative)
        report(f"copied {relative}")
    seconds = max(time.monotonic() - started, 1e-3)
    report(f"staged {total / GB:.1f} GB in {seconds:.0f} s ({total / 1e6 / seconds:.0f} MB/s)")
    return dest


def log(line):
    print(line, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--reserve-gb", type=int, default=50)
    parser.add_argument("--copy", nargs="+", action="append", required=True, metavar="SNAPSHOT GLOB")
    args = parser.parse_args()
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    listing = subprocess.run(
        ["/sbin/mount"], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace"
    ).stdout
    hub = stage(
        args.hub,
        dest,
        [(snapshot, globs) for snapshot, *globs in args.copy],
        args.reserve_gb * GB,
        parse_mounts(listing),
        shutil.disk_usage(dest).free,
        log,
    )
    print(os.fspath(hub))


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        sys.exit(f"::error::{error}")
