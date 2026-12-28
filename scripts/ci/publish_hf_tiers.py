#!/usr/bin/env python3
"""Publish converted model tiers to a SceneWorks Hugging Face repository and verify them (SW-7104).

Each `--map LOCAL=PREFIX` uploads every file under the local tier directory LOCAL to PREFIX/ in
`--repo`, in one commit. A file whose remote copy already has the same size and digest is not
uploaded again, so a re-run after a partial failure only sends what is missing. Files the repo
holds under PREFIX/ that the local tier does not have are deleted in the same commit: PREFIX/ ends
up holding exactly the local tier.

`prompt/` is never published. MiniMax's licensed prompt files are read from the upstream snapshot
at run time (SW-7099 decision), so a tier directory that carries one has it excluded, by name.

After the commit the script reads the repository at the new revision with file metadata and checks
every published file against the local bytes: the LFS sha256 for an LFS file, the git blob sha1 for
a regular one, and the size for both. It writes a JSON report with the revision and, per file, the
path, size and sha256.

Authentication is the runner's own Hugging Face login (`HfApi().whoami()`), as the Chroma
publication lane uses. The token is never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any

EXCLUDED_TOP_LEVEL = {"prompt"}
#: How often a commit is tried when the repository changes under it.
ATTEMPTS = 5


def file_digests(path: Path) -> tuple[int, str, str]:
    """Size, sha256 and git blob sha1 of `path`, in one read."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1()
    blob.update(f"blob {size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            sha256.update(chunk)
            blob.update(chunk)
    return size, sha256.hexdigest(), blob.hexdigest()


def reject_macos_metadata(parts: tuple[str, ...], path: str) -> None:
    """Do not publish macOS filesystem metadata as model artifacts."""
    if any(part.startswith("._") or part in {".DS_Store", "__MACOSX"} for part in parts):
        raise SystemExit(f"macOS filesystem metadata in publication staging: {path}; clean or restage on a native xattr volume")


def clean_tree(root: Path) -> list[Path]:
    """Inspect each staged entry, including directories and entries later excluded from upload."""
    if not root.is_dir():
        raise SystemExit(f"tier directory {root} does not exist")
    paths = sorted(root.rglob("*"))
    for path in paths:
        reject_macos_metadata(path.relative_to(root).parts, str(path))
    return paths


def local_files(root: Path, prefix: str) -> dict[str, Path]:
    reject_macos_metadata(PurePosixPath(prefix).parts, prefix)
    files: dict[str, Path] = {}
    for path in clean_tree(root):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts[0] in EXCLUDED_TOP_LEVEL:
            print(f"excluded (licensed upstream prompt file, never published): {rel.as_posix()}")
            continue
        if ".cache" in rel.parts or any(part.startswith(".") for part in rel.parts):
            continue
        files[f"{prefix}/{rel.as_posix()}"] = path
    if not files:
        raise SystemExit(f"tier directory {root} holds no files")
    return files


def lfs_sha256(sibling) -> str | None:
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    if isinstance(lfs, dict):
        return lfs.get("sha256")
    return getattr(lfs, "sha256", None)


def matches(sibling, size: int, sha256: str, blob_sha1: str) -> bool:
    if sibling is None or sibling.size != size:
        return False
    remote_sha = lfs_sha256(sibling)
    if remote_sha is not None:
        return remote_sha == sha256
    return getattr(sibling, "blob_id", None) == blob_sha1


def repository_head(api: Any, repo: str) -> Any:
    """The latest revision of `repo` and its files, after creating it if it does not exist."""
    # Public, matching the other SceneWorks re-hosts (SceneWorks/minimax-h3-mlx is public and
    # ungated). An existing repository keeps whatever visibility it already has.
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    return api.model_info(repo, files_metadata=True)


def publish(repo: str, local: dict[str, Path], prefixes: list[str], message: str, *,
            digests: dict[str, tuple[int, str, str]] | None = None,
            copy_from: tuple[str, str] | None = None, head: Any = None,
            preuploaded: dict[str, Any] | None = None) -> dict:
    """Commit `local` (repository path -> file) to `repo` and return the report of what it holds.

    A file that `repo` has already is not sent again, and what it holds under `prefixes` and `local`
    does not name is deleted in the same commit. `digests` are the files' `file_digests`, if known. A
    file that the model repository and revision `copy_from` stores on the Hub's large-file storage is
    copied there by the Hub, and only uploaded if the Hub refuses that.

    The commit is made on the revision it was compared with. If someone else commits meanwhile, it is
    compared with the new one, because other tiers of a repository may be published at the same time.
    `head` is the `repository_head` that `local` was made for; then that is an error instead.
    Streaming producers can retain LFS operations instead of temporary files. Such
    operations are single-use and require a fixed parent and verified digests."""
    # Some release paths call publish directly with an explicitly assembled mapping.
    # Reject both destination names and source metadata before authenticating or uploading.
    for remote_path, source in local.items():
        reject_macos_metadata(PurePosixPath(remote_path).parts, remote_path)
        reject_macos_metadata(source.parts, str(source))

    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi
    from huggingface_hub.errors import FileDuplicationError, HfHubHTTPError

    if preuploaded:
        if not head or head.id != repo or not head.sha or copy_from or not digests:
            raise ValueError("preuploaded operations require a pinned destination and digests")
        for path, op in preuploaded.items():
            if (path not in local or op.path_in_repo != path or op.path_or_fileobj != b""
                    or (op.upload_info.size, op.upload_info.sha256.hex()) != digests[path][:2]):
                raise ValueError(f"invalid preuploaded operation for {path}")

    api = HfApi()
    identity = api.whoami()
    if not identity.get("name"):
        raise SystemExit("an authenticated Hugging Face identity is required for publication")
    print(f"publishing as {identity['name']}")

    if digests is None:
        digests = {}
        for remote_path, path in local.items():
            digests[remote_path] = file_digests(path)
            size, sha, _ = digests[remote_path]
            print(f"local {remote_path} {size} B sha256 {sha}")

    def under_prefixes(path: str) -> bool:
        return any(path.startswith(f"{prefix}/") for prefix in prefixes)

    refusals = (FileDuplicationError, HfHubHTTPError, ValueError)
    for attempt in range(1, ATTEMPTS + 1):
        base = head or repository_head(api, repo)
        remote = {s.rfilename: s for s in base.siblings or []}
        deletions = [
            CommitOperationDelete(path_in_repo=path)
            for path in sorted(remote.keys() - local.keys()) if under_prefixes(path)
        ]
        absent = [path for path in sorted(local) if not matches(remote.get(path), *digests[path])]
        if not deletions and not absent:
            print(f"{repo} already holds every file; nothing to upload")
            revision = base.sha
            break
        copies = {}
        if copy_from and absent:
            source, source_revision = copy_from
            stored = {lfs_sha256(s): s.rfilename for s in
                      api.model_info(source, revision=source_revision, files_metadata=True).siblings or []}
            copies = {
                path: CommitOperationCopy(src_path_in_repo=stored[digests[path][1]], path_in_repo=path,
                                          src_revision=source_revision, src_repo_id=source,
                                          src_repo_type="model")
                for path in absent if digests[path][1] in stored
            }

        def commit(copies: dict) -> str:
            operations = [*deletions, *copies.values()]
            operations.extend(preuploaded[path] if preuploaded and path in preuploaded else
                              CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(local[path]))
                              for path in absent if path not in copies)
            # What to send was decided from `base`, so the Hub refuses the commit on anything else.
            return api.create_commit(repo_id=repo, repo_type="model", operations=operations,
                                     commit_message=message, parent_commit=base.sha).oid

        def changed() -> bool:
            return api.model_info(repo).sha != base.sha

        print(f"committing {len(deletions) + len(absent)} operation(s) to {repo}, "
              f"{len(copies)} of them copies on the Hub")
        try:
            try:
                revision = commit(copies)
            except refusals as error:
                if not copies or changed():
                    raise
                print(f"::warning::the Hub did not copy the files ({error}); uploading them instead")
                revision = commit({})
            break
        except refusals as error:
            if not changed():
                raise
            if head or attempt == ATTEMPTS:
                raise SystemExit(f"{repo} changed while this commit was made; run this again") from error
            print(f"{repo} changed while this commit was made; comparing with its new content")

    published = api.model_info(repo, revision=revision, files_metadata=True)
    siblings = {s.rfilename: s for s in published.siblings or []}
    failures = []
    for path in sorted(local):
        if not matches(siblings.get(path), *digests[path]):
            failures.append(path)
    extra = sorted(p for p in siblings if under_prefixes(p) and p not in local)
    if failures or extra:
        raise SystemExit(
            f"{repo}@{revision} failed verification: mismatched {failures}, unexpected {extra}"
        )

    return {
        "repository": repo,
        "revision": revision,
        "private": bool(getattr(published, "private", False)),
        "publishedBy": identity["name"],
        "prefixBytes": {
            prefix: sum(digests[p][0] for p in local if p.startswith(f"{prefix}/"))
            for prefix in prefixes
        },
        "files": [
            {
                "path": path,
                "size": digests[path][0],
                "sha256": digests[path][1],
                "remoteCheck": "lfs-sha256" if lfs_sha256(siblings[path]) else "git-blob-sha1",
            }
            for path in sorted(local)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--map", action="append", required=True, metavar="LOCAL=PREFIX")
    parser.add_argument("--message", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    prefixes: list[str] = []
    local: dict[str, Path] = {}
    for item in args.map:
        root, sep, prefix = item.partition("=")
        prefix = prefix.strip("/")
        if not sep or not prefix:
            raise SystemExit(f"--map {item!r} must be LOCAL=PREFIX")
        prefixes.append(prefix)
        local.update(local_files(Path(root), prefix))

    report = publish(args.repo, local, prefixes, args.message)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
