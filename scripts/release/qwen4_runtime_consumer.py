#!/usr/bin/env python3
"""Build and qualify the external, tag-pinned Qwen 4 LLM-only release consumer."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "qwen4-official-manifest.json"
ORIGIN = "https://github.com/SceneWorks/inference"
OFFICIAL = {"repository": "Qwen/Qwen4-35B-A3B", "revision": "849378c8db0d4537b7c6731738147378729d8920"}
TARGETS = {"mlx": ("runtime-macos", "aarch64-apple-darwin"),
           "candle": ("runtime-cuda", "x86_64-pc-windows-msvc")}
SLOT = "QWEN4_AT1_SNAPSHOT"
sys.path.insert(0, str(ROOT))


def command(*args: str, cwd: Path = ROOT) -> bytes:
    return subprocess.check_output(args, cwd=cwd)


def write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def select_build(manifest: dict, backend: str) -> dict:
    if manifest["kind"] != "qwen4-official-builds" or manifest["schema_version"] != 1:
        raise ValueError("expected the official Qwen 4 manifest schema")
    [build] = [row for row in manifest["builds"] if row["backend"] == backend and row["build"] == "q4"]
    if (build["source"] != OFFICIAL or build["subfolder"] != "q4" or build["license"] != "Apache-2.0"
            or build["repository"] != f"SceneWorks/qwen4-35b-a3b-{backend}"
            or not re.fullmatch("[a-f0-9]{40}", build["revision"]) or not build["capabilities"]["supports_tools"]):
        raise ValueError("expected the official, tool-capable prepared q4 snapshot")
    paths = {row["path"] for row in build["files"]}
    if len(paths) != len(build["files"]) or "q4/SOURCE_REVISION.json" not in paths:
        raise ValueError("invalid q4 file inventory")
    return build


def verify_bundle(output: Path, tag: str, commit: str, repo_manifest: bytes) -> dict:
    from scripts.release.verify_release import verify_checksums

    remote = command("git", "ls-remote", ORIGIN, f"refs/tags/{tag}^{{}}").decode().split()
    if (remote != [commit, f"refs/tags/{tag}^{{}}"] or os.environ["GITHUB_SHA"] != commit
            or os.environ["GITHUB_REF"] != f"refs/tags/{tag}"):
        raise ValueError("dispatch on the same remote annotated runtime tag as the checked-out source")
    run = json.loads((output / "bundle-run.json").read_bytes())
    if (run["headSha"], run["headBranch"], run["conclusion"], run["event"], run["workflowName"]) != (
            commit, tag, "success", "push", "CI"):
        raise ValueError("source bundle must come from the passing tag CI run")
    bundle = output / "bundle"
    verify_checksums(bundle)
    manifest_bytes = (bundle / "runtime-manifest.json").read_bytes()
    checksums = (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if f"{sha256(manifest_bytes)}  runtime-manifest.json" not in checksums:
        raise ValueError("the release manifest is missing from the verified checksums")
    release = json.loads(manifest_bytes)
    if (release["release"]["tag"], release["release"]["revision"], release["release"]["dirty"]) != (tag, commit, False):
        raise ValueError("release bundle does not describe the clean checked-out runtime tag")
    [archive] = [row for row in release["artifacts"] if row["kind"] == "source-tar-gzip"]
    archive_path = bundle / f"{tag}.tar.gz"
    if (archive["name"] != archive_path.name or archive["bytes"] != archive_path.stat().st_size
            or f"{archive['sha256']}  {archive_path.name}" not in checksums):
        raise ValueError("the verified archive does not match the runtime manifest")
    with tarfile.open(archive_path, "r|gz") as tar:
        member = next((item for item in tar if item.name == f"inference-{tag}/release/{MANIFEST}"), None)
        archive_manifest = tar.extractfile(member) if member and member.isfile() else None
        if archive_manifest is None or archive_manifest.read() != repo_manifest:
            raise ValueError("official model manifest does not match the tagged release archive")
    shutil.copyfile(bundle / "runtime-manifest.json", output / "runtime-manifest.json")
    (output / MANIFEST).write_bytes(repo_manifest)
    return {"tag_ci_run_id": run["databaseId"], "archive": archive,
            "runtime_manifest_sha256": sha256(manifest_bytes)}


def verify_resolution(metadata: dict, bundle: str, backend: str, source: str) -> None:
    [package] = [pkg for pkg in metadata["packages"] if pkg["name"] == bundle]
    [node] = [node for node in metadata["resolve"]["nodes"] if node["id"] == package["id"]]
    if package["source"] != source or node["features"]:
        raise ValueError("Cargo resolved a different source or runtime feature set")
    if f"{backend}_llm" not in {dep["name"] for dep in node["deps"]}:
        raise ValueError("Cargo did not resolve the platform's LLM backend")
    if backend == "candle":
        patched = {"candle-core", "candle-kernels", "candle-nn"}
        resolved = {pkg["name"] for pkg in metadata["packages"] if pkg["source"] == source}
        if not patched.issubset(resolved):
            raise ValueError("CUDA did not resolve the tagged runtime's Candle patches")


def prepare(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"runtime-\d{4}\.\d{2}\.\d+", args.tag):
        raise ValueError("expected a final runtime tag (runtime-YYYY.MM.patch)")
    bundle, target = TARGETS[args.backend]
    repo_manifest = (ROOT / "release" / MANIFEST).read_bytes()
    commit = command("git", "rev-parse", "HEAD").decode().strip()
    release = None if args.preflight else verify_bundle(args.output, args.tag, commit, repo_manifest)
    build = select_build(json.loads(repo_manifest), args.backend)
    project = args.output / "consumer"
    (project / "src").mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_suffix("") / "main.rs", project / "src/main.rs")
    shutil.copyfile(ROOT / "rust-toolchain.toml", project / "rust-toolchain.toml")
    # Cargo only honors patches from the top-level consumer. Port the released workspace's
    # patches as Git dependencies on the same tag, including the CUDA graph ABI fix.
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    git_pin = f'git = "{ORIGIN}", tag = "{args.tag}"'
    manifest = ["[package]", 'name = "qwen4-release-consumer"', 'version = "0.0.0"',
                'edition = "2021"', "", "[dependencies]",
                f'runtime = {{ package = "{bundle}", {git_pin}, default-features = false }}',
                'serde_json = "1"']
    for source, packages in workspace["patch"].items():
        manifest += ["", f"[patch.{json.dumps(source)}]"]
        for name, patch in packages.items():
            if set(patch) != {"path"}:
                raise ValueError(f"unsupported upstream patch declaration for {name}")
            manifest.append(f'{name} = {{ {git_pin} }}')
    (project / "Cargo.toml").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    options = ["--no-deps"] if args.preflight else ["--filter-platform", target]
    metadata = json.loads(command("cargo", "metadata", "--format-version", "1", *options, cwd=project))
    [consumer] = [pkg for pkg in metadata["packages"] if pkg["name"] == "qwen4-release-consumer"]
    [dependency] = [dep for dep in consumer["dependencies"] if dep["rename"] == "runtime"]
    if (dependency["name"], dependency["uses_default_features"], dependency["features"]) != (bundle, False, []):
        raise ValueError("consumer did not request the LLM-only runtime bundle")
    if not args.preflight:
        verify_resolution(metadata, bundle, args.backend, f"git+{ORIGIN}?tag={args.tag}#{commit}")
        write_json(args.output / "cargo-metadata.json", metadata)
    write_json(args.output / "plan.json", {
        "asset_setup": "hub-snapshots",
        "hub_snapshots": {SLOT: {key: build[key] for key in ("repository", "revision", "subfolder")}},
        "runtime": {"commit": commit, "tag": args.tag, "bundle": bundle, "target": target,
                    "default_features": False, "source_bundle": release},
        "snapshot": {"provider": build["evidence"]["provider"], "manifest_sha256": sha256(repo_manifest),
                     "files": build["files"], "total_bytes": build["total_bytes"], "source": OFFICIAL},
        "metadata_only": args.preflight,
    })
    print(f"Generated {project / 'Cargo.toml'} ({'metadata-only' if args.preflight else commit})")


def verified_snapshot(plan: dict, output: Path) -> Path:
    receipt_path = Path(os.environ["MODEL_PROOF_HUB_SNAPSHOT_RECEIPT"])
    receipt = json.loads(receipt_path.read_bytes())["snapshots"][SLOT]
    pin = plan["hub_snapshots"][SLOT]
    if receipt["status"] != "hub_content_verified" or any(receipt[key] != value for key, value in pin.items()):
        raise ValueError("staged model verification is bound to a different Hub revision")
    snapshot = Path(os.environ[SLOT])
    if snapshot != Path(receipt["path"]):
        raise ValueError("staged model path differs from the verified snapshot")
    rows = {row["path"]: row for row in receipt["files"]}
    expected = {row["path"]: row for row in plan["snapshot"]["files"]}
    if rows.keys() != expected.keys():
        raise ValueError("the verified snapshot does not contain the exact release manifest file set")
    for path, row in expected.items():
        actual = rows[path]
        if row["size"] != actual["bytes"]:
            raise ValueError(f"manifest size mismatch: {path}")
        # The stager already verified LFS SHA-256. Small Git files are listed by SHA-256
        # in the release manifest rather than by the Git blob hash used by the stager.
        digest = (actual["digest"] if actual["kind"] == "lfs_sha256" else
                  sha256((snapshot.parent / path).read_bytes()))
        if digest != row["sha256"]:
            raise ValueError(f"manifest digest mismatch: {path}")
    source = json.loads((snapshot / "SOURCE_REVISION.json").read_bytes())
    if (source["source_repo"], source["source_revision"], source["tier"]) != (OFFICIAL["repository"], OFFICIAL["revision"], "q4"):
        raise ValueError("snapshot provenance does not identify the official q4 source")
    shutil.copyfile(receipt_path, output / "hub-snapshots-receipt.json")
    return snapshot


def run(args: argparse.Namespace) -> None:
    output = args.output
    plan = json.loads((output / "plan.json").read_bytes())
    if plan["metadata_only"]:
        raise ValueError("a metadata-only preflight cannot run acceptance")
    snapshot = verified_snapshot(plan, output)
    project = output / "consumer"
    target = output / "target"
    triple = TARGETS[args.backend][1]
    if plan["runtime"]["target"] != triple:
        raise ValueError("prepared runtime platform does not match this proof")
    subprocess.run(["cargo", "build", "--locked", "--release", "--target", triple, "--target-dir", str(target)],
                   cwd=project, check=True)
    chat_path = output / "chat.json"
    binary = target / triple / "release" / ("qwen4-release-consumer.exe" if os.name == "nt" else "qwen4-release-consumer")
    invocation = [str(binary), str(snapshot), plan["snapshot"]["provider"], str(chat_path)]
    # Reuse the existing physical-card lock and runner process guards. The admission
    # margins leave room for weights, the MTP head and runtime allocations.
    from scripts.release import qwen4_acceptance as acceptance

    if args.backend == "candle":
        required = acceptance.weight_bytes(snapshot) + 8 * acceptance.GIB
        result = acceptance.run_on_card("consumer-run", invocation, output, required, 60, 30)
        if result["returncode"]:
            raise ValueError("CUDA release consumer failed")
        hardware = result["device"]
    else:
        hardware = json.loads(command("system_profiler", "SPHardwareDataType", "-json"))["SPHardwareDataType"][0]
        hardware = {key: hardware[key] for key in ("chip_type", "machine_model", "physical_memory")}
        cap = -(-acceptance.weight_bytes(snapshot) // acceptance.GIB) + acceptance.MLX_MARGIN_GIB
        launcher = [sys.executable, "-I", str(ROOT / "scripts/ci/inference_metal_launcher.py"), "--wait-seconds", "900", "--"]
        guard = [sys.executable, "-I", str(ROOT / "scripts/ci/mlx_tree_guard.py"), str(cap), "1800", "--"]
        with (output / "consumer-run.log").open("wb") as log:
            result = subprocess.run([*launcher, *guard, *invocation], stdout=log, stderr=subprocess.STDOUT)
        print((output / "consumer-run.log").read_text(encoding="utf-8", errors="replace"), flush=True)
        result.check_returncode()
        hardware["guard_cap_gib"] = cap
    chat = json.loads(chat_path.read_bytes())
    if not chat["passed"]:
        raise ValueError("tool chat receipt did not pass")
    shutil.copyfile(project / "Cargo.lock", output / "consumer-Cargo.lock")
    shutil.copyfile(project / "Cargo.toml", output / "consumer-Cargo.toml")
    write_json(output / "acceptance.json", {"schema_version": 1, "item": "SW-7390", "passed": True,
               "runtime": plan["runtime"], "snapshot": plan["snapshot"], "github_run_id": os.environ["GITHUB_RUN_ID"],
               "github_run_attempt": os.environ["GITHUB_RUN_ATTEMPT"], "runner": os.environ["RUNNER_NAME"],
               "hardware": hardware, "chat": chat})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--backend", required=True, choices=TARGETS)
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--tag", default=(ROOT / "release/VERSION").read_text().strip().split("-rc.")[0])
    parser.add_argument("--preflight", action="store_true", help="generate and validate Cargo metadata without fetching or executing the runtime")
    args = parser.parse_args()
    try:
        (prepare if args.action == "prepare" else run)(args)
    except (KeyError, OSError, RuntimeError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
        print(f"Qwen 4 release consumer: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
