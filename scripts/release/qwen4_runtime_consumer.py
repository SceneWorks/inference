#!/usr/bin/env python3
"""Build and qualify a clean, tag-pinned Qwen 4 or Glimmer LLM-only consumer."""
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
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "qwen4-official-manifest.json"
ORIGIN = "https://github.com/SceneWorks/inference"
OFFICIAL = {"repository": "Qwen/Qwen4-35B-A3B", "revision": "849378c8db0d4537b7c6731738147378729d8920"}
TARGETS = {"mlx": ("runtime-macos", "aarch64-apple-darwin"),
           "candle": ("runtime-cuda", "x86_64-pc-windows-msvc")}
TIERS = ("q4", "q8", "bf16")
SLOT = "QWEN4_RELEASE_SNAPSHOT"
WORKFLOW = ".github/workflows/qwen4-runtime-consumer.yml"
RUNTIME_VERSION = r"runtime-[1-9][0-9]{3}\.(0[1-9]|1[0-2])\.(0|[1-9][0-9]*)"
CONSUMER_SOURCE = Path("scripts/release/qwen4_runtime_consumer/main.rs")
sys.path.insert(0, str(ROOT))


def command(*args: str, cwd: Path = ROOT) -> bytes:
    return subprocess.check_output(args, cwd=cwd)


def write_json(path: Path, doc: dict) -> None:
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def select_build(manifest: dict, backend: str, tier: str) -> dict:
    if manifest["kind"] != "qwen4-official-builds" or manifest["schema_version"] != 1:
        raise ValueError("expected the official Qwen 4 manifest schema")
    [build] = [row for row in manifest["builds"] if row["backend"] == backend and row["build"] == tier]
    repository = OFFICIAL["repository"] if tier == "bf16" else f"SceneWorks/qwen4-35b-a3b-{backend}"
    subfolder = "" if tier == "bf16" else tier
    if (build["source"] != OFFICIAL or build["subfolder"] != subfolder or build["license"] != "Apache-2.0"
            or build["repository"] != repository or not re.fullmatch("[a-f0-9]{40}", build["revision"])
            or (tier == "bf16" and build["revision"] != OFFICIAL["revision"])
            or (tier == "q4" and not build["capabilities"]["supports_tools"])):
        raise ValueError(f"expected the official Qwen 4 {tier} build")
    paths = {row["path"] for row in build["files"]}
    if len(paths) != len(build["files"]) or (subfolder and f"{subfolder}/SOURCE_REVISION.json" not in paths):
        raise ValueError(f"invalid {tier} file inventory")
    return build


def proof_tag(candidate: str, tag: str | None, proof_mode: str) -> str:
    from scripts.release.cut_release import promote_target

    if not re.fullmatch(rf"{RUNTIME_VERSION}-rc\.(0|[1-9][0-9]*)", candidate):
        raise ValueError("release/VERSION must contain a canonical release candidate tag")
    if proof_mode == "candidate":
        if tag != candidate:
            raise ValueError("candidate proof requires the exact tag declared in release/VERSION")
        return candidate
    final = promote_target(candidate)
    if tag is not None and tag != final:
        raise ValueError("expected the final tag promoted from the candidate declared in release/VERSION")
    return final


def unpack_ci_bundle(output: Path, tag: str, commit: str, candidate: str, proof_mode: str) -> dict:
    provenance = json.loads((output / "bundle-provenance.json").read_bytes())
    legacy_mode = "final" if proof_mode == "final" else None
    if (provenance["candidate_tag"], provenance.get("proof_mode", legacy_mode)) != (candidate, proof_mode):
        raise ValueError("hosted precheck did not bind this release candidate and proof mode")
    proof_tag(candidate, tag, proof_mode)
    run, artifact = provenance["run"], provenance["artifact"]
    if (run["head_sha"], run["head_branch"], run["path"], run["event"], run["conclusion"]) != (
            commit, tag, ".github/workflows/ci.yml", "push", "success"):
        raise ValueError("source bundle must come from the passing tag CI run")
    if (artifact["name"] != f"{tag}-source" or type(artifact["id"]) is not int or artifact["id"] <= 0
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", artifact["digest"])):
        raise ValueError("source bundle is missing its immutable artifact identity")
    downloaded = output / "bundle.zip"
    with downloaded.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if downloaded.stat().st_size != artifact["size_in_bytes"] or f"sha256:{actual}" != artifact["digest"]:
        raise ValueError("downloaded artifact ZIP does not match the GitHub API digest and size")

    names = {"runtime-manifest.json", "SHA256SUMS", f"{tag}.tar.gz", f"{tag}.spdx.json",
             f"{tag}.model-licenses.json"}
    bundle = output / "bundle"
    bundle.mkdir()
    with zipfile.ZipFile(downloaded) as zipped:
        members = zipped.namelist()
        if len(members) != len(names) or set(members) != names:
            raise ValueError("tag CI ZIP must contain exactly the canonical release bundle files")
        zipped.extractall(bundle, members=sorted(names))
    # Check the exact checksum target set before handing the files to the standard verifier.
    lines = (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    entries = [re.fullmatch(r"([a-f0-9]{64})  ([^/\\]+)", line) for line in lines]
    if (not all(entries) or len(entries) != len(names) - 1
            or {entry[2] for entry in entries} != names - {"SHA256SUMS"}):
        raise ValueError("release SHA256SUMS must cover all four canonical inputs exactly once")
    from scripts.release.verify_release import verify_checksums

    verify_checksums(bundle)
    downloaded.unlink()
    return provenance


def proof_workflow() -> dict:
    proof = {key.lower().removeprefix("github_"): os.environ[key] for key in (
        "GITHUB_SHA", "GITHUB_REF", "GITHUB_WORKFLOW_SHA", "GITHUB_WORKFLOW_REF", "GITHUB_EVENT_NAME",
        "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT")}
    workflow_ref = f"{os.environ['GITHUB_REPOSITORY']}/{WORKFLOW}@{proof['ref']}"
    head = command("git", "rev-parse", "HEAD", cwd=ROOT).decode().strip()
    if proof["event_name"] != "workflow_dispatch" or proof["sha"] != proof["workflow_sha"] \
            or proof["workflow_ref"] != workflow_ref or proof["sha"] != head:
        raise ValueError("consumer tooling did not come from the exact dispatched proof workflow")
    return proof


def verify_bundle(
    output: Path, tag: str, commit: str, candidate: str, proof_mode: str, repo_manifest: bytes,
    *, manifest_name=MANIFEST, sealed_files=None,
) -> dict:
    provenance = unpack_ci_bundle(output, tag, commit, candidate, proof_mode)
    bundle = output / "bundle"
    manifest_bytes = (bundle / "runtime-manifest.json").read_bytes()
    checksums = (bundle / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    release = json.loads(manifest_bytes)
    if (release["release"]["tag"], release["release"]["revision"], release["release"]["dirty"]) != (tag, commit, False):
        raise ValueError("release bundle does not describe the clean checked-out runtime tag")
    assets = {row["name"]: row for row in release["artifacts"]}
    if len(release["artifacts"]) != 3 or set(assets) != {f"{tag}.tar.gz", f"{tag}.spdx.json", f"{tag}.model-licenses.json"}:
        raise ValueError("runtime manifest must list exactly the source archive, SBOM and model licenses")
    for name, asset in assets.items():
        if asset["bytes"] != (bundle / name).stat().st_size or f"{asset['sha256']}  {name}" not in checksums:
            raise ValueError(f"verified asset does not match the runtime manifest: {name}")
    archive = assets[f"{tag}.tar.gz"]
    if archive["kind"] != "source-tar-gzip":
        raise ValueError("runtime manifest did not identify a source archive")
    inputs = {f"release/{manifest_name}": repo_manifest, **(sealed_files or {})}
    expected = {f"inference-{tag}/{path}": data for path, data in inputs.items()}
    seen = set()
    with tarfile.open(bundle / archive["name"], "r|gz") as tar:
        for member in tar:
            if member.name in expected:
                data = expected[member.name]
                if (member.name in seen or not member.isfile() or member.size != len(data)
                        or tar.extractfile(member).read() != data):
                    raise ValueError(f"release archive input differs: {member.name}")
                seen.add(member.name)
    if seen != expected.keys():
        raise ValueError("missing tagged release archive inputs")
    shutil.copyfile(bundle / "runtime-manifest.json", output / "runtime-manifest.json")
    shutil.copyfile(bundle / "SHA256SUMS", output / "SHA256SUMS")
    (output / manifest_name).write_bytes(repo_manifest)
    return {**provenance, "archive": archive, "runtime_manifest_sha256": sha256(manifest_bytes)}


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


def graph_identity(metadata: dict) -> tuple:
    packages = {pkg["id"] for pkg in metadata["packages"]}
    resolve = metadata["resolve"]
    nodes = {}
    for node in resolve["nodes"]:
        edges = []
        for dependency in node["deps"]:
            kinds = sorted(json.dumps(kind, sort_keys=True) for kind in dependency["dep_kinds"])
            edges.append((dependency["name"], dependency["pkg"], kinds))
        nodes[node["id"]] = (sorted(node["features"]), sorted(node["dependencies"]), sorted(edges))
    return resolve["root"], packages, nodes


def write_consumer_manifest(project: Path, manifest: list[str], patches: dict, git_pin: str, unused: set[str]) -> None:
    lines = list(manifest)
    for source, packages in patches.items():
        declarations = [f'{name} = {{ {git_pin} }}' for name in packages if name not in unused]
        if declarations:
            lines += ["", f"[patch.{json.dumps(source)}]", *declarations]
    (project / "Cargo.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def unused_patches(lock: dict, declarations: set[str], source: str) -> set[str]:
    rows = lock.get("patch", {}).get("unused", [])
    names = {row["name"] for row in rows}
    if len(rows) != len(names) or not names <= declarations or any(row["source"] != source for row in rows):
        raise ValueError("Cargo reported an unknown or unpinned unused patch")
    return names


def resolve_consumer(project: Path, manifest: list[str], patches: dict, git_pin: str,
                     bundle: str, backend: str, target: str, source: str) -> tuple[dict, dict]:
    options = ("cargo", "metadata", "--format-version", "1", "--filter-platform", target)
    initial = json.loads(command(*options, cwd=project))
    verify_resolution(initial, bundle, backend, source)
    graph = graph_identity(initial)
    lock_path = project / "Cargo.lock"
    declarations = {name for packages in patches.values() for name in packages}
    original = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    unused = unused_patches(original, declarations, source)
    if unused:
        # Cargo 1.96 can permute [[patch.unused]] entries at each invocation and
        # reject its own lock under --locked. Let Cargo update the existing lock
        # with solely its unused declarations removed from the consumer manifest.
        write_consumer_manifest(project, manifest, patches, git_pin, unused)
        command(*options, cwd=project)
        del original["patch"]["unused"]
        if not original["patch"]:
            del original["patch"]
    lock = lock_path.read_bytes()
    resolved_lock = tomllib.loads(lock.decode("utf-8"))
    if unused_patches(resolved_lock, declarations - unused, source):
        raise ValueError("Cargo's revised lock still contains unused patches")
    if resolved_lock != original:
        raise ValueError("Cargo changed its full lockfile beyond removing the resolver-confirmed unused patches")
    final = json.loads(command(*options, "--locked", cwd=project))
    verify_resolution(final, bundle, backend, source)
    if graph_identity(final) != graph or lock_path.read_bytes() != lock:
        raise ValueError("removing unused Cargo patches changed the selected graph or locked bytes")
    return final, {"unused_patches_removed": sorted(unused), "dependency_count": len(graph[1]) - 1,
                   "lock_sha256": sha256(lock), "manifest_sha256": sha256((project / "Cargo.toml").read_bytes())}


def prepare(args: argparse.Namespace) -> None:
    runtime = args.runtime_source
    candidate = (runtime / "release/VERSION").read_text(encoding="utf-8").strip()
    tag = proof_tag(candidate, args.tag, args.proof_mode)
    strict = args.proof_mode == "candidate"
    bundle, target = TARGETS[args.backend]
    family = getattr(args, "family", "qwen4")
    glimmer = family == "glimmer"
    manifest_name = "glimmer-official-manifest.json" if glimmer else MANIFEST
    repo_manifest = (runtime / "release" / manifest_name).read_bytes()
    commit = command("git", "rev-parse", "HEAD", cwd=runtime).decode().strip()
    proof, release = None, None
    sealed = {}
    if not args.preflight:
        proof = proof_workflow()
        if command("git", "status", "--porcelain=v1", "--untracked-files=all", cwd=runtime):
            raise ValueError("expected a pristine checkout of the tagged runtime source")
        if glimmer and (proof["sha"] != commit or proof["ref"] != f"refs/tags/{tag}"
                        or os.environ["GITHUB_REPOSITORY"].lower() != "sceneworks/inference"):
            raise ValueError("dispatch Glimmer from the exact runtime tag")
    if glimmer:
        from scripts.release import glimmer_release
        if not args.preflight:
            from scripts.ci.model_inference_proofs import repository_identity
            repository_identity(commit)
        snapshots, sealed = glimmer_release.prepare(runtime, args.backend, online=not args.preflight)
        if not args.preflight:
            # Artifact authentication is complete. Cargo never needs the Actions credential.
            os.environ.pop("GH_TOKEN", None)
    if not args.preflight:
        release = verify_bundle(args.output, tag, commit, candidate, args.proof_mode, repo_manifest,
                                manifest_name=manifest_name, sealed_files=sealed)
    if not glimmer:
        models = json.loads(repo_manifest)
        builds = {tier: select_build(models, args.backend, tier) for tier in TIERS}
        snapshots = {tier: {"provider": build["evidence"]["provider"],
                            **{key: build[key] for key in ("repository", "revision", "subfolder", "files", "total_bytes", "source")}}
                     for tier, build in builds.items()}
    project = args.output / "consumer"
    (project / "src").mkdir(parents=True)
    # The reviewed workflow supplies the candidate probe. Final mode keeps the tagged probe.
    if glimmer:
        source = sealed[glimmer_release.PROBE]
    elif strict and proof is not None:
        source = command("git", "show", f"{proof['sha']}:{CONSUMER_SOURCE.as_posix()}", cwd=ROOT)
    else:
        source = ((ROOT if strict else runtime) / CONSUMER_SOURCE).read_bytes()
    (project / "src/main.rs").write_bytes(source)
    shutil.copyfile(runtime / "rust-toolchain.toml", project / "rust-toolchain.toml")
    # Cargo only honors patches from the top-level consumer. Port the released workspace's
    # patches as Git dependencies on the same tag, including the CUDA graph ABI fix.
    workspace = tomllib.loads((runtime / "Cargo.toml").read_text(encoding="utf-8"))
    git_pin = f'git = "{ORIGIN}", tag = "{tag}"'
    package = f"{family}-release-consumer"
    manifest = ["[package]", f'name = "{package}"', 'version = "0.0.0"',
                'edition = "2021"', "", "[features]", "strict-tool-completion = []"]
    if strict:
        manifest.append('default = ["strict-tool-completion"]')
    manifest += ["", "[dependencies]",
                f'runtime = {{ package = "{bundle}", {git_pin}, default-features = false }}',
                'serde_json = "1"']
    if args.backend == "mlx":
        mlx_probe = workspace["workspace"]["dependencies"]["mlx-rs"]
        # Reuse the linked MLX dependency solely to observe the live stream in the consumer.
        fields = ", ".join(f"{key} = {json.dumps(mlx_probe[key])}" for key in ("package", "git", "rev"))
        manifest.append(f"mlx_probe = {{ {fields} }}")
    elif glimmer:
        # Observe the CUDA context during generation using the same driver as the runtime.
        manifest.append('cudarc = { version = "=0.19.8", default-features = false, '
                        'features = ["std","driver","cuda-version-from-build-system","dynamic-linking"] }')
    patches = workspace["patch"]
    names = set()
    for packages in patches.values():
        for name, patch in packages.items():
            if name in names or set(patch) != {"path"}:
                raise ValueError(f"unsupported upstream patch declaration for {name}")
            names.add(name)
    write_consumer_manifest(project, manifest, patches, git_pin, set())
    resolution = None
    if args.preflight:
        metadata = json.loads(command("cargo", "metadata", "--format-version", "1", "--no-deps", cwd=project))
    else:
        metadata, resolution = resolve_consumer(project, manifest, patches, git_pin, bundle, args.backend, target,
                                                f"git+{ORIGIN}?tag={tag}#{commit}")
        if glimmer:
            glimmer_release.verify_graph(metadata, args.backend, f"git+{ORIGIN}?tag={tag}#{commit}")
        write_json(args.output / "cargo-metadata.json", metadata)
    [consumer] = [pkg for pkg in metadata["packages"] if pkg["name"] == package]
    [dependency] = [dep for dep in consumer["dependencies"] if dep["rename"] == "runtime"]
    if (dependency["name"], dependency["uses_default_features"], dependency["features"]) != (bundle, False, []):
        raise ValueError("consumer did not request the LLM-only runtime bundle")
    write_json(args.output / "plan.json", {
        "runtime": {"commit": commit, "tag": tag, "bundle": bundle, "target": target,
                    "default_features": False, "source_bundle": release},
        "proof_mode": args.proof_mode, "consumer_source_sha256": sha256(source),
        "proof_workflow": proof, "cargo_resolution": resolution,
        "official_manifest_sha256": sha256(repo_manifest),
        "snapshots": snapshots,
        **({"family": family, "sealed_files": {name: sha256(data) for name, data in sealed.items()}} if glimmer else {}),
        "metadata_only": args.preflight,
    })
    if glimmer and not args.preflight:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print("glimmer_plan_sha256=" + sha256((args.output / "plan.json").read_bytes()), file=stream)
    print(f"Generated {project / 'Cargo.toml'} ({'metadata-only' if args.preflight else commit})")


def verified_snapshot(build: dict, receipt: dict, tier: str) -> Path:
    pin = {key: build[key] for key in ("repository", "revision", "subfolder")}
    if receipt["status"] != "hub_content_verified" or any(receipt[key] != value for key, value in pin.items()):
        raise ValueError("staged model verification is bound to a different Hub revision")
    snapshot = Path(receipt["path"])
    rows = {row["path"]: row for row in receipt["files"]}
    expected = {row["path"]: row for row in build["files"]}
    if rows.keys() != expected.keys():
        raise ValueError("the verified snapshot does not contain the exact release manifest file set")
    base = snapshot.parent if build["subfolder"] else snapshot
    for path, row in expected.items():
        actual = rows[path]
        if row["size"] != actual["bytes"]:
            raise ValueError(f"manifest size mismatch: {path}")
        # LFS digests were verified by the stager. Its small Git files were checked by
        # Git blob SHA-1, so verify the release manifest's SHA-256 for those here.
        digest = actual["digest"] if actual["kind"] == "lfs_sha256" else sha256((base / path).read_bytes())
        if digest != row["sha256"]:
            raise ValueError(f"manifest digest mismatch: {path}")
    if build["subfolder"]:
        source = json.loads((snapshot / "SOURCE_REVISION.json").read_bytes())
        if (source["source_repo"], source["source_revision"], source["tier"]) != (OFFICIAL["repository"], OFFICIAL["revision"], tier):
            raise ValueError(f"snapshot provenance does not identify the official {tier} source")
    return snapshot


def verify_model_receipt(model: dict, tier: str, *, strict: bool) -> None:
    if model["passed"] is not True or model["tier"] != tier:
        raise ValueError(f"the {tier} release consumer did not pass")
    if strict and tier == "q4":
        turns = model["conversation"]
        if any(turns[name].get("tool_completion") != "complete"
               for name in ("call_reply", "tool_reply", "follow_up_reply")):
            raise ValueError("the q4 candidate receipt did not prove strict tool completion")


def run_tier(backend: str, tier: str, build: dict, binary: Path, output: Path, *, strict: bool,
             glimmer_root: Path | None = None) -> dict:
    from scripts.ci import stage_pinned_hub_snapshots as staging
    from scripts.release import qwen4_acceptance as acceptance

    output.mkdir()
    hub = staging.hub_root(dict(os.environ))
    pin = {key: build[key] for key in ("repository", "revision", "subfolder")}
    base = staging.snapshot_dir(hub, pin["repository"], pin["revision"])
    names = sorted(row["path"] for row in build["files"])
    # Authenticate after Cargo has built. Capture the identity inside the stager's
    # own before/after check so it cannot drift between staging and the model run.
    authenticated = None

    def verify(repository, revision, snapshot, files):
        nonlocal authenticated
        result = staging.verify_pinned_hub_files(repository, revision, snapshot, files)
        authenticated = staging.snapshot_versions(snapshot, files)
        return result

    receipt = staging.stage({SLOT: pin}, hub, verify=verify)[SLOT]
    if authenticated is None or staging.snapshot_versions(base, names) != authenticated:
        raise ValueError(f"the {tier} shared-cache file identity changed after authentication")
    snapshot = verified_snapshot(build, receipt, tier)
    write_json(output / "hub-snapshot-receipt.json", receipt)
    model_path = output / "model.json"
    if glimmer_root is not None:
        from scripts.release import glimmer_release
        invocation = glimmer_release.invocation(glimmer_root, binary, snapshot, build, model_path)
    else:
        invocation = [str(binary), str(snapshot), build["provider"], tier, str(model_path)]
    try:
        weight_bytes = acceptance.weight_bytes(snapshot)
        if backend == "candle":
            os.environ["CANDLE_LLM_DEVICE"] = "auto"
            result = acceptance.run_on_card("consumer-run", invocation, output, weight_bytes + 8 * acceptance.GIB, 60, 30)
            if result["returncode"]:
                raise ValueError(f"CUDA release consumer failed for {tier}")
            hardware = {"device": result["device"], "windows_process_memory": result["windows_memory"]}
            if not (result["windows_memory"].get("samples", 0) > 0
                    and result["windows_memory"].get("dedicated_peak_bytes", 0) > 0):
                raise ValueError(f"CUDA released runtime lacked a dedicated GPU memory observation for {tier}")
        else:
            hw = json.loads(command("system_profiler", "SPHardwareDataType", "-json"))["SPHardwareDataType"][0]
            hardware = {key: hw[key] for key in ("chip_type", "machine_model", "physical_memory")}
            cap = -(-weight_bytes // acceptance.GIB) + acceptance.MLX_MARGIN_GIB
            launcher = [sys.executable, "-I", str(ROOT / "scripts/ci/inference_metal_launcher.py"), "--wait-seconds", "900", "--"]
            guard = [sys.executable, "-I", str(ROOT / "scripts/ci/mlx_tree_guard.py"), str(cap), "1800", "--"]
            log_path = output / "consumer-run.log"
            with log_path.open("wb") as log:
                result = subprocess.run([*launcher, *guard, *invocation], stdout=log, stderr=subprocess.STDOUT)
            print(log_path.read_text(encoding="utf-8", errors="replace"), flush=True)
            result.check_returncode()
            hardware["guard"] = acceptance.speculative_bench_campaign.guard_summary(log_path)
            if not hardware["guard"]:
                raise ValueError(f"MLX released runtime lacked the expected process guard record for {tier}")
        model = json.loads(model_path.read_bytes())
        if glimmer_root is not None:
            glimmer_release.verify_model_receipt(model, build, hardware)
        else:
            verify_model_receipt(model, tier, strict=strict)
    finally:
        if staging.snapshot_versions(base, names) != authenticated:
            raise ValueError(f"the {tier} shared-cache file identity changed during the release proof")
    return {"snapshot": build, "hardware": hardware, "model": model, "cache_identity_stable": True}


def run(args: argparse.Namespace) -> None:
    output = args.output
    data = (output / "plan.json").read_bytes()
    plan = json.loads(data)
    family = getattr(args, "family", "qwen4")
    glimmer = family == "glimmer"
    if plan.get("family", "qwen4") != family:
        raise ValueError("consumer family changed")
    if glimmer:
        from scripts.release import glimmer_release
        if sha256(data) != os.environ.get("GLIMMER_PLAN_SHA256"):
            raise ValueError("Glimmer proof plan changed after verification")
        glimmer_release.check_seals(args.runtime_source, plan)
    if plan["metadata_only"]:
        raise ValueError("a metadata-only preflight cannot run acceptance")
    if plan["proof_workflow"] != proof_workflow():
        raise ValueError("consumer plan came from a different proof workflow run")
    runtime = plan["runtime"]
    if plan["proof_mode"] != args.proof_mode or (args.tag is not None and runtime["tag"] != args.tag):
        raise ValueError("consumer plan came from a different runtime tag or proof mode")
    project = output / "consumer"
    resolution = plan["cargo_resolution"]
    if any(sha256((project / name).read_bytes()) != resolution[digest] for name, digest in
           (("Cargo.toml", "manifest_sha256"), ("Cargo.lock", "lock_sha256"))):
        raise ValueError("consumer manifest or lock changed after the verified Cargo resolution")
    if sha256((project / "src/main.rs").read_bytes()) != plan["consumer_source_sha256"]:
        raise ValueError("consumer source changed after preparation")
    target = Path(os.environ["DEV_HOST_BUILD_SLOT"]) if args.backend == "candle" else output / "build"
    triple = TARGETS[args.backend][1]
    if runtime["target"] != triple:
        raise ValueError("prepared runtime platform does not match this proof")
    # dev-host: allow-path the Windows target is the existing managed slot for this runner checkout; MLX owns its proof directory.
    build_env = None
    if glimmer and args.backend == "mlx":
        target = Path(os.environ["CARGO_TARGET_DIR"])
        from scripts.release.glimmer_q8 import mlx_environment
        build_env = mlx_environment(os.environ, output)
        for key in ("PMETAL_MLX_PREBUILT_DIR", "PMETAL_METALLIB_PATH"):
            if key in build_env:
                os.environ[key] = build_env[key]
            else:
                os.environ.pop(key, None)
    subprocess.run(["cargo", "build", "--locked", "--release", "--target", triple, "--target-dir", str(target)],
                   cwd=project, check=True, env=build_env)
    binary = target / triple / "release" / (family + "-release-consumer" + (".exe" if os.name == "nt" else ""))
    if glimmer:
        binary_sha = glimmer_release.file_sha(binary)
    shutil.copyfile(project / "Cargo.lock", output / "consumer-Cargo.lock")
    shutil.copyfile(project / "Cargo.toml", output / "consumer-Cargo.toml")
    # Each process unloads before the next tier can claim a GPU or stage a model.
    strict = args.proof_mode == "candidate"
    proofs = {tier: run_tier(args.backend, tier, plan["snapshots"][tier], binary, output / tier,
                             strict=strict, glimmer_root=args.runtime_source if glimmer else None)
              for tier in (("q8", "int4") if glimmer else TIERS)}
    if glimmer:
        glimmer_release.check_seals(args.runtime_source, plan)
        if glimmer_release.file_sha(binary) != binary_sha:
            raise ValueError("Glimmer consumer changed while running")
    item = "SW-7607" if glimmer else ("SW-7462" if strict else "SW-7390")
    write_json(output / "acceptance.json", {"schema_version": 1, "item": item,
               **({"family": args.family, "sealed_files": plan["sealed_files"],
                   "binary_sha256": binary_sha} if glimmer else {}),
               "passed": True, "proof_mode": args.proof_mode, "runtime": runtime,
               "consumer_source_sha256": plan["consumer_source_sha256"],
               "official_manifest_sha256": plan["official_manifest_sha256"],
               "proof_workflow": plan["proof_workflow"], "cargo_resolution": resolution,
               "github_run_id": os.environ["GITHUB_RUN_ID"], "github_run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
               "runner": os.environ["RUNNER_NAME"], "proofs": proofs})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--backend", required=True, choices=TARGETS)
    parser.add_argument("--family", choices=("qwen4", "glimmer"), default="qwen4")
    parser.add_argument("--output", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--tag")
    parser.add_argument("--proof-mode", choices=("final", "candidate"), default="final")
    parser.add_argument("--runtime-source", type=lambda path: Path(path).resolve(), default=ROOT)
    parser.add_argument("--preflight", action="store_true", help="generate and validate Cargo metadata without fetching or executing the runtime")
    args = parser.parse_args()
    try:
        (prepare if args.action == "prepare" else run)(args)
    except (KeyError, OSError, RuntimeError, ValueError, tarfile.TarError, zipfile.BadZipFile, subprocess.SubprocessError) as exc:
        print(f"{args.family} release consumer: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
