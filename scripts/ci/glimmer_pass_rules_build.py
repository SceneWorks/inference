"""The recorded build inputs of one native proof binary (SW-7687). Equal records mean equal recorded inputs, not equal binaries.

The hash of a binary cannot show that: every job builds in its own folder, and that path is compiled into the binary.
Section 10.2 of crates/llm/testdata/glimmer/pass_rules_v3.md therefore compares what went into the build. The record holds
hashes and version texts, never a path or a value of the environment.

A run with v3 pass rules builds in an emptied folder of its slot. cudaforge reuses kernel objects of an earlier build
without looking at the version of nvcc, so an old folder could hide another compiler.

`host` names the system, card, driver and CUDA libraries of the run. It explains a result and is no build input, so nothing compares it.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import traceback

from scripts.ci import glimmer_second_inputs as inputs
from scripts.ci.model_inference_proofs import SENSITIVE_ENVIRONMENT, unlinked_path

FOLDER = "glimmer-pass-rules-build"
KEYS = {"sources", "dependencies", "cargo_lock", "cargo_configuration", "toolchain", "command", "units", "environment",
        "compiled_environment", "prebuilt", "reused"}
HOST = "host"
# Everything below these paths counts, compiled or not. cargo names the other compiled files, such as release/*.json.
ROOTS = ("crates", "vendor", ".cargo", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml")
# The second training run reads the owner's permission while it runs, and both controllers check it. It counts only if something compiles it.
NOT_COMPILED = {inputs.PERMISSION}
PREBUILT = ("PMETAL_MLX_PREBUILT_DIR", "PMETAL_METALLIB_PATH", "CANDLE_FLASH_ATTN_PREBUILT_DIR")
# A folder of kernel objects that outlives the job. Nothing says which compiler made them.
OBJECTS = "CANDLE_FLASH_ATTN_BUILD_DIR"
UNKNOWN = ("absent", "unusable")
CUDA_LIBRARY = re.compile(r"(nvcuda|cudart|cublas|cublasLt|cudnn|cufft|cusolver|cusparse|curand|nvJitLink|nvrtc)[^\\/]*\.dll", re.I)
RELEVANT = re.compile(
    r"(CARGO|CC|CXX|AR|LD|CFLAGS|CXXFLAGS|CPPFLAGS|LDFLAGS|ARFLAGS|RANLIB|NVCC|CUDA|CUDAFORGE|CUTLASS|CANDLE|MLX|PMETAL|METAL|CMAKE|"
    r"BINDGEN|LIBCLANG|CLANG|LLVM|PKG_CONFIG|INCLUDE|EXTERNAL_INCLUDE|LIB|LIBPATH|LIBRARY_PATH|CPATH|C_INCLUDE_PATH|CPLUS_INCLUDE_PATH|"
    r"CL|_CL_|LINK|_LINK_|VSCMD|TARGET|HOST|MACOSX|SDKROOT|DEVELOPER|TOOLCHAINS)(_.*)?"
    r"|(RUST|VCTOOLS|VCINSTALL|VSINSTALL|VISUALSTUDIO|WINDOWSSDK|WINDOWSLIB|UCRT|UNIVERSALCRT).*", re.I)
# Locations, output settings and the choice of the card. The contents behind each location are recorded instead.
IRRELEVANT = re.compile(r"CARGO_TARGET_DIR|CARGO_HOME|CARGO_BUILD_JOBS|CARGO_(TERM|NET)_.*|RUSTUP_HOME|RUSTC|CARGO_BUILD_RUSTC|HOSTNAME|"
                        r"CUDA_VISIBLE_DEVICES|CUDA_DEVICE_ORDER|" + "|".join(PREBUILT), re.I)


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(request, env):
    """Give a run with v3 pass rules an empty build folder inside its slot. Other runs keep their slot."""
    if "pass_rules" not in request:
        return
    slot = Path(env["CARGO_TARGET_DIR"]).resolve(strict=True)
    folder = slot / FOLDER
    unlinked_path(folder, slot)
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    env["CARGO_TARGET_DIR"] = str(folder)


def neutral(text, root, env):
    """The same text without the folders of this job, this runner and this user."""
    places = dict(build=env.get("CARGO_TARGET_DIR"), checkout=str(root), temp=env.get("RUNNER_TEMP"), cargo=str(cargo_home(env)),
                  home=env.get("USERPROFILE") or env.get("HOME"))
    for name, place in sorted(places.items(), key=lambda item: -len(item[1] or "")):
        if place and Path(place).is_absolute():
            text = re.sub(r"[\\/]".join(map(re.escape, re.split(r"[\\/]", place))), lambda _: f"<{name}>", text, flags=re.I)
    # cargo shortens the revision to a length that depends on the clone. `units` holds the full one.
    return re.sub(r"(<cargo>[\\/]git[\\/]checkouts[\\/][^\\/]+[\\/])[0-9a-f]{4,40}(?![^\\/])", r"\1<revision>", text)


def cargo_home(env):
    return Path(env.get("CARGO_HOME") or Path(env.get("USERPROFILE") or env.get("HOME") or "") / ".cargo")


def dep_info(root, env):
    """({compiled file inside the checkout}, {compiled file outside it}, [environment read by the compiler]) from cargo's dep-info files."""
    folder, files, outside, names = Path(env["CARGO_TARGET_DIR"]), set(), set(), set()
    listed = sorted(folder.glob("*/deps/*.d"))
    if not listed:
        raise ValueError("cargo left no dep-info files")
    for path in listed:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# env-dep:"):
                name, _, value = line.removeprefix("# env-dep:").partition("=")
                if name != "OUT_DIR":
                    names.add(name + "=" + neutral(value.replace("\\\\", "\\"), root, env))
            elif line.endswith(":"):
                file = Path(os.path.normpath(root / line[:-1].replace("\\ ", " ")))
                if file.is_relative_to(folder):
                    continue
                if file.is_relative_to(root):
                    files.add(file.relative_to(root).as_posix())
                else:
                    outside.add(file)
    return files, outside, sorted(names)


def sources(root, compiled):
    """The hash of every source byte on this disk, together with its path."""
    listed = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--", *ROOTS], cwd=root).decode().split("\0")
    names = sorted(set(filter(None, listed)) - NOT_COMPILED | compiled)
    return sha([(name, sha((root / name).read_bytes())) for name in names])


def packages(discovery, root, env):
    """The folder of every built package outside the checkout. A git dependency counts with its whole checkout."""
    result = set()
    home = cargo_home(env)
    for line in discovery.splitlines():
        value = json.loads(line) if line.startswith("{") else {}
        if value.get("reason") == "compiler-artifact":
            folder = Path(os.path.normpath(value["manifest_path"])).parent
            if folder.is_relative_to(home):
                # registry/src/<index>/<package> or git/checkouts/<repository>/<revision>
                folder = home.joinpath(*folder.relative_to(home).parts[:4])
            if not folder.is_relative_to(root):
                result.add(folder)
    return result


def contents(folder):
    """{path: hash} of every file below a folder, without git data. An entry that cannot be read raises and is never left out.

    Windows calls a path of more than 260 characters neither a file nor a folder.
    """
    def fail(error):
        raise error

    result = {}
    for place, folders, files in os.walk(folder, onerror=fail):
        for name in {*folders, *files} - {".git"}:
            path = Path(place, name)
            if path.is_file():
                result[path] = sha(path.read_bytes())
            elif not path.is_dir() or path.is_symlink() and not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("an entry is neither a readable file nor a folder")
        folders[:] = [name for name in folders if name != ".git"]
    if not result:
        raise ValueError("a source folder is empty")
    return result


def downloads(env):
    """[(path below _deps, hash)] of what CMake downloaded into the build folder. A source build of MLX fetches MLX and its libraries."""
    result = set()
    for place in Path(env["CARGO_TARGET_DIR"]).glob("*/build/*/out/**/_deps"):
        folders = [path for pattern in ("*-src", "*/*-src") for path in place.glob(pattern) if path.is_dir()]
        if not folders:
            raise ValueError("a download folder has no sources")
        for folder in folders:
            result |= {(path.relative_to(place).as_posix(), found) for path, found in contents(folder).items()}
    return sorted(result)


def dependencies(compiled, folders, root, env):
    """The hash of every source byte outside the checkout. cargo does not list the C++, CUDA and Metal files of a package."""
    files = {path: sha(path.read_bytes()) for path in compiled}
    for folder in folders:
        files.update(contents(folder))
    return sha([sorted((neutral(str(path), root, env), found) for path, found in files.items()), downloads(env)])


def version(argv, root, env, banner=None):
    """What a tool says about itself. `differences` refuses a compiler that says nothing. A matching banner counts whatever the exit code."""
    found = shutil.which(argv[0], path=env.get("PATH"))
    if found is None:
        return UNKNOWN[0]
    done = subprocess.run([found, *argv[1:]], cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if done.returncode and not (banner and re.search(banner, done.stdout + done.stderr)):
        return UNKNOWN[1]
    # cargo names the system it runs on, and clang the folder it is mounted in.
    lines = (done.stdout + "\n" + done.stderr).splitlines()
    return neutral("\n".join(line for line in lines if line.strip() and not line.startswith(("os: ", "InstalledDir: "))), root, env)


def toolchain(backend, tools, root, env):
    result = dict(rustc=version(["rustc", "-vV"], root, env), cargo=version(["cargo", "--version", "--verbose"], root, env),
                  linker=(tools.get("native_linker") or {}).get("linker_sha256"))
    if backend == "candle-cuda":
        # Every place where a build script looks for nvcc.
        homes = [str(Path(env[name]) / "bin/nvcc") for name in ("CUDA_HOME", "CUDA_PATH") if env.get(name)]
        found = {version([name, "--version"], root, env) for name in (*filter(None, [env.get("NVCC")]), "nvcc", *homes)}
        result.update(nvcc="\n".join(sorted(found - set(UNKNOWN))) or UNKNOWN[0],
                      cl=version(["cl"], root, env, banner=r"Version \d+\.\d+"))
    else:
        settings = Path(env.get("SDKROOT") or root) / "SDKSettings.json"
        sdk = sha(settings.read_bytes()) if settings.is_file() else version(["xcrun", "--sdk", "macosx", "--show-sdk-version"], root, env)
        result.update(clang=version(["xcrun", "clang", "--version"], root, env), sdk=sdk, xcode=version(["xcodebuild", "-version"], root, env))
        if not env.get("PMETAL_MLX_PREBUILT_DIR"):
            result.update(metal=version(["xcrun", "metal", "--version"], root, env))
    return result


def units(discovery, root):
    """(what cargo built: every package, target, feature and profile; the packages it did not build in this job)."""
    built, reused = [], []
    place = re.compile(r"path\+file://.*?/" + re.escape(root.name) + "/")
    for line in discovery.splitlines():
        if not line.startswith("{"):
            continue
        value = json.loads(line)
        if value.get("reason") == "compiler-artifact":
            package, target = place.sub("path+", value["package_id"]), value["target"]
            built.append([package, target["kind"], target["name"], target["crate_types"], value["features"], value["profile"]])
            reused += [package] if value["fresh"] else []
        elif value.get("reason") == "build-script-executed":
            built.append([place.sub("path+", value["package_id"]), "build script", value["linked_libs"], value["cfgs"]])
    if not built:
        raise ValueError("cargo named no build unit")
    return sorted(built, key=json.dumps), sorted(set(reused))


def prebuilt(env):
    """The bytes of every library that the build links without compiling it."""
    result = {}
    for name in PREBUILT:
        if env.get(name):
            place = Path(env[name])
            files = {place: sha(place.read_bytes())} if place.is_file() else contents(place)
            result[name] = sha(sorted((path.relative_to(place).as_posix(), found) for path, found in files.items()))
    return result


def configuration(root, env):
    """cargo also reads the configuration of its home and of every folder above the checkout."""
    folders = [*(parent / ".cargo" for parent in root.parents), cargo_home(env)]
    return sorted({sha(path.read_bytes()) for folder in folders for path in (folder / "config.toml", folder / "config") if path.is_file()})


def host(backend, root, env):
    """The system, card, driver and CUDA libraries of the run. A failure to read them changes nothing else."""
    try:
        if backend != "candle-cuda":
            return dict(system=version(["sw_vers"], root, env), gpu=version(["sysctl", "-n", "hw.model", "machdep.cpu.brand_string"], root, env))
        libraries = {}
        for folder in filter(None, env.get("PATH", "").split(os.pathsep)):
            for path in sorted(Path(folder).glob("*")) if Path(folder).is_dir() else ():
                # The first one on the path counts.
                if CUDA_LIBRARY.fullmatch(path.name) and path.name.lower() not in libraries:
                    libraries[path.name.lower()] = sha(path.read_bytes())
        return dict(system=version(["cmd", "/c", "ver"], root, env), libraries=libraries,
                    gpu=version(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"], root, env))
    except Exception as error:
        return dict(error=type(error).__name__)


def record(request, command, tools, discovery, root, env):
    """The record of a run with v3 pass rules, or None. A failure to record never loses the run, but it cannot be confirmed."""
    if "pass_rules" not in request:
        return None
    try:
        root = Path(root).resolve()
        if Path(env["CARGO_TARGET_DIR"]).name != FOLDER:
            raise ValueError("the build folder was not emptied")
        compiled, outside, read = dep_info(root, env)
        built, reused = units(discovery, root)
        reused += [OBJECTS] if env.get(OBJECTS) else []
        names = sorted(name for name in env if RELEVANT.fullmatch(name) and not IRRELEVANT.fullmatch(name) and not SENSITIVE_ENVIRONMENT.search(name))
        return dict(sources=sources(root, compiled), dependencies=dependencies(outside, packages(discovery, root, env), root, env),
                    host=host(request["backend"], root, env), cargo_lock=sha((root / "Cargo.lock").read_bytes()),
                    cargo_configuration=configuration(root, env), toolchain=toolchain(request["backend"], tools, root, env),
                    command=command, units=sha(built), environment={name: sha(neutral(env[name], root, env)) for name in names},
                    compiled_environment=sha(read), prebuilt=prebuilt(env), reused=reused)
    except Exception as error:
        step = traceback.extract_tb(error.__traceback__)[-1]
        print(json.dumps(dict(build_inputs_not_recorded=type(error).__name__, step=f"{Path(step.filename).name}:{step.lineno}")), flush=True)
        return dict(error=type(error).__name__)


def differences(first, second):
    """Why two runs cannot be shown to come from the same build inputs. An empty list shows it."""
    problems = []
    for name, value in (("first", first), ("second", second)):
        if not isinstance(value, dict) or set(value) - {HOST} != KEYS:
            problems.append(f"the build inputs of the {name} run are not recorded")
        elif value["reused"]:
            problems.append(f"the {name} run reused earlier build output: {', '.join(value['reused'])}")
        elif unknown := sorted(tool for tool, text in value["toolchain"].items() if text in UNKNOWN):
            problems.append(f"the {name} run does not identify its compilers: {', '.join(unknown)}")
    if problems:
        return problems
    for key in sorted(KEYS):
        old, new = first[key], second[key]
        if old != new:
            inner = sorted(name for name in {*old, *new} if old.get(name) != new.get(name)) if isinstance(old, dict) else []
            problems.append(f"the build inputs changed: {key}" + (f" ({', '.join(inner)})" if inner else ""))
    return problems
