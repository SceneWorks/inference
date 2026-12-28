"""The build inputs of a native proof binary (section 10.2 of the v3 pass rules). Synthetic files only, no compiler."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_native_misses as misses, glimmer_pass_rules_build as build

ROOT = Path(__file__).resolve().parents[2]
V3 = dict(pass_rules=dict(input="first", limits=None), backend="candle-cuda")
SERDE, MLX = "registry/src/index-1/serde-1.0", "git/checkouts/mlx-2f/{revision}"
# Outside the checkout: the compiler lists only the .rs files, and a git package counts with its whole checkout.
CARGO = {f"{SERDE}/src/lib.rs": "serde", f"{SERDE}/src/fast.cpp": "c++", f"{SERDE}/cuda/add.cu": "cuda",
         f"{MLX}/mlx-sys/src/lib.rs": "mlx", f"{MLX}/mlx/ops.metal": "metal"}
KERNEL, VENDORED, DATA = "crates/kernels/src/attention.cu", "vendor/regex/src/lib.rs", "release/evidence.json"
COMMAND = ["cargo", "test", "--locked", "--release", "-p", "proof", "--features", "cuda"]


class Job:
    """One job: a checkout, a build folder and an environment of its own."""

    def __init__(self, parent, name, **changes):
        self.root, self.slot = parent / name / f"src-{name}", parent / name / "slot"
        self.files = {"Cargo.toml": "[workspace]", "Cargo.lock": "lock", "rust-toolchain.toml": "1.96", ".cargo/config.toml": "",
                      "crates/proof/src/lib.rs": "proof", "crates/proof/build.rs": "build", KERNEL: "kernel", VENDORED: "regex",
                      DATA: "data", "docs/other.md": "text", **changes.get("files", {})}
        for file, text in self.files.items():
            (self.root / file).parent.mkdir(parents=True, exist_ok=True)
            (self.root / file).write_text(text, encoding="utf-8")
        for args in (["init", "-q"], ["add", "."]):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)
        for file in changes.get("untracked", ()):
            (self.root / file).write_text("untracked", encoding="utf-8")
        self.home, self.std = parent / name / f"home-{name}", parent / name / "std.rs"
        self.revision = changes.get("revision", "11d0ff7")
        for file, text in {**CARGO, "registry/src/index-1/unused-1.0/lib.rs": name, **changes.get("cargo", {})}.items():
            file = self.home / file.format(revision=self.revision)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
        self.std.write_text(changes.get("std", "std"), encoding="utf-8")
        self.slot.mkdir()
        self.env = dict(PATH="", CARGO_TARGET_DIR=str(self.slot), RUNNER_TEMP=str(parent / name / "temp"),
                        INCLUDE=str(self.root / "include"), GITHUB_RUN_ID=name, CARGO_HOME=str(self.home), HOME=str(parent / name), CARGO_REGISTRY_TOKEN=name,
                        **dict(dict(CUDA_COMPUTE_CAP="80"), **changes.get("env", {})))
        self.features, self.profile = changes.get("features", ["cuda"]), changes.get("profile", dict(opt_level="3"))
        self.fresh, self.nvcc = changes.get("fresh", False), changes.get("nvcc", "nvcc 13.0")
        self.rustc, self.command = changes.get("rustc", "rustc 1.96"), changes.get("command", COMMAND)
        build.prepare(V3, self.env)

    def record(self, request=V3):
        deps = Path(self.env["CARGO_TARGET_DIR"]) / "release/deps"
        deps.mkdir(parents=True, exist_ok=True)
        crate, mlx = self.home / SERDE, self.home / MLX.format(revision=self.revision) / "mlx-sys"
        (deps / "proof-1.d").write_text(
            f"{deps}/proof: crates/proof/src/lib.rs\n\ncrates/proof/src/lib.rs:\ncrates/proof/src/../../../{DATA}:\n"
            f"{deps.parent}/build/out/ptx.rs:\n{crate}/src/lib.rs:\n{mlx}/src/lib.rs:\n{self.std}:\n\n"
            f"# env-dep:CARGO_MANIFEST_DIR={self.root}/crates/proof\n# env-dep:MLX={mlx}\n"
            f"# env-dep:OUT_DIR={deps}/{self.root.name}\n", encoding="utf-8")
        package = f"path+file://{self.root}/crates/proof#0.1.0"
        others = [(package, crate), ("git+https://host/mlx?rev=11d0ff7c#11d0ff7c", mlx)]
        lines = [dict(reason="compiler-artifact", package_id=package, manifest_path=f"{self.root}/crates/proof/Cargo.toml", features=self.features, profile=self.profile, fresh=self.fresh,
                      target=dict(kind=["lib"], name="proof", crate_types=["lib"], src_path=str(self.root))),
                 *(dict(reason="compiler-artifact", package_id=name, manifest_path=f"{folder}/Cargo.toml", features=[], profile={}, fresh=False,
                        target=dict(kind=["lib"], name="dependency", crate_types=["lib"])) for name, folder in others),
                 dict(reason="build-script-executed", package_id=package, linked_libs=["moe"], cfgs=[], out_dir=str(deps))]
        answers = dict(nvcc=self.nvcc, rustc=self.rustc)
        with patch.object(build, "version", side_effect=lambda argv, root, env, banner=None: answers.get(Path(argv[0]).name, "19.4")):
            return build.record(request, self.command, {},
                                "proof: test\n" + "\n".join(map(json.dumps, lines)), self.root, self.env)


class BuildInputs(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.parent = Path(temporary.name).resolve()

    def against(self, **changes):
        first = Job(self.parent, "one")
        return build.differences(first.record(), Job(self.parent, "two", **changes).record())

    def test_another_build_folder_is_accepted(self):
        self.assertEqual(self.against(), [])

    def test_every_changed_input_is_refused(self):
        cases = [
            ("a kernel", dict(files={KERNEL: "other"}), "sources"),
            ("a new kernel header", dict(files={"crates/kernels/src/new.cuh": "x"}), "sources"),
            ("an untracked kernel header", dict(untracked=["crates/kernels/src/local.cuh"]), "sources"),
            ("a build script", dict(files={"crates/proof/build.rs": "other"}), "sources"),
            ("a vendored crate", dict(files={VENDORED: "other"}), "sources"),
            ("included data outside the crates", dict(files={DATA: "other"}), "sources"),
            ("a Rust file of a registry crate", dict(cargo={f"{SERDE}/src/lib.rs": "other"}), "dependencies"),
            ("a C++ file of a registry crate", dict(cargo={f"{SERDE}/src/fast.cpp": "other"}), "dependencies"),
            ("a CUDA file of a registry crate", dict(cargo={f"{SERDE}/cuda/add.cu": "other"}), "dependencies"),
            ("a new header of a registry crate", dict(cargo={f"{SERDE}/cuda/add.cuh": "new"}), "dependencies"),
            ("a kernel beside a git package", dict(cargo={f"{MLX}/mlx/ops.metal": "other"}), "dependencies"),
            ("a compiled file of no package", dict(std="other"), "dependencies"),
            ("the lock file", dict(files={"Cargo.lock": "other"}), "cargo_lock"),
            ("nvcc", dict(nvcc="nvcc 13.1"), r"toolchain \(nvcc\)"),
            ("rustc", dict(rustc="rustc 1.97"), r"toolchain \(rustc\)"),
            ("a feature", dict(features=["cuda", "extra"]), "units"),
            ("the profile", dict(profile=dict(opt_level="2")), "units"),
            ("the command", dict(command=[*COMMAND, "--target", "x"]), "command"),
            ("a variable", dict(env=dict(RUSTFLAGS="-Ctarget-cpu=native")), r"environment \(RUSTFLAGS\)"),
            ("another value of a variable", dict(env=dict(CUDA_COMPUTE_CAP="90")), r"environment \(CUDA_COMPUTE_CAP\)"),
            ("another folder of headers", dict(env=dict(CPATH="/other")), r"environment \(CPATH\)"),
        ]
        for name, changes, reason in cases:
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                self.parent = Path(folder).resolve()
                self.assertRegex("; ".join(self.against(**changes)), "changed: " + reason)

    def test_files_that_nothing_compiles_do_not_count(self):
        self.assertEqual(self.against(files={"docs/other.md": "other", build.inputs.PERMISSION: "{}"}), [])

    def test_git_data_and_a_shorter_revision_folder_do_not_count(self):
        self.assertEqual(self.against(revision="11d0ff7c", cargo={f"{MLX}/.git/index": "other"}), [])

    def test_a_missing_package_folder_is_not_recorded(self):
        with self.assertRaises(FileNotFoundError):
            build.contents(self.parent / "gone")
        (self.parent / "empty/.git").mkdir(parents=True)
        (self.parent / "empty/.git/index").touch()
        with self.assertRaisesRegex(ValueError, "source folder is empty"):
            build.contents(self.parent / "empty")

    def test_a_file_that_cannot_be_read_is_never_left_out(self):
        folder = self.parent / "package"
        (folder / "src").mkdir(parents=True)
        (folder / "src/a.h").write_text("a", encoding="utf-8")
        long = folder / "src/long.h"
        long.write_text("b", encoding="utf-8")
        # A git submodule has a .git file instead of a folder.
        (folder / ".git").write_text("gitdir: elsewhere", encoding="utf-8")
        self.assertEqual({path.name for path in build.contents(folder)}, {"a.h", "long.h"})
        # Windows says this of a path over 260 characters.
        plain = {name: getattr(Path, name) for name in ("is_file", "is_dir")}
        for name in plain:
            self.enterContext(patch.object(Path, name, lambda path, name=name: path != long and plain[name](path)))
        with self.assertRaisesRegex(ValueError, "neither a readable file nor a folder"):
            build.contents(folder)

    def test_links_count_only_when_their_target_is_hashed(self):
        folder = self.parent / "package"
        (folder / "src").mkdir(parents=True)
        (folder / "src/a.h").write_text("a", encoding="utf-8")
        (folder / "same").symlink_to(folder / "src", target_is_directory=True)
        self.assertEqual(len(build.contents(folder)), 1)
        (self.parent / "outside").mkdir()
        (folder / "other").symlink_to(self.parent / "outside", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "neither a readable file nor a folder"):
            build.contents(folder)

    def test_a_folder_that_cannot_be_listed_is_never_left_out(self):
        walk = build.os.walk

        def broken(folder, onerror):
            onerror(PermissionError("denied"))
            yield from walk(folder)

        with patch.object(build.os, "walk", broken), self.assertRaises(PermissionError):
            build.contents(self.parent)

    def test_downloaded_sources_count(self):
        def job(name, unit, text="fmt", extra=()):
            made = Job(self.parent, name)
            place = Path(made.env["CARGO_TARGET_DIR"]) / f"release/build/mlx-sys-{unit}/out/build/_deps"
            for file, content in (("fmt-src/fmt.h", text), ("pmetal-1/mlx-src/ops.metal", "mlx"), ("fmt-build/log", name), ("fmt-src/.git/index", name), *extra):
                (place / file).parent.mkdir(parents=True, exist_ok=True)
                (place / file).write_text(content, encoding="utf-8")
            return made.record()

        first = job("one", "a1")
        self.assertEqual(build.differences(first, job("two", "b2")), [])
        for name, changes in (("three", dict(text="other")), ("four", dict(extra=[("pmetal-1/mlx-src/ops.metal", "other")]))):
            self.assertEqual(build.differences(first, job(name, "a1", **changes)), ["the build inputs changed: dependencies"])
        empty = Job(self.parent, "five")
        (Path(empty.env["CARGO_TARGET_DIR"]) / "release/build/mlx-sys-a1/out/build/_deps/fmt-build").mkdir(parents=True)
        self.assertEqual(empty.record(), dict(error="ValueError"))

    def test_the_host_is_recorded_beside_the_inputs_and_never_compared(self):
        records = []
        for name, driver in (("one", "1"), ("two", "2")):
            folders = [self.parent / f"{name}-{part}" for part in ("first", "second")]
            for folder in folders:
                folder.mkdir()
                (folder / "cublas64_13.dll").write_text(folder.name, encoding="utf-8")
            (folders[0] / "other.dll").touch()
            answers = {"cmd": "Windows " + name, "nvidia-smi": "card, " + driver}
            path = build.os.pathsep.join(["/missing", *map(str, folders)])
            with patch.object(build, "version", side_effect=lambda argv, root, env: answers[argv[0]]):
                found = build.host("candle-cuda", ROOT, dict(PATH=path))
            self.assertEqual(found, dict(system="Windows " + name, gpu="card, " + driver,
                                         libraries={"cublas64_13.dll": build.sha(f"{name}-first".encode())}))
            records.append(dict(Job(self.parent, name).record(), host=found))
        self.assertEqual(build.differences(*records), [])
        with patch.object(build, "version", side_effect=OSError):
            self.assertEqual(build.host("mlx", ROOT, {}), dict(error="OSError"))

    def test_a_compiled_permission_file_would_count(self):
        root = Job(self.parent, "one", files={build.inputs.PERMISSION: "{}"}).root
        self.assertNotEqual(build.sources(root, set()), build.sources(root, {build.inputs.PERMISSION}))

    def test_reused_or_unrecorded_builds_are_refused(self):
        self.assertRegex(self.against(fresh=True)[0], "second run reused earlier build output: path.crates/proof")
        good = Job(self.parent, "three").record()
        for bad in (None, {}, dict(error="OSError"), {key: value for key, value in good.items() if key != "units"}):
            self.assertRegex(build.differences(good, bad)[0], "second run are not recorded")
            self.assertRegex(build.differences(bad, good)[0], "first run are not recorded")

    def test_an_unidentified_compiler_is_refused(self):
        self.assertEqual(self.against(nvcc="absent"), ["the second run does not identify its compilers: nvcc"])

    def test_an_outside_folder_of_kernel_objects_is_refused(self):
        self.assertRegex(self.against(env={build.OBJECTS: "/objects"})[0], "second run reused earlier build output: CANDLE_FLASH")

    def test_a_failed_record_keeps_the_run_but_never_confirms_it(self):
        job = Job(self.parent, "one")
        job.env["CARGO_TARGET_DIR"] = str(job.slot)
        self.assertEqual(job.record(), dict(error="ValueError"))

    def test_prebuilt_libraries_and_outer_cargo_configuration_count(self):
        records = []
        for name, text in (("one", "a"), ("two", "b")):
            library = self.parent / f"{name}-lib"
            library.mkdir()
            (library / "libmlx.a").write_text(text, encoding="utf-8")
            records.append(Job(self.parent, name, env=dict(PMETAL_MLX_PREBUILT_DIR=str(library)), cargo={"config.toml": text}).record())
        self.assertEqual(build.differences(*records), ["the build inputs changed: cargo_configuration",
                                                       "the build inputs changed: prebuilt (PMETAL_MLX_PREBUILT_DIR)"])

    def test_the_record_holds_no_path_and_no_secret(self):
        text = json.dumps(Job(self.parent, "one").record())
        self.assertNotIn(str(self.parent), text)
        self.assertNotIn("TOKEN", text)

    def test_only_a_v3_run_gets_an_emptied_folder(self):
        env = dict(CARGO_TARGET_DIR=str(self.parent))
        (self.parent / build.FOLDER).mkdir()
        (self.parent / build.FOLDER / "old.o").touch()
        (self.parent / "kept.o").touch()
        build.prepare({}, env)
        self.assertEqual(env, dict(CARGO_TARGET_DIR=str(self.parent)))
        self.assertIsNone(build.record({}, [], {}, "", self.parent, env))
        build.prepare(V3, env)
        self.assertEqual((env["CARGO_TARGET_DIR"], list((self.parent / build.FOLDER).iterdir())), (str(self.parent / build.FOLDER), []))
        self.assertTrue((self.parent / "kept.o").exists())

    def test_a_real_tool_answer_and_a_missing_tool(self):
        env = dict(PATH=str(self.parent))
        self.assertEqual(build.version(["nvcc", "--version"], ROOT, env), "absent")
        done = SimpleNamespace(returncode=0, stdout=f"metal 1\nbuilt in {ROOT}\nInstalledDir: /mnt/x1\n", stderr="os: 27.2")
        with patch.object(build.shutil, "which", return_value="nvcc"), patch.object(build.subprocess, "run", return_value=done):
            self.assertEqual(build.version(["nvcc"], ROOT, env), "metal 1\nbuilt in <checkout>")
            done.returncode = 1
            self.assertEqual(build.version(["nvcc"], ROOT, env), "unusable")
            # cl prints its version and then complains that no file was given.
            self.assertEqual(build.version(["cl"], ROOT, env, banner=r"Version \d"), "unusable")
            done.stderr = "Compiler Version 19.44.1 for x64"
            self.assertEqual(build.version(["cl"], ROOT, env, banner=r"Version \d"), "metal 1\nbuilt in <checkout>\nCompiler Version 19.44.1 for x64")

    def test_only_build_relevant_variables_count(self):
        for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_PROFILE_RELEASE_LTO", "CC", "CC_x86_64-pc-windows-msvc", "CFLAGS", "CL",
                     "INCLUDE", "LIB", "CUDA_PATH", "CUDA_COMPUTE_CAP", "NVCC", "NVCC_CCBIN", "MACOSX_DEPLOYMENT_TARGET", "SDKROOT",
                     "VCToolsVersion", "WindowsSDKVersion"):
            self.assertTrue(build.RELEVANT.fullmatch(name) and not build.IRRELEVANT.fullmatch(name), name)
        for name in ("CARGO_TARGET_DIR", "CUDA_VISIBLE_DEVICES", "GITHUB_RUN_ID", "RUNNER_TEMP", "PATH", "HOSTNAME", "CLIENT", "LIBRARIAN"):
            self.assertFalse(build.RELEVANT.fullmatch(name) and not build.IRRELEVANT.fullmatch(name), name)

    def test_a_retained_run_carries_its_record(self):
        rows, folder = self.parent / "rows", self.parent / "kept"
        rows.mkdir()
        (rows / "native.json").write_text('{"generation": {}, "rows": {}}', encoding="utf-8")
        error = ValueError("refused")
        error.limit_misses = []
        document = dict(request=dict(selection="glimmer-draft-native", source_sha="a" * 40))
        misses.retain(error, folder, rows, document, 7, 1, executable_sha256="e" * 64, build_inputs=dict(sources="x"))
        self.assertEqual(json.loads((folder / "misses.json").read_text(encoding="utf-8"))["build_inputs"], dict(sources="x"))

    def test_both_controllers_empty_the_folder_before_they_choose_the_compiler(self):
        for name in ("glimmer_native", "glimmer_native_training"):
            text = (ROOT / f"scripts/ci/{name}.py").read_text(encoding="utf-8")
            text = text[text.index("def execute("):]
            order = [text.index(part) for part in ("build.prepare(", "native.verified_toolchain(", "native.prepare_build(",
                                                   "native.verify_discovery(", "build.record(", "build_inputs=build_inputs")]
            self.assertEqual(order, sorted(order), name)


if __name__ == "__main__":
    unittest.main()
