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
        self.slot.mkdir()
        self.env = dict(PATH="", CARGO_TARGET_DIR=str(self.slot), RUNNER_TEMP=str(parent / name / "temp"),
                        INCLUDE=str(self.root / "include"), GITHUB_RUN_ID=name, CARGO_REGISTRY_TOKEN=name,
                        **dict(dict(CUDA_COMPUTE_CAP="80"), **changes.get("env", {})))
        self.features, self.profile = changes.get("features", ["cuda"]), changes.get("profile", dict(opt_level="3"))
        self.fresh, self.nvcc = changes.get("fresh", False), changes.get("nvcc", "nvcc 13.0")
        self.rustc, self.command = changes.get("rustc", "rustc 1.96"), changes.get("command", COMMAND)
        build.prepare(V3, self.env)

    def record(self, request=V3):
        deps = Path(self.env["CARGO_TARGET_DIR"]) / "release/deps"
        deps.mkdir(parents=True, exist_ok=True)
        (deps / "proof-1.d").write_text(
            f"{deps}/proof: crates/proof/src/lib.rs\n\ncrates/proof/src/lib.rs:\ncrates/proof/src/../../../{DATA}:\n"
            f"{deps.parent}/build/out/ptx.rs:\n/registry/serde/lib.rs:\n\n# env-dep:CARGO_MANIFEST_DIR={self.root}/crates/proof\n"
            f"# env-dep:OUT_DIR={deps}/{self.root.name}\n", encoding="utf-8")
        package = f"path+file://{self.root}/crates/proof#0.1.0"
        lines = [dict(reason="compiler-artifact", package_id=package, features=self.features, profile=self.profile, fresh=self.fresh,
                      target=dict(kind=["lib"], name="proof", crate_types=["lib"], src_path=str(self.root))),
                 dict(reason="build-script-executed", package_id=package, linked_libs=["moe"], cfgs=[], out_dir=str(deps))]
        answers = dict(nvcc=self.nvcc, rustc=self.rustc)
        with patch.object(build, "version", side_effect=lambda argv, root, env: answers.get(Path(argv[0]).name, "19.4")):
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
            library, home = self.parent / f"{name}-lib", self.parent / f"{name}-home"
            for folder, file in ((library, "libmlx.a"), (home, "config.toml")):
                folder.mkdir()
                (folder / file).write_text(text, encoding="utf-8")
            records.append(Job(self.parent, name, env=dict(PMETAL_MLX_PREBUILT_DIR=str(library), CARGO_HOME=str(home))).record())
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
