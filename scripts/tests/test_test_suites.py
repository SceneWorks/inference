"""Exercise suite routing with synthetic libtest transcripts; never run a model."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.ci import test_suites as suites


class TestSuites(unittest.TestCase):
    def case(self, **changes):
        return {
            "package": "fixture",
            "kind": "lib",
            "target": "fixture",
            "test": "numerical::sweep",
            "source": "scripts/ci/test_suites.py",
            "platforms": [sys.platform],
            **changes,
        }

    def artifact(self, *, target="fixture", kind="lib", features=()):
        return {
            "reason": "compiler-artifact",
            "profile": {"test": True},
            "package_id": "fixture-id",
            "target": {"kind": [kind], "name": target, "src_path": str(suites.ROOT / "scripts/ci/test_suites.py")},
            "executable": "fixture-binary",
            "features": list(features),
        }

    def fake_run(self, calls, *, names=None, ignored=None, result=None, artifact=None):
        names = names or {"numerical::sweep", "contract::shape", "weights::external"}
        ignored = {"weights::external"} if ignored is None else ignored
        artifact = artifact or self.artifact()

        def run(command, timeout, **context):
            calls.append(command)
            self.assertGreater(timeout, 0)
            if command[0:2] == ["cargo", "metadata"]:
                return json.dumps({"target_directory": "/target", "packages": [{"id": "fixture-id", "name": "fixture", "manifest_path": str(suites.ROOT / "Cargo.toml"), "version": "0.0.0", "targets": [artifact["target"]]}]})
            if command[0] == "rustc":
                return "/rust/lib\n"
            if command[0:2] == ["cargo", "test"]:
                self.assertIn("--no-run", command)
                self.assertIn("--message-format=json", command)
                return json.dumps(artifact)
            if "--list" in command:
                self.assertEqual(context["cwd"], str(suites.ROOT))
                self.assertEqual(context["env"]["RUST_TEST_THREADS"], "1")
                selected = ignored if "--ignored" in command else names
                return "\n".join(f"{name}: test" for name in sorted(selected))
            if result:
                return result
            if "--exact" in command:
                return "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out;"
            return "test result: ok. 1 passed; 0 failed; 1 ignored; 0 measured; 1 filtered out;"

        return run

    def execute(self, mode="routine", *, cases=None, **fake):
        calls = []
        with patch.object(suites, "run", self.fake_run(calls, **fake)), patch.object(
                suites, "require_windows_gpu1_before_model_case") as admission:
            suites.execute(mode, ["cargo", "test", "--lib", "--tests", "-p", "fixture"], cases or [self.case()], 60)
            # This harness uses only mocked executable transcripts: it must not
            # query physical hardware, but every exhaustive case still admits.
            self.assertEqual(admission.call_count, sum("--exact" in call for call in calls))
        return calls

    def test_exhaustive_admission_failure_prevents_even_mock_case_execution(self):
        calls = []
        with patch.object(suites, "run", self.fake_run(calls)), patch.object(
                suites, "require_windows_gpu1_before_model_case", side_effect=ValueError("fixture admission refused")) as admission:
            with self.assertRaisesRegex(ValueError, "fixture admission refused"):
                suites.execute("exhaustive", ["cargo", "test", "--lib", "-p", "fixture"], [self.case()], 60)
        admission.assert_called_once()
        self.assertFalse(any("--exact" in call for call in calls))

    def test_routine_compiles_full_graph_and_excludes_only_exact_reviewed_cases(self):
        calls = self.execute()
        self.assertIn(["fixture-binary", "--test-threads=1", "--skip", "numerical::sweep"], calls)
        self.assertFalse(any("--ignored" in call and "--list" not in call for call in calls))

    def safe_execute(self, *, controls=None, **fake):
        calls = []
        with patch.object(suites, "run", self.fake_run(calls, **fake)):
            suites.execute_safe(["cargo", "test", "--lib", "--tests", "-p", "fixture"],
                                [self.case(test="contract::shape")] if controls is None else controls, 60)
        return calls

    def test_safe_mode_never_runs_backend_defaults(self):
        calls = self.safe_execute()
        execution = [call for call in calls if call[0] == "fixture-binary" and "--list" not in call]
        self.assertEqual(execution, [["fixture-binary", "--exact", "contract::shape", "--test-threads=1"]])
        self.assertTrue(any("--no-run" in call for call in calls))

    def test_safe_feature_control_is_compile_only_until_its_feature_is_compiled(self):
        raw = 'metal_strided_reduce::rank_5_and_6_reductions_on_metal_match_the_cpu'
        control = self.case(test=raw, features=['metal'])
        calls = self.safe_execute(controls=[control])
        self.assertFalse(any(call[0] == 'fixture-binary' for call in calls))
        reference = 'metal_reference_latents::reference_vae_latents_on_metal_match_cpu_after_the_text_encoder'
        calls = self.safe_execute(controls=[control], artifact=self.artifact(features=['metal']),
                                  names={raw, reference, 'learned::forward'}, ignored={reference})
        execution = [call for call in calls if call[0] == 'fixture-binary' and '--list' not in call]
        self.assertEqual(execution, [['fixture-binary', '--exact', raw, '--test-threads=1']])

    def test_active_safe_feature_control_cannot_disappear_or_become_ignored(self):
        raw = 'metal_strided_reduce::rank_5_and_6_reductions_on_metal_match_the_cpu'
        control = self.case(test=raw, features=['metal'])
        for fake in (
            {'names': {'learned::forward'}, 'ignored': set()},
            {'names': {raw}, 'ignored': {raw}},
            {'artifact': self.artifact(target='renamed', features=['metal'])},
        ):
            options = {'artifact': self.artifact(features=['metal']), **fake}
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                self.safe_execute(controls=[control], **options)

    def test_unknown_custom_harness_is_compiled_without_listing_or_execution(self):
        calls = self.safe_execute(controls=[self.case(package="other")])
        self.assertFalse(any(call[0] == "fixture-binary" for call in calls))
        self.assertTrue(any("--no-run" in call for call in calls))

    def test_known_custom_harness_is_rejected_before_listing(self):
        calls = []
        with patch.object(suites, "run", self.fake_run(calls)), patch.object(suites.tomllib, "loads", return_value={"lib": {"harness": False}}):
            with self.assertRaisesRegex(ValueError, "libtest protocol"):
                suites.execute_safe(["cargo", "test", "--lib"], [self.case(test="contract::shape")], 60)
        self.assertFalse(any(call[0] == "fixture-binary" for call in calls))

    def test_safe_control_missing_ignored_zero_or_misbound_fails(self):
        for fake in (
            {"names": {"numerical::sweep"}, "ignored": set()},
            {"ignored": {"contract::shape"}},
            {"result": "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out;"},
            {"result": "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;"},
            {"artifact": self.artifact(target="renamed")},
        ):
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                self.safe_execute(**fake)

    def test_safe_control_cannot_be_bound_to_another_package_source(self):
        with self.assertRaisesRegex(ValueError, "another package"):
            self.safe_execute(controls=[self.case(test="contract::shape", source="../outside.rs")])

    def test_safe_mode_rejects_alias_or_driver_prefix_before_any_subprocess(self):
        for command in (
            ['cargo', '--config', 'alias.probe=!model_driver', 'probe', 'test'],
            ['cargo', 'run', '--bin', 'test'],
            ['cargo', 'test', '--', '--no-run'],
        ):
            with self.subTest(command=command), patch.object(suites, 'run') as run:
                with self.assertRaises(ValueError):
                    suites.execute_safe(command, [self.case()], 60)
                run.assert_not_called()

    def test_safe_table_is_nonempty_and_source_bound(self):
        controls = suites.safe_controls()
        # SW-F331 adds six runner controls and two preload controls per backend; SW-6936 adds
        # 24 conditional pre-load plan/refusal and preview source-scan controls.
        # SW-7232/7234 add eleven source-file/owner planning and packed-view controls.
        # The breadth follow-up adds eleven native report, receipt, window and adapter controls.
        # SW-6979 (REG-2) removes the 6 deleted preview_advertising.rs source-scan controls.
        # SW-7516 adds two darwin/metal raw NAG attention controls.
        self.assertEqual(len(controls), 124)
        flux_plan_sources = {
            "crates/contracts/gen-core/src/render/tests.rs": 9,
            "crates/media/mlx-gen/mlx-gen-flux/src/model.rs": 4,
            "crates/media/mlx-gen/mlx-gen-flux/src/model_control.rs": 3,
            "crates/media/mlx-gen/mlx-gen-pulid/src/pulid_flux.rs": 4,
            "crates/media/candle-gen/candle-gen-flux/src/lib.rs": 2,
            "crates/media/candle-gen/candle-gen-flux/src/control_provider.rs": 1,
            "crates/media/candle-gen/candle-gen-flux/src/ip_provider.rs": 1,
            "crates/media/candle-gen/candle-gen-flux/src/preview.rs": 2,
            "crates/media/candle-gen/candle-gen-pulid/src/pulid_flux.rs": 1,
            "crates/media/candle-gen/candle-gen-pulid/src/preview.rs": 1,
        }
        for source, count in flux_plan_sources.items():
            self.assertEqual(sum(control["source"] == source for control in controls), count, source)
        # SW-F329 includes five exact CPU-only allocator recovery controls.
        self.assertEqual(sum(control["package"] == "candle-core" for control in controls), 5)
        self.assertEqual(sum(control["package"] == "sceneworks-gen-cv" for control in controls), 26)
        self.assertTrue(all(control['protocol'] == 'libtest' for control in controls))
        self.assertTrue(any('cancellation' in control['test'] for control in controls))
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'empty.json'
            path.write_text('{"version":1,"controls":[]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, 'empty'):
                suites.safe_controls(path)

    def test_ordinary_tooling_uses_a_fresh_venv_without_learned_libraries(self):
        import yaml
        steps = yaml.safe_load((suites.ROOT / '.github/workflows/ci.yml').read_text(encoding="utf-8"))['jobs']['workspace']['steps']
        install = next(step['run'] for step in steps if step.get('name') == 'Install pinned tooling test dependencies')
        self.assertIn('test ! -e "$RUNNER_TEMP/ordinary-tooling"', install)
        self.assertIn('python3 -m venv', install)
        self.assertNotIn('--system-site-packages', install)
        self.assertIn('numpy==2.4.3 safetensors==0.8.0 PyYAML==6.0.3', install)
        self.assertIn('"$GITHUB_PATH"', install)
        verify = next(step['run'] for step in steps if step.get('name') == 'Verify isolated model-free tooling environment')
        self.assertIn('unset PYTHONPATH PYTHONHOME', verify)
        self.assertIn('sys.prefix != sys.base_prefix', verify)
        self.assertIn('not site.ENABLE_USER_SITE', verify)
        for name in ('torch', 'mlx', 'transformers', 'diffusers', 'accelerate', 'tokenizers'):
            self.assertIn('"' + name + '"', verify)
        names = [step.get('name') for step in steps]
        self.assertLess(names.index('Verify isolated model-free tooling environment'), names.index('Test repository tooling'))

    def test_manual_baseline_retains_full_package_graphs_profiles_and_evidence(self):
        import re
        import shlex
        import yaml
        normal = yaml.safe_load((suites.ROOT / '.github/workflows/ci.yml').read_text(encoding="utf-8"))['jobs']
        manual = yaml.safe_load((suites.ROOT / '.github/workflows/model-test-suites.yml').read_text(encoding="utf-8"))['jobs']
        base = next(row for row in manual['candle-cpu']['strategy']['matrix']['include'] if row['group'] == 'base')
        self.assertEqual(base['packages'], '-p candle-llm -p candle-quant-kernels -p candle-checkpoint -p candle-layers -p candle-audio* -p runtime-cpu -p sceneworks-gen-cv')
        self.assertEqual(base['targets'], '--lib')
        cpu = next(step for step in manual['candle-cpu']['steps'] if step.get('name') == 'Run former CPU conformance and bundle baselines')
        for command in (
            'cargo test --locked -j 1 -p candle-llm --test conformance',
            'cargo test --locked --no-default-features --lib -p runtime-cpu',
            'cargo test --locked --no-default-features --features audio --lib -p runtime-cpu',
            'cargo test --locked --no-default-features --features media --lib -p runtime-cpu',
        ):
            self.assertIn(command, cpu['run'])
        mlx = next(step['run'] for step in manual['mlx-metal']['steps'] if step.get('name') == 'Run selected MLX suite')
        packages = lambda text: set(re.findall(r'-p\s+([^\s]+)', text))
        selector = next(step['run'] for step in normal['macos-metal']['steps'] if step.get('name') == 'Test MLX packages')
        selected = next(line for line in selector.splitlines() if 'test_scope.py select' in line).removesuffix(')')
        baseline = mlx.split('then\n', 1)[1].split('\nelse', 1)[0]
        self.assertEqual(packages(' '.join(shlex.split(selected))), packages(' '.join(shlex.split(baseline))))
        self.assertIn('--features mlx-llm/campaign', baseline)
        profiles = next(step['run'] for step in manual['mlx-metal']['steps'] if step.get('name') == 'Run former Metal, runtime and iOS host baselines')
        for command in (
            '--no-default-features --lib -p runtime-macos -p runtime-ios',
            '--lib -p runtime-ios --features device-capture',
            '--lib -p mlx-gen-ios-catalog --features device-capture',
            '--no-default-features --features audio --lib -p runtime-macos',
            '--features metal --test integration -- metal_strided_reduce:: metal_reference_latents::',
            '--manifest-path ios-host/smoke/Cargo.toml --features media --lib -- --skip smoke_passes_on_the_host',
        ):
            self.assertIn(command, profiles)
        for name in ('candle-cpu', 'mlx-metal'):
            steps = manual[name]['steps']
            upload = next(step for step in steps if step.get('name') == 'Upload exact suite evidence')
            self.assertEqual(upload['if'], 'always()')
            self.assertEqual(upload['with']['if-no-files-found'], 'error')
            evidence = next(step['run'] for step in steps if step.get('name') == 'Record source, fixture, toolchain and device identities')
            for identity in ('git rev-parse HEAD', 'git ls-tree -r HEAD', 'rustc -vV', 'cargo -V', 'device.txt'):
                self.assertIn(identity, evidence)

    def test_explicit_exhaustive_runs_each_exact_unignored_case(self):
        calls = self.execute("exhaustive")
        self.assertIn(["fixture-binary", "--exact", "numerical::sweep", "--test-threads=1"], calls)
        self.assertFalse(any("--skip" in call for call in calls))

    def test_reviewed_ignored_case_is_skipped_in_routine_and_run_only_in_explicit_exhaustive(self):
        names = {"numerical::sweep", "contract::shape"}
        ignored = {"numerical::sweep"}
        calls = self.execute(names=names, ignored=ignored,
                             result="test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out;")
        self.assertIn(["fixture-binary", "--test-threads=1", "--skip", "numerical::sweep"], calls)
        self.assertFalse(any("--exact" in call for call in calls))
        calls = self.execute("exhaustive", names=names, ignored=ignored,
                             result="test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out;")
        self.assertIn(["fixture-binary", "--exact", "numerical::sweep", "--ignored", "--test-threads=1"], calls)

    def test_missing_ignored_and_ambiguous_names_fail_before_execution(self):
        for names, ignored in [
            ({"contract::shape"}, set()),
            ({"numerical::sweep"}, {"missing::ignore"}),
            ({"numerical::sweep", "numerical::sweep_more"}, set()),
        ]:
            with self.subTest(names=names, ignored=ignored), self.assertRaises(ValueError):
                self.execute(names=names, ignored=ignored)

    def test_target_rename_fails_instead_of_losing_all_registered_cases(self):
        with self.assertRaisesRegex(ValueError, "target.*absent"):
            self.execute(artifact=self.artifact(target="renamed"))

    def test_platform_and_feature_gates_do_not_hide_stale_active_cases(self):
        other = "linux" if sys.platform != "linux" else "darwin"
        cases = [self.case(platforms=[other]), self.case(test="cuda::sweep", features=["cuda"])]
        calls = self.execute(cases=cases, names={"contract::shape"}, ignored=set(), result="test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;")
        self.assertFalse(any("--skip" in call for call in calls))
        with self.assertRaisesRegex(ValueError, "stale exhaustive"):
            self.execute(cases=cases, artifact=self.artifact(features=["cuda"]))

    def test_wrong_counts_and_empty_explicit_suite_fail(self):
        for mode in ("routine", "exhaustive"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.execute(mode, result="test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 3 filtered out;")
        with self.assertRaisesRegex(ValueError, "incomplete exhaustive"):
            self.execute("exhaustive", cases=[self.case(platforms=[])])

    def test_outer_summary_wins_over_nested_child_transcripts(self):
        output = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out;\n"
        suites.verify_result(output + "test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out;", 2, 1)
        with self.assertRaises(ValueError):
            suites.verify_result(output + "child failed without an outer libtest summary", 2, 1)

    def test_timeout_terminates_the_posix_child_process_group(self):
        if sys.platform == "win32":
            self.skipTest("POSIX process group contract")
        process = unittest.mock.Mock(pid=1234)
        process.communicate.side_effect = [subprocess.TimeoutExpired("fixture", .01), ("timed out", None)]
        with patch.object(suites.subprocess, "Popen", return_value=process), patch.object(suites.os, "killpg") as killpg:
            with self.assertRaises(TimeoutError):
                suites.run(["fixture"], .01)
            killpg.assert_called_once_with(1234, suites.signal.SIGKILL)
            process.kill.assert_called_once()

    def test_direct_libtest_preserves_package_and_loader_environment(self):
        package = {"name": "fixture", "version": "1.2.3", "manifest_path": "/repo/crate/Cargo.toml"}
        artifact = self.artifact()
        artifact["executable"] = "/target/debug/deps/fixture-binary"
        output = json.dumps({"reason": "build-script-executed", "package_id": "fixture-id", "out_dir": "/target/debug/build/fixture/out", "linked_paths": ["native=/target/debug/build/native", "native=/outside/not-cargo-runtime"]})
        with patch.dict(suites.os.environ, {"RUST_TEST_THREADS": "8", "CUDA_VISIBLE_DEVICES": "GPU-fixture"}):
            env = suites.test_environment({"target_directory": "/target"}, package, artifact, output, "/rust/lib\n")
        self.assertEqual(env["RUST_TEST_THREADS"], "1")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-fixture")
        self.assertEqual(Path(env["CARGO_MANIFEST_DIR"]), Path("/repo/crate"))
        self.assertEqual(env["OUT_DIR"], "/target/debug/build/fixture/out")
        key = "PATH" if suites.os.name == "nt" else "DYLD_FALLBACK_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        paths = env[key].split(suites.os.pathsep)
        for path in ("/target/debug/deps", "/target/debug", "/target/debug/build/native", "/rust/lib"):
            self.assertIn(Path(path), [Path(value) for value in paths])
        self.assertNotIn(Path("/outside/not-cargo-runtime"), [Path(value) for value in paths])

    def compile_timeouts(self, mode, deadline, **compile_seconds):
        calls, seen = [], []
        run = self.fake_run(calls)

        def recording(command, timeout, **context):
            if "--no-run" in command:
                seen.append(timeout)
            return run(command, timeout, **context)

        command = ["cargo", "test", "--lib", "--tests", "-p", "fixture"]
        with patch.object(suites, "run", recording), patch.object(suites, "require_windows_gpu1_before_model_case"):
            if mode == "audited-safe":
                suites.execute_safe(command, [self.case(test="contract::shape")], deadline, **compile_seconds)
            else:
                suites.execute(mode, command, [self.case()], deadline, **compile_seconds)
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_compile_phase_bound_defaults_is_overridable_and_never_extends_the_deadline(self):
        for mode in ("audited-safe", "routine", "exhaustive"):
            self.assertAlmostEqual(self.compile_timeouts(mode, 7200), suites.COMPILE_SECONDS, delta=5)
            self.assertAlmostEqual(self.compile_timeouts(mode, 7200, compile_seconds=4200), 4200, delta=5)
            # The suite deadline still caps the compile child.
            self.assertLessEqual(self.compile_timeouts(mode, 60, compile_seconds=4200), 60)

    def test_cli_rejects_a_non_positive_compile_bound(self):
        for value in ("0", "-1"):
            with patch.object(sys, "argv", ["test_suites.py", "--compile-seconds", value, "check"]), \
                    patch.object(suites, "execute") as execute, self.assertRaises(SystemExit):
                suites.main()
            execute.assert_not_called()

    def test_windows_cuda_exhaustive_lane_reuses_runner_flash_cache_and_bounds_measured_compile(self):
        import re
        import yaml
        job = yaml.safe_load((suites.ROOT / ".github/workflows/model-test-suites.yml").read_text(encoding="utf-8"))["jobs"]["candle-cuda"]
        names = [step.get("name") or step.get("uses") for step in job["steps"]]
        run = next(step["run"] for step in job["steps"] if step.get("name") == "Run only registered exhaustive CUDA cases")
        # The cold vendored FlashAttention fatbin is ~25 min of nvcc on this host: reuse the same
        # per-runner object directory and verified archive as ci.yml's CUDA compile lanes.
        for step in ("Wait for Windows CUDA build space", "Persistent FlashAttention object cache (per runner)",
                     "Fetch verified FlashAttention archive when published"):
            self.assertLess(names.index(step), names.index("Run only registered exhaustive CUDA cases"), step)
        cache = next(step["run"] for step in job["steps"] if step.get("name") == "Persistent FlashAttention object cache (per runner)")
        self.assertIn('candle-flash-attn-objects\\$env:RUNNER_NAME', cache)
        self.assertIn("CANDLE_FLASH_ATTN_BUILD_DIR=", cache)
        self.assertIn("./.github/actions/cleanup-runner-storage", names)
        # Compile under the host's per-listener budget, not -j 1; tests still run one at a time.
        self.assertEqual(job["env"]["CARGO_BUILD_JOBS"], "12")
        self.assertNotIn("-j 1", run)
        bound = int(re.search(r"--compile-seconds (\d+)", run).group(1))
        deadline = int(re.search(r"--deadline-seconds (\d+)", run).group(1))
        self.assertGreater(bound, suites.COMPILE_SECONDS)
        self.assertLess(bound, deadline)
        self.assertLess(deadline, job["timeout-minutes"] * 60)
        self.assertIn("--features cuda --no-fail-fast", run)
        self.assertIn('-p "candle-gen*"', run)

    def test_no_fail_fast_collects_failure_without_masking_suite_status(self):
        calls = []
        run = self.fake_run(calls)

        def failing(command, timeout, **context):
            if command[0] == "fixture-binary" and "--list" not in command:
                raise RuntimeError("test failure")
            return run(command, timeout, **context)

        with patch.object(suites, "run", failing), self.assertRaisesRegex(RuntimeError, "suite failures"):
            suites.execute("routine", ["cargo", "test", "--lib", "--no-fail-fast"], [self.case()], 60)

    def test_checked_in_registry_and_workflow_routes_are_reachable(self):
        cases = suites.registry()
        self.assertTrue(any(case["package"].startswith("mlx") for case in cases))
        self.assertTrue(any(case["package"].startswith("candle") for case in cases))
        import yaml
        ordinary = yaml.safe_load((suites.ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        dispatch = ordinary.get("on", ordinary.get(True))["workflow_dispatch"]["inputs"]
        self.assertEqual(set(dispatch), {'lanes', 'raw_training_math_only'})
        self.assertEqual(dispatch['raw_training_math_only']['type'], 'boolean')
        self.assertIs(dispatch['raw_training_math_only']['default'], False)
        for name in ("candle-cpu-test", "macos-metal", "windows-cuda-check"):
            job = ordinary["jobs"][name]
            commands = [step.get("run", "") for step in job["steps"] if "test_suites.py" in step.get("run", "")]
            self.assertTrue(commands, name)
            self.assertTrue(all("audited-safe -- cargo" in command for command in commands))
            self.assertTrue(all("exhaustive" not in command for command in commands))
            self.assertIn(name, ordinary["jobs"]["gate"]["needs"])
        manual = yaml.safe_load((suites.ROOT / ".github/workflows/model-test-suites.yml").read_text(encoding="utf-8"))
        self.assertEqual(set(manual.get("on", manual.get(True))), {"workflow_call", "workflow_dispatch"})
        self.assertEqual(set(manual["jobs"]), {"candle-cpu", "mlx-metal", "candle-cuda"})
        for job in manual["jobs"].values():
            self.assertIn("github.event_name == 'workflow_dispatch'", job["if"])
            if job is manual["jobs"]["candle-cuda"]:
                self.assertTrue(any("exhaustive -- cargo test" in step.get("run", "") for step in job["steps"]))
        self.assertEqual(manual.get("on", manual.get(True))["workflow_dispatch"]["inputs"]["test_suite"]["default"], "exhaustive")
        self.assertEqual(manual.get("on", manual.get(True))["workflow_call"]["inputs"]["test_suite"]["default"], "exhaustive")
        bridge = yaml.safe_load((suites.ROOT / ".github/workflows/real-weights.yml").read_text(encoding="utf-8"))["jobs"]["model-exhaustive-tests"]
        self.assertEqual(bridge["uses"], "./.github/workflows/model-test-suites.yml")
        self.assertEqual(bridge["needs"], "validate-selection")
        self.assertIn("inputs.profile == 'model-exhaustive-tests'", bridge["if"])

    def test_restoration_checkpoint_matrix_is_exhaustive_only_on_mlx(self):
        name = "restoration_train_lifecycle::activation_checkpointing_leaves_the_run_unchanged"
        cases = {
            (case["package"], case["kind"], case["target"], case["test"]): case
            for case in suites.registry()
        }
        mlx = ("mlx-gen-iris", "test", "integration", name)
        self.assertIn(mlx, cases)
        self.assertEqual(cases[mlx]["platforms"], ["darwin"])
        self.assertNotIn(("candle-gen-iris", "test", "integration", name), cases)

    def test_cpu_matrix_preserves_both_groups_budgets_caches_and_failure_propagation(self):
        import yaml

        jobs = yaml.safe_load((suites.ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
        cpu = jobs["candle-cpu-test"]
        self.assertEqual(cpu["timeout-minutes"], 90)
        self.assertEqual(cpu["env"]["TEST_SUITE_DEADLINE_SECONDS"], 4500)
        steps = [step for step in cpu["steps"] if "test_suites.py" in step.get("run", "")]
        self.assertEqual(cpu["strategy"], {"fail-fast": False, "matrix": {"group": ["base", "gen"]}})
        self.assertNotIn("continue-on-error", cpu)
        self.assertEqual(cpu["runs-on"], "ubuntu-latest")
        cache = next(step for step in cpu["steps"] if step.get("name") == "Cache Cargo")
        self.assertEqual(cache["with"]["key"], "${{ matrix.group }}")
        self.assertNotIn("shared-key", cache["with"])
        self.assertEqual(cache["with"]["save-if"], "${{ github.ref == 'refs/heads/main' }}")
        self.assertEqual(len(steps), 2)
        self.assertEqual([step["if"] for step in steps], ["matrix.group == 'base'", "matrix.group == 'gen'"])
        selectors = [
            "-p candle-llm -p candle-quant-kernels -p candle-checkpoint -p candle-layers -p 'candle-audio*' -p runtime-cpu -p sceneworks-gen-cv",
            "-p 'candle-gen*'",
        ]
        targets = ["--lib", "--lib --tests"]
        for step, selector, target in zip(steps, selectors, targets):
            self.assertIn(f'select --scope "$TEST_SCOPE" {selector})', step["run"])
            self.assertIn(f'cargo test --locked {target} -j 1 "${{packages[@]}}"', step["run"])
        self.assertIn("candle-cpu-test", jobs["gate"]["needs"])
        self.assertIn("always()", jobs["gate"]["if"])
        gate = jobs["gate"]["steps"][0]
        self.assertEqual(gate["env"]["RESULTS"], "${{ join(needs.*.result, ' ') }}")
        self.assertIn("success|skipped) ;;", gate["run"])
        self.assertIn("exit 1", gate["run"])
        for step in steps:
            self.assertNotIn("continue-on-error", step)
            self.assertIn("-j 1", step["run"])
            self.assertIn('test_suites.py --deadline-seconds "$TEST_SUITE_DEADLINE_SECONDS" audited-safe -- cargo test', step["run"])
        self.assertEqual(jobs["macos-metal"]["timeout-minutes"], 90)

    def test_hosted_mlx_full_graph_has_explicit_suite_headroom_only_at_its_step(self):
        import yaml

        jobs = yaml.safe_load((suites.ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]
        metal = jobs["macos-metal"]
        self.assertEqual(metal["timeout-minutes"], 90)
        self.assertNotIn("TEST_SUITE_DEADLINE_SECONDS", metal.get("env", {}))
        step = next(step for step in metal["steps"] if step.get("name") == "Test MLX packages")
        self.assertEqual(step["env"]["TEST_SUITE_DEADLINE_SECONDS"], 3600)
        self.assertIn('test_suites.py --deadline-seconds "$TEST_SUITE_DEADLINE_SECONDS" audited-safe -- cargo test --locked --no-fail-fast --lib --tests "${packages[@]}"', step["run"])
        self.assertIn("-p mlx-llm -p mlx-llm-server -p mlx-gen -p 'mlx-gen-*' -p runtime-macos", step["run"])
        for name, job in jobs.items():
            if name == "candle-cpu-test":
                continue
            for other in job["steps"]:
                if name == "macos-metal" and other.get("name") == "Test MLX packages":
                    continue
                self.assertNotIn("TEST_SUITE_DEADLINE_SECONDS", other.get("env", {}))
                self.assertNotIn("--deadline-seconds", other.get("run", ""))

    def test_cuda_rank_fixture_preserves_the_parent_device_binding(self):
        source = (suites.ROOT / "crates/media/candle-gen/candle-gen-iris/tests/train_distributed.rs").read_text(encoding="utf-8")
        start = source.index("fn a_rank_without_its_cuda_device_is_refused_unless_sharing_is_opted_in()")
        end = source.index("fn inherited_single_cuda_device(", start)
        body = source[start:end]
        self.assertIn('std::env::var("CUDA_VISIBLE_DEVICES")', body)
        self.assertIn("inherited_single_cuda_device(visible.as_deref())", body)
        self.assertIn('json!({"CUDA_VISIBLE_DEVICES": visible})', body)
        self.assertNotIn('"CUDA_VISIBLE_DEVICES": "0"', body)
        self.assertIn('#[cfg(feature = "cuda")]\n#[test]\n#[ignore', source[start - 150:start])
        self.assertNotIn("return;", body)
        self.assertIn("fn rank_children_preserve_only_the_single_bound_gpu1_mapping()", source)


if __name__ == "__main__":
    unittest.main()
