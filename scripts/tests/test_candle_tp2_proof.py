"""Unit tests for `scripts/release/candle_tp2_proof.py` (SW-7362):

- Request validation and default pinned `hub:` snapshots under `MODEL_PROOF_HUB_ROOT`.
- Compatibility of emitted `plan.json` with `scripts/ci/stage_pinned_hub_snapshots.py`.
- Deterministic ascending-UUID dual-GPU host lock acquisition, atomic rollback on partial
  contention, bounded wait timeout, and clean release in `finally`.
- `model-inference-proof` Cargo feature wiring.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import file_lock, stage_pinned_hub_snapshots  # noqa: E402
from scripts.release import candle_tp2_proof as tp2  # noqa: E402


class CandleTp2ProofPlanTests(unittest.TestCase):
    def test_default_qwen38_plan_uses_pinned_hub_snapshots_under_hub_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hf-hub"
            hub.mkdir()
            env = {
                "MODEL_PROOF_HUB_ROOT": str(hub),
                "CANDLE_TP2_REQUEST": "{}",
            }
            plan = tp2.build_plan(env)
            self.assertTrue(plan["run_qwen38_27b"])
            self.assertFalse(plan["run_qwen4"])
            self.assertEqual(plan["asset_setup"], "hub-snapshots")
            self.assertEqual(
                plan["hub_snapshots"],
                {
                    "CANDLE_TP2_QWEN38_27B_SNAPSHOT": {
                        "repository": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
                        "revision": "739e3c5b89849f6c238ce1e5b70008612ae42cdd",
                        "subfolder": "",
                    },
                    "CANDLE_TP2_DRAFT_SNAPSHOT": {
                        "repository": "SceneWorks/qwen3.8-27b-dflash2",
                        "revision": "9030fabfb5e3ca0c5c180f84927af86aa9f9a2e9",
                        "subfolder": "",
                    },
                },
            )
            real_hub = str(Path(os.path.realpath(hub)))
            self.assertTrue(
                plan["snapshots"]["CANDLE_TP2_QWEN38_27B_SNAPSHOT"].startswith(real_hub)
            )
            self.assertTrue(
                plan["snapshots"]["CANDLE_TP2_DRAFT_SNAPSHOT"].startswith(real_hub)
            )

    def test_qwen4_plan_uses_pinned_heretic_and_dflash2_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = Path(tmp) / "hf-hub"
            hub.mkdir()
            env = {
                "MODEL_PROOF_HUB_ROOT": str(hub),
                "CANDLE_TP2_REQUEST": json.dumps(
                    {"run_qwen38_27b": False, "run_qwen4": True, "tp_transport": "p2p"}
                ),
            }
            plan = tp2.build_plan(env)
            self.assertFalse(plan["run_qwen38_27b"])
            self.assertTrue(plan["run_qwen4"])
            self.assertEqual(plan["options"]["tp_transport"], "p2p")
            self.assertEqual(plan["asset_setup"], "hub-snapshots")
            self.assertEqual(
                plan["hub_snapshots"],
                {
                    "CANDLE_TP2_QWEN4_SNAPSHOT": {
                        "repository": "SceneWorks/qwen4-35b-a3b-heretic-candle",
                        "revision": "9a1d3dffbce02341d25fde2cd36f4ce930945864",
                        "subfolder": "bf16",
                    },
                },
            )

    def test_local_directories_omit_hub_snapshots_and_optional_draft_can_be_disabled(self):
        env = {
            "CANDLE_TP2_REQUEST": json.dumps(
                {
                    "qwen38_27b_snapshot": "/opt/models/qwen38",
                    "draft_snapshot": "",
                    "decode_tokens": 32,
                    "min_scaling": 1.65,
                    "min_free_mib": [38912, 67584],
                }
            )
        }
        plan = tp2.build_plan(env)
        self.assertNotIn("asset_setup", plan)
        self.assertNotIn("hub_snapshots", plan)
        self.assertEqual(
            plan["snapshots"],
            {"CANDLE_TP2_QWEN38_27B_SNAPSHOT": "/opt/models/qwen38"},
        )
        self.assertEqual(
            plan["options"],
            {"decode_tokens": 32, "min_scaling": 1.65, "min_free_mib": [67584, 38912]},
        )

    def test_rejects_invalid_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = {"MODEL_PROOF_HUB_ROOT": tmp}
            bad_requests = [
                '{"unknown_key": true}',
                '{"run_qwen38_27b": false, "run_qwen4": false}',
                '{"qwen38_27b_snapshot": "relative/path"}',
                '{"qwen38_27b_snapshot": "hub:bad-pin-without-sha"}',
                '{"tp_transport": "bogus"}',
                '{"decode_tokens": 0}',
                '{"min_scaling": -1}',
                '{"run_qwen38_27b": "yes"}',
                '{"min_free_mib": [67584]}',
                '{"min_free_mib": [-1, 38912]}',
                '{"min_free_mib": [true, 38912]}',
            ]
            for raw in bad_requests:
                with self.subTest(raw=raw), self.assertRaises(tp2.RequestError):
                    tp2.build_plan(base | {"CANDLE_TP2_REQUEST": raw})
            with self.assertRaises(tp2.RequestError):
                # Missing MODEL_PROOF_HUB_ROOT when resolving default hub: pins
                tp2.build_plan({"CANDLE_TP2_REQUEST": "{}"})

    def test_plan_json_is_accepted_by_stage_pinned_hub_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "hub"
            hub.mkdir()
            out_dir = root / "out"
            runner_temp = root / "runner_temp"
            runner_temp.mkdir()
            github_env = root / "github.env"
            github_env.write_text("", encoding="utf-8")

            env = {
                "MODEL_PROOF_HUB_ROOT": str(hub),
                "CANDLE_TP2_REQUEST": json.dumps(
                    {"run_qwen38_27b": True, "run_qwen4": True}
                ),
            }
            rc = tp2.cmd_plan(out_dir, env)
            self.assertEqual(rc, 0)
            plan_path = out_dir / "plan.json"
            self.assertTrue(plan_path.is_file())

            # Pre-create a tiny fake file per pinned repo (under subfolder when set) so stage()
            # verifies without network.
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            self.assertEqual(plan["asset_setup"], "hub-snapshots")
            self.assertEqual(len(plan["hub_snapshots"]), 3)
            repo_subfolders: dict[tuple[str, str], str] = {}
            for pin in plan["hub_snapshots"].values():
                sub = pin.get("subfolder", "")
                repo_subfolders[(pin["repository"], pin["revision"])] = sub
                snap = stage_pinned_hub_snapshots.snapshot_dir(
                    hub.resolve(), pin["repository"], pin["revision"]
                )
                target_dir = snap / sub if sub else snap
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "config.json").write_text("{}", encoding="utf-8")

            def fake_manifest(repo: str, rev: str):
                sub = repo_subfolders.get((repo, rev), "")
                rel = f"{sub}/config.json" if sub else "config.json"
                return (
                    repo,
                    rev,
                    {rel: {"size": 2, "blobId": "a" * 40}},
                )

            def fake_verify(repo: str, rev: str, base: Path, members):
                return {
                    "status": "verified",
                    "manifest_sha256": "b" * 64,
                    "files": {m: {"size": 2} for m in members},
                }

            def fail_fetch(*_args, **_kwargs):
                raise AssertionError("unit test must never perform network downloads")

            real_stage = stage_pinned_hub_snapshots.stage

            def offline_stage(snapshots, hub_path, **kwargs):
                kwargs.setdefault("manifest", fake_manifest)
                kwargs.setdefault("verify", fake_verify)
                kwargs.setdefault("fetch", fail_fetch)
                kwargs.setdefault("free_bytes", lambda _p: 100 * stage_pinned_hub_snapshots.GIB)
                return real_stage(snapshots, hub_path, **kwargs)

            stage_env = {
                "MODEL_PROOF_HUB_ROOT": str(hub),
                "GITHUB_ENV": str(github_env),
                "RUNNER_TEMP": str(runner_temp),
            }
            with (
                patch.dict(os.environ, stage_env, clear=False),
                patch.object(stage_pinned_hub_snapshots, "stage", side_effect=offline_stage),
                patch.object(
                    sys,
                    "argv",
                    ["stage_pinned_hub_snapshots.py", "--plan", str(plan_path)],
                ),
            ):
                stage_rc = stage_pinned_hub_snapshots.main()
            self.assertEqual(stage_rc, 0)

            exported = github_env.read_text(encoding="utf-8")
            for env_name in (
                "CANDLE_TP2_QWEN38_27B_SNAPSHOT",
                "CANDLE_TP2_DRAFT_SNAPSHOT",
                "CANDLE_TP2_QWEN4_SNAPSHOT",
                "MODEL_PROOF_HUB_SNAPSHOT_RECEIPT",
            ):
                self.assertIn(f"{env_name}=", exported)


class CandleTp2ProofGpuLockTests(unittest.TestCase):
    def _fake_devices(self):
        # Intentionally give GPU 0 a lexicographically LARGER UUID than GPU 1 so we verify
        # locks are acquired in ascending UUID order (preventing AB/BA deadlock).
        return (
            [
                {
                    "index": 0,
                    "uuid": "GPU-ffffffff-0000-0000-0000-000000000000",
                    "name": "RTX PRO 6000",
                    "total_mib": 98304,
                    "free_mib": 96000,
                },
                {
                    "index": 1,
                    "uuid": "GPU-11111111-0000-0000-0000-000000000000",
                    "name": "RTX PRO 6000",
                    "total_mib": 98304,
                    "free_mib": 96000,
                },
            ],
            [],
        )

    def test_acquires_both_locks_in_ascending_uuid_order_and_releases_on_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_dir = root / "Public"
            out_dir = root / "out"
            out_dir.mkdir()
            lock_order: list[str] = []
            real_try_lock = file_lock.try_lock_handle

            def spy_try_lock(handle, *, is_windows=None):
                lock_order.append(Path(handle.name).name)
                return real_try_lock(handle, is_windows=is_windows)

            with patch.object(file_lock, "try_lock_handle", side_effect=spy_try_lock):
                with self.assertRaises(RuntimeError):
                    with tp2.claim_two_gpus(
                        out_dir,
                        {"PUBLIC": str(public_dir)},
                        wait_seconds=5,
                        poll_seconds=0.01,
                        inventory_fn=lambda *_args: self._fake_devices(),
                    ) as claim:
                        self.assertEqual(
                            claim["lock_order_uuids"],
                            [
                                "GPU-11111111-0000-0000-0000-000000000000",
                                "GPU-ffffffff-0000-0000-0000-000000000000",
                            ],
                        )
                        self.assertEqual(
                            lock_order,
                            [
                                "GPU-11111111-0000-0000-0000-000000000000.lock",
                                "GPU-ffffffff-0000-0000-0000-000000000000.lock",
                            ],
                        )
                        # Both locks must be held right now against a separate file descriptor.
                        locks_root = public_dir / "SceneWorks" / "gpu-locks"
                        for name in list(lock_order):
                            with (locks_root / name).open("a+b") as probe:
                                self.assertFalse(real_try_lock(probe))
                        raise RuntimeError("simulated test crash")

            # After exiting (even via exception), both locks MUST be released cleanly.
            locks_root = public_dir / "SceneWorks" / "gpu-locks"
            for name in list(lock_order):
                with (locks_root / name).open("a+b") as probe:
                    self.assertTrue(real_try_lock(probe))
                    file_lock.unlock_handle(probe)

    def test_partial_contention_rolls_back_first_lock_and_retries_then_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_dir = root / "Public"
            locks_root = public_dir / "SceneWorks" / "gpu-locks"
            locks_root.mkdir(parents=True)
            out_dir = root / "out"
            out_dir.mkdir()

            # Hold the SECOND lock in ascending order on a separate open handle.
            second_lock_path = locks_root / "GPU-ffffffff-0000-0000-0000-000000000000.lock"
            blocker = second_lock_path.open("a+b")
            blocker.write(b"0")
            blocker.flush()
            self.assertTrue(file_lock.try_lock_handle(blocker))

            first_lock_free_during_sleep: list[bool] = []
            now = [0.0]

            def fake_sleep(dt: float) -> None:
                now[0] += dt
                # While sleeping between retries, the FIRST lock must NOT be held!
                first_path = locks_root / "GPU-11111111-0000-0000-0000-000000000000.lock"
                with first_path.open("a+b") as probe:
                    got = file_lock.try_lock_handle(probe)
                    first_lock_free_during_sleep.append(got)
                    if got:
                        file_lock.unlock_handle(probe)
                # Release the blocker on the first sleep so attempt 2 succeeds.
                if not blocker.closed:
                    file_lock.unlock_handle(blocker)
                    blocker.close()

            try:
                with tp2.claim_two_gpus(
                    out_dir,
                    {"PUBLIC": str(public_dir)},
                    wait_seconds=60,
                    poll_seconds=5,
                    inventory_fn=lambda *_args: self._fake_devices(),
                    monotonic=lambda: now[0],
                    sleep=fake_sleep,
                ) as claim:
                    self.assertEqual(claim["attempts"], 2)
            finally:
                if not blocker.closed:
                    file_lock.unlock_handle(blocker)
                    blocker.close()

            self.assertEqual(first_lock_free_during_sleep, [True])

    def test_times_out_when_gpu_lock_stays_contended(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_dir = root / "Public"
            locks_root = public_dir / "SceneWorks" / "gpu-locks"
            locks_root.mkdir(parents=True)
            out_dir = root / "out"
            out_dir.mkdir()

            lock_path = locks_root / "GPU-11111111-0000-0000-0000-000000000000.lock"
            blocker = lock_path.open("a+b")
            blocker.write(b"0")
            blocker.flush()
            self.assertTrue(file_lock.try_lock_handle(blocker))

            now = [0.0]

            def fake_sleep(dt: float) -> None:
                now[0] += dt

            try:
                with self.assertRaises(TimeoutError):
                    with tp2.claim_two_gpus(
                        out_dir,
                        {"PUBLIC": str(public_dir)},
                        wait_seconds=10,
                        poll_seconds=6,
                        inventory_fn=lambda *_args: self._fake_devices(),
                        monotonic=lambda: now[0],
                        sleep=fake_sleep,
                    ):
                        pass
            finally:
                file_lock.unlock_handle(blocker)
                blocker.close()

    def test_run_test_enables_model_inference_proof_feature(self):
        test_name = "qwen38_27b_bf16_tp2_parity_speculative_and_scaling"
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "test.log"
            report_path = Path(tmp) / "report.json"
            report_path.write_text('{"greedy_parity": true}\n', encoding="utf-8")
            captured_cmd: list[str] = []
            captured_env: dict[str, str] = {}

            class FakeProc:
                def __init__(self, lines):
                    self.stdout = iter(lines)

                def wait(self):
                    return 0

            valid_lines = [
                f"MODEL_INFERENCE_DEVICE {test_name} candle-cuda\n",
                f"MODEL_INFERENCE_BODY_COMPLETED {test_name}\n",
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out\n",
            ]

            def fake_popen(cmd, **kwargs):
                captured_cmd.extend(cmd)
                captured_env.update(kwargs.get("env") or {})
                return FakeProc(valid_lines)

            with patch.object(tp2.subprocess, "Popen", side_effect=fake_popen):
                evidence = tp2.run_test(test_name, {}, log_path, report_path=report_path)

            self.assertIn("--features", captured_cmd)
            self.assertEqual(captured_env.get("MODEL_INFERENCE_CASE_FQN"), test_name)
            self.assertEqual(evidence["observed_devices"], ["candle-cuda"])
            self.assertEqual(evidence["body_count"], 1)

            # Zero-body / zero-passed child exiting 0 must be rejected.
            zero_lines = [
                "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out\n"
            ]
            with patch.object(tp2.subprocess, "Popen", return_value=FakeProc(zero_lines)):
                with self.assertRaises(SystemExit):
                    tp2.run_test(test_name, {}, log_path, report_path=report_path)

            # Missing DEVICE observation must be rejected even with BODY + 1 passed.
            no_device_lines = [
                f"MODEL_INFERENCE_BODY_COMPLETED {test_name}\n",
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out\n",
            ]
            with patch.object(tp2.subprocess, "Popen", return_value=FakeProc(no_device_lines)):
                with self.assertRaises(SystemExit):
                    tp2.run_test(test_name, {}, log_path, report_path=report_path)

            # Missing report JSON file must be rejected.
            with patch.object(tp2.subprocess, "Popen", return_value=FakeProc(valid_lines)):
                with self.assertRaises(SystemExit):
                    tp2.run_test(test_name, {}, log_path, report_path=Path(tmp) / "missing.json")
            feat_idx = captured_cmd.index("--features")
            self.assertEqual(captured_cmd[feat_idx + 1], "cuda,model-inference-proof")
            self.assertEqual(log_path.read_text(encoding="utf-8"), "".join(valid_lines))

    def test_low_vram_releases_locks_retries_and_orders_high_vram_card_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_dir = root / "Public"
            locks_root = public_dir / "SceneWorks" / "gpu-locks"
            out_dir = root / "out"
            out_dir.mkdir()

            snapshots = [
                # Attempt 1: desktop workload holds VRAM on both GPUs (reproduces run 48118479294).
                (
                    [
                        {
                            "index": 0,
                            "uuid": "GPU-ffffffff-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 8935,
                        },
                        {
                            "index": 1,
                            "uuid": "GPU-11111111-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 30273,
                        },
                    ],
                    [["1234", "desktop.exe", "88000"]],
                ),
                # Attempt 2: VRAM freed; GPU 1 has >= 66 GiB, GPU 0 has >= 38 GiB.
                (
                    [
                        {
                            "index": 0,
                            "uuid": "GPU-ffffffff-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 42000,
                        },
                        {
                            "index": 1,
                            "uuid": "GPU-11111111-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 88000,
                        },
                    ],
                    [],
                ),
            ]
            call_count = [0]
            locks_free_during_sleep: list[bool] = []
            now = [0.0]

            def fake_inventory(*_args):
                idx = min(call_count[0], len(snapshots) - 1)
                call_count[0] += 1
                return snapshots[idx]

            def fake_sleep(dt: float) -> None:
                now[0] += dt
                # Both GPU locks MUST be released while waiting for VRAM to clear.
                for name in (
                    "GPU-11111111-0000-0000-0000-000000000000.lock",
                    "GPU-ffffffff-0000-0000-0000-000000000000.lock",
                ):
                    with (locks_root / name).open("a+b") as probe:
                        got = file_lock.try_lock_handle(probe)
                        locks_free_during_sleep.append(got)
                        if got:
                            file_lock.unlock_handle(probe)

            with tp2.claim_two_gpus(
                out_dir,
                {"PUBLIC": str(public_dir)},
                wait_seconds=60,
                poll_seconds=5,
                min_free_mib=tp2.DEFAULT_QWEN38_MIN_FREE_MIB,
                inventory_fn=fake_inventory,
                monotonic=lambda: now[0],
                sleep=fake_sleep,
            ) as claim:
                self.assertEqual(claim["attempts"], 2)
                self.assertEqual(claim["min_free_mib"], list(tp2.DEFAULT_QWEN38_MIN_FREE_MIB))
                # GPU 1 (88000 MiB) must be placed first so visible CUDA ordinal 0 fits TP=1.
                self.assertEqual([g["index"] for g in claim["selected_gpus"]], [1, 0])

            self.assertEqual(locks_free_during_sleep, [True, True])

    def test_low_vram_times_out_and_releases_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public_dir = root / "Public"
            locks_root = public_dir / "SceneWorks" / "gpu-locks"
            out_dir = root / "out"
            out_dir.mkdir()
            now = [0.0]

            def low_vram_inventory(*_args):
                return (
                    [
                        {
                            "index": 0,
                            "uuid": "GPU-ffffffff-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 8935,
                        },
                        {
                            "index": 1,
                            "uuid": "GPU-11111111-0000-0000-0000-000000000000",
                            "name": "RTX PRO 6000",
                            "total_mib": 98304,
                            "free_mib": 30273,
                        },
                    ],
                    [],
                )

            def fake_sleep(dt: float) -> None:
                now[0] += dt

            with self.assertRaises(TimeoutError) as ctx:
                with tp2.claim_two_gpus(
                    out_dir,
                    {"PUBLIC": str(public_dir)},
                    wait_seconds=10,
                    poll_seconds=6,
                    min_free_mib=tp2.DEFAULT_QWEN38_MIN_FREE_MIB,
                    inventory_fn=low_vram_inventory,
                    monotonic=lambda: now[0],
                    sleep=fake_sleep,
                ):
                    pass

            msg = str(ctx.exception)
            self.assertIn("8935", msg)
            self.assertIn("30273", msg)
            self.assertIn(str(66 * 1024), msg)
            # Both locks must be released after timeout.
            for name in (
                "GPU-11111111-0000-0000-0000-000000000000.lock",
                "GPU-ffffffff-0000-0000-0000-000000000000.lock",
            ):
                with (locks_root / name).open("a+b") as probe:
                    self.assertTrue(file_lock.try_lock_handle(probe))
                    file_lock.unlock_handle(probe)


if __name__ == "__main__":
    unittest.main()
