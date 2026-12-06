"""No model compute: Dec 1 pilot comparison contracts, overlays, routing and verdicts."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.ci import flux1_comparison as paired
from scripts.ci import model_inference_proofs as proof
from scripts.ci import sga_adapter_comparison as source_pair
from scripts.ci import sga_dec1_pilot_comparison as pilots
from scripts.ci.model_proof_resources import CARD_SELECTION_RULE, REGISTERED_CUDA_CARDS, SELECTION_REFUSAL

UUID = next(iter(REGISTERED_CUDA_CARDS))
ALT_UUID = "GPU-a123bcde-4321-abcd-abcd-0123456789ab"
DUMMY_HEX_A = "a" * 64
DUMMY_HEX_B = "b" * 64
DUMMY_HEX_C = "c" * 64
FLUX3_COMBINED = hashlib.sha256(f"{DUMMY_HEX_A}:{DUMMY_HEX_B}:{DUMMY_HEX_C}".encode()).hexdigest()


def _preflight_row(profile, backend):
    if profile == "supra2":
        return {
            "profile": "supra2",
            "backend": backend,
            "config": deepcopy(pilots.SUPRA2_CONFIG),
            "steps": pilots.SUPRA2_STEPS,
            "guidance_bits": pilots.SUPRA2_GUIDANCE_BITS,
            "seed": pilots.SEED,
            "param_count": 707_620_624,
        }
    return {
        "profile": "flux3",
        "backend": backend,
        "config": deepcopy(pilots.FLUX3_CONFIG),
        "latent_grid": [64, 64],
        "image_tokens": 4096,
        "text_tokens": 80,
        "steps": pilots.FLUX3_STEPS,
        "alpha_bits": pilots.FLUX3_ALPHA_BITS,
        "schedule_bits": [1065353216, 1064583266, 1063237552, 1060284570, 0],
        "pag_layers": list(pilots.FLUX3_PAG_LAYERS),
        "compute_dtype": "BF16",
        "seed": pilots.SEED,
        "param_count": 5_548_681_984,
    }


def _sample_result(profile, backend, *, per_step=0.25, e2e=2.1, sha_override=None):
    plan = _preflight_row(profile, backend)
    device = pilots.EXPECTED_DEVICE[backend]
    observations = {scope: [device] for scope in pilots.EXPECTED_WORK_SCOPES[profile]}
    if profile == "supra2":
        return {
            "plan": plan,
            "sample": {
                "dtype": "F32",
                "device": device,
                "device_observations": observations,
                "output_shape": [1, 4, 64, 64],
                "output_numel": 4 * 64 * 64,
            },
            "progress": list(range(1, pilots.SUPRA2_STEPS + 1)),
            "output_sha256": sha_override or DUMMY_HEX_A,
            "timing": {"seconds_per_step": per_step, "end_to_end_seconds": e2e},
            "diagnostics": {"finite_checked": True, "param_count": plan["param_count"]},
        }
    pag_sha = sha_override or DUMMY_HEX_C
    combined = hashlib.sha256(f"{DUMMY_HEX_A}:{DUMMY_HEX_B}:{pag_sha}".encode()).hexdigest()
    return {
        "plan": plan,
        "sample": {
            "compute_dtype": "BF16",
            "denoise_dtype": "F32",
            "forward_dtype": "BF16",
            "pag_dtype": "BF16",
            "device": device,
            "device_observations": observations,
            "denoise_shape": [4096, 128],
            "pag_shape": [4096, 128],
        },
        "progress": list(range(1, pilots.FLUX3_STEPS + 1)),
        "denoise_sha256": DUMMY_HEX_A,
        "forward_sha256": DUMMY_HEX_B,
        "pag_sha256": pag_sha,
        "output_sha256": combined,
        "timing": {"seconds_per_step": per_step, "end_to_end_seconds": e2e},
        "diagnostics": {"finite_checked": True, "param_count": plan["param_count"]},
    }


def _write_verified_file(path, payload):
    data = json.dumps(payload, sort_keys=True).encode("utf-8") if not isinstance(payload, bytes) else payload
    path.write_bytes(data)
    return {"path": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class Dec1PilotComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The workspace job checks out only the candidate commit. Give the
        # metadata tests their own history and exercise Git's actual ancestry check.
        root = Path(cls.enterClassContext(TemporaryDirectory())).resolve()

        def git(*args):
            return paired.git(root, "-c", "user.name=Proof test", "-c", "user.email=test@localhost",
                              "-c", "commit.gpgsign=false", *args)

        git("init", "-q")
        git("commit", "--allow-empty", "-qm", "common ancestor")
        common = git("rev-parse", "HEAD")
        git("commit", "--allow-empty", "-qm", "divergent commit")
        cls.divergent = git("rev-parse", "HEAD")
        git("checkout", "-q", "--detach", common)
        git("commit", "--allow-empty", "-qm", "baseline")
        cls.base = git("rev-parse", "HEAD")
        (root / "candidate.txt").write_text("candidate\n", encoding="utf-8")
        git("add", "candidate.txt")
        git("commit", "-qm", "candidate")
        cls.head = git("rev-parse", "HEAD")
        cls.base_tree = git("rev-parse", cls.base + "^{tree}")
        cls.head_tree = git("rev-parse", cls.head + "^{tree}")

        cls.enterClassContext(patch.object(pilots, "ROOT", root))
        cls.enterClassContext(patch.object(pilots, "BASE", cls.base))
        cls.enterClassContext(patch.object(proof, "ROOT", root))

    def test_validate_request_routes_mlx_nax_and_cuda_card_free_or_named(self):
        self.assertEqual(
            pilots.validate_request("mlx", {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "nax"}).package("mlx"),
            "mlx-gen-supra2",
        )
        self.assertEqual(
            pilots.validate_request("mlx", {"selection": "sga-dec1-pilots", "profile": "flux3", "runner": "nax"}).package("mlx"),
            "mlx-gen-flux3",
        )
        self.assertEqual(
            pilots.validate_request("candle-cuda", {"selection": "sga-dec1-pilots", "profile": "supra2"}).package("candle-cuda"),
            "candle-gen-supra2",
        )
        self.assertEqual(
            pilots.validate_request(
                "candle-cuda",
                {"selection": "sga-dec1-pilots", "profile": "flux3", "cuda_device_uuid": ALT_UUID},
            ).package("candle-cuda"),
            "candle-gen-flux3",
        )
        bad_requests = [
            ("mlx", {"selection": "sga-dec1-pilots", "profile": "supra2"}),
            ("mlx", {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "other"}),
            ("mlx", {"selection": "sga-terminal-tier2", "profile": "supra2", "runner": "nax"}),
            ("candle-cuda", {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "nax"}),
            ("candle-cuda", {"selection": "sga-dec1-pilots", "profile": "supra2", "cuda_device_uuid": "not-a-uuid"}),
            ("candle-cuda", {"selection": "sga-dec1-pilots", "profile": "unknown"}),
            ("cpu", {"selection": "sga-dec1-pilots", "profile": "supra2"}),
        ]
        for backend, bad in bad_requests:
            with self.assertRaises(ValueError):
                pilots.validate_request(backend, bad)

    def test_plan_builds_valid_contract_for_all_four_pilot_combinations(self):
        for backend, profile, req in (
            ("mlx", "supra2", {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "nax"}),
            ("mlx", "flux3", {"selection": "sga-dec1-pilots", "profile": "flux3", "runner": "nax"}),
            ("candle-cuda", "supra2", {"selection": "sga-dec1-pilots", "profile": "supra2"}),
            ("candle-cuda", "flux3", {"selection": "sga-dec1-pilots", "profile": "flux3", "cuda_device_uuid": UUID}),
        ):
            contract = pilots.plan(backend, req, self.head)
            self.assertEqual(contract["protocol"], pilots.PROTOCOL)
            self.assertEqual(contract["asset_setup"], pilots.ASSET_SETUP)
            self.assertEqual(contract["base"], {"revision": self.base, "tree": self.base_tree})
            self.assertEqual(contract["head"], {"revision": self.head, "tree": self.head_tree})
            self.assertEqual(contract["overlay_sha256"]["base"], contract["overlay_sha256"]["head"])
            self.assertEqual(contract["expected_samples"], [name for name, _ in pilots.SAMPLES])
            if backend == "mlx":
                self.assertEqual(contract["runner"], proof.NAX_ROUTES["nax"]["labels"])
            else:
                self.assertEqual(contract["runner"], proof.RUNNERS["candle-cuda"])
                self.assertEqual(contract["settings"]["pool_cap_bytes"], pilots.POOL_CAP_BYTES[profile])

    def test_plan_cli_prints_valid_json_for_card_free_cuda_and_mlx(self):
        for backend, req in (
            ("mlx", {"selection": "sga-dec1-pilots", "profile": "flux3", "runner": "nax"}),
            ("candle-cuda", {"selection": "sga-dec1-pilots", "profile": "supra2"}),
        ):
            buf = io.StringIO()
            with patch.dict(os.environ, {"TEST_REQ": json.dumps(req)}), \
                 patch.object(sys, "argv", [
                     "sga_dec1_pilot_comparison.py", "--plan", "--backend", backend,
                     "--request-env", "TEST_REQ", "--expected-sha", self.head,
                 ]), \
                 redirect_stdout(buf):
                pilots.main()
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["selection"], pilots.SELECTION)
            self.assertEqual(parsed["asset_setup"], pilots.ASSET_SETUP)

    def test_plan_refuses_non_descendant_or_base_head(self):
        request = {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "nax"}
        with self.assertRaisesRegex(ValueError, "checked-out repository revision"):
            pilots.plan("mlx", request, self.base)
        for baseline in (self.head, self.divergent):
            with patch.object(pilots, "BASE", baseline), self.assertRaisesRegex(ValueError, "baseline"):
                pilots.plan("mlx", request, self.head)

    def test_overlay_builder_injects_common_and_cuda_pool_cap_cleanly(self):
        for profile in pilots.PROFILES:
            for backend in ("mlx", "candle-cuda"):
                cap = pilots.POOL_CAP_BYTES[profile] if backend == "candle-cuda" else None
                builder = pilots.overlay_builder(profile, cap)
                overlay_base = builder(None, "base", backend, source_pair.PROOF_BIN)
                overlay_head = builder(None, "head", backend, source_pair.PROOF_BIN)
                self.assertEqual(overlay_base, overlay_head)
                family = pilots.CRATE_FAMILY[backend]
                pkg = pilots.PACKAGES[backend, profile]
                expected_path = f"crates/media/{family}/{pkg}/src/bin/{source_pair.PROOF_BIN}.rs"
                self.assertEqual(set(overlay_base), {expected_path})
                body = overlay_base[expected_path]
                self.assertNotIn(b"__SGA_DEC1_COMMON__", body)
                self.assertNotIn(b"__SGA_CUDA_RECEIPT__", body)
                self.assertIn(b"gen_core::vector::sha256_hex", body)
                self.assertIn(b"device_observations", body)
                self.assertNotIn(b"struct PilotSha256", body)
                if backend == "candle-cuda":
                    self.assertIn(f"(0, {cap})".encode(), body)

    def test_observe_validates_supra2_and_flux3_samples_and_rejects_violations(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for profile in pilots.PROFILES:
                for backend in ("mlx", "candle-cuda"):
                    row = _sample_result(profile, backend)
                    path = root / f"{profile}-{backend}.json"
                    path.write_text(json.dumps(row), encoding="utf-8")
                    obs = pilots.observe(f"SGA_DEC1_PILOT_COMPLETE {profile}\n", path, profile, backend, 300)
                    self.assertEqual(obs["timing"]["seconds_per_step"], 0.25)

            bad_flux = _sample_result("flux3", "mlx")
            bad_flux["pag_sha256"] = bad_flux["forward_sha256"]
            bad_flux["output_sha256"] = hashlib.sha256(
                f"{bad_flux['denoise_sha256']}:{bad_flux['forward_sha256']}:{bad_flux['pag_sha256']}".encode()
            ).hexdigest()
            bad_path = root / "bad-flux.json"
            bad_path.write_text(json.dumps(bad_flux), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "PAG perturbation"):
                pilots.observe("SGA_DEC1_PILOT_COMPLETE flux3\n", bad_path, "flux3", "mlx", 600)

            bad_time = _sample_result("supra2", "mlx", per_step=2.5, e2e=2.0)
            time_path = root / "bad-time.json"
            time_path.write_text(json.dumps(bad_time), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "seconds_per_step"):
                pilots.observe("SGA_DEC1_PILOT_COMPLETE supra2\n", time_path, "supra2", "mlx", 300)

            with self.assertRaisesRegex(ValueError, "completion marker"):
                pilots.observe("wrong\n", root / "supra2-mlx.json", "supra2", "mlx", 300)

            for label, mut in (
                ("missing-obs", lambda s: s["sample"].pop("device_observations")),
                ("missing-scope", lambda s: s["sample"]["device_observations"].pop("forward_pag")),
                ("cpu-fallback", lambda s: s["sample"]["device_observations"].__setitem__("denoise", ["mlx-cpu:0", "mlx-metal:0"])),
                ("cpu-only", lambda s: s["sample"]["device_observations"].__setitem__("forward", ["mlx-cpu:0"])),
            ):
                bad_dev = _sample_result("flux3", "mlx")
                mut(bad_dev)
                dev_path = root / f"bad-{label}.json"
                dev_path.write_text(json.dumps(bad_dev), encoding="utf-8")
                with self.subTest(case=label):
                    with self.assertRaisesRegex(ValueError, "device observations"):
                        pilots.observe("SGA_DEC1_PILOT_COMPLETE flux3\n", dev_path, "flux3", "mlx", 600)

    def test_verify_preflight_validates_exact_schedule_and_rejects_bad_schedules(self):
        valid_flux = _preflight_row("flux3", "mlx")
        self.assertEqual(
            pilots.verify_preflight("SGA_DEC1_PILOT_PREFLIGHT " + json.dumps(valid_flux), "flux3", "mlx"),
            valid_flux,
        )
        valid_supra = _preflight_row("supra2", "candle-cuda")
        self.assertEqual(
            pilots.verify_preflight("SGA_DEC1_PILOT_PREFLIGHT " + json.dumps(valid_supra), "supra2", "candle-cuda"),
            valid_supra,
        )
        bad_schedules = [
            [1065353216, 1064583266, 1063237552, 1060284570],          # wrong length (steps instead of steps + 1)
            [1065353216, 1064583266, 1063237552, 1060284570, 1, 0],    # wrong length (too long)
            [1065353216, 1064583266, 1063237552, 1060284570, 1],       # non-zero final element
            [0x3F700000, 1064583266, 1063237552, 1060284570, 0],       # initial != 1.0f32 (0x3F800000)
            [1065353216, 1063237552, 1064583266, 1060284570, 0],       # non-descending intermediate steps
            [1065353216, 1064583266, 1064583266, 1060284570, 0],       # duplicate equal step (not strictly descending)
            [1065353216, 1064583266, 0, 1060284570, 0],                # zero intermediate step
            [1065353216, 0x7F800000, 1063237552, 1060284570, 0],       # Inf bits
            [1065353216, "bad", 1063237552, 1060284570, 0],            # non-int entry
        ]
        for bad_bits in bad_schedules:
            bad = dict(valid_flux, schedule_bits=bad_bits)
            with self.subTest(bad_bits=bad_bits), self.assertRaisesRegex(ValueError, "flux3 preflight"):
                pilots.verify_preflight_dict(bad, "flux3", "mlx")

        for overrides in ({"steps": 7}, {"guidance_bits": 0}, {"param_count": 0}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "supra2 preflight"):
                pilots.verify_preflight_dict(dict(valid_supra, **overrides), "supra2", "candle-cuda")

    def test_summarize_enforces_exact_order_bit_exactness_and_perf_ceilings(self):
        preflight = _preflight_row("flux3", "mlx")
        obs = {}
        for name, arm in pilots.SAMPLES:
            obs[name] = {
                "identity": {
                    "plan": deepcopy(preflight),
                    "sample": {"ok": True},
                    "progress": [1, 2, 3, 4],
                    "output_sha256": FLUX3_COMBINED,
                },
                "timing": {
                    "seconds_per_step": 1.00 if arm == "base" else 1.01,
                    "end_to_end_seconds": 4.00 if arm == "base" else 4.04,
                },
                "peaks": {"host_process_bytes": 10_000_000_000 if arm == "base" else 10_100_000_000},
            }
        verdict = pilots.summarize(obs, preflight)
        self.assertEqual(verdict["status"], "pass")

        # Inconclusive timing (one pair <= 1.02, one > 1.02)
        inc = deepcopy(obs)
        inc["pair-2-head"]["timing"]["end_to_end_seconds"] = 4.20
        self.assertEqual(pilots.summarize(inc, preflight)["status"], "inconclusive")

        # Peak > 1.02x fails immediately
        peak_fail = deepcopy(obs)
        peak_fail["pair-4-head"]["peaks"]["host_process_bytes"] = 10_300_000_000
        self.assertEqual(pilots.summarize(peak_fail, preflight)["status"], "fail")

        # Non-bit-exact head fails loudly even with faster timing
        drift = deepcopy(obs)
        drift["pair-1-head"]["identity"]["output_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "bit-exact"):
            pilots.summarize(drift, preflight)

        # Out-of-order keys fail
        with self.assertRaisesRegex(ValueError, "exact order"):
            pilots.summarize(dict(reversed(list(obs.items()))), preflight)

    def test_verify_roundtrip_and_tamper_refusal(self):
        req = {"selection": "sga-dec1-pilots", "profile": "supra2", "runner": "nax"}
        contract = pilots.plan("mlx", req, self.head)
        profile = pilots.validate_request("mlx", req)
        toolchain = {
            "rustc_version": "rustc 1.96.0",
            "cargo_version": "cargo 1.96.0",
            "native_linker": {"linker_sha256": DUMMY_HEX_A, "sdk": "15.0", "rustflags": ""},
        }
        preflight = _preflight_row("supra2", "mlx")
        preflight_stdout = "SGA_DEC1_PILOT_PREFLIGHT " + json.dumps(preflight) + "\n"
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out = root / "evidence"
            out.mkdir()
            files = {}
            obs = {}
            for idx, (name, arm) in enumerate(pilots.SAMPLES, start=1):
                guard = {
                    "returncode": 0,
                    "pid": 1000 + idx,
                    "elapsed_seconds": 3.0,
                    "peak_host_bytes": 4_000_000_000,
                    "peak_gpu_bytes": None,
                }
                res = _sample_result("supra2", "mlx", per_step=0.3, e2e=2.5)
                stdout_bytes = b"SGA_DEC1_PILOT_COMPLETE supra2\n"
                files[f"{name}.stdout.log"] = _write_verified_file(out / f"{name}.stdout.log", stdout_bytes)
                files[f"{name}.stderr.log"] = _write_verified_file(out / f"{name}.stderr.log", b"")
                files[f"{name}.supervisor.json"] = _write_verified_file(out / f"{name}.supervisor.json", guard)
                files[f"{name}.result.json"] = _write_verified_file(out / f"{name}.result.json", res)
                obs[name] = {
                    **pilots.observe(stdout_bytes.decode(), out / f"{name}.result.json", "supra2", "mlx", 300),
                    "peaks": {"host_process_bytes": guard["peak_host_bytes"]},
                }
            summary = pilots.summarize(obs, preflight)
            receipt = {
                **contract,
                "run_id": "12345",
                "run_attempt": "1",
                "accepted": True,
                "physical_claim": {"post_execution_verified": True},
                "arms": {
                    arm: {
                        **contract[arm],
                        "overlay_sha256": contract["overlay_sha256"][arm],
                        "toolchain": toolchain,
                        "build_command": ["cargo", "build"],
                        "binary_sha256": DUMMY_HEX_B,
                        "preflight_stdout": preflight_stdout,
                    }
                    for arm in pilots.ARMS
                },
                "files": files,
                "comparison_result": summary,
            }
            (out / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")

            args = type("Args", (), {"output": out, "backend": "mlx"})()
            old_env = os.environ.copy()
            try:
                os.environ["RUNNER_TEMP"] = str(root)
                os.environ["GITHUB_RUN_ID"] = "12345"
                os.environ["GITHUB_RUN_ATTEMPT"] = "1"
                pilots.verify(args, contract, profile)

                # Tampered file sha fails
                (out / "warmup-base.stderr.log").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "artifact changed"):
                    pilots.verify(args, contract, profile)
            finally:
                os.environ.clear()
                os.environ.update(old_env)

    def test_verify_allows_clean_card_selection_refusal_and_blocks_fake_claim(self):
        req = {"selection": "sga-dec1-pilots", "profile": "flux3"}
        contract = pilots.plan("candle-cuda", req, self.head)
        profile = pilots.validate_request("candle-cuda", req)
        refusal = {
            "rule": CARD_SELECTION_RULE,
            "cards": [
                {"uuid": uuid, "refusal": "insufficient free memory"}
                for uuid in sorted(REGISTERED_CUDA_CARDS, key=REGISTERED_CUDA_CARDS.get)
            ],
        }
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            out = root / "evidence"
            out.mkdir()
            receipt = {
                **contract,
                "run_id": "77",
                "run_attempt": "2",
                "accepted": False,
                SELECTION_REFUSAL: refusal,
                "arms": {},
                "files": {},
            }
            (out / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            args = type("Args", (), {"output": out, "backend": "candle-cuda"})()
            old_env = os.environ.copy()
            try:
                os.environ["RUNNER_TEMP"] = str(root)
                os.environ["GITHUB_RUN_ID"] = "77"
                os.environ["GITHUB_RUN_ATTEMPT"] = "2"
                pilots.verify(args, contract, profile)

                receipt["physical_claim"] = {"post_execution_verified": False}
                (out / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "refused card selection"):
                    pilots.verify(args, contract, profile)
            finally:
                os.environ.clear()
                os.environ.update(old_env)
