"""Metadata-only preflight of the dedicated Qwen 4 LoRA terminal evidence."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.release import qwen4_acceptance as acceptance
from scripts.release import qwen4_lora as lora


SOURCE = "f" * 40
DIGEST = lora.fixture()["adapter"]["digest"]
TEXT = "Le renard roux — fox. 41739."
GPU = {"name": "mock", "driver": "1", "total_mib": 100, "compute_capability": "12.0", "uuid": "GPU-mock"}


class FixtureVerifier:
    def source(self, source):
        if source != SOURCE:
            raise ValueError("unexpected fixture source")

    def artifact(self, identity, archive, source, workflow, name):
        if not (archive.is_file() and identity["run_attempt"] == "1" and source == SOURCE and name):
            raise ValueError("unexpected fixture artifact")

    def registered(self, directory, staging, request, source, name, lane):
        if request["selection"] != name or not directory.is_relative_to(staging.resolve()):
            raise ValueError("unexpected fixture request")


def verified_assets(row, plan=None):
    plan = plan or {"snapshot": "/mock/base", "lora": {"adapter_path": "/mock/adapter"}}
    paths = {"QWEN4_SNAPSHOT": plan["snapshot"], lora.ADAPTER_ENV: plan["lora"]["adapter_path"]}
    return {name: item["pin"] | {"path": paths[name], "status": "hub_content_verified",
                                 "hub_manifest_sha256": "a" * 64, "files": item["files"]}
            for name, item in lora.asset_inventory(row).items()}


def provenance(run_id):
    return {"commit": SOURCE, "run_id": run_id, "run_attempt": "1", "returncode": 0}


def oracle():
    receipt = {
        "schema_version": 1,
        "source_sha": SOURCE,
        "adapter_digest": DIGEST,
        "base_identity": lora.fixture()["base"],
        "dtype": "bfloat16",
        "versions": lora.fixture()["reference_versions"],
        "run_id": "1",
        "run_attempt": "1",
        "ids": [5, 6],
        "positions": [[0, 1]] * 3,
        "base": {"sdpa": [1.] * lora.VOCAB_SIZE, "eager": [1.001] * lora.VOCAB_SIZE},
        "adapted": {"sdpa": [2.] * lora.VOCAB_SIZE, "eager": [2.002] * lora.VOCAB_SIZE},
        "assets": verified_assets(lora.source("candle", "bf16")),
        "execution": {"argv": ["python", "proof.py", "--snapshot", "/mock/base", "--adapter", "/mock/adapter"],
                      "device": GPU},
    }
    return receipt | {"tolerance": lora.reference_limits(receipt)}


def generation(optimized, adapted):
    replies = [
        {"turn": 0, "thinking": "I will look up the exact part.", "token_ids": [1],
         "tool_calls": [{"name": "get_part_price", "arguments": {"part_number": lora.PART}}], "text": ""},
        {"turn": 0, "thinking": None, "tool_calls": [], "text": lora.CODE, "token_ids": [2]},
        {"turn": 1, "tool_calls": [], "text": TEXT, "token_ids": [3]},
        {"turn": 2, "thinking": None, "tool_calls": [], "token_ids": [4], "text": json.dumps(
            {"animal": "fox", "inventory_code": int(lora.CODE), "status": "verified"})},
    ]
    for index, reply in enumerate(replies):
        reply.update(round=int(index == 1), decode=None, prompt_tokens=index + 2,
                     sample={"peak_memory_bytes": 7})
    return {
        "adapter_digest": DIGEST if adapted else None,
        "token_embedding_on_host": True,
        "vision_encoder_loaded_at_the_end": False,
        "proposers": [] if optimized else ["mtp"],
        "load": {"prefix_cache_bytes": 0 if optimized else 10,
                 "fallbacks": ["mtp: no room for the head (mock)"] if optimized else []},
        "device_bytes_before_load": 0,
        "device_bytes_after_load": 4,
        "device_bytes_load_peak": 5,
        "load_estimate": {"required_bytes": 4, "device_required_bytes": 4},
        "load_admission_cap_bytes": 3 if optimized else None,
        "physical_admission_cap_bytes": 29 if optimized else None,
        "admission_told_bytes": [29, 16, 16, 16, 16] if optimized else None,
        "memory_requests": [{"admission_told_bytes": 16, "parts": [], "error": None,
                             "before": {"mlx_active_bytes": 4}, "after": {"mlx_active_bytes": 4}}
                            for _ in replies] if optimized else [],
        "conversations": [{"id": "adapted-chat", "error": None, "replies": replies}],
    }


def native_probe(tier):
    offset = {"bf16": 0., "q8": .125, "q4": .250}[tier]
    trace = {"ids": [5, 6], "positions": [[0, 1]] * 3}
    return {
        "adapter_digest": DIGEST,
        "base": trace | {"logits": [1. + offset] * lora.VOCAB_SIZE},
        "adapted": trace | {"logits": [2. + offset] * lora.VOCAB_SIZE},
        "reloaded_base": trace | {"logits": [1. + offset] * lora.VOCAB_SIZE},
        "base_tokens": [2],
        "reloaded_base_tokens": [2],
        "adapted_tokens": [3, 4],
        "cold_decode_prefix_hits": [0, 0, 0],
        "cache_and_draft": {
            "prefix": {"warm_hit_tokens": 5, "cold_hit_tokens": 0, "warm_tokens": [3], "cold_tokens": [3]},
            "mtp": {"proposer": "mtp", "proposed_tokens": 2, "tokens": [3, 4]},
        },
        "batch": {"expected": [[3, 4], [4]], "tokens": [[3, 4], [4]]},
        "recovery": {
            "request_refusal": "RequestResourceExhausted", "after_refusal": [3, 4], "pre_cancel": "Canceled",
            "mid_stream_finish": "Cancelled", "partial_tokens": [3], "after_cancellation": [3, 4],
        },
    }


def sealed_archive(root, name, documents, run_id):
    archive = root / f"{name}.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for path, document in documents.items():
            if isinstance(document, bytes):
                output.writestr(path, document)
            else:
                data = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
                output.writestr(path, data.encode("utf-8"))
    return {
        "archive": archive.name,
        "artifact": {"run_id": run_id, "run_attempt": "1", "artifact_id": run_id,
                     "artifact_sha256": lora.sha256(archive)},
    }


class Qwen4LoRATest(unittest.TestCase):
    def plan(self, directory, profile, inputs):
        return acceptance.plan({
            acceptance.REQUEST_ENV: json.dumps(inputs), "QWEN4_PROFILE": profile,
            "MODEL_PROOF_HUB_ROOT": str(directory),
        })

    def test_dispatch_plan_enforces_pins_and_routing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            reference, scenario = self.plan(root, "qwen4-reference", {"lora": "reference"})
            self.assertIn(lora.ADAPTER_ENV, reference["hub_snapshots"])
            self.assertEqual(scenario, lora.scenario())
            for backend, profile in (("mlx", "qwen4-mlx"), ("candle", "qwen4-cuda")):
                plan, _ = self.plan(root, profile, {"lora": "q8", "reference_run": "1"})
                self.assertEqual(plan["model"], lora.hub(lora.source(backend, "q8")))
            lora_args = {"lora": "bf16", "optimized_anchor": True, "card_free_gib": 76}
            plan, _ = self.plan(root, "qwen4-cuda", lora_args)
            self.assertTrue(plan["lora"]["optimized_anchor"])
            for profile, invalid in (
                ("qwen4-cuda", {"lora": "q8"}),
                ("qwen4-mlx", {"lora": "q8", "reference_run": "1", "mac_runner": "rw-llm"}),
                ("qwen4-mlx", {"lora": "q8", "reference_run": "1", "model": "alternative"}),
                ("qwen4-mlx", {"lora": "q8", "reference_run": "1", "mac_memory_gib": 64}),
                ("qwen4-cuda", lora_args | {"card_free_gib": [70, 71]}),
                ("qwen4-reference", {"lora": "reference", "reference_run": "1"}),
            ):
                with self.subTest(profile=profile, invalid=invalid), self.assertRaises(ValueError):
                    self.plan(root, profile, invalid)

    def test_independent_tolerance_rejects_ignored_adapter_or_shifted_prompt(self):
        reference = oracle()
        good = native_probe("bf16")
        self.assertTrue(all(row["passed"] for row in lora.comparison(reference, good).values()))
        missing = deepcopy(good)
        missing["adapted"] = missing["base"]
        self.assertFalse(lora.comparison(reference, missing)["adapter_delta"]["passed"])
        bad = deepcopy(good)
        bad["adapted"]["ids"] = [5, 7]
        with self.assertRaisesRegex(ValueError, "different token IDs"):
            lora.comparison(reference, bad)
        reference["tolerance"]["adapted"]["limit"] *= 100
        with self.assertRaisesRegex(ValueError, "tolerance"):
            lora.verified_reference(reference, SOURCE)

    def test_chat_and_request_safety_are_substantive(self):
        record = generation(False, True)
        self.assertEqual(lora.check_chat(record)["image_reply"], TEXT)
        record["conversations"][0]["replies"][-1]["text"] = '{"animal":"fox","inventory_code":41739}'
        with self.assertRaisesRegex(ValueError, "schema"):
            lora.check_chat(record)
        probe = native_probe("bf16")
        lora.check_probes(probe)
        for key in ("pre_cancel", "mid_stream_finish", "request_refusal", "after_refusal"):
            changed = deepcopy(probe)
            changed["recovery"][key] = "mutated"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "did not recover"):
                lora.check_probes(changed)
        probe["cache_and_draft"]["mtp"]["proposed_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "MTP"):
            lora.check_probes(probe)

    def test_matrix_rebuilds_complete_archive_receipts_and_rejects_mutations(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = {
                "source_sha": SOURCE, "release_tag": "runtime-2026.12.0",
                "reference": sealed_archive(root, "reference", {"lora-reference.json": oracle()}, "1"),
                "native": [],
                "tiny": {},
                "qwen38": {},
            }
            counter = 2
            for backend in lora.BACKENDS:
                profile = "qwen4-mlx" if backend == "mlx" else "qwen4-cuda"
                for tier in lora.TIERS:
                    for optimized in (False, True):
                        mode = f"{backend}-{tier}-{'optimized' if optimized else 'resident'}"
                        source = root / mode
                        source.mkdir()
                        observed = provenance(str(counter))
                        if backend == "mlx":
                            observed["guard"] = {"max_process_lifetime_max_bytes": 9}
                            observed["metal_host"] = {"model": "mock", "soc": "mock", "os_build": "1"}
                        else:
                            observed.update(device=GPU | {"uuid": f"GPU-mock-{counter}"},
                                            engine_controls=dict.fromkeys(lora.CUDA_SWITCHES), weight_bytes=4,
                                            windows_memory={"samples": 1, "shared_peak_bytes": 0,
                                                            "dedicated_peak_bytes": 8})
                        inputs = {"lora": tier, "reference_run": "1"}
                        if optimized:
                            if backend == "mlx":
                                inputs = {"lora": tier, "optimized_anchor": True, "mac_memory_gib": 64}
                                observed["mac"] = {"available_bytes": 30, "working_set_bytes": 30}
                            else:
                                inputs = {"lora": tier, "optimized_anchor": True, "card_free_gib": 40}
                                observed["card"] = {
                                    "asked_bytes": 30, "free_before_bytes": 31, "told_bytes": 29,
                                    "right_before": {"free_bytes": 30, "lowest_held_on_card_bytes": 1,
                                                     "held_bytes": 1},
                                    "during": {"lowest_free_bytes": 20, "lowest_held_on_card_bytes": 1},
                                    "right_after": {"free_bytes": 30},
                                }
                        plan, scenario = self.plan(root, profile, inputs)
                        lora.dump(source / "scenario.json", scenario)
                        plan["scenario_sha256"] = lora.sha256(source / "scenario.json")
                        observed["argv"] = ["binary", "lora-anchor" if optimized else "lora-qualify",
                                            plan["snapshot"], plan["lora"]["adapter_path"], DIGEST,
                                            "scenario", "record"]
                        lora.dump(source / "plan.json", plan)
                        lora.dump(source / "run.json", observed)
                        assets = verified_assets(lora.source(backend, tier), plan)
                        stage = {name: asset | {"manifest_sha256": asset["hub_manifest_sha256"], "files": [
                            {"path": path, "bytes": file["bytes"], "kind": "lfs_sha256", "digest": file["sha256"]}
                            for path, file in asset["files"].items()]} for name, asset in assets.items()}
                        lora.dump(source / "hub-snapshots-receipt.json", {"snapshots": stage})
                        lora.dump(source / "lora-verified-assets.json", assets)
                        def record(adapted):
                            return generation(optimized, adapted) | {
                                "backend": backend, "metal_device": {"active_stream": "mlx-metal", "memory_bytes": 32},
                                "mlx_switches": {"gdn": True, "pipelining": True, "device_sampler": True,
                                                 "fused_rotation": False},
                                "memory_before_load": {"mlx_active_bytes": 0},
                                "memory_load": [], "memory_after_load": {"mlx_active_bytes": 4},
                            }
                        lora.dump(source / "record.json", record(True))
                        lora.dump(source / "lora-base-record.json", record(False))
                        if not optimized:
                            (source / "reference").mkdir()
                            lora.dump(source / "reference/lora-reference.json", oracle())
                            lora.dump(source / "lora-probe.json", native_probe(tier))
                        lora.dump(source / "lora-receipt.json", lora.make_receipt(source))
                        files = {path.relative_to(source).as_posix(): path.read_bytes()
                                 for path in source.rglob("*") if path.is_file()}
                        index["native"].append(sealed_archive(root, mode, files, str(counter)))
                        counter += 1
            for category, cases in (("tiny", lora.TINY_CASES), ("qwen38", lora.QWEN38_CASES)):
                for name, case in cases.items():
                    devices = list(lora.REGISTERED_DEVICES[case])
                    model_proof = {"accepted": True, "source": {"revision": SOURCE, "tree": SOURCE},
                                   "selected_bindings": [case], "completed": 1,
                                   "cases": [{"accepted": True, "actual_devices": devices}]}
                    index[category][name] = sealed_archive(root, name, {"receipt.json": model_proof}, str(counter))
                    index[category][name]["proof_request"] = {"selection": case}
                    counter += 1
            verifier = FixtureVerifier()
            result = lora.matrix(index, root, root / "verified", verifier)
            self.assertEqual(result["all_other_combinations"], "unqualified")
            self.assertEqual(len(result["combinations"]), 6)
            self.assertEqual(len(result["qwen4_full_target_and_isolation_proofs"]), 2)
            self.assertEqual(len(result["qwen38_regression"]), 4)
            self.assertEqual(result["qwen4_full_target_and_isolation_proofs"][0]["actual_devices"],
                             ["mlx-cpu", "mlx-metal"])
            self.assertEqual(result["combinations"][0]["quantized_difference_from_bf16"]["base"]["rmse"], .25)
            rebuilt = deepcopy(index)
            rebuilt["native"].pop()
            with self.assertRaisesRegex(ValueError, "both measured"):
                lora.matrix(rebuilt, root, root / "missing", verifier)
            ignored = deepcopy(index)
            q4_dir = root / "mlx-q4-resident"
            probe = lora.load(q4_dir / "lora-probe.json")
            probe["adapted"] = probe["base"]
            lora.dump(q4_dir / "lora-probe.json", probe)
            rebuilt_files = {path.relative_to(q4_dir).as_posix(): path.read_bytes()
                             for path in q4_dir.rglob("*") if path.is_file()}
            ignored["native"][0] = sealed_archive(root, "mutated-q4", rebuilt_files, "2")
            with self.assertRaisesRegex(ValueError, "changed no logits"):
                lora.matrix(ignored, root, root / "ignored-adapter", verifier)
            index["reference"]["artifact"]["artifact_sha256"] = hashlib.sha256(b"wrong").hexdigest()
            with self.assertRaisesRegex(ValueError, "does not match"):
                lora.matrix(index, root, root / "mutation", verifier)

    def test_registered_proof_requires_the_exact_witnesses_for_its_binding(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            artifact = {"run_id": "1"}
            for binding, valid, invalid in (
                (lora.TINY_CASES["mlx-tiny"], ["mlx-metal", "mlx-cpu"],
                 (["mlx-cpu"], ["mlx-metal"], ["mlx-metal", "mlx-metal"], ["mlx-cpu", "mlx-metal", "candle-cuda"])),
                (lora.QWEN38_CASES["mlx-real"], ["mlx-metal"],
                 (["mlx-cpu"], ["mlx-cpu", "mlx-metal"])),
                (lora.QWEN38_CASES["candle-micro"], ["candle-cuda"],
                 (["candle-cpu"], ["candle-cpu", "candle-cuda"])),
            ):
                receipt = {"accepted": True, "source": {"revision": SOURCE, "tree": SOURCE},
                           "selected_bindings": [binding], "completed": 1,
                           "cases": [{"accepted": True, "actual_devices": valid}]}
                lora.dump(directory / "receipt.json", receipt)
                result = lora.registered_proof(directory, artifact, binding, SOURCE)
                self.assertEqual(result["actual_devices"], sorted(valid))
                for devices in invalid:
                    with self.subTest(binding=binding, devices=devices):
                        receipt["cases"][0]["actual_devices"] = devices
                        lora.dump(directory / "receipt.json", receipt)
                        with self.assertRaisesRegex(ValueError, "expected device witnesses"):
                            lora.registered_proof(directory, artifact, binding, SOURCE)

    def test_live_metadata_rejects_wrong_and_stale_run(self):
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "p.zip"
            archive.write_bytes(b"zip")
            identity = {"run_id": "7", "run_attempt": "1", "artifact_id": "8", "artifact_sha256": lora.sha256(archive)}
            run = {"id": 7, "run_attempt": 1, "head_sha": SOURCE, "path": lora.QWEN4_WORKFLOW,
                   "event": "workflow_dispatch", "status": "completed", "conclusion": "success"}
            artifact = {"id": 8, "name": "proof", "digest": "sha256:" + identity["artifact_sha256"],
                        "size_in_bytes": archive.stat().st_size, "expired": False,
                        "workflow_run": {"id": 7, "head_sha": SOURCE}}
            verifier = lora.LiveProofs()
            with patch.object(lora, "github_api", side_effect=(run, artifact)):
                verifier.artifact(identity, archive, SOURCE, lora.QWEN4_WORKFLOW, "proof")
            for changed in ({"head_sha": "e" * 40}, {"run_attempt": 2}, {"conclusion": "failure"}):
                with patch.object(lora, "github_api", side_effect=(run | changed, artifact)), \
                        self.assertRaisesRegex(ValueError, "exact qualification source"):
                    verifier.artifact(identity, archive, SOURCE, lora.QWEN4_WORKFLOW, "proof")
            with patch.object(lora, "github_api", side_effect=(run, artifact | {"expired": True})), \
                    self.assertRaisesRegex(ValueError, "exact Actions artifact"):
                verifier.artifact(identity, archive, SOURCE, lora.QWEN4_WORKFLOW, "proof")

    def test_published_tag_checks_matrix_bytes_and_exact_tree(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "matrix.json"
            tag = "runtime-2026.12.0"
            lora.dump(path, {"release_tag": tag, "qualification_source_sha": SOURCE})
            release = {"tag_name": tag, "draft": False, "assets": [
                {"name": "qwen4-lora-matrix.json", "digest": "sha256:" + lora.sha256(path)}]}
            ref = {"object": {"type": "commit", "sha": "e" * 40}}
            with patch.object(lora, "github_api", side_effect=(release, ref)), \
                    patch.object(lora.subprocess, "check_output", return_value="same\nsame\n"):
                lora.check_published_source(path)
            with patch.object(lora, "github_api", side_effect=(release, ref)), \
                    patch.object(lora.subprocess, "check_output", return_value="same\nchanged\n"), \
                    self.assertRaisesRegex(ValueError, "differs from what was measured"):
                lora.check_published_source(path)
            with patch.object(lora, "github_api", return_value=release | {"assets": []}), \
                    self.assertRaisesRegex(ValueError, "published matrix asset differs"):
                lora.check_published_source(path)


if __name__ == "__main__":
    unittest.main()
