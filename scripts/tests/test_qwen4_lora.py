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


SOURCE = lora.VERIFIER_REPLAY_SOURCE
CANDIDATE = "e" * 40
DIGEST = lora.fixture()["adapter"]["digest"]
TEXT = "Le renard roux — fox. 41739."
GPU = {"name": "mock", "driver": "1", "total_mib": 100, "compute_capability": "12.0", "uuid": "GPU-mock"}


class FixtureVerifier:
    def __init__(self, mixed=False, measured_source=SOURCE):
        self.mixed = mixed
        self.measured_source = measured_source

    def source(self, source):
        if source != self.measured_source:
            raise ValueError("unexpected fixture source")
        if self.mixed:
            return {"scope": lora.CUDA_PRESSURE_SCOPE, "observed_source_sha": source, "observed_tree": source,
                    "candidate_source_sha": CANDIDATE, "publication_tree": CANDIDATE,
                    "changed_paths": sorted(lora.CUDA_PRESSURE_PROOF_BLOBS),
                    "pressure_observation": {"source_sha": lora.CUDA_PRESSURE_OBSERVATION_SOURCE,
                                             "source_tree": "b" * 40, "changed_paths": []}}
        return {"scope": "exact-tree", "observed_source_sha": source, "observed_tree": source,
                "candidate_source_sha": source, "publication_tree": source, "changed_paths": []}

    def artifact(self, identity, archive, source, workflow, name, *, replay_profile=None):
        pressure = self.mixed and source in (CANDIDATE, lora.CUDA_PRESSURE_OBSERVATION_SOURCE) \
            and workflow == lora.QWEN4_WORKFLOW and name.startswith(f"qwen4-cuda-{source}-") and replay_profile is None
        measured = source == self.measured_source and (
            replay_profile is None or self.mixed and replay_profile in lora.QWEN4_JOBS)
        if not (archive.is_file() and identity["run_attempt"] == "1" and name and (measured or pressure)):
            raise ValueError("unexpected fixture artifact")
        return {"github_conclusion": "success", "verification": "archived_workflow_receipt"}

    def registered(self, directory, staging, request, source, name, lane):
        if source != self.measured_source or request["selection"] != name or not directory.is_relative_to(staging.resolve()):
            raise ValueError("unexpected fixture request")


def verified_assets(row, plan=None):
    plan = plan or {"snapshot": "/mock/base", "lora": {"adapter_path": "/mock/adapter"}}
    paths = {"QWEN4_SNAPSHOT": plan["snapshot"], lora.ADAPTER_ENV: plan["lora"]["adapter_path"]}
    return {name: item["pin"] | {"path": paths[name], "status": "hub_content_verified",
                                 "hub_manifest_sha256": "a" * 64, "files": item["files"]}
            for name, item in lora.asset_inventory(row).items()}


def provenance(run_id, measured_source=SOURCE):
    return {"commit": measured_source, "run_id": run_id, "run_attempt": "1", "returncode": 0}


def oracle(measured_source=SOURCE):
    receipt = {
        "schema_version": 1,
        "source_sha": measured_source,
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
        {"turn": 1, "thinking": None, "tool_calls": [], "text": TEXT, "token_ids": [3]},
        {"turn": 2, "thinking": None, "tool_calls": [], "token_ids": [4], "text": json.dumps(
            {"animal": "fox", "inventory_code": int(lora.CODE), "status": "verified"})},
    ]
    for index, reply in enumerate(replies):
        reply.update(round=int(index == 1), decode=None, prompt_tokens=index + 2,
                     sample={"peak_memory_bytes": 7, "generated_tokens": index + 1})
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


def pressure_witness(record):
    record["vision_admission_probes"] = [
        {"request_index": index, "probe_available_bytes": 1, "probe_error": "request_resource_exhausted",
         "probe_stream_events": 0, "required_bytes": record["admission_told_bytes"][index + 1],
         "physical_residual_bytes": 21, "settled_tensor_bytes": 8, "vision_loaded_before_probe": False,
         "vision_loaded_after_probe": False, "vision_loaded_after_request": False}
        for index in (2, 3)
    ]
    return record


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

    def test_chat_accepts_native_tool_tokens_and_later_reasoning(self):
        record = generation(True, True) | {"backend": "mlx"}
        replies = record["conversations"][0]["replies"]
        replies[0].update(token_ids=[], thinking=None)
        replies[0]["sample"]["generated_tokens"] = 34
        replies[2]["thinking"] = "The image and prior tool result answer the request."
        self.assertEqual(lora.check_chat(record)["tool_result"], int(lora.CODE))
        memory = lora.observed_memory(record, {})
        self.assertEqual(memory["observed_requests"][0]["generated_tokens"], 34)
        self.assertEqual(memory["requests"][0], {"turn": 0, "round": 0, "max_new_tokens": 768})

        for fields, message in (
            ({"sample": {"generated_tokens": 0}}, "did not generate"),
            ({"sample": {"generated_tokens": True}}, "did not generate"),
            ({"sample": {"generated_tokens": 769}}, "exceeded its requested"),
            ({"prompt_tokens": 0}, "no observed prompt-token count"),
            ({"tool_calls": []}, "did not invoke"),
            ({"tool_calls": replies[0]["tool_calls"] * 2}, "did not invoke"),
            ({"text": "Unwitnessed generated text."}, "only the expected tool call"),
            ({"round": 1}, "in order"),
        ):
            with self.subTest(fields=fields):
                changed = deepcopy(record)
                changed["conversations"][0]["replies"][0].update(fields)
                with self.assertRaisesRegex(ValueError, message):
                    lora.check_chat(changed)
        changed = deepcopy(record)
        changed["conversations"][0]["replies"][1]["text"] = "I do not have the result."
        with self.assertRaisesRegex(ValueError, "result was not consumed"):
            lora.check_chat(changed)
        for index in (1, 2, 3):
            changed = deepcopy(record)
            changed["conversations"][0]["replies"][index]["token_ids"] = []
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "must have streamed token IDs"):
                lora.check_chat(changed)
        for index in (2, 3):
            changed = deepcopy(record)
            changed["conversations"][0]["replies"][index]["tool_calls"] = replies[0]["tool_calls"]
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "tools-disabled turn"):
                lora.check_chat(changed)
        changed = deepcopy(record)
        changed_replies = changed["conversations"][0]["replies"]
        changed_replies[1], changed_replies[2] = changed_replies[2], changed_replies[1]
        with self.assertRaisesRegex(ValueError, "in order"):
            lora.check_chat(changed)
        replies[2]["thinking"] = None
        replies[3]["thinking"] = "Out-of-scope reasoning on the disabled turn."
        with self.assertRaisesRegex(ValueError, "thinking-enabled turns emitted no reasoning"):
            lora.check_chat(record)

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

    def matrix_archive_fixture(self, root, measured_source=SOURCE):
        reference = oracle(measured_source)
        index = {
            "source_sha": measured_source, "release_tag": "runtime-2026.12.0",
            "reference": sealed_archive(root, "reference", {"lora-reference.json": reference}, "1"),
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
                    observed = provenance(str(counter), measured_source)
                    pressure = backend == "candle" and optimized and measured_source != SOURCE
                    if pressure:
                        observed["timeout"] = False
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
                        witness = generation(optimized, adapted) | {
                            "backend": backend, "metal_device": {"active_stream": "mlx-metal", "memory_bytes": 32},
                            "mlx_switches": {"gdn": True, "pipelining": True, "device_sampler": True,
                                             "fused_rotation": False},
                            "memory_before_load": {"mlx_active_bytes": 0},
                            "memory_load": [], "memory_after_load": {"mlx_active_bytes": 4},
                        }
                        return pressure_witness(witness) if pressure else witness
                    lora.dump(source / "record.json", record(True))
                    lora.dump(source / "lora-base-record.json", record(False))
                    if not optimized:
                        (source / "reference").mkdir()
                        lora.dump(source / "reference/lora-reference.json", reference)
                        lora.dump(source / "lora-probe.json", native_probe(tier))
                    lora.dump(source / "lora-receipt.json", lora.make_receipt(source))
                    files = {path.relative_to(source).as_posix(): path.read_bytes()
                             for path in source.rglob("*") if path.is_file()}
                    index["native"].append(sealed_archive(root, mode, files, str(counter)))
                    counter += 1
        for category, cases in (("tiny", lora.TINY_CASES), ("qwen38", lora.QWEN38_CASES)):
            for name, case in cases.items():
                devices = list(lora.REGISTERED_DEVICES[case])
                model_proof = {"accepted": True, "source": {"revision": measured_source, "tree": measured_source},
                               "selected_bindings": [case], "completed": 1,
                               "cases": [{"accepted": True, "actual_devices": devices}]}
                index[category][name] = sealed_archive(root, name, {"receipt.json": model_proof}, str(counter))
                index[category][name]["proof_request"] = {"selection": case}
                counter += 1
        return index

    def test_matrix_rebuilds_complete_archive_receipts_and_rejects_mutations(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = self.matrix_archive_fixture(root)
            verifier = FixtureVerifier()
            result = lora.matrix(index, root, root / "verified", verifier)
            self.assertEqual(result["all_other_combinations"], "unqualified")
            self.assertEqual(len(result["combinations"]), 6)
            self.assertEqual(len(result["qwen4_full_target_and_isolation_proofs"]), 2)
            self.assertEqual(len(result["qwen38_regression"]), 4)
            self.assertEqual(result["qwen4_full_target_and_isolation_proofs"][0]["actual_devices"],
                             ["mlx-cpu", "mlx-metal"])
            self.assertEqual(result["combinations"][0]["quantized_difference_from_bf16"]["base"]["rmse"], .25)
            mixed = deepcopy(index)
            pressure_dir = root / "candle-bf16-optimized"
            pressure_source = lora.CUDA_PRESSURE_OBSERVATION_SOURCE
            pressure_run = lora.load(pressure_dir / "run.json") | {"commit": pressure_source, "timeout": False}
            lora.dump(pressure_dir / "run.json", pressure_run)
            for filename in ("record.json", "lora-base-record.json"):
                path = pressure_dir / filename
                record = pressure_witness(lora.load(path))
                if filename == "lora-base-record.json":
                    replies = record["conversations"][0]["replies"]
                    replies[2]["sample"]["generated_tokens"] += 11
                    replies[3]["prompt_tokens"] += 11
                lora.dump(path, record)
            pressure_receipt = lora.make_receipt(pressure_dir)
            for case in ("base", "adapted"):
                memory = pressure_receipt["memory"][case]
                memory["requests"] = memory.pop("observed_requests")
            lora.dump(pressure_dir / "lora-receipt.json", pressure_receipt)
            files = {path.relative_to(pressure_dir).as_posix(): path.read_bytes()
                     for path in pressure_dir.rglob("*") if path.is_file()}
            mixed["native"][-1] = sealed_archive(root, "candidate-cuda", files, pressure_run["run_id"])
            combined = lora.matrix(mixed, root, root / "mixed", FixtureVerifier(mixed=True))
            last = combined["combinations"][-1]
            self.assertEqual(last["artifact"]["source_sha"], SOURCE)
            endpoints = last["measured_memory_endpoints"]
            low = endpoints["fully_optimized"]
            self.assertEqual(low["artifact"]["source_sha"], pressure_source)
            self.assertEqual(low["artifact"]["observation"]["verification"], "replayed_native_cuda_pressure")
            self.assertEqual(low["memory"]["base"]["vision_admission_probes"][0]["request_index"], 2)
            resident_base = endpoints["resident_or_mandatorily_staged"]["base"]
            optimized_base = low["memory"]["base"]
            self.assertEqual(resident_base["requests"], optimized_base["requests"])
            self.assertNotEqual(resident_base["observed_requests"], optimized_base["observed_requests"])
            self.assertEqual(combined["independent_reference"]["run_id"], "1")
            path = pressure_dir / "lora-base-record.json"
            record = lora.load(path)
            record["conversations"][0]["replies"][0]["prompt_tokens"] += 13
            lora.dump(path, record)
            pressure_receipt = lora.make_receipt(pressure_dir)
            for case in ("base", "adapted"):
                memory = pressure_receipt["memory"][case]
                memory["requests"] = memory.pop("observed_requests")
            lora.dump(pressure_dir / "lora-receipt.json", pressure_receipt)
            files = {path.relative_to(pressure_dir).as_posix(): path.read_bytes()
                     for path in pressure_dir.rglob("*") if path.is_file()}
            mixed["native"][-1] = sealed_archive(root, "mismatched-cuda", files, pressure_run["run_id"])
            with self.assertRaisesRegex(ValueError, "different initial prompt-token counts in candle/bf16/base"):
                lora.matrix(mixed, root, root / "mismatched-first-prompt", FixtureVerifier(mixed=True))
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

    def test_matrix_accepts_all_fresh_receipts_from_one_exact_source(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = self.matrix_archive_fixture(root, CANDIDATE)
            result = lora.matrix(index, root, root / "fresh", FixtureVerifier(measured_source=CANDIDATE))
            self.assertEqual(result["qualification_source_sha"], CANDIDATE)
            self.assertEqual(result["source_closure"]["scope"], "exact-tree")
            self.assertEqual(len(result["combinations"]), 6)
            self.assertEqual(len(result["qwen4_full_target_and_isolation_proofs"]), 2)
            self.assertEqual(len(result["qwen38_regression"]), 4)
            for row in result["combinations"]:
                with self.subTest(backend=row["backend"], tier=row["tier"]):
                    self.assertEqual(row["artifact"]["source_sha"], CANDIDATE)
                    low = row["measured_memory_endpoints"]["fully_optimized"]
                    self.assertEqual(low["artifact"]["source_sha"], CANDIDATE)
                    expected = "native_cuda_pressure_on_publication_source" if row["backend"] == "candle" else "archived_workflow_receipt"
                    self.assertEqual(low["artifact"]["observation"]["verification"], expected)
                    for case in ("base", "adapted"):
                        self.assertEqual("vision_admission_probes" in low["memory"][case], row["backend"] == "candle")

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

    def test_verifier_replay_source_allows_only_frozen_ancestor_and_reviewed_verifier_files(self):
        observed, candidate = lora.VERIFIER_REPLAY_SOURCE, "b" * 40
        paths = sorted(lora.VERIFIER_REPLAY_PATHS)
        valid = ["observed\nrelease", observed, "\0".join(paths) + "\0", "PIN = 'observed'", "PIN = 'observed'"]
        with patch.object(lora, "git", side_effect=valid):
            closure = lora.source_closure(observed, candidate)
        self.assertEqual(closure["scope"], lora.VERIFIER_REPLAY_SCOPE)
        self.assertEqual(closure["changed_paths"], paths)
        self.assertEqual(closure["publication_tree"], "release")
        for source, actual in (
            (CANDIDATE, valid),
            (observed, [valid[0], CANDIDATE, valid[2]]),
            (observed, [valid[0], observed, valid[2] + "Cargo.lock\0"]),
            (observed, [valid[0], observed, valid[2] + ".github/workflows/real-weights.yml\0"]),
        ):
            with self.subTest(source=source, commands=actual), patch.object(lora, "git", side_effect=actual):
                with self.assertRaisesRegex(ValueError, "outside"):
                    lora.source_closure(source, candidate)
        with patch.object(lora, "git", return_value="same\nsame") as git:
            self.assertEqual(lora.source_closure(CANDIDATE, candidate)["scope"], "exact-tree")
            self.assertEqual(git.call_count, 1)

    def test_verifier_replay_source_rejects_same_file_producer_and_numerical_changes(self):
        path = Path(lora.__file__)
        source_code = path.read_text(encoding="utf-8")
        observed, candidate = lora.VERIFIER_REPLAY_SOURCE, "b" * 40
        git_result = ["observed\nrelease", observed, "scripts/release/qwen4_lora.py\0", source_code]
        for original, mutation in (
            (lora.REVISION, "a" * 40),
            ('"sampling": "greedy"', '"sampling": "random"'),
            (lora.TINY_CASES["mlx-tiny"], "another-registered-proof"),
            ('rules["multiplier"]', "500"),
            ('differences["delta_cosine_to_bf16"]', 'differences["unrelated_value"]'),
            ('== low["memory"][case]["observed_requests"][0]["prompt_tokens"]',
             '> low["memory"][case]["observed_requests"][0]["prompt_tokens"]'),
        ):
            self.assertIn(original, source_code)
            changed = source_code.replace(original, mutation, 1)
            with self.subTest(mutation=mutation), patch.object(lora, "git", side_effect=git_result + [changed]):
                with self.assertRaisesRegex(ValueError, "frozen Qwen 4 producer or numerical contract"):
                    lora.source_closure(observed, candidate)

    def test_pressure_replay_source_requires_both_reviewed_proof_blobs(self):
        observed = lora.VERIFIER_REPLAY_SOURCE
        paths = list(lora.CUDA_PRESSURE_PROOF_BLOBS)
        pressure = {"source_sha": lora.CUDA_PRESSURE_OBSERVATION_SOURCE, "source_tree": "pressure-tree"}
        for changed in (paths, paths[:1], [*paths, "Cargo.lock"], [*paths, "release/qwen4-lora-fixture.json"]):
            git_result = ["observed\nrelease", observed, "\0".join(changed) + "\0"]
            with (self.subTest(changed=changed), patch.object(lora, "git", side_effect=git_result),
                  patch.object(lora, "pressure_source_closure", return_value=pressure)):
                if changed == paths:
                    closure = lora.source_closure(observed, CANDIDATE)
                    self.assertEqual(closure["scope"], lora.CUDA_PRESSURE_SCOPE)
                    self.assertEqual(closure["pressure_observation"], pressure)
                else:
                    with self.assertRaises(ValueError):
                        lora.source_closure(observed, CANDIDATE)

    def test_pinned_pressure_source_rejects_ancestry_paths_or_blob_drift(self):
        pressure = lora.CUDA_PRESSURE_OBSERVATION_SOURCE
        paths = list(lora.CUDA_PRESSURE_PROOF_BLOBS)
        blobs = list(lora.CUDA_PRESSURE_PROOF_BLOBS.values())
        changed_paths = "scripts/release/qwen4_lora.py\0"
        valid = [pressure, changed_paths, "\n".join(blobs), "\n".join(blobs), "pressure-tree"]
        with patch.object(lora, "git", side_effect=valid):
            closure = lora.pressure_source_closure(CANDIDATE)
        self.assertEqual(closure, {"source_sha": pressure, "source_tree": "pressure-tree",
                                   "changed_paths": ["scripts/release/qwen4_lora.py"]})
        with patch.object(lora, "git", return_value=SOURCE), self.assertRaisesRegex(ValueError, "does not descend"):
            lora.pressure_source_closure(CANDIDATE)
        with (patch.object(lora, "git", side_effect=[pressure, "scripts/release/qwen4_runtime_consumer.py\0"]),
              self.assertRaisesRegex(ValueError, "approved CUDA pressure replay paths")):
            lora.pressure_source_closure(CANDIDATE)
        for index, path in enumerate(paths):
            changed = blobs.copy()
            changed[index] = "0" * 40
            for blob_side in (2, 3):
                git_result = valid.copy()
                git_result[blob_side] = "\n".join(changed)
                with self.subTest(path=path, blob_side=blob_side), patch.object(lora, "git", side_effect=git_result):
                    with self.assertRaisesRegex(ValueError, "differ from the reviewed Git blobs"):
                        lora.pressure_source_closure(CANDIDATE)

    def test_fresh_cuda_source_is_exact_and_only_for_an_optimized_anchor(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            closure = FixtureVerifier(mixed=True).source(SOURCE)
            pressure = lora.CUDA_PRESSURE_OBSERVATION_SOURCE
            for revision, route, optimized, scope, valid in (
                (SOURCE, "mlx", True, lora.CUDA_PRESSURE_SCOPE, True),
                (SOURCE, "candle", True, lora.CUDA_PRESSURE_SCOPE, True),
                (CANDIDATE, "candle", True, lora.CUDA_PRESSURE_SCOPE, True),
                (pressure, "candle", True, lora.CUDA_PRESSURE_SCOPE, True),
                (pressure, "candle", True, lora.VERIFIER_REPLAY_SCOPE, False),
                (pressure, "candle", False, lora.CUDA_PRESSURE_SCOPE, False),
                (CANDIDATE, "candle", True, lora.VERIFIER_REPLAY_SCOPE, False),
                (CANDIDATE, "candle", False, lora.CUDA_PRESSURE_SCOPE, False),
                (CANDIDATE, "mlx", True, lora.CUDA_PRESSURE_SCOPE, False),
                ("d" * 40, "candle", True, lora.CUDA_PRESSURE_SCOPE, False),
            ):
                lora.dump(directory / "run.json", {"commit": revision})
                lora.dump(directory / "plan.json", {"lora": {"route": route, "optimized_anchor": optimized}})
                with self.subTest(revision=revision, route=route, optimized=optimized, scope=scope):
                    if valid:
                        result = lora.native_source(directory, SOURCE, closure | {"scope": scope})
                        self.assertEqual(result, (route, revision, revision != SOURCE))
                    else:
                        with self.assertRaisesRegex(ValueError, "exact publication candidate"):
                            lora.native_source(directory, SOURCE, closure | {"scope": scope})
            exact = FixtureVerifier(measured_source=CANDIDATE).source(CANDIDATE)
            lora.dump(directory / "run.json", {"commit": CANDIDATE})
            for route, optimized, expected in (("candle", True, True), ("candle", False, False), ("mlx", True, False)):
                lora.dump(directory / "plan.json", {"lora": {"route": route, "optimized_anchor": optimized}})
                with self.subTest(route=route, optimized=optimized):
                    self.assertEqual(lora.native_source(directory, CANDIDATE, exact), (route, CANDIDATE, expected))

    def test_cuda_pressure_needs_typed_refusal_guard_consistency_and_release(self):
        record = pressure_witness(generation(True, False))
        run = {"returncode": 0, "timeout": False, "card": {"told_bytes": 29}}
        lora.verify_cuda_vision_pressure(record, run)
        for field, value in (
            ("request_index", 1), ("probe_available_bytes", True), ("probe_error", "different"),
            ("probe_stream_events", 1), ("required_bytes", 15), ("physical_residual_bytes", 20),
            ("vision_loaded_after_probe", True), ("vision_loaded_after_request", True),
        ):
            changed = deepcopy(record)
            changed["vision_admission_probes"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                lora.verify_cuda_vision_pressure(changed, run)
        with self.assertRaisesRegex(ValueError, "physical card guard"):
            lora.verify_cuda_vision_pressure(record, run | {"card": {"told_bytes": 30}})

    def test_fresh_cuda_archive_requires_both_pressure_receipts_and_green_workflow(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            identity = {"run_id": "1", "run_attempt": "1"}
            pressure = {"vision_admission_probes": pressure_witness(generation(True, False))["vision_admission_probes"]}
            memory = {"endpoint": "fully_optimized", "base": pressure, "adapted": pressure}
            actual = identity | {"source_sha": CANDIDATE, "backend": "candle", "memory": memory}
            outcome = {"github_conclusion": "success", "verification": "archived_workflow_receipt"}
            lora.dump(directory / "lora-receipt.json", actual)
            for receipt, status, required, message in (
                (actual | {"memory": memory | {"base": {}}}, outcome, True, "both pressure receipts"),
                (actual, outcome | {"github_conclusion": "failure"}, True, "successful workflow"),
                (actual, outcome, False, "fresh optimized CUDA observations"),
            ):
                with (self.subTest(message=message), patch.object(lora, "make_receipt", return_value=receipt),
                      self.assertRaisesRegex(ValueError, message)):
                    lora.require_bound_native(directory, identity, CANDIDATE, status,
                                              verifier_replay=False, pressure_required=required)

    def test_workflow_failure_must_be_the_known_chat_verifier_step(self):
        profile = "qwen4-mlx"
        job = {"id": 12, "conclusion": "failure", "name": lora.QWEN4_JOBS[profile], "steps": [
            {"name": lora.QWEN4_BUILD_STEP, "conclusion": "failure"},
            {"name": lora.QWEN4_UPLOAD_STEP, "conclusion": "success"},
        ]}
        jobs = [job, {"id": 13, "name": "selection", "conclusion": "success"}]
        with patch.object(lora, "actions_jobs", return_value=jobs), patch.object(
            lora, "actions_job_errors", return_value=([lora.VISIBLE_TOKEN_ERROR, "Process completed with exit code 1."], "d" * 64)
        ):
            disposition = lora.failed_verifier_job(1, 1, profile)
        self.assertEqual(disposition["github_conclusion"], "failure")
        self.assertEqual(disposition["verification"], "replayed_legacy_verifier_failure")
        for invalid in (
            jobs + [{"id": 14, "name": "unrelated", "conclusion": "failure"}],
            [job | {"name": "unrelated"}],
            [job | {"steps": [{"name": "Build different code", "conclusion": "failure"}]}],
            [job | {"steps": job["steps"] + [{"name": "second error", "conclusion": "failure"}]}],
        ):
            with patch.object(lora, "actions_jobs", return_value=invalid):
                with self.assertRaisesRegex(ValueError, "workflow did not fail solely"):
                    lora.failed_verifier_job(1, 1, profile)
        with patch.object(lora, "actions_jobs", return_value=jobs), patch.object(
            lora, "actions_job_errors", return_value=(["CUDA launch failed"], "d" * 64)
        ):
            with self.assertRaisesRegex(ValueError, "known verifier error"):
                lora.failed_verifier_job(1, 1, profile)

    def test_failed_native_replay_preserves_failure_and_rejects_failed_generation(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            base, adapted = generation(True, False), generation(True, True)
            reply = adapted["conversations"][0]["replies"][0]
            reply.update(token_ids=[], thinking=None)
            reply["sample"]["generated_tokens"] = 34
            adapted["conversations"][0]["replies"][2]["thinking"] = "The image reveals the answer."
            for name, record in (("lora-base-record.json", base), ("record.json", adapted)):
                lora.dump(directory / name, record)
            native = {"returncode": 0, "guard": {"exit": 0}}
            run = directory / "run.json"
            lora.dump(run, native)
            disposition = {"github_conclusion": "failure", "verification": "replayed_legacy_verifier_failure",
                           "legacy_error": lora.VISIBLE_TOKEN_ERROR}
            identity = {"run_id": "1", "run_attempt": "1"}

            def checked_receipt(path):
                for name in ("lora-base-record.json", "record.json"):
                    lora.check_chat(lora.load(path / name))
                return identity | {"source_sha": lora.VERIFIER_REPLAY_SOURCE, "backend": "mlx"}

            def replay(status):
                return lora.require_bound_native(directory, identity, lora.VERIFIER_REPLAY_SOURCE, status, verifier_replay=True)

            with patch.object(lora, "make_receipt", side_effect=checked_receipt):
                self.assertEqual(replay(disposition)["observation"]["github_conclusion"], "failure")
                reply["token_ids"] = [1]
                lora.dump(directory / "record.json", adapted)
                with self.assertRaisesRegex(ValueError, "authenticated legacy"):
                    replay(disposition)
                replay(disposition | {"legacy_error": lora.FIRST_TURN_THINKING_ERROR})
                reply["sample"]["generated_tokens"] = 0
                lora.dump(directory / "record.json", adapted)
                with self.assertRaisesRegex(ValueError, "did not generate"):
                    replay(disposition)
                reply["sample"]["generated_tokens"] = 34
                lora.dump(directory / "record.json", adapted)
                for failed in (native | {"returncode": 1}, native | {"guard": {"exit": 1}}):
                    lora.dump(run, failed)
                    with self.assertRaisesRegex(ValueError, "both have exited successfully"):
                        replay(disposition)

    def test_archived_receipt_requires_all_legacy_fields_to_match_raw_observations(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            for backend, source in (("mlx", SOURCE), ("candle", SOURCE),
                                    ("candle", lora.CUDA_PRESSURE_OBSERVATION_SOURCE)):
                with self.subTest(backend=backend, source=source):
                    record = generation(True, True) | {"backend": backend}
                    lora.dump(directory / "lora-base-record.json", record)
                    lora.dump(directory / "record.json", record)
                    memory = lora.observed_memory(record, {})
                    actual = {"backend": backend, "source_sha": source, "file_sha256": {"plan.json": "a" * 64},
                              "memory": {"base": memory, "adapted": deepcopy(memory)}}
                    legacy = deepcopy(actual)
                    for mode in ("base", "adapted"):
                        entry = legacy["memory"][mode]
                        entry["requests"] = entry.pop("observed_requests")
                        if source == SOURCE:
                            for request in entry["requests"]:
                                request["generated_tokens"] = 1
                        if backend == "candle" and source == SOURCE:
                            for field in lora.CUDA_PLACEMENT_FIELDS:
                                del entry[field]
                    self.assertTrue(lora.matches_legacy_receipt(deepcopy(legacy), actual, directory))
                    wrong = deepcopy(legacy)
                    wrong["memory"]["base"]["requests"][0]["generated_tokens"] = 25
                    self.assertFalse(lora.matches_legacy_receipt(wrong, actual, directory))
                    wrong = deepcopy(legacy)
                    wrong["memory"]["base"]["requests"][0]["prompt_tokens"] += 1
                    self.assertFalse(lora.matches_legacy_receipt(wrong, actual, directory))
                    wrong = deepcopy(legacy) | {"file_sha256": {"plan.json": "b" * 64}}
                    self.assertFalse(lora.matches_legacy_receipt(wrong, actual, directory))
                    if backend == "candle":
                        wrong = deepcopy(legacy)
                        wrong["memory"]["base"]["vision_encoder_loaded_at_the_end"] = True
                        self.assertFalse(lora.matches_legacy_receipt(wrong, actual, directory))

    def test_cuda_resident_replay_requires_typed_placement_and_leaves_optimized_failure_intact(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            base, adapted = generation(False, False), generation(False, True)
            for name, record in (("lora-base-record.json", base), ("record.json", adapted)):
                record["vision_encoder_loaded_at_the_end"] = True
                lora.dump(directory / name, record)
            lora.dump(directory / "run.json", {"returncode": 0, "timeout": False})
            disposition = {"github_conclusion": "failure", "verification": "replayed_legacy_verifier_failure",
                           "legacy_error": lora.CUDA_PLACEMENT_ERROR}
            identity = {"run_id": "1", "run_attempt": "1"}
            optimized = False

            def checked_receipt(path):
                records = (lora.load(path / "lora-base-record.json"), lora.load(path / "record.json"))
                lora.check_cuda_placements(records, optimized)
                for record in records:
                    lora.check_chat(record)
                return identity | {"source_sha": lora.VERIFIER_REPLAY_SOURCE, "backend": "candle",
                                   "memory": {"endpoint": "resident_or_mandatorily_staged"}}

            def replay(status):
                return lora.require_bound_native(directory, identity, lora.VERIFIER_REPLAY_SOURCE, status,
                                                 verifier_replay=True)

            with patch.object(lora, "make_receipt", side_effect=checked_receipt):
                self.assertEqual(replay(disposition)["observation"]["github_conclusion"], "failure")
                optimized = True
                with self.assertRaisesRegex(ValueError, "optimized endpoint retained"):
                    replay(disposition)
                optimized = False
                base["token_embedding_on_host"] = False
                lora.dump(directory / "lora-base-record.json", base)
                with self.assertRaisesRegex(ValueError, "host token embedding"):
                    replay(disposition)

    def test_published_tag_checks_matrix_bytes_and_exact_tree(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "matrix.json"
            tag = "runtime-2026.12.0"
            candidate = FixtureVerifier().source(SOURCE)
            lora.dump(path, {"release_tag": tag, "qualification_source_sha": SOURCE, "source_closure": candidate})
            release = {"tag_name": tag, "draft": False, "assets": [
                {"name": "qwen4-lora-matrix.json", "digest": "sha256:" + lora.sha256(path)}]}
            ref = {"object": {"type": "commit", "sha": "e" * 40}}
            with patch.object(lora, "github_api", side_effect=(release, ref)), \
                    patch.object(lora, "source_closure", side_effect=(candidate, candidate)):
                lora.check_published_source(path)
            with patch.object(lora, "github_api", side_effect=(release, ref)), \
                    patch.object(lora, "source_closure", side_effect=(candidate, candidate | {"publication_tree": "changed"})), \
                    self.assertRaisesRegex(ValueError, "differs from the verified matrix candidate"):
                lora.check_published_source(path)
            with patch.object(lora, "github_api", return_value=release | {"assets": []}), \
                    self.assertRaisesRegex(ValueError, "published matrix asset differs"):
                lora.check_published_source(path)


if __name__ == "__main__":
    unittest.main()
