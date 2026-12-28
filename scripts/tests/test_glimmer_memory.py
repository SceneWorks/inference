"""Metadata and synthetic receipt refusal tests. No learned model is loaded."""
import copy
from pathlib import Path, PureWindowsPath
import tempfile
import unittest

from scripts.release import glimmer_memory as memory
from scripts.ci import glimmer_app_build as app_build, glimmer_quant_native as native
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
from scripts.media_campaign_supervisor import runtime_guarded_admission, load_policy, darwin_host_memory
from scripts.release.qwen4_lora import CUDA_SWITCHES


class GlimmerMemoryTests(unittest.TestCase):
    def plan(self, backend="mlx", build="bf16", adapted=True, draft=True):
        return memory.make_plan("a" * 40, backend, build, adapted, draft,
                                device_index=0 if backend == "candle-cuda" else None,
                                host_gib=96, device_gib=80 if backend == "candle-cuda" else None)

    def test_inventory_and_explicit_modes(self):
        rows = memory.inventory()
        self.assertEqual(len(rows), 28)
        self.assertEqual(len({(r["backend"], r["build"], r["adapter"], r["draft"]) for r in rows}), 28)
        for row in rows:
            self.assertEqual(list(row["endpoints"]), ["resident", "optimized"])
        self.assertEqual(self.plan("candle-cuda", "candle_q8")["endpoints"],
                         {"resident": "w8a16-bf16kv", "optimized": "w8a16-bf16kv"})
        plan = self.plan("candle-cuda", "int4")
        self.assertEqual(plan["endpoints"], {"resident": "w4a16-bf16kv", "optimized": "w4a8-q4kv"})
        self.assertEqual(plan["adapter"]["origin"], "int4")
        self.assertIn("INT4-assistant", plan["draft"]["repository"])
        self.assertGreater(len(plan["geometry"]["conversations"][0]["turns"][0]["text"].split()), 16384)
        self.assertEqual(plan["geometry"]["conversations"][0]["thinking"], "default")
        with self.assertRaises(ValueError):
            self.plan("mlx", "nvfp4")
        incomplete = {"source_sha": "a" * 40, "backend": "mlx", "build": "bf16", "adapter": False,
                      "draft": False, "device_index": None, "host_gib": 96, "device_gib": None}
        with self.assertRaises(ValueError):
            memory.dispatch_plan(incomplete)

    def test_exact_cold_native_inventory(self):
        from scripts.ci import glimmer_model_snapshot as snapshots
        for backend, build in (("mlx", "bf16"), ("mlx", "int4"), ("candle-cuda", "nvfp4"),
                               ("mlx", "mlx_q8"), ("candle-cuda", "candle_q8")):
            plan = self.plan(backend, build)
            shared = snapshots.staged_model(build)
            self.assertEqual(plan["native_model"], shared)
            self.assertEqual(plan["base"]["files"], [{"path": name, "sha256": shared["sha256"][name],
                "size": shared["file_sizes"][name]} for name in sorted(shared["sha256"])])
            self.assertEqual(memory.select(plan["base"]["files"], "path", "tokenizer.json")["sha256"],
                             "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d")
        plain = self.plan(adapted=False, draft=False)
        self.assertEqual(plain["geometry"]["conversations"][0]["speculative"], "off")

    def supervision(self, path, limits, cuda):
        admission = runtime_guarded_admission(load_policy(path))
        admission["hostAvailableBytes"] = limits["childFootprintCapBytes"] + limits["hostFreeReserveBytes"]
        process = dict(pid=12, returncode=0, peak_host_bytes=200, peak_gpu_bytes=None,
                       host_free_at_launch=admission["hostAvailableBytes"], gpu_free_at_launch=None,
                       elapsed_seconds=10., admission=admission,
                       samples=[dict(phase="process-sample", peak_bytes=200)])
        if cuda:
            uuid = limits["cudaDeviceUuid"]
            admission.update(gpuAvailableBytes=limits["childGpuCapBytes"] + limits["gpuFreeReserveBytes"],
                             originalClaimDeadlineMonotonic=42.)
            owned = dict(scope="supervisor-owned-windows-job", root_pid=12, root_returncode=0,
                         waited_returncode=0, job_member_pids=[], owned_pids=[])
            process.update(gpu_free_at_launch=admission["gpuAvailableBytes"], owned_completion=owned)
            process["samples"].append(dict(phase="cuda-global-used-upper-bound-sample", cudaDeviceUuid=uuid,
                gpuFreeBytes=limits["gpuFreeReserveBytes"], childGlobalUsedGrowthBytes=130))
            claim = dict(activity_profile="non-isolated-correctness-headroom", device_uuid=uuid,
                         physical_index=REGISTERED_CUDA_CARDS[uuid], lease_released=True,
                         post_execution_verified=True, owned_execution_completion=owned,
                         claim_deadline_monotonic=42.)
        else:
            pages = dict(freePages=admission["hostAvailableBytes"] // 4096, speculativePages=0,
                         purgeablePages=0, inactivePages=0, fileBackedPages=0, anonymousPages=0,
                         throttledPages=0, activePages=0)
            admission["hostMemoryComponents"] = darwin_host_memory(4096, pages)
            claim = dict(protocol=native.METAL_PROTOCOL, post_execution_verified=True, borrowed=False,
                         census="existing yue2_precision_proof.metal_census; no universal process-coverage claim")
        return dict(process=process, device_claim=claim)

    @staticmethod
    def explicit_selection(draft):
        """`AdaptiveSpeculativeReport::explicit(..).to_wire_json()`, which both backends attach to every reply."""
        proposer, depth = ("block_draft", memory.DRAFT_DEPTH) if draft else ("none", 0)
        kept = {f"{when}_{key}": value for when in ("initial", "final") for key, value in (("proposer", proposer), ("depth", depth))}
        moved = {f"{side}_{key}": value for side in ("from", "to") for key, value in (("proposer", proposer), ("depth", depth))}
        return {"adaptive": False, "candidates": [proposer], **kept, "depth_changes": 0, "proposer_switches": 0,
                "lookup_cascade_steps": 0, "lookup_cascade_accepted": 0, "plain_reason": None if draft else "speculative: off",
                "events": [{"token_offset": 0, "verify_step": 0, "kind": "selected" if draft else "stayed_plain", **moved, "reason": "explicit"}],
                "cost": None}

    def fake_pair(self, root: Path, backend="mlx", adapted=True, draft=True):
        cuda = backend == "candle-cuda"
        plan = self.plan(backend, "int4" if cuda else "bf16", adapted, draft)
        memory.dump(root / "plan.json", plan)
        if cuda:
            uuid = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == plan["device_index"])
            hardware = {"uuid": uuid, "index": "0", "name": "synthetic", "driver_version": "synthetic",
                        "memory.total": "98304", "compute_cap": "12.0"}
        else:
            hardware = {"model": "synthetic", "soc": "Apple M5 Max", "os_build": "synthetic", "total_bytes": str(128 * memory.GIB)}
        for endpoint in memory.ENDPOINTS:
            directory = root / endpoint
            directory.mkdir()
            request = memory.endpoint_request(plan, endpoint, "/test/pinned", "/test/draft" if draft else None,
                                              "/test/adapter" if adapted else None)
            memory.dump(directory / "request.json", request)
            memory.dump(directory / "scenario.json", plan["geometry"])
            limits = memory.policy(plan, hardware)
            memory.dump(directory / "policy.json", limits)
            estimate = {"device_required_bytes": 100, "host_required_bytes": 100} if cuda else {"required_bytes": 100, "working_room_bytes": 10}
            argv = memory.command(PureWindowsPath("D:/capture.exe"), PureWindowsPath(f"D:/evidence/{endpoint}")) if cuda else memory.command(Path("/test/capture"), directory)
            memory.dump(directory / "run.json", {"source_sha": plan["source_sha"], "source_identity": {"revision": plan["source_sha"], "tree": "c"*40},
                "run_id": "1", "run_attempt": "1", "binary_sha256": "b" * 64, "argv": argv, "hardware": hardware,
                "load_estimate": estimate, "supervision": self.supervision(directory / "policy.json", limits, cuda),
                "engine_controls": dict.fromkeys(CUDA_SWITCHES) if cuda else {}})
            resident = endpoint == "resident"
            placement = "resident" if resident else "sequential"
            settled = {"build": plan["build"], "endpoint": endpoint, "mode": request["mode"], "repository": request["repository"],
                "revision": request["revision"], "config_sha256": request["config_sha256"], "draft_source": request["draft_path"],
                "block_draft": {"source": request["draft_path"], "refusal": None} if draft else None,
                "adapter": {"adapter_digest": request["adapter_digest"]} if adapted else None, "cuda_graphs": None,
                "layer_residency": placement, "offload_policy": placement, "prefix_cache_bytes": memory.GIB if resident else 0}
            committed = {"vision_resident": resident, "prefix_cache_resident_bytes": 0, "stream": None if resident else
                         {"layers_materialized": 52, "view_drains": 52, "completed_passes": 1, "layers_in_last_pass": 52}}
            sample = {"ttft_ms": 1, "prefill_ms": 1, "decode_ms": 1, "decode_tok_s": 1, "wall_ms": 2,
                      "generated_tokens": memory.BUDGET, "memory_before_bytes": 100, "peak_memory_bytes": 130}
            reply = {"turn": 0, "round": 0, "prompt_tokens": 20000, "sample": sample, "finish_reason": "length", "token_ids": [1],
                     "timing_source": "backend", "decode": {"proposer": "block_draft" if draft else "none",
                        "draft_tokens": memory.DRAFT_DEPTH if draft else None, "draft": None, "fallbacks": [],
                        "speculative_demoted_at": None, "adaptive_speculative": self.explicit_selection(draft),
                        "proposed_tokens": 10 if draft else 0, "accepted_tokens": 4 if draft else 0}}
            cap = plan["device_cap_bytes"] or plan["host_cap_bytes"]
            record = {"backend": "candle" if cuda else "mlx",
                "glimmer": settled, "glimmer_committed": committed, "glimmer_draft_max_depth": 15 if draft else None,
                "proposers": ["block_draft"] if draft else [], "conversations": [{"id": "representative", "error": None,
                    "speculative": plan["geometry"]["conversations"][0]["speculative"], "replies": [reply]}], "load_estimate": estimate,
                "device_bytes_before_load": 0, "device_bytes_after_load": 100, "device_bytes_load_peak": 120,
                "load_admission_cap_bytes": cap, "physical_admission_cap_bytes": cap,
                "load_seconds": 1, "memory": {"source": "cuda_allocators_in_use" if cuda else "mlx_allocator", "peak": "backend_high_water"}}
            if cuda:
                record.update(glimmer_cuda_device={"ordinal": 0, "uuid": uuid, "visibility": uuid, "compute_capability": [12, 0]},
                              admission_told_bytes=[cap, cap-100], last_request_pool_reserved_bytes_peak=150)
            else:
                record.update(metal_device={"active_stream": "mlx-metal"}, app_build=app_build.expected("Apple M5 Max"),
                              mlx_switches=dict.fromkeys(("gdn", "pipelining", "device_sampler", "fused_rotation"), True),
                              memory_requests=[{"admission_told_bytes": cap-100}])
            memory.dump(directory / "record.json", record)

    def test_pair_receipt_and_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.fake_pair(directory)
            receipt = memory.verify_pair(directory)
            self.assertEqual(receipt["endpoints"]["resident"]["memory"]["load_peak_bytes"], 120)
            self.assertEqual(receipt["endpoints"]["optimized"]["geometry"], receipt["endpoints"]["resident"]["geometry"])
            record_path = directory / "optimized/record.json"
            original = memory.load(record_path)
            for mutate in (
                lambda r: r["glimmer"].update(mode="w4a8-q4kv"),
                lambda r: r["glimmer"].update(draft_source=None),
                lambda r: r["glimmer"].update(offload_policy="resident"),
                lambda r: r["glimmer_committed"]["stream"].update(view_drains=51),
                lambda r: r["glimmer_committed"]["stream"].update(completed_passes=2),
                lambda r: r["glimmer"].update(block_draft=None),
                lambda r: r.update(glimmer_draft_max_depth=7),
                lambda r: r["conversations"][0]["replies"][0]["decode"].update(draft_tokens=7),
                lambda r: r["conversations"][0]["replies"][0]["decode"].update(fallbacks=["clamped"]),
                lambda r: r["conversations"][0]["replies"][0]["decode"].update(speculative_demoted_at=1),
                lambda r: r["conversations"][0]["replies"][0]["decode"].update(adaptive_speculative=None),
                *(lambda r, change=change: r["conversations"][0]["replies"][0]["decode"]["adaptive_speculative"].update(change) for change in (
                    {"adaptive": True}, {"depth_changes": 1}, {"proposer_switches": 1}, {"lookup_cascade_steps": 1},
                    {"final_depth": 4}, {"final_proposer": "none"}, {"initial_proposer": "prompt_lookup"})),
                lambda r: r["conversations"][0]["replies"][0].update(timing_source="wall"),
                lambda r: r.update(mlx_switches={}),
                lambda r: r.pop("app_build"),
                lambda r: r["app_build"].update(nax_available=False),
                lambda r: r["app_build"].update(deployment_target="15.0"),
                lambda r: r.update(device_bytes_load_peak=999 * memory.GIB),
                lambda r: r["conversations"][0]["replies"][0].update(prompt_tokens=20001),
                lambda r: r["conversations"][0]["replies"][0]["sample"].update(generated_tokens=95),
                lambda r: r.update(device_bytes_load_peak=99),
            ):
                changed = copy.deepcopy(original)
                mutate(changed)
                memory.dump(record_path, changed)
                with self.assertRaises(ValueError):
                    memory.verify_pair(directory)
            memory.dump(record_path, original)
            self.assertEqual(memory.verify_pair(directory), receipt)


    def test_guard_receipts_refuse_empty_or_unowned_execution(self):
        for backend in ("mlx", "candle-cuda"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp)
                self.fake_pair(directory, backend, adapted=False, draft=False)
                receipt = memory.verify_pair(directory)
                self.assertEqual(receipt["endpoints"]["resident"]["evidence"], "measured")
                self.assertEqual(receipt["endpoints"]["optimized"]["memory"].get("conversation_pool_reserved_peak_bytes"),
                                 150 if backend == "candle-cuda" else None)
                run_path = directory / "optimized/run.json"
                original = memory.load(run_path)
                mutations = [lambda r: r["supervision"].update(device_claim={}),
                             lambda r: r["supervision"]["process"].update(samples=[{}]),
                             lambda r: r["supervision"]["process"].update(peak_host_bytes=999*memory.GIB),
                             lambda r: r["supervision"]["process"]["admission"].update(policySha256="0"*64)]
                if backend == "candle-cuda":
                    mutations += [lambda r: r["supervision"]["device_claim"].update(owned_execution_completion={
                                    "scope": "supervisor-no-child-created", "creation_attempted": False}),
                                  lambda r: r["supervision"]["process"]["samples"].pop(),
                                  lambda r: r["supervision"]["process"]["samples"][1].update(cudaDeviceUuid="GPU-other")]
                for mutate in mutations:
                    changed = copy.deepcopy(original)
                    mutate(changed)
                    memory.dump(run_path, changed)
                    with self.assertRaises((ValueError, RuntimeError)):
                        memory.verify_pair(directory)
                memory.dump(run_path, original)
                if backend == "candle-cuda":
                    record_path = directory / "optimized/record.json"
                    original_record = memory.load(record_path)
                    changed = copy.deepcopy(original_record)
                    changed["glimmer_cuda_device"]["ordinal"] = 1
                    memory.dump(record_path, changed)
                    with self.assertRaises(ValueError):
                        memory.verify_pair(directory)
                    changed["glimmer_cuda_device"]["ordinal"] = 0
                    # A count whose reset failed, and more than the card may give.
                    for peak in (None, 0, original_record["load_admission_cap_bytes"] + 1):
                        changed["last_request_pool_reserved_bytes_peak"] = peak
                        memory.dump(record_path, changed)
                        with self.assertRaises(ValueError):
                            memory.verify_pair(directory)
                    del changed["last_request_pool_reserved_bytes_peak"]
                    memory.dump(record_path, changed)
                    with self.assertRaises(KeyError):
                        memory.verify_pair(directory)
                    memory.dump(record_path, original_record)
                self.assertEqual(memory.verify_pair(directory), receipt)


if __name__ == "__main__":
    unittest.main()
