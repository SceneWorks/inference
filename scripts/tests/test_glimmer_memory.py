"""Metadata and synthetic receipt refusal tests. No learned model is loaded."""
import copy
from pathlib import Path
import tempfile
import unittest

from scripts.release import glimmer_memory as memory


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

    def test_q8_missing_release_pin_refuses(self):
        # At source preparation only, Q8 publication may still be pending. Ensure it
        # never substitutes a BF16 row when its own manifest entry is absent.
        builds = {row["build"] for row in memory.load(memory.SOURCE)["builds"]}
        for backend, build in (("mlx", "mlx_q8"), ("candle-cuda", "candle_q8")):
            if build in builds:
                self.assertEqual(self.plan(backend, build)["build"], build)
            else:
                with self.assertRaisesRegex(ValueError, "exactly one pinned"):
                    self.plan(backend, build)

    def fake_pair(self, root: Path):
        plan = self.plan()
        memory.dump(root / "plan.json", plan)
        hardware = {"model": "synthetic", "soc": "synthetic", "os_build": "synthetic", "total_bytes": str(128 * memory.GIB)}
        for endpoint in memory.ENDPOINTS:
            directory = root / endpoint
            directory.mkdir()
            request = memory.endpoint_request(plan, endpoint, "/test/pinned", "/test/draft", "/test/adapter")
            memory.dump(directory / "request.json", request)
            memory.dump(directory / "scenario.json", plan["geometry"])
            memory.dump(directory / "policy.json", memory.policy(plan, hardware))
            estimate = {"required_bytes": 100}
            memory.dump(directory / "run.json", {"source_sha": plan["source_sha"], "run_id": "1", "run_attempt": "1",
                "binary_sha256": "b" * 64, "argv": memory.command(Path("/test/capture"), directory), "hardware": hardware,
                "load_estimate": estimate, "supervision": {"process": {"returncode": 0, "peak_host_bytes": 200, "samples": [{}]}, "device_claim": {}}})
            resident = endpoint == "resident"
            policy = "resident" if resident else "sequential"
            settled = {"build": plan["build"], "endpoint": endpoint, "mode": request["mode"], "repository": request["repository"],
                "revision": request["revision"], "config_sha256": request["config_sha256"], "draft_source": request["draft_path"],
                "adapter": {"adapter_digest": request["adapter_digest"]}, "cuda_graphs": None,
                "layer_residency": policy, "offload_policy": policy, "prefix_cache_bytes": memory.GIB if resident else 0}
            committed = {"vision_resident": resident, "prefix_cache_resident_bytes": 0, "stream": None if resident else
                         {"layers_materialized": 52, "view_drains": 52, "completed_passes": 1, "layers_in_last_pass": 52}}
            sample = {"ttft_ms": 1, "prefill_ms": 1, "decode_ms": 1, "decode_tok_s": 1, "wall_ms": 2,
                      "generated_tokens": memory.BUDGET, "memory_before_bytes": 100, "peak_memory_bytes": 130}
            reply = {"turn": 0, "round": 0, "prompt_tokens": 20000, "sample": sample, "finish_reason": "length", "token_ids": [1],
                     "decode": {"proposer": "block_draft", "proposed_tokens": 10}}
            memory.dump(directory / "record.json", {"backend": "mlx", "metal_device": {"active_stream": "mlx-metal"},
                "glimmer": settled, "glimmer_committed": committed, "proposers": ["block_draft"], "conversations": [
                    {"id": "representative", "error": None, "replies": [reply]}], "load_estimate": estimate,
                "device_bytes_before_load": 0, "device_bytes_after_load": 100, "device_bytes_load_peak": 120,
                "load_admission_cap_bytes": plan["host_cap_bytes"], "physical_admission_cap_bytes": plan["host_cap_bytes"],
                "load_seconds": 1, "memory": {"source": "mlx_allocator", "peak": "backend_high_water"},
                "memory_requests": [{"admission_told_bytes": plan["host_cap_bytes"]-100}]})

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


if __name__ == "__main__":
    unittest.main()
