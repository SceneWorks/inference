"""Tests of the Gemma 4 describer tier builder and verifier (`scripts/release/gemma4_tiers.py`)."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import gemma4_tiers as tiers  # noqa: E402
from scripts.tests.test_qwen4_tiers import FakeHub, hub_files  # noqa: E402

SOURCE_31B = "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2"
OFFICIAL_31B = "google/gemma-4-31B-it"
TARGET_31B_CANDLE = "SceneWorks/gemma-4-31b-it-abliterated-v2-candle"

SOURCE_26B = "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated"
OFFICIAL_26B = "google/gemma-4-26B-A4B-it"
TARGET_26B_MLX = "SceneWorks/gemma-4-26b-a4b-it-abliterated-mlx"

LAYER = "model.language_model.layers.0."
SIZES = {"BF16": 2, "F32": 4, "I64": 8, "U8": 1, "U32": 4}


def tensor(dtype, *shape, fill=b"s"):
    return dtype, list(shape), fill * (math.prod(shape) * SIZES[dtype])


# Representative Gemma 4 26B-A4B MoE tensor inventory covering every quant rule:
# - width % 256 == 0 (hidden=256) -> Candle Q4_K (256, 144)
# - width % 256 != 0, width % 64 == 0 (mlp down_proj=192, experts down_proj=64) -> Candle Q4_0 (32, 18)
# - embed_tokens -> always 8-bit (Candle Q8_0, MLX 8-bit group 64)
# - vision_tower, embed_vision, router.*, layer_scalar, norms -> unquantized BF16 byte-for-byte
TENSORS_MOE = {
    "model-00001-of-00002.safetensors": {
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": tensor("BF16", 4, 4, fill=b"v"),
        "model.vision_tower.std_bias": tensor("BF16", 4, fill=b"b"),
        "model.embed_vision.embedding_projection.weight": tensor("BF16", 4, 4, fill=b"p"),
        "model.language_model.embed_tokens.weight": tensor("BF16", 8, 256),
        LAYER + "input_layernorm.weight": tensor("BF16", 256, fill=b"n"),
        LAYER + "layer_scalar": tensor("BF16", 1, fill=b"l"),
        LAYER + "self_attn.q_proj.weight": tensor("BF16", 4, 256),
        LAYER + "self_attn.o_proj.weight": tensor("BF16", 4, 256),
        LAYER + "mlp.gate_proj.weight": tensor("BF16", 4, 256),
        LAYER + "mlp.down_proj.weight": tensor("BF16", 4, 192),
    },
    "model-00002-of-00002.safetensors": {
        LAYER + "router.proj.weight": tensor("BF16", 4, 256, fill=b"r"),
        LAYER + "router.scale": tensor("BF16", 256, fill=b"k"),
        LAYER + "router.per_expert_scale": tensor("BF16", 4, fill=b"e"),
        LAYER + "experts.gate_up_proj": tensor("BF16", 2, 8, 256),
        LAYER + "experts.down_proj": tensor("BF16", 2, 4, 64),
        "model.language_model.norm.weight": tensor("BF16", 256, fill=b"z"),
    },
}

QUANTIZED_NAMES = {
    "model.language_model.embed_tokens.weight",
    LAYER + "self_attn.q_proj.weight",
    LAYER + "self_attn.o_proj.weight",
    LAYER + "mlp.gate_proj.weight",
    LAYER + "mlp.down_proj.weight",
    LAYER + "experts.gate_up_proj",
    LAYER + "experts.down_proj",
}

MADE_MOE = {
    ("candle", "q4"): {
        "model.language_model.embed_tokens.weight": tensor("U8", 8, 8, 34),
        LAYER + "self_attn.q_proj.weight": tensor("U8", 4, 1, 144),
        LAYER + "self_attn.o_proj.weight": tensor("U8", 4, 1, 144),
        LAYER + "mlp.gate_proj.weight": tensor("U8", 4, 1, 144),
        LAYER + "mlp.down_proj.weight": tensor("U8", 4, 6, 18),  # 192 % 256 != 0 -> Q4_0
        LAYER + "experts.gate_up_proj": tensor("U8", 2, 8, 1, 144),  # 256 % 256 == 0 -> Q4_K
        LAYER + "experts.down_proj": tensor("U8", 2, 4, 2, 18),  # 64 % 256 != 0 -> Q4_0
    },
    ("candle", "q8"): {
        "model.language_model.embed_tokens.weight": tensor("U8", 8, 8, 34),
        LAYER + "self_attn.q_proj.weight": tensor("U8", 4, 8, 34),
        LAYER + "self_attn.o_proj.weight": tensor("U8", 4, 8, 34),
        LAYER + "mlp.gate_proj.weight": tensor("U8", 4, 8, 34),
        LAYER + "mlp.down_proj.weight": tensor("U8", 4, 6, 34),
        LAYER + "experts.gate_up_proj": tensor("U8", 2, 8, 8, 34),
        LAYER + "experts.down_proj": tensor("U8", 2, 4, 2, 34),
    },
    ("mlx", "q4"): {
        "model.language_model.embed_tokens.weight": tensor("U32", 8, 64),
        "model.language_model.embed_tokens.scales": tensor("BF16", 8, 4),
        "model.language_model.embed_tokens.biases": tensor("BF16", 8, 4),
        LAYER + "self_attn.q_proj.weight": tensor("U32", 4, 32),
        LAYER + "self_attn.q_proj.scales": tensor("BF16", 4, 4),
        LAYER + "self_attn.q_proj.biases": tensor("BF16", 4, 4),
        LAYER + "self_attn.o_proj.weight": tensor("U32", 4, 32),
        LAYER + "self_attn.o_proj.scales": tensor("BF16", 4, 4),
        LAYER + "self_attn.o_proj.biases": tensor("BF16", 4, 4),
        LAYER + "mlp.gate_proj.weight": tensor("U32", 4, 32),
        LAYER + "mlp.gate_proj.scales": tensor("BF16", 4, 4),
        LAYER + "mlp.gate_proj.biases": tensor("BF16", 4, 4),
        LAYER + "mlp.down_proj.weight": tensor("U32", 4, 24),
        LAYER + "mlp.down_proj.scales": tensor("BF16", 4, 3),
        LAYER + "mlp.down_proj.biases": tensor("BF16", 4, 3),
        LAYER + "experts.gate_up_proj.weight": tensor("U32", 2, 8, 32),
        LAYER + "experts.gate_up_proj.scales": tensor("BF16", 2, 8, 4),
        LAYER + "experts.gate_up_proj.biases": tensor("BF16", 2, 8, 4),
        LAYER + "experts.down_proj.weight": tensor("U32", 2, 4, 8),
        LAYER + "experts.down_proj.scales": tensor("BF16", 2, 4, 1),
        LAYER + "experts.down_proj.biases": tensor("BF16", 2, 4, 1),
    },
    ("mlx", "q8"): {
        "model.language_model.embed_tokens.weight": tensor("U32", 8, 64),
        "model.language_model.embed_tokens.scales": tensor("BF16", 8, 4),
        "model.language_model.embed_tokens.biases": tensor("BF16", 8, 4),
        LAYER + "self_attn.q_proj.weight": tensor("U32", 4, 64),
        LAYER + "self_attn.q_proj.scales": tensor("BF16", 4, 4),
        LAYER + "self_attn.q_proj.biases": tensor("BF16", 4, 4),
        LAYER + "self_attn.o_proj.weight": tensor("U32", 4, 64),
        LAYER + "self_attn.o_proj.scales": tensor("BF16", 4, 4),
        LAYER + "self_attn.o_proj.biases": tensor("BF16", 4, 4),
        LAYER + "mlp.gate_proj.weight": tensor("U32", 4, 64),
        LAYER + "mlp.gate_proj.scales": tensor("BF16", 4, 4),
        LAYER + "mlp.gate_proj.biases": tensor("BF16", 4, 4),
        LAYER + "mlp.down_proj.weight": tensor("U32", 4, 48),
        LAYER + "mlp.down_proj.scales": tensor("BF16", 4, 3),
        LAYER + "mlp.down_proj.biases": tensor("BF16", 4, 3),
        LAYER + "experts.gate_up_proj.weight": tensor("U32", 2, 8, 64),
        LAYER + "experts.gate_up_proj.scales": tensor("BF16", 2, 8, 4),
        LAYER + "experts.gate_up_proj.biases": tensor("BF16", 2, 8, 4),
        LAYER + "experts.down_proj.weight": tensor("U32", 2, 4, 16),
        LAYER + "experts.down_proj.scales": tensor("BF16", 2, 4, 1),
        LAYER + "experts.down_proj.biases": tensor("BF16", 2, 4, 1),
    },
}


def tier_shards(backend, tier):
    copied = {name: value for entries in TENSORS_MOE.values() for name, value in entries.items()
              if name not in QUANTIZED_NAMES}
    return {"model-00001-of-00002.safetensors": copied,
            "model-00002-of-00002.safetensors": dict(MADE_MOE[backend, tier])}


def tier_config(backend, tier, *, tied=True):
    cfg = {"model_type": "gemma4", "tie_word_embeddings": tied, "text_config": {"model_type": "gemma4_text"}}
    if tier == "bf16":
        return cfg
    bits = int(tier[1:])
    if backend == "candle":
        quant = {"bits": bits, "storage": "ggml"}
        if bits == 4:
            quant["model.language_model.embed_tokens"] = {"bits": 8}
            if not tied:
                quant["lm_head"] = {"bits": 8}
        cfg["quantization"] = quant
    else:
        quant = {"group_size": 64, "bits": bits}
        if bits == 4:
            quant["language_model.model.embed_tokens"] = {"group_size": 64, "bits": 8}
            if not tied:
                quant["language_model.lm_head"] = {"group_size": 64, "bits": 8}
        cfg["quantization"] = quant
        cfg["text_config"]["quantization"] = dict(quant)
    return cfg


def plan(**request):
    return tiers.plan({"MODEL_PROOF_HUB_ROOT": "/models/hub", tiers.REQUEST_ENV: json.dumps(request)})


def plan_verify(backend="candle", **request):
    return tiers.plan_verify({"MODEL_PROOF_HUB_ROOT": "/models/hub", tiers.REQUEST_ENV: json.dumps(request)}, backend)


def write_shard(path, entries):
    header, data = {}, b""
    for name, (dtype, shape, value) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(value)]}
        data += value
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def write_snapshot(folder, shards=TENSORS_MOE, config=None, *, include_license=False):
    folder.mkdir(parents=True)
    for file, entries in shards.items():
        write_shard(folder / file, entries)
    (folder / "config.json").write_text(json.dumps(config if config is not None else {"model_type": "gemma4"}),
                                        encoding="utf-8")
    if len(shards) > 1:
        index = {"weight_map": {name: file for file, entries in shards.items() for name in entries}}
        (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (folder / "tokenizer.json").write_text("tokenizer", encoding="utf-8")
    (folder / "chat_template.jinja").write_text("{{ bos_token }}", encoding="utf-8")
    for name in ("generation_config.json", "processor_config.json", "tokenizer_config.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    if include_license:
        (folder / "LICENSE").write_text("upstream license", encoding="utf-8")


class PlanTests(unittest.TestCase):
    def test_defaults_and_pinned_revisions_for_both_describers(self):
        doc31 = plan()
        self.assertEqual((doc31["source"], doc31["tiers"], doc31["publish"]), ("31b", ["q4", "q8", "bf16"], False))
        self.assertEqual(doc31["hub_snapshots"][tiers.SNAPSHOT_ENV], {
            "repository": SOURCE_31B,
            "revision": "7db456efccc577dbd137aaed1fa6aaba086f260c",
            "subfolder": "",
        })
        doc26 = plan(source="26b-a4b", tiers=["bf16", "q4"], publish=True, mac_runner="cv-validation")
        self.assertEqual((doc26["source"], doc26["tiers"], doc26["publish"]), ("26b-a4b", ["q4", "bf16"], True))
        self.assertEqual(doc26["hub_snapshots"][tiers.SNAPSHOT_ENV], {
            "repository": SOURCE_26B,
            "revision": "bfa658000df7d734e0946595ab832abb7e34b1be",
            "subfolder": "",
        })

    def test_official_sources_are_dry_run_only_and_invalid_requests_fail(self):
        self.assertEqual(plan(source="official-31b")["hub_snapshots"][tiers.SNAPSHOT_ENV], {
            "repository": OFFICIAL_31B,
            "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475",
            "subfolder": "",
        })
        self.assertEqual(plan(source="official-26b-a4b")["hub_snapshots"][tiers.SNAPSHOT_ENV], {
            "repository": OFFICIAL_26B,
            "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            "subfolder": "",
        })
        for request in (
            {"source": "official-31b", "publish": True},
            {"source": "official-26b-a4b", "publish": True},
            {"source": "official-31b", "differences_run": 123},
            {"source": "official-26b-a4b", "differences_run": 123},
            {"source": "12b"},
            {"tiers": []},
            {"tiers": ["q5"]},
            {"publish": "yes"},
            {"differences_run": "123; rm -rf /"},
            {"mac_runner": "nax-macos"},
            {"repository": "a/b"},
        ):
            with self.subTest(request=request), self.assertRaises(tiers.RequestError):
                plan(**request)


class PlanVerifyTests(unittest.TestCase):
    def test_valid_verify_request_stages_every_published_tier_subfolder(self):
        rev = "a" * 40
        doc, scenario = plan_verify("mlx", source="26b-a4b", revision=rev, tiers=["q8", "q4"], memory_cap_gib=64)
        self.assertEqual(doc["repository"], TARGET_26B_MLX)
        self.assertEqual(doc["tiers"], ["q4", "q8"])
        self.assertEqual(doc["hub_snapshots"], {
            "GEMMA4_VERIFY_Q4": {"repository": TARGET_26B_MLX, "revision": rev, "subfolder": "q4"},
            "GEMMA4_VERIFY_Q8": {"repository": TARGET_26B_MLX, "revision": rev, "subfolder": "q8"},
        })
        self.assertEqual(scenario["conversations"][0]["id"], "describe")
        self.assertTrue(Path(scenario["conversations"][0]["turns"][0]["images"][0]).is_file())

    def test_invalid_verify_requests_are_refused(self):
        rev = "b" * 40
        for request in (
            {"source": "31b"},
            {"source": "31b", "revision": "main"},
            {"source": "31b", "revision": "A" * 40},
            {"source": "official-31b", "revision": rev},
            {"source": "26b-a4b", "revision": rev, "tiers": []},
            {"source": "26b-a4b", "revision": rev, "memory_cap_gib": 200},
            {"source": "26b-a4b", "revision": rev, "publish": True},
        ):
            with self.subTest(request=request), self.assertRaises(tiers.RequestError):
                plan_verify("candle", **request)


class DifferenceTests(unittest.TestCase):
    def compare(self, change, *, source_key="26b-a4b"):
        source_repo = tiers.SOURCES[source_key]["pin"].removeprefix("hub:").split("@")[0]
        official_repo = tiers.SOURCES[source_key]["official"].removeprefix("hub:").split("@")[0]
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            ours = {file: dict(entries) for file, entries in TENSORS_MOE.items()}
            change(ours)
            inventories = {}
            for repository, shards in ((official_repo, TENSORS_MOE), (source_repo, ours)):
                folder = root / repository
                write_snapshot(folder, shards)
                inventories[repository] = {
                    row.rfilename: {"lfs": row.lfs, "blobId": row.blob_id, "size": row.size}
                    for row in hub_files({path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()})
                }
            output = root / "output"
            output.mkdir()
            tiers.write_json(output / "plan.json", {**plan(source=source_key), "snapshot": str(root / source_repo)})

            def stage(snapshots, hub, manifest):
                self.staged = set(manifest()[2])
                return {"official": {"path": str(root / official_repo)}}

            with mock.patch.object(tiers, "pinned_manifest", lambda name, _: (None, None, inventories[name])), \
                    mock.patch.object(tiers.stage_pinned_hub_snapshots, "hub_root"), \
                    mock.patch.object(tiers.stage_pinned_hub_snapshots, "stage", stage), \
                    mock.patch.dict("os.environ", MODEL_PROOF_HUB_ROOT="/models/hub"), \
                    mock.patch("builtins.print"):
                passed = tiers.compare(output)
            return passed, tiers.read_json(output / tiers.DIFFERENCES)

    def test_changed_decoder_and_expert_tensors_are_recorded_and_accepted(self):
        passed, record = self.compare(
            lambda shards: shards["model-00002-of-00002.safetensors"].update(
                {LAYER + "experts.down_proj": tensor("BF16", 2, 4, 64, fill=b"x")}),
            source_key="26b-a4b",
        )
        self.assertTrue(passed)
        self.assertEqual([(row["tensor"], row["change"]) for row in record["different_tensors"]],
                         [(LAYER + "experts.down_proj", "other values")])
        # Unchanged shard 1 is skipped and never staged.
        self.assertEqual(self.staged, {"model-00002-of-00002.safetensors"})
        self.assertEqual((record["shards"], record["shards_with_the_same_digest"],
                          record["tensors_compared_byte_for_byte"]), (2, 1, 6))
        self.assertEqual(record["different_in"], dict.fromkeys(tiers.PROTECTED, 0))

    def test_any_difference_in_protected_parts_fails(self):
        cases = (
            ("model-00001-of-00002.safetensors",
             "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight", "vision encoder"),
            ("model-00001-of-00002.safetensors",
             "model.embed_vision.embedding_projection.weight", "vision projector"),
            ("model-00001-of-00002.safetensors",
             "model.language_model.embed_tokens.weight", "token embedding"),
        )
        for file, name, part in cases:
            shape = TENSORS_MOE[file][name][1]
            for change, value in (("other values", tensor("BF16", *shape, fill=b"?")),
                                  ("another type or shape", tensor("BF16", 1)),
                                  ("removed", None)):
                def edit(shards):
                    shards[file].pop(name)
                    if value is not None:
                        shards[file][name] = value

                with self.subTest(part=part, change=change):
                    passed, record = self.compare(edit, source_key="31b")
                    self.assertFalse(passed)
                    self.assertEqual(record["different_in"], {**dict.fromkeys(tiers.PROTECTED, 0), part: 1})
                    self.assertEqual(record["different_tensors"][0]["change"], change)

        # Adding an unexpected lm_head.weight or model.language_model.lm_head.weight also trips the token embedding guard.
        for head_name in ("lm_head.weight", "model.language_model.lm_head.weight"):
            with self.subTest(head=head_name):
                passed, record = self.compare(
                    lambda shards, name=head_name: shards["model-00001-of-00002.safetensors"].update(
                        {name: tensor("BF16", 8, 256, fill=b"h")}),
                    source_key="31b",
                )
                self.assertFalse(passed)
                self.assertEqual(record["different_in"]["token embedding"], 1)


class BuildTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.snapshot = self.root / "snapshot"
        # Mirror real upstream Gemma 4 repos: NO LICENSE file, plus .gitattributes and README.md
        # (and .eval_results/ as on Google's official repos).
        write_snapshot(self.snapshot, include_license=False)
        for name in ("README.md", ".gitattributes"):
            (self.snapshot / name).write_text(f"upstream {name}", encoding="utf-8")
        (self.snapshot / ".eval_results").mkdir()
        (self.snapshot / ".eval_results" / "mmmu_pro.yaml").write_text("score: 1\n", encoding="utf-8")
        self.source = {path.relative_to(self.snapshot).as_posix(): path.read_bytes()
                       for path in self.snapshot.rglob("*") if path.is_file()}
        self.hub = FakeHub()
        self.hub.repositories[SOURCE_31B] = self.source
        self.shards = None
        self.differences = {
            "source": {"repository": SOURCE_31B, "revision": tiers.SOURCES["31b"]["pin"].split("@")[1]},
            "official": {"repository": OFFICIAL_31B, "revision": tiers.OFFICIAL_31B.split("@")[1]},
            "different_in": dict.fromkeys(tiers.PROTECTED, 0),
        }

    def build(self, run="1", backend="candle", **request):
        output = self.root / f"output-{run}"
        output.mkdir()
        tiers.write_json(output / "plan.json", {**plan(**request), "snapshot": str(self.snapshot)})
        if self.differences is not None:
            tiers.write_json(output / tiers.DIFFERENCES, self.differences)
        rows = [{"path": row.rfilename, "bytes": row.size, "kind": "lfs_sha256" if row.lfs else "git_blob_sha1",
                 "digest": row.lfs["sha256"] if row.lfs else row.blob_id} for row in hub_files(self.source)]
        tiers.write_json(output / "hub-snapshots-receipt.json",
                         {"snapshots": {tiers.SNAPSHOT_ENV: {"files": rows}}})

        def prepare(preparer, source, folder, tier, required_gb, wrapper):
            self.assertEqual((preparer, source), (Path("preparer"), self.snapshot))
            self.assertGreater(required_gb, 0)
            write_snapshot(folder, self.shards or tier_shards(backend, tier), config=tier_config(backend, tier))

        with mock.patch.object(tiers, "prepare_tier", prepare), mock.patch("builtins.print"), \
                mock.patch.dict("sys.modules", {"huggingface_hub": self.hub,
                                                "huggingface_hub.errors": self.hub.errors}), \
                mock.patch.dict("os.environ", {"GITHUB_SHA": "f" * 40, "GITHUB_RUN_ID": run}):
            try:
                tiers.build(output, backend, Path("preparer"), self.root / f"scratch-{run}")
            finally:
                self.left = sorted(path.name for path in (self.root / f"scratch-{run}").glob("*/*") if path.is_file())
        return tiers.read_json(output / "tiers.json")

    def test_dry_run_includes_bundled_apache_license_and_cleans_scratch(self):
        report = self.build()
        self.assertEqual(list(self.hub.repositories), [SOURCE_31B])
        self.assertEqual(list(report["tiers"]), ["q4", "q8", "bf16"])
        for tier, entry in report["tiers"].items():
            paths = {row["path"] for row in entry["files"]}
            self.assertLessEqual({f"{tier}/{name}" for name in tiers.NEEDED}, paths)
            self.assertNotIn(f"{tier}/.eval_results/mmmu_pro.yaml", paths)
            self.assertIsNone(entry["revision"])
        self.assertEqual(self.left, [])

    def test_publish_adds_apache_license_and_copies_bf16_weights_on_hub(self):
        report = self.build(publish=True)
        self.assertEqual([message.split()[1] for message, _ in self.hub.commits], ["q4", "q8", "bf16"])
        self.assertEqual([entry["revision"] for entry in report["tiers"].values()], ["c1", "c2", "c3"])
        files, operations = self.hub.repositories[TARGET_31B_CANDLE], self.hub.commits[2][1]
        expected_license = (REPOSITORY / "LICENSE").read_bytes()
        self.assertEqual(files["LICENSE"], expected_license)
        for tier in ("q4", "q8", "bf16"):
            self.assertEqual(files[f"{tier}/LICENSE"], expected_license)
        for name, data in self.source.items():
            if name.endswith(".safetensors"):
                self.assertEqual(operations[f"bf16/{name}"], "copy")
            if tiers.copied_for_bf16(name):
                self.assertEqual(files[f"bf16/{name}"], data)
        self.assertNotIn("bf16/.eval_results/mmmu_pro.yaml", files)
        record = json.loads(files["q4/SOURCE_REVISION.json"])
        self.assertEqual((record["source_repo"], record["producer_revision"], record["tier"], record["license"]),
                         (SOURCE_31B, "f" * 40, "q4", "Apache-2.0"))
        card = files["README.md"].decode()
        self.assertIn("\nlicense: apache-2.0\n", card)
        self.assertIn("\nbase_model: " + SOURCE_31B, card)
        self.assertIn(OFFICIAL_31B, card)
        self.assertLessEqual({"LICENSE", "README.md", tiers.DIFFERENCES}, files.keys())

    def test_differences_run_validates_exact_model_and_official_pair(self):
        good = self.differences
        wrong_model_diff = {
            "source": {"repository": SOURCE_26B, "revision": tiers.SOURCES["26b-a4b"]["pin"].split("@")[1]},
            "official": {"repository": OFFICIAL_26B, "revision": tiers.OFFICIAL_26B.split("@")[1]},
            "different_in": dict.fromkeys(tiers.PROTECTED, 0),
        }
        for record, message in (
            (good, None),
            (None, "is not of"),
            (wrong_model_diff, "is not of huihui-ai/Huihui-gemma-4-31B"),
            ({**good, "official": {**good["official"], "revision": "0" * 40}}, "is not of google/"),
            ({**good, "different_in": {**good["different_in"], "vision projector": 1}}, "protected"),
        ):
            with self.subTest(record=record), tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
                output = Path(folder)
                tiers.write_json(output / "plan.json", plan(source="31b", differences_run=123, publish=True))
                (output / "differences-run").mkdir()
                if record is not None:
                    tiers.write_json(output / "differences-run" / tiers.DIFFERENCES, record)
                if message:
                    with self.assertRaisesRegex(tiers.RequestError, message):
                        tiers.compare(output)
                    self.assertFalse((output / tiers.DIFFERENCES).exists())
                else:
                    self.assertTrue(tiers.compare(output))
                    self.assertEqual(tiers.read_json(output / tiers.DIFFERENCES), good)

    def test_rerun_is_idempotent_and_repairs_only_drifted_tier(self):
        self.build(publish=True)
        before = dict(self.hub.repositories[TARGET_31B_CANDLE])
        again = self.build("2", publish=True)
        self.assertEqual(len(self.hub.commits), 3)
        self.assertEqual(self.hub.repositories[TARGET_31B_CANDLE], before)
        for row in again["tiers"]["q4"]["files"]:
            self.assertEqual(hashlib.sha256(before[row["path"]]).hexdigest(), row["sha256"])

        self.hub.repositories[TARGET_31B_CANDLE]["q8/model-00001-of-00002.safetensors"] = b"corrupt"
        self.hub.repositories[TARGET_31B_CANDLE]["q8/stray"] = b""
        self.build("3", publish=True)
        self.assertEqual(len(self.hub.commits), 4)
        self.assertEqual(self.hub.commits[3][1], {
            "q8/stray": "delete",
            "q8/model-00001-of-00002.safetensors": "add",
            "q8/SOURCE_REVISION.json": "add",
        })

    def test_nothing_is_published_without_valid_differences_record(self):
        good = self.differences
        for run, record, message in (
            ("1", None, "is not of"),
            ("2", {**good, "different_in": {**good["different_in"], "token embedding": 1}}, "protected"),
            ("3", {**good, "different_in": {}}, "protected"),
        ):
            self.differences = record
            with self.subTest(run=run), self.assertRaisesRegex(tiers.RequestError, message):
                self.build(run, publish=True)
        self.assertEqual(list(self.hub.repositories), [SOURCE_31B])
        self.assertEqual(self.left, [])


class CheckTierTests(unittest.TestCase):
    def check(self, backend, tier, change=lambda shards, files: None, config=None, source_shards=None):
        with tempfile.TemporaryDirectory() as root:
            snapshot, folder = Path(root, "source"), Path(root, "tier")
            src = source_shards or TENSORS_MOE
            write_snapshot(snapshot, src)
            shards, files = tier_shards(backend, tier), {}
            change(shards, files)
            write_snapshot(folder, shards, config=config if config is not None else tier_config(backend, tier))
            for name in ("LICENSE", *tiers.DOCUMENTS):
                (folder / name).write_text("x", encoding="utf-8")
            files = {path.name: path for path in folder.iterdir()} | files
            files = {name: path for name, path in files.items() if path is not None}
            if files.pop("cut", None):
                shard = folder / "model-00002-of-00002.safetensors"
                shard.write_bytes(shard.read_bytes()[:-1])
            tiers.check_tier(tier, backend, files, snapshot, tiers.tensors(snapshot, list(src)))

    def test_both_backends_q4_and_q8_are_accepted(self):
        for backend, tier in MADE_MOE:
            with self.subTest(backend=backend, tier=tier):
                self.check(backend, tier)

    def test_f32_vision_tensor_cast_to_bf16_in_quantized_tier_is_accepted(self):
        src = {file: dict(entries) for file, entries in TENSORS_MOE.items()}
        src["model-00001-of-00002.safetensors"]["model.vision_tower.std_bias"] = tensor("F32", 4, fill=b"f")
        for backend in ("candle", "mlx"):
            with self.subTest(backend=backend):
                self.check(backend, "q4", source_shards=src)

    def test_every_way_a_tier_can_be_wrong(self):
        def put(name, value):
            return lambda shards, files: shards["model-00002-of-00002.safetensors"].update({name: value})

        def copied(name, value):
            return lambda shards, files: shards["model-00001-of-00002.safetensors"].update({name: value})

        src_embed = TENSORS_MOE["model-00001-of-00002.safetensors"]["model.language_model.embed_tokens.weight"]
        for message, change in (
            ("has no .*chat_template.jinja", lambda shards, files: files.update({"chat_template.jinja": None})),
            ("has no .*LICENSE", lambda shards, files: files.update({"LICENSE": None})),
            ("the index and the files", lambda shards, files: files.update({"model-00002-of-00002.safetensors": None})),
            ("cut off", lambda shards, files: files.update(cut=Path("cut"))),
            ("not the source's tensors", lambda shards, files: shards["model-00001-of-00002.safetensors"].pop(LAYER + "layer_scalar")),
            ("not the source's tensors", put("extra.weight", tensor("BF16", 1))),
            ("std_bias does not have the source's values", copied("model.vision_tower.std_bias", tensor("BF16", 4, fill=b"?"))),
            ("embedding_projection.weight does not have the source's values",
             copied("model.embed_vision.embedding_projection.weight", tensor("BF16", 4, 4, fill=b"?"))),
            ("router.proj.weight does not have the source's values",
             copied(LAYER + "router.proj.weight", tensor("BF16", 4, 256, fill=b"?"))),
            ("embed_tokens.weight is BF16", put("model.language_model.embed_tokens.weight", src_embed)),
            # 4-bit Q4_K in place of 8-bit Q8_0 for embed_tokens:
            ("embed_tokens.weight is U8", put("model.language_model.embed_tokens.weight", tensor("U8", 8, 1, 144))),
            # Q8_0 in place of Q4_0 for 26B-A4B experts.down_proj:
            ("experts.down_proj is U8", put(LAYER + "experts.down_proj", tensor("U8", 2, 4, 2, 34))),
            # Q8_0 in place of Q4_K for o_proj:
            ("o_proj.weight is U8", put(LAYER + "self_attn.o_proj.weight", tensor("U8", 4, 8, 34))),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(tiers.RequestError, message):
                self.check("candle", "q4", change)

        with self.assertRaisesRegex(tiers.RequestError, "config.json says 8 bits"):
            self.check("candle", "q4", config=tier_config("candle", "q8"))
        with self.assertRaisesRegex(tiers.RequestError, "missing 8-bit embed_tokens override"):
            self.check("candle", "q4", config={"quantization": {"bits": 4, "storage": "ggml"}})
        with self.assertRaisesRegex(tiers.RequestError, "missing 8-bit language_model.model.embed_tokens override"):
            self.check("mlx", "q4", config={"quantization": {"bits": 4, "group_size": 64}})
        with self.assertRaisesRegex(tiers.RequestError, "experts.down_proj.scales is BF16"):
            self.check("mlx", "q4", put(LAYER + "experts.down_proj.scales", tensor("BF16", 2, 4, 2)))

    def test_check_config_quantization_covers_nested_lm_head_for_both_backends(self):
        source = {
            "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 256]},
            "model.language_model.lm_head.weight": {"dtype": "BF16", "shape": [8, 256]},
        }
        candle_ok = {
            "tie_word_embeddings": False,
            "quantization": {
                "bits": 4,
                "storage": "ggml",
                "model.language_model.embed_tokens": {"bits": 8},
                "model.language_model.lm_head": {"bits": 8},
            },
        }
        tiers.check_config_quantization("q4", "candle", candle_ok, source)
        candle_missing = json.loads(json.dumps(candle_ok))
        del candle_missing["quantization"]["model.language_model.lm_head"]
        with self.assertRaisesRegex(tiers.RequestError, "missing 8-bit model.language_model.lm_head override"):
            tiers.check_config_quantization("q4", "candle", candle_missing, source)

        mlx_ok = {
            "tie_word_embeddings": False,
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "language_model.model.embed_tokens": {"group_size": 64, "bits": 8},
                "language_model.model.lm_head": {"group_size": 64, "bits": 8},
            },
        }
        tiers.check_config_quantization("q4", "mlx", mlx_ok, source)
        mlx_missing = json.loads(json.dumps(mlx_ok))
        del mlx_missing["quantization"]["language_model.model.lm_head"]
        with self.assertRaisesRegex(tiers.RequestError, "missing 8-bit language_model.model.lm_head override"):
            tiers.check_config_quantization("q4", "mlx", mlx_missing, source)


class VerifyTests(unittest.TestCase):
    def test_check_verified_tier_accepts_good_record_and_rejects_failures(self):
        with tempfile.TemporaryDirectory() as root:
            snap = Path(root) / "tier"
            write_snapshot(snap, include_license=True)
            source_repo, source_rev = tiers.SOURCES["31b"]["pin"].removeprefix("hub:").split("@")
            tiers.documents(snap, "q4", "candle", {"repository": source_repo, "revision": source_rev})
            good_record = {
                "load_seconds": 4.2,
                "load": {"fallbacks": []},
                "conversations": [{
                    "id": "describe",
                    "error": None,
                    "replies": [{
                        "text": "A red fox sits in the snow under soft daylight.",
                        "decode": {"fallbacks": []},
                        "sample": {"generated_tokens": 12, "decode_tok_s": 42.5},
                    }],
                }],
            }
            res = tiers.check_verified_tier("q4", "31b", snap, good_record, 0)
            self.assertTrue(res["passed"])
            self.assertEqual(res["generated_tokens"], 12)

            # Missing record.json must fail even if process exited 0.
            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, None, 0)["passed"])

            # Non-empty load.fallbacks must fail.
            bad_load_fb = json.loads(json.dumps(good_record))
            bad_load_fb["load"]["fallbacks"] = ["fell back to cpu"]
            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, bad_load_fb, 0)["passed"])

            # Non-empty decode.fallbacks must fail.
            bad_decode_fb = json.loads(json.dumps(good_record))
            bad_decode_fb["conversations"][0]["replies"][0]["decode"]["fallbacks"] = ["plain decode fallback"]
            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, bad_decode_fb, 0)["passed"])

            bad_text = json.loads(json.dumps(good_record))
            bad_text["conversations"][0]["replies"][0]["text"] = "An empty blue sky."
            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, bad_text, 0)["passed"])

            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, good_record, 1)["passed"])

            (snap / "LICENSE").unlink()
            self.assertFalse(tiers.check_verified_tier("q4", "31b", snap, good_record, 0)["passed"])

    def test_verify_mlx_uses_shard_bytes_for_cap_not_2x_estimate_and_handles_corrupt_record(self):
        rev = "c" * 40
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            snap = root / "bf16"
            write_snapshot(snap, include_license=True)
            source_repo, source_rev = tiers.SOURCES["31b"]["pin"].removeprefix("hub:").split("@")
            tiers.documents(snap, "bf16", "mlx", {"repository": source_repo, "revision": source_rev})
            output = root / "out"
            output.mkdir()
            tiers.write_json(output / "plan.json", {
                "source": "31b",
                "backend": "mlx",
                "repository": "SceneWorks/gemma-4-31b-it-abliterated-v2-mlx",
                "revision": rev,
                "tiers": ["bf16"],
                "snapshots": {"bf16": str(snap)},
            })
            tiers.write_json(output / "scenario.json", tiers.verify_scenario())

            shard_bytes = 62 * tiers.GIB
            estimate_payload = {"required_bytes": 2 * shard_bytes, "working_room_bytes": 4 * tiers.GIB}
            captured_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(cmd)
                if len(cmd) >= 2 and cmd[1] == "estimate":
                    return mock.Mock(returncode=0, stdout=json.dumps(estimate_payload))
                # Write a valid record.json for the first run, then test corrupt record below.
                rec_path = Path(cmd[-1])
                if self._write_corrupt:
                    rec_path.write_text("{truncated", encoding="utf-8")
                else:
                    tiers.write_json(rec_path, {
                        "load_seconds": 3.0,
                        "load": {"fallbacks": []},
                        "conversations": [{
                            "id": "describe",
                            "error": None,
                            "replies": [{
                                "text": "A red fox on snow.",
                                "decode": {"fallbacks": []},
                                "sample": {"generated_tokens": 6, "decode_tok_s": 25.0},
                            }],
                        }],
                    })
                return mock.Mock(returncode=0)

            self._write_corrupt = False
            with mock.patch.object(tiers.qwen4_acceptance, "shard_bytes", return_value=shard_bytes), \
                    mock.patch.object(tiers.subprocess, "run", side_effect=fake_run), \
                    mock.patch("builtins.print"):
                passed = tiers.verify(output, "mlx", Path("/fake/run_conversations"), 60, 45)
            self.assertTrue(passed)
            # 62 GiB on disk + 16 GiB margin = 78 GiB (NOT 110 GiB from 2x estimate).
            guard_cmd = captured_cmds[1]
            self.assertEqual(guard_cmd[3], "78")
            run_json = tiers.read_json(output / "verify-bf16" / "run.json")
            self.assertEqual(run_json["memory_cap_gib"], 78)
            self.assertEqual(run_json["shard_bytes"], shard_bytes)
            self.assertEqual(run_json["estimate"], estimate_payload)

            # Corrupt/truncated record.json is caught cleanly and fails verification without crashing.
            self._write_corrupt = True
            with mock.patch.object(tiers.qwen4_acceptance, "shard_bytes", return_value=shard_bytes), \
                    mock.patch.object(tiers.subprocess, "run", side_effect=fake_run), \
                    mock.patch("builtins.print"):
                passed = tiers.verify(output, "mlx", Path("/fake/run_conversations"), 60, 45)
            self.assertFalse(passed)
            verify_json = tiers.read_json(output / "verify.json")
            self.assertFalse(verify_json["passed"])
            self.assertFalse(verify_json["tiers"]["bf16"]["passed"])


if __name__ == "__main__":
    unittest.main()
