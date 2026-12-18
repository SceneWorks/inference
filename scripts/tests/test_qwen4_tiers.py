"""Tests of the Qwen4 tier builder (`scripts/release/qwen4_tiers.py`) and of the shared Hub publisher."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import publish_hf_tiers  # noqa: E402
from scripts.release import qwen4_acceptance as acceptance  # noqa: E402
from scripts.release import qwen4_tiers as tiers  # noqa: E402

SOURCE = "aimeri/Qwen4-35B-A3B-heretic"
TARGET = "SceneWorks/qwen4-35b-a3b-heretic-candle"
OFFICIAL_TARGET = "SceneWorks/qwen4-35b-a3b-candle"
LAYER = "model.language_model.layers.0."
TABLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
SIZES = {"BF16": 2, "I64": 8, "U8": 1, "U32": 4}


def tensor(dtype, *shape, fill=b"s"):
    return dtype, list(shape), fill * (math.prod(shape) * SIZES[dtype])


TENSORS = {
    "model-1.safetensors": {
        "model.visual.a.weight": tensor("BF16", 2, fill=b"v"),
        "model.language_model.b.weight": tensor("BF16", 2, fill=b"b"),
        "lm_head.weight": tensor("BF16", 3, 256),
        LAYER + "self_attn.o_proj.weight": tensor("BF16", 2, 256),
        LAYER + "mlp.experts.down_proj": tensor("BF16", 3, 2, 64),
    },
    "model-2.safetensors": {"mtp.c.weight": tensor("BF16", 2, fill=b"c"), TABLE: tensor("BF16", 5, 128)},
}
#: What each preparer stores for the quantized ones, written out.
MADE = {
    ("candle", "q4"): {
        "lm_head.weight": tensor("U8", 3, 8, 34), LAYER + "self_attn.o_proj.weight": tensor("U8", 2, 1, 144),
        LAYER + "mlp.experts.down_proj": tensor("U8", 3, 2, 2, 18), TABLE: tensor("U8", 5, 4, 18)},
    ("candle", "q8"): {
        "lm_head.weight": tensor("U8", 3, 8, 34), LAYER + "self_attn.o_proj.weight": tensor("U8", 2, 8, 34),
        LAYER + "mlp.experts.down_proj": tensor("U8", 3, 2, 2, 34), TABLE: tensor("U8", 5, 4, 34)},
    ("mlx", "q4"): {
        "lm_head.weight": tensor("U32", 3, 64), "lm_head.scales": tensor("BF16", 3, 4),
        "lm_head.biases": tensor("BF16", 3, 4),
        LAYER + "self_attn.o_proj.weight": tensor("U32", 2, 32), LAYER + "self_attn.o_proj.scales": tensor("BF16", 2, 4),
        LAYER + "self_attn.o_proj.biases": tensor("BF16", 2, 4),
        LAYER + "mlp.experts.down_proj.weight": tensor("U32", 3, 2, 8),
        LAYER + "mlp.experts.down_proj.scales": tensor("BF16", 3, 2, 1),
        LAYER + "mlp.experts.down_proj.biases": tensor("BF16", 3, 2, 1), TABLE: tensor("U8", 5, 4, 18)},
}


def tier_shards(backend, tier):
    """The shards a preparer writes for `TENSORS`."""
    copied = {name: value for entries in TENSORS.values() for name, value in entries.items()
              if name not in MADE["candle", "q4"]}
    return {"model-1.safetensors": copied, "model-2.safetensors": dict(MADE[backend, tier])}


def plan(**request):
    return tiers.plan({"MODEL_PROOF_HUB_ROOT": "/models/hub", acceptance.REQUEST_ENV: json.dumps(request)})


def write_shard(path, entries):
    header, data = {}, b""
    for name, (dtype, shape, value) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(value)]}
        data += value
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def write_snapshot(folder, shards=TENSORS, bits=None, tokenizer="tokenizer-compat/tokenizer.json"):
    folder.mkdir(parents=True)
    for file, entries in shards.items():
        write_shard(folder / file, entries)
    (folder / tokenizer).parent.mkdir(exist_ok=True)
    (folder / tokenizer).write_text("tokenizer", encoding="utf-8")
    (folder / "config.json").write_text(json.dumps({"quantization": {"bits": bits}} if bits else {}), encoding="utf-8")
    index = {"weight_map": {name: file for file, entries in shards.items() for name in entries}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    for name in ("generation_config.json", "processor_config.json", "tokenizer_config.json"):
        (folder / name).write_text("{}", encoding="utf-8")


def hub_files(files):
    """The Hub's rows of `files` (name -> bytes): what is over 10 bytes is in large-file storage."""
    rows = []
    for name, data in sorted(files.items()):
        lfs = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} if len(data) > 10 else None
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        rows.append(types.SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=blob))
    return rows


class FakeHub(types.ModuleType):
    """`huggingface_hub` with repositories in memory."""

    def __init__(self, copies=True):
        super().__init__("huggingface_hub")
        self.repositories, self.commits = {}, []
        self.before_commit = []  # each is called once, when a commit is about to be made
        self.operations = []  # what was made for any commit, accepted or not
        errors = types.ModuleType("huggingface_hub.errors")
        errors.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
        errors.FileDuplicationError = type("FileDuplicationError", (Exception,), {})
        self.errors = errors

        def operation(kind):
            def make(**fields):
                self.operations.append((kind, fields["path_in_repo"]))
                return types.SimpleNamespace(kind=kind, **fields)
            return make
        self.CommitOperationAdd, self.CommitOperationCopy, self.CommitOperationDelete = map(
            operation, ("add", "copy", "delete"))
        hub = self

        class HfApi:
            def whoami(self):
                return {"name": "someone"}

            def create_repo(self, repo, **_):
                hub.repositories.setdefault(repo, {})

            def model_info(self, repo, revision=None, files_metadata=False):
                return types.SimpleNamespace(sha=f"c{len(hub.commits)}", siblings=hub_files(hub.repositories[repo]))

            def create_commit(self, repo_id, operations, commit_message, repo_type, parent_commit):
                if hub.before_commit:
                    hub.before_commit.pop(0)()
                if parent_commit != f"c{len(hub.commits)}":
                    raise errors.HfHubHTTPError("412: the branch does not point to the parent commit")
                files = dict(hub.repositories[repo_id])
                for item in operations:
                    if item.kind == "delete":
                        del files[item.path_in_repo]
                    elif item.kind == "add":
                        files[item.path_in_repo] = Path(item.path_or_fileobj).read_bytes()
                    elif copies:
                        files[item.path_in_repo] = hub.repositories[item.src_repo_id][item.src_path_in_repo]
                    else:
                        raise errors.FileDuplicationError("another region")
                hub.repositories[repo_id] = files
                hub.commits.append((commit_message, {item.path_in_repo: item.kind for item in operations}))
                return types.SimpleNamespace(oid=f"c{len(hub.commits)}")
        self.HfApi = HfApi

    def hf_hub_download(self, repo, name, revision, local_dir):
        path = Path(local_dir, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.repositories[repo][name])
        return str(path)


class PlanTests(unittest.TestCase):
    def test_the_default_is_a_dry_run_of_every_tier_of_the_uncensored_build(self):
        document = plan()
        self.assertEqual((document["source"], document["tiers"], document["publish"]),
                         ("heretic", ["q4", "q8", "bf16"], False))
        self.assertEqual(document["hub_snapshots"]["QWEN4_SNAPSHOT"], {
            "repository": SOURCE, "revision": "589cbbc5b9ca330aaed92a76742048c4614c4059", "subfolder": ""})
        self.assertEqual(plan(tiers=["q8", "q4"], publish=True, mac_runner="cv-validation")["tiers"], ["q4", "q8"])

    def test_the_official_checkpoint_is_built_and_published_to_its_own_repositories(self):
        document = plan(source="official", publish=True, tiers=["q4", "q8"])
        self.assertEqual(document["hub_snapshots"]["QWEN4_SNAPSHOT"]["repository"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual((document["tiers"], document["publish"]), (["q4", "q8"], True))
        for request in ({"source": "official", "publish": True}, {"source": "official", "publish": True, "tiers": ["bf16"]},
                        {"source": "other"}, {"tiers": []},
                        {"tiers": ["q5"]}, {"publish": "yes"}, {"repository": "a/b"}, {"differences_run": "1; x"},
                        {"source": "official", "differences_run": 1}):
            with self.subTest(request=request), self.assertRaises(acceptance.RequestError):
                plan(**request)


class DifferenceTests(unittest.TestCase):
    def compare(self, change):
        """What `compare` records and returns when the source is Qwen's release after `change`."""
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            ours = {file: dict(entries) for file, entries in TENSORS.items()}
            change(ours)
            inventories = {}
            for repository, shards in (("Qwen/Qwen4-35B-A3B", TENSORS), (SOURCE, ours)):
                folder = root / repository
                write_snapshot(folder, shards)
                inventories[repository] = {
                    row.rfilename: {"lfs": row.lfs, "blobId": row.blob_id, "size": row.size}
                    for row in hub_files({path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()})}
            output = root / "output"
            output.mkdir()
            acceptance.write_json(output / "plan.json", {**plan(), "snapshot": str(root / SOURCE)})

            def stage(snapshots, hub, manifest):
                self.staged = set(manifest()[2])
                return {"official": {"path": str(root / "Qwen/Qwen4-35B-A3B")}}
            with mock.patch.object(tiers, "pinned_manifest", lambda name, _: (None, None, inventories[name])), \
                    mock.patch.object(tiers.stage_pinned_hub_snapshots, "hub_root"), \
                    mock.patch.object(tiers.stage_pinned_hub_snapshots, "stage", stage), \
                    mock.patch.dict("os.environ", MODEL_PROOF_HUB_ROOT="/models/hub"), mock.patch("builtins.print"):
                passed = tiers.compare(output)
            return passed, acceptance.read_json(output / tiers.DIFFERENCES)

    def test_a_changed_decoder_tensor_is_recorded_and_accepted(self):
        passed, record = self.compare(
            lambda shards: shards["model-1.safetensors"].update(
                {"model.language_model.b.weight": tensor("BF16", 2, fill=b"x")}))
        self.assertTrue(passed)
        self.assertEqual([(row["tensor"], row["change"]) for row in record["different_tensors"]],
                         [("model.language_model.b.weight", "other values")])
        self.assertEqual(self.staged, {"model-1.safetensors"})  # the rest of Qwen's release is not needed
        self.assertEqual((record["shards"], record["shards_with_the_same_digest"],
                          record["tensors_compared_byte_for_byte"]), (2, 1, 5))
        self.assertEqual(record["other_files_that_differ"], [])

    def test_a_difference_in_a_protected_part_fails(self):
        for file, name, part in (("model-1.safetensors", "model.visual.a.weight", "vision encoder"),
                                 ("model-2.safetensors", "mtp.c.weight", "MTP head"),
                                 ("model-2.safetensors", list(TENSORS["model-2.safetensors"])[1], "lookup table")):
            shape = TENSORS[file][name][1]
            for change, value in (("other values", tensor("BF16", *shape, fill=b"?")),
                                  ("another type or shape", tensor("BF16", 1)), ("removed", None)):
                def edit(shards):
                    shards[file].pop(name)
                    if value is not None:
                        shards[file][name] = value
                with self.subTest(part=part, change=change):
                    passed, record = self.compare(edit)
                    self.assertFalse(passed)
                    self.assertEqual(record["different_in"], {**dict.fromkeys(tiers.PROTECTED, 0), part: 1})
                    self.assertEqual(record["different_tensors"][0]["change"], change)


class BuildTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.snapshot = self.root / "snapshot"
        write_snapshot(self.snapshot)
        for name in ("LICENSE", "README.md", ".gitattributes"):
            (self.snapshot / name).write_text(f"the source's {name}", encoding="utf-8")
        self.source = {path.relative_to(self.snapshot).as_posix(): path.read_bytes()
                       for path in self.snapshot.rglob("*") if path.is_file()}
        self.hub = FakeHub()
        self.hub.repositories[SOURCE] = self.source
        self.shards = None
        self.differences = {"source": {"repository": SOURCE, "revision": tiers.SOURCES["heretic"]["pin"].split("@")[1]},
                            "official": {"repository": "Qwen/Qwen4-35B-A3B",
                                         "revision": "849378c8db0d4537b7c6731738147378729d8920"},
                            "different_in": dict.fromkeys(tiers.PROTECTED, 0)}

    def build(self, run="1", **request):
        output = self.root / f"output-{run}"
        output.mkdir()
        acceptance.write_json(output / "plan.json", {**plan(**request), "snapshot": str(self.snapshot)})
        if self.differences is not None:
            acceptance.write_json(output / tiers.DIFFERENCES, self.differences)
        rows = [{"path": row.rfilename, "bytes": row.size, "kind": "lfs_sha256" if row.lfs else "git_blob_sha1",
                 "digest": row.lfs["sha256"] if row.lfs else row.blob_id} for row in hub_files(self.source)]
        acceptance.write_json(output / "hub-snapshots-receipt.json",
                              {"snapshots": {"QWEN4_SNAPSHOT": {"files": rows}}})

        def prepare(preparer, source, folder, tier, wrapper):
            self.assertEqual((preparer, source, wrapper), (Path("preparer"), self.snapshot, []))
            write_snapshot(folder, self.shards or tier_shards("candle", tier), bits=int(tier[1:]),
                           tokenizer="tokenizer.json")
        with mock.patch.object(tiers, "prepare_tier", prepare), mock.patch("builtins.print"), \
                mock.patch.dict("sys.modules", {"huggingface_hub": self.hub,
                                                "huggingface_hub.errors": self.hub.errors}), \
                mock.patch.dict("os.environ", {"GITHUB_SHA": "f" * 40, "GITHUB_RUN_ID": run}):
            try:
                tiers.build(output, "candle", Path("preparer"), self.root / f"scratch-{run}")
            finally:
                self.left = sorted(path.name for path in (self.root / f"scratch-{run}").glob("*/*") if path.is_file())
        return acceptance.read_json(output / "tiers.json")

    def test_a_dry_run_reports_every_file_and_publishes_nothing(self):
        report = self.build()
        self.assertEqual(list(self.hub.repositories), [SOURCE])
        self.assertEqual(list(report["tiers"]), ["q4", "q8", "bf16"])
        for tier, entry in report["tiers"].items():
            paths = {row["path"] for row in entry["files"]}
            self.assertLessEqual({f"{tier}/{name}" for name in tiers.NEEDED}, paths)
            self.assertIsNone(entry["revision"])
            self.assertTrue(all(len(row["sha256"]) == 64 for row in entry["files"]))
        self.assertEqual(self.left, [])

    def test_each_tier_is_one_commit_and_the_hub_copies_the_weights_of_bf16(self):
        report = self.build(publish=True)
        self.assertEqual([message.split()[1] for message, _ in self.hub.commits], ["q4", "q8", "bf16"])
        self.assertEqual([entry["revision"] for entry in report["tiers"].values()], ["c1", "c2", "c3"])
        files, operations = self.hub.repositories[TARGET], self.hub.commits[2][1]
        for name, data in self.source.items():
            if name.endswith(".safetensors"):
                self.assertEqual(operations[f"bf16/{name}"], "copy")
            if name not in tiers.NOT_COPIED:
                self.assertEqual(files[f"bf16/{name}"], data)
        self.assertEqual(files["bf16/tokenizer.json"], self.source["tokenizer-compat/tokenizer.json"])
        self.assertIn(SOURCE, files["bf16/README.md"].decode())
        record = json.loads(files["q4/SOURCE_REVISION.json"])
        self.assertEqual((record["source_repo"], record["producer_revision"], record["tier"]),
                         (SOURCE, "f" * 40, "q4"))
        self.assertIn("\nbase_model: " + SOURCE, files["README.md"].decode())
        self.assertLessEqual({"LICENSE", "README.md", tiers.DIFFERENCES}, files.keys())
        for row in report["tiers"]["bf16"]["files"]:
            self.assertEqual(hashlib.sha256(files[row["path"]]).hexdigest(), row["sha256"])

    def test_the_official_tiers_name_qwens_release_and_carry_no_differences(self):
        self.differences = None
        self.hub.repositories["Qwen/Qwen4-35B-A3B"] = self.source
        self.build(source="official", publish=True, tiers=["q4", "q8"])
        files = self.hub.repositories[OFFICIAL_TARGET]
        self.assertEqual([message.split(":")[0] for message, _ in self.hub.commits], ["SW-7388", "SW-7388"])
        for tier in ("q4", "q8"):
            record = json.loads(files[f"{tier}/SOURCE_REVISION.json"])
            self.assertEqual((record["source_repo"], record["source_revision"], record["license"]),
                             ("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920", "Apache-2.0"))
            self.assertIn(f"{tier}/LICENSE", files)
        self.assertNotIn(tiers.DIFFERENCES, files)
        self.assertFalse(any(name.startswith("bf16/") for name in files))
        card = files["README.md"].decode()
        self.assertIn("\nbase_model: Qwen/Qwen4-35B-A3B", card)
        self.assertIn("not copied here", card)

    def test_the_record_of_an_earlier_run_serves_if_it_is_of_the_same_revisions(self):
        good = self.differences
        for record, message in ((good, None), (None, "is not of"),
                                ({**good, "source": {**good["source"], "revision": "0" * 40}}, "is not of aimeri/"),
                                ({**good, "official": {**good["official"], "revision": "0" * 40}}, "is not of Qwen/"),
                                ({**good, "different_in": {**good["different_in"], "lookup table": 1}}, "protected")):
            with self.subTest(record=record), tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
                output = Path(folder)
                acceptance.write_json(output / "plan.json", plan(differences_run=123, publish=True))
                (output / "differences-run").mkdir()
                if record is not None:
                    acceptance.write_json(output / "differences-run" / tiers.DIFFERENCES, record)
                if message:
                    with self.assertRaisesRegex(acceptance.RequestError, message):
                        tiers.compare(output)
                    self.assertFalse((output / tiers.DIFFERENCES).exists())
                else:
                    self.assertTrue(tiers.compare(output))
                    self.assertEqual(acceptance.read_json(output / tiers.DIFFERENCES), good)

    def test_a_rerun_commits_only_a_tier_that_is_not_right(self):
        self.build(publish=True)
        before = dict(self.hub.repositories[TARGET])
        again = self.build("2", publish=True)
        self.assertEqual(len(self.hub.commits), 3)
        self.assertEqual(self.hub.repositories[TARGET], before)
        for row in again["tiers"]["q4"]["files"]:  # the report is of the files that are there
            self.assertEqual(hashlib.sha256(before[row["path"]]).hexdigest(), row["sha256"])

        self.hub.repositories[TARGET]["q8/model-1.safetensors"] = b"something else"
        self.hub.repositories[TARGET]["q8/stray"] = b""
        self.build("3", publish=True)
        self.assertEqual(len(self.hub.commits), 4)
        self.assertEqual(self.hub.commits[3][1], {
            "q8/stray": "delete", "q8/model-1.safetensors": "add", "q8/SOURCE_REVISION.json": "add"})

    def test_the_weights_are_uploaded_when_the_hub_does_not_copy_them(self):
        hub = FakeHub(copies=False)
        hub.repositories[SOURCE] = self.source
        self.hub = hub
        self.build(publish=True, tiers=["bf16"])
        self.assertEqual(set(hub.commits[0][1].values()), {"add"})
        self.assertEqual(hub.repositories[TARGET]["bf16/model-1.safetensors"], self.source["model-1.safetensors"])

    def other_commit(self, **files):
        self.hub.repositories[TARGET].update(files)
        self.hub.commits.append(("someone else", {}))

    def test_a_tier_is_not_published_on_another_revision_than_it_was_made_for(self):
        self.hub.before_commit = [lambda: self.other_commit(**{"bf16/stray": b""})]
        with self.assertRaisesRegex(SystemExit, "changed while"):
            self.build(publish=True, tiers=["bf16"])
        # It did not take the refusal for a copy the Hub cannot make, and upload the weights.
        self.assertEqual([message for message, _ in self.hub.commits], ["someone else"])
        self.assertEqual([kind for kind, path in self.hub.operations if path == "bf16/model-1.safetensors"], ["copy"])
        self.build("2", publish=True, tiers=["bf16"])
        self.assertNotIn("bf16/stray", self.hub.repositories[TARGET])

    def test_the_card_names_the_tiers_that_are_there(self):
        for run, tier, present in (("1", "q8", {"q8"}), ("2", "q4", {"q4", "q8"}), ("3", "bf16", set(tiers.TIERS)),
                                   ("4", "q8", set(tiers.TIERS))):
            self.build(run, publish=True, tiers=[tier])
            card = self.hub.repositories[TARGET]["README.md"].decode()
            self.assertEqual({name for name in tiers.TIERS if f"- `{name}/`:" in card}, present)
        self.assertEqual(len(self.hub.commits), 3)

    def test_nothing_is_published_without_a_good_record_of_the_differences(self):
        good = self.differences
        for run, record, message in (
            ("1", None, "is not of"), ("2", {}, "is not of"),
            ("3", {**good, "source": {**good["source"], "revision": "0" * 40}}, "is not of"),
            ("6", {**good, "official": good["source"]}, "is not of Qwen/"),
            ("4", {**good, "different_in": {**good["different_in"], "MTP head": 1}}, "protected part"),
            ("5", {**good, "different_in": {}}, "protected part"),
        ):
            self.differences = record
            with self.subTest(record=record), self.assertRaisesRegex(acceptance.RequestError, message):
                self.build(run, publish=True)
        self.assertEqual(list(self.hub.repositories), [SOURCE])
        self.assertEqual(self.left, [])

    def test_an_incomplete_tier_is_refused_before_it_is_published(self):
        self.shards = {"model-1.safetensors": TENSORS["model-1.safetensors"]}
        with self.assertRaisesRegex(acceptance.RequestError, "not the source's tensors"):
            self.build(publish=True)
        self.assertEqual(self.hub.commits, [])


class CheckTierTests(unittest.TestCase):
    def check(self, backend, tier, change=lambda shards, files: None, bits=None):
        """`check_tier` of what `backend` writes for `TENSORS`, after `change`."""
        with tempfile.TemporaryDirectory() as root:
            snapshot, folder = Path(root, "source"), Path(root, "tier")
            write_snapshot(snapshot)
            shards, files = tier_shards(backend, tier), {}
            change(shards, files)
            write_snapshot(folder, shards, bits=bits or int(tier[1:]), tokenizer="tokenizer.json")
            for name in ("LICENSE", *tiers.DOCUMENTS):
                (folder / name).write_text("x", encoding="utf-8")
            files = {path.name: path for path in folder.iterdir()} | files
            files = {name: path for name, path in files.items() if path is not None}
            if files.pop("cut", None):
                shard = folder / "model-2.safetensors"
                shard.write_bytes(shard.read_bytes()[:-1])
            tiers.check_tier(tier, backend, files, snapshot, tiers.tensors(snapshot, list(TENSORS)))

    def test_what_both_backends_write_is_accepted(self):
        for backend, tier in MADE:
            with self.subTest(backend=backend, tier=tier):
                self.check(backend, tier)

    def test_every_way_a_tier_can_be_wrong(self):
        def put(name, value):
            return lambda shards, files: shards["model-2.safetensors"].update({name: value})

        def copied(name, value):
            return lambda shards, files: shards["model-1.safetensors"].update({name: value})
        source = TENSORS["model-1.safetensors"]
        for message, change in (
            ("has no .*tokenizer.json", lambda shards, files: files.update({"tokenizer.json": None})),
            ("the index and the files", lambda shards, files: files.update({"model-2.safetensors": None})),
            ("cut off", lambda shards, files: files.update(cut=Path("cut"))),
            ("not the source's tensors", lambda shards, files: shards["model-1.safetensors"].pop("mtp.c.weight")),
            ("not the source's tensors", put("another.weight", tensor("BF16", 1))),
            # The same size as the source's, and other values.
            ("visual.a.weight does not have the source's values", copied("model.visual.a.weight", tensor("BF16", 2))),
            ("mtp.c.weight does not have the source's values", copied("mtp.c.weight", tensor("BF16", 2))),
            ("visual.a.weight is I64", copied("model.visual.a.weight", tensor("I64", 2))),
            ("lm_head.weight is BF16", put("lm_head.weight", source["lm_head.weight"])),
            ("lm_head.weight is U8", put("lm_head.weight", tensor("U8", 3, 1, 144))),  # 4 bits in place of 8
            ("o_proj.weight is U8", put(LAYER + "self_attn.o_proj.weight", tensor("U8", 2, 8, 34))),  # 8 for 4
            ("shard_0.weight is U8", put(TABLE, tensor("U8", 4, 4, 18))),  # a row is missing
        ):
            with self.subTest(message=message), self.assertRaisesRegex(acceptance.RequestError, message):
                self.check("candle", "q4", change)
        with self.assertRaisesRegex(acceptance.RequestError, "config.json says 8 bits"):
            self.check("candle", "q4", bits=8)
        with self.assertRaisesRegex(acceptance.RequestError, "o_proj.scales is BF16"):
            self.check("mlx", "q4", put(LAYER + "self_attn.o_proj.scales", tensor("BF16", 2, 8)))


class PublishTests(unittest.TestCase):
    """The command line the other model repositories are published with."""

    def publish(self, hub, folder):
        arguments = ["publish_hf_tiers.py", "--repo", TARGET, "--map", f"{folder}=q4", "--message", "q4",
                     "--report", f"{folder}.json"]
        with mock.patch.dict("sys.modules", {"huggingface_hub": hub, "huggingface_hub.errors": hub.errors}), \
                mock.patch("sys.argv", arguments), mock.patch("builtins.print"):
            self.assertEqual(publish_hf_tiers.main(), 0)
        return acceptance.read_json(Path(f"{folder}.json"))

    def test_appledouble_metadata_fails_before_publication(self):
        for name, is_directory in [("unet/._model.safetensors", False),
                                   (".DS_Store", False), ("__MACOSX", True),
                                   ("prompt/._prompt.json", False)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as root:
                folder = Path(root)
                (folder / "model.safetensors").write_bytes(b"weights")
                forbidden = folder / name
                forbidden.parent.mkdir(parents=True, exist_ok=True)
                if is_directory:
                    forbidden.mkdir()
                else:
                    forbidden.write_bytes(b"metadata")
                with self.assertRaisesRegex(SystemExit, "macOS filesystem metadata"):
                    publish_hf_tiers.local_files(folder, "q4")
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            clean = folder / "model.safetensors"
            clean.write_bytes(b"weights")
            sidecar = folder / "._model.safetensors"
            sidecar.write_bytes(b"metadata")
            for mapping in ({"q4/__MACOSX/model": clean}, {"q4/model": sidecar}):
                with self.assertRaisesRegex(SystemExit, "macOS filesystem metadata"):
                    publish_hf_tiers.publish(TARGET, mapping, ["q4"], "q4")

    def test_clean_tiers_keep_existing_nonpublished_exclusions(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            weights = folder / "model.safetensors"
            weights.write_bytes(b"weights")
            for relative in ("prompt/README.md", ".cache/local.json", ".gitignore"):
                entry = folder / relative
                entry.parent.mkdir(parents=True, exist_ok=True)
                entry.write_bytes(b"excluded")
            self.assertEqual(publish_hf_tiers.local_files(folder, "q4"), {"q4/model.safetensors": weights})

    def test_two_jobs_can_publish_other_folders_of_a_repository_at_the_same_time(self):
        """`minimax-h3-image-publish` does: its MLX and its Candle job write to one repository."""
        hub = FakeHub()

        def other_job():
            hub.repositories[TARGET]["candle-q4/weights"] = b"theirs"
            hub.commits.append(("candle", {}))
        hub.before_commit = [other_job]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "q4")
            folder.mkdir()
            (folder / "weights").write_bytes(b"ours")
            report = self.publish(hub, folder)
        self.assertEqual(hub.repositories[TARGET], {"candle-q4/weights": b"theirs", "q4/weights": b"ours"})
        self.assertEqual([message for message, _ in hub.commits], ["candle", "q4"])
        self.assertEqual(report["revision"], "c2")

    def test_two_jobs_that_publish_the_same_folder_leave_one_whole_tier(self):
        hub = FakeHub()
        add = hub.CommitOperationAdd

        def other_job_first(**fields):  # after the repository was read, before the commit is sent
            if not hub.commits:
                hub.repositories[TARGET] = {"q4/weights": b"theirs", "q4/more-weights": b"theirs"}
                hub.commits.append(("the other", {}))
            return add(**fields)
        hub.CommitOperationAdd = other_job_first
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "q4")
            folder.mkdir()
            (folder / "weights").write_bytes(b"ours")
            self.publish(hub, folder)
        self.assertEqual(hub.repositories[TARGET], {"q4/weights": b"ours"})

    def test_a_commit_the_hub_refuses_for_another_reason_is_an_error(self):
        hub = FakeHub()

        def refuse():
            raise hub.errors.HfHubHTTPError("403")
        hub.before_commit = [refuse]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "q4")
            folder.mkdir()
            (folder / "weights").write_bytes(b"ours")
            with self.assertRaisesRegex(hub.errors.HfHubHTTPError, "403"):
                self.publish(hub, folder)
        self.assertEqual(hub.commits, [])


if __name__ == "__main__":
    unittest.main()
