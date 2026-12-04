"""Tests of the Qwen4 tier builder (`scripts/release/qwen4_tiers.py`) and of the shared Hub publisher."""

from __future__ import annotations

import hashlib
import json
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
TENSORS = {
    "model-1.safetensors": {"model.visual.a.weight": b"vvvv", "model.language_model.b.weight": b"bbbb"},
    "model-2.safetensors": {"mtp.c.weight": b"cccc", "x.ple.ple_embedding.ngram_embedding.shard_0.weight": b"tttt"},
}


def plan(**request):
    return tiers.plan({"MODEL_PROOF_HUB_ROOT": "/models/hub", acceptance.REQUEST_ENV: json.dumps(request)})


def write_shard(path, entries):
    header, data = {}, b""
    for name, value in entries.items():
        header[name] = {"dtype": "U8", "shape": [len(value)], "data_offsets": [len(data), len(data) + len(value)]}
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
        errors = types.ModuleType("huggingface_hub.errors")
        errors.HfHubHTTPError = type("HfHubHTTPError", (Exception,), {})
        errors.FileDuplicationError = type("FileDuplicationError", (Exception,), {})
        self.errors = errors

        def operation(kind):
            return lambda **fields: types.SimpleNamespace(kind=kind, **fields)
        self.CommitOperationAdd, self.CommitOperationCopy, self.CommitOperationDelete = map(
            operation, ("add", "copy", "delete"))
        hub = self

        class HfApi:
            def whoami(self):
                return {"name": "someone"}

            def create_repo(self, repo, **_):
                hub.repositories.setdefault(repo, {})

            def repo_exists(self, repo):
                return repo in hub.repositories

            def model_info(self, repo, revision=None, files_metadata=False):
                return types.SimpleNamespace(sha=f"c{len(hub.commits)}", siblings=hub_files(hub.repositories[repo]))

            def create_commit(self, repo_id, operations, commit_message, repo_type):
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

    def test_the_official_checkpoint_is_built_and_never_published(self):
        self.assertEqual(plan(source="official")["hub_snapshots"]["QWEN4_SNAPSHOT"]["repository"],
                         "Qwen/Qwen4-35B-A3B")
        for request in ({"source": "official", "publish": True}, {"source": "other"}, {"tiers": []},
                        {"tiers": ["q5"]}, {"publish": "yes"}, {"repository": "a/b"}):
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
            lambda shards: shards["model-1.safetensors"].update({"model.language_model.b.weight": b"bbbx"}))
        self.assertTrue(passed)
        self.assertEqual([(row["tensor"], row["change"]) for row in record["different_tensors"]],
                         [("model.language_model.b.weight", "other values")])
        self.assertEqual(self.staged, {"model-1.safetensors"})  # the rest of Qwen's release is not needed
        self.assertEqual((record["shards"], record["shards_with_the_same_digest"],
                          record["tensors_compared_byte_for_byte"]), (2, 1, 2))
        self.assertEqual(record["other_files_that_differ"], [])

    def test_a_difference_in_a_protected_part_fails(self):
        for file, name, part in (("model-1.safetensors", "model.visual.a.weight", "vision encoder"),
                                 ("model-2.safetensors", "mtp.c.weight", "MTP head"),
                                 ("model-2.safetensors", list(TENSORS["model-2.safetensors"])[1], "lookup table")):
            for change, value in (("other values", b"????"), ("another type or shape", b"?"), ("removed", None)):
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
        self.shards = TENSORS

    def build(self, run="1", **request):
        output = self.root / f"output-{run}"
        output.mkdir()
        acceptance.write_json(output / "plan.json", {**plan(**request), "snapshot": str(self.snapshot)})
        (output / tiers.DIFFERENCES).write_text("{}", encoding="utf-8")
        rows = [{"path": row.rfilename, "bytes": row.size, "kind": "lfs_sha256" if row.lfs else "git_blob_sha1",
                 "digest": row.lfs["sha256"] if row.lfs else row.blob_id} for row in hub_files(self.source)]
        acceptance.write_json(output / "hub-snapshots-receipt.json",
                              {"snapshots": {"QWEN4_SNAPSHOT": {"files": rows}}})

        def prepare(preparer, source, folder, tier, wrapper):
            self.assertEqual((preparer, source, wrapper), (Path("preparer"), self.snapshot, []))
            write_snapshot(folder, self.shards, bits=int(tier[1:]), tokenizer="tokenizer.json")
        with mock.patch.object(tiers, "prepare_tier", prepare), mock.patch("builtins.print"), \
                mock.patch.dict("sys.modules", {"huggingface_hub": self.hub,
                                                "huggingface_hub.errors": self.hub.errors}), \
                mock.patch.dict("os.environ", {"GITHUB_SHA": "f" * 40, "GITHUB_RUN_ID": run}):
            try:
                tiers.build(output, "candle", Path("preparer"), self.root / "scratch")
            finally:
                self.left = sorted(path.name for path in (self.root / "scratch").glob("*/*") if path.is_file())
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
            "q8/stray": "delete", "q8/model-1.safetensors": "copy", "q8/SOURCE_REVISION.json": "add"})

    def test_the_weights_are_uploaded_when_the_hub_does_not_copy_them(self):
        hub = FakeHub(copies=False)
        hub.repositories[SOURCE] = self.source
        self.hub = hub
        self.build(publish=True, tiers=["bf16"])
        self.assertEqual(set(hub.commits[0][1].values()), {"add"})
        self.assertEqual(hub.repositories[TARGET]["bf16/model-1.safetensors"], self.source["model-1.safetensors"])

    def test_an_incomplete_tier_is_refused_before_it_is_published(self):
        self.shards = {"model-1.safetensors": TENSORS["model-1.safetensors"]}
        with self.assertRaisesRegex(acceptance.RequestError, "not the source's tensors"):
            self.build(publish=True)
        self.assertEqual(self.hub.commits, [])


class CheckTierTests(unittest.TestCase):
    def test_every_way_a_tier_can_be_incomplete(self):
        names = {name for entries in TENSORS.values() for name in entries}
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "q4")
            # A matrix in MLX groups is three tensors.
            shards = {**TENSORS, "model-1.safetensors": {
                **TENSORS["model-1.safetensors"], "model.language_model.b.scales": b"s",
                "model.language_model.b.biases": b"b"}}
            write_snapshot(folder, shards, bits=4, tokenizer="tokenizer.json")
            for name in ("LICENSE", *tiers.DOCUMENTS):
                (folder / name).write_text("x", encoding="utf-8")
            files = {path.name: path for path in folder.iterdir()}
            tiers.check_tier("q4", files, names)
            for message, broken in (
                ("bits", ("q8", files, names)),
                ("tokenizer.json", ("q4", {k: v for k, v in files.items() if k != "tokenizer.json"}, names)),
                ("the index and the files", ("q4", {k: v for k, v in files.items() if k != "model-2.safetensors"}, names)),
                ("not the source's tensors", ("q4", files, names | {"another"})),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(acceptance.RequestError, message):
                    tiers.check_tier(*broken)
            shard = folder / "model-2.safetensors"
            shard.write_bytes(shard.read_bytes()[:-1])
            with self.assertRaisesRegex(acceptance.RequestError, "cut off"):
                tiers.check_tier("q4", files, names)


if __name__ == "__main__":
    unittest.main()
