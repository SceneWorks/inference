"""Metadata-only refusal tests for the pre-v3 reference boundary."""
import hashlib
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_reference_history as history
from scripts.ci import glimmer_adapter_reference as adapters, glimmer_draft_reference as drafts
from scripts.ci import glimmer_training_reference as training
from scripts.ci import glimmer_quant_history as quant


class ReferenceHistory(unittest.TestCase):
    def test_only_exact_candle_w8a16_survives_mlx_replacement(self):
        self.assertEqual(set(quant.HISTORY[quant.CANDLE_SOURCE]), {("candle_q8", "w8a16-bf16kv")})
        self.assertEqual(set(history.CANDLE_RUNS), {51310185771, 51311637970})
        self.assertEqual(quant.HISTORY[quant.CANDLE_SOURCE]["candle_q8", "w8a16-bf16kv"][0], 51310186123)
        for build, current in quant.AUDITED.items():
            self.assertEqual(quant.formats.digest(quant.oracle.closure(build)[0]), current)
        with self.assertRaises(ValueError):
            drafts.fmt.exact_pair("candle-cuda", "candle_q8", "native-bf16kv", "bf16")
        drafts.fmt.exact_pair("candle-cuda", "candle_q8", "w8a16-bf16kv", "bf16")
        for run, ((kind, build, mode, backend), _) in history.CANDLE_RUNS.items():
            target = dict(build=build, mode=mode, backend=backend)
            if kind == "draft":
                files, *_ = drafts.closure(build, "bf16")
            else:
                target.update(adapter_origin="bf16", adapter_digest=adapters.fmt.FIXTURE_DIGESTS["bf16"])
                files, *_ = adapters.closure(target)
            audited = {k:v for k,v in files.items() if k != history.PATH}
            self.assertEqual(history.fmt.digest(audited), history.CANDLE_CLOSURES[kind][1])
            aid, digest = history.CANDLE_ARCHIVES[kind]
            ref = dict(source_sha=history.CANDLE_SOURCE, run_id=run, run_attempt=1, artifact_id=aid, artifact_sha256=digest)
            with patch.object(history, "git", return_value=b""):
                for change in (dict(artifact_sha256="0"*64), dict(artifact_id=1), dict(run_id=1), dict(run_attempt=2)):
                    with self.assertRaises(ValueError):
                        history.checked_files(kind, files, ref | change, target, "f"*40)
                with self.assertRaises(ValueError):
                    history.checked_files(kind, files, ref, target | dict(build="mlx_q8"), "f"*40)
                with self.assertRaises(ValueError):
                    history.receipt_files(kind, files, history.CANDLE_SOURCE, run, 1, target)

    def test_all_registered_selections_seal_exact_current_inputs(self):
        self.assertEqual(len(history.RUNS), 20)
        self.assertEqual({key[:2] for key, _ in history.RUNS.values()}, set(history.CLOSURES))
        for (kind, build), (_, current) in history.CLOSURES.items():
            self.assertIn(build, ("bf16", "int4", "nvfp4"))
            if kind == "training":
                files, _ = training.closure()
            elif kind == "draft":
                files, *_ = drafts.closure(build, build)
            else:
                origin = adapters.fmt.ORIGINS[build]
                files, *_ = adapters.closure(dict(build=build, adapter_origin=origin,
                                                  adapter_digest=adapters.fmt.FIXTURE_DIGESTS[origin]))
            files.pop(history.PATH)
            self.assertEqual(history.fmt.digest(files), current, (kind, build))

    def test_only_registered_original_blobs_and_request_replay(self):
        path = "scripts/ci/glimmer_quant_reference_formats.py"
        sha = lambda data: hashlib.sha256(data).hexdigest()
        consumer = "f" * 40
        request = dict(source_sha=history.SOURCE, gpu=1)
        ref = dict(source_sha=history.SOURCE, run_id=1, run_attempt=1)
        files = {history.PATH: sha(b"reader"), path: sha(b"current"), "model#bf16": sha(b"model")}
        prior = {path: sha(b"original"), "model#bf16": sha(b"model")}
        diff = [history.PATH, path]

        def git(cmd, *args):
            if cmd == "diff":
                return "\n".join(diff).encode()
            if cmd == "rev-parse":
                return consumer.encode()
            if cmd == "show":
                return {f"{consumer}:{history.PATH}": b"reader", f"{history.SOURCE}:{path}": b"original"}[args[0]]

        digest = history.fmt.digest
        seals = (digest(prior), digest({k: v for k, v in files.items() if k != history.PATH}))
        runs = {1: (("training", "bf16", None, 1), digest(request))}
        with patch.object(history, "git", git), patch.object(history, "RUNS", runs), \
                patch.object(history, "CLOSURES", {("training", "bf16"): seals}):
            self.assertEqual(history.checked_files("training", files, ref, request, consumer), prior)
            self.assertEqual(history.receipt_files("training", files, history.SOURCE, 1, 1, request), prior)
            for altered in (dict(ref, run_attempt=2), dict(ref, run_id=2), dict(ref, source_sha="e" * 40)):
                with self.assertRaises(ValueError):
                    history.checked_files("training", files, altered, request, consumer)
            with self.assertRaises(ValueError):
                history.receipt_files("training", files, history.SOURCE, 1, 1, dict(request, policy="other"))
            for name in files:
                with self.assertRaises(ValueError):
                    history.checked_files("training", {**files, name: sha(b"changed")}, ref, request, consumer)
            diff.append("unrelated.py")
            with self.assertRaises(ValueError):
                history.checked_files("training", files, ref, request, consumer)
