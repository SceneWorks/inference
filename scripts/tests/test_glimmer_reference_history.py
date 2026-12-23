"""Metadata-only refusal tests for the pre-v3 reference boundary."""
import hashlib
import unittest
from unittest.mock import patch

from scripts.ci import glimmer_reference_history as history
from scripts.ci import glimmer_adapter_reference as adapters, glimmer_draft_reference as drafts
from scripts.ci import glimmer_training_reference as training


class ReferenceHistory(unittest.TestCase):
    def test_all_registered_selections_seal_exact_current_inputs(self):
        self.assertEqual(len(history.RUNS), 22)
        self.assertEqual({key[:2] for key, _ in history.RUNS.values()}, set(history.CLOSURES))
        for (kind, build), (_, current) in history.CLOSURES.items():
            self.assertNotEqual(build, "candle_q8")
            if kind == "training":
                files, _ = training.closure()
            elif kind == "draft":
                files, *_ = drafts.closure(build, "bf16" if build == "mlx_q8" else build)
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
