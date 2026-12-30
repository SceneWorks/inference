"""The recorded trainer qualifications. No downloads or native execution."""
from copy import deepcopy
import unittest

from scripts.release import glimmer_training as training
from scripts.tests.test_glimmer_release import ROOT, gate, release, row, trainer


class ReleaseTrainingTests(unittest.TestCase):
    def test_training_rows_require_both_serving_combinations_and_independent_proofs(self):
        doc, _, assistants, _ = release.inventory(ROOT)
        adapter = doc["adapters"]["bf16"]["digest"]
        doc = dict(doc, qualifications=[row("mlx", "bf16"), row("mlx", "bf16", adapter)])
        serving, _ = gate._select_rows(doc, assistants)
        def select(rows, selected=serving):
            return training.select(dict(doc, training_qualifications=rows), selected)
        value = trainer("mlx")
        self.assertEqual(select([value]), {"mlx": value})
        # The three proofs may come from different commits, and the other backend may have none.
        value["proofs"]["grpo"]["source_sha"] = "e"*40
        self.assertEqual(select([value]), {"mlx": value})
        with self.assertRaises(ValueError):
            select([value], dict(list(serving.items())[1:]))
        with self.assertRaises(ValueError):
            select([value, value])
        for change in (dict(backend="cuda"), dict(base=dict(value["base"], proof_base=0)),
                       dict(reference_receipt_sha256="invalid"), dict(proofs={})):
            with self.assertRaises(ValueError):
                select([value | change])
        for change in (dict(source_sha="main"), dict(run_id=True), dict(receipt_sha256=None)):
            bad = deepcopy(value)
            bad["proofs"]["grpo"].update(change)
            with self.assertRaises(ValueError):
                select([bad])

    def test_historical_receipt_stays_historical_and_cannot_bypass_replayable_verification(self):
        old_receipt = {
            "schema": training.HISTORICAL_SCHEMA,
            "accepted": True,
            "request": {"backend": "mlx", "mode": "numerical"},
        }
        self.assertTrue(training.is_historical_receipt(old_receipt))
        with self.assertRaises(ValueError):
            training.verify_replayable_evidence(old_receipt, "mlx", "numerical")


if __name__ == "__main__":
    unittest.main()
