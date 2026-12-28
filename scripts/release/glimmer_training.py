"""The recorded Glimmer trainer qualifications."""
from __future__ import annotations

from scripts.ci import glimmer_native_training as native, glimmer_training_contract as contract
from scripts.release import glimmer_qualification as gate
from scripts.release.glimmer_release import require

MODES = {"numerical", "supervised", "grpo"}


def select(doc, serving):
    """A backend may have no trainer, but never a partly proven one. Its three proofs may come from different commits."""
    rows = doc.get("training_qualifications")
    require(isinstance(rows, list), "missing Glimmer training inventory")
    selected = {}
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {"backend", "base", "reference_receipt_sha256", "proofs"}
                and row["backend"] in gate.BACKENDS and row["backend"] not in selected
                and isinstance(row["proofs"], dict) and row["proofs"].keys() == MODES
                and native.canonical(row["base"]) == native.canonical(contract.contract()["base"]),
                "wrong, repeated or incomplete Glimmer training qualification")
        backend = row["backend"]
        native.bridge.exact_sha(row["reference_receipt_sha256"], 64)
        require(all((backend, "bf16", gate.ORIGINAL, None, adapter) in serving for adapter in (None, doc["adapters"]["bf16"]["digest"])),
                "missing standalone Glimmer BF16 base or adapter")
        for link in row["proofs"].values():
            gate.coordinate(link)
        selected[backend] = row
    return selected


def verify_link(link, backend, mode, reference):
    """Check one new training result against GitHub. Its own run has already graded it."""
    receipt = gate.artifact(link, {(gate.REAL, f'{native.NAME}-{link["source_sha"]}')}, "receipt.json")
    gate.require_named(receipt, link, schema="glimmer-native-training-receipt-v2", accepted=True, reference_receipt_sha256=reference)
    require((receipt["request"]["backend"], receipt["request"]["mode"]) == (backend, mode), "swapped training proof")
