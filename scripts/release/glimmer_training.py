"""The recorded Glimmer trainer qualifications."""
from __future__ import annotations

from scripts.ci import glimmer_native_training as native, glimmer_training_contract as contract
from scripts.release import glimmer_qualification as gate, trainer_qualification as tq
from scripts.release.glimmer_release import require

MODES = {"numerical", "supervised", "grpo"}
HISTORICAL_SCHEMA = tq.HISTORICAL_GLIMMER_TRAINING_SCHEMA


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
    """Check one historical training result against GitHub. Its own run has already graded it."""
    receipt = gate.artifact(link, {(gate.REAL, f'{native.NAME}-{link["source_sha"]}')}, "receipt.json")
    gate.require_named(receipt, link, schema=HISTORICAL_SCHEMA, accepted=True, reference_receipt_sha256=reference)
    require((receipt["request"]["backend"], receipt["request"]["mode"]) == (backend, mode), "swapped training proof")


def is_historical_receipt(receipt):
    """Old Glimmer training receipts remain historical and do not substitute for SW-F413 replayable evidence."""
    return isinstance(receipt, dict) and receipt.get("schema") == HISTORICAL_SCHEMA


def verify_replayable_evidence(bundle, backend, mode, *, expected_source_sha=None, changed_paths=None):
    """Independently regrade new SW-F413 Glimmer trainer qualification evidence on CPU.

    Refuses absent, tampered, stale or swapped evidence, failed learning controls and unsupported
    fidelity claims. When `expected_source_sha` differs from the bundle's observed source, validates
    relevant source differences so unaffected proofs can be reused without expiring.
    """
    require(backend in gate.BACKENDS and mode in MODES, "unknown Glimmer trainer backend or mode")
    if is_historical_receipt(bundle):
        raise ValueError("historical glimmer-native-training-receipt-v2 cannot satisfy new SW-F413 qualification")
    grade = tq.require_regraded(
        bundle,
        expected_family="glimmer",
        expected_backend=backend,
        expected_objective=mode,
    )
    if expected_source_sha is not None:
        return tq.validate_trial_branch_reuse(bundle, expected_source_sha, changed_paths=changed_paths)
    return {"disposition": "fresh", "reusable": True, "grade": grade}
