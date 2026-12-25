"""The second inputs of section 10.2 of the v3 pass rules (SW-7687), and the permission the training input needs.

The sealed contract modules accept only the first inputs, so the second ones live here. Their hashes are fixed by
crates/llm/testdata/glimmer/pass_rules_v3.md. The training input has no recorded permission yet, and this module
refuses it until the owner's record exists. Nothing here may create that record.

The record must also name eight more reference runs on that input, V1..V8. Section 9 applies the old rule with its own
limits, and those limits come from these runs. The seed tables of the document do not contain them.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from scripts.ci import glimmer_draft_reference_formats as draft, glimmer_quant_reference_artifact as quant
from scripts.ci import glimmer_training_contract as training
from scripts.ci.glimmer_pass_rules import INPUTS, LIMIT_SEEDS, token_digest

ROOT = training.ROOT
TRAINING_SHA256 = "e429c24d305a8a2518050989930a34851de4247b67c9a6254f8d8342c93442ab"
ADAPTER_SHA256 = "49c54e490549bfe12e518477ed5a362febf495acdd65f4c610e5d4d833aaf05d"
ANCHORS = {"short": 1133, "budget": 6304, "window": 200022}
# (row, layer and feature factors, then the modulus of the product term).
TAPS = {"first": (17, 31, 13, 97), "second": (19, 29, 11, 89)}
TAP_FORMULA = "((19*p + 29*layer + 11*f + (p*f)%89)%257 - 128)/128"
PERMISSION = training.DATA + "second_training_input_permission.json"
PERMISSION_SCHEMA = "glimmer-second-training-input-permission-v1"
PERMISSION_FIELDS = {"schema", "granted_by", "granted_on", "token_ids_sha256", "limit_seeds", "purpose", "statement"}
TEXTS = PERMISSION_FIELDS - {"limit_seeds"}
PURPOSE = "sw-7687-second-synthetic-numerical-training-input-only"


class PermissionMissing(PermissionError):
    """The owner has not recorded permission to train on the second input."""


def case(name):
    value, = [item for item in quant.cases() if item["name"] == name]
    return value


def training_tokens():
    source = case("schema")
    tokens = [200000] + (source["input_ids"] + source["forced_ids"])[43:212]
    if len(tokens) != 170 or token_digest(tokens) != TRAINING_SHA256:
        raise ValueError("the second training input changed")
    return tokens


def permission(root=ROOT):
    """The owner's recorded permission. Every caller that trains on the second input needs it."""
    path = root / PERMISSION
    if not path.is_file() or path.is_symlink():
        raise PermissionMissing(f"training on the second input needs the owner's recorded permission in {PERMISSION}. "
                                "Locking the pass rules does not extend the existing grant.")
    data = path.read_bytes()
    record = json.loads(data)
    if (not isinstance(record, dict) or set(record) != PERMISSION_FIELDS or record["schema"] != PERMISSION_SCHEMA
            or record["token_ids_sha256"] != TRAINING_SHA256 or record["purpose"] != PURPOSE
            or record["limit_seeds"] != list(LIMIT_SEEDS)
            or any(not isinstance(record[key], str) or not record[key].strip() for key in TEXTS)
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", record["granted_on"])):
        raise PermissionMissing("the recorded permission does not cover exactly the second training input and its eight limit runs")
    return record


def training_contract(which, root=ROOT):
    """The job that check_math and the trainer read. Only the token IDs differ on the second input."""
    if which not in INPUTS:
        raise ValueError("unknown pass rule input")
    job = training.contract()
    if which == "second":
        permission(root)
        job = dict(job, token_ids=training_tokens())
    return job


def draft_cases(which):
    if which not in INPUTS:
        raise ValueError("unknown pass rule input")
    return draft.CASES if which == "first" else tuple(dict(item, anchor=ANCHORS[item["name"]]) for item in draft.CASES)


def adapter_case(which):
    source = case("short")
    if which == "first":
        return source
    if which != "second":
        raise ValueError("unknown pass rule input")
    ids = source["input_ids"][2:]
    if len(ids) != 154 or token_digest(ids + source["forced_ids"]) != ADAPTER_SHA256 or ids[0] != 15651:
        raise ValueError("the second adapter input changed")
    return dict(source, input_ids=ids, position_ids=list(range(len(ids) + len(source["forced_ids"]))))
