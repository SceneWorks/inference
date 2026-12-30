"""Check the recorded Glimmer results. A result is verified once, when it is recorded, and stays valid afterwards.

The workflow run of a proof graded it. `verify_candidate` checks each new link against GitHub once, before the link is
committed. `verify_release` reads only the committed record and never uses the network.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci import glimmer_adapted_q8 as adapted_q8, glimmer_app_build as app_build, glimmer_reference_artifact as actions
from scripts.ci.glimmer_source_closure import source_identity
from scripts.release.glimmer_q8 import unique
from scripts.release.glimmer_release import CONSUMERS, consumer_rows, formats, inventory, require

NATIVE_FIDELITY = adapted_q8.NATIVE_FIDELITY
REFERENCE_PARITY_ONLY = adapted_q8.REFERENCE_PARITY_ONLY
FIDELITY_STATUSES = adapted_q8.FIDELITY_STATUSES


def row_fidelity_status(row):
    """The declared fidelity tier of a qualification row (defaulting to native-fidelity)."""
    return row.get("fidelity_status", NATIVE_FIDELITY)

REAL = ".github/workflows/real-weights.yml"
BACKENDS = ("mlx", "candle-cuda")
MAX_RECEIPT = 64 * 1024**2
CAPABILITIES = ["image", "video", "atem", "continuation", "always_on_reasoning"]
ORIGINAL = "native-bf16kv"
# The step check is loose at long contexts. These tests compare the attention of the same modes with FP64 there.
ATTENTION = {"candle-cuda": "candle-llm/candle_llm/models::llama::tests::glimmer_fp64::glimmer_attention_keeps_fp32_sums_on_cuda",
             # One run takes the kernels of this Mac and those of each older Mac.
             "mlx": "mlx-llm/mlx_llm/provider::glimmer_proof::attention::glimmer_attention_kernels"}


MIXED_KERNELS = "a run with the kernels of an older Mac and a normal one cannot replace each other"


def coordinate(link, *, packed=False):
    """The exact run, artifact and digests of one recorded result."""
    require(isinstance(link, dict) and isinstance(link.get("receipt_sha256"), str)
            and re.fullmatch("[a-f0-9]{64}", link["receipt_sha256"]), "missing receipt seal")
    ref = dict(link)
    del ref["receipt_sha256"]
    if packed:
        require(isinstance(ref.pop("request", None), dict), "missing exact packed dispatch request")
    actions.validate_request({"selection": actions.PROOFS["candle-cuda"], "glimmer_reference": ref}, "candle-cuda")
    return ref


def check_revision(sha):
    """Only the staged GRPO proof (glimmer_native_training.py) still asks for unchanged sources."""
    return source_identity(sha, formats.ROOT)


def artifact(link, routes, receipt_name):
    """The receipt that this exact successful manual run published. `routes` holds pairs of workflow and artifact name."""
    from scripts.ci.glimmer_native import archive_bytes
    source, run, attempt, aid = (link[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    job = actions.api(f"runs/{run}/attempts/{attempt}")
    item = actions.api(f"artifacts/{aid}")
    require((job["id"], job["run_attempt"], job["head_sha"], job["event"], job["status"], job["conclusion"]) ==
            (run, attempt, source, "workflow_dispatch", "completed", "success")
            and job["head_repository"]["full_name"].lower() == "sceneworks/inference"
            and (job["path"], item["name"]) in {(workflow, f"{name}-{run}-{attempt}") for workflow, name in routes}
            and item["id"] == aid and item["expired"] is False
            and item["workflow_run"]["id"] == run and item["workflow_run"]["head_sha"] == source
            and item["digest"] == "sha256:" + link["artifact_sha256"],
            "not the exact successful Glimmer artifact")
    data = archive_bytes(aid)
    require(hashlib.sha256(data).hexdigest() == link["artifact_sha256"], "Actions ZIP digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        # Only read the named entry, never extract a path supplied by the archive.
        require(archive.namelist().count(receipt_name) == 1 and archive.getinfo(receipt_name).file_size <= MAX_RECEIPT,
                "missing, repeated or oversized receipt")
        content = archive.read(receipt_name)
        require(hashlib.sha256(content).hexdigest() == link["receipt_sha256"], "receipt digest mismatch")
        receipt = json.loads(content, object_pairs_hook=unique)
        if "proof_receipt_sha256" in receipt:
            # A BF16 receipt seals the receipt of its test runner, which records the build and the model.
            content = archive.read("proof/receipt.json")
            require(hashlib.sha256(content).hexdigest() == receipt["proof_receipt_sha256"], "runner receipt digest mismatch")
            receipt["cases"] = json.loads(content, object_pairs_hook=unique)["cases"]
    return receipt


def same(one, two):
    """Equal values of equal JSON types: true never stands in for 1."""
    return json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


def require_named(receipt, link, **expected):
    """The receipt names its own source and run, and what the evidence says that it proves."""
    expected |= {key: link[key] for key in ("run_id", "run_attempt")}
    wrong = [key for key, value in expected.items() if not same(receipt.get(key), value)]
    if receipt["source"]["revision"] != link["source_sha"]:
        wrong.append("source")
    require(not wrong, "the receipt belongs to another result: " + ", ".join(wrong))


def model_proof(link, receipt, selection):
    # This older receipt does not repeat its run. GitHub and the artifact name do.
    require_named(receipt | {key: link[key] for key in ("run_id", "run_attempt")}, link, accepted=True, request_selection=selection)


def require_app_build(backend, preparation, proof=app_build.APP):
    """An MLX result counts only for the app's own build: optimized and for macOS 26.2."""
    require(backend != "mlx" or proof.items() >= app_build.APP.items(), "the native proof is not registered with the app's build")
    app_build.require_prepared(dict(backend=backend), preparation)


def verdict(limits):
    """What a receipt says about itself. `limits` names the step or layer check that decides instead, if there is one."""
    return dict(accepted=limits is None, whole_model_limits=limits)


def native_receipt(link, scope, build, architecture=None):
    """The generation proof of one build and mode. `architecture` is the older Mac whose kernels it had to use."""
    from scripts.ci import glimmer_quant_native as native
    backend, key, mode = scope
    source = link["source_sha"]
    if key != "bf16":
        receipt = artifact(link, {(REAL, f"glimmer-quant-native-{source}")}, "receipt.json")
        request = dict(backend=backend, build=key, mode=mode)
        require_named(receipt, link, request=link["request"], **verdict(native.whole_model(request) if native.step_checked(request) else None))
        require((receipt["model"]["repo"], receipt["model"]["revision"]) == (build["repository"], build["revision"]), "wrong packed proof base")
        require_app_build(backend, receipt["build_preparation"], receipt["proof"])
    else:
        receipt = artifact(link, {(REAL, f"glimmer-bf16-native-{source}"), (actions.WORKFLOW, f"model-proof-{source}-{backend}")}, "receipt.json")
        if "request_selection" in receipt:
            model_proof(link, receipt, actions.PROOFS[backend])
        else:
            require_named(receipt, link, schema="glimmer-bf16-native-receipt-v1", **verdict(None))
            require(receipt["request"]["backend"] == backend, "wrong BF16 proof backend")
        case, = receipt.get("cases", [{}])
        base = case.get("hub_snapshots", {}).get("GLIMMER_BF16_DIR", {})
        require(all(base.get(key) == build[key] for key in ("repository", "revision")), "wrong BF16 proof base")
        require_app_build(backend, case.get("build_preparation"))
    require(app_build.requested(receipt.get("request", {})) == architecture, MIXED_KERNELS)


def component_receipt(link, identity, build, draft, architecture=None, *, fidelity_status=None):
    """An adapter or draft proof. Either producer can publish a run with both, whose receipt then names both."""
    receipt = artifact(link, {(REAL, f'glimmer-{kind}-{link["source_sha"]}') for kind in ("adapter", "draft")}, "receipt.json")
    limits = replaced_limits(identity)
    require_app_build(identity[0], receipt["build_preparation"], receipt["proof"])
    require_named(receipt, link, **dict(zip(("backend", "build", "mode"), identity)), adapter_digest=identity[4],
                  base_revision=build["revision"], draft_revision=draft and draft["revision"], **verdict(limits))
    request = receipt["request"]
    require(app_build.requested(request) == architecture, MIXED_KERNELS)
    require(limits is None or request["layer_residency"] == "resident" and (
        layer_component(identity) or request["offload_policy"] == "resident"),
            "a step or layer check decides only for a resident proof")
    if identity[:2] == ("mlx", "mlx_q8") and identity[4] is not None:
        if "reference_parity" in receipt:
            require(receipt["reference_parity"] is True, "adapted Q8 reference parity failed")
        if "native_fidelity" in receipt:
            require(type(receipt["native_fidelity"]) is bool, "invalid receipt native_fidelity")
            receipt_native = receipt["native_fidelity"]
        elif "fidelity_status" in receipt:
            require(receipt["fidelity_status"] in FIDELITY_STATUSES, "invalid receipt fidelity_status")
            receipt_native = receipt["fidelity_status"] == NATIVE_FIDELITY
        else:
            receipt_native = False if "q8_drift_limit" in receipt else receipt.get("transfer_parity") is True
        if "fidelity_status" in receipt:
            expected_status = NATIVE_FIDELITY if receipt_native else REFERENCE_PARITY_ONLY
            require(receipt["fidelity_status"] == expected_status, "inconsistent receipt fidelity_status")
        if fidelity_status is not None:
            if fidelity_status == NATIVE_FIDELITY:
                require(receipt_native is True, "over-limit native MLX Q8 LoRA build cannot claim native-fidelity")
            elif fidelity_status == REFERENCE_PARITY_ONLY:
                require(receipt_native is False, "native-fidelity receipt should not be marked reference-parity-only")


def step_receipt(link):
    from scripts.ci import glimmer_quant_native as native
    request = link["request"]
    # The W4A16 check runs in the same MLX controller, so its artifact has the same name.
    name = "glimmer-mlx-w4a8-steps" if request["backend"] == "mlx" else "glimmer-w4a8-components"
    receipt = artifact(link, {(REAL, f'{name}-{link["source_sha"]}')}, "diagnostic.json")
    require_named(receipt, link, schema=native.diagnostic_schema(request), request=request, accepted=False)
    require(receipt["comparison"]["accepted"] is True, "the step check refused its source")
    require_app_build(request["backend"], receipt.get("build_preparation"))


def layer_receipt(link, scope, build):
    from scripts.ci import glimmer_lora_layers_native as lora_layers, glimmer_nvfp4_lora_native as nvfp4
    if scope[1] == "nvfp4":
        receipt = artifact(link, {(REAL, f'{nvfp4.SELECTION}-{link["source_sha"]}')}, "receipt.json")
        require(receipt["plan"]["adapter"] == build["reference_adapter_digest"], "the layer check used another adapter")
        schema, receipt = nvfp4.SCHEMA, receipt | {key: receipt["plan"][key] for key in ("source", "request")}
    else:
        receipt = artifact(link, {(REAL, f'{lora_layers.ARTIFACT}-{link["source_sha"]}')}, "diagnostic.json")
        schema = lora_layers.tables.SCHEMA
        require_app_build(scope[0], receipt.get("build_preparation"))
    require_named(receipt, link, schema=schema, request=link["request"], accepted=True)


def attention_receipt(link, backend):
    """The FP64 attention test of this backend."""
    receipt = artifact(link, {(actions.WORKFLOW, f'model-proof-{link["source_sha"]}-{backend}')}, "receipt.json")
    model_proof(link, receipt, ATTENTION[backend])
    case, = receipt["cases"]
    require_app_build(backend, case.get("build_preparation"))


def memory_receipt(link, scope, build, draft):
    from scripts.release import glimmer_memory as memory
    backend, key, _, adapter = scope
    source = link["source_sha"]
    receipt = artifact(link, {(memory.WORKFLOW, f"glimmer-memory-{backend}-{key}-{source}")}, "glimmer-memory-receipt.json")
    require(receipt["schema"] == memory.SCHEMA and receipt["evidence"] == "measured" and receipt["source_sha"] == source
            and (receipt["backend"], receipt["build"], receipt["base"]["revision"]) == (backend, key, build["revision"])
            and (receipt["adapter"] or {}).get("digest") == adapter
            and (receipt["draft"] or {}).get("revision") == (draft and draft["revision"])
            and receipt["endpoints"].keys() == set(memory.ENDPOINTS)
            and all((e["run_id"], e["run_attempt"]) == (str(link["run_id"]), str(link["run_attempt"]))
                    for e in receipt["endpoints"].values()), "memory observation belongs to another configuration")


def drafting_step_checked(identity):
    """The drafting proof of a step-checked mode without an adapter. Its plain target takes the step receipt of the mode."""
    from scripts.ci import glimmer_quant_native as native
    return identity[:3] in native.STEP_CHECKED and identity[3] is not None and identity[4] is None


def layer_component(identity):
    """An adapter, with or without a draft model, in a mode whose limits lora_layers_v1.md replaces."""
    from scripts.ci.glimmer_lora_layers import COMPONENTS
    return identity[:3] in COMPONENTS and identity[4] is not None


def layer_checked(identity):
    """An adapter proof, with or without a draft model, whose whole-model limits a layer check replaces."""
    from scripts.ci.glimmer_native import LAYER_CHECKED
    return layer_component(identity) or identity[:3] == LAYER_CHECKED and identity[4] is not None


def replaced_limits(identity):
    """The limits that an adapter or draft receipt of this row must name as replaced, or None for an ordinary one."""
    from scripts.ci import glimmer_lora_layers_native as lora_layers, glimmer_native, glimmer_quant_native as native
    row = dict(zip(("backend", "build", "mode"), identity))
    if layer_component(identity):
        return lora_layers.whole_model(row)
    if layer_checked(identity):
        return glimmer_native.WHOLE_MODEL
    return native.whole_model(row) if drafting_step_checked(identity) else None


def required_identities(doc):
    # Independent of rows supplied by the release. Q8 uses the explicitly
    # paired BF16 assistant and adapter. Neither QAD build can inherit them.
    for backend, q8 in (("mlx", "mlx_q8"), ("candle-cuda", "candle_q8")):
        for build in ["bf16", q8, "int4"] + (["nvfp4"] if backend == "candle-cuda" else []):
            origin = "bf16" if build == q8 else build
            for mode in formats.MODES.get(build, (ORIGINAL,)):
                for draft in (None, origin):
                    for adapter in (None, doc["adapters"][origin]["digest"]):
                        yield backend, build, mode, draft, adapter


def _select_rows(doc, assistants, *, candidate=True):
    """The recorded combinations. The memory link is optional.

    `candidate` changes nothing. The staged GRPO proof (glimmer_native_training.py) still passes it.
    """
    from scripts.ci import glimmer_quant_native as native
    result = {}
    required = set(required_identities(doc))
    for row in doc["qualifications"]:
        require(set(row) - {"fidelity_status"} == {"backend", "build", "mode", "draft", "adapter_digest", "capabilities", "proofs"},
                "invalid Glimmer release combination")
        fidelity_status = row_fidelity_status(row)
        require(fidelity_status in FIDELITY_STATUSES, "invalid Glimmer fidelity status")
        backend, key = row["backend"], row["build"]
        if fidelity_status == REFERENCE_PARITY_ONLY:
            require((backend, key) == ("mlx", "mlx_q8") and row["adapter_digest"] is not None,
                    "reference-parity-only fidelity status applies only to MLX Q8 with an adapter")
        identity = (backend, key, row["mode"], row["draft"], row["adapter_digest"])
        require(identity in required, "unsupported Glimmer release combination")
        draft = assistants[row["draft"]] if row["draft"] else None
        optional = (["adapter"] if row["adapter_digest"] else []) + (["draft"] if draft else [])
        links = {"native", *optional}
        require(row["capabilities"] == CAPABILITIES + optional and row["proofs"].keys() - {"memory"} == links,
                "missing qualification or unsupported capability")
        require(identity not in result, "duplicate Glimmer qualification")
        for kind, link in row["proofs"].items():
            coordinate(link, packed=kind == "native" and key != "bf16")
        if key != "bf16":
            request = row["proofs"]["native"]["request"]
            require(all(request.get(k) == row[k] for k in ("build", "backend", "mode")), "wrong native packed proof selection")
            require(app_build.requested(request) is None, MIXED_KERNELS)
            # The runtime refuses the whole file for one request of another form. The step and trial policies are not proofs.
            native.exact_request(request, row["proofs"]["native"]["source_sha"])
            require(request["policy"] in native.POLICIES, "this policy does not select a generation proof")
        result[identity] = row
    return result, required


def _select_steps(doc, rows, older):
    """One step receipt beside each generation proof of a step-checked mode, with the same references.

    The proof with the kernels of an older Mac needs its own, because those kernels give other steps.
    """
    from scripts.ci import glimmer_quant_native as native
    links = doc.get("step_proofs", [])
    require(isinstance(links, list), "wrong step inventory")
    steps = {}
    for link in links:
        coordinate(link, packed=True)
        request = link["request"]
        scope = (*(request.get(key) for key in ("backend", "build", "mode")), app_build.requested(request))
        require(native.step_checked(request), "this link does not select a step check")
        check = native.mlx_steps.named(request)
        policies = (native.components.STEP_POLICIES if request["backend"] != "mlx" else native.mlx_steps.W4A16_POLICIES
                    if check == "W4A16" else native.mlx_steps.POLICIES)
        require(request.get("policy") in policies, f"this link does not select the {check} step check")
        require(scope not in steps, f"duplicate {check} step receipt")
        steps[scope] = link
    proofs = [((*identity[:3], None), row["proofs"]["native"]) for identity, row in rows.items() if identity[:3] in native.STEP_CHECKED]
    proofs += [((*scope, app_build.FULL_MODEL_ARCHITECTURE), link) for scope, link in older.items() if scope in native.STEP_CHECKED]
    require(steps.keys() <= {scope for scope, _ in proofs}, "a step receipt belongs to a mode without native evidence")
    for scope, proof in proofs:
        check = native.mlx_steps.named(proof["request"])
        require(scope in steps, f"missing {check} step receipt for {scope[2]}" + (" with the kernels of an older Mac" if scope[3] else ""))
        link = steps[scope]
        require(all(link["request"].get(key) == proof["request"].get(key) for key in ("quant_reference", "bf16_reference")),
                f"the {check} step receipt used other references than the native proof")
        require(all(proof["request"].get(key) == "resident" for key in ("layer_residency", "offload_policy")),
                f"the {check} step check covers resident layers and vision only, so its native proof must be resident")
    return steps


def _select_attention(doc, steps, layers):
    """One run of the FP64 attention test for each backend with step receipts or LoRA layer checks.

    The attention bounds of both are too wide at long contexts to refuse BF16 partial sums or softmax weights.
    """
    links = doc.get("attention_proofs", [])
    require(isinstance(links, list), "wrong FP64 attention inventory")
    attention = {}
    for link in links:
        require(isinstance(link, dict) and link.get("backend") in ATTENTION, "unknown FP64 attention backend")
        coordinate({name: value for name, value in link.items() if name != "backend"})
        require(link["backend"] not in attention, "duplicate FP64 attention receipt")
        attention[link["backend"]] = link
    missing = {scope[0] for scope in (*steps, *layers)} - attention.keys()
    require(not missing, "missing FP64 attention receipt for " + " and ".join(sorted(missing)))
    return attention


def _select_layers(doc, rows):
    """The layer check beside every adapter proof that needs one.

    One check serves the adapter proof and the combined proof of its backend, build and mode.
    """
    from scripts.ci import glimmer_lora_layers_native as lora_layers, glimmer_native, glimmer_nvfp4_lora_native as nvfp4
    from scripts.ci.glimmer_lora_layers import COMPONENTS
    links = doc.get("layer_proofs", [])
    require(isinstance(links, list), "wrong layer check inventory")
    checks = {}
    for link in links:
        coordinate(link, packed=True)
        request = link["request"]
        if request.get("selection") == nvfp4.SELECTION:
            scope = glimmer_native.LAYER_CHECKED
        else:
            require(request.get("policy") in lora_layers.ROUTES, "this link does not select the layer check")
            scope = tuple(request.get(key) for key in ("backend", "build", "mode"))
            require(scope in COMPONENTS, "this layer check does not cover the build and mode that it names")
            require(request.get("adapter_digest") == doc["adapters"][scope[1]]["digest"], "the layer check used another adapter")
        require(scope not in checks, "duplicate layer check receipt")
        checks[scope] = link
    needed = {identity[:3] for identity in rows if layer_checked(identity)}
    require(checks.keys() <= needed, "a layer check receipt belongs to a mode without native evidence")
    require(needed <= checks.keys(), "missing layer check receipt for LoRA on " + ", ".join(sorted(scope[2] for scope in needed - checks.keys())))
    return checks


def _select_older(doc, rows):
    """The optional second generation proof of an MLX build and mode, with the kernels of an older Mac.
    The link marked `"proof": "adapter"` is that of the Q8 build with its adapter alone.

    It runs on an M5 that takes the kernels of an M4 Max. No receipt here comes from an older Mac.
    """
    from scripts.ci import glimmer_variants_artifact as variants
    links = doc.get("older_mac_proofs", [])
    require(isinstance(links, list), "wrong older Mac inventory")
    adapted_q8 = ("mlx", "mlx_q8", ORIGINAL, None, doc["adapters"]["bf16"]["digest"])
    older = {}
    for link in links:
        if isinstance(link, dict) and "proof" in link:
            require(link["proof"] == "adapter", "unknown older Mac proof")
            coordinate({key: value for key, value in link.items() if key != "proof"})
            require(adapted_q8 not in older, "duplicate older Mac receipt")
            older[adapted_q8] = link
            continue
        packed = isinstance(link, dict) and "request" in link
        coordinate(link, packed=packed)
        scope = ("mlx", "bf16", ORIGINAL)
        if packed:
            request = link["request"]
            scope = tuple(request.get(key) for key in ("backend", "build", "mode"))
            require(app_build.requested(request) is not None, MIXED_KERNELS)
        require(scope not in older, "duplicate older Mac receipt")
        older[scope] = link
    proofs = {identity[:3]: row["proofs"]["native"] for identity, row in rows.items() if identity[0] == "mlx"}
    if adapted_q8 in rows:
        proofs[adapted_q8] = rows[adapted_q8]["proofs"]["adapter"]
    require(older.keys() <= proofs.keys(), "an older Mac receipt belongs to a mode without native evidence")
    for scope, link in older.items():
        require(all(link.get("request", {}).get(key) == proofs[scope].get("request", {}).get(key)
                    for key in ("quant_reference", "bf16_reference", variants.FIELD)),
                "the older Mac receipt used other references or limits than the native proof")
    return older


def validate(doc, assistants):
    """Check the structure of the record without the network. Returns its rows, its trainers and what each artifact proves."""
    from scripts.release import glimmer_training as training
    rows, _ = _select_rows(doc, assistants)
    older = _select_older(doc, rows)
    steps = _select_steps(doc, rows, older)
    layers = _select_layers(doc, rows)
    attention = _select_attention(doc, steps, layers)
    trainers = training.select(doc, rows)
    claims = {}

    def claim(kind, scope, link):
        value = (kind, scope, link)
        require(same(claims.setdefault(link["artifact_id"], value), value), "Glimmer artifact reused outside its verified scope")

    for identity, row in rows.items():
        backend, build, mode, draft, adapter = identity
        for kind, link in row["proofs"].items():
            # As in the runtime: rows of one mode share its generation proof, modes with the same weights share a
            # measured pair, and one run can prove both components of its own row.
            if kind == "native":
                claim(kind, (backend, build, mode), link)
            elif kind == "memory":
                claim(kind, (backend, build, draft, adapter), link)
            else:
                claim("component", identity, link)
    for kind, links in (("older", older), ("step", steps), ("layer", layers), ("attention", attention)):
        for scope, link in links.items():
            claim(kind, scope, link)
    for backend, row in trainers.items():
        for mode, link in row["proofs"].items():
            claim("training", (backend, mode, row["reference_receipt_sha256"]), link)
    return rows, trainers, claims


def verify_link(kind, scope, link, builds, assistants, fidelity_status=None):
    """Check one new result against GitHub: its run succeeded, its bytes are the recorded ones and it proves this scope."""
    from scripts.release import glimmer_training as training
    if kind == "native":
        native_receipt(link, scope, builds[scope[1]])
    elif kind == "component":
        component_receipt(link, scope, builds[scope[1]], assistants[scope[3]] if scope[3] else None,
                          fidelity_status=fidelity_status)
    elif kind == "older" and len(scope) == 5:
        component_receipt(link, scope, builds[scope[1]], None, app_build.FULL_MODEL_ARCHITECTURE,
                          fidelity_status=fidelity_status)
    elif kind == "older":
        native_receipt(link, scope, builds[scope[1]], app_build.FULL_MODEL_ARCHITECTURE)
    elif kind == "memory":
        memory_receipt(link, scope, builds[scope[1]], assistants[scope[2]] if scope[2] else None)
    elif kind == "step":
        step_receipt(link)
    elif kind == "layer":
        layer_receipt(link, scope, builds[scope[1]])
    elif kind == "attention":
        attention_receipt(link, scope)
    else:
        training.verify_link(link, *scope)


def summary(doc, rows, trainers):
    def name(identity):
        backend, build, mode, draft, adapter = identity
        return " ".join([backend, build, mode, *(["draft"] if draft else []), *(["adapter"] if adapter else [])])
    return {"recorded": [name(identity) for identity in rows],
            "native_fidelity_recorded": [name(identity) for identity, row in rows.items()
                                         if row_fidelity_status(row) == NATIVE_FIDELITY],
            "reference_parity_only": [name(identity) for identity, row in rows.items()
                                      if row_fidelity_status(row) == REFERENCE_PARITY_ONLY],
            "not_recorded": [name(identity) for identity in required_identities(doc) if identity not in rows],
            "training_recorded": list(trainers), "training_not_recorded": [name for name in BACKENDS if name not in trainers]}


def verify_candidate(expected, path):
    """Check the new links of a proposed record once, before it is committed. Links already committed are not checked again."""
    from scripts.ci.model_inference_proofs import repository_identity
    source = repository_identity(expected)
    doc, builds, assistants, _ = inventory(formats.ROOT)
    data = path.read_bytes()
    proposed = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(proposed, dict) and isinstance(proposed.get("qualifications"), list)
            and proposed["qualifications"], "empty Glimmer candidate evidence")
    empty = dict.fromkeys(("qualifications", "training_qualifications", "step_proofs", "older_mac_proofs", "attention_proofs", "layer_proofs"), [])
    require(same(proposed | empty, doc | empty), "candidate changed the sealed Glimmer inventory")
    rows, trainers, claims = validate(proposed, assistants)
    committed_rows, _, committed = validate(doc, assistants)
    def has_fidelity_status(kind, scope):
        return kind == "component" or (kind == "older" and len(scope) == 5)
    new = [claim for aid, claim in claims.items()
           if aid not in committed or not same(claim, committed[aid])
           or (has_fidelity_status(claim[0], claim[1])
               and row_fidelity_status(rows[claim[1]]) != row_fidelity_status(committed_rows[claim[1]]))]
    for claim in new:
        kind, scope, link = claim
        verify_link(kind, scope, link, builds, assistants,
                    row_fidelity_status(rows[scope]) if has_fidelity_status(kind, scope) else None)
    require(repository_identity(expected) == source and path.read_bytes() == data,
            "candidate evidence or source changed during verification")
    return {"source": source, "candidate_sha256": hashlib.sha256(data).hexdigest(),
            "verified_artifacts": [link["artifact_id"] for _, _, link in new],
            "already_recorded_artifacts": len(claims) - len(new), **summary(proposed, rows, trainers)}


def verify_release(expected):
    """Read the committed record only. A combination that is not recorded is reported, and the runtime refuses it.

    The combinations and trainers that the consumer proof of the published tag loads are required.
    """
    from scripts.ci.model_inference_proofs import repository_identity
    source = repository_identity(expected)
    doc, _, assistants, _ = inventory(formats.ROOT)
    rows, trainers, _ = validate(doc, assistants)
    for backend in CONSUMERS:
        consumer_rows(doc, rows, trainers, backend)
    return {"source": source, **summary(doc, rows, trainers)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--candidate-evidence", type=Path,
                        help="Check the new links of a proposed record against GitHub before it is committed.")
    args = parser.parse_args()
    print(json.dumps(verify_candidate(args.expected_sha, args.candidate_evidence)
                     if args.candidate_evidence else verify_release(args.expected_sha)))
