"""Bind published Glimmer combinations to successful, content-verified native measurements."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import io
import json
from contextlib import nullcontext
from pathlib import Path
import re
import tempfile
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci import glimmer_app_build as app_build, glimmer_reference_artifact as actions
from scripts.ci import glimmer_quant_reference_artifact as oracle
from scripts.ci.glimmer_source_closure import source_identity
from scripts.release.glimmer_q8 import unique
from scripts.release.glimmer_release import file_sha, files_by_name, formats, inventory, require

REAL = ".github/workflows/real-weights.yml"
METRICS = {"resident", "optimized"}
DEVICES = {"mlx": "mlx-metal", "candle-cuda": "candle-cuda"}
CAPABILITIES = ["image", "video", "atem", "continuation", "always_on_reasoning"]
ORIGINAL = "native-bf16kv"
ADAPTED_Q8 = ("mlx", "mlx_q8", ORIGINAL, "adapter")
# The step check is loose at long contexts. These tests compare the attention of the same modes with FP64 there.
ATTENTION = {"candle-cuda": "candle-llm/candle_llm/models::llama::tests::glimmer_fp64::glimmer_attention_keeps_fp32_sums_on_cuda",
             # One run takes the kernels of this Mac and those of each older Mac.
             "mlx": "mlx-llm/mlx_llm/provider::glimmer_proof::attention::glimmer_attention_kernels"}


MIXED_KERNELS = "a run with the kernels of an older Mac and a normal one cannot replace each other"


def coordinate(link, *, packed=False):
    """Same immutable coordinates as the two independent numerical proof stages."""
    require(isinstance(link, dict) and isinstance(link.get("receipt_sha256"), str)
            and re.fullmatch("[a-f0-9]{64}", link["receipt_sha256"]), "missing receipt seal")
    ref = dict(link)
    del ref["receipt_sha256"]
    if packed:
        require(isinstance(ref.pop("request", None), dict), "missing exact packed dispatch request")
    actions.validate_request({"selection": actions.PROOFS["candle-cuda"], "glimmer_reference": ref}, "candle-cuda")
    return ref


def check_revision(sha):
    return source_identity(sha, formats.ROOT)


def artifact(link, workflow, prefix, receipt_name, raw=(), *, receipt_only=False):
    source, run, attempt, aid = (link[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    job = actions.api(f"runs/{run}/attempts/{attempt}")
    item = actions.api(f"artifacts/{aid}")
    require((job["id"], job["run_attempt"], job["head_sha"], job["event"], job["path"],
             job["status"], job["conclusion"]) ==
            (run, attempt, source, "workflow_dispatch", workflow, "completed", "success")
            and job["head_repository"]["full_name"].lower() == "sceneworks/inference"
            and item["id"] == aid and item["expired"] is False
            and item["name"] == f"{prefix}-{run}-{attempt}"
            and item["workflow_run"]["id"] == run and item["workflow_run"]["head_sha"] == source
            and item["digest"] == "sha256:" + link["artifact_sha256"],
            "not the exact successful Glimmer artifact")
    data = actions.api(f"artifacts/{aid}/zip", archive=True)
    require(hashlib.sha256(data).hexdigest() == link["artifact_sha256"], "Actions ZIP digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        # Only read named entries, never extract a path supplied by the archive.
        if receipt_only:
            require(archive.namelist() == [receipt_name] and archive.getinfo(receipt_name).file_size <= 65536,
                    "unexpected or oversized status archive member")
        include_receipt = raw is None
        if include_receipt:
            # The model proof verifier below checks all mandatory and optional
            # outputs. Never write an arbitrary archive-supplied path.
            raw = set(archive.namelist()) - {receipt_name}
            allowed = {"summary.md", "00000/result.json"} | {
                f"00000/{phase}.{suffix}" for phase in ("body", "discovery")
                for suffix in ("stdout.log", "stderr.log", "events.jsonl")}
            require(raw <= allowed, "foreign BF16 proof member")
        names = (receipt_name, *raw)
        require(len(set(archive.namelist())) == len(archive.namelist()) and set(names) <= set(archive.namelist())
                and sum(archive.getinfo(n).file_size for n in names) <= actions.MAX_BYTES,
                "missing, repeated or oversized evidence member")
        content = archive.read(receipt_name)
        require(hashlib.sha256(content).hexdigest() == link["receipt_sha256"], "receipt digest mismatch")
        members = {n: archive.read(n) for n in raw}
        if include_receipt:
            members[receipt_name] = content
        return json.loads(content, object_pairs_hook=unique), members


def memory_receipt(link, row, build, draft):
    # SW-7636 owns the raw schema and replay. Do not accept a summary alone.
    from scripts.release import glimmer_memory as memory
    source = link["source_sha"]
    prefix = f'glimmer-memory-{row["backend"]}-{row["build"]}-{source}'
    raw = ["plan.json"] + [f"{endpoint}/{name}.json" for endpoint in METRICS
                          for name in ("request", "scenario", "run", "record", "policy")]
    receipt, members = artifact(link, memory.WORKFLOW, prefix, "glimmer-memory-receipt.json", raw)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name, content in members.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(content)
        require(memory.verify_pair(root) == receipt, "memory anchors differ from raw observations")
    require(receipt["evidence"] == "measured" and receipt["source_sha"] == source
            and receipt["backend"] == row["backend"] and receipt["build"] == row["build"]
            and receipt["base"]["revision"] == build["revision"]
            and (receipt["adapter"] or {}).get("digest") == row["adapter_digest"]
            and (receipt["draft"] or {}).get("revision") == (draft and draft["revision"])
            and receipt["endpoints"].keys() == METRICS
            and all(e["run_id"] == str(link["run_id"]) and e["run_attempt"] == str(link["run_attempt"])
                    for e in receipt["endpoints"].values()), "memory observation belongs to another configuration")


def bf16_receipt(link, backend, build, source, root, architecture=None):
    from scripts.ci import glimmer_bf16_native as controller, model_inference_proofs as native
    if actions.api(f'runs/{link["run_id"]}/attempts/{link["run_attempt"]}')["path"] == REAL:
        # Graded with v2 limits. The replay checks both references and every raw row.
        digest, proof, rows = controller.fetch(coordinate(link), root, source, backend, architecture)
        require(digest == link["receipt_sha256"], "replayed BF16 receipt digest differs")
        receipt = json.loads((proof / "receipt.json").read_bytes(), object_pairs_hook=unique)
        require(receipt["source"] == source, "wrong BF16 proof source")
        return require_bf16(receipt, rows, backend, build)
    require(architecture is None, "only the profile with v2 limits runs the kernels of an older Mac")
    sha, selection = source["revision"], actions.PROOFS[backend]
    receipt, raw = artifact(link, actions.WORKFLOW, f"model-proof-{sha}-{backend}", "receipt.json", None)
    ref = dict(receipt["glimmer_reference"])
    reference_digest = ref.pop("receipt_sha256")
    require(ref.pop("native_sha") == sha and receipt["source"] == source, "wrong BF16 proof source")
    requested = dict(selection=selection, policy=receipt["resource_policy"],
                     runner="nax" if backend == "mlx" else "hosted", glimmer_reference=ref)
    if receipt.get("request_configuration") is not None:
        requested["configuration"] = receipt["request_configuration"]
    request = native.request(json.dumps(requested), backend)
    actions.verify_ancestry(ref["source_sha"], sha)
    reference = root / "reference"
    require(actions.fetch(ref, reference) == reference_digest, "wrong BF16 numerical reference")
    out = root / "native"
    out.mkdir()
    (out / "00000").mkdir()
    for name, content in raw.items():
        (out / name).write_bytes(content)
    rows = native.select(native.load_registry(), selection, backend, request.get("configuration"))
    with controller.reference_environment(reference, reference_digest):
        result = native.verify_artifacts(out, root, request, sha, rows, backend)
    require(result["accepted_model_run"] is True, "missing native BF16 acceptance")
    app_build.verify_case(out, rows[0], receipt)
    require_bf16(receipt, rows, backend, build)


def require_bf16(receipt, rows, backend, build):
    case, = receipt["cases"]
    slot = case["hub_snapshots"]["GLIMMER_BF16_DIR"]
    require(case["actual_devices"] == [DEVICES[backend]]
            and case["source_file_sha256"] == file_sha(formats.ROOT / rows[0]["source"])
            and slot["status"] == "hub_content_verified"
            and all(slot[k] == build[k] for k in ("repository", "revision", "subfolder")),
            "missing native BF16 acceptance")


def native_receipt(link, row, build, source, architecture=None):
    """The generation proof of one build and mode. `architecture` is the older Mac whose kernels it had to use."""
    from scripts.ci import glimmer_older_mac_native as older, glimmer_quant_native as native
    with tempfile.TemporaryDirectory() as temporary, older.registered() if architecture else nullcontext():
        root = Path(temporary)
        if row["build"] == "bf16":
            return bf16_receipt(link, row["backend"], build, source, root, architecture)
        request = link["request"]
        require(all(request[k] == row[k] for k in ("build", "backend", "mode")),
                "wrong native packed proof selection")
        require(app_build.requested(request) == architecture, MIXED_KERNELS)
        plan = native.plan_for_source(request, source)
        require(plan["model"]["repo"] == build["repository"] and plan["model"]["revision"] == build["revision"],
                "wrong packed proof base")
        bf16, quant = root / "bf16", root / "quant"
        actions.fetch(request["bf16_reference"], bf16)
        oracle.fetch(request["quant_reference"], quant, bf16, row["build"], row["mode"], source["revision"])
        limits = native.fetch_limits(plan, root / "limits", quant, bf16)
        digest = native.fetch(coordinate(link, packed=True), root / "native", plan, quant, bf16, limits)
        require(digest == link["receipt_sha256"], "replayed native receipt digest differs")
        if row["backend"] == "mlx":
            app_build.verify_folder(root / "native")
        if native.step_checked(request):
            # The replay above has recomputed these digests from the published matrices.
            receipt = json.loads((root / "native/receipt.json").read_bytes())
            return ({name: receipt["files"]["rows/" + name] for name in native.components.step_check().row_names()},
                    receipt["result"]["whole_model_misses"])


def step_receipt(link, build, source, rows, misses):
    """The accepted step check that stands in for the whole-model limits of one INT4 mode.

    Its own whole-model rows must equal those of the native proof. A step capture may take another
    code path than production, and equal rows show that both paths give the same output.
    An MLX receipt also lists the v1 misses of its rows, which must be those that the proof lists.
    """
    from scripts.ci import glimmer_quant_native as native
    request = link["request"]
    plan, check = native.plan_for_source(request, source), native.mlx_steps.named(request)
    require(plan["model"]["repo"] == build["repository"] and plan["model"]["revision"] == build["revision"],
            f"wrong {check} step check base")
    # The W4A16 check runs in the same MLX controller, so its artifact has the same name.
    name = "glimmer-mlx-w4a8-steps" if request["backend"] == "mlx" else "glimmer-w4a8-components"
    receipt, raw = artifact(link, REAL, f'{name}-{source["revision"]}', "diagnostic.json", ("plan.json",))
    require(raw["plan.json"] == native.canonical(plan), f"the {check} step receipt has another plan")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        bf16 = actions.fetch(request["bf16_reference"], root / "bf16")
        quant = oracle.fetch(request["quant_reference"], root / "quant", root / "bf16", request["build"], request["mode"],
                             source["revision"])
    native.verify_step_receipt(plan, receipt, link["run_id"], link["run_attempt"],
                               dict(quant_reference_receipt_sha256=quant, bf16_reference_receipt_sha256=bf16))
    for name, digest in rows.items():
        require(receipt["comparison"]["rows"][name] == digest,
                f"the {check} step run and the native proof have different whole-model rows, first {name}")
    require(request["backend"] != "mlx" or receipt["whole_model_misses"] == misses,
            f"the {check} step run and the native proof list different whole-model misses")


def attention_receipt(link, backend, source):
    """The accepted run of the FP64 attention test of this backend, from the source of the proofs beside it."""
    from scripts.ci import model_inference_proofs as native
    link = {name: value for name, value in link.items() if name != "backend"}
    receipt, raw = artifact(link, actions.WORKFLOW, f'model-proof-{source["revision"]}-{backend}', "receipt.json", None)
    require(receipt["source"] == source, "wrong FP64 attention source")
    # A request without a card records the policy that it named beside that of the chosen card.
    policy = receipt.get("request_resource_policy", receipt["resource_policy"])
    request = native.request(json.dumps(dict(selection=ATTENTION[backend], policy=policy)), backend)
    rows = native.select(native.load_registry(), request["selection"], backend)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        out = root / "native"
        (out / "00000").mkdir(parents=True)
        for name, content in raw.items():
            (out / name).write_bytes(content)
        result = native.verify_artifacts(out, root, request, source["revision"], rows, backend)
        app_build.verify_case(out, rows[0], receipt)
    require(result["accepted_model_run"] is True, "the FP64 attention run was not accepted")


def combination_replay(kind, link):
    # Only the producer knows the raw matrix and rollback member schema.
    # A summary cannot substitute for the producer's authenticated replay.
    require(kind in ("adapter", "draft"), "unknown native proof")
    try:
        producer = importlib.import_module(f"scripts.ci.glimmer_{kind}_native")
        fetch = producer.fetch_verified_receipt
    except (ModuleNotFoundError, AttributeError) as exc:
        raise ValueError(f"missing Glimmer {kind} native artifact verifier") from exc
    with tempfile.TemporaryDirectory() as temporary:
        out = Path(temporary) / "verified"
        receipt = fetch(coordinate(link), out)
        data = (out / "receipt.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() == link["receipt_sha256"]
                and json.loads(data, object_pairs_hook=unique) == receipt, "native combination seal changed")
        return receipt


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


def layer_receipt(link, row, build, source, adapter):
    """The accepted layer check that decides for this adapter proof (nvfp4_lora_layers_v1.md, section 11, or lora_layers_v1.md).

    `adapter` is the replayed receipt of the ordinary adapter run, which only records its misses. Equal logits
    show that the layer check graded the same output.
    """
    from scripts.ci import glimmer_lora_layers_native, glimmer_nvfp4_lora_native
    component = layer_component((row["backend"], row["build"], row["mode"], None, row["adapter_digest"]))
    native = glimmer_lora_layers_native if component else glimmer_nvfp4_lora_native
    receipt, digest = native.fetch_verified_receipt(coordinate(link, packed=True), link["request"], source)
    require(digest == link["receipt_sha256"], "replayed layer check receipt digest differs")
    if component:
        request, observed = receipt["request"], receipt["runtime"]["fixture"]
        base, factors = (observed["repo"], observed["revision"]), observed["adapter_digest"]
        require(all(request[key] == row[key] for key in ("backend", "build", "mode", "adapter_digest")),
                "the layer check belongs to another build or mode")
        require(all(request[key] == adapter["request"][key] for key in ("bf16_reference", "base_reference", "adapter_reference")),
                "the layer check used other references than the adapter proof")
    else:
        plan = receipt["plan"]
        base, factors = (plan["model"]["repo"], plan["model"]["revision"]), plan["adapter"]
    require(receipt["accepted"] is True and base == (build["repository"], build["revision"]) and factors == row["adapter_digest"],
            "the layer check refused native code, or it belongs to another base or adapter")
    # The replay above has checked that the capture names exactly the outputs of the locked cases.
    captured = receipt["report"]["files"]["fixture"] if component else receipt["captured_files"]["fixture"]
    for case in sorted(name.removesuffix(".logits") for name in captured if name.endswith(".logits")):
        require(captured[f"{case}.logits"] == adapter["files"].get(f"rows/target.{case}.logits.native.f32le"),
                f"the layer check and the adapter proof have different logits, first {case}")


def combination_receipt(kind, link, row, build, draft, architecture=None, step=None):
    # Explicit interface for the adapter and drafter qualification producers.
    # Successful memory observations never grant either capability.
    # `step` is the link of the step receipt that stands in for the whole-model limits.
    from scripts.ci import glimmer_quant_native as native
    backend = row["backend"]
    components = {name for name, selected in (("adapter", row["adapter_digest"]), ("draft", draft)) if selected}
    require(kind in components, "unrequested native Glimmer component")
    receipt = combination_replay(kind, link)
    require(app_build.requested(receipt["request"]) == architecture, MIXED_KERNELS)
    schemas = {f"glimmer-{name}-receipt-v1" for name in components}
    # Such a run records its misses against the whole-model limits. Only its layer or step check can accept the component.
    from scripts.ci import glimmer_lora_layers_native as lora_layers
    from scripts.ci.glimmer_lora_layers import COMPONENTS
    from scripts.ci.glimmer_native import WHOLE_MODEL
    identity = (backend, row["build"], row["mode"], draft, row["adapter_digest"])
    replaced, component = layer_checked(identity), layer_component(identity)
    # The check on BF16 and INT4 covers the decoder. Its runs hold the vision tower as their own guard needs.
    require(not replaced or all(receipt["request"].get(key) == "resident" for key in
                                ("layer_residency", *(() if component else ("offload_policy",)))),
            "whole-model limits are replaced only for a resident adapter proof")
    # v3 grades each part that has valid limits: the draft model always, the adapter only where its campaign was valid.
    graded = {name for name, valid in (("draft", draft is not None), ("adapter", component and COMPONENTS[identity[:3]].v3)) if valid}
    require(not replaced or set(((receipt["request"].get("pass_rules") or {}).get("limits") or {})) == graded,
            "an adapter proof beside a layer check needs its v3 draft limits, and v3 adapter limits exactly where valid ones exist")
    # The receipt names what the Q8 drift limits applied to. Only MLX Q8 with an adapter may record its native drift.
    from scripts.ci import glimmer_adapted_q8 as adapted_q8
    moved = adapted_q8.LIMITED if row["adapter_digest"] and (backend, row["build"]) == ("mlx", "mlx_q8") else None
    require(oracle.equivalent(receipt.get("q8_drift_limit"), moved), "wrong Q8 drift limit for this build and adapter")
    recorded = lora_layers.whole_model(row) if component else WHOLE_MODEL if replaced else native.whole_model(row) if step is not None else None
    require(receipt["schema"] in schemas and receipt["accepted"] is (recorded is None)
            and receipt.get("whole_model_limits") == recorded
            and all(receipt[k] == link[k] for k in ("source_sha", "run_id", "run_attempt"))
            and all(receipt[k] == row[k] for k in ("build", "backend", "mode", "adapter_digest"))
            and receipt["base_revision"] == build["revision"]
            and receipt["base_config_sha256"] == files_by_name(build["files"])["config.json"]["sha256"]
            and receipt["draft_revision"] == (draft and draft["revision"])
            and receipt["device"] == DEVICES[backend] and receipt["target_parity"] is (recorded is None)
            and receipt["cache_isolation"] is True and receipt["body_completed"] is True,
            f"missing native Glimmer {kind} acceptance")
    # Either producer can seal a paired run. Each replay must prove every active component.
    if "adapter" in components:
        qad = row["build"] in ("int4", "nvfp4")
        require(receipt.get("exact_base_reference") is True and receipt.get("peft_parity") is True
                and receipt.get("bf16_transfer") == ("refused" if qad else "qualified")
                and (qad or receipt.get("transfer_parity") is True),
                "missing separate exact-base and BF16 transfer decision")
    if "draft" in components:
        require(receipt.get("draft_parity") is True and receipt.get("rollback") is True, "missing draft parity")
    if step is not None:
        request, check = receipt["request"], native.mlx_steps.named(row)
        require((request["base_reference"], request["bf16_reference"])
                == (step["request"]["quant_reference"], step["request"]["bf16_reference"]),
                f"the {check} step receipt used other references than the drafting proof")
        require(request["layer_residency"] == request["offload_policy"] == "resident",
                f"the {check} step check covers resident layers and vision only, so its drafting proof must be resident")
    return receipt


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


def _select_rows(doc, assistants, *, candidate):
    """A pre-insertion candidate may omit memory. Every present link must be verified."""
    result = {}
    required = set(required_identities(doc))
    for row in doc["qualifications"]:
        require(set(row) == {"backend", "build", "mode", "draft", "adapter_digest", "capabilities", "proofs"},
                "invalid Glimmer release combination")
        backend, key = row["backend"], row["build"]
        identity = (backend, key, row["mode"], row["draft"], row["adapter_digest"])
        require(identity in required, "unsupported Glimmer release combination")
        draft = assistants[row["draft"]] if row["draft"] else None
        optional = (["adapter"] if row["adapter_digest"] else []) + (["draft"] if draft else [])
        links = {"native", *optional}
        if not candidate or "memory" in row["proofs"]:
            links.add("memory")
        require(row["capabilities"] == CAPABILITIES + optional and row["proofs"].keys() == links,
                "missing qualification or unsupported capability")
        require(identity not in result, "duplicate Glimmer qualification")
        for kind, link in row["proofs"].items():
            coordinate(link, packed=kind == "native" and key != "bf16")
        result[identity] = row
    return result, required


def _select_steps(doc, rows, older):
    """One step receipt beside each generation proof of a step-checked mode, from the same source and references.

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
    used = [link["artifact_id"] for row in rows.values() for link in row["proofs"].values()]
    for scope, proof in proofs:
        check = native.mlx_steps.named(proof["request"])
        require(scope in steps, f"missing {check} step receipt for {scope[2]}" + (" with the kernels of an older Mac" if scope[3] else ""))
        link = steps[scope]
        require(link["source_sha"] == proof["source_sha"], f"the {check} step receipt has another source than the native proof")
        require(all(link["request"].get(key) == proof["request"].get(key) for key in ("quant_reference", "bf16_reference")),
                f"the {check} step receipt used other references than the native proof")
        require(all(proof["request"].get(key) == "resident" for key in ("layer_residency", "offload_policy")),
                f"the {check} step check covers resident layers and vision only, so its native proof must be resident")
    for identity, row in rows.items():
        require(not drafting_step_checked(identity) or steps[(*identity[:3], None)]["source_sha"] == row["proofs"]["draft"]["source_sha"],
                f"the {native.mlx_steps.named(row)} step receipt has another source than the drafting proof")
    used += [link["artifact_id"] for link in older.values()]
    ids = [link["artifact_id"] for link in steps.values()]
    require(len(set(ids)) == len(ids) and not set(ids) & set(used), "Glimmer artifact reused outside its verified scope")
    return steps


def _select_attention(doc, rows, steps, layers):
    """One run of the FP64 attention test for each backend and source of the step receipts and the LoRA layer checks.

    The attention bounds of both are too wide at long contexts to refuse BF16 partial sums or softmax weights.
    """
    from scripts.ci import glimmer_quant_native as native
    links = doc.get("attention_proofs", [])
    require(isinstance(links, list), "wrong FP64 attention inventory")
    attention = {}
    for link in links:
        require(isinstance(link, dict) and link.get("backend") in ATTENTION, "unknown FP64 attention backend")
        coordinate({name: value for name, value in link.items() if name != "backend"})
        scope = (link["backend"], link["source_sha"])
        require(scope not in attention, "duplicate FP64 attention receipt")
        attention[scope] = link
    checks = [(scope[0], link["source_sha"], native.mlx_steps.named(link["request"])) for scope, link in steps.items()]
    checks += [(identity[0], link["source_sha"], "the LoRA layer check") for identity, link in layers.items()]
    needed = {(backend, source) for backend, source, _ in checks}
    for backend, source in sorted(needed - attention.keys()):
        names = sorted({name for *scope, name in checks if tuple(scope) == (backend, source)}, reverse=True)
        raise ValueError(f"missing FP64 attention receipt for {' and '.join(names)} on {backend} at {source}")
    require(attention.keys() == needed, "an FP64 attention receipt has another source than the step receipts and layer checks")
    ids = [link["artifact_id"] for link in attention.values()]
    used = [link["artifact_id"] for row in rows.values() for link in row["proofs"].values()]
    used += [link["artifact_id"] for name in ("step_proofs", "older_mac_proofs") for link in doc.get(name, [])]
    require(len(set(ids)) == len(ids) and not set(ids) & set(used), "Glimmer artifact reused outside its verified scope")
    return attention


def _select_layers(doc, rows):
    """The layer check beside every adapter proof that needs one, from the same source.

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
        require(scope not in checks, "duplicate layer check receipt")
        checks[scope] = link
    proofs = [(identity, row["proofs"][kind]) for identity, row in rows.items() if layer_checked(identity)
              for kind in ("adapter", "draft") if kind in row["proofs"]]
    require(checks.keys() <= {identity[:3] for identity, _ in proofs}, "a layer check receipt belongs to a mode without native evidence")
    layers = {}
    for identity, proof in proofs:
        require(identity[:3] in checks, "missing layer check receipt for LoRA on " + identity[2])
        layers[identity] = checks[identity[:3]]
        require(layers[identity]["source_sha"] == proof["source_sha"], "the layer check receipt has another source than the adapter proof")
    used = [link["artifact_id"] for row in rows.values() for link in row["proofs"].values()]
    used += [link["artifact_id"] for name in ("step_proofs", "attention_proofs", "older_mac_proofs") for link in doc.get(name, [])]
    ids = [link["artifact_id"] for link in links]
    require(len(set(ids)) == len(ids) and not set(ids) & set(used), "Glimmer artifact reused outside its verified scope")
    return layers


def _select_older(doc, rows):
    """One more generation proof beside that of each MLX build and mode, with the kernels of an older Mac.
    The link marked `"proof": "adapter"` is that of the Q8 build with its adapter alone.

    It runs on an M5 that takes the kernels of an M4 Max. No receipt here comes from an older Mac.
    """
    from scripts.ci import glimmer_variants_artifact as variants
    links = doc.get("older_mac_proofs", [])
    require(isinstance(links, list), "wrong older Mac inventory")
    older = {}
    for link in links:
        if isinstance(link, dict) and "proof" in link:
            require(link["proof"] == "adapter", "unknown older Mac proof")
            coordinate({key: value for key, value in link.items() if key != "proof"})
            require(ADAPTED_Q8 not in older, "duplicate older Mac receipt")
            older[ADAPTED_Q8] = link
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
    proofs |= {ADAPTED_Q8: row["proofs"]["adapter"] for identity, row in rows.items()
               if identity[:3] == ADAPTED_Q8[:3] and identity[3] is None and identity[4] is not None}
    require(older.keys() <= proofs.keys(), "an older Mac receipt belongs to a mode without native evidence")
    used = [link["artifact_id"] for row in rows.values() for link in row["proofs"].values()]
    for scope, proof in proofs.items():
        require(scope in older, "missing older Mac receipt for " + " ".join(scope[1:]))
        link = older[scope]
        require(link["source_sha"] == proof["source_sha"], "the older Mac receipt has another source than the native proof")
        require(all(link.get("request", {}).get(key) == proof.get("request", {}).get(key)
                    for key in ("quant_reference", "bf16_reference", variants.FIELD)),
                "the older Mac receipt used other references or limits than the native proof")
    ids = [link["artifact_id"] for link in older.values()]
    require(len(set(ids)) == len(ids) and not set(ids) & set(used), "Glimmer artifact reused outside its verified scope")
    return older


def _replay(result, builds, assistants, steps, older, attention, layers):
    from scripts.ci import glimmer_quant_native as native
    sources = {sha: check_revision(sha) for sha in sorted({link["source_sha"] for row in result.values()
                                                         for link in row["proofs"].values()})}
    for (backend, sha), link in attention.items():
        attention_receipt(link, backend, sources[sha])
    verified = set()
    artifacts = {}
    for identity, row in result.items():
        backend, key, mode, tier, adapter = identity
        draft = assistants[tier] if tier else None
        for kind, link in row["proofs"].items():
            # Many modes share one measured weight pair and a single native
            # base comparison serves all adapter/draft variants of that mode.
            scope = ((backend, key, mode) if kind == "native" else
                     (backend, key, tier, adapter) if kind == "memory" else identity)
            # Match runtime admission. A paired run can prove both components on
            # its exact row. No artifact may change coordinates or scope.
            binding = (scope, json.dumps(link, sort_keys=True, allow_nan=False))
            require(artifacts.setdefault(link["artifact_id"], binding) == binding,
                    "Glimmer artifact reused outside its verified scope")
            proof = (kind, binding)
            if proof in verified:
                continue
            if kind == "native":
                graded = native_receipt(link, row, builds[key], sources[link["source_sha"]])
                if (*scope, None) in steps:
                    step_receipt(steps[(*scope, None)], builds[key], sources[link["source_sha"]], *graded)
                if scope in older:
                    graded = native_receipt(older[scope], row, builds[key], sources[link["source_sha"]], app_build.FULL_MODEL_ARCHITECTURE)
                    forced = steps.get((*scope, app_build.FULL_MODEL_ARCHITECTURE))
                    if forced is not None:
                        step_receipt(forced, builds[key], sources[link["source_sha"]], *graded)
            elif kind == "memory":
                memory_receipt(link, row, builds[key], draft)
            else:
                step = steps[(*identity[:3], None)] if drafting_step_checked(identity) else None
                receipt = combination_receipt(kind, link, row, builds[key], draft, step=step)
                if step is not None:
                    # The replay above has recomputed these digests from the published matrices.
                    names = native.components.step_check().row_names()
                    step_receipt(step, builds[key], sources[link["source_sha"]],
                                 {name: receipt["files"]["rows/target." + name] for name in names},
                                 receipt["result"]["target"]["whole_model_misses"])
                if identity in layers:
                    layer_receipt(layers[identity], row, builds[key], sources[link["source_sha"]], receipt)
                if kind == "adapter" and draft is None and identity[:3] == ADAPTED_Q8[:3]:
                    link = {name: value for name, value in older[ADAPTED_Q8].items() if name != "proof"}
                    forced = combination_receipt(kind, link, row, builds[key], None, app_build.FULL_MODEL_ARCHITECTURE)
                    # They may differ only in the kernels and in where the weights were held.
                    same = [{name: value for name, value in entry["request"].items()
                             if name not in ("policy", "layer_residency", "offload_policy")} for entry in (receipt, forced)]
                    require(same[0] == same[1], "the older Mac receipt used other references or limits than the adapter proof")
            verified.add(proof)


def validate(doc, builds, assistants, *, online):
    """The release path always requires memory and grants no offline qualification."""
    from scripts.release import glimmer_training as training
    result, required = _select_rows(doc, assistants, candidate=False)
    older = _select_older(doc, result)
    steps = _select_steps(doc, result, older)
    layers = _select_layers(doc, result)
    attention = _select_attention(doc, result, steps, layers)
    if not online:
        training.select(doc, result, complete=False)
        return dict.fromkeys(result)
    require(result.keys() == required, f"unqualified Glimmer release, missing {len(required - result.keys())} combinations")
    trainers = training.select(doc, result, complete=True)
    _replay(result, builds, assistants, steps, older, attention, layers)
    training.replay(trainers, result, assistants)
    return result


def verify_candidate(expected, path):
    """Replay a proposed companion file before changing the clean release checkout."""
    from scripts.ci.model_inference_proofs import repository_identity
    source = repository_identity(expected)
    doc, builds, assistants, _ = inventory(formats.ROOT)
    data = path.read_bytes()
    proposed = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(proposed, dict) and isinstance(proposed.get("qualifications"), list)
            and proposed["qualifications"], "empty Glimmer candidate evidence")
    # Compare JSON types as well as values (true must never stand in for 1).
    def inventory_bytes(value):
        return json.dumps(value | {"qualifications": [], "training_qualifications": [], "step_proofs": [], "older_mac_proofs": [],
                                   "attention_proofs": [], "layer_proofs": []}, sort_keys=True, allow_nan=False)
    require(inventory_bytes(proposed) == inventory_bytes(doc), "candidate changed the sealed Glimmer inventory")
    from scripts.release import glimmer_training as training
    rows, _ = _select_rows(proposed, assistants, candidate=True)
    older = _select_older(proposed, rows)
    steps = _select_steps(proposed, rows, older)
    layers = _select_layers(proposed, rows)
    attention = _select_attention(proposed, rows, steps, layers)
    trainers = training.select(proposed, rows, complete=False)
    _replay(rows, builds, assistants, steps, older, attention, layers)
    training.replay(trainers, rows, assistants)
    require(repository_identity(expected) == source and path.read_bytes() == data,
            "candidate evidence or source changed during proof replay")
    return {"source": source, "candidate_sha256": hashlib.sha256(data).hexdigest(),
            "verified_rows": list(rows.values()),
            **({"verified_steps": list(steps.values())} if steps else {}),
            **({"verified_attention": list(attention.values())} if attention else {}),
            **({"verified_layers": list(layers.values())} if layers else {}),
            **({"verified_older_mac": list(older.values())} if older else {}),
            **({"verified_training": list(trainers.values())} if trainers else {})}


def verify_release(expected):
    from scripts.ci.model_inference_proofs import repository_identity
    source = repository_identity(expected)
    doc, builds, assistants, _ = inventory(formats.ROOT)
    rows = validate(doc, builds, assistants, online=True)
    require(repository_identity(expected) == source, "release source changed during proof replay")
    return {"source": source, "verified_combinations": len(rows),
            "verified_training_backends": sorted(DEVICES)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--candidate-evidence", type=Path,
                        help="Replay proposed rows before insertion. This does not authorize a release.")
    args = parser.parse_args()
    print(json.dumps(verify_candidate(args.expected_sha, args.candidate_evidence)
                     if args.candidate_evidence else verify_release(args.expected_sha)))
