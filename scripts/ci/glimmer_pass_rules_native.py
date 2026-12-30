"""Grade native Glimmer training, draft and adapter results with the locked v3 pass rules (SW-7687).

A native request opts in with `pass_rules`. Without that field nothing here runs and the current limits decide.

- `limits: null` records a run for a committed list. The job ends unaccepted without grading, and
  glimmer_pass_rules_grade.py grades the retained rows after the list is committed (section 10.1).
- `limits: {component: coordinate}` lets sealed, valid v3 limits decide, with the old verdict beside them.
- `input: second` always records. Its limits must already be sealed when the run starts (section 10.2).

An earlier refusal of the same build stands: see glimmer_pass_rules_outcomes.py. When the campaign of one component
failed its validation, that component is not graded and the run is never accepted. The other one still gets its verdict.
In the modes of DRAFT_ONLY the v3 limits cover the draft model alone, and glimmer_native.py judges the adapter as without one.

Section numbers refer to crates/llm/testdata/glimmer/pass_rules_v3.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_adapter_reference_formats as adapter_fmt
from scripts.ci import glimmer_draft_reference_artifact as draft, glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_native_misses as misses, glimmer_pass_rules as rules, glimmer_pass_rules_artifact as sealed
from scripts.ci import glimmer_pass_rules_outcomes as outcomes
from scripts.ci import glimmer_pass_rules_reference as controller, glimmer_pass_rules_units as units
from scripts.ci import glimmer_quant_reference_artifact as quant, glimmer_second_inputs as inputs
from scripts.ci import glimmer_training_artifact as training, glimmer_training_fp32 as fp32, glimmer_variants_artifact as variants
from scripts.media_campaign_supervisor import canonical

FIELD = "pass_rules"
SOURCES = tuple(f"scripts/ci/{name}.py" for name in (*sealed.MODULES, "glimmer_pass_rules_native", "glimmer_pass_rules_outcomes",
                                                     "glimmer_pass_rules_build",
                                                     "glimmer_native_misses",
                                                     "glimmer_training_fp32", "glimmer_variants_artifact"))
TRAINING = "glimmer-native-training"
TRAINING_CHECKS = 7
ONLY_NEW = "accepted under v3, refused under the old rule"
CONFIRMED = "refused, then confirmed"
NOT_GRADED = "not graded: the campaign failed its validation, so the old rule stays in force"
# Raw files of one training result: the BF16 child, then the FP32 child of the same binary.
RECORD = "pass-rules.json"
ROPE = "rope.f32le"
HALF_FILES = ("receipt.json", "native.f32le", RECORD, ROPE)
TRAINING_FILES = {*HALF_FILES, *("fp32." + name for name in HALF_FILES), "fp32.json"}
RECORD_SCHEMA = "glimmer-training-math-record-v1"
MAX_ROPE = 4 * 1024**2
# The fewest records of one numerical proof: two objectives, 52 layers, eight LoRA targets.
# Norms: embedding and final, then query, key and four block norms in each layer. Recomputation adds more.
LAYERS = fp32.LAYERS
SITES = {"rope.cos": 2, "rope.sin": 2, "norm": 2 * (2 + 6 * LAYERS), "attention.scores": 2 * LAYERS,
         "attention.probabilities": 2 * LAYERS, "lora.product": 2 * 8, "lora.residual": 2 * 8}


class Recorded(ValueError):
    """The run is complete, and its rows wait for the committed list. This is not a verdict."""

    def __init__(self):
        super().__init__("recorded for the committed list and not graded (section 10.1 of pass_rules_v3.md)")
        self.limit_misses = []
        self.recorded_only = True


# --- The request ---------------------------------------------------------------------------------------------------


# Rule B of lora_q8_draft_rules_v1.md: with an adapter and a draft model in these modes, v3 grades the draft part only.
# The adapter campaigns of these builds failed their own validation.
DRAFT_ONLY = {("candle-cuda", "int4", "w4a8-q4kv"), ("mlx", "int4", "w4a8-q4kv"), ("candle-cuda", "nvfp4", "mixed-bf16kv")}


def components(request):
    """The results of one native request that v3 covers. Whole-model rows keep their own limits."""
    if request["selection"] == TRAINING:
        return ("training",)
    if (tuple(request[key] for key in ("backend", "build", "mode")) in DRAFT_ONLY and request["draft_tier"] is not None
            and request["adapter_origin"] is not None):
        return ("draft",)
    return tuple(name for name, field in (("draft", "draft_tier"), ("adapter", "adapter_origin")) if request[field] is not None)


def requested(request, route=None):
    """The checked `pass_rules` field, or None while the current limits stay in force."""
    if FIELD not in request:
        return None
    if route is not None:
        raise ValueError("diagnostic selections do not take v3 pass rules")
    value = request[FIELD]
    if not isinstance(value, dict) or set(value) != {"input", "limits"} or value["input"] not in rules.INPUTS:
        raise ValueError("v3 pass rules need exactly an input and its limits")
    names = components(request)
    if value["limits"] is None:
        if value["input"] == "second":
            raise ValueError("a second-input run needs its limits sealed before it starts")
    elif not isinstance(value["limits"], dict) or set(value["limits"]) != set(names):
        raise ValueError(f"these v3 pass rules need limits for exactly {', '.join(names)}")
    else:
        for coordinate in value["limits"].values():
            variants.validate_coordinate(coordinate)
    if request["selection"] == TRAINING:
        if request["mode"] != "numerical" or request["policy"] not in fp32.POLICIES[request["backend"]]:
            raise ValueError("v3 training runs the numerical case on a policy that also admits the FP32 half")
        if variants.FIELD in request:
            raise ValueError("v3 training takes the old limits from its campaign, not from the request")
        if value["input"] == "second":
            inputs.permission()
    return value


def requested_limits(request):
    """The v3 limits this request names, or None. Read without checking the rest of the field."""
    return (request.get(FIELD) or {}).get("limits")


def mode(request):
    """None, `record` or `grade`."""
    value = requested(request)
    if value is None:
        return None
    return "record" if value["limits"] is None or value["input"] == "second" else "grade"


def campaign(component, request, which=None):
    """The campaign request fields and the head whose limits grade this component."""
    which = which or request[FIELD]["input"]
    if component == "training":
        return dict(kind="training", build="bf16", mode="native-bf16kv", input=which), "training"
    if component == "draft":
        body, head = controller.draft_head(request["build"], request["mode"])
        return dict(kind="draft", build=body, mode="all", input=which), head
    return dict(kind="adapter", build=request["build"], mode=request["mode"], input=which), "adapter"


def groups(request):
    """{component: its build and backend}. One refused run refuses the whole group."""
    result = {}
    for name in components(request):
        fields, head = campaign(name, request, "first")
        result[name] = f"{request['backend']} {sealed.label(fields, head)}"
    return result


def plan_sources(request, native_sha):
    value = requested(request)
    if value is None:
        return ()
    for coordinate in (value["limits"] or {}).values():
        sealed.verify_ancestry(coordinate["source_sha"], native_sha)
    return SOURCES


def bind(component, request, coordinate, root, native_sha, which=None):
    """Transfer and verify one set of limits. An invalid campaign is refused, so the old rule stays in force."""
    expected, head = campaign(component, request, which)
    bound = sealed.fetch(coordinate, root, native_sha, expected, head)
    return dict(bound, head=head, frozen=bound["heads"][head])


def fetch_limits(request, root, native_sha):
    value = requested(request)
    if value is None or value["limits"] is None:
        return None
    root.mkdir()
    bound = {name: bind_or_name(name, request, coordinate, root / name, native_sha) for name, coordinate in value["limits"].items()}
    if value["input"] == "second":
        # A confirmation exists because of a refusal. It needs every rule valid (section 10.2).
        for item in bound.values():
            require_valid(item)
        return bound
    if all(invalid(item) for item in bound.values()):
        raise sealed.InvalidRule("; ".join(item["invalid"] for item in bound.values()))
    labels = groups(request)
    closed = outcomes.require_open([labels[name] for name, item in bound.items() if not invalid(item)], native_sha)
    return {name: item if invalid(item) else dict(item, confirmed=closed[labels[name]]) for name, item in bound.items()}


def bind_or_name(component, request, coordinate, root, native_sha, which=None):
    """The verified limits, or why the campaign's own validation leaves the old rule in force for this component."""
    try:
        return bind(component, request, coordinate, root, native_sha, which)
    except sealed.InvalidRule as error:
        return dict(invalid=str(error), coordinate=coordinate)


def invalid(bound):
    return "invalid" in bound


def require_valid(bound):
    if invalid(bound):
        raise sealed.InvalidRule(bound["invalid"])


def require_bound(request, bound):
    value = requested(request)
    named = None if value is None else value["limits"]
    if ((bound is None) != (named is None)
            or bound is not None and {name: item["coordinate"] for name, item in bound.items()} != named):
        raise ValueError("the native proof needs exactly the v3 limits its request names")


def files(bound, role):
    """Look up one raw campaign file of the head in use."""
    return sealed.locate(bound["root"] / "raw", bound["request"]["kind"], role, bound["head"])


def check_coverage(component, bound, reference):
    """The campaign's V0 has the bytes of the sealed reference that the native request names (section 5.3)."""
    if invalid(bound) or bound["request"]["input"] != "first":
        return
    lookup = files(bound, "v0")
    for name in sealed.output_files(component):
        other = reference / ("bf16.f32le" if component == "training" else name)
        # A sealed draft reference has no native selector files of its own.
        if component == "draft" and not other.exists() and ".actual_selector_" in name:
            continue
        if quant.file_digest(lookup(name)) != quant.file_digest(other):
            raise ValueError(f"the v3 limits were not made from the reference this proof names: {name}")


# --- One result ----------------------------------------------------------------------------------------------------


def attempted(call, *args):
    """None, or the reason a check refuses. A missing or unreadable file refuses too."""
    return sealed.attempt(call, *args)


def measure(bound, lookup, native):
    """The errors of one native output against S, or the reason that no limit can excuse."""
    kind = bound["request"]["kind"]
    shadow = units.Shadow(kind, files(bound, "s"))
    try:
        return shadow.measure(native), []
    except rules.Refused as error:
        return None, [str(error)]


def finish(component, bound, comparison, others, old, **details):
    """One published result. old: None, or dict(refused, reason, units) of the rule in force before v3."""
    refused = comparison["refused"] or any(others.values())
    status = "refused" if refused else ONLY_NEW if old is not None and old["refused"] else "accepted"
    if not refused and bound.get("confirmed"):
        status = CONFIRMED  # Never a plain pass (section 10.2).
    # A round trip keeps the job, its replay and the list grader on the same values.
    return json.loads(json.dumps(dict(
        kind=component, input=bound["request"]["input"], head=bound["head"], limits_receipt_sha256=bound["receipt_sha256"],
        limits_coordinate=bound["coordinate"], refused=refused, status=status, comparison=comparison, others=others, old_rule=old,
        **details), allow_nan=False))


def not_graded(component, bound, old):
    """The old verdict alone. refused is None, because v3 says nothing about this component."""
    return json.loads(json.dumps(dict(kind=component, refused=None, status=NOT_GRADED, campaign_invalid=bound["invalid"],
                                      limits_coordinate=bound["coordinate"], old_rule=old), allow_nan=False))


def check_candidates(native, lookup, case):
    """The two ID checks of section 5.2. compare_candidates would apply the old logit limits first."""
    shapes = draft_fmt.matrix_shapes(case)
    ids, logits = (draft.matrix_file(case, key) for key in ("candidate_ids", "raw_logits"))
    width, ambiguous = shapes["raw_logits"][1], 0
    expected, observed = (draft.candidate_rows(path, shapes["candidate_ids"]) for path in (lookup(ids), native(ids)))
    with lookup(logits).open("rb") as reference, native(logits).open("rb") as result:
        for index, (sealed_ids, native_ids) in enumerate(zip(expected, observed, strict=True)):
            a, b = quant.row(reference, width), quant.row(result, width)
            chosen = set(native_ids)
            cutoff = min(b[i] for i in chosen)
            if len(chosen) != draft_fmt.TOPK or any(value > cutoff for i, value in enumerate(b) if i not in chosen):
                raise ValueError(f"{case['name']} row {index}: the native IDs are not the top {draft_fmt.TOPK} native logits")
            added = chosen - set(sealed_ids)
            if added:
                error = max(abs(x - y) for x, y in zip(a, b, strict=True))
                if min(a[i] for i in added) < min(a[i] for i in sealed_ids) - 2 * error:
                    raise ValueError(f"{case['name']} row {index}: a native ID lies beyond twice the largest logit error "
                                     "from the reference cutoff")
                ambiguous += 1
    return ambiguous


def old_draft(output, reference, books):
    reasons = [attempted(draft.compare_native_case, reference, output, case["name"], books) for case in draft_fmt.CASES]
    reason = next(filter(None, reasons), None)
    return dict(refused=reason is not None, reason=reason, units=old_units(lambda: misses.draft_rows(reference, output), reason))


def grade_draft(bound, output, reference, books):
    """Section 5.2. books: open selector codebooks of the original draft, bound to the sealed reference."""
    if invalid(bound):
        return not_graded("draft", bound, old_draft(output, reference, books))
    which, lookup = bound["request"]["input"], files(bound, "v0")
    native = lambda name: output / name
    errors, reasons = measure(bound, lookup, native)
    comparison = rules.grade("draft", bound["frozen"], errors, reasons)
    cases = inputs.draft_cases(which)
    others = {
        "candidate check": attempted(lambda: [check_candidates(native, lookup, case) for case in cases]),
        # The last case reads its rows even after a refusal, so the archived codebook packet stays complete.
        "selector check": next(filter(None, [attempted(draft.compare_actual_selector, reference, output, case, books) for case in cases]), None)}
    return finish("draft", bound, comparison, others, old_draft(output, reference, books) if which == "first" else None)


def old_adapter(output, reference, witnesses):
    reason = witnesses or attempted(lambda: [
        draft.compare_native_matrix(reference / name, output / name, shape, "selector_hidden" if plane == "residual" else "layer0_residual")
        for target, planes in adapter_fmt.witness_shapes().items() for plane, shape in planes.items()
        for name in (adapter.witness_file(target, plane),)])
    return dict(refused=reason is not None, reason=reason, units=old_units(lambda: witness_rows(reference, output), reason))


def grade_adapter(bound, output, reference, factors):
    """Section 6.2. verify_witnesses alone decides the residual and adapted planes."""
    if invalid(bound):
        witnesses = attempted(adapter.verify_witnesses, output, factors, adapter_fmt.DATA / "peft" / factors["origin"])
        return not_graded("adapter", bound, old_adapter(output, reference, witnesses))
    native = lambda name: output / name
    errors, reasons = measure(bound, files(bound, "v0"), native)
    comparison = rules.grade("adapter", bound["frozen"], errors, reasons)
    fixture = adapter_fmt.DATA / "peft" / factors["origin"]
    witnesses = attempted(adapter.verify_witnesses, output, factors, fixture)
    shadow, ungraded = files(bound, "s"), {}
    for target, planes in adapter_fmt.witness_shapes().items():
        for plane in ("residual", "adapted"):
            name = adapter.witness_file(target, plane)
            ungraded[f"{target}.{plane}"] = attempted_distances(native(name), shadow(name))
    old = old_adapter(output, reference, witnesses) if bound["request"]["input"] == "first" else None
    return finish("adapter", bound, comparison, {"verify_witnesses": witnesses}, old, ungraded_planes=ungraded)


def attempted_distances(native, shadow):
    if native.stat().st_size != shadow.stat().st_size:
        return "wrong extent"
    return sealed.attempt_distances(units.plain(native.read_bytes()), units.plain(shadow.read_bytes()))


def witness_rows(reference, output):
    return [entry for target, planes in adapter_fmt.witness_shapes().items() for plane, shape in planes.items()
            for name in (adapter.witness_file(target, plane),)
            for entry in misses.fixed(target, "witness." + plane, reference / name, output / name, shape,
                                      "selector_hidden" if plane == "residual" else "layer0_residual")]


def old_units(collect, reason):
    """The units behind an old refusal (section 10.1, step 4)."""
    if reason is None:
        return []
    try:
        return collect()
    except (ValueError, OSError) as error:
        return f"unavailable: {type(error).__name__}"


# --- Training: two halves of one binary ----------------------------------------------------------------------------


def check_record(folder, prefix, activations):
    """The dtype record and RoPE tables of section 4.2. Returns {check: reason or None}."""
    def records():
        path, rope = folder / (prefix + RECORD), folder / (prefix + ROPE)
        if not path.is_file() or not rope.is_file():
            raise ValueError("missing record")
        value = quant.read_json(path)
        if (set(value) != {"schema", "activations", "rope_sha256", "records"} or value["schema"] != RECORD_SCHEMA
                or value["activations"] != activations or not 0 < rope.stat().st_size <= MAX_ROPE
                or value["rope_sha256"] != quant.file_digest(rope)):
            raise ValueError("the record belongs to another run or table")
        counts = dict.fromkeys(SITES, 0)
        for entry in value["records"]:
            if (set(entry) != {"site", "kernel", "dtype", "count"} or entry["site"] not in counts
                    or entry["kernel"] is not None and not isinstance(entry["kernel"], str)
                    or type(entry["count"]) is not int or entry["count"] < 1):
                raise ValueError("unknown record")
            if entry["dtype"] != "f32":
                raise ValueError(f"{entry['site']} ran in {entry['dtype']}, not FP32")
            counts[entry["site"]] += entry["count"]
        short = [site for site, least in SITES.items() if counts[site] < least]
        if short:
            raise ValueError(f"missing records: {', '.join(short)}")
    return attempted(records)


def check_grpo_kl_loss(data, job):
    """Reject loss-only omission, doubling, or reversal of KL even below the 32-ulp scalar floor."""
    kl_beta = float(job["grpo"]["kl_beta"])
    if not math.isfinite(kl_beta) or kl_beta < 0.0:
        raise ValueError("invalid kl_beta in training job")
    surrogate = [float(x) for x in data["grpo.surrogate"]]
    kl = [float(x) for x in data["grpo.kl"]]
    loss_arr = data["grpo.loss"]
    if not surrogate or len(surrogate) != len(kl) or len(loss_arr) != 1:
        raise ValueError("invalid GRPO scalar tensor layout")
    actual_loss = float(loss_arr[0])
    if not all(math.isfinite(x) for x in (*surrogate, *kl, actual_loss)):
        raise ValueError("nonfinite GRPO loss or KL component")
    n = float(len(surrogate))
    policy_loss = math.fsum(-s for s in surrogate) / n
    mean_kl = math.fsum(kl) / n
    kl_term = kl_beta * mean_kl
    expected_loss = policy_loss + kl_term
    err_expected = abs(actual_loss - expected_loss)
    dominant = max(abs(policy_loss), abs(expected_loss), abs(kl_term), 1e-12)
    fp32_tight = 8.0 * (2.0**-24) * dominant
    if kl_beta > 0.0 and kl_term > 0.0:
        err_omitted = abs(actual_loss - policy_loss)
        err_doubled = abs(actual_loss - (policy_loss + 2.0 * kl_term))
        err_reversed = abs(actual_loss - (policy_loss - kl_term))
        if err_expected >= err_reversed and err_reversed < err_omitted:
            raise ValueError(
                f"inconsistent GRPO KL contribution in loss (reversed KL): "
                f"actual={actual_loss!r} expected={expected_loss!r} reversed={policy_loss - kl_term!r} kl_term={kl_term!r}"
            )
        if err_expected >= err_omitted:
            raise ValueError(
                f"inconsistent GRPO KL contribution in loss (omitted KL): "
                f"actual={actual_loss!r} expected={expected_loss!r} omitted={policy_loss!r} kl_term={kl_term!r}"
            )
        if err_expected >= err_doubled:
            raise ValueError(
                f"inconsistent GRPO KL contribution in loss (doubled KL): "
                f"actual={actual_loss!r} expected={expected_loss!r} doubled={policy_loss + 2.0 * kl_term!r} kl_term={kl_term!r}"
            )
        kl_tol = min(fp32_tight, 0.25 * kl_term) if kl_term > 4.0 * fp32_tight else 0.25 * kl_term
        if err_expected > max(kl_tol, 2.0 * (2.0**-24) * dominant):
            raise ValueError(
                f"inconsistent GRPO KL contribution in loss: "
                f"|actual - expected|={err_expected!r} exceeds tight KL bound"
            )
    elif err_expected > fp32_tight:
        raise ValueError(
            f"inconsistent GRPO loss with zero KL term: actual={actual_loss!r} expected={expected_loss!r}"
        )


def check_math(path, job, actions):
    data = training.decode(path.read_bytes())
    training.check_math(data, job, actions)
    check_grpo_kl_loss(data, job)


def grade_training(bound, folder, backend, reference, old_limits):
    """Both halves of section 4. folder holds TRAINING_FILES. old_limits: the authenticated v2 limits, first input only."""
    which = bound["request"]["input"]
    job, actions = inputs.training_contract(which), bound["child"]["actions"]
    if canonical(bound["child"]["contract"]) != canonical(job):
        raise ValueError("the training campaign used another job")
    frozen, halves, errors = bound["frozen"], {}, {}
    for half, name in (("bf16", "native.f32le"), ("fp32", "fp32.native.f32le")):
        path = folder / name
        errors[half] = measure(bound, None, lambda _, path=path: path)
        halves[half] = attempted(check_math, path, job, actions)
    comparison = rules.grade("training", frozen, *errors["bf16"])
    second = rules.grade_fp32(frozen, *errors["fp32"])

    def witness():
        if quant.read_json(folder / "fp32.json") != fp32.WITNESS[backend]:
            raise ValueError("the FP32 half did not run FP32 activations on BF16 weights")

    def tables():
        if (folder / ROPE).read_bytes() != (folder / ("fp32." + ROPE)).read_bytes():
            raise ValueError("the RoPE tables of the two halves differ")

    others = {"check_math": halves["bf16"], "dtype record": check_record(folder, "", "bf16"), "RoPE table": attempted(tables),
              "FP32 half": f"{len(second['reasons']) + len(second['over_limit'])} refusals" if second["refused"] else None,
              "FP32 check_math": halves["fp32"], "FP32 dtype record": check_record(folder, "fp32.", "fp32"),
              "FP32 dtype witness": attempted(witness)}
    old = None
    if which == "first":
        data = (folder / "native.f32le").read_bytes()
        primary = training.decode((reference / "bf16.f32le").read_bytes())
        reason = halves["bf16"]
        if reason is None:
            graded = variants.grade_training(primary, training.decode(data), old_limits["report"]["units"])
            over = [name for name, value in graded.items() if not value["v2"]["accepted"]]
            reason = f"{len(over)} units exceed the v2 limits" if over else None
        old = dict(refused=reason is not None, reason=reason, units=old_units(lambda: [
            entry for entry in misses.training_rows(reference, data, old_limits) if "v2" in entry["rejected_by"]], reason))
    return finish("training", bound, comparison, others, old, fp32=second, summary=rules.TRAINING_SUMMARY)


def old_training_limits(bound, root, reference_coordinate, reference, receipt, native_sha):
    """The v2 limits the campaign itself used for the old rule."""
    if bound["request"]["input"] != "first":
        return None
    if bound["request"]["references"]["training"] != reference_coordinate:
        raise ValueError("the training campaign used another sealed reference")
    return variants.fetch(bound["request"]["references"]["limits_v2"], root, "training", "bf16", "native-bf16kv",
                          dict(training=(reference_coordinate, reference, receipt)), native_sha)


def training_context(request, bound):
    """What the native trainer needs beside its usual context. The second input needs the recorded permission."""
    value = requested(request)
    result = dict(input=value["input"])
    if value["input"] == "second":
        inputs.training_contract("second")
        result.update(actions=bound["training"]["child"]["actions"], token_ids_sha256=inputs.TRAINING_SHA256)
    return result


def assemble_training(folder, primary, shadow):
    """One flat folder of both halves, for grading and retention."""
    folder.mkdir()
    for source, prefix, extra in ((primary, "", ()), (shadow, "fp32.", ("fp32.json",))):
        if {path.name for path in source.iterdir()} != {*HALF_FILES, *extra}:
            raise ValueError("unexpected native training inventory")
        for name in (*HALF_FILES, *extra):
            path = source / name
            if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("unsafe native training file")
            target = folder / (name if name in extra else prefix + name)
            target.write_bytes(path.read_bytes())
    return folder


def check_training_rows(folder, source=None):
    """Both child receipts bind their tensors, one manifest and one source."""
    if {path.name for path in folder.iterdir()} != TRAINING_FILES:
        raise ValueError("retained v3 training rows are incomplete")
    children = []
    for prefix in ("", "fp32."):
        child = quant.read_json(folder / (prefix + "receipt.json"))
        native = folder / (prefix + "native.f32le")
        if (set(child) != {"schema", "source", "mode", "manifest", "details"} or child["schema"] != "native-glimmer-training-v1"
                or child["mode"] != "numerical" or child["details"] != dict(native=quant.file_digest(native))
                or native.stat().st_size != training.WIDTH):
            raise ValueError("a v3 training half differs from its child receipt")
        children.append(child)
    if any(children[0][key] != children[1][key] for key in ("source", "manifest")) or source not in (None, children[0]["source"]):
        raise ValueError("the two training halves come from different runs")
    return children[0]


# --- The job --------------------------------------------------------------------------------------------------------


def native_environment(request, bound):
    """The Rust proof scores the second campaign's V0 candidate IDs on the second draft input."""
    value = requested(request)
    if value is None or value["input"] == "first" or "draft" not in bound:
        return {}
    name = draft.matrix_file(draft_fmt.CASES[0], "candidate_ids")
    return dict(GLIMMER_NATIVE_PASS_RULES=str(files(bound["draft"], "v0")(name).parent.resolve()))


def report(graded, document=None):
    """The log line of one job. Every score, limit and unit is in the receipt or the diagnostic.

    A proof job passes its document, so that a refusal is published for every later run of the same build.
    """
    if document is not None:
        outcomes.record(document, groups(document["request"]), [name for name, result in graded.items() if result["refused"]])
    print(json.dumps(dict(pass_rules=rules.SCHEMA, components={
        name: result if result["status"] == NOT_GRADED else dict(
                   status=result["status"], scores=result["comparison"]["scores"], limits=result["comparison"]["limits"],
                   over_limit=len(result["comparison"]["over_limit"]),
                   checks={key: value for key, value in result["others"].items() if value},
                   old_rule=None if result["old_rule"] is None else result["old_rule"]["reason"])
        for name, result in graded.items()}), allow_nan=False), flush=True)


def require_accepted(graded):
    refused = [name for name, result in graded.items() if result["refused"]]
    if refused:
        raise ValueError(f"refused under the v3 pass rules: {', '.join(refused)}")
    skipped = [name for name, result in graded.items() if result["status"] == NOT_GRADED]
    if skipped:
        raise ValueError(f"no valid v3 limits exist for {', '.join(skipped)}, so this run is not accepted")


def recheck(bound):
    for item in (bound or {}).values():
        if not invalid(item):
            sealed.recheck(item)
