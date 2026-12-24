"""Report, sealed limits and verification of one v3 pass rule campaign (SW-7687).

compute() follows section 9: s from set A, T from set B, both sealed in a limits file, and only then D, F and the
controls. A campaign that fails any condition publishes every number and is never consumable.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from scripts.ci import glimmer_adapter_reference_artifact as adapter, glimmer_adapter_reference_formats as adapter_fmt
from scripts.ci import glimmer_draft_reference_artifact as draft, glimmer_draft_reference_formats as draft_fmt
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_units as units
from scripts.ci import glimmer_quant_reference_artifact as quant, glimmer_reference_artifact as bf16
from scripts.ci import glimmer_second_inputs as inputs, glimmer_training_artifact as training
from scripts.ci import glimmer_variants_artifact as variants
from scripts.media_campaign_supervisor import canonical

SCHEMA = rules.SCHEMA
MODULES = ("glimmer_pass_rules", "glimmer_pass_rules_units", "glimmer_pass_rules_model", "glimmer_pass_rules_artifact",
           "glimmer_pass_rules_reference", "glimmer_pass_rules_rows", "glimmer_pass_rules_rehearsal", "glimmer_second_inputs")
WORKFLOW = ".github/workflows/glimmer-pass-rules.yml"
# Files that can change a campaign's bytes or its limits. Changing one retires the limits made before.
CLOSURE = tuple(dict.fromkeys((
    WORKFLOW, rules.METHOD, *(f"scripts/ci/{name}.py" for name in MODULES), *variants.CLOSURE,
    *("scripts/ci/glimmer_" + name + ".py" for name in (
        "draft_reference_model", "draft_reference_formats", "draft_reference_artifact", "training_artifact")))))
HEAD_KEYS = ("raw_logits", "candidate_ids", "selector_scores")
WORKERS = 6
MIB = 1024**2
MAX_MAIN = 512 * MIB
SECOND_LIMITS = "limits-v2.json"
REHEARSED = "rehearsal.json"


class InvalidRule(ValueError):
    """The campaign is complete and authentic, and its rule failed section 9."""


def heads(request):
    """Every set of limits one campaign makes: one for each draft target head, otherwise one."""
    from scripts.ci import glimmer_pass_rules_reference as controller

    return tuple(controller.BODIES[request["build"]]) if request["kind"] == "draft" else (request["kind"],)


def label(request, head):
    name = " ".join((request["kind"], request["build"], *((request["mode"],) if request["kind"] == "adapter" else ()),
                     *((head,) if request["kind"] == "draft" else ())))
    name += " on the second input" if request["input"] == "second" else ""
    return f"REHEARSAL with synthetic numbers, {name}" if request.get("rehearsal") else name


def output_files(kind):
    """Every raw file of one output, relative to its folder. {name: bytes}; None for a JSON file."""
    if kind == "training":
        return {units.TRAINING_FILE: training.WIDTH}
    if kind == "adapter":
        return {adapter.witness_file(target, plane): 4 * math.prod(shape)
                for target, planes in adapter_fmt.witness_shapes().items() for plane, shape in planes.items()}
    result = {}
    for case in draft_fmt.CASES:
        shapes = draft_fmt.matrix_shapes(case)
        result.update({draft.matrix_file(case, key): 4 * math.prod(shape) for key, shape in shapes.items()})
        axes, scores = draft.actual_selector_files(case)
        result.update({axes: None, scores: 4 * math.prod(shapes["selector_scores"])})
    return result


def belongs_to_head(name):
    return ".actual_selector_" in name or any(f".{key}." in name for key in HEAD_KEYS)


def locate(root, kind, role, head):
    """Map a file name to its path below raw/. Head files of the draft live in a folder of their head."""
    folder = root / role
    return lambda name: folder / head / name if kind == "draft" and belongs_to_head(name) else folder / name


# --- Checks beside the statistic. They run in worker processes and get paths only. --------------------------------


@contextmanager
def assembled(paths, extra=None):
    """One flat folder of hard links, because the unchanged comparators read a folder."""
    first = Path(next(iter(paths.values())))
    folder = Path(tempfile.mkdtemp(prefix="links-", dir=first.parent.parent))
    try:
        for name, path in {**paths, **(extra or {})}.items():
            try:
                os.link(path, folder / name)
            except OSError:
                shutil.copyfile(path, folder / name)
        yield folder
    finally:
        shutil.rmtree(folder)


@contextmanager
def draft_inputs(which):
    """The unchanged draft comparators read the anchors from their own case table."""
    saved = draft_fmt.CASES
    draft_fmt.CASES = inputs.draft_cases(which)
    try:
        yield
    finally:
        draft_fmt.CASES = saved


def attempt(call, *args):
    """None, or the reason a check refuses."""
    try:
        call(*args)
    except (ValueError, OSError, EOFError, KeyError) as error:
        return f"{type(error).__name__}: {error}"[:600]
    return None


def check_training(path, job, actions):
    return attempt(lambda: training.check_math(training.decode(Path(path).read_bytes()), job, actions))


def check_witnesses(paths, factors):
    def check():
        with assembled(paths) as folder:
            adapter.verify_witnesses(folder, factors, adapter_fmt.DATA / "peft" / factors["origin"])
    return attempt(check)


def old_training(path, primary, limits, job, actions):
    """The v2 rule: every unit within its v2 limit, and the unchanged arithmetic."""
    def check():
        data = training.decode(Path(path).read_bytes())
        training.check_math(data, job, actions)
        graded = variants.grade_training(training.decode(Path(primary).read_bytes()), data, limits)
        over = [key for key, value in graded.items() if not value["v2"]["accepted"]]
        if over:
            raise ValueError(f"{len(over)} units exceed the v2 limits: {', '.join(over[:4])}")
    return attempt(check)


def old_draft(paths, reference, receipt, snapshot, which):
    """The unchanged fixed-constant comparison of a complete native case."""
    def check():
        with draft_inputs(which), assembled(paths) as folder, assembled(reference, {"receipt.json": receipt}) as sealed, \
                draft.SelectorCodebooks(sealed, snapshot) as books:
            for case in draft_fmt.CASES:
                draft.compare_native_case(sealed, folder, case["name"], books)
    return attempt(check)


def old_adapter(paths, reference, factors):
    """The unchanged recomputation, then the fixed draft constants on all 32 planes."""
    def check():
        with assembled(paths) as folder:
            adapter.verify_witnesses(folder, factors, adapter_fmt.DATA / "peft" / factors["origin"])
        for target, planes in adapter_fmt.witness_shapes().items():
            for plane, shape in planes.items():
                name = adapter.witness_file(target, plane)
                draft.compare_native_matrix(Path(reference[name]), Path(paths[name]), shape,
                                            "selector_hidden" if plane == "residual" else "layer0_residual")
    return attempt(check)


# --- The report ----------------------------------------------------------------------------------------------------


class Head:
    """One set of limits, computed in the order section 9 requires."""

    def __init__(self, request, head, raw, child, context, seal, pool):
        self.request, self.head, self.raw, self.child, self.context = request, head, raw, child, context
        self.kind, self.which, self.seal, self.pool = request["kind"], rules.series(request), seal, pool
        self.records, self.failures = {}, []
        self.shadow = units.Shadow(self.kind, self.files("s"), v0=self.files("v0"))
        self.campaign = rules.Campaign(self.kind, self.shadow.units, self.which)

    def files(self, role):
        return locate(self.raw, self.kind, role, self.head)

    def paths(self, role):
        lookup = self.files(role)
        return {name: str(lookup(name)) for name in output_files(self.kind)}

    def outright(self, roles):
        """Reasons beside the statistic that refuse an output: arithmetic or witness recomputation."""
        if self.kind == "training":
            missing = self.child["incomplete"]
            pending = {role: self.pool.submit(check_training, self.paths(role)[units.TRAINING_FILE],
                                              self.child["contract"], self.child["actions"])
                       for role in roles if role not in missing}
            return {role: f"objective missing: {'; '.join(missing[role].values())}" if role in missing else
                    pending[role].result() for role in roles}
        if self.kind == "adapter":
            pending = {role: self.pool.submit(check_witnesses, self.paths(role), self.context["adapter"]) for role in roles}
            return {role: item.result() for role, item in pending.items()}
        return dict.fromkeys(roles)

    def read(self, roles):
        """Measure outputs that the current step may read. Every value is published in the error log."""
        for role in roles:
            self.campaign.admit(role)
        checks = self.outright(roles)
        for role in roles:
            skip = tuple(self.child["incomplete"].get(role, ()))
            lookup, errors, reason = self.files(role), None, checks[role]
            digests = {name: quant.file_digest(lookup(name)) for name in output_files(self.kind)}
            try:
                errors = self.shadow.measure_data(units.load(self.kind, lookup), skip)
            except rules.Refused as error:
                reason = str(error)
            self.records[role] = dict(role=role, sha256=digests, refused=reason, missing=list(skip), errors=errors)
        return {role: self.records[role] for role in roles}

    def step(self, name):
        roles = [f"{name}-{seed}" for seed in rules.seeds(self.kind, name, self.which)]
        return {role: record["refused"] or record["errors"] for role, record in self.read(roles).items()}

    def grade(self, role):
        return grade_record(self.kind, self.campaign.frozen(), self.records[role])

    def old_rule(self, roles):
        """The rule in force today, on the raw BF16 outputs with its own reference and limits."""
        context, reference = self.context, self.paths("v0")
        if self.kind == "training" and context["v2"] is None:
            return dict.fromkeys(roles, "the second input has no v2 limits: " + "; ".join(self.failures))
        if self.kind == "training":
            pending = {role: self.pool.submit(old_training, self.paths(role)[units.TRAINING_FILE], reference[units.TRAINING_FILE],
                                              context["v2"], self.child["contract"], self.child["actions"]) for role in roles}
        elif self.kind == "draft":
            pending = {role: self.pool.submit(old_draft, self.paths(role), reference, str(context["receipts"][self.head]),
                                              str(context["draft_snapshot"]), self.request["input"]) for role in roles}
        else:
            pending = {role: self.pool.submit(old_adapter, self.paths(role), reference, context["adapter"]) for role in roles}
        return {role: item.result() for role, item in pending.items()}

    def compute(self):
        """s from A, T from B, seal, then everything else."""
        kind, which, campaign = self.kind, self.which, self.campaign
        if campaign.scale(self.step("a")) is not None:
            errors = self.step("b")
            campaign.limit(errors)
            # From here on a score exists, so nobody may repeat these seeds (section 9).
            self.context["scored"].touch()
        sealed = campaign.seal(self.seal)
        if rules.limit_roles(kind, self.request["input"]):
            self.second_limits()
        rest = [role for role in rules.roles(kind, self.request["mode"], which) if role != "s" and role not in self.records]
        self.read(rest)
        plain = [role for role in rest if not role.endswith("-fp32") and rules.role_set(role) in ("d1", "d2", "control")]
        old = self.old_rule(plain)
        result = dict(head=self.head, label=label(self.request, self.head), limits_sha256=sealed, limits=campaign.document()["limits"],
                      ceilings=rules.CEILINGS[kind], old_rule=old, grades={},
                      fp32_limit=rules.FP32_LIMIT if kind == "training" else None)
        result["controls_differ"] = self.controls_differ(rest)
        if kind == "adapter":
            result["ungraded_planes"] = self.ungraded_planes()
        if campaign.limits is not None:
            result["grades"] = {role: self.grade(role) for role in rest}
            result["limit_ratios"] = self.limit_ratios()
        result["verdict"] = verdict(self.request, campaign, result["grades"], old, self.failures)
        result["outcome"] = rules.first_line(result["label"], result["verdict"])
        return result

    def second_limits(self):
        """The v2 limits of the second training input, from V1..V8 on that input and the unchanged v2 code.

        They serve only the old rule in condition 3 of section 9. No set and no other limit reads these outputs.
        """
        roles = rules.limit_roles(self.kind, self.request["input"])
        path = {role: self.paths(role)[units.TRAINING_FILE] for role in ("v0", "s", *roles)}
        missing = self.child["incomplete"]
        checks = {role: self.pool.submit(check_training, path[role], self.child["contract"], self.child["actions"])
                  for role in roles if role not in missing}
        self.failures += [f"{role} of the v2 limits is refused outright ({reason})" for role in roles
                          for reason in ("; ".join(missing[role].values()) if role in missing else checks[role].result(),) if reason]
        measured = None
        if not self.failures:
            primary, shadow, *rows = (training.decode(Path(path[role]).read_bytes()) for role in ("v0", "s", *roles))
            try:
                measured = variants.measure_training(primary, shadow, dict(zip(roles, rows, strict=True)))
            except ValueError as error:
                self.failures.append(f"the v2 limits cannot be computed ({error})")
        self.context = dict(self.context, v2=measured)
        write_json(self.context["out"] / SECOND_LIMITS, dict(
            schema=SCHEMA + "-second-v2", failures=self.failures, units=measured,
            sha256={role: quant.file_digest(Path(path[role])) for role in roles}))

    def ungraded_planes(self):
        """Distances of residual and adapted to S. They are published and decide nothing (section 6.2)."""
        shadow, result = self.paths("s"), {}
        for target, planes in adapter_fmt.witness_shapes().items():
            for plane in ("residual", "adapted"):
                name = adapter.witness_file(target, plane)
                s = units.plain(Path(shadow[name]).read_bytes())
                result[f"{target}.{plane}"] = {
                    role: attempt_distances(units.plain(Path(self.paths(role)[name]).read_bytes()), s)
                    for role in self.records}
        return result

    def controls_differ(self, roles):
        """{control: did it change the output?}. It is published beside the control and decides nothing (Amendment 1)."""
        return {role: units.differs(self.kind, role, self.files(role), self.files(units.baseline(role)),
                                    tuple(self.child["incomplete"].get(role, ()))) for role in roles if rules.role_set(role) == "control"}

    def limit_ratios(self):
        """New limit over old limit, before any native result is graded (section 8)."""
        campaign, result = self.campaign, {}
        for name, unit in campaign.scales.items():
            new = [campaign.limits[unit["score"]] * scale for scale in unit["scale"]]
            if self.kind == "training":
                old = self.context["v2"][name]["limits"]["v2"]
                result[name] = dict(zip(rules.METRICS[:2], (a / b if b else None for a, b in zip(new, old))))
                continue
            key = "layer0_residual" if self.kind == "adapter" else name.split(".", 1)[1].split("[")[0]
            fixed, info = draft_fmt.limits_for(key), self.shadow.units[name]
            rows = result.setdefault(name.split("[")[0], [])
            rows.append([new[0] / (fixed["peak_relative_abs"] * max(draft_fmt.DENOMINATOR_FLOOR, info["peak"])),
                         new[1] / (fixed["relative_rmse"] * max(draft_fmt.DENOMINATOR_FLOOR, info["rms"]))])
        if self.kind != "training":
            result = {name: {metric: [rules.finite(pick(row[index] for row in rows)) for pick in (min, max)]
                             for index, metric in enumerate(rules.METRICS[:2])} for name, rows in result.items()}
        return json.loads(json.dumps(result, default=str).replace("Infinity", '"infinite"'))


def attempt_distances(x, s):
    try:
        return rules.distances(x, s)
    except rules.Refused as error:
        return str(error)


def grade_record(kind, frozen, record):
    """Grade one measured reference output like a native one."""
    errors, reasons = record["errors"], [record["refused"]] if record["refused"] else []
    if errors == {}:
        # Both objectives stopped, so no unit is left. The native proof refuses that, and so does every check here.
        errors = None
    if errors is not None and record["missing"]:
        # A stopped control is judged on the units of its other objective only (section 4.4).
        frozen = dict(frozen, scales={name: frozen["scales"][name] for name in errors},
                      units={name: frozen["units"][name] for name in errors})
        if rules.role_set(record["role"]) == "control":
            reasons = []
    if kind == "adapter":
        # The witness recomputation is its own check, so keep it apart from the comparison.
        graded = rules.grade(kind, frozen, errors, reasons if errors is None else ())
        return dict(comparison=graded, verify_witnesses=record["refused"] if errors is not None else None)
    if kind == "training" and (record["role"].endswith("-fp32") or record["role"].startswith("f-")):
        return dict(fp32=rules.grade_fp32(frozen, errors, reasons))
    return {"bf16" if kind == "training" else "comparison": rules.grade(kind, frozen, errors, reasons)}


def refusals(graded):
    """{half or check: refused} of one graded output."""
    return {name: bool(value) if name == "verify_witnesses" else value["refused"] for name, value in graded.items()}


def verdict(request, campaign, grades, old, extra=()):
    """extra: reasons beside the sets that make the campaign fail, such as missing v2 limits of the second input."""
    kind, which, mode = request["kind"], rules.series(request), request["mode"]
    if campaign.limits is None:
        return dict(valid=False, failed_conditions=["limits"],
                    conditions=dict(limits=dict(passed=False, failures=[*campaign.failures, *extra])))
    failures = [*extra] + [f"set B variant {role} is refused outright ({row['refused']}), so T is infinite"
                for role, row in campaign.b.items() if row["refused"]]

    def refused(role):
        result = refusals(grades[role])
        if role + "-fp32" in grades:
            result.update(refusals(grades[role + "-fp32"]))
        return result

    d = {role: any(refused(role).values()) for role in grades
         if rules.role_set(role) in ("d1", "d2") and not role.endswith("-fp32")}
    names = rules.controls(kind, mode)
    return rules.validate(
        kind, which=which, failures=failures, limits=campaign.limits, v0_refused=any(refusals(grades["v0"]).values()), d=d,
        controls_refused={name: refused("control-" + name) for name in names},
        old_d={role: old[role] is not None for role in d}, old_controls={name: old["control-" + name] is not None for name in names},
        f={role: refusals(grades[role])["fp32"] for role in grades if role.startswith("f-")} if kind == "training" else None, mode=mode)


def write_json(path, value):
    data = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def notes(request, heads):
    """What a reader of the report must know beside the verdicts."""
    result = ["Structural variants do not permute or tile the reductions of the training losses. Section 3.3 names contracted "
              "dimensions, softmax, sigmoid, SiLU, RMS norms and attention tiles only."] if request["kind"] == "training" else []
    if request["kind"] == "draft":
        result.append("Candidate check: the condition `within twice the largest logit error of that row from the reference cutoff` "
                      "can never refuse a result whose IDs are the top 16 of its own logits. It follows by arithmetic (section 5.2).")
    if request.get("rehearsal"):
        result.append(f"controls_differ of this report belongs to synthetic copies of V0. {REHEARSED} holds the flags of the real outputs.")
    else:
        result += [f"Control finding, {head['label']}: {role} left a place unchanged that it should change. Section 9 does not read this."
                   for head in heads.values() for role, changed in sorted(head["controls_differ"].items()) if not changed]
    if request["kind"] == "training":
        found = [f"{role}: {row['unit']} {row['metric']}" for head in heads.values() for role, graded in head["grades"].items()
                 if "fp32" in graded for row in graded["fp32"]["between_constants"]]
        result.append(f"FP32 half: the exact constant {rules.FP32_LIMIT!r} decides. Section 4.3 prints {rules.FP32_LIMIT_PRINTED}. "
                      + (f"Accepted between the two: {', '.join(found)}." if found else "No distance lies between the two limits."))
    return result


def compute_report(request, raw, out, child, context):
    """Write limits.<head>.json, errors.<head>.jsonl and report.json. Returns the report.

    raw: every output of the child. context["scored"] is created as soon as the first score exists.
    """
    results, context = {}, dict(context, out=out)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for head in heads(request):
            step = Head(request, head, raw, child, context,
                        lambda document, head=head: write_json(out / f"limits.{head}.json", document), pool)
            results[head] = step.compute()
            with (out / f"errors.{head}.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
                for record in step.records.values():
                    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
            if quant.file_digest(out / f"limits.{head}.json") != results[head]["limits_sha256"]:
                raise ValueError("the sealed limits changed while the campaign read D, F and the controls")
    valid = {head: result["verdict"]["valid"] for head, result in results.items()}
    report = dict(schema=SCHEMA, valid=all(valid.values()), valid_heads=valid,
                  outcome=" ".join(result["outcome"] for result in sorted(results.values(), key=lambda r: r["verdict"]["valid"])),
                  coverage=rules.TRAINING_SUMMARY if request["kind"] == "training" else None, notes=notes(request, results),
                  rehearsal=bool(request.get("rehearsal")), heads=results)
    write_json(out / "report.json", report)
    return report


def summary(report):
    """Job summary. Its first line names a failed rule."""
    lines = [f"## {report['outcome']}", ""]
    if report["coverage"]:
        lines += [report["coverage"], ""]
    lines += [line for note in report["notes"] for line in ("- " + note, "")]
    for result in report["heads"].values():
        lines += [f"### {result['label']}", "", "| Score | Limit T | Ceiling |", "|---|---|---|"]
        lines += [f"| {name} | {(result['limits'] or {}).get(name, 'undefined')} | {ceiling} |"
                  for name, ceiling in result["ceilings"].items()]
        lines += ["", "| Condition | Passed | Detail |", "|---|---|---|"]
        for name, value in result["verdict"]["conditions"].items():
            detail = {key: item for key, item in value.items() if key != "passed" and item}
            lines.append(f"| {name} | {value['passed']} | {json.dumps(detail, sort_keys=True).replace('|', '/')[:900]} |")
        lines += [""]
    return "\n".join(lines) + "\n"


# --- Publication (section 7) ---------------------------------------------------------------------------------------


def publish(request, raw, out, rows):
    """Copy S and V0 beside the limits and the other published outputs to `rows`. The raw folder stays complete.

    Every other output keeps its errors and SHA-256 in errors.<head>.jsonl.
    """
    files = {}
    for role in (*rules.published(request["kind"], request["mode"], rules.series(request)),
                 *rules.limit_roles(request["kind"], request["input"])):
        beside = role in ("s", "v0")
        target = (out / "raw" if beside else rows) / role
        shutil.copytree(raw / role, target)
        if not beside:
            files.update({path.relative_to(rows).as_posix(): quant.file_digest(path) for path in sorted(target.rglob("*")) if path.is_file()})
    return files


def main_names(request):
    """Every file of the main artifact except the receipt."""
    names = {"report.json", "child.json", "device.json"}
    names |= {REHEARSED} if request.get("rehearsal") else set()
    names |= {SECOND_LIMITS} if rules.limit_roles(request["kind"], request["input"]) else set()
    for head in heads(request):
        names |= {f"limits.{head}.json", f"errors.{head}.jsonl"}
        for role in ("s", "v0"):
            lookup = locate(Path("raw"), request["kind"], role, head)
            names |= {lookup(name).as_posix() for name in output_files(request["kind"])}
    return names


# --- Consumption ---------------------------------------------------------------------------------------------------


def close(a, b):
    return a == b or type(a) in (int, float) and type(b) in (int, float) and math.isclose(a, b, rel_tol=1e-9)


def read_records(root, head):
    """errors.<head>.jsonl as {role: record}."""
    records = {}
    with (root / f"errors.{head}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["role"] in records:
                raise ValueError("duplicate output in the error log")
            records[record["role"]] = record
    return records


def verify_second_limits(root, receipt_rows):
    """Recompute the v2 limits of the second training input from S, V0 and the published errors of V1..V8."""
    document, roles = quant.read_json(root / SECOND_LIMITS), rules.limit_roles("training", "second")
    if document["schema"] != SCHEMA + "-second-v2" or document["sha256"] != {
            role: receipt_rows[f"{role}/{units.TRAINING_FILE}"] for role in roles}:
        raise ValueError("the v2 limits of the second input bind other rows")
    if (document["units"] is None) != bool(document["failures"]):
        raise ValueError("the v2 limits of the second input hide a failure")
    if document["units"] is not None:
        primary, shadow = (training.decode((root / "raw" / role / units.TRAINING_FILE).read_bytes()) for role in ("v0", "s"))
        found = set()
        for key, scalar, (a, b) in variants.units([primary, shadow]):
            entry = document["units"][key]
            errors = [entry["errors"][role] for role in ("v0", *roles)]
            expected = dict(v1=variants.training_bounds(a, scalar, errors[:1]), v2=variants.training_bounds(a, scalar, errors))
            pairs = [(errors[0], variants.unit_errors(a, b, scalar)), *((entry["limits"][name], expected[name]) for name in expected)]
            if any(len(x) != len(y) or not all(map(close, x, y)) for x, y in pairs):
                raise ValueError(f"the v2 limits of the second input do not follow from their errors: {key}")
            found.add(key)
        if found != set(document["units"]):
            raise ValueError("the v2 limits of the second input name other units")
    return document


def verify_flags(kind, flags, records, shadow_sha256):
    """The published hashes and errors contradict no control flag. verify_rows recomputes the flags from the rows."""
    names = {unit: name for name, unit in units.table(kind).items()}
    if set(flags) != {role for role in records if rules.role_set(role) == "control"}:
        raise ValueError("the report does not say of every control whether it changed the output")
    for role, flag in flags.items():
        record, v0 = records[role], records["v0"]
        shadow = units.baseline(role) == "s"
        sealed = shadow_sha256 if shadow else v0["sha256"]

        def moved(unit):
            name = names.get(unit)
            if name is None or record["errors"] is None or v0["errors"] is None:
                return False
            return record["errors"][name][0] != ([0.] * len(v0["errors"][name][0]) if shadow else v0["errors"][name][0])

        places = [units_ for place, units_ in units.reach(kind, units.control_name(role)).items() if place not in record["missing"]]
        surely = all(any(map(moved, members)) for members in places)
        never = any(all(record["sha256"][unit.file] == sealed[unit.file] for unit in members) for members in places)
        if type(flag) is not bool or flag and never or not flag and surely:
            raise ValueError(f"the report misstates whether {role} changed the output")


def verify_head(request, root, head, result, receipt_rows, child, factors):
    """Recompute s, T and the verdict from the published errors, and the units from the raw S and V0 rows.

    The old rule's results and the arithmetic refusals of other outputs need their raw rows. verify_rows recomputes them.
    """
    kind, which = request["kind"], rules.series(request)
    path = root / f"limits.{head}.json"
    if quant.file_digest(path) != result["limits_sha256"]:
        raise ValueError("the report names other limits")
    document = quant.read_json(path)
    shadow = units.Shadow(kind, locate(root / "raw", kind, "s", head), v0=locate(root / "raw", kind, "v0", head))
    sealed = document["units"]
    if set(shadow.units) != set(sealed) or any(
            set(info) != set(sealed[name]) or not all(close(info[key], sealed[name][key]) for key in info)
            for name, info in shadow.units.items()):
        raise ValueError("the sealed units do not follow from the published S and V0 rows")
    records = read_records(root, head)
    if set(records) != set(rules.roles(kind, request["mode"], which)) - {"s"}:
        raise ValueError("the error log does not cover every output")
    lookup = locate(root / "raw", kind, "v0", head)
    if records["v0"]["sha256"] != {name: quant.file_digest(lookup(name)) for name in output_files(kind)}:
        raise ValueError("the error log binds other V0 rows")
    if bool(arithmetic(kind, {name: str(lookup(name)) for name in output_files(kind)}, child, factors)) != bool(records["v0"]["refused"]):
        raise ValueError("the arithmetic verdict of V0 does not follow from its rows")
    extra = verify_second_limits(root, receipt_rows)["failures"] if rules.limit_roles(kind, request["input"]) else ()
    for role, record in records.items():
        for name, sha in record["sha256"].items():
            published = receipt_rows.get(locate(Path(), kind, role, head)(name).as_posix())
            if published not in (None, sha):
                raise ValueError("the error log binds other published rows")
    verify_flags(kind, result["controls_differ"], records, shadow.sha256)
    campaign = rules.Campaign(kind, sealed, which)

    def step(name):
        return {role: record["refused"] or record["errors"] for role, record in records.items() if rules.role_set(role) == name}

    if campaign.scale(step("a")) is not None:
        campaign.limit(step("b"))
    sha = campaign.seal(lambda value: hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":"),
                                                                 allow_nan=False) + "\n").encode()).hexdigest())
    if sha != result["limits_sha256"]:
        raise ValueError("the sealed limits do not follow from sets A and B")
    grades = {}
    if campaign.limits is not None:
        grades = {role: grade_record(kind, campaign.frozen(), record) for role, record in records.items()
                  if rules.role_set(role) not in ("a", "b")}
    if json.loads(json.dumps(grades)) != result["grades"] or verdict(request, campaign, grades, result["old_rule"], extra) != result["verdict"]:
        raise ValueError("the published verdict does not follow from the published errors")
    if (result["fp32_limit"] != (rules.FP32_LIMIT if kind == "training" else None)
            or result["outcome"] != rules.first_line(result["label"], result["verdict"])):
        raise ValueError("the published outcome does not follow from its verdict")
    return dict(units=sealed, scales=document["scales"], limits=document["limits"])


def arithmetic(kind, paths, child, factors):
    """None, or why the exact arithmetic of one output refuses it."""
    if kind == "training":
        return check_training(paths[units.TRAINING_FILE], child["contract"], child["actions"])
    return check_witnesses(paths, factors) if kind == "adapter" else None


class Published:
    """The raw folder of a campaign, as its two artifacts split it."""

    def __init__(self, main, rows):
        self.main, self.rows = main / "raw", rows

    def __truediv__(self, role):
        return (self.main if role in ("s", "v0") else self.rows) / role


def near(a, b, peak):
    """Two hosts sum in another order. A distance near zero is only as exact as the values it comes from."""
    return a == b or abs(a - b) <= 1e-9 * max(abs(a), abs(b)) + 1e-12 * peak


def verify_rows(bound, rows, context):
    """Recompute errors, arithmetic refusals and the old rule of every output with published rows.

    bound: the result of verify_directory. context: v2 limits, adapter, draft snapshot and reference receipts, as the
    campaign had them. Section 7 publishes no rows for the other outputs, so their entries stay those of the report.
    """
    request, root, receipt = bound["request"], bound["root"], quant.read_json(bound["root"] / "receipt.json")
    found = {path.relative_to(rows).as_posix(): quant.file_digest(path) for path in rows.rglob("*") if path.is_file()}
    if found != receipt["rows"]:
        raise ValueError("the raw rows differ from the campaign receipt")
    kind, series = request["kind"], rules.series(request)
    if rules.limit_roles(kind, request["input"]):
        context = dict(context, v2=quant.read_json(root / SECOND_LIMITS)["units"])
    roles = [role for role in rules.published(kind, request["mode"], series) if role != "s"]
    counts = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for head in heads(request):
            step = Head(request, head, Published(root, rows), bound["child"], context, None, pool)
            records, result, checks = read_records(root, head), bound["report"]["heads"][head], step.outright(roles)
            for role in roles:
                record, lookup, reason, errors = records[role], step.files(role), checks[role], None
                if record["sha256"] != {name: quant.file_digest(lookup(name)) for name in output_files(kind)}:
                    raise ValueError(f"{role}: the error log binds other rows")
                try:
                    errors = step.shadow.measure_data(units.load(kind, lookup), tuple(record["missing"]))
                except rules.Refused as error:
                    reason = str(error)
                if bool(reason) != bool(record["refused"]):
                    raise ValueError(f"{role}: the report hides or invents an arithmetic refusal")
                logged = record["errors"]
                if (errors is None) != (logged is None) or errors is not None and (set(errors) != set(logged) or any(
                        entry[1:] != logged[name][1:] or len(entry[0]) != len(logged[name][0])
                        or not all(near(a, b, step.shadow.units[name]["peak"]) for a, b in zip(entry[0], logged[name][0]))
                        for name, entry in errors.items())):
                    raise ValueError(f"{role}: the logged errors do not follow from the rows")
            if step.controls_differ(roles) != result["controls_differ"]:
                raise ValueError("the report misstates whether a control changed the output")
            plain = [role for role in roles if role in result["old_rule"]]
            step.failures = ["see " + SECOND_LIMITS]
            for role, reason in step.old_rule(plain).items():
                if bool(reason) != bool(result["old_rule"][role]):
                    raise ValueError(f"{role}: the old rule decides otherwise on the published rows")
            counts[head] = dict(recomputed=len(roles), only_in_report=len(records) - len(roles), old_rule_recomputed=len(plain),
                                old_rule_only_in_report=len(result["old_rule"]) - len(plain))
    return counts


def verify_directory(root, coordinate, *, require_valid=None):
    """Authenticate one campaign. require_valid names the head whose limits a native proof will use."""
    from scripts.ci import glimmer_pass_rules_reference as controller

    receipt = quant.read_json(root / "receipt.json")
    request, source = receipt["plan"]["request"], receipt["plan"]["source"]
    controller.exact_request(request, coordinate["source_sha"])
    tree = subprocess.check_output(["git", "rev-parse", coordinate["source_sha"] + "^{tree}"], cwd=bf16.ROOT, text=True).strip()
    if source != dict(revision=coordinate["source_sha"], tree=tree) or receipt["plan"] != controller.document(request, source):
        raise ValueError("pass rule plan or source changed")
    names, actual = main_names(request), set()
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or path.is_file() and path.stat().st_nlink != 1:
            raise ValueError("unsafe pass rule entry")
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
    if actual != names | {"receipt.json"}:
        raise ValueError("unexpected or incomplete pass rule artifact")
    report, child, device = (quant.read_json(root / name) for name in ("report.json", "child.json", "device.json"))
    expected = dict(schema=SCHEMA, plan=receipt["plan"], plan_sha256=hashlib.sha256(canonical(receipt["plan"])).hexdigest(),
                    run_id=coordinate["run_id"], run_attempt=coordinate["run_attempt"], valid=report["valid"],
                    outcome=report["outcome"], references=receipt["references"], device=device, argv=receipt["argv"],
                    supervision=receipt["supervision"], rows=receipt["rows"], execution=receipt["execution"],
                    files={name: quant.file_digest(root / name) for name in sorted(names)})
    if receipt != expected or child["request"] != controller.executed_request(request) or child["schema"] != SCHEMA:
        raise ValueError("pass rule receipt identity or files differ")
    execution, first = receipt["execution"], coordinate
    if "upload_only" in request:
        # The files come from an earlier run. Only the plan and the run of its receipt were replaced.
        first = request["upload_only"]
        plan = controller.document(controller.computed_request(request), source)
        original = dict(receipt, plan=plan, plan_sha256=hashlib.sha256(canonical(plan)).hexdigest(), run_id=first["run_id"],
                        run_attempt=first["run_attempt"])
        if hashlib.sha256(canonical(original)).hexdigest() != first["receipt_sha256"]:
            raise ValueError("the repeated upload holds other results than the run it names")
    if request.get("report_only", dict(execution, run_id=first["run_id"], run_attempt=first["run_attempt"])) != execution:
        raise ValueError("the receipt names another execution of the child")
    controller.verify_execution(receipt["plan"], device, receipt["supervision"], receipt["argv"])
    if set(report["heads"]) != set(heads(request)):
        raise ValueError("the report does not cover every head")
    bound = {head: verify_head(request, root, head, report["heads"][head], receipt["rows"], child, receipt["plan"]["adapter"])
             for head in heads(request)}
    if report["notes"] != notes(request, report["heads"]) or report["rehearsal"] is not bool(request.get("rehearsal")):
        raise ValueError("the report lacks its notes")
    valid = {head: result["verdict"]["valid"] for head, result in report["heads"].items()}
    if report["valid_heads"] != valid or report["valid"] is not all(valid.values()):
        raise ValueError("the report hides a failed rule")
    if require_valid is not None and report["rehearsal"]:
        raise ValueError("a rehearsal holds synthetic numbers and never limits")
    if require_valid is not None and valid[require_valid] is not True:
        raise InvalidRule("these limits failed their validation, so the old rule stays in force. " + report["outcome"])
    return dict(request=request, report=report, heads=bound, child=child, root=root, coordinate=coordinate,
                files=receipt["files"], receipt_sha256=quant.file_digest(root / "receipt.json"))


def recheck(bound):
    """The authenticated limits stayed in place while a native proof ran."""
    if (quant.file_digest(bound["root"] / "receipt.json") != bound["receipt_sha256"]
            or any(quant.file_digest(bound["root"] / name) != sha for name, sha in bound["files"].items())):
        raise ValueError("the v3 limits changed during the native proof")


def verify_ancestry(source, native):
    if not all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) for sha in (source, native)):
        raise ValueError("pass rule limits require exact source revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native], cwd=bf16.ROOT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", source, native, "--", *CLOSURE], cwd=bf16.ROOT, check=True)


def fetch(coordinate, root, native_sha, expected, head):
    """Transfer the limits a native request names. The rule of that head must be valid.

    The INT4 draft body has two heads, and a run is red when either rule fails. So the run's conclusion does not
    decide: the artifact exists only for a complete, verified campaign, and verify_directory checks the head.
    """
    from scripts.ci import glimmer_pass_rules_reference as controller

    variants.validate_coordinate(coordinate)
    verify_ancestry(coordinate["source_sha"], native_sha)
    source, run, attempt_id, aid = (coordinate[key] for key in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    actual, meta = bf16.api(f"runs/{run}/attempts/{attempt_id}"), bf16.api(f"artifacts/{aid}")
    if ((actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"],
         actual["status"]) != (run, attempt_id, source, "workflow_dispatch", controller.CALLER, "completed")
            or actual["conclusion"] not in ("success", "failure")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference" or meta["id"] != aid
            or meta["expired"] is not False or meta["workflow_run"]["id"] != run or meta["workflow_run"]["head_sha"] != source
            or meta["name"] != f"{controller.SELECTION}-{source}-{run}-{attempt_id}"
            or meta["digest"] != "sha256:" + coordinate["artifact_sha256"]):
        raise ValueError("the v3 limits do not come from the exact completed manual run")
    names, archive_path = main_names(expected) | {"receipt.json"}, root.with_name(root.name + ".zip")
    try:
        if variants.download(aid, archive_path, MAX_MAIN) != coordinate["artifact_sha256"]:
            raise ValueError("v3 limits archive digest mismatch")
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            if (set(archive.namelist()) != names or len(entries) != len(names)
                    or sum(entry.file_size for entry in entries) > MAX_MAIN):
                raise ValueError("unexpected v3 limits archive contents")
            root.mkdir()
            for entry in entries:
                target = root / entry.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry))
    finally:
        archive_path.unlink(missing_ok=True)
    bound = verify_directory(root, coordinate, require_valid=head)
    bound["completed_at"] = actual["updated_at"]
    if any(bound["request"][key] != expected[key] for key in ("kind", "build", "mode", "input")):
        raise ValueError("the v3 limits were made for another campaign")
    return bound
