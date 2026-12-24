"""Recompute v2 Glimmer limits from published reference variants and grade native rows (SW-7687)."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import urllib.request
import zipfile

from scripts.ci import glimmer_quant_reference_artifact as quant, glimmer_reference_artifact as bf16
from scripts.ci import glimmer_training_artifact as training
from scripts.media_campaign_supervisor import canonical

SCHEMA = "glimmer-reference-variants-v2"
FIELD = "limits_reference"
SOURCES = ("scripts/ci/glimmer_variants.py", "scripts/ci/glimmer_variants_artifact.py")
DATA = "crates/llm/testdata/glimmer/"
# Repository files that can change a variant's bytes: the runtime, the child and
# what it imports for equations, schedules and inputs, and the input files. This
# module is one of them, because it holds the prefill schedule, the attention
# tiles and the list of controls. Changing any of these files retires the
# artifacts made before the change. Checkpoints are pinned by the plan's model.
CLOSURE = (".github/workflows/glimmer-reference-variants.yml",
           ".github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt",
           "scripts/ci/real-weights/candle-llm/install-reviewed-cpython-3-12.cmd",
           *("scripts/ci/glimmer_" + name + ".py" for name in (
               "variants", "variants_artifact", "variants_model", "nvfp4_schedule", "reference_model",
               "quant_reference_model", "quant_reference_formats", "quant_reference_artifact",
               "adapter_reference_model", "adapter_reference_formats", "adapter_reference_artifact",
               "training_model", "training_contract")),
           *(DATA + name for name in (
               "geometry.json", "reference_inputs.json", "reference_tiny_inputs.json", "geometry_image_patches.bin",
               "geometry_video_patches.bin", *(f"peft/{origin}/{name}" for origin in ("bf16", "int4", "nvfp4")
                                               for name in ("adapter_config.json", "adapter_model.safetensors")),
               "training/supervised_job.json", "training/supervised.json", "training/grpo_job.json")),
           *("crates/contracts/core-llm/src/glimmer/" + name for name in ("bf16.json", "int4.json", "nvfp4.json")))
VARIANTS = tuple(f"v{seed}" for seed in range(1, 9))
# True: the method fails for a reference whose v2 limits do not reject this control.
CONTROLS = {"rope-bf16": True, "kv-unquantized": True, "lora-scale": True, "gate-detached": True,
            "vision-ln-bf16": False}
MIB = 1024**2
# All raw rows of one reference. The sealed references keep their smaller caps.
MAX_BYTES = {"bf16": 416 * MIB, "quant": 512 * MIB, "adapter": 512 * MIB, "training": 224 * MIB}
MAX_METADATA = 32 * MIB
# Report fields the receipt repeats, so that neither can hide a failed method.
VERDICT = ("accepted", "failed_controls", "outcome")
METADATA = {"child.json", "device.json", "report.json", "receipt.json"}
CHUNKED = (2, 6)
ATTENTION_TILE = 128
NOTES = {
    "attention_tiles": "Seeds 4 and 8 feed the whole prompt at once but keep the reference's 128-row query tile. One score "
                       "matrix for the 17,161-token prompt is 32 heads x 17,161 x 17,161 x 4 bytes = 35.1 GiB, and its "
                       "softmax needs a second one (70.2 GiB). A 128-row tile needs 0.26 GiB.",
    "loss_reductions": "Not permuted in training: the softmax normalizer, the mean over supervised tokens, the GRPO reward "
                       "mean and deviation, the mean over the group, and the global gradient norm.",
    "lora_scale": "alpha/r differs from alpha/sqrt(r) only for layers.0.self_attn.gate_proj (rank 2). The other seven "
                  "targets have rank 1, so this control leaves their scale unchanged.",
    "nvfp4_kv": "mixed-nvfp4kv has no KV control. The method names one only for the q4kv modes.",
    "vision": "Not permuted in the vision tower: the 2x2 mean that pools video patches, and the bilinear sum that samples "
              "the position table.",
}


def prompt_steps(seed, prompt, forced):
    """Decoder rows per step. None is the reference full pass."""
    if seed % 2:
        return None
    chunk = 256 if seed in CHUNKED else prompt
    return [min(chunk, prompt - start) for start in range(0, prompt, chunk)] + [1] * forced


def attention_tiles(seed, steps):
    # A 256-row chunk is one query tile. A whole prompt keeps the reference's
    # own 128-row query tile, for the memory reason in NOTES.
    tile = 256 if seed in CHUNKED else ATTENTION_TILE
    return [min(tile, rows - start) for rows in steps for start in range(0, rows, tile)]


def controls(request):
    if request["kind"] == "training":
        return ("rope-bf16", "lora-scale", "gate-detached")
    kv = ("kv-unquantized",) if request["mode"].endswith("-q4kv") else ()
    return ("rope-bf16", *kv, "vision-ln-bf16")


def matrices(request):
    """Every graded forward matrix, with its sealed primary and shadow file."""
    packed = request["kind"] != "bf16"
    roles = ("primary", "shadow") if packed else ("bf16", "fp32")
    result = {}
    for tiny in ((False,) if packed else (False, True)):
        cases = quant.read_json(bf16.ROOT / "crates/llm/testdata/glimmer/reference_tiny_inputs.json") if tiny else quant.cases()
        for case in cases:
            shapes = quant.matrix_shapes(case)
            if not packed:
                shapes = {key: shape for key, shape in shapes.items() if not key.startswith("tap")}
            if tiny:
                shapes = {key: [shape[0], 256 if key == "logits" else 96] for key, shape in shapes.items()}
            for key, shape in shapes.items():
                name = f"{case['name']}.{key}"
                folder = "tiny/" if tiny else ""
                result[("tiny." if tiny else "") + name] = dict(
                    shape=shape, logits=key == "logits", tiny=tiny, media=bool(case["media"]),
                    primary=f"{folder}{name}.{roles[0]}.f32le", shadow=f"{folder}{name}.{roles[1]}.f32le")
    return result


def applies(control, matrix):
    """Controls run on real cases. The vision control only changes media cases."""
    return not matrix["tiny"] and (control != "vision-ln-bf16" or matrix["media"])


def inventory(request):
    if request["kind"] == "training":
        return {f"{role}.f32le": training.WIDTH for role in (*VARIANTS, *controls(request))}
    rows = {}
    for label, matrix in matrices(request).items():
        size = 4 * math.prod(matrix["shape"])
        rows.update({f"{role}.{label}.f32le": size for role in VARIANTS})
        rows.update({f"{name}.{label}.f32le": size for name in controls(request) if applies(name, matrix)})
    return rows


def combine(primary, variants):
    """e_0 + max(e_0..e_8). Cosine distances add as chord lengths, their square roots."""
    worst = [max(errors) for errors in zip(primary, *variants, strict=True)]
    # Expanded so that no variants give exactly the v1 factors 2, 2 and 4.
    return [primary[0] + worst[0], primary[1] + worst[1],
            primary[2] + worst[2] + 2 * math.sqrt(primary[2] * worst[2])]


def grade(primary, observed, shape, limits, top):
    """Compare one forward matrix once. Every limits version gets its own outcome."""
    outcome = {version: dict(limits=limit, accepted=True, rejected_rows=0, rejected_by=[], stable_top_ids=0)
               for version, limit in limits.items()}
    worst = [0.] * 3
    if observed.stat().st_size != 4 * math.prod(shape):
        raise ValueError("wrong graded matrix byte length")
    with primary.open("rb") as a, observed.open("rb") as b:
        for index in range(shape[0]):
            expected, actual = quant.row(a, shape[1]), quant.row(b, shape[1])
            errors, _, _ = quant.distances(expected, actual)
            worst = [max(x, y) for x, y in zip(worst, errors, strict=True)]
            best = None
            for limit, result in zip(limits.values(), outcome.values(), strict=True):
                failed = [name for name, x, bound in zip(quant.METRICS, errors, limit, strict=True) if x > bound]
                if top is not None and top[index][1] > 2 * limit[0]:
                    result["stable_top_ids"] += 1
                    if best is None:
                        best = max(range(shape[1]), key=lambda i: (actual[i], -i))
                    if best != top[index][0]:
                        failed.append("top_id")
                result["rejected_rows"] += bool(failed)
                result["rejected_by"] = sorted({*result["rejected_by"], *failed})
    for result in outcome.values():
        result["accepted"] = not result["rejected_rows"]
    return dict(errors=worst, **outcome)


def measure(primary, shadow, variants, shape, logits):
    """v1 and v2 limits of one forward matrix, from independent rows only."""
    paths = {"v0": primary, **variants}
    if any(path.stat().st_size != 4 * math.prod(shape) for path in (shadow, *paths.values())):
        raise ValueError("wrong variant matrix byte length")
    errors = {role: [0.] * 3 for role in paths}
    changed = dict.fromkeys(variants, 0)
    top = [] if logits else None
    streams = {role: path.open("rb") for role, path in paths.items()}
    try:
        with shadow.open("rb") as stream:
            for _ in range(shape[0]):
                target = quant.row(stream, shape[1])
                rows = {role: quant.row(file, shape[1]) for role, file in streams.items()}
                for role, values in rows.items():
                    errors[role] = [max(x, y) for x, y in zip(errors[role], quant.distances(values, target)[0], strict=True)]
                    if role != "v0":
                        changed[role] += sum(map(float.__ne__, values, rows["v0"]))
                if logits:
                    values = rows["v0"]
                    first = max(range(shape[1]), key=lambda i: (values[i], -i))
                    second = max(x for i, x in enumerate(values) if i != first)
                    top.append([first, values[first] - second])
    finally:
        for file in streams.values():
            file.close()
    others = [value for role, value in errors.items() if role != "v0"]
    return dict(shape=shape, errors=errors, changed=changed, top=top,
                limits=dict(v1=combine(errors["v0"], []), v2=combine(errors["v0"], others)))


def difference(a, b):
    with a.open("rb") as left, b.open("rb") as right:
        count = 0
        while chunk := left.read(4 * MIB):
            other = right.read(4 * MIB)
            count += sum(map(float.__ne__, training.unpack(chunk), training.unpack(other)))
        return count


def notes(request):
    names = (("loss_reductions", "lora_scale") if request["kind"] == "training" else
             ("attention_tiles", "vision", *(("nvfp4_kv",) if request["mode"] == "mixed-nvfp4kv" else ())))
    return {name: NOTES[name] for name in names}


def judge(name, results, structural=()):
    """Verdict of one control, only from matrices or units whose finite errors met a limit.

    Structural failures are listed beside the verdict and never support it: they
    would reject this control however wide the limits are.
    """
    over = {version: [key for key, result in results.items() if not result[version]["accepted"]] for version in ("v1", "v2")}
    required = CONTROLS[name]
    verdict = "rejected" if over["v1"] and over["v2"] else "method-rejected"
    return dict(required=required, verdict=verdict if required else "report-only", judged=len(results),
                over_limit={version: len(keys) for version, keys in over.items()},
                v1_accepted=not over["v1"], v2_accepted=not over["v2"],
                # v1 has the same gap, so the wider limits did not cause it.
                gap=required and not over["v1"],
                newly_accepted=[key for key in over["v1"] if key not in over["v2"]], structural=dict(structural))


def forward_report(request, sealed, root):
    result = dict(matrices={}, controls={})
    for label, matrix in matrices(request).items():
        primary = sealed / matrix["primary"]
        record = measure(primary, sealed / matrix["shadow"],
                         {role: root / f"{role}.{label}.f32le" for role in VARIANTS}, matrix["shape"], matrix["logits"])
        record["controls"] = {}
        for name in controls(request):
            if applies(name, matrix):
                path = root / f"{name}.{label}.f32le"
                record["controls"][name] = dict(grade(primary, path, matrix["shape"], record["limits"], record["top"]),
                                                changed=difference(primary, path))
        result["matrices"][label] = record
    for name in controls(request):
        result["controls"][name] = judge(name, {label: record["controls"][name]
                                                for label, record in result["matrices"].items() if name in record["controls"]})
    return result


def units(datasets):
    """The v1 training granularity: each logit row, factor (an update as its delta) and scalar."""
    spec = training.spec
    initial = spec.initial_values()
    for key in spec.layout():
        parts = [data[key] for data in datasets]
        if key.endswith((".logits", ".base")):
            for start in range(0, len(parts[0]), spec.VOCAB):
                yield f"{key}[{start // spec.VOCAB}]", False, [part[start:start + spec.VOCAB] for part in parts]
        elif len(parts[0]) <= spec.GROUP:
            for index, values in enumerate(zip(*parts, strict=True)):
                yield f"{key}[{index}]", True, list(values)
        else:
            if ".updated." in key:
                old = training.unpack(initial[key.split(".updated.")[1]])
                parts = [[value - start for value, start in zip(part, old, strict=True)] for part in parts]
            yield key, False, parts


def training_bounds(primary, scalar, errors):
    floor = training.spec.CALIBRATION["fp32_floor"]
    if scalar:
        return [max(floor * max(1, abs(primary)), errors[0][0] + max(error[0] for error in errors))]
    limits = combine(errors[0], errors[1:])
    rounding = floor * max(map(abs, primary))
    return [max(rounding, limits[0]), max(rounding, limits[1]), max(floor**2, limits[2])]


def unit_errors(a, b, scalar):
    return [abs(a - b)] if scalar else list(quant.distances(a, b)[0])


def measure_training(primary, shadow, variants):
    result = {}
    for key, scalar, (a, b, *rows) in units([primary, shadow, *variants.values()]):
        errors = [unit_errors(row, b, scalar) for row in (a, *rows)]
        result[key] = dict(errors=dict(zip(("v0", *variants), errors, strict=True)),
                           limits=dict(v1=training_bounds(a, scalar, errors[:1]), v2=training_bounds(a, scalar, errors)))
    return result


def grade_training(primary, actual, limits):
    result = {}
    for key, scalar, (a, b) in units([primary, actual]):
        try:
            errors = unit_errors(a, b, scalar)
        except ValueError:  # A zero row has no direction. v1 rejects it as well.
            errors = None
        record = dict(errors=errors)
        for version, limit in limits[key]["limits"].items():
            record[version] = dict(accepted=errors is not None and (scalar or errors[2] < 1)
                                   and all(x <= bound for x, bound in zip(errors, limit, strict=True)))
        result[key] = record
    return result


def judge_training(name, graded, limits, structural):
    """Split one training control into units judged by a limit and structural failures."""
    judged, structural = {}, dict(structural)
    for key, record in graded.items():
        errors = record["errors"]
        if errors is None:
            structural[key] = "zero-norm row: cosine distance is undefined"
            continue
        judged[key] = {version: dict(accepted=all(x <= bound for x, bound in zip(errors, limit, strict=True)))
                       for version, limit in limits[key]["limits"].items()}
        if judged[key]["v2"]["accepted"] and not record["v2"]["accepted"]:
            structural[key] = "cosine distance of one or more, which no limit can accept"
    return judge(name, judged, structural)


def training_report(sealed, root, incomplete):
    primary, shadow = (training.decode((sealed / f"{role}.f32le").read_bytes()) for role in training.spec.ROLES)
    manifest = training.document((sealed / "manifest.json").read_bytes())
    job, actions = manifest["contract"], manifest["actions"]

    def read(role):
        return training.decode((root / f"{role}.f32le").read_bytes())

    def changed(data):
        return {key: sum(map(float.__ne__, data[key], primary[key])) for key in primary}

    variants = {role: read(role) for role in VARIANTS}
    for data in variants.values():
        training.check_math(data, job, actions)
    limits = measure_training(primary, shadow, variants)
    result = dict(units=limits, changed={role: changed(data) for role, data in variants.items()},
                  control_units={}, controls={})
    for name in controls(dict(kind="training")):
        data, reasons = read(name), incomplete.get(name, {})
        # The child zero-fills an objective that stopped. Those bytes are not measurements.
        blank = {key.split(".")[0] for key in data} - {key.split(".")[0] for key, values in data.items() if any(values)}
        if blank != set(reasons):
            raise ValueError(f"{name} does not declare exactly its missing objectives")
        structural = {objective: "missing: " + reason for objective, reason in reasons.items()}
        graded = {key: record for key, record in grade_training(primary, data, limits).items() if key.split(".")[0] not in blank}
        try:
            training.check_math(data, job, actions)
        except ValueError as error:
            structural["arithmetic"] = "the unchanged scalar recomputation rejects this output: " + str(error)
        result["control_units"][name] = graded
        result["changed"][name] = {key: None if key.split(".")[0] in blank else count for key, count in changed(data).items()}
        result["controls"][name] = judge_training(name, graded, limits, structural)
    return result


def compute_report(request, sealed, root, incomplete):
    if request["kind"] == "training":
        value = training_report(sealed, root, incomplete)
        changed = {role: sum(value["changed"][role].values()) for role in VARIANTS}
    else:
        value = forward_report(request, sealed, root)
        changed = {role: sum(record["changed"][role] for record in value["matrices"].values()) for role in VARIANTS}
    idle = [role for role, count in changed.items() if not count]
    if idle:
        raise ValueError(f"accumulation order had no effect in {', '.join(idle)}; these variants measure nothing")
    failed = [name for name, control in value["controls"].items() if control["verdict"] == "method-rejected"]
    reference = " ".join(request[key] for key in ("kind", "build", "mode"))
    outcome = (f"METHOD FAILED for {reference}: the v2 limits do not reject {', '.join(failed)}. Do not use these limits."
               if failed else f"The v2 limits for {reference} reject every required control.")
    return dict(schema=SCHEMA, **value, total_changed=changed, notes=notes(request),
                accepted=not failed, failed_controls=failed, outcome=outcome)


def check_tree(root, request):
    rows = inventory(request)
    sizes = {}
    for path in root.iterdir():
        if (path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.is_file()
                or path.stat().st_nlink != 1):
            raise ValueError("unsafe reference variant entry")
        sizes[path.name] = path.stat().st_size
    if (set(sizes) != set(rows) | METADATA or any(sizes[name] != size for name, size in rows.items())
            or sum(sizes[name] for name in METADATA) > MAX_METADATA or sum(sizes.values()) > MAX_BYTES[request["kind"]]):
        raise ValueError("unexpected or incomplete reference variant artifact")
    return rows


def sealed_digests(request, sealed):
    """Bytes the V0 rerun had to reproduce."""
    if request["kind"] == "training":
        return {"bf16.f32le": quant.file_digest(sealed / "bf16.f32le")}
    return {matrix["primary"]: quant.file_digest(sealed / matrix["primary"]) for matrix in matrices(request).values()}


def verify_directory(root, coordinate, references, *, accepted=True):
    """Authenticate the run and recompute every limit and control from raw rows.

    references: {name: (coordinate, verified directory, receipt SHA-256)}.
    Native output is never an input here.
    """
    from scripts.ci import glimmer_variants as controller

    receipt = quant.read_json(root / "receipt.json")
    request = receipt["plan"]["request"]
    source = receipt["plan"]["source"]
    controller.exact_request(request, coordinate["source_sha"])
    tree = subprocess.check_output(["git", "rev-parse", coordinate["source_sha"] + "^{tree}"], cwd=bf16.ROOT, text=True).strip()
    if source != dict(revision=coordinate["source_sha"], tree=tree) or receipt["plan"] != controller.document(request, source):
        raise ValueError("reference variant plan or source changed")
    if request["references"] != {name: item[0] for name, item in references.items()}:
        raise ValueError("reference variants bind a different sealed reference")
    rows = check_tree(root, request)
    sealed = references[request["kind"]][1]
    child, device = (quant.read_json(root / name) for name in ("child.json", "device.json"))
    if child != dict(schema=SCHEMA, request=request, v0=sealed_digests(request, sealed), incomplete=child["incomplete"]):
        raise ValueError("variant run did not reproduce the sealed BF16 primary")
    if (request["kind"] != "training" and child["incomplete"] != {}) or not set(child["incomplete"]) <= set(controls(request)):
        raise ValueError("incomplete reference variant")
    report = compute_report(request, sealed, root, child["incomplete"])
    expected = dict(schema=SCHEMA, plan=receipt["plan"], plan_sha256=hashlib.sha256(canonical(receipt["plan"])).hexdigest(),
                    run_id=coordinate["run_id"], run_attempt=coordinate["run_attempt"],
                    **{key: report[key] for key in VERDICT},
                    references={name: item[2] for name, item in references.items()}, device=device,
                    argv=receipt["argv"], supervision=receipt["supervision"],
                    files={name: quant.file_digest(root / name) for name in sorted({*rows, *METADATA} - {"receipt.json"})})
    if receipt != expected or type(receipt["accepted"]) is not bool:
        raise ValueError("reference variant receipt identity, references or files differ")
    controller.verify_execution(receipt["plan"], device, receipt["supervision"], receipt["argv"])
    if not quant.equivalent(quant.read_json(root / "report.json"), report):
        raise ValueError("published limits differ from the raw variant rows")
    if accepted and report["accepted"] is not True:
        raise ValueError("v2 accepted a required must-reject control. " + report["outcome"])
    return dict(request=request, report=report, root=root, coordinate=coordinate, receipt_sha256=quant.file_digest(root / "receipt.json"),
                files=receipt["files"])


def recheck(bound):
    """The verified bytes stayed in place during a native run."""
    if (quant.file_digest(bound["root"] / "receipt.json") != bound["receipt_sha256"]
            or any(quant.file_digest(bound["root"] / name) != sha for name, sha in bound["files"].items())):
        raise ValueError("v2 limits changed during the native proof")


def requested(request, component=None):
    """The v2 limits a native request names, or None for the v1 default."""
    if FIELD not in request:
        return None
    if component is not None:
        raise ValueError("diagnostic selections do not take v2 limits")
    validate_coordinate(request[FIELD])
    return request[FIELD]


def verify_ancestry(source, native):
    """A consumer accepts a producer commit whose equations and route it still contains."""
    if not all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) for sha in (source, native)):
        raise ValueError("reference variants require exact source revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native], cwd=bf16.ROOT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", source, native, "--", *CLOSURE], cwd=bf16.ROOT, check=True)


def plan_sources(request, native_sha):
    """Extra native plan sources. Refuses v2 limits from an unrelated producer commit."""
    coordinate = requested(request)
    if coordinate is None:
        return ()
    verify_ancestry(coordinate["source_sha"], native_sha)
    return SOURCES


def require_bound(request, bound):
    if (bound is None) != (requested(request) is None) or bound is not None and bound["coordinate"] != request[FIELD]:
        raise ValueError("the native proof needs exactly the v2 limits its request names")


def validate_coordinate(value):
    fields = {"source_sha", "run_id", "run_attempt", "artifact_id", "artifact_sha256"}
    if (not isinstance(value, dict) or set(value) != fields
            or any(type(value[k]) is not int or not 0 < value[k] < 2**63 for k in ("run_id", "run_attempt", "artifact_id"))
            or not isinstance(value["source_sha"], str) or not re.fullmatch("[0-9a-f]{40}", value["source_sha"])
            or not isinstance(value["artifact_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", value["artifact_sha256"])):
        raise ValueError("v2 limits require an exact run, source and artifact coordinate")


def download(artifact_id, path, cap):
    request = urllib.request.Request(f"https://api.github.com/repos/SceneWorks/inference/actions/artifacts/{artifact_id}/zip")
    # Do not send the Actions token on the signed archive redirect.
    request.add_unredirected_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
    size, sha = 0, hashlib.sha256()
    with urllib.request.urlopen(request, timeout=180) as response, path.open("xb") as output:
        while chunk := response.read(MIB):
            size += len(chunk)
            if size > cap:
                raise ValueError("oversized reference variant transfer")
            sha.update(chunk)
            output.write(chunk)
    return sha.hexdigest()


def fetch(coordinate, root, kind, build, mode, references, native_sha):
    """Transfer the explicitly named v2 limits for one native proof."""
    from scripts.ci import glimmer_variants as controller

    validate_coordinate(coordinate)
    verify_ancestry(coordinate["source_sha"], native_sha)
    source, run, attempt, aid = (coordinate[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    actual, meta = bf16.api(f"runs/{run}/attempts/{attempt}"), bf16.api(f"artifacts/{aid}")
    if ((actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"], actual["status"],
         actual["conclusion"]) != (run, attempt, source, "workflow_dispatch", controller.CALLER, "completed", "success")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference" or meta["id"] != aid
            or meta["expired"] is not False or meta["workflow_run"]["id"] != run or meta["workflow_run"]["head_sha"] != source
            or meta["name"] != f"{controller.SELECTION}-{source}-{run}-{attempt}"
            or meta["digest"] != "sha256:" + coordinate["artifact_sha256"]):
        raise ValueError("v2 limits do not come from the exact successful manual run")
    request = dict(kind=kind, build=build, mode=mode)
    names, cap = set(inventory(request)) | METADATA, MAX_BYTES[kind]
    archive_path = root.with_name(root.name + ".zip")
    try:
        if download(aid, archive_path, cap) != coordinate["artifact_sha256"]:
            raise ValueError("v2 limits archive digest mismatch")
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            if (set(archive.namelist()) != names or len(entries) != len(names)
                    or sum(entry.file_size for entry in entries) > cap):
                raise ValueError("unexpected v2 limits archive contents")
            root.mkdir()
            for entry in entries:
                (root / entry.filename).write_bytes(archive.read(entry))
    finally:
        archive_path.unlink(missing_ok=True)
    bound = verify_directory(root, coordinate, references)
    if any(bound["request"][key] != value for key, value in request.items()):
        raise ValueError("v2 limits were made for another reference")
    return bound


def native_rows(bound, label, observed, sealed, baselines, forced):
    """Grade one authenticated native matrix with v1 and v2. The fidelity metrics stay as in v1."""
    matrix, record = matrices(bound["request"])[label], bound["report"]["matrices"][label]
    primary = sealed / matrix["primary"]
    result = grade(primary, observed, matrix["shape"], record["limits"], record["top"])
    v2, errors = result["v2"], result["errors"]
    value = dict(errors=dict(zip(quant.METRICS, errors, strict=True)),
                 limits=dict(zip(quant.METRICS, v2["limits"], strict=True)), stable_top_ids=v2["stable_top_ids"], versions=result)
    for name, baseline in baselines.items():
        if baseline is not None:
            value[name] = quant.analyze_matrix(observed, sealed / matrix["shadow"], matrix["shape"], baseline, forced)[3]
    return value


def native_training(bound, sealed, data):
    """Grade the authenticated native training tensors with v1 and v2. The arithmetic checks stay."""
    recheck(bound)
    manifest = training.document((sealed / "manifest.json").read_bytes())
    actual = training.decode(data)
    training.check_math(actual, manifest["contract"], manifest["actions"])
    primary = training.decode((sealed / "bf16.f32le").read_bytes())
    graded = grade_training(primary, actual, bound["report"]["units"])
    return dict(native_sha256=training.sha(data), limits_receipt_sha256=bound["receipt_sha256"],
                limits_rejected=require_native(graded), comparisons=graded)


def require_native(versions):
    """Report both outcomes, then let v2 decide."""
    rejected = {version: [key for key, value in versions.items() if not value[version]["accepted"]] for version in ("v1", "v2")}
    print(json.dumps(dict(limits=SCHEMA, compared=len(versions), rejected=rejected,
                          first={key: versions[key] for key in rejected["v2"][:4]})), flush=True)
    if rejected["v2"]:
        raise ValueError(f"native output exceeds the v2 limits: {', '.join(rejected['v2'][:8])}")
    return rejected
