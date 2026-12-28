"""Fail-closed quantized oracle artifact and independent comparison protocol."""
from __future__ import annotations

from array import array
import hashlib
import heapq
import io
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from scripts.ci import glimmer_quant_reference_formats as fmt
from scripts.ci import glimmer_reference_artifact as bf16_artifact

MAX_BYTES = 192 * 1024**2
HISTORY = "scripts/ci/glimmer_quant_history.py"
SCHEMA = "glimmer-quant-reference-v1"
METRICS = ("max_abs", "rmse", "cosine_distance")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate quantized reference JSON member")
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def cases():
    return read_json(fmt.DATA / "reference_inputs.json")


def matrix_shapes(case):
    n = 1 + len(case["forced_ids"])
    result = {"logits": [n, 202048]}
    if case["media"]:
        result["projection"] = [sum(b-a for x in case["media"] for a, b in x["token_ranges"]), 6656]
    result.update({f"tap{layer}": [n, 6656] for layer in fmt.TAP_LAYERS})
    return result


def inventory():
    names = {"receipt.json", "manifest.json", "device.json"}
    for case in cases():
        for key in matrix_shapes(case):
            for precision in ("primary", "shadow"):
                names.add(f"{case['name']}.{key}.{precision}.f32le")
    return names


def row(stream, width):
    data = array("f")
    data.fromfile(stream, width)
    if sys.byteorder != "little":
        data.byteswap()
    if len(data) != width or not all(math.isfinite(v) for v in data):
        raise ValueError("short or nonfinite independent output row")
    return data


def distances(a, b):
    aa, bb = math.fsum(x*x for x in a), math.fsum(y*y for y in b)
    if aa <= 0 or bb <= 0:
        raise ValueError("undefined independent row norm")
    delta = [x-y for x, y in zip(a, b, strict=True)]
    sq = math.fsum(d*d for d in delta)
    maximum = max(abs(d) for d in delta)
    cos = min(2., max(0., 1 - math.fsum(x*y for x, y in zip(a, b, strict=True)) / math.sqrt(aa*bb)))
    return (maximum, math.sqrt(sq / len(a)), cos), math.sqrt(sq / aa), maximum / max(abs(x) for x in a)


def distribution(a, b, forced=None):
    def logsumexp(values):
        maximum = max(values)
        return maximum + math.log(math.fsum(math.exp(v - maximum) for v in values))
    la, lb = logsumexp(a), logsumexp(b)
    kl, js = [], []
    for x, y in zip(a, b, strict=True):
        lp, lq = x - la, y - lb
        p, q = math.exp(lp), math.exp(lq)
        if p > 0:
            kl.append(p * (lp - lq))
        if p + q > 0:
            lm = math.log((p + q) * .5)
            js.append(.5 * ((p * (lp - lm) if p else 0.) + (q * (lq - lm) if q else 0.)))
    top = lambda values: set(heapq.nlargest(5, range(len(values)), key=lambda i: (values[i], -i)))
    nll = (lb - b[forced]) - (la - a[forced]) if forced is not None else None
    return max(0., math.fsum(kl)), max(0., math.fsum(js)), len(top(a) & top(b)) / 5, nll


def analyze_matrix(primary, shadow, shape, bf16=None, forced=None):
    expected = 4 * math.prod(shape)
    for path in [primary, shadow, *([bf16] if bf16 is not None else [])]:
        if path.stat().st_size != expected:
            raise ValueError("wrong independent matrix byte length")
    errors = [0.] * 3
    relative_rmse = relative_abs = cross_cos = 0.
    kl, js, top5, nll = [], [], [], []
    top_ids, margins = [], []
    with primary.open("rb") as a, shadow.open("rb") as b:
        cross = bf16.open("rb") if bf16 is not None else None
        try:
            for i in range(shape[0]):
                p, s = row(a, shape[1]), row(b, shape[1])
                metrics, _, _ = distances(p, s)
                errors = [max(x, y) for x, y in zip(errors, metrics, strict=True)]
                if forced is not None:
                    first, second = heapq.nlargest(2, range(len(p)), key=lambda k: (p[k], -k))
                    top_ids.append(first)
                    margins.append(p[first] - p[second])
                if cross is not None:
                    original = row(cross, shape[1])
                    metrics, rr, ra = distances(original, p)
                    relative_rmse = max(relative_rmse, rr)
                    relative_abs = max(relative_abs, ra)
                    cross_cos = max(cross_cos, metrics[2])
                    if forced is not None:
                        d, j, overlap, n = distribution(original, p, forced[i] if i < len(forced) else None)
                        kl.append(d)
                        js.append(j)
                        top5.append(overlap)
                        if n is not None:
                            nll.append(n)
        finally:
            if cross is not None:
                cross.close()
    limits = {key: error * fmt.CALIBRATION[key + "_factor"] for key, error in zip(METRICS, errors, strict=True)}
    fidelity = None
    if bf16 is not None:
        fidelity = dict(max_relative_rmse=relative_rmse, max_relative_abs=relative_abs, max_cosine_distance=cross_cos)
        if forced is not None:
            fidelity.update(max_case_mean_kl_nats=math.fsum(kl)/len(kl), max_case_mean_js_nats=math.fsum(js)/len(js),
                            mean_top5_overlap=math.fsum(top5)/len(top5),
                            max_case_mean_nll_increase_nats=math.fsum(nll)/len(nll))
    return limits, top_ids, margins, fidelity


def matrix_record(root, case, key, shape, bf16_root):
    name = case["name"]
    primary = root / f"{name}.{key}.primary.f32le"
    shadow = root / f"{name}.{key}.shadow.f32le"
    other = None if key.startswith("tap") else bf16_root / f"{name}.{key}.bf16.f32le"
    limits, ids, margins, fidelity = analyze_matrix(primary, shadow, shape, other,
                                                     case["forced_ids"] if key == "logits" else None)
    entry = dict(file=primary.name, sha256=file_digest(primary), shape=shape, dtype="f32le",
                 shadow=dict(file=shadow.name, sha256=file_digest(shadow)), limits=limits)
    if fidelity is not None:
        entry["bf16_fidelity"] = fidelity
    if key == "logits":
        entry.update(top_ids=ids, margins=margins)
    return entry


def verify_native_rows(observed, root, case, key, shape, bf16_root):
    """Compare actual source-bound native output rows after artifact verification.

    The calling native proof still owns device, source, input and output
    attribution. Recompute limits from the independent rows, never candidate values.
    """
    if not isinstance(case, dict):
        raise ValueError("native output must name an exact frozen reference case")
    matching = [frozen for frozen in cases() if frozen["name"] == case.get("name")]
    if len(matching) != 1 or fmt.canonical(case) != fmt.canonical(matching[0]):
        raise ValueError("native output does not match the exact frozen reference case")
    case, = matching
    shapes = matrix_shapes(case)
    if not isinstance(key, str) or key not in shapes:
        raise ValueError("native output key is not a frozen reference matrix")
    if (not isinstance(shape, (list, tuple)) or any(type(n) is not int for n in shape)
            or list(shape) != shapes[key]):
        raise ValueError("native output shape does not match the frozen reference matrix")
    shape = shapes[key]
    name = case["name"]
    primary = root / f"{name}.{key}.primary.f32le"
    shadow = root / f"{name}.{key}.shadow.f32le"
    forced = case["forced_ids"] if key == "logits" else None
    record = matrix_record(root, case, key, shape, bf16_root)
    limits = record["limits"]
    if observed.stat().st_size != 4 * math.prod(shape):
        raise ValueError("native output has wrong tensor byte length")
    maxima = [0.] * len(METRICS)
    stable = 0
    with observed.open("rb") as native, primary.open("rb") as independent:
        for i in range(shape[0]):
            native_values, expected = row(native, shape[1]), row(independent, shape[1])
            distances_, _, _ = distances(expected, native_values)
            for metric, value in zip(METRICS, distances_, strict=True):
                if value > limits[metric]:
                    raise ValueError(f"{name}.{key} native row {i}: {metric} {value} > {limits[metric]}")
            maxima = [max(a, b) for a, b in zip(maxima, distances_, strict=True)]
            if forced is not None and record["margins"][i] > 2 * limits["max_abs"]:
                best = max(range(shape[1]), key=lambda j: (native_values[j], -j))
                if best != record["top_ids"][i]:
                    raise ValueError(f"{name} native stable top ID mismatch on row {i}")
                stable += 1
    baseline = None if key.startswith("tap") else bf16_root / f"{name}.{key}.bf16.f32le"
    _, _, _, cross = analyze_matrix(observed, shadow, shape, baseline, forced)
    return dict(errors=dict(zip(METRICS, maxima, strict=True)), limits=limits, stable_top_ids=stable,
                bf16_fidelity=cross)


def fidelity_decision(build, rows):
    if not build.endswith("_q8"):
        return dict(method="report-only-separate-QAD-checkpoint", limits=None, passed=None)
    passed = all(value <= fmt.Q8_FIDELITY[key] for case in rows
                 for matrix in matrix_shapes(case) if "bf16_fidelity" in case[matrix]
                 for key, value in case[matrix]["bf16_fidelity"].items() if key in fmt.Q8_FIDELITY)
    return dict(method="q8-fidelity-to-exact-BF16-v1", limits=fmt.Q8_FIDELITY, passed=passed)


def source_metadata():
    geometry = read_json(fmt.DATA / "geometry.json")
    return dict(vllm=geometry["vllm"], sglang=geometry["sglang"],
                geometry_sha256=file_digest(fmt.DATA / "geometry.json"),
                inputs_sha256=file_digest(fmt.DATA / "reference_inputs.json"),
                template_sha256=fmt.SOURCE_SIDECARS["chat_template.jinja"],
                tokenizer_sha256=geometry["publisher"]["bf16"]["sha256"]["tokenizer.json"])


def equivalent(a, b):
    # Preserve exact structural/hash identity. Only allow harmless last-bit
    # libm differences when recomputing floating metadata on another host.
    if isinstance(b, float):
        return type(a) in (float, int) and math.isfinite(a) and math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(equivalent(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def verify_directory(root, source, run_id, attempt, bf16_root, *, consumer=None):
    from scripts.ci import glimmer_quant_reference as controller

    actual = set()
    size = 0
    for p in root.iterdir():
        if p.is_symlink() or getattr(p, "is_junction", lambda: False)() or not p.is_file() or p.stat().st_nlink != 1:
            raise ValueError("unsafe quantized reference entry")
        actual.add(p.name)
        size += p.stat().st_size
    if actual != inventory() or size > MAX_BYTES:
        raise ValueError("unexpected or incomplete quantized reference artifact")
    receipt = read_json(root / "receipt.json")
    request = receipt["request"]
    controller.exact_request(request, source)
    policy = controller.policy_for(request["policy"])
    files, model = controller.closure(request["build"])
    # A producer always checks its own complete current closure. Only
    # consumers carry this reader in their separately sealed source plans.
    if consumer is not None:
        from scripts.ci import glimmer_quant_history as history
        if source in history.HISTORY:
            coordinate = dict(source_sha=source, run_id=run_id, run_attempt=attempt)
            files = history.verify_ancestry(coordinate, request["build"], request["mode"], consumer, files)
            if file_digest(root / "receipt.json") != history.HISTORY[source][request["build"], request["mode"]][1]:
                raise ValueError("wrong historical quantized reference receipt")
    ref = request["bf16_reference"]
    bf16_sha = bf16_artifact.verify_directory(bf16_root, ref["source_sha"], ref["run_id"], ref["run_attempt"])
    device = read_json(root / "device.json")
    expected = dict(source_sha=source, run_id=run_id, run_attempt=attempt, model=model,
                    reference_files=files, reference_script_sha256=files[controller.SCRIPT],
                    manifest_sha256=file_digest(root / "manifest.json"), policy=policy,
                    bf16_receipt_sha256=bf16_sha, device=device, caller_route=controller.route_identity(source, files))
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("quantized reference receipt identity differs")
    controller.verify_execution(device, receipt["supervision"], model, request["policy"])
    cap = device.get("compute_capability")
    if (not isinstance(cap, list) or len(cap) != 2 or any(type(x) is not int or x < 0 for x in cap)
            or (request["build"] == "nvfp4" and cap < [12, 0])):
        raise ValueError("missing or incorrect quantized reference device capability")
    witness = fmt.operator_expected(request["build"])
    if not equivalent(device["operator_witnesses"], witness):
        raise ValueError("missing or altered quantized operator witnesses")
    manifest = read_json(root / "manifest.json")
    expected_conditions = dict(source_sha=source, dtype="bfloat16", shadow_dtype="float32",
                               build=request["build"], mode=request["mode"], torch="2.11.0+cu130",
                               device="cuda:0", device_uuid=policy["cudaDeviceUuid"], tf32=False, teacher_forced=True,
                               query_tile=128, output_row_tile=1024, reference_script_sha256=files[controller.SCRIPT])
    for key, value in dict(schema=SCHEMA, model=model, request=request, sources=source_metadata(),
                           bf16_receipt_sha256=bf16_sha, calibration=fmt.CALIBRATION,
                           conditions=expected_conditions, operator_witnesses=witness).items():
        if not equivalent(manifest.get(key), value):
            raise ValueError(f"wrong quantized reference manifest {key}")
    bits = manifest["nvfp4_scalar_bits"]
    if request["build"] == "nvfp4":
        names = {k for k, (dtype, _) in fmt.expected_headers("nvfp4").items() if dtype == "F32"}
        if not isinstance(bits, dict) or set(bits) != names or any(not re.fullmatch("[0-9a-f]{8}", b) for b in bits.values()):
            raise ValueError("missing NVFP4 scalar bit inventory")
        import struct
        values = [struct.unpack("<f", bytes.fromhex(b))[0] for b in bits.values()]
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("invalid NVFP4 scalar bit evidence")
        for layer in range(52):
            prefix = f"model.language_model.layers.{layer}"
            for module, parts, suffix in [("self_attn", "q k v gate".split(), "weight_scale_2"),
                                          ("mlp", ["gate", "up"], "weight_scale_2"),
                                          ("mlp", ["gate", "up"], "input_scale")]:
                if len({bits[f"{prefix}.{module}.{part}_proj.{suffix}"] for part in parts}) != 1:
                    raise ValueError("inconsistent fused NVFP4 scalar evidence")
    elif bits != {}:
        raise ValueError("foreign NVFP4 scalar bit evidence")
    producer = manifest["q8_producer_identity"]
    if request["build"] in ("mlx_q8", "candle_q8"):
        fmt.verify_q8_producer(producer, source, model)
    elif producer is not None:
        raise ValueError("foreign Q8 producer metadata")
    recomputed = []
    for observed, case in zip(manifest["cases"], cases(), strict=True):
        expected = dict(case)
        for key, shape in matrix_shapes(case).items():
            expected[key] = matrix_record(root, case, key, shape, bf16_root)
        if not equivalent(observed, expected):
            raise ValueError(f"altered quantized reference rows or limits: {case['name']}")
        recomputed.append(expected)
    if not equivalent(manifest["bf16_fidelity_decision"], fidelity_decision(request["build"], recomputed)):
        raise ValueError("quantized model fidelity decision changed")
    return file_digest(root / "receipt.json")


def fetch(ref, root, bf16_root, build, mode, native_sha):
    """For later exact native proof routes, authenticate one immutable manual oracle run."""
    from scripts.ci import glimmer_quant_reference as controller
    expected_fields = {"source_sha", "run_id", "run_attempt", "artifact_id", "artifact_sha256"}
    if (not isinstance(ref, dict) or set(ref) != expected_fields
            or any(type(ref[k]) is not int or not 0 < ref[k] < 2**63 for k in ("run_id", "run_attempt", "artifact_id"))
            or not re.fullmatch("[0-9a-f]{40}", ref["source_sha"])
            or not re.fullmatch("[0-9a-f]{40}", native_sha)
            or not re.fullmatch("[0-9a-f]{64}", ref["artifact_sha256"])):
        raise ValueError("quantized reference requires exact run, source and artifact coordinates")
    source, aid = ref["source_sha"], ref["artifact_id"]
    from scripts.ci import glimmer_quant_history as history
    if source == history.CANDLE_SOURCE and (aid, ref["artifact_sha256"]) != history.CANDLE_ARCHIVE:
        raise ValueError("wrong Candle W8A16 reference archive")
    run_id, attempt = ref["run_id"], ref["run_attempt"]
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native_sha], cwd=fmt.ROOT, check=True)
    actual = bf16_artifact.api(f"runs/{run_id}/attempts/{attempt}")
    meta = bf16_artifact.api(f"artifacts/{aid}")
    if ((actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"], actual["status"], actual["conclusion"])
            != (run_id, attempt, source, "workflow_dispatch", controller.CALLER_WORKFLOW, "completed", "success")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference"
            or meta["id"] != aid or meta["expired"] is not False
            or meta["workflow_run"]["id"] != run_id or meta["workflow_run"]["head_sha"] != source
            or meta["name"] != f"glimmer-quant-reference-{source}-{run_id}-{attempt}"
            or meta["digest"] != "sha256:" + ref["artifact_sha256"]):
        raise ValueError("quantized artifact does not belong to exact successful manual run")
    data = bf16_artifact.api(f"artifacts/{aid}/zip", archive=True)
    if hashlib.sha256(data).hexdigest() != ref["artifact_sha256"]:
        raise ValueError("quantized Actions archive digest mismatch")
    root.mkdir()
    names = inventory()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if (set(archive.namelist()) != names or len(entries) != len(names)
                or sum(entry.file_size for entry in entries) > MAX_BYTES):
            raise ValueError("unexpected quantized archive contents")
        for member in entries:
            (root / member.filename).write_bytes(archive.read(member))
    receipt = read_json(root / "receipt.json")
    if (receipt["request"]["build"], receipt["request"]["mode"]) != (build, mode):
        raise ValueError("wrong explicit quantized reference build or execution mode")
    return verify_directory(root, source, run_id, attempt, bf16_root, consumer=native_sha)
