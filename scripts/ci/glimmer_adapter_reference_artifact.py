"""Independent adapted Glimmer rows and exact native comparison protocol."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile

from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_quant_reference_artifact as quant
from scripts.ci import glimmer_reference_artifact as bf16

SCHEMA = "glimmer-adapter-reference-v1"
MAX_BYTES = 192 * 1024**2
METRICS = quant.METRICS
cases = quant.cases
matrix_shapes = quant.matrix_shapes


def witness_file(target, plane):
    return f"witness.{target}.{plane}.f32le"


def inventory():
    return quant.inventory() | {witness_file(target, plane) for target, planes in fmt.witness_shapes().items() for plane in planes}


def base_file(request, base_root, case, key):
    if request["build"] == "bf16":
        return None if key.startswith("tap") else base_root / f"{case['name']}.{key}.bf16.f32le"
    return base_root / f"{case['name']}.{key}.primary.f32le"


def matrix_record(root, request, case, key, shape, base_root, adapted_bf16_root):
    label = f"{case['name']}.{key}"
    primary, shadow = (root / f"{label}.{precision}.f32le" for precision in ("primary", "shadow"))
    forced = case["forced_ids"] if key == "logits" else None
    limits, ids, margins, delta = quant.analyze_matrix(primary, shadow, shape, base_file(request, base_root, case, key), forced)
    entry = dict(file=primary.name, sha256=quant.file_digest(primary), shape=shape, dtype="f32le",
                 shadow=dict(file=shadow.name, sha256=quant.file_digest(shadow)), limits=limits)
    if delta is not None:
        entry["unadapted_delta"] = delta
    if adapted_bf16_root is not None:
        _, _, _, cross = quant.analyze_matrix(primary, shadow, shape, adapted_bf16_root / primary.name, forced)
        entry["adapted_bf16_fidelity"] = cross
    if key == "logits":
        entry.update(top_ids=ids, margins=margins)
    return entry


def decisions(request, matrices):
    changed = max(item["logits"]["unadapted_delta"]["max_relative_abs"] for item in matrices)
    if not changed > 0:
        raise ValueError("pinned PEFT fixture made no actual adapted logit change")
    fidelity = None
    if request["build"].endswith("_q8"):
        # Retain the case and matrix for every failed limit in the controller's
        # bounded stderr tail. The failed run never publishes an accepted receipt.
        failures = {}
        for item in matrices:
            for matrix in matrix_shapes(item):
                values = item[matrix]["adapted_bf16_fidelity"]
                for key, limit in fmt.Q8_FIDELITY.items():
                    if key in values and not values[key] <= limit:
                        value = values[key]
                        group = failures.setdefault(key, dict(limit=limit, observed={}))
                        group["observed"][f"{item['name']}.{matrix}"] = value if math.isfinite(value) else str(value)
        if failures:
            detail = json.dumps(failures, sort_keys=True, separators=(",", ":"), allow_nan=False)
            raise ValueError(f"adapted Q8 fidelity to exact independently adapted BF16 failed {detail}")
        fidelity = True
    return dict(actual_unadapted_logit_delta=changed,
                adapted_bf16_fidelity=dict(method="same-origin-adapted-q8-v1" if fidelity is not None else "not-applicable",
                                           limits=fmt.Q8_FIDELITY if fidelity is not None else None, passed=fidelity))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def round_bf16(value):
    bits, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def gamma(n):
    u = fmt.CALIBRATION["fp32_unit_roundoff"]
    return n*u/(1-n*u)


def verify_witnesses(root, adapter, fixture_path):
    path = fixture_path / "adapter_model.safetensors"
    if quant.file_digest(path) != adapter["sha256"][path.name]:
        raise ValueError("adapter factor payload changed")
    factors = fmt.factor_payloads(path)
    report = {}
    for target, planes in fmt.witness_shapes().items():
        slot = adapter["targets"][target]
        vectors, entries = {}, {}
        for plane, shape in planes.items():
            path = root / witness_file(target, plane)
            if path.stat().st_size != 4*math.prod(shape):
                raise ValueError("wrong real adapter witness dimensions")
            with path.open("rb") as stream:
                vectors[plane] = quant.row(stream, shape[1])
            entries[plane] = dict(file=path.name, shape=shape, sha256=quant.file_digest(path))
        a, b = factors[slot["a_key"]], factors[slot["b_key"]]
        inputs, outputs, rank = slot["in_features"], slot["out_features"], slot["rank"]
        x = vectors["input"]
        # Recompute two FP32 GEMMs with fsum and a conservative forward
        # error bound from actual absolute products (including input rounding).
        if not all(round_bf16(v) == v for v in x):
            raise ValueError("primary adapter witness did not retain BF16 original layer input")
        middle, errors = [], []
        for i in range(rank):
            products = [weight * value for weight, value in zip(a[i*inputs:(i+1)*inputs], x, strict=True)]
            middle.append(math.fsum(products))
            errors.append(gamma(inputs+1)*math.fsum(abs(v) for v in products))
        max_error, changed = 0., 0
        for j, (base, residual, adapted) in enumerate(zip(vectors["base"], vectors["residual"], vectors["adapted"], strict=True)):
            weights = b[j*rank:(j+1)*rank]
            products = [w*v for w,v in zip(weights,middle,strict=True)]
            error_sum = math.fsum(abs(w)*error for w,error in zip(weights,errors,strict=True))
            expected = math.fsum(products)*slot["scale"]
            bound = (error_sum + gamma(rank+2)*(math.fsum(abs(v) for v in products)+error_sum))*abs(slot["scale"])
            error = abs(residual-expected)
            if error > bound + 2**-126 or round_bf16(base) != base or round_bf16(f32(base+residual)) != adapted:
                raise ValueError("wrong actual original-input residual or single-rounded PEFT output: " + target)
            max_error = max(max_error, error)
            changed += int(base != adapted)
        if not any(vectors["residual"]):
            raise ValueError("adapter target has identically zero residual: " + target)
        report[target] = dict(planes=entries, max_residual_error=max_error, changed_outputs=changed)
    return report


def reference_bindings(request, base_root, bf16_root, adapted_bf16_root):
    bref, ref = request["bf16_reference"], request["base_reference"]
    bf16_sha = bf16.verify_directory(bf16_root, bref["source_sha"], bref["run_id"], bref["run_attempt"])
    if request["build"] == "bf16":
        base_sha = bf16_sha
        if ref != bref or base_root.resolve() != bf16_root.resolve():
            raise ValueError("BF16 adapter needs its exact standalone base reference")
    else:
        base_sha = quant.verify_directory(base_root, ref["source_sha"], ref["run_id"], ref["run_attempt"], bf16_root,
                                          consumer=request["source_sha"])
        receipt = quant.read_json(base_root / "receipt.json")
        if (receipt["request"]["build"], receipt["request"]["mode"], receipt["request"]["bf16_reference"]) != (
                request["build"], request["mode"], bref):
            raise ValueError("unadapted quantized reference does not bind the same stored build and mode")
        if request["build"].endswith("_q8") and quant.read_json(base_root / "manifest.json")["bf16_fidelity_decision"]["passed"] is not True:
            raise ValueError("unadapted Q8 fidelity was not accepted")
    adapted_sha = None
    coordinate = request["adapted_bf16_reference"]
    if coordinate is not None:
        if adapted_bf16_root is None:
            raise ValueError("missing independently adapted BF16 reference")
        adapted_sha = verify_directory(adapted_bf16_root, coordinate["source_sha"], coordinate["run_id"], coordinate["run_attempt"], bf16_root, bf16_root, None)
        adapted = quant.read_json(adapted_bf16_root / "receipt.json")
        if (adapted["request"]["build"], adapted["request"]["adapter_origin"], adapted["request"]["adapter_digest"],
                adapted["request"]["bf16_reference"]) != ("bf16", "bf16", request["adapter_digest"], bref):
            raise ValueError("Q8 fidelity reference has a different adapted BF16 identity")
    elif adapted_bf16_root is not None:
        raise ValueError("foreign adapted BF16 artifact supplied to non-Q8 proof")
    return dict(bf16_receipt_sha256=bf16_sha, base_receipt_sha256=base_sha, adapted_bf16_receipt_sha256=adapted_sha)


def verify_directory(root, source, run_id, attempt, base_root, bf16_root, adapted_bf16_root):
    from scripts.ci import glimmer_adapter_reference as controller
    actual = set()
    size = 0
    for path in root.iterdir():
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("unsafe adapted reference output entry")
        actual.add(path.name)
        size += path.stat().st_size
    if actual != inventory() or size > MAX_BYTES:
        raise ValueError("unexpected or incomplete adapter reference artifact")
    receipt = quant.read_json(root / "receipt.json")
    if source == controller.replay.CANDLE_SOURCE and quant.file_digest(root / "receipt.json") != controller.replay.CANDLE_RECEIPTS["adapter"]:
        raise ValueError("wrong historical Candle W8A16 adapter receipt")
    request = receipt["request"]
    policy = controller.exact_request(request, source)
    files, model, adapter = controller.closure(request)
    files = controller.replay.receipt_files("adapter", files, source, run_id, attempt, request)
    bindings = reference_bindings(request, base_root, bf16_root, adapted_bf16_root)
    device = quant.read_json(root / "device.json")
    expected = dict(source_sha=source, run_id=run_id, run_attempt=attempt, request=request, policy=policy, model=model, adapter=adapter,
                    reference_files=files, manifest_sha256=quant.file_digest(root / "manifest.json"), device=device, **bindings)
    if set(receipt) != set(expected) | {"supervision"} or any(receipt.get(k) != v for k,v in expected.items()):
        raise ValueError("adapter reference receipt source, model, factors, policy or artifact differs")
    controller.verify_execution(device, receipt["supervision"], model, adapter, request["policy"])
    manifest = quant.read_json(root / "manifest.json")
    conditions = dict(source_sha=source, dtype="bfloat16", shadow_dtype="float32", torch="2.11.0+cu130", device="cuda:0",
                      device_uuid=policy["cudaDeviceUuid"], tf32=False, teacher_forced=True, query_tile=128, output_row_tile=1024,
                      reference_script_sha256=files[controller.CHILD])
    fields = dict(schema=SCHEMA, request=request, model=model, adapter=adapter, sources=quant.source_metadata(),
                  calibration=fmt.CALIBRATION, conditions=conditions, **bindings)
    if set(manifest) != set(fields) | {"cases", "witnesses", "decisions", "q8_producer_identity", "nvfp4_scalar_bits"} or any(not quant.equivalent(manifest.get(k),v) for k,v in fields.items()):
        raise ValueError("adapter reference manifest identity changed")
    producer = manifest["q8_producer_identity"]
    if request["build"].endswith("_q8"):
        fmt.quant.verify_q8_producer(producer, source, model)
    elif producer is not None:
        raise ValueError("foreign Q8 producer on adapter reference")
    scalar_bits = manifest["nvfp4_scalar_bits"]
    if request["build"] == "nvfp4":
        base = quant.read_json(base_root / "manifest.json")
        if scalar_bits != base["nvfp4_scalar_bits"]:
            raise ValueError("adapted NVFP4 calibrated multipliers differ from same unadapted source")
    elif scalar_bits != {}:
        raise ValueError("foreign NVFP4 scalar witness")
    computed = []
    for observed, case in zip(manifest["cases"], cases(), strict=True):
        expected_case = dict(case)
        for key, shape in matrix_shapes(case).items():
            expected_case[key] = matrix_record(root, request, case, key, shape, base_root, adapted_bf16_root)
        if not quant.equivalent(observed, expected_case):
            raise ValueError("altered independent adapted rows or error limits")
        computed.append(expected_case)
    if (not quant.equivalent(manifest["witnesses"], verify_witnesses(root, adapter, fmt.DATA / "peft" / adapter["origin"]))
            or not quant.equivalent(manifest["decisions"], decisions(request, computed))):
        raise ValueError("altered adapter residual or fidelity evidence")
    return quant.file_digest(root / "receipt.json")


def verify_native_rows(observed, root, request, case, key, shape, base_root, adapted_bf16_root):
    """Native caller authenticates the oracle first. Candidate rows cannot choose limits."""
    matching = [c for c in cases() if isinstance(case, dict) and c["name"] == case.get("name")]
    if (quant.read_json(root / "manifest.json")["request"] != request or len(matching) != 1
            or fmt.quant.canonical(case) != fmt.quant.canonical(matching[0]) or not isinstance(shape, (list, tuple))
            or any(type(dim) is not int for dim in shape) or list(shape) != matrix_shapes(case).get(key)):
        raise ValueError("native output requires exact frozen adapted reference case, matrix and shape")
    record = matrix_record(root, request, case, key, shape, base_root, adapted_bf16_root)
    if observed.stat().st_size != 4*math.prod(shape):
        raise ValueError("wrong native adapted output bytes")
    primary = root / record["file"]
    errors, stable = [0.]*3, 0
    with observed.open("rb") as candidate, primary.open("rb") as reference:
        for i in range(shape[0]):
            actual, target = quant.row(candidate, shape[1]), quant.row(reference, shape[1])
            metrics, _, _ = quant.distances(target, actual)
            if any(metric > record["limits"][name] for name, metric in zip(METRICS,metrics,strict=True)):
                raise ValueError("native adapted numerical row exceeds independent bound")
            errors = [max(a,b) for a,b in zip(errors,metrics,strict=True)]
            if key == "logits" and record["margins"][i] > 2*record["limits"]["max_abs"]:
                if max(range(shape[1]),key=lambda j:(actual[j],-j)) != record["top_ids"][i]:
                    raise ValueError("native adapted stable top token differs")
                stable += 1
    delta_base = base_file(request, base_root, case, key)
    shadow = root / record["shadow"]["file"]
    forced = case["forced_ids"] if key == "logits" else None
    _, _, _, delta = quant.analyze_matrix(observed, shadow, shape, delta_base, forced)
    result = dict(errors=dict(zip(METRICS,errors,strict=True)), limits=record["limits"], stable_top_ids=stable)
    if delta is not None:
        result["unadapted_delta"] = delta
    if adapted_bf16_root is not None:
        _, _, _, fidelity = quant.analyze_matrix(observed, shadow, shape, adapted_bf16_root / primary.name, forced)
        if any(value > fmt.Q8_FIDELITY[name] for name,value in fidelity.items() if name in fmt.Q8_FIDELITY):
            raise ValueError("native adapted Q8 fidelity to same adapted BF16 failed")
        result["adapted_bf16_fidelity"] = fidelity
    return result


def fetch(coordinate, root, base_root, bf16_root, adapted_bf16_root, native_sha, expected_pairing):
    from scripts.ci import glimmer_adapter_reference as controller
    controller.validate_coordinate(coordinate)
    source, run, attempt, aid = (coordinate[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    if source == controller.replay.CANDLE_SOURCE and (aid, coordinate["artifact_sha256"]) != controller.replay.CANDLE_ARCHIVES["adapter"]:
        raise ValueError("wrong historical Candle W8A16 adapter archive")
    controller.verify_ancestor(source, native_sha)
    actual = bf16.api(f"runs/{run}/attempts/{attempt}")
    meta = bf16.api(f"artifacts/{aid}")
    if ((actual["id"],actual["run_attempt"],actual["head_sha"],actual["event"],actual["path"],actual["status"],actual["conclusion"])
            != (run,attempt,source,"workflow_dispatch",controller.CALLER,"completed","success")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference" or meta["id"] != aid
            or meta["expired"] is not False or meta["workflow_run"]["id"] != run or meta["workflow_run"]["head_sha"] != source
            or meta["name"] != f"glimmer-adapter-reference-{source}-{run}-{attempt}"
            or meta["digest"] != "sha256:"+coordinate["artifact_sha256"]):
        raise ValueError("adapter artifact does not bind the exact successful manual reference run")
    data = bf16.api(f"artifacts/{aid}/zip", archive=True)
    if hashlib.sha256(data).hexdigest() != coordinate["artifact_sha256"]:
        raise ValueError("adapter reference archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if set(archive.namelist()) != inventory() or len(entries) != len(inventory()) or sum(item.file_size for item in entries) > MAX_BYTES:
            raise ValueError("unexpected or oversized adapter reference archive")
        root.mkdir()
        for item in entries:
            (root / item.filename).write_bytes(archive.read(item))
    receipt = quant.read_json(root / "receipt.json")
    if tuple(receipt["request"][k] for k in ("build", "mode", "adapter_origin", "adapter_digest")) != expected_pairing:
        raise ValueError("adapter reference differs from the selected exact build, mode, origin and digest")
    return verify_directory(root, source, run, attempt, base_root, bf16_root, adapted_bf16_root)
