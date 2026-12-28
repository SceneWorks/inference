"""Full vs static-Candle schedule on frozen independent text cases. Never an acceptance route."""
import hashlib
import io
import math
import zipfile

from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci.glimmer_nvfp4_schedule import static_first
from scripts.ci.sensenova_loop_assets import digest

SCHEMA = "glimmer-static-schedule-diagnostic-v1"
Q8 = dict(source_sha="5f0d71480ea49515ab3dafd0852c673e16a7c143", run_id=51310186123, run_attempt=1,
          artifact_id=17653910369, artifact_sha256="64a29cc9e190ed53ab9f46311fc8346158306ec664616af79fcb28643cde87b1")
Q8_RECEIPT = "0880ade5d92677ab1398e180a6434703becb316e9861a65d2782f57555ab289c"
NATIVE_SOURCE = "3714524b6634c081b9bc4e8733bf07886282a118"
# Bind only the preserved, unaccepted native.json from each failed attempt.
NATIVE = {
    "bf16": (51312923270, "00ce9c8d330107ae11e4010e638c8ed01f38a4235d6343810d96a6e5653e0542"),
    "candle_q8": (51312923254, "0c8fd3226b6e25fe530af27772a1939d0bc504d31c2039efeb2884f11980fdf6"),
}
PASSES = ("full", "matched")
TAGS = ("primary", "shadow")


def cases(build):
    selected = {"bf16": ["tool"], "candle_q8": ["short", "window", "tool"]}[build]
    by_name = {case["name"]: case for case in raw.cases()}
    return [by_name[name] for name in selected]


def geometry(case):
    prompt, forced = len(case["input_ids"]), len(case["forced_ids"])
    expected = {"tool": (724, 5), "short": (156, 5), "window": (2361, 6)}
    if (case["media"] or (prompt, forced) != expected[case["name"]]
            or case["position_ids"] != list(range(prompt + forced))):
        raise ValueError("wrong static diagnostic input geometry")
    chunks = [min(256, prompt - start) for start in range(0, prompt, 256)] + [1] * forced
    return dict(name=case["name"], chunks=chunks, head_rows=[1] * (forced + 1),
                local_first=[static_first(sum(chunks[:i+1]), 2048) for i in range(len(chunks))])


def request(source, policy, build):
    from scripts.ci import glimmer_q8_diagnostic as q8

    if not isinstance(build, str) or build not in NATIVE:
        raise ValueError("unsupported static schedule diagnostic")
    req = q8.request(source, policy)
    if build == "bf16":
        req.update(build=build, mode="native-bf16kv")
    else:
        for key in ("adapter_origin", "adapter_digest", "adapted_bf16_reference"):
            del req[key]
        req["quant_reference"] = dict(Q8)
    return dict(req, diagnostic=SCHEMA, cases=[geometry(c) for c in cases(build)])


def inventory(build):
    return {"execution.json"} | {
        f"{phase}.{case['name']}.{key}.{tag}.f32le"
        for case in cases(build) for key in raw.matrix_shapes(case)
        for phase in PASSES for tag in TAGS
    }


def compare(left, right, shape):
    if any(p.stat().st_size != 4 * math.prod(shape) for p in (left, right)):
        raise ValueError("wrong schedule matrix shape")
    result = []
    with left.open("rb") as a, right.open("rb") as b:
        for _ in range(shape[0]):
            x, y = raw.row(a, shape[1]), raw.row(b, shape[1])
            metrics, _, _ = raw.distances(x, y)
            i = max(range(len(x)), key=lambda k: abs(x[k] - y[k]))
            result.append(dict(zip(raw.METRICS, metrics, strict=True), channel=i, left=x[i], right=y[i],
                               changed=sum(p != q for p, q in zip(x, y, strict=True))))
    return result


def verify_device(doc, supervision, device):
    from scripts.ci import glimmer_q8_diagnostic as q8, glimmer_quant_native as native

    native.verify_supervision(doc, supervision, [q8.CHILD])
    policy, model, adapter = doc["policy"], doc["model"], doc["adapter"]
    expected = dict(uuid=policy["cudaDeviceUuid"], ordinal=0, visible=1, torch="2.11.0+cu130",
                    tf32=False, deterministic=True, reduced_bf16=False, mode=doc["request"]["mode"],
                    tensor_count=model["tensor_count"], live_tensor_bytes=model["live_tensor_bytes"],
                    adapter_tensor_count=adapter["tensor_count"] if adapter else 0,
                    adapter_live_tensor_bytes=adapter["live_tensor_bytes"] if adapter else 0,
                    passes=[[phase, c["name"], tag] for phase in PASSES for c in cases(model["build"]) for tag in TAGS],
                    operator_witnesses=sorted(adapter["targets"]) if adapter else q8.PACKED)
    if not raw.equivalent({key: device[key] for key in expected}, expected):
        raise ValueError("wrong schedule device, arithmetic, passes or operands")
    if (not all(type(device[k]) is int for k in ("total_bytes", "loaded_bytes", "peak_allocated_bytes", "peak_reserved_bytes"))
            or not all(isinstance(device[k], str) and device[k] for k in ("name", "cuda"))
            or not (expected["live_tensor_bytes"] + expected["adapter_live_tensor_bytes"]
                    <= device["loaded_bytes"] <= device["peak_allocated_bytes"] <= device["peak_reserved_bytes"]
                    <= policy["childGpuCapBytes"] < device["total_bytes"])):
        raise ValueError("wrong CUDA memory witness")
    if adapter:
        if device["producer"] is not None:
            raise ValueError("foreign producer for adapted BF16")
    else:
        q8.adapter.fmt.quant.verify_q8_producer(device["producer"], doc["source"]["revision"], model)


def report(root, doc, run, attempt, supervision, base, anchor):
    from scripts.ci import glimmer_q8_diagnostic as q8

    req = doc["request"]
    build = req["build"]
    entries = list(root.iterdir())
    if (any(p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1 for p in entries)
            or {p.name for p in entries} - {"diagnostic.json"} != inventory(build)
            or sum(p.stat().st_size for p in entries) > raw.MAX_BYTES):
        raise ValueError("invalid schedule inventory")
    device = raw.read_json(root / "execution.json")
    verify_device(doc, supervision, device)
    if build == "bf16":
        anchors = q8.anchors(base, anchor)
    else:
        sha = raw.verify_directory(anchor, Q8["source_sha"], Q8["run_id"], 1, base, consumer=req["source_sha"])
        if sha != Q8_RECEIPT:
            raise ValueError("wrong independent W8A16 receipt")
        anchors = dict(bf16=q8.ANCHORS["bf16"], quant=sha)
    matrices = {}
    for case in cases(build):
        for key, shape in raw.matrix_shapes(case).items():
            label = f"{case['name']}.{key}"
            full = [root / f"full.{label}.{tag}.f32le" for tag in TAGS]
            limits = raw.analyze_matrix(*full, shape)[0]
            record = dict(shape=shape, original_limits=limits)
            for tag, original in zip(TAGS, full, strict=True):
                name = f"{label}.{tag}.f32le"
                if digest(original) != digest(anchor / name):
                    raise ValueError("full teacher differs from independent anchor: " + name)
                matched = root / f"matched.{name}"
                record[tag] = dict(full=digest(original), matched=digest(matched), rows=compare(original, matched, shape))
            matrices[label] = record
    return dict(schema=SCHEMA, diagnostic_only=True, accepted=False, run_id=run, run_attempt=attempt, plan=doc,
                plan_sha256=q8.quant.plan_sha256(doc), anchors=anchors, execution=device, supervision=supervision,
                matrices=matrices, decisions=dict(accepted=False, full_anchor_exact=True))


def compare_native(root, native, req, run, attempt, base, anchor):
    """Offline only. Authenticate the independent rows before comparing either schedule to failed raw captures."""
    from scripts.ci import glimmer_q8_diagnostic as q8

    if req.get("diagnostic") != SCHEMA:
        raise ValueError("requires an exact schedule diagnostic request")
    receipt = q8.verify_directory(root, req, req["source_sha"], run, attempt, base, anchor)
    build = req["build"]
    native_run, expected = NATIVE[build]
    path = native / "native.json"
    if digest(path) != expected:
        raise ValueError("wrong unaccepted native diagnostic")
    observed = raw.read_json(path)
    if observed["source"]["revision"] != NATIVE_SOURCE or observed["request"]["mode"] != req["mode"]:
        raise ValueError("wrong native revision or mode")
    records = {}
    for label, matrix in raw.read_json(root / "diagnostic.json")["matrices"].items():
        name = ("target." if build == "bf16" else "") + label + ".native.f32le"
        path = native / name
        if observed["rows"][name] != dict(shape=matrix["shape"], sha256=digest(path)):
            raise ValueError("unaccepted native raw differs: " + name)
        records[label] = dict(original_limits=matrix["original_limits"])
        for phase in PASSES:
            records[label][phase] = {tag: compare(root / f"{phase}.{label}.{tag}.f32le", path, matrix["shape"])
                                      for tag in TAGS}
    return dict(accepted=False, diagnostic_only=True, receipt_sha256=receipt, native_run=native_run,
                native_source=NATIVE_SOURCE, native_sha256=expected, matrices=records)


def fetch_and_compare(coordinate, root, native, req, base, anchor):
    """Authenticate the exact manual run and archive, then replay from retained raw matrices."""
    from scripts.ci import glimmer_q8_diagnostic as q8

    q8.adapter.validate_coordinate(coordinate)
    source, run, attempt, aid = (coordinate[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    if req.get("diagnostic") != SCHEMA or source != req["source_sha"]:
        raise ValueError("requires an exact schedule diagnostic request")
    q8.plan(req, source)
    actual = q8.bf16.api(f"runs/{run}/attempts/{attempt}")
    meta = q8.bf16.api(f"artifacts/{aid}")
    if ((actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"],
         actual["status"], actual["conclusion"]) != (run, attempt, source, "workflow_dispatch",
                                                    q8.adapter.CALLER, "completed", "success")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference"
            or meta["id"] != aid or meta["expired"] is not False
            or meta["workflow_run"]["id"] != run or meta["workflow_run"]["head_sha"] != source
            or meta["name"] != f"{q8.NAME}-{source}-{run}-{attempt}"
            or meta["digest"] != "sha256:" + coordinate["artifact_sha256"]):
        raise ValueError("wrong diagnostic Actions provenance")
    data = q8.bf16.api(f"artifacts/{aid}/zip", archive=True)
    if hashlib.sha256(data).hexdigest() != coordinate["artifact_sha256"]:
        raise ValueError("wrong diagnostic archive hash")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = inventory(req["build"]) | {"diagnostic.json"}
        if (set(archive.namelist()) != names or len(archive.infolist()) != len(names)
                or sum(f.file_size for f in archive.infolist()) > raw.MAX_BYTES):
            raise ValueError("unexpected diagnostic archive")
        root.mkdir()
        for name in names:
            (root / name).write_bytes(archive.read(name))
    return compare_native(root, native, req, run, attempt, base, anchor)
