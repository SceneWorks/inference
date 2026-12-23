"""Authenticate independent DFlash2 outputs and their exact native comparison contract."""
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
import struct
import sys
import zipfile

from scripts.ci import glimmer_draft_reference_formats as fmt
from scripts.ci import glimmer_quant_reference_formats as quant_fmt
from scripts.ci.glimmer_quant_reference_artifact import file_digest, read_json, row
from scripts.ci import glimmer_reference_artifact as bf16_artifact
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, shared_owned_completion
from scripts.media_campaign_supervisor import canonical, validate_admission

SCHEMA = "glimmer-draft-reference-v1"
MAX_BYTES = 160 * 1024**2


def input_contract():
    return dict(taps="deterministic_body_only", tap_formula=fmt.TAP_FORMULA, tap_layers=list(fmt.TAPS),
                raw_target_embedding=True, raw_target_head=True, target_input_normalization=False,
                target_logit_multiplier=False, target_logit_softcap=False, model_sources=fmt.PUBLISHER_SOURCES,
                draft_dtype="bfloat16", packed_activation="W4A16", context_dtype="bfloat16",
                context_window=fmt.WINDOW, block_size=fmt.BLOCK, mask=fmt.MASK, causal=False,
                selector_rank=fmt.RANK, selector_top_k=fmt.TOPK, denominator_floor=fmt.DENOMINATOR_FLOOR,
                actual_selector_axis_limits=fmt.SELECTOR_AXIS_LIMIT,
                candidate_tie_rule="descending unary then ascending token ID; stored ascending token ID",
                score_order="row, previous-candidate-index, candidate-index")


def matrix_file(case, key):
    if case not in fmt.CASES or key not in fmt.matrix_shapes(case):
        raise ValueError("unknown draft case or witness")
    return f"{case['name']}.{key}.{'i32le' if key == 'candidate_ids' else 'f32le'}"


def inventory():
    return {"receipt.json", "manifest.json", "device.json"} | {
        matrix_file(case, key) for case in fmt.CASES for key in fmt.matrix_shapes(case)}


def candidate_rows(path, shape):
    with path.open("rb") as stream:
        for _ in range(shape[0]):
            values = array("i")
            if values.itemsize != 4:
                raise ValueError("candidate ID requires 32-bit integer")
            values.fromfile(stream, shape[1])
            if sys.byteorder != "little":
                values.byteswap()
            if list(values) != sorted(set(values)) or any(not 0 <= token < fmt.VOCAB for token in values):
                raise ValueError("invalid candidate row")
            yield list(values)
        if stream.read(1):
            raise ValueError("extra candidate rows")


def case_record(root, case):
    shapes = fmt.matrix_shapes(case)
    matrices = {}
    for key, shape in shapes.items():
        path = root / matrix_file(case, key)
        if path.stat().st_size != 4 * math.prod(shape):
            raise ValueError(f"incorrect DFlash2 matrix extent: {key}")
        if key != "candidate_ids":
            with path.open("rb") as stream:
                for _ in range(shape[0]):
                    row(stream, shape[1])
        matrices[key] = dict(file=path.name, dtype="i32le" if key == "candidate_ids" else "f32le",
                             shape=shape, sha256=file_digest(path), limits=fmt.limits_for(key))
    # The selector vocabulary and candidate-axis order are themselves evidence.
    # Recompute top-K solely from the archived independent raw logits.
    gaps = []
    with (root / matrix_file(case, "raw_logits")).open("rb") as logits:
        for candidates in candidate_rows(root / matrix_file(case, "candidate_ids"), shapes["candidate_ids"]):
            values = row(logits, fmt.VOCAB)
            top = heapq.nlargest(fmt.TOPK + 1, range(fmt.VOCAB), key=lambda i: (values[i], -i))
            if candidates != sorted(top[:-1]):
                raise ValueError("candidate IDs differ from independent raw target-head top-K")
            gaps.append(values[top[-2]] - values[top[-1]])
    return dict(case=case, context_witness_positions=fmt.context_positions(case),
                block_tokens=[case["anchor"]] + [fmt.MASK] * (case["block_rows"] - 1),
                cutoff_margins=gaps, matrices=matrices)


def target_geometry(build):
    header = quant_fmt.expand(build) if build == "bf16" else quant_fmt.expected_headers(build)
    return {name: info for name, info in header.items() if name.startswith(("model.language_model.embed_tokens.", "lm_head."))}


def verify_execution(device, supervision, request, draft, policy):
    uuid = policy["cudaDeviceUuid"]
    claim, process = supervision["device_claim"], supervision["process"]
    completed = process["owned_completion"]
    if (claim["device_uuid"] != uuid or type(claim["physical_index"]) is not int or claim["physical_index"] != REGISTERED_CUDA_CARDS[uuid]
            or claim["lease_released"] is not True or claim["post_execution_verified"] is not True
            or not shared_owned_completion(claim) or claim["owned_execution_completion"] != completed
            or completed["scope"] != "supervisor-owned-windows-job" or completed["root_returncode"] != 0
            or completed["root_pid"] != process["pid"] or process["returncode"] != 0):
        raise ValueError("draft proof lacks completed owned CUDA execution and released GPU lease")
    admission = validate_admission(process["admission"], policy_sha256=fmt.sha(canonical(policy)))
    fields = ("backend", "cudaDeviceUuid", "childGpuCapBytes", "gpuFreeReserveBytes", "childFootprintCapBytes",
              "hostFreeReserveBytes", "deadlineSeconds")
    if any(admission.get(key) != policy[key] for key in fields):
        raise ValueError("draft admission differs from exact selected policy")
    gpu_peak, host_peak = process["peak_gpu_bytes"], process["peak_host_bytes"]
    if (type(host_peak) is not int or not 0 < host_peak <= policy["childFootprintCapBytes"]
            or process["host_free_at_launch"] != admission["hostAvailableBytes"]
            or process["gpu_free_at_launch"] != admission["gpuAvailableBytes"]
            or (gpu_peak is not None and (type(gpu_peak) is not int or not 0 < gpu_peak <= policy["childGpuCapBytes"]))):
        raise ValueError("draft proof lacks valid host and device memory observations")
    host = [s for s in process["samples"] if s.get("phase") == "process-sample"]
    global_samples = [s for s in process["samples"] if s.get("phase") == "cuda-global-used-upper-bound-sample"]
    if (not host or any(type(s["peak_bytes"]) is not int or not 0 <= s["peak_bytes"] <= host_peak for s in host)
            or (gpu_peak is None and not global_samples)
            or any(s["cudaDeviceUuid"] != uuid or type(s["gpuFreeBytes"]) is not int
                   or s["gpuFreeBytes"] < policy["gpuFreeReserveBytes"] or type(s["childGlobalUsedGrowthBytes"]) is not int
                   or not 0 <= s["childGlobalUsedGrowthBytes"] <= policy["childGpuCapBytes"]
                   or type(s["globalUsedUpperBoundBytes"]) is not int or s["globalUsedUpperBoundBytes"] < 0 for s in global_samples)):
        raise ValueError("draft proof lacks bounded watchdog samples")
    expected_target = target_geometry(request["build"])
    target_bytes = sum(math.prod(shape) * quant_fmt.WIDTH[dtype] for dtype, shape in expected_target.values())
    if (device["uuid"] != uuid or type(device["ordinal"]) is not int or device["ordinal"] != 0
            or type(device["visible"]) is not int or device["visible"] != 1
            or device["torch"] != "2.11.0+cu130" or device["tf32"] is not False
            or not isinstance(device["name"], str) or not device["name"] or not device["cuda"]
            or device["completed_cases"] != [case["name"] for case in fmt.CASES]
            or device["draft_keys"] != sorted(fmt.expected_draft(request["draft_tier"]))
            or device["target_keys"] != sorted(expected_target)
            or device["draft_live_tensor_bytes"] != draft["live_tensor_bytes"] or device["target_live_tensor_bytes"] != target_bytes):
        raise ValueError("draft proof lacks physical device or complete actual operand/case evidence")
    sizes = [device[k] for k in ("allocated_after_load_bytes", "peak_allocated_bytes", "peak_reserved_bytes", "total_bytes")]
    if (any(type(n) is not int for n in sizes) or not 0 < target_bytes + draft["live_tensor_bytes"] <= sizes[0]
            <= sizes[1] <= sizes[2] <= min(sizes[3], policy["childGpuCapBytes"])):
        raise ValueError("draft reference CUDA allocator receipt is inconsistent")


def verify_directory(root, source, run_id, attempt, request):
    from scripts.ci import glimmer_draft_reference as ctrl
    ctrl.exact_request(request, source)
    files, target, draft, _ = ctrl.closure(request["build"], request["draft_tier"])
    files = ctrl.replay.receipt_files("draft", files, source, run_id, attempt, request)
    names = inventory()
    if {p.name for p in root.iterdir()} != names or any(not (root / name).is_file() or (root / name).is_symlink() for name in names):
        raise ValueError("unexpected draft reference directory inventory")
    if sum((root / name).stat().st_size for name in names) > MAX_BYTES:
        raise ValueError("draft reference exceeds bounded archive size")
    receipt = read_json(root / "receipt.json")
    if source == ctrl.replay.CANDLE_SOURCE and file_digest(root / "receipt.json") != ctrl.replay.CANDLE_RECEIPTS["draft"]:
        raise ValueError("wrong historical Candle W8A16 draft receipt")
    device = read_json(root / "device.json")
    expected = dict(source_sha=source, run_id=run_id, run_attempt=attempt, request=request,
                    reference_files=files, caller_route=dict(workflow=ctrl.CALLER_WORKFLOW, profile=ctrl.SELECTION,
                        source_sha=source, fragment_sha256=files[ctrl.ROUTE_KEY]),
                    manifest_sha256=file_digest(root / "manifest.json"), policy=ctrl.POLICIES[request["policy"]],
                    device=device, target=target, draft=draft)
    if {k: v for k, v in receipt.items() if k != "supervision"} != expected:
        raise ValueError("draft reference receipt identity, scope or closure changed")
    verify_execution(device, receipt["supervision"], request, draft, expected["policy"])
    manifest = read_json(root / "manifest.json")
    producer = manifest.get("q8_producer_identity")
    if request["build"] in ("mlx_q8", "candle_q8"):
        quant_fmt.verify_q8_producer(producer, source, target)
    elif producer is not None:
        raise ValueError("foreign Q8 producer identity")
    recomputed = dict(schema=SCHEMA, request=request, target=target, draft=draft, inputs=input_contract(),
                      cases=[case_record(root, case) for case in fmt.CASES], numeric_limits=fmt.LIMITS,
                      q8_producer_identity=producer, reference_script_sha256=files[ctrl.SCRIPT])
    if manifest != recomputed:
        raise ValueError("draft reference manifest output matrices, source or frozen policy changed")
    return file_digest(root / "receipt.json")


def fetch(ref, root, native_sha, backend, build, mode, tier):
    """Bind the archive to a successful manual run and enforce its unchanged closure."""
    from scripts.ci import glimmer_draft_reference as ctrl
    fmt.exact_pair(backend, build, mode, tier)
    fields = {"source_sha", "run_id", "run_attempt", "artifact_id", "artifact_sha256"}
    if (not isinstance(ref, dict) or set(ref) != fields
            or any(type(ref[k]) is not int or not 0 < ref[k] < 2**63 for k in ("run_id", "run_attempt", "artifact_id"))
            or any(not isinstance(s, str) or not re.fullmatch("[0-9a-f]{40}", s) for s in (ref["source_sha"], native_sha))
            or not isinstance(ref["artifact_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", ref["artifact_sha256"])):
        raise ValueError("draft reference requires exact run, attempt, source and archive coordinates")
    source, run_id, attempt, aid = (ref[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    if source == ctrl.replay.CANDLE_SOURCE and (aid, ref["artifact_sha256"]) != ctrl.replay.CANDLE_ARCHIVES["draft"]:
        raise ValueError("wrong historical Candle W8A16 draft archive")
    ctrl.repository_identity(native_sha)
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native_sha], cwd=fmt.ROOT, check=True)
    actual = bf16_artifact.api(f"runs/{run_id}/attempts/{attempt}")
    meta = bf16_artifact.api(f"artifacts/{aid}")
    if ((actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"], actual["status"], actual["conclusion"])
            != (run_id, attempt, source, "workflow_dispatch", ctrl.CALLER_WORKFLOW, "completed", "success")
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference" or meta["id"] != aid
            or meta["expired"] is not False or meta["workflow_run"]["id"] != run_id
            or meta["workflow_run"]["head_sha"] != source or meta["name"] != f"{ctrl.SELECTION}-{source}-{run_id}-{attempt}"
            or meta["digest"] != "sha256:" + ref["artifact_sha256"]):
        raise ValueError("draft reference archive belongs to another run or source")
    data = bf16_artifact.api(f"artifacts/{aid}/zip", archive=True)
    if hashlib.sha256(data).hexdigest() != ref["artifact_sha256"] or len(data) > MAX_BYTES:
        raise ValueError("wrong draft reference archive digest or size")
    root.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        items = archive.infolist()
        names = inventory()
        if len(items) != len(names) or set(archive.namelist()) != names or sum(item.file_size for item in items) > MAX_BYTES:
            raise ValueError("unexpected draft reference archive contents")
        for item in items:
            (root / item.filename).write_bytes(archive.read(item))
    request = read_json(root / "receipt.json")["request"]
    if (request["backend"], request["build"], request["mode"], request["draft_tier"]) != (backend, build, mode, tier):
        raise ValueError("wrong native target variant or sealed original draft pairing")
    return verify_directory(root, source, run_id, attempt, request)


def compare_native_matrix(reference_path, native_path, shape, key):
    """Apply the frozen per-row numerical bounds to a native f32le witness."""
    limits = fmt.limits_for(key)
    if limits is None or any(path.stat().st_size != 4 * math.prod(shape) for path in (reference_path, native_path)):
        raise ValueError("invalid floating-point native witness")
    worst = {name: 0. for name in limits}
    with reference_path.open("rb") as reference, native_path.open("rb") as native:
        for _ in range(shape[0]):
            a, b = row(reference, shape[1]), row(native, shape[1])
            aa, bb = math.fsum(x*x for x in a), math.fsum(x*x for x in b)
            diff = [x-y for x, y in zip(a, b, strict=True)]
            rms = math.sqrt(math.fsum(x*x for x in diff) / len(a))
            cosine = (0. if aa == bb == 0. else 1. if aa == 0. or bb == 0. else
                      max(0., min(2., 1. - math.fsum(x*y for x, y in zip(a, b, strict=True)) / math.sqrt(aa*bb))))
            metrics = dict(relative_rmse=rms/max(fmt.DENOMINATOR_FLOOR, math.sqrt(aa/len(a))),
                           peak_relative_abs=max(map(abs, diff))/max(fmt.DENOMINATOR_FLOOR, max(map(abs, a))),
                           cosine_distance=cosine)
            worst = {name: max(worst[name], metrics[name]) for name in limits}
    if any(worst[name] > limits[name] for name in limits):
        raise ValueError(f"native DFlash2 {key} exceeds frozen numerical acceptance: {worst}")
    return worst


def compare_candidates(root, native_logits, native_candidates, case):
    """Allow only genuine raw-unary cutoff ties or numerically ambiguous membership."""
    shapes = fmt.matrix_shapes(case)
    primary = root / matrix_file(case, "raw_logits")
    canonical_ids = root / matrix_file(case, "candidate_ids")
    shape, candidate_shape = shapes["raw_logits"], shapes["candidate_ids"]
    compare_native_matrix(primary, native_logits, shape, "raw_logits")
    ambiguous = 0
    with primary.open("rb") as ref, native_logits.open("rb") as got:
        for expected, observed in zip(candidate_rows(canonical_ids, candidate_shape), candidate_rows(native_candidates, candidate_shape), strict=True):
            a, b = row(ref, shape[1]), row(got, shape[1])
            selected = set(observed)
            cutoff = min(b[i] for i in selected)
            if any(value > cutoff for i, value in enumerate(b) if i not in selected):
                raise ValueError("native selector did not choose raw-head top-K")
            removed, added = set(expected)-selected, selected-set(expected)
            if removed:
                error = max(abs(x-y) for x, y in zip(a, b, strict=True))
                if max(a[i] for i in removed) - min(a[i] for i in added) > 2 * error:
                    raise ValueError("native selector membership differs beyond observed raw-logit error")
                ambiguous += 1
    return ambiguous


class SelectorCodebooks:
    """Read bounded BF16 codebook rows from the exact original paired draft.

    Use as a context manager around all native case comparisons. The actual
    source file is hashed before reading any learned row and again on successful
    close, using the same stream. No expanded or repacked checkpoint is accepted.
    """

    def __init__(self, reference_root, draft_snapshot):
        receipt_path = reference_root / "receipt.json"
        receipt = read_json(receipt_path)
        tier = receipt["request"]["draft_tier"]
        model = fmt.pinned_draft(tier, read_json(fmt.ROOT / fmt.DRAFT_MANIFEST))
        if receipt["draft"] != model:
            raise ValueError("native selector needs the exact archived draft identity")
        self.receipt_sha256 = file_digest(receipt_path)
        self.model = model
        self.snapshot = Path(draft_snapshot)
        self.stream = None
        self.cache = {}

    def __enter__(self):
        fmt.check_draft_headers(self.snapshot, self.model)
        self.stream = (self.snapshot / "model.safetensors").open("rb", buffering=0)
        try:
            self.verify_bytes()
            self.stream.seek(0)
            size, = struct.unpack("<Q", self.stream.read(8))
            raw = self.stream.read(size)
            if size != self.model["header"]["size"] or fmt.sha(raw) != self.model["header"]["sha256"]:
                raise ValueError("original selector header changed after sealing")
            self.header = json.loads(raw)
            self.payload_start = 8 + size
            return self
        except BaseException:
            self.stream.close()
            self.stream = None
            raise

    def verify_bytes(self):
        self.stream.seek(0)
        if hashlib.file_digest(self.stream, "sha256").hexdigest() != self.model["sha256"]["model.safetensors"]:
            raise ValueError("original selector codebook source differs from pinned draft bytes")

    def require_reference(self, reference_root):
        if self.stream is None or self.receipt_sha256 != file_digest(reference_root / "receipt.json"):
            raise ValueError("actual selector validation requires open codebooks sealed to this reference receipt")

    def row(self, direction, token):
        if direction not in ("predecessor", "successor") or type(token) is not int or not 0 <= token < fmt.VOCAB:
            raise ValueError("invalid selector codebook row")
        key = (direction, token)
        if key not in self.cache:
            entry = self.header[f"candidate_selector.{direction}_codebook"]
            if entry["dtype"] != "BF16" or entry["shape"] != [fmt.VOCAB, fmt.RANK]:
                raise ValueError("wrong original selector codebook geometry")
            offset = self.payload_start + entry["data_offsets"][0] + token * fmt.RANK * 2
            self.stream.seek(offset)
            codes = struct.unpack(f"<{fmt.RANK}H", self.stream.read(fmt.RANK * 2))
            values = struct.unpack(f"<{fmt.RANK}f", struct.pack(f"<{fmt.RANK}I", *(code << 16 for code in codes)))
            if not all(math.isfinite(value) for value in values):
                raise ValueError("nonfinite original selector codebook")
            self.cache[key] = values
        return self.cache[key]

    def __exit__(self, error_type, error, traceback):
        try:
            if error_type is None:
                self.verify_bytes()
        finally:
            self.stream.close()
            self.stream = None
            self.cache.clear()


def actual_selector_files(case):
    return (f"{case['name']}.actual_selector_axes.json", f"{case['name']}.actual_selector_scores.f32le")


def compare_actual_selector(reference_root, native_root, case, books):
    """Independently check the actual native-ID table on both explicit score axes."""
    books.require_reference(reference_root)
    axes_name, scores_name = actual_selector_files(case)
    shapes = fmt.matrix_shapes(case)
    observed = list(candidate_rows(native_root / matrix_file(case, "candidate_ids"), shapes["candidate_ids"]))
    senders = [[case["anchor"]] * fmt.TOPK, *observed[:-1]]
    axes = read_json(native_root / axes_name)
    if (axes != dict(senders=senders, receivers=observed)
            or any(type(token) is not int for entries in axes.values() for ids in entries for token in ids)):
        raise ValueError("native actual selector axes differ from the anchor and observed preceding/current candidates")
    scores = native_root / scores_name
    if scores.stat().st_size != 4 * math.prod(shapes["selector_scores"]):
        raise ValueError("incorrect native actual selector table extent")
    peak = 0.
    tolerance = fmt.SELECTOR_AXIS_LIMIT
    with scores.open("rb") as actual, (native_root / matrix_file(case, "raw_logits")).open("rb") as logits, \
            (native_root / matrix_file(case, "selector_hidden")).open("rb") as hidden:
        for source_ids, destination_ids in zip(senders, observed, strict=True):
            h = row(hidden, fmt.RANK)
            unary = row(logits, fmt.VOCAB)
            table = row(actual, fmt.TOPK * fmt.TOPK)
            predecessors = [books.row("predecessor", token) for token in source_ids]
            successors = [books.row("successor", token) for token in destination_ids]
            for i, p in enumerate(predecessors):
                for j, s in enumerate(successors):
                    products = [a * b * c for a, b, c in zip(p, h, s, strict=True)]
                    u = unary[destination_ids[j]]
                    expected = u + math.fsum(products)
                    bound = tolerance["absolute_floor"] + tolerance["sum_abs_relative"] * (abs(u) + math.fsum(map(abs, products)))
                    error = abs(table[i * fmt.TOPK + j] - expected)
                    if not math.isfinite(expected) or not math.isfinite(bound) or error > bound:
                        raise ValueError("native actual selector score does not match the declared predecessor/candidate axes")
                    peak = max(peak, error / bound)
    return dict(rows=len(observed), score_axis_max_bound_fraction=peak)


def compare_native_case(reference_root, native_root, case_name, books):
    """Compare canonical numerical scores and independently validate the actual native table.

    Native score files include both the forced archived-candidate table and the
    actual selector output with its exact predecessor and successor ID axes.
    Missing or misordered actual score evidence is never a completed proof.
    """
    case, = [c for c in fmt.CASES if c["name"] == case_name]
    matrices = fmt.matrix_shapes(case)
    native_files = {matrix_file(case, name) for name in matrices} | set(actual_selector_files(case))
    actual = {p.name for p in native_root.iterdir() if p.name.startswith(case_name + ".")}
    if actual != native_files:
        raise ValueError("missing or foreign native DFlash2 witnesses")
    ambiguous = compare_candidates(reference_root, native_root / matrix_file(case, "raw_logits"),
                                   native_root / matrix_file(case, "candidate_ids"), case)
    metrics = {}
    for name, shape in matrices.items():
        if name != "candidate_ids":
            filename = matrix_file(case, name)
            metrics[name] = compare_native_matrix(reference_root / filename, native_root / filename, shape, name)
    actual_scores = compare_actual_selector(reference_root, native_root, case, books)
    return dict(case=case_name, ambiguous_candidate_rows=ambiguous, matrices=metrics, actual_selector=actual_scores)
