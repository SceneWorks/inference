"""Immutable SCAIL-2 plural fit campaign and accepted native measurements."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from scripts.ci import video_tier1_evidence as evidence, wddm_process_memory as wddm
from scripts.media_campaign_supervisor import validate_admission

GIB = 1024**3
MIB = 1024**2
SELECTION = "scail2-plural-fit"
PROTOCOL = SELECTION + "-v1"
CONTINUATION = "quiet-gpu0-2-to-5"
RECOVERED_SIX = {
    "run_id": "44935671433", "run_attempt": "1", "artifact_id": "14719969057",
    "inference_revision": "7f6c4cca3fc053030bd71f0bfce6886adb762eb6",
    "plan_sha256": "0bcc7e1047f960234f93ba23c04a2abfe99c2581287c4163224defe74e4751b7",
    "archive_sha256": "83985597d8d0cf2399b2311c1f1d737058cc1c1530b1a53fce6c79faee123969",
    "receipt_sha256": "750313a3cdb89dd4a0e4e49b31935949301b309fe9410f2bf0ce47cb4628575f",
}
# The original Candle campaign accepted 2–5 and produced RGB for six, but
# its six-reference measurement was rejected for missing WDDM telemetry.
CANDLE_SIX_RETRY = "candle-twin-six"
CANDLE_SIX_RETRY_OF = {
    "run_id": "46197060356", "run_attempt": "1", "artifact_id": "15286332977",
    "inference_revision": "d7f6cbabb41cccb1718d898dc7620248d168dffc",
    "plan_sha256": "62a1f9c693af7e4b2fe8e9d33f67ab16984fb2f1d13e4d6a4919e596dd00558c",
    "archive_sha256": "00cd66b88d1b79532ad28949c4d8ad61eb8392489cc863215fc22337e8a758f2",
    "receipt_sha256": "8ad25202a879d59fd8144589b808c150652fb0d4c3c54905d9b12a4c1c05db57",
}

GPU = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe"
GPU0 = "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0"
GPU0_PCI = "00000000:21:00.0"
CUDA_INDICES = {GPU: 1, GPU0: 0}
# Only GPU 0's PCI address is recorded; GPU 1's identity is bound by NVML, WDDM and the native
# ordinal agreeing on its observed address.
CUDA_PCI = {GPU0: GPU0_PCI}
# Request policies that name no card: the campaign runs on whichever registered card fits.
ANY_CARD = "most-free-registered-card"
SLOT = "SCAIL_PLURAL_Q4"


class Artifact:
    """One immutable published q4 tier: its Hub pin, the six members' sizes and SHA-256 content
    digests, config.json's Git blob id (the Hub's identity for the one non-LFS member) and the
    SceneWorks artifact inventory digest (scripts/hash-artifact-inventory.mjs over the q4 folder:
    `<name>\\0<bytes>\\0<sha256>\\n` per member in name order)."""

    def __init__(self, repository, revision, inventory, config_blob, files):
        self.repository, self.revision, self.inventory = repository, revision, inventory
        self.config_blob, self.files = config_blob, files

    def pin(self):
        return {"repository": self.repository, "revision": self.revision, "subfolder": "q4"}


# Each lane measures exactly the q4 artifact SceneWorks installs on that platform, so a witness's
# artifact_sha256 matches the weights the worker loads: macOS installs the MLX q4 tier;
# Windows/Linux CUDA install the Candle-native GGML twin (SW-7285). The two share clip, t5_encoder,
# tokenizer and vae; config.json and dit.safetensors differ.
MLX_Q4 = Artifact(
    "SceneWorks/scail2-mlx",
    "ce88cfdb1008f395e9c820e525e6db7b6695f7b3",
    "cbe28c27f7a594cb3da8ec54d7f293963c36188a2d371a12be6c3e7fea42f59f",
    "2f1647f3edc2ec8d1c9660f3910a91f45d06a675",
    {
        "clip.safetensors": (
            2528346712,
            "90ddb7ff2d56e640b8ef991f498ec1f597fd86794e5c4790eb91622c5f551a5d",
        ),
        "config.json": (332, "7ccd156e99a51a80f93143acfc53a1f1edd0ca0f0f095cbdf35cc60345729061"),
        "dit.safetensors": (
            9578472129,
            "1a46f805cf22dc74efeab0d4eae6a21ee48f4234281c4d09cf0755378661f614",
        ),
        "t5_encoder.safetensors": (
            11361845504,
            "70e44fce2fef5e7bf70a519f65a6dfa3a16a000f489c8c492c913eea77167f0d",
        ),
        "tokenizer.json": (
            16837417,
            "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
        ),
        "vae.safetensors": (
            507591212,
            "42159a8b571dbeb3ea40327b88a6161a5342c0511202af7c031360629757163d",
        ),
    },
)
CANDLE_Q4 = Artifact(
    "SceneWorks/scail2-candle",
    "b091ec1e6b8e528b55707d4dc88c4f49a4c1ae6e",
    "4124feb58ba741eae88166f8d751b357d0467840c6ac08b7c23d29897e28aa29",
    "d197ec3a8451d6b34e043833c51e914790984b64",
    {
        "clip.safetensors": MLX_Q4.files["clip.safetensors"],
        "config.json": (333, "8441849410b1790a52f99fb39f22cba590c15b8b49118680082ae0ff3c25a103"),
        "dit.safetensors": (
            10587622184,
            "f5a70462fa2eff9be3355b81a5cbf7ba89f99967d121c82c26ec939b32d88ad5",
        ),
        "t5_encoder.safetensors": MLX_Q4.files["t5_encoder.safetensors"],
        "tokenizer.json": MLX_Q4.files["tokenizer.json"],
        "vae.safetensors": MLX_Q4.files["vae.safetensors"],
    },
)
ARTIFACTS = {"mlx": MLX_Q4, "candle-cuda": CANDLE_Q4}


def archived_artifact(plan):
    """The registered artifact a sealed archived plan measured. Only replays of historical
    archives use it: the GPU 0 recovery captures predate SW-7285 and measured the MLX q4 tier on
    CUDA. Every new plan binds its lane's artifact (ARTIFACTS)."""
    files = {name: list(pin) for name, pin in (plan.get("files") or {}).items()}
    for artifact in (MLX_Q4, CANDLE_Q4):
        if (plan.get("hub_snapshots") == {SLOT: artifact.pin()} and plan.get("inventory_sha256") == artifact.inventory
                and files == {name: list(pin) for name, pin in artifact.files.items()}):
            return artifact
    raise ValueError("archived plan names no registered SCAIL-2 q4 artifact")


COUNTS = {"mlx": [6, 2], "candle-cuda": [6, 2, 3, 4, 5]}
FQN = "plural_fit::measure_real_weights"
CARRIERS = json.loads(Path(__file__).with_name("carriers.json").read_text(encoding="utf-8"))


def cuda_constraints(uuid):
    if uuid not in CUDA_INDICES:
        raise ValueError("unregistered SCAIL physical CUDA device")
    return {"required_cuda_device_uuid": uuid, "required_cuda_physical_index": CUDA_INDICES[uuid]}


def validate_cuda_hardware(hardware, uuid):
    index = cuda_constraints(uuid)["required_cuda_physical_index"]
    actual = hardware["index"]
    if hardware["uuid"] != uuid or type(actual) not in (int, str) or str(actual) != str(index):
        raise ValueError("wrong Windows GPU")


def cuda_identity(hardware, adapter, uuid=GPU0):
    validate_cuda_hardware(hardware, uuid)
    pci = hardware.get("pci.bus_id", "").lower()
    if not re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci) or pci != CUDA_PCI.get(uuid, pci):
        raise ValueError("wrong PCI address for the selected SCAIL GPU")
    wddm.validate_adapter(adapter, uuid)
    return dict(ordinal=0, visible_count=1, uuid=uuid, pci_bus_id=pci,
                luid=adapter["luid"], node_mask=adapter["node_mask"])


def policy(backend, *, cuda_uuid=None):
    settings = dict(
        schemaVersion=1,
        deadlineSeconds=2400,
        pollMillis=250,
        termGraceMillis=2000,
        stdoutCapBytes=4 * MIB,
        stderrCapBytes=4 * MIB,
        eventCapBytes=16 * MIB,
    )
    if backend == "mlx" and cuda_uuid is None:
        return dict(
            settings,
            backend="darwin-mlx",
            childFootprintCapBytes=80 * GIB,
            hostFreeReserveBytes=12 * GIB,
        )
    if backend == "candle-cuda":
        # No named card is the default: the campaign selects the card with the most free memory.
        named = {} if cuda_uuid is None else {"cudaDeviceUuid": cuda_uuid}
        if cuda_uuid is not None:
            cuda_constraints(cuda_uuid)
        return dict(
            settings,
            backend="windows-cuda",
            childFootprintCapBytes=64 * GIB,
            hostFreeReserveBytes=8 * GIB,
            **named,
            childGpuCapBytes=84 * GIB,
            gpuFreeReserveBytes=6 * GIB,
        )
    raise ValueError("unregistered plural SCAIL backend")


# Pre-spawn estimate-plus-reserve-v1 admission for the MLX arm. Without one the supervisor
# prices the row at its 80 GiB child cap and requires cap plus reserve (92 GiB) free, which
# an idle 128 GB Mac does not have. The largest reviewed Darwin lifetime footprint of a packaged
# plural count is 30,356,514,056 bytes (6 references, M5 Max, inference db90739be; SceneWorks
# config/scail2-plural-memory.json); 32 GiB rounds that up. The policy, its 80 GiB kill cap
# and its 12 GiB live free-memory reserve are unchanged.
MLX_HOST_ESTIMATE_SOURCE = "scail2-plural-reviewed-unified-peak-v1"
MLX_HOST_ESTIMATE_BYTES = 32 * GIB


# CUDA: the reviewed Windows counts (RTX PRO 6000 Blackwell Max-Q, 97,887 MiB; inference
# db90739be; SceneWorks config/scail2-plural-memory.json). Host: the largest classified peak plus
# its uncertainty allowance is 58,910,965,760 bytes (6 references); 58 GiB (62.3 GB) covers it by
# 3.4 GB. Device: the largest classified peak plus its between-sample allowance is 72,888,811,520
# bytes (5 references: 56,679,800,832 + 16,209,010,688). 62 GiB plus the 6 GiB reserve is
# 73,014,444,032 bytes, so a card admitted with the estimate plus reserve free holds that whole
# bound. The policy's 64/84 GiB kill caps and live reserves are unchanged.
CUDA_HOST_ESTIMATE_SOURCE = "scail2-plural-reviewed-host-peak-v1"
CUDA_HOST_ESTIMATE_BYTES = 58 * GIB
CUDA_DEVICE_ESTIMATE_SOURCE = "scail2-plural-reviewed-device-peak-v1"
CUDA_DEVICE_ESTIMATE_BYTES = 62 * GIB


def admission_estimate(backend):
    """The run_guarded estimate arguments for one plural count."""
    if backend == "mlx":
        return {"static_floor_host_bytes": MLX_HOST_ESTIMATE_BYTES,
                "host_estimate_source": MLX_HOST_ESTIMATE_SOURCE}
    if backend == "candle-cuda":
        return {"static_floor_host_bytes": CUDA_HOST_ESTIMATE_BYTES,
                "host_estimate_source": CUDA_HOST_ESTIMATE_SOURCE,
                "static_floor_gpu_bytes": CUDA_DEVICE_ESTIMATE_BYTES,
                "gpu_estimate_source": CUDA_DEVICE_ESTIMATE_SOURCE}
    raise ValueError("unregistered plural SCAIL backend")


def validate_stated_admission(admission, backend):
    """A count's supervisor admission priced it at this campaign's stated estimates, or (a record
    from before the campaign stated them) at the child caps."""
    stated = admission_estimate(backend)
    for label, floor_key, source_key, bytes_key, cap_key, floor, source in (
            ("host", "staticFloorHostBytes", "hostEstimateSource", "hostEstimateBytes", "childFootprintCapBytes",
             stated.get("static_floor_host_bytes"), stated.get("host_estimate_source")),
            ("device", "staticFloorGpuBytes", "gpuEstimateSource", "gpuEstimateBytes", "childGpuCapBytes",
             stated.get("static_floor_gpu_bytes"), stated.get("gpu_estimate_source"))):
        if backend == "mlx" and label == "device":
            continue
        legacy = (admission.get(floor_key) is None and admission.get(source_key) == "child-footprint-cap-fallback"
                  and admission.get(bytes_key) == admission.get(cap_key))
        if not legacy and (admission.get(floor_key), admission.get(source_key), admission.get(bytes_key)) != (floor, source, floor):
            raise ValueError(f"count admission priced the {label} at a different estimate than the campaign states")


def claim_estimate(policy_object):
    """The SCAIL device estimate stated to the CUDA claim (and its card selection)."""
    import dataclasses
    return dataclasses.replace(policy_object, claim_gpu_estimate=(CUDA_DEVICE_ESTIMATE_SOURCE,
                                                                    CUDA_DEVICE_ESTIMATE_BYTES))


def validate_stage(stage, root, backend):
    artifact = ARTIFACTS[backend]
    if (
        (stage["repository"], stage["revision"], stage["subfolder"], stage["status"])
        != (artifact.repository, artifact.revision, "q4", "hub_content_verified")
        or Path(stage["path"]).resolve() != root.resolve()
        or [f["path"] for f in stage["files"]] != ["q4/" + n for n in artifact.files]
    ):
        raise ValueError("staging did not verify precisely the canonical q4 tier")
    for item, (name, (size, digest)) in zip(stage["files"], artifact.files.items()):
        kind, wanted = (
            ("git_blob_sha1", artifact.config_blob)
            if name == "config.json"
            else ("lfs_sha256", digest)
        )
        if (item["bytes"], item["kind"], item["digest"]) != (size, kind, wanted):
            raise ValueError("staged file identity differs from the canonical tier")


def validate_native(data, backend, count, artifact=None):
    files = (artifact or ARTIFACTS[backend]).files
    output = data["output"]
    if (
        data["schema"] != 1
        or data["backend"] != backend
        or data["count"] != count
        or data["files"] != [{"name": n, "sha256": d} for n, (_, d) in files.items()]
        or data["prompt_tokens"] != [512, 512]
        or data["steps"] != [[n, 4] for n in range(1, 5)]
        or (output["width"], output["height"], output["fps"], output["frames"])
        != (832, 480, 16, 48 if backend == "mlx" else 45)
        or not re.fullmatch(r"[0-9a-f]{64}", output["sha256"])
        or not isinstance(data["axes"], dict)
        or not data["axes"]
        or len(data["phases"]) != 1
        or data["phases"][0]["references"] != count
        or data["source_bytes"] != (2 * count + 90) * 832 * 480 * 3
    ):
        raise ValueError("native plural render did not match its pinned inputs and operating point")
    axes = data["axes"]
    digest = hashlib.sha256(b"scail2-plural-weights-v1")
    for name in [
        "config.json",
        "tokenizer.json",
        "dit.safetensors",
        "t5_encoder.safetensors",
        "clip.safetensors",
        "vae.safetensors",
    ]:
        digest.update(bytes.fromhex(files[name][1]))
    hashes = data["character_hashes"]
    if (
        axes.get("artifact_sha256") != digest.hexdigest()
        or axes.get("artifact_tier") != "q4"
        or axes.get("effective_tier") != "q4"
        or (
            axes.get("backend"),
            axes.get("width"),
            axes.get("height"),
            axes.get("references"),
            axes.get("history_order"),
            axes.get("classifier_free_guidance"),
            axes.get("source_bytes"),
        )
        != ("mlx" if backend == "mlx" else "cuda", 832, 480, count, 4, True, data["source_bytes"])
        or hashes != CARRIERS["ordered_pairs"][:count]
        or data["driving_hashes"]
        != [CARRIERS["driving_rgb"], CARRIERS["driving_masks"][str(count)]]
        or any(not re.fullmatch(r"[a-f0-9]{64}", h) for pair in hashes for h in pair)
        or len({h for pair in hashes for h in pair}) != 2 * count
        or not 0 < data["render_ns"] <= data["process_work_ns"]
    ):
        raise ValueError("native axes, weights or ordered reference/mask buffers differ")
    if backend == "mlx" and (
        len(axes.get("windows", [])) != 1 or axes["windows"][0].get("mlx_unsplit_ffn") is not True
    ):
        raise ValueError("MLX packed Q4 FFN execution class is unproven")
    identity = data["execution"]
    expected = "mlx" if backend == "mlx" else "candle"
    if (
        identity["provider_id"] != "scail2_14b"
        or identity["backend"] != expected
        or "unipc" not in json.dumps(identity["sampling"]).lower()
        or ("scail2_decode" if backend == "mlx" else "z16_causal_streaming_no_spatial_tiles")
        not in json.dumps(identity["quality_policy"])
    ):
        raise ValueError("native execution identity lacks the consumed solver or codec policy")


class IncompleteWddmSamples(ValueError):
    """A released render with a genuine missing poll in an otherwise valid sample series."""


def measured_row(data, guard, pool, adapter, hardware, backend, count, approved, revision, *,
                 completed_job=None, archived_owned_zero=False, fresh_cuda=False, artifact=None):
    """`artifact` defaults to the lane's; a historical archive replay passes archived_artifact()."""
    last_rejection_live = False
    if archived_owned_zero:
        from scripts.ci.scail_plural.completed_job import LAST_LIVE_CAPTURE, OWNED_ZERO_CAPTURE
        last_rejection_live = revision == LAST_LIVE_CAPTURE["inference_revision"] and count == 3 and fresh_cuda
        earlier_capture = revision == OWNED_ZERO_CAPTURE["inference_revision"] and count in (3, 5)
        if (backend != "candle-cuda" or approved.cuda_device_uuid != GPU0
                or not (earlier_capture or last_rejection_live) or completed_job is None
                or completed_job[1] != "owned-job-completion"):
            raise ValueError("unexpected source for archived owned-zero evidence")
    validate_native(data, backend, count, artifact)
    validate_admission(guard["admission"], policy_sha256=approved.sha256)
    validate_stated_admission(guard["admission"], backend)
    if (
        guard["pid"] != data["pid"]
        or guard["returncode"] != 0
        or not 0 < guard["elapsed_seconds"] <= 2400
        or guard["fit_observation"]["host_baseline"] is None
        or not 0
        < guard["fit_observation"]["host_baseline"]
        <= guard["peak_host_bytes"]
        <= approved.child_footprint_cap_bytes
        or not 0 <= data["allocator_baseline"] <= data["allocator_peak"]
        or not data["allocator_peak"]
    ):
        raise ValueError("missing or unbounded process or allocator measurement")
    samples = guard["fit_observation"]["host_samples_monotonic_ns_bytes"]
    if not samples or samples[0][1] != guard["fit_observation"]["host_baseline"]:
        raise ValueError("missing owned host baseline or trace")
    scope = None
    host = guard["peak_host_bytes"]
    if backend == "mlx":
        if (
            not guard["lifetime_peak_host_bytes"]
            or data["allocator_peak"] > approved.child_footprint_cap_bytes
        ):
            raise ValueError("missing Darwin kernel lifetime footprint or allocator over cap")
        machine = {"platform": "macos", "device": hardware["chip"], "runtime": hardware["os_build"]}
        gross = (
            0,
            0,
            max(
                host,
                data["allocator_peak"] + data["source_bytes"],
                data["axes"]["floor_unified_bytes"],
            ),
        )
    else:
        uuid = approved.cuda_device_uuid
        validate_cuda_hardware(hardware, uuid)
        if (uuid == GPU0 or "cuda_device" in data) and digest_json(data.get("cuda_device")) != digest_json(
                cuda_identity(hardware, adapter, uuid)):
            raise ValueError("native CUDA ordinal zero differs from NVML or WDDM")
        if guard["admission"]["cudaDeviceUuid"] != uuid:
            raise ValueError("CUDA admission belongs to a different physical device")
        if (
            pool["pid"] != data["pid"]
            or pool["cudaDeviceUuid"] != uuid
            or not 0
            < pool["poolUsedHighBytes"]
            <= pool["poolReservedHighBytes"]
            == data["allocator_peak"]
        ):
            raise ValueError("CUDA native pool differs from the owned process")
        cuda = evidence.cuda_process(guard, data["allocator_peak"], adapter)
        shared = guard["fit_observation"]["wddm_shared"]
        shared_peak = wddm.sampled_peak(shared, pid=data["pid"], adapter=adapter, allow_zero=True)
        dedicated = cuda["dedicated"]["sampled_peak_bytes"]
        if (
            not shared["created_filetime"]
            or shared["created_filetime"] != guard["cuda_attribution"]["wddm_dedicated"]["created_filetime"]
            or adapter["cuda_uuid"] != uuid
        ):
            raise ValueError("missing owned WDDM dedicated or shared observations")
        dedicated_record = guard["cuda_attribution"]["wddm_dedicated"]
        from scripts.ci.scail_plural.wddm_retry import validate_retry
        diagnostics = guard["fit_observation"]["wddm_retry"]
        validate_retry(diagnostics["dedicated"], dedicated_record, approved.poll_millis)
        validate_retry(diagnostics["shared"], shared, approved.poll_millis)
        incomplete = dedicated is None or shared_peak is None
        if incomplete:
            for series, peak, allow_zero in ((dedicated_record, dedicated, False), (shared, shared_peak, True)):
                if peak is None and (
                    series["error"] is not None or not series["missing_active_polls"]
                    or sum(allow_zero or sample[1] > 0 for sample in series["samples"]) < 2
                ):
                    raise ValueError("invalid WDDM ownership or missing process observations")
            # Preserve all real readings for the hard limits. They can price the
            # render only when its entire measurement interval is independently covered.
            dedicated = max(value for _, value in dedicated_record["samples"])
            shared_peak = max(value for _, value in shared["samples"])
        raw = guard["fit_observation"]
        counters = raw["windows_peak"]
        if (
            counters["owned_process_count"] != 1
            or min(
                counters["peak_private_commit_bytes"],
                counters["peak_job_commit_bytes"],
                counters["peak_working_set_bytes"],
            )
            <= 0
            or not raw["card_samples_monotonic_ns_free_owned_or_fallback_bytes"]
            or raw["wddm_shared_counter"] != "GPU Process Memory/Shared Usage"
        ):
            raise ValueError("missing lifetime Windows or card observations")
        host = max(
            host,
            counters["peak_job_commit_bytes"],
            counters["peak_private_commit_bytes"],
            counters["peak_working_set_bytes"],
        )
        from scripts.ci.scail_plural.cuda_stage import render_scope, tenant_growth
        if fresh_cuda or (raw.get("cuda_render_end") or {}).get("rejected_growth"):
            admission = guard["admission"]
            if (admission["cudaDeviceUuid"] != approved.cuda_device_uuid
                    or admission["gpuFreeReserveBytes"] != approved.gpu_free_reserve_bytes
                    or admission["childGpuCapBytes"] != approved.child_gpu_cap_bytes
                    or (completed_job is not None and admission["pollMillis"] != approved.poll_millis)):
                raise ValueError("rejected CUDA attempt budget differs from the approved guard")
        if fresh_cuda:
            from scripts.ci.scail_plural.completed_job import validate_guard_samples
            validate_guard_samples(guard, raw["cuda_render_end"], raw["card_samples_monotonic_ns_free_owned_or_fallback_bytes"])
        growth, growth_count = tenant_growth(guard, uuid)
        stage = render_scope(guard, pool, uuid, growth_count, completed_job=completed_job,
                             archived_owned_zero=archived_owned_zero, fresh_cuda=fresh_cuda,
                             last_rejection_live=last_rejection_live)
        if stage is not None and (incomplete or "basis" in stage):
            scope = stage
            incomplete = False
        device = max(
            cuda["pid_peak_bytes"], dedicated, data["allocator_peak"], growth, data["axes"]["floor_device_bytes"]
        )
        if device > approved.child_gpu_cap_bytes:
            raise ValueError("observed CUDA peak exceeds the guard")
        machine = {
            "platform": "windows",
            "device": hardware["name"],
            "runtime": hardware["driver_version"],
        }
        # The guard's Windows Job lifetime peak covers private commit. WDDM shared memory may
        # overlap it; charge both for the conservative host envelope and retain each raw counter.
        gross = (max(host + shared_peak, data["axes"]["floor_host_bytes"]), device, 0)
    if max(gross[0], gross[2]) > approved.child_footprint_cap_bytes:
        raise ValueError("measured host/unified requirement exceeds approved cap")
    if backend == "candle-cuda" and incomplete:
        raise IncompleteWddmSamples("incomplete owned WDDM poll series")
    return dict(
        machine,
        **({("cuda_completed_job" if "basis" in scope else "cuda_render_scope"): scope} if scope is not None else {}),
        inference_revision=revision,
        witness=dict(
            axes=data["axes"],
            text_tokens=min(data["prompt_tokens"]),
            gross_host_bytes=gross[0],
            gross_device_bytes=gross[1],
            gross_unified_bytes=gross[2],
            mlx_decode_budget_bytes=28 * GIB if backend == "mlx" else None,
        ),
    )


def digest_json(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
