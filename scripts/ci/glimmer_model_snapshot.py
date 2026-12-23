"""Stage a complete native Glimmer snapshot without changing independent oracle identities."""
from scripts.ci import glimmer_quant_reference as oracle
from scripts.ci import glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_reference as bf16
from scripts.ci.glimmer_quant_reference_artifact import file_digest, read_json
from scripts.ci.sensenova_loop_assets import check_source_disk

SUPPLEMENT = "release/glimmer-supplemental-manifest.json"
SUPPLEMENT_SHA256 = "aef5de40be226db3e2eb8cb904b7325ec2835d2c760d23880ac8da1231919b16"
ORIGINS = {"bf16", "int4", "nvfp4"}


def staged_model(build):
    """Return the exact native allowlist. Prepared Q8 snapshots already carry these files."""
    supplement = oracle.ROOT / SUPPLEMENT
    manifest = oracle.ROOT / oracle.MODEL_FILES
    extra = read_json(supplement)
    if (file_digest(supplement) != SUPPLEMENT_SHA256 or extra["schema_version"] != 1
            or file_digest(manifest) != extra["base_manifest_sha256"]):
        raise ValueError("Glimmer native snapshot manifest seal changed")
    official = read_json(manifest)
    rows = {r["build"]: r for r in official["builds"]}
    sources = {key: {k: rows[key][k] for k in ("repository", "revision")} for key in ORIGINS}
    files = extra["publisher_sidecars"]
    if (extra["sources"] != sources or len(files) != len(formats.SOURCE_SIDECARS)
            or {f["path"]: f["sha256"] for f in files} != formats.SOURCE_SIDECARS):
        raise ValueError("wrong Glimmer publisher or sidecar identity")
    if build == "bf16":
        model = dict(bf16.pinned_build(official), build=build,
                     file_sizes={f["path"]: f["size"] for f in rows[build]["files"]})
    else:
        model = formats.pinned_model(build, official)
    for file in files:
        name = file["path"]
        if build in ORIGINS:
            if name in model["sha256"]:
                raise ValueError("overlapping Glimmer source and supplemental file")
            model["sha256"][name] = file["sha256"]
            model["file_sizes"][name] = file["size"]
        elif (model["sha256"].get(name), model["file_sizes"].get(name)) != (file["sha256"], file["size"]):
            raise ValueError("Glimmer Q8 sidecar differs from publisher")
    if (model["sha256"].keys() != model["file_sizes"].keys()
            or any(type(size) is not int or size <= 0 for size in model["file_sizes"].values())):
        raise ValueError("missing native Glimmer file size")
    return model


def stage(model):
    if model != staged_model(model["build"]):
        raise ValueError("Glimmer native staging differs from the pinned snapshot")
    # The shared loader confines the snapshot and every resolved member to the
    # fleet Hub and hashes each allowlisted file, including warm cache hits.
    snapshot = oracle.stage(model)
    if any((snapshot / name).stat().st_size != size for name, size in model["file_sizes"].items()):
        raise ValueError("Glimmer native snapshot member size differs")
    return snapshot


def bf16_inventory(document):
    """Native capture and training use the full publisher inventory over the frozen BF16 reference."""
    model = staged_model("bf16")
    if (document.get("staged_model") != model
            or document.get("model") != bf16.pinned_build(read_json(oracle.ROOT / oracle.MODEL_FILES))):
        raise ValueError("wrong BF16 reference or native snapshot")
    return model


def stage_bf16(document, disk_receipt):
    model = bf16_inventory(document)
    source = dict(repository=model["repo"], revision=model["revision"],
                  files=[dict(path=name, size=model["file_sizes"][name], sha256=sha)
                         for name, sha in model["sha256"].items()])
    hub = oracle.runner_hub_cache({}).resolve()
    check_source_disk(oracle.runner_cache_snapshot(source, hub), source, disk_receipt)
    return stage(model)


def verify_bf16_bytes(document, snapshot):
    oracle.verify_source_bytes(snapshot, bf16_inventory(document), oracle.runner_hub_cache({}).resolve())
