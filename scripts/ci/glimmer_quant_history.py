"""Read the pinned QAD and unchanged Candle W8A16 references. Never execute historical code."""
import hashlib
import json
import re
import subprocess

from scripts.ci import glimmer_quant_reference as oracle, glimmer_quant_reference_formats as formats

SOURCE = "a4e510aa24d74e8b14cc9a9db7ab29c5624908ef"
CANDLE_SOURCE = "5f0d71480ea49515ab3dafd0852c673e16a7c143"
CANDLE_ARCHIVE = (17653910369, "64a29cc9e190ed53ab9f46311fc8346158306ec664616af79fcb28643cde87b1")
# These exact successful run attempts used the same BF16 reference and the
# unchanged builds below. Neither replaced Q8 artifact may be replayed.
RUNS = {
    ("int4", "w4a8-bf16kv"): (51236014013, "7dbe04919d5d0ed95c2103c1442eaa3ca10c84658b47a04ca88b9a8a6481e586"),
    ("int4", "w4a8-q4kv"): (51236018337, "9f5123e71ab7f149020a55ce1caf87176ea3b4a52ca31b6ca2bc90aaa671cb12"),
    ("int4", "w4a16-bf16kv"): (51236022362, "4e92a88b28ac50fd6960ec6a98c3fa44207d9522c44b9c16fdbf2a14f662fd25"),
    ("int4", "w4a16-q4kv"): (51236026673, "89ca7a69f8eb7885d00e77b5459c48ca5fca3c8b833726d3283a679ef7835c1c"),
    ("nvfp4", "mixed-bf16kv"): (51235997014, "d59c17c3e2689ed4fd904290fb00d866b9fab0a6e4d67cebb9de02d077fa9caa"),
    ("nvfp4", "mixed-nvfp4kv"): (51236001333, "b67e5717c946bf9b8c5253b80f8726c9792831b7d1d17067bb6b91662328803d"),
}
HISTORY = {SOURCE: RUNS, CANDLE_SOURCE: {
    ("candle_q8", "w8a16-bf16kv"): (51310186123, "0880ade5d92677ab1398e180a6434703becb316e9861a65d2782f57555ab289c"),
}}
# Pin both sides of the change, including the caller, selected row, and
# inherited BF16 inputs. Only these five files may differ inside the closure.
CHANGED = {oracle.SCRIPT, "scripts/ci/glimmer_quant_reference_formats.py", "scripts/ci/glimmer_quant_reference_artifact.py",
           "scripts/tests/test_glimmer_quant_reference.py", oracle.DATA + "quant_reference.md"}
ORIGINAL = {
    "candle_q8": "8d9fbe5b28e11292042e2108a6f4b89c376b68f01e5e8ec93e8a0422e8e51e6b",
    "int4": "a43dcd6e476f886ba7eac4b0cbbb4543d9dd640ca5133412367b8712f4aaf8e7",
    "nvfp4": "e382b21216dd647ff8d35d049a00e61f3c54d54565a9f183e1ca36c01518f4fa",
}
AUDITED = {
    "candle_q8": "d8aa74f4f083bf91dda1ab2c338323810adbd04976f9c76828eeb96eff28a27f",
    "int4": "08234c3e82b32979b7ab6c4e41ec0060f1f32a98cd12aabd8c55d793d9658dde",
    "nvfp4": "ecaa9a63a76fc33450b079b871f4e6811b4831ba5e8617cb5c543798539100d2",
}


def blob(revision, path):
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=oracle.ROOT)


def verify_ancestry(ref, build, mode, consumer, files=None):
    """Apply the same immutable model, caller and source checks to both consumers."""
    source = ref["source_sha"]
    if not all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) for sha in (source, consumer)):
        raise ValueError("quantized reference requires exact source revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, consumer], cwd=oracle.ROOT, check=True)
    changed = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", source, consumer, "--",
                                       *oracle.CLOSURE], cwd=oracle.ROOT, text=True).splitlines()
    if source in HISTORY:
        expected = HISTORY[source].get((build, mode))
        if source == CANDLE_SOURCE and ("artifact_id" in ref or "artifact_sha256" in ref):
            if (ref.get("artifact_id"), ref.get("artifact_sha256")) != CANDLE_ARCHIVE:
                raise ValueError("wrong Candle W8A16 reference archive")
        # The original adapted QAD producer also consumes its unadapted
        # reference on receipt replay. Its independent model code predates
        # the MLX group-width change. The full current map is still sealed.
        paths = CHANGED
        if source == CANDLE_SOURCE:
            # The original adapted run used its own source for the base
            # check. In both cases the full current and prior maps are sealed.
            paths = set() if consumer == source else CHANGED - {oracle.SCRIPT}
        elif consumer == "bdac9ad52ce2cbd41e899c333a10598292b0b593":
            paths = CHANGED - {oracle.SCRIPT}
        if (not expected or type(ref["run_id"]) is not int or type(ref["run_attempt"]) is not int
                or (ref["run_id"], ref["run_attempt"]) != (expected[0], 1) or set(changed) != paths):
            raise ValueError("unreviewed historical reference or source change")
    elif changed:
        raise ValueError("quantized reference source changed")
    prior = json.loads(blob(source, oracle.MODEL_FILES))
    current = json.loads((oracle.ROOT / oracle.MODEL_FILES).read_bytes())
    if formats.pinned_model(build, prior) != formats.pinned_model(build, current):
        raise ValueError("quantized checkpoint changed after the independent reference")
    before = blob(source, oracle.CALLER_WORKFLOW).decode("utf-8")
    after = (oracle.ROOT / oracle.CALLER_WORKFLOW).read_text(encoding="utf-8")
    if oracle.caller_route_fragment(before) != oracle.caller_route_fragment(after):
        raise ValueError("quantized reference route changed after the independent reference")
    if source in HISTORY:
        return reference_files(build, files if files is not None else oracle.closure(build)[0], source)
    return files


def reference_files(build, files, source=SOURCE):
    """Return all original hashes, replacing only the audited Git blobs."""
    if build not in ORIGINAL or formats.digest(files) != AUDITED.get(build):
        raise ValueError("unreviewed current reference closure")
    previous = dict(files)
    for path in CHANGED:
        previous[path] = hashlib.sha256(blob(source, path)).hexdigest()
    if formats.digest(previous) != ORIGINAL[build]:
        raise ValueError("wrong original reference closure")
    return previous
