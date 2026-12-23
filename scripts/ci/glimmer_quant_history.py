"""Read the pinned QAD and unchanged MLX v2 references. Never execute historical code."""
import hashlib
import json
import re
import subprocess

from scripts.ci import glimmer_quant_reference as oracle, glimmer_quant_reference_formats as formats

SOURCE = "a4e510aa24d74e8b14cc9a9db7ab29c5624908ef"
MLX_SOURCE = "112e58372128193b84e661dddce3f397a541df47"
MLX_ARCHIVE = (17645933122, "982d1c4d63dde62b415974a98aa9980ea4b5a268d962adf3979f6e8cccfcd702")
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
HISTORY = {SOURCE: RUNS, MLX_SOURCE: {
    ("mlx_q8", "native-bf16kv"): (51293074369, "5849c6c4cea915723f2f430848016200cdf71e32c8200a860e995631917699ad"),
}}
# Pin both sides of the change, including the caller, selected row, and
# inherited BF16 inputs. Only these five files may differ inside the closure.
CHANGED = {oracle.SCRIPT, "scripts/ci/glimmer_quant_reference_formats.py", "scripts/ci/glimmer_quant_reference_artifact.py",
           "scripts/tests/test_glimmer_quant_reference.py", oracle.DATA + "quant_reference.md"}
ORIGINAL = {
    "mlx_q8": "7c45e71dc1759a08ebdcc05d76402468ab2f498f90f8cb6a7b4733f8538b13a9",
    "int4": "a43dcd6e476f886ba7eac4b0cbbb4543d9dd640ca5133412367b8712f4aaf8e7",
    "nvfp4": "e382b21216dd647ff8d35d049a00e61f3c54d54565a9f183e1ca36c01518f4fa",
}
AUDITED = {
    "mlx_q8": "130b6f2858768ae419b50a2dc3d033be09c811b1206d528408b017069af5ca70",
    "int4": "348739524b2e6c726f3c14a72f83378cca4d692c34f4662c77c9726e889e9bd4",
    "nvfp4": "40def35601664bb361fd2346cb2c4f171658618c797893246543fe4f453460f2",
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
        if source == MLX_SOURCE and ("artifact_id" in ref or "artifact_sha256" in ref):
            if (ref.get("artifact_id"), ref.get("artifact_sha256")) != MLX_ARCHIVE:
                raise ValueError("wrong MLX v2 reference archive")
        # The original adapted QAD producer also consumes its unadapted
        # reference on receipt replay. Its independent model code predates
        # the MLX group-width change. The full current map is still sealed.
        paths = CHANGED
        if consumer == "bdac9ad52ce2cbd41e899c333a10598292b0b593":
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
