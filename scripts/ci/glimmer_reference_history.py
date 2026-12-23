"""Replay exactly the unaffected BF16, QAD and MLX v2 draft, adapter and training inputs."""
import hashlib
import re
import subprocess

from scripts.ci import glimmer_quant_reference_formats as fmt

PATH = "scripts/ci/glimmer_reference_history.py"
SOURCE = "bdac9ad52ce2cbd41e899c333a10598292b0b593"
MLX_SOURCE = "760cac8fe1e6cc2e62a42e771957893add7fbcce"
MLX_ARCHIVE = (17647861471, "d0ea3eeafde7862ec64159d4d1d8bcef463916f3649ff1e5543919b8f33ce2a4")
MLX_RECEIPT = "85aeffeedc1e8cbfd5638c8b9f63ca28b60003e92fbd36f172b2576dd762b44d"
MLX_RUNS = {
    51296599131: (("draft", "mlx_q8", "native-bf16kv", "mlx"), "491b1282ab4abca5c3f0b19796887f89d2efda28855d4ce5eeb9e3bd8341a1a3"),
}
MLX_CLOSURE = ("35663cddb5c11dd4d020b045194d66477a9e728f4623f0a36a41808ed4e245b2", "00f32b5d2569c62044efe3069ae8d14fcbee90313a7fdfbcbc0642947e2b3897")
# Attempt 1 only. Registration binds the dispatched request and grants no
# success: fetch still authenticates Actions, archive and complete raw receipt.
RUNS = {
    51250596694: (("adapter", "bf16", "native-bf16kv", None), "23a9e3aef9938a3979ea5803989c6681844c86a344d5815d20075d5f13299b69"),
    51250600832: (("training", "bf16", None, 1), "f1d7299c071be8141f8a8b0da6dbeeb2de85ef44ee9df3a2c3793746ffd30cb1"),
    51250630527: (("draft", "bf16", "native-bf16kv", "candle-cuda"), "6e67e48057a273eb18e806f07cfabf536b74eae9bf9a0dc5f18a9e6889d9a501"),
    51250634437: (("draft", "int4", "w4a16-bf16kv", "candle-cuda"), "27f4c5e6c9f0b542aa88f40e5b60847037291b30388173c136e55008f52d5c4c"),
    51250638279: (("draft", "int4", "w4a16-q4kv", "candle-cuda"), "bcdd6058a9967c835e5a4a291feea72b46f221495a17a15a5084cfc2cd549071"),
    51250642177: (("draft", "int4", "w4a8-bf16kv", "candle-cuda"), "12b53c4a264b673e7b1b3378912cd969d2a9e4ae71ceda47037e7fdeb72d1cd0"),
    51250645824: (("draft", "int4", "w4a8-q4kv", "candle-cuda"), "0a5274fd2f7206e68d816672b21ec17007eb524d35aaa67368c236e88cba24dd"),
    51250649854: (("draft", "nvfp4", "mixed-bf16kv", "candle-cuda"), "a4ae6a8821c040e80632e1ec102e089bedd187add8d7f5795cf34fd8d4e96315"),
    51250654127: (("draft", "nvfp4", "mixed-nvfp4kv", "candle-cuda"), "76097a88bb3451655878ba38e7a20f2bc16b6edcf6c196fe26f18e6f8065f448"),
    51250658209: (("draft", "bf16", "native-bf16kv", "mlx"), "9baae4218b04c1206862ab91b68e5fe88c0160cf5b3d969d6b550bb43d8c72ce"),
    51250663116: (("draft", "int4", "w4a16-bf16kv", "mlx"), "fdc459b4aad53b1ab5910b77fff9714c7f82f4d209ff1048fa3b6fcac2369cdb"),
    51250667330: (("draft", "int4", "w4a16-q4kv", "mlx"), "c1c25f4aed67abddea81472599b9a8908811f5c9fa4819049e710d652dfec3a9"),
    51250671285: (("draft", "int4", "w4a8-bf16kv", "mlx"), "85e58a87f03e3efd504a1346b50eaec532cfb3d570192d5a38ca393dc1178163"),
    51250678557: (("draft", "int4", "w4a8-q4kv", "mlx"), "dfbdbd14259fe304bd78ebc273a6212a1c2e020226fb7fc9f2eb7bf9f55d090b"),
    51250686365: (("adapter", "int4", "w4a16-bf16kv", None), "20c1c94315daa35f7177e4a5a28cf5389e03ce2fbde7794b475bedd76add048a"),
    51250690306: (("adapter", "int4", "w4a16-q4kv", None), "760159a1174db7acbd8b9827623df1f3ee483e1f39a5398c0f9d129cf899652e"),
    51250693924: (("adapter", "int4", "w4a8-bf16kv", None), "799e1e34db5aedceba1db63cafab711d5b13046376f04c93d67ff2b4dc6f36d7"),
    51250697618: (("adapter", "int4", "w4a8-q4kv", None), "92dacb7e085c9dc76b855a21bf740494c3f4f0357cc0c6cf733df72247b23f62"),
    51250701377: (("adapter", "nvfp4", "mixed-bf16kv", None), "a59f394be0507dd9cc8908ff4a295c062ba3420caa532487fd2341ac71b6b6b5"),
    51250705973: (("adapter", "nvfp4", "mixed-nvfp4kv", None), "3a0e61814dc12ec113ce300f200a21fa685f257a36b24167468b96926e977c98"),
}

# Pin both whole maps (including the exact selected model, caller fragment and
# fixtures). The new history module has no old blob and is hashed separately.
CLOSURES = {
    ("adapter", "bf16"): ("e36d3d89e22e8663c9c407d4341ee69983878f3461a80a77f073875ca629acd8",
            "835592290a7a1def0492042bf4043940c4a24471fa7943033781901e27d1abf1"),
    ("adapter", "int4"): ("31657d1bbda5a99f120a8509fc5e7610ea833532121bab7d6538ffd68eb32bd8",
            "187140fa964fcb89a33ad04a0ef8328f8c72a450337ee9d248ef2b98263d75f9"),
    ("adapter", "nvfp4"): ("18197a6d6ff96ffbd596a1a118ff55b4944bd778bd80e887f51044541c6f0ec8",
            "f71935a67b42e0d54add6aece4b5d2cde77f9a937c2dec88b1f54add4549171a"),
    ("draft", "bf16"): ("22d748dc1a03389961471cc61776a460334fb43b4ae9244d613684505be66f68",
            "c67a4d94361c5c992b127e90b6b5940ea5a142a59b87fbd82d002f2822502bbc"),
    ("draft", "int4"): ("270477cd5711e3df7d91e3f47b1d0a2ee5466c31ace979da063a58081f7c41ab",
            "756574c3566f0826a3dd3897edcb414b4c596ba4a914e6c3daef970b60ba7acb"),
    ("draft", "nvfp4"): ("0ddb81788a0b1adbbd594eee10b677b1793d85c80febe2809f02ceb7a5eb7a83",
            "7b5de48c9abfa2da08fdbc3fd043af23daf5c38df8c8df550263dc0bf8e87cc8"),
    ("training", "bf16"): ("b32c86ba930e7a2dc83231aa8e8b7d6f570aa5a3a846a6cab2d71ee4eb2b8363",
            "c0bd89bf8a8002cb93f5bc4e7377c87bcae95c3368445b99b74db9fb56e02df0"),
}
CHANGED = {
    "scripts/ci/glimmer_quant_reference_formats.py", "scripts/ci/glimmer_quant_history.py",
    "scripts/ci/glimmer_quant_reference_model.py", "scripts/ci/glimmer_quant_reference_artifact.py",
    "scripts/tests/test_glimmer_quant_reference.py", "crates/llm/testdata/glimmer/quant_reference.md",
    "scripts/ci/glimmer_adapter_reference.py", "scripts/ci/glimmer_adapter_reference_artifact.py",
    "scripts/tests/test_glimmer_adapter_reference.py",
    "scripts/ci/glimmer_draft_reference.py", "scripts/ci/glimmer_draft_reference_artifact.py",
    "scripts/ci/glimmer_training_reference.py", "scripts/ci/glimmer_training_artifact.py",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=fmt.ROOT)


def checked_files(kind, files, ref, selection, consumer=None):
    """Check ancestry during planning, then authenticate the actual producer request at readback."""
    source = ref["source_sha"]
    receipt = consumer is None
    if receipt:
        if source not in (SOURCE, MLX_SOURCE):
            return files
        consumer = git("rev-parse", "HEAD").decode().strip()
    if not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{40}", s) for s in (source, consumer)):
        raise ValueError("expected exact producer and consumer revisions")
    git("merge-base", "--is-ancestor", source, consumer)
    paths = sorted(p for p in files if "#" not in p)
    changed = set(git("diff", "--name-only", "--no-renames", source, consumer, "--", *paths).decode().splitlines())
    if source not in (SOURCE, MLX_SOURCE):
        if changed:
            raise ValueError("independent Glimmer reference source changed")
        return files
    mlx = source == MLX_SOURCE
    if mlx and not receipt and (ref.get("artifact_id"), ref.get("artifact_sha256")) != MLX_ARCHIVE:
        raise ValueError("wrong MLX v2 draft archive")
    row = (MLX_RUNS if mlx else RUNS).get(ref["run_id"])
    key = (kind, selection.get("build", "bf16"), selection.get("mode"),
           selection.get("backend") if kind == "draft" else selection.get("gpu"))
    if (not row or row[0] != key or type(ref["run_id"]) is not int
            or type(ref["run_attempt"]) is not int or ref["run_attempt"] != 1
            or (receipt and fmt.digest(selection) != row[1])):
        raise ValueError("unreviewed historical reference request")
    original, audited = MLX_CLOSURE if mlx else CLOSURES[key[:2]]
    prior = dict(files)
    expected = CHANGED.intersection(paths) | {PATH}
    if mlx:
        # The v2 draft already contained the prior history reader and
        # unchanged draft controller. Reconstruct its original reader blob.
        expected.remove("scripts/ci/glimmer_draft_reference.py")
    if (changed != expected
            or prior.pop(PATH, None) != hashlib.sha256(git("show", f"{consumer}:{PATH}")).hexdigest()
            or fmt.digest(prior) != audited):
        raise ValueError("unreviewed historical source change")
    for path in (changed if mlx else changed - {PATH}):
        prior[path] = hashlib.sha256(git("show", f"{source}:{path}")).hexdigest()
    if fmt.digest(prior) != original:
        raise ValueError("wrong original historical closure")
    return prior


def receipt_files(kind, files, source, run, attempt, request):
    ref = dict(source_sha=source, run_id=run, run_attempt=attempt)
    return checked_files(kind, files, ref, request)
