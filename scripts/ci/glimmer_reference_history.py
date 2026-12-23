"""Replay exactly the unaffected BF16, QAD and Candle W8A16 draft, adapter and training inputs."""
import hashlib
import re
import subprocess

from scripts.ci import glimmer_quant_reference_formats as fmt

PATH = "scripts/ci/glimmer_reference_history.py"
SOURCE = "bdac9ad52ce2cbd41e899c333a10598292b0b593"
CANDLE_SOURCE = "5f0d71480ea49515ab3dafd0852c673e16a7c143"
CANDLE_ARCHIVES = {
    "draft": (17652892682, "2eb2b85844b1b849fe45755fe25cfdbccf825a4d0e762ed57672aeab3503721d"),
    "adapter": (17654098348, "c1a4f1a520a4d914623e2c9de59058efed333848fb66a5419198163b52c5a00b"),
}
CANDLE_RECEIPTS = {
    "draft": "4fb37959db1d3f149781cec139abd56f64f328825c0b47bbbadc74f24f460dec",
    "adapter": "50a358a2acf3349efd4fc031a07f8da45ab46025eb7c4ebdf78750104a1d6e7e",
}
CANDLE_RUNS = {
    51310185771: (("draft", "candle_q8", "w8a16-bf16kv", "candle-cuda"), "016ba9c5f63ef476181fcfd635aff5e4e5ff71b9a7bc09b26002af0b797034df"),
    51311637970: (("adapter", "candle_q8", "w8a16-bf16kv", None), "21b17e097a65de42556461bde8b8e34c9f82a703fe73433337a42b8ce42e20b4"),
}
CANDLE_CLOSURES = {
    "draft": ("4dd643cbcdc61c45c64ed6a1bbd81f459c1d64d039dccfb113f218901f50d932", "352267fab6a2eb0172e7c8aaa6232f20b4ccc546b6094fb8ad15ba45596c8dd0"),
    "adapter": ("8b1d148c0f44fe5b3af476fb54c9bda6d6c4641b33c5fdc71698156c38ca5548", "5388498b6bd62a5b6b8968260747a2d58bb7643e35d75a58658567505069e54f"),
}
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
            "fc5348607134e7160abb76f11fe12a7521a1e253b14a68c5a3897084cebc6a53"),
    ("adapter", "int4"): ("31657d1bbda5a99f120a8509fc5e7610ea833532121bab7d6538ffd68eb32bd8",
            "d9491022821996253368cef5edb32ceffeb3b3e6e48d650dd1dc605bce2f6939"),
    ("adapter", "nvfp4"): ("18197a6d6ff96ffbd596a1a118ff55b4944bd778bd80e887f51044541c6f0ec8",
            "b4f28a622012858e3bdd4ebcec3f45f81c50482fde839a5942e2a0cb58d504e2"),
    ("draft", "bf16"): ("22d748dc1a03389961471cc61776a460334fb43b4ae9244d613684505be66f68",
            "e04dbe52a1a97444e59fb794bc98a2945efd46f0126882667273b228a38d5565"),
    ("draft", "int4"): ("270477cd5711e3df7d91e3f47b1d0a2ee5466c31ace979da063a58081f7c41ab",
            "21eb3dc61004cdb46b7af3614053123ff9ee6e82fe9866cb1e280bdf4d238bbf"),
    ("draft", "nvfp4"): ("0ddb81788a0b1adbbd594eee10b677b1793d85c80febe2809f02ceb7a5eb7a83",
            "ad34775c82f278b96c357f15ad4d565132333c5376930ad3fd3776c7383f8ec7"),
    ("training", "bf16"): ("b32c86ba930e7a2dc83231aa8e8b7d6f570aa5a3a846a6cab2d71ee4eb2b8363",
            "6a63c72a25faf8d440cb0f7a0799f1df19139f9c99a04b19105869c80348ec22"),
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
        if source not in (SOURCE, CANDLE_SOURCE):
            return files
        consumer = git("rev-parse", "HEAD").decode().strip()
    if not all(isinstance(s, str) and re.fullmatch("[0-9a-f]{40}", s) for s in (source, consumer)):
        raise ValueError("expected exact producer and consumer revisions")
    git("merge-base", "--is-ancestor", source, consumer)
    paths = sorted(p for p in files if "#" not in p)
    changed = set(git("diff", "--name-only", "--no-renames", source, consumer, "--", *paths).decode().splitlines())
    if source not in (SOURCE, CANDLE_SOURCE):
        if changed:
            raise ValueError("independent Glimmer reference source changed")
        return files
    candle = source == CANDLE_SOURCE
    if candle and not receipt and (ref.get("artifact_id"), ref.get("artifact_sha256")) != CANDLE_ARCHIVES.get(kind):
        raise ValueError("wrong Candle W8A16 archive")
    row = (CANDLE_RUNS if candle else RUNS).get(ref["run_id"])
    key = (kind, selection.get("build", "bf16"), selection.get("mode"),
           selection.get("backend") if kind == "draft" else selection.get("gpu"))
    if (not row or row[0] != key or type(ref["run_id"]) is not int
            or type(ref["run_attempt"]) is not int or ref["run_attempt"] != 1
            or (receipt and fmt.digest(selection) != row[1])):
        raise ValueError("unreviewed historical reference request")
    original, audited = CANDLE_CLOSURES[kind] if candle else CLOSURES[key[:2]]
    prior = dict(files)
    # The Candle producer already included this reader and the current
    # projection equations. Reconstruct the original reader as well.
    expected = CHANGED.intersection(paths) | {PATH}
    if candle:
        expected -= {"scripts/ci/glimmer_quant_reference_model.py", "scripts/ci/glimmer_draft_reference.py",
                     "scripts/ci/glimmer_adapter_reference.py", "scripts/tests/test_glimmer_adapter_reference.py"}
    if (changed != expected
            or prior.pop(PATH, None) != hashlib.sha256(git("show", f"{consumer}:{PATH}")).hexdigest()
            or fmt.digest(prior) != audited):
        raise ValueError("unreviewed historical source change")
    for path in (changed if candle else changed - {PATH}):
        prior[path] = hashlib.sha256(git("show", f"{source}:{path}")).hexdigest()
    if fmt.digest(prior) != original:
        raise ValueError("wrong original historical closure")
    return prior


def receipt_files(kind, files, source, run, attempt, request):
    ref = dict(source_sha=source, run_id=run, run_attempt=attempt)
    return checked_files(kind, files, ref, request)
