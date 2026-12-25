"""Only the app's build may prove native MLX Glimmer. No model, build or GPU."""
import json
from pathlib import Path
import tempfile
import unittest

import os
import sys
from unittest.mock import patch

from scripts.ci import glimmer_app_build as app, glimmer_older_mac_native as older, glimmer_quant_native as packed
from scripts.ci import model_inference_proofs as native

CHIP = "Apple M5 Max"
PREPARED = dict(app.PREPARED, metallib_path="/mlx.metallib")
QUANT = "provider::glimmer_proof::glimmer_packed_native_provider"


OLDER = app.FULL_MODEL_ARCHITECTURE


def lines(chip=CHIP, architecture=None):
    """The log of a normal run, or of the whole model with the kernels of an older Mac."""
    imitated = [app.OLDER_MARKER + json.dumps(app.expected(chip, name)) for name in app.IMITATED] if architecture is None else []
    return [app.MARKER + json.dumps(app.expected(chip, architecture)), *imitated]


def publish(folder, text=None, **receipt):
    """What the packed proof's controller downloads, as far as this check reads it."""
    folder.mkdir()
    text = "\n".join(lines()) if text is None else text
    receipt = dict(proof=AppBuild.row, build_preparation=PREPARED, request={}) | receipt
    for name, value in {"receipt.json": json.dumps(receipt), "body.stdout.log": text, "body.stderr.log": ""}.items():
        (folder / name).write_text(value, encoding="utf-8")


def registered():
    """Every registered MLX proof of Glimmer, in all five registries."""
    def rows(value):
        if isinstance(value, dict) and "fqn" in value and "package" in value:
            yield value
        elif isinstance(value, (dict, list)):
            for item in value.values() if isinstance(value, dict) else value:
                yield from rows(item)

    folder = app.ROOT / "scripts/ci"
    for path in [folder / "model-inference-proofs.json", *sorted(folder.glob("glimmer-*-proofs.json"))]:
        for row in rows(json.loads(path.read_text(encoding="utf-8"))):
            if row.get("backend") == "mlx" and row["package"] in ("mlx-llm", "mlx-layers") and "glimmer" in row["fqn"]:
                yield row


class AppBuild(unittest.TestCase):
    row = dict(backend="mlx", fqn=QUANT, **app.APP)

    def test_every_registered_proof_uses_and_checks_the_apps_build(self):
        rows = list(registered())
        self.assertLessEqual(app.EVERY_PATH, {row["fqn"] for row in rows})
        self.assertGreater(len(rows), len(app.EVERY_PATH))
        for row in rows:
            with self.subTest(row["fqn"]):
                self.assertEqual({key: row.get(key) for key in app.APP}, app.APP)
                self.assertEqual(native.cargo_profile(row), "release")
                self.assertEqual(native.mlx_build_deployment(row), "26.2")
                name = row["fqn"].rsplit("::", 1)[1]
                body = (app.ROOT / row["source"]).read_text(encoding="utf-8").split(f"fn {name}(", 1)[1].split("\n}\n", 1)[0]
                if row["fqn"] not in app.EVERY_PATH:
                    self.assertIn("app_build::require();", body.replace("glimmer_app_build", "app_build"))

    def test_the_accelerator_follows_the_chip(self):
        for chip, accelerator in {"Apple M5": True, "Apple M5 Max": True, "Apple M10 Pro": True, "Apple M4 Max": False, "Apple M1": False}.items():
            self.assertIs(app.verify(self.row, PREPARED, "\n".join(lines(chip)))["app"]["nax_available"], accelerator)

    def test_other_builds_are_refused(self):
        text = "\n".join(lines())
        self.assertIsNone(app.verify(dict(backend="candle-cuda", fqn="x"), None, ""))
        for row in (dict(self.row, cargo_profile="debug"), dict(self.row, deployment_target="15.0"), dict(backend="mlx", fqn=QUANT)):
            with self.assertRaisesRegex(ValueError, "not registered"):
                app.verify(row, PREPARED, text)
        for change in (dict(prebuilt="source fallback"), dict(build_type="Debug"), dict(deployment_target="15.0")):
            with self.assertRaisesRegex(ValueError, "not linked"):
                app.verify(self.row, dict(PREPARED, **change), text)
        with self.assertRaisesRegex(ValueError, "not linked"):
            app.verify(self.row, None, text)

    def test_the_binary_must_say_so_itself(self):
        first, *imitated = lines()
        for changed in ([], [first], imitated, [first, first, *imitated], [first, *imitated, imitated[0]], [first, *imitated[1:]]):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                app.verify(self.row, PREPARED, "\n".join(changed))
        for change in (dict(nax_available=False), dict(profile="debug"), dict(deployment_target="15.0"), dict(deployment_target=None),
                       dict(enable_tf32="0"), dict(metal_architecture=OLDER), dict(chip=None), dict(chip="Apple M4"), dict(more=1)):
            with self.assertRaisesRegex(ValueError, "did not run the app's build"):
                app.verify(self.row, PREPARED, "\n".join([app.MARKER + json.dumps(dict(app.expected(CHIP), **change)), *imitated]))
        for index, name in enumerate(app.IMITATED):
            for record in (dict(app.expected(CHIP, name), nax_available=True), dict(app.expected(CHIP, name), imitates=None), app.expected(CHIP)):
                changed = list(imitated)
                changed[index] = app.OLDER_MARKER + json.dumps(record)
                with self.assertRaisesRegex(ValueError, "did not run the app's build"):
                    app.verify(self.row, PREPARED, "\n".join([first, *changed]))
        with self.assertRaisesRegex(ValueError, "did not run the app's build"):
            app.verify(self.row, PREPARED, "\n".join([first, *reversed(imitated)]))
        with self.assertRaisesRegex(ValueError, "different Macs"):
            app.verify(self.row, PREPARED, "\n".join([first, *lines("Apple M6")[1:]]))

    def test_the_two_languages_name_the_same_macs(self):
        rust = (app.ROOT / app.SOURCES[1]).read_text(encoding="utf-8")
        for name, chip in app.IMITATED.items():
            self.assertIn(f'("{name}", "{chip}"),', rust)
            self.assertEqual(app.expected(CHIP, name)["imitates"], f"the kernels of {chip}, not run on one")
        self.assertEqual(rust.count('("applegpu_'), len(app.IMITATED))
        self.assertIn(f'FULL_MODEL_ARCHITECTURE: &str = "{OLDER}"', rust)
        for name in (*app.FULL_MODEL, *app.older_environment(OLDER)):
            self.assertIn(f'"{name}"', rust)

    def test_a_run_with_older_kernels_and_a_normal_one_never_pass_as_each_other(self):
        normal, whole = "\n".join(lines()), "\n".join(lines(architecture=OLDER))
        record = app.verify(self.row, PREPARED, whole, OLDER)
        self.assertEqual((record["app"]["nax_available"], record["app"]["chip"], record["older_mac"]), (False, CHIP, []))
        self.assertIn("not run on one", record["app"]["imitates"])
        for text, architecture in ((normal, OLDER), (whole, None)):
            with self.assertRaises(ValueError):
                app.verify(self.row, PREPARED, text, architecture)
        # Neither by adding the other kind's records.
        with self.assertRaisesRegex(ValueError, "exactly one"):
            app.verify(self.row, PREPARED, normal + "\n" + whole, OLDER)
        with self.assertRaisesRegex(ValueError, "did not run the app's build"):
            app.verify(self.row, PREPARED, "\n".join(lines(architecture=OLDER) + lines()[1:]))
        for row in (dict(self.row, fqn="provider::glimmer_draft_proof::paired_draft"), dict(self.row, backend="candle-cuda")):
            with self.assertRaises(ValueError):
                app.verify(row, PREPARED, whole, OLDER)

    def test_the_request_decides_which_kind_it_is(self):
        self.assertIsNone(app.requested({}))
        self.assertIsNone(app.requested(dict(policy="glimmer-quant-native-mlx-nax-q8-resident-v3")))
        self.assertIsNone(app.requested(dict(policy=dict(backend="darwin-mlx"))))
        self.assertEqual(app.older_environment(None), {})
        for request in (dict(metal_architecture=OLDER), *(dict(policy=name) for name in older.POLICIES)):
            self.assertEqual(app.requested(request), OLDER)
        for value in (None, "", "applegpu_g13s", "applegpu_g17s"):
            with self.assertRaisesRegex(ValueError, "registered older Mac"):
                app.requested(dict(metal_architecture=value))

    def test_a_published_folder_is_read_again(self):
        whole = "\n".join(lines(architecture=OLDER))
        named = dict(policy=next(iter(older.POLICIES)))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            publish(root / "app")
            self.assertEqual(app.verify_folder(root / "app")["app"]["chip"], CHIP)
            publish(root / "older", whole, request=named)
            self.assertEqual(app.verify_folder(root / "older")["app"]["metal_architecture"], OLDER)
            for name, text, request in (("silent", "", {}), ("older as normal", whole, {}), ("normal as older", None, named)):
                publish(root / name, text, request=request)
                with self.subTest(name), self.assertRaises(ValueError):
                    app.verify_folder(root / name)

    def test_a_refused_proof_keeps_its_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            publish(root / "good")
            self.assertEqual(app.verify_or_set_aside(root / "good", root / "unused")["app"]["chip"], CHIP)
            self.assertFalse((root / "unused").exists())
            publish(root / "bad", build_preparation=dict(prebuilt="source fallback"))
            with self.assertRaisesRegex(ValueError, "not linked with the app's MLX"):
                app.verify_or_set_aside(root / "bad", root / "diagnostic")
            self.assertFalse((root / "bad").exists())
            self.assertEqual({path.name for path in (root / "diagnostic").iterdir()},
                             {"refused-build-receipt.json", "body.stdout.log", "body.stderr.log"})

    def test_the_mlx_build_is_checked_before_the_model_runs(self):
        app.require_prepared(self.row, PREPARED)
        app.require_prepared(dict(self.row, backend="candle-cuda"), dict(prebuilt="not applicable"))
        for wrong in (None, dict(prebuilt="source fallback"), dict(PREPARED, build_type="Debug"), dict(PREPARED, deployment_target="15.0")):
            with self.assertRaisesRegex(ValueError, "not linked with the app's MLX"):
                app.require_prepared(self.row, wrong)
        for name in ("glimmer_native.py", "glimmer_native_training.py"):
            text = (app.ROOT / "scripts/ci" / name).read_text(encoding="utf-8").replace(" ", "")
            self.assertIn("native.prepare_build(proof,env)\napp_build.require_prepared(proof,preparation)\n", text)
        # The sealed controllers of these two cannot check it themselves.
        fetch = f"scripts/fetch-prebuilt-mlx.sh --deployment-target {app.APP['deployment_target']} --build-type Release\n"
        for name, proof in (("quant", '"scripts/ci/$GLIMMER_CONTROLLER.py" --execute'), ("bf16", "scripts/ci/glimmer_bf16_native.py --execute")):
            text = (app.ROOT / f".github/workflows/glimmer-{name}-native.yml").read_text(encoding="utf-8")
            self.assertEqual(text.count(fetch), 1)
            self.assertLess(text.index(fetch), text.index(proof))
        text = (app.ROOT / packed.WORKFLOW).read_text(encoding="utf-8")
        self.assertEqual(text.count("glimmer-quant-native-diagnostic-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"), 1)


class OlderMac(unittest.TestCase):
    source = "a" * 40

    def request(self, name, **changes):
        ref = dict(source_sha="b" * 40, run_id=7, run_attempt=1, artifact_id=8, artifact_sha256="c" * 64)
        build, mode = ("mlx_q8", "native-bf16kv") if "-q8-" in name else ("int4", "w4a8-q4kv")
        return dict(selection=packed.SELECTION, source_sha=self.source, backend="mlx", policy=name, build=build, mode=mode,
                    download_missing=True, quant_reference=dict(ref, run_id=9), bf16_reference=ref,
                    layer_residency="resident", offload_policy="resident") | changes

    def test_only_the_policy_name_differs_from_the_normal_run(self):
        before = dict(packed.POLICIES)
        for name in older.POLICIES:
            request = self.request(name)
            with self.assertRaises(ValueError):
                packed.exact_request(request, self.source)  # Unknown outside this controller.
            normal = dict(request, policy=name.replace(OLDER + "-", "").replace("q8-resident-v1", "q8-resident-v3"))
            with older.registered():
                self.assertEqual(packed.exact_request(request, self.source), packed.exact_request(normal, self.source))
                self.assertEqual(packed.runner_for(request), packed.runner_for(normal))
                self.assertIsNone(packed.component_controller(request))
                for change in (dict(layer_residency="sequential"), dict(offload_policy="sequential"), dict(backend="candle-cuda"),
                               dict(build="int4" if request["build"] == "mlx_q8" else "mlx_q8")):
                    with self.assertRaises(ValueError):
                        packed.exact_request(dict(request, **change), self.source)
        with self.assertRaisesRegex(RuntimeError, "x"), older.registered():
            raise RuntimeError("x")
        self.assertEqual(packed.POLICIES, before)

    def test_the_controller_forces_the_kernels_only_for_its_own_policies(self):
        seen = {}

        def execute(document):
            seen.update(document=document, environment={key: os.environ.get(key) for key in app.older_environment(OLDER)})

        def run(request, phase):
            with patch.dict(os.environ, MODEL_PROOF_REQUEST=json.dumps(request)), patch.object(packed, "require_caller") as caller, \
                    patch.object(packed, "plan", side_effect=lambda value, source: dict(request=value)), \
                    patch.object(packed, "execute", side_effect=execute), patch("builtins.print"), \
                    patch.object(sys, "argv", ["x", "--request-env", "MODEL_PROOF_REQUEST", "--expected-sha", self.source, phase]):
                older.main()
                caller.assert_called_once()

        for name in older.POLICIES:
            run(self.request(name), "--plan")
            self.assertEqual(seen, {})
            run(self.request(name), "--execute")
            self.assertEqual(seen["document"]["request"]["policy"], name)
            self.assertEqual(seen["environment"], app.older_environment(OLDER))
            seen.clear()
        with self.assertRaisesRegex(ValueError, "only the policies of an older Mac"):
            run(self.request("glimmer-quant-native-mlx-nax-q8-resident-v3"), "--execute")
        self.assertEqual(seen, {})

    def test_the_workflow_selects_the_controller_by_the_policy(self):
        text = (app.ROOT / packed.WORKFLOW).read_text(encoding="utf-8")
        self.assertIn("contains(fromJSON(inputs.request).policy, '-applegpu_') && 'glimmer_older_mac_native' || 'glimmer_quant_native'", text)
        self.assertEqual(text.count('"scripts/ci/$GLIMMER_CONTROLLER.py"'), 2)
        for name in older.POLICIES:
            self.assertIn("-applegpu_", name)
        self.assertFalse([name for name in packed.POLICIES if "-applegpu_" in name])


if __name__ == "__main__":
    unittest.main()
