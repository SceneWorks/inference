"""Source-only routing contracts; never dispatch, probe a device or execute a model."""
from pathlib import Path
import os
import copy
import hashlib
import json
import sys
import posixpath
import shlex
import re
import subprocess
import tempfile
import unittest
import yaml
from scripts.ci import glimmer_bf16_native, glimmer_mac, glimmer_native, glimmer_native_training, glimmer_quant_native
from scripts.ci.real_weights_workflow import inline_text as real_weights_inline_text

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / '.github/workflows'


def document(name):
    source = (WORKFLOWS / name).read_text(encoding='utf-8')
    if name == 'real-weights.yml':
        source = real_weights_inline_text(source, ROOT)
    value = yaml.safe_load(source)
    if name == 'model-inference-proofs.yml':
        for step in value['jobs']['prove']['steps']:
            command = step.get('run', '')
            if command.startswith(('. ./scripts/ci/real-weights/model-proof-execute/',
                                   'source scripts/ci/real-weights/model-proof-execute/')):
                path = command.split(' ', 1)[1].removeprefix('./')
                step['run'] = (ROOT / path).read_text(encoding='utf-8')
    return value


def yue_metal_launcher_errors(job, expected_cwd, wait_seconds, names):
    """Resolve the controller shell exactly as Actions does from each step's cwd."""
    errors = []
    seen = set()
    checkouts = {step.get('with', {}).get('path'): step.get('with', {})
                 for step in job['steps'] if 'checkout@' in step.get('uses', '')}
    if not {'control', expected_cwd}.issubset(checkouts):
        errors.append('missing controller/engine/app checkout paths')
    if checkouts.get('engine', {}).get('ref') != '${{ inputs.expected_engine_sha }}':
        errors.append('engine checkout must retain its exact frozen source ref')
    if expected_cwd == 'app' and checkouts.get('app', {}).get('ref') != '${{ inputs.expected_app_sha }}':
        errors.append('app checkout must retain its exact frozen source ref')
    for step in job['steps']:
        if step.get('name') not in names:
            continue
        seen.add(step['name'])
        cwd = step.get('working-directory', job.get('defaults', {}).get('run', {}).get('working-directory', '.'))
        command = shlex.split(step.get('shell', ''))
        expected = ['python3.12', '-I', '../control/scripts/ci/inference_metal_launcher.py',
                    '--wait-seconds', str(wait_seconds), '--', '/bin/bash',
                    '--noprofile', '--norc', '-eo', 'pipefail', '{0}']
        if command != expected or '${{' in step.get('shell', ''):
            errors.append('launcher, admission budget or isolated Bash flags changed')
        if cwd != expected_cwd or len(command) < 3 or posixpath.normpath(posixpath.join(cwd, command[2])) != 'control/scripts/ci/inference_metal_launcher.py':
            errors.append('launcher does not resolve from the frozen working directory')
    if seen != names:
        errors.append('missing selected Metal proof step')
    return errors


class ModelWorkflowRoutes(unittest.TestCase):
    def test_new_endpoint_is_manual_only_and_existing_endpoint_bridges_exact_feature_ref(self):
        proof = document('model-inference-proofs.yml')
        events = proof.get('on', proof.get(True))
        self.assertEqual(set(events), {'workflow_dispatch'})
        inputs = events['workflow_dispatch']['inputs']
        self.assertEqual(set(inputs), {'backend', 'request', 'flux1_pair', 'stage_pinned_assets'})
        self.assertEqual(inputs['flux1_pair']['options'],
                         ['none', 'tier1', 'tier2', 'conditional-tier1', 'eng4b-tier1', 'eng4b-tier2',
                          'eng4b-conditional-tier1'])
        self.assertIn("inputs.flux1_pair == 'eng4b-tier1'", proof['env']['MODEL_PROOF_SCRIPT'])
        self.assertIn("inputs.flux1_pair == 'eng4b-tier2'", proof['env']['MODEL_PROOF_SCRIPT'])
        self.assertIn("inputs.flux1_pair == 'eng4b-conditional-tier1'", proof['env']['MODEL_PROOF_SCRIPT'])
        self.assertIn("inputs.flux1_pair == 'none' && fromJSON(inputs.request).selection == 'sga-dec1-pilots' && 'sga_dec1_pilot_comparison.py'",
                      proof['env']['MODEL_PROOF_SCRIPT'])
        dec1_baseline = [step for step in proof['jobs']['prove']['steps']
                         if step.get('with', {}).get('path') == 'sga-dec1-baseline']
        self.assertEqual(len(dec1_baseline), 1)
        self.assertEqual(dec1_baseline[0]['if'], "matrix.asset_setup == 'sga-dec1-pilot-comparison'")
        self.assertEqual(dec1_baseline[0]['with']['ref'], '89c06f33a51d72ae7104db7cf2eacd80273e93a4')
        self.assertIs(dec1_baseline[0]['with']['persist-credentials'], False)
        baselines = {step['if']: step['with']['ref'] for step in proof['jobs']['prove']['steps']
                     if step.get('with', {}).get('path') == 'flux1-baseline'}
        self.assertEqual(baselines, {
            "matrix.asset_setup == 'flux1-comparison'": "2b09938e33370915d4f853389961709b8bbf8bf9",
            "matrix.asset_setup == 'flux1-eng4b-comparison'": "e86b8d5fc493c16b2d9d852e0c9ecbdefee58294",
            "matrix.asset_setup == 'flux1-eng4b-terminal-comparison'": "be45bdf746c5d4a12d4db76f9653b8686e7f33f8",
        })
        self.assertEqual(inputs['flux1_pair']['default'], 'none')
        # Opt-in asset setup for the inventory job only; never on by default.
        self.assertEqual(inputs['stage_pinned_assets']['type'], 'boolean')
        self.assertIs(inputs['stage_pinned_assets']['default'], False)
        inventory = proof['jobs']['inventory']
        self.assertIn('stage_pinned_assets', inventory['env']['STAGE_FLAG'])
        runs = [step['run'] for step in inventory['steps'] if 'flux1_conditional_asset_inventory.py' in str(step.get('run', ''))]
        self.assertEqual(len(runs), 2)
        self.assertTrue(all('STAGE_FLAG' in run for run in runs))
        self.assertFalse(any('stage_pinned_assets' in str(job) for name, job in proof['jobs'].items()
                             if name != 'inventory'))
        self.assertNotIn('concurrency', proof)
        bridge = document('real-weights.yml')
        inputs = bridge.get('on', bridge.get(True))['workflow_dispatch']['inputs']
        self.assertLessEqual(len(inputs), 25)
        self.assertIn('model-inference-proofs', inputs['profile']['options'])
        plan = bridge['jobs']['model-proof-plan']
        self.assertEqual(plan['if'], "github.event_name == 'workflow_dispatch' && inputs.profile == 'model-inference-proofs'")
        command = next(step for step in plan['steps'] if step.get('id') == 'plan')
        self.assertEqual(command['env']['MODEL_PROOF_BINDING'], '${{ inputs.ios_pricing_compile_binding }}')
        self.assertIn('--binding-env MODEL_PROOF_BINDING', command['run'])
        self.assertNotIn('fromJSON(inputs.ios_pricing_compile_binding)', command['run'])
        self.assertIn('github.run_id', bridge['concurrency']['group'])
        self.assertIn('github.run_attempt', bridge['concurrency']['group'])

    def test_nano_capture_is_manual_only_and_cannot_enter_rust_execution(self):
        workflow = document("model-inference-proofs.yml")
        selector = "nemochonk-reference"
        script = workflow["env"]["MODEL_PROOF_SCRIPT"]
        self.assertIn(f"selection == '{selector}' && 'nemochonk_proof.py'", script)
        guarded = workflow["jobs"]["glimmer-reference"]
        self.assertIn("github.event_name == 'workflow_dispatch'", guarded["if"])
        self.assertIn(f'"{selector}"', guarded["if"])
        self.assertIn("needs.plan.outputs.matrix", guarded["runs-on"])
        self.assertIn(f"selection != '{selector}'", workflow["jobs"]["prove"]["if"])
        execution = next(step for step in guarded["steps"] if "--execute" in step.get("run", ""))
        self.assertIn(r'"scripts\ci\%MODEL_PROOF_SCRIPT%"', execution["run"])
        self.assertIn("--require-hashes", execution["run"])
        self.assertIn("--expected-sha \"%GITHUB_SHA%\"", execution["run"])
        self.assertIn("env.REFERENCE_FAMILY", guarded["steps"][-1]["with"]["path"])

    def test_fresh_source_routes_are_exact_and_only_video_receives_the_hosted_plan_hash(self):
        workflow = document("model-inference-proofs.yml")
        plan = workflow["jobs"]["plan"]
        steps = plan["steps"]
        setup = next(s for s in steps if s.get("id") == "plan")
        python = setup["run"].split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]
        selectors = ("wan-curated-tier1", "mochi-tier1", "scail2-tier1")
        for selector in selectors:
            self.assertIn(selector, workflow["env"]["MODEL_PROOF_SCRIPT"])
            self.assertIn(selector, steps[0]["with"]["fetch-depth"])
        # SW-F407 retired SVD: the former "mochi-svd-tier1" selector routes nowhere.
        self.assertNotIn("mochi-svd-tier1", json.dumps(workflow))
        self.assertIn("fromJSON(inputs.request).glimmer_reference", steps[0]["with"]["fetch-depth"])
        self.assertIn("fromJSON(inputs.request).nemochonk_reference", steps[0]["with"]["fetch-depth"])
        for selector in (*selectors, "scail2-plural-fit", "hub-snapshots", "glimmer-native", "nemochonk-native", "glimmer-reference",
                         "registered", "mochi-tier1-other", "mochi-svd-tier1"):
            with self.subTest(selector=selector), tempfile.TemporaryDirectory() as location:
                root = Path(location)
                data = {"runner": ["expected"], "asset_setup": selector}
                if selector == "scail2-plural-fit":
                    data.update(protocol="scail2-plural-fit-v1", asset_setup="hub-snapshots")
                if selector == "nemochonk-native":
                    data.update(nemochonk_reference={"source_sha": "b" * 40}, asset_setup="hub-snapshots")
                if selector == "glimmer-native":
                    data.update(glimmer_reference={"source_sha": "a" * 40}, asset_setup="hub-snapshots")
                (root / "model-proof-plan.json").write_text(json.dumps(data), encoding="utf-8")
                output = root / "output"
                subprocess.run([sys.executable, "-I", "-"], input=python, text=True, check=True,
                               env=dict(os.environ, RUNNER_TEMP=location, GITHUB_OUTPUT=str(output)), encoding="utf-8")
                row, = json.loads(output.read_text(encoding="utf-8").removeprefix("matrix="))["include"]
                self.assertEqual(row["paired_source"], selector in selectors)
                video = selector in (*selectors, "scail2-plural-fit")
                self.assertEqual(row["glimmer"], selector == "glimmer-native")
                self.assertEqual(row["nano"], selector == "nemochonk-native")
                self.assertEqual(row["fresh_source"], video or selector in ("glimmer-native", "nemochonk-native"))
                digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                self.assertEqual(row["video_plan_sha256"], digest if video else "")
        self.assertEqual(workflow["jobs"]["prove"]["env"]["VIDEO_TIER1_PLAN_SHA256"], "${{ matrix.video_plan_sha256 }}")

    def test_local_proof_actions_resolve_from_an_exact_checkout_on_a_clean_windows_workspace(self):
        # `uses: ./...` resolves against GITHUB_WORKSPACE, not MODEL_PROOF_CWD. On a clean
        # workspace only directories that an earlier checkout of this exact revision created exist.
        from scripts.tests.test_ci_workflow_policy import evaluate_condition

        job = document("model-inference-proofs.yml")["jobs"]["prove"]
        cwd = job["env"]["MODEL_PROOF_CWD"]
        self.assertEqual(cwd, "${{ matrix.fresh_source && format('paired-src-{0}-{1}', github.run_id, "
                              "github.run_attempt) || '.' }}")
        for fresh in (True, False):
            for os_name in ("Windows", "macOS", "Linux"):
                with self.subTest(fresh_source=fresh, os=os_name):
                    values = {"runner.os": os_name, "matrix.fresh_source": fresh,
                              "matrix.paired_source": fresh, "matrix.asset_setup": "hub-snapshots"}
                    model_cwd = "paired-src-7-1" if fresh else "."
                    checkouts, actions = [], []
                    for step in job["steps"]:
                        uses = step.get("uses", "")
                        if not (uses.startswith("actions/checkout@") or uses.startswith("./")):
                            continue
                        if "if" in step and not evaluate_condition(step["if"], values):
                            continue
                        if uses.startswith("./"):
                            actions.append(uses)
                            top = posixpath.normpath(uses).split("/")[0]
                            exact = [path for path, ref in checkouts if ref == "${{ github.sha }}"]
                            root = "." if top.startswith(".") else top
                            self.assertIn(root, exact, f"{uses} has no exact checkout at {root}")
                            continue
                        path = step.get("with", {}).get("path", ".")
                        path = model_cwd if path == "${{ env.MODEL_PROOF_CWD }}" else path
                        checkouts.append((posixpath.normpath(path), step.get("with", {}).get("ref")))
                    windows = os_name == "Windows"
                    self.assertEqual(len(actions), int(windows))
                    if windows and fresh:
                        self.assertEqual(actions, ["./proof-storage-action/.github/actions/cleanup-runner-storage"])
                        sparse = next(s for s in job["steps"] if s.get("with", {}).get("path") == "proof-storage-action")
                        self.assertEqual(sparse["with"]["sparse-checkout"], ".github/actions/cleanup-runner-storage")
                        self.assertIs(sparse["with"]["persist-credentials"], False)
                    elif windows:
                        self.assertEqual(actions, ["./.github/actions/cleanup-runner-storage"])

    @unittest.skipUnless(os.name == "posix", "uses local Git and Bash; does not contact Actions")
    def test_video_and_glimmer_checkouts_survive_a_reused_promisor_repository(self):
        job = document("model-inference-proofs.yml")["jobs"]["prove"]
        steps = job["steps"]
        create = next(s for s in steps if s.get("id") == "fresh_checkout")
        source = next(s for s in steps if s.get("id") == "source")
        cleanup = next(s for s in steps if s.get("name") == "Remove the owned proof checkout")
        self.assertEqual(create["if"], "matrix.fresh_source")
        self.assertIn("matrix.fresh_source && format('paired-src-{0}-{1}', github.run_id, github.run_attempt) || '.'", job["env"]["MODEL_PROOF_CWD"])
        self.assertEqual(source["with"]["path"], "${{ env.MODEL_PROOF_CWD }}")
        self.assertEqual(source["with"]["ref"], "${{ github.sha }}")
        self.assertEqual(source["with"]["fetch-depth"],
                         "${{ (matrix.paired_source || matrix.glimmer || matrix.nano) && '0' || (env.MODEL_PROOF_SCRIPT == 'sga_adapter_comparison.py'"
                         " || env.MODEL_PROOF_SCRIPT == 'sga_terminal_comparison.py'"
                         " || env.MODEL_PROOF_SCRIPT == 'sga_dec1_pilot_comparison.py') && '128' || '1' }}")
        self.assertIs(source["with"]["persist-credentials"], False)
        self.assertLess(steps.index(create), steps.index(source))
        self.assertEqual(cleanup["if"], "always() && steps.fresh_checkout.outcome == 'success'")
        evidence = next(s for s in steps if s.get("id") == "evidence")
        self.assertEqual(evidence["if"], "always() && (!matrix.fresh_source || steps.source.outcome == 'success')")
        artifact = next(s for s in steps if "glimmer_reference_artifact.py" in s.get("run", ""))
        self.assertEqual(artifact["if"], "matrix.glimmer")
        nano = next(s for s in steps if "nemochonk_reference_artifact.py" in s.get("run", ""))
        self.assertEqual(nano["if"], "matrix.nano")
        self.assertEqual(artifact["working-directory"], source["with"]["path"])
        slots = {s["shell"]: s for s in steps if s.get("name") == "Use the dev-host build slot"}
        self.assertIn('--worktree "$PWD"', slots["bash"]["run"])
        self.assertIn("-Worktree $PWD.Path", slots["powershell"]["run"])
        for step in steps:
            if step.get("working-directory"):
                self.assertEqual(step["working-directory"], source["with"]["path"])
            # Script commands for fresh checkouts must resolve inside the selected source.
            if (step.get("name") in {"Install reviewed CPython 3.12 on Windows", "Select Rustup proxies on Linux and macOS",
                    "Select real pinned Rust toolchain on Windows", "Report actual host and pinned toolchain (no model execution)",
                    "Validate owned evidence tree before any upload", "Use the dev-host build slot"} or "Run exact registered model tests" in step.get("name", "")
                    or "Stage and bind declared pinned Hub snapshots" in step.get("name", "")):
                self.assertEqual(step.get("working-directory"), source["with"]["path"])

        with tempfile.TemporaryDirectory() as temporary:
            origin = Path(temporary) / "origin"
            workspace = Path(temporary) / "workspace"
            def git(path, *args):
                return subprocess.check_output(["git", "-c", "user.name=proof-test", "-c", "user.email=proof@localhost",
                                                "-C", str(path), *args], text=True).strip()
            origin.mkdir()
            git(origin, "init", "-q", "-b", "main")
            git(origin, "config", "uploadpack.allowFilter", "true")
            git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
            git(origin, "commit", "-q", "--allow-empty", "-m", "history")
            (origin / "source").write_text("before migration", encoding="utf-8")
            git(origin, "add", "source")
            git(origin, "commit", "-qm", "trusted base")
            base = git(origin, "rev-parse", "HEAD")
            (origin / "source").write_text("after migration", encoding="utf-8")
            git(origin, "commit", "-qam", "candidate")
            head = git(origin, "rev-parse", "HEAD")
            git(origin, "clone", "-q", "--depth=2", "--filter=blob:none", "--no-checkout", origin.as_uri(), str(workspace))
            git(workspace, "checkout", "-q", "--detach", head)
            self.assertEqual(git(workspace, "config", "remote.origin.promisor"), "true")
            git(workspace, "remote", "set-url", "origin", (origin.parent / "offline").as_uri())
            legacy = subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(workspace),
                                     str(origin.parent / "reused-clone")], capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(legacy.returncode, 0)
            self.assertIn("promisor", legacy.stderr)

            marker = workspace / "listener-owned"
            marker.write_text("preserve", encoding="utf-8")
            env = dict(os.environ, GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="3", MODEL_PROOF_CWD="paired-src-42-3")
            def run_step(step, check=True):
                return subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], cwd=workspace,
                                      env=env, check=check, capture_output=True)
            run_step(create)
            self.assertNotEqual(run_step(create, check=False).returncode, 0)
            owned = workspace / env["MODEL_PROOF_CWD"]
            git(owned, "init", "-q")
            git(owned, "remote", "add", "origin", origin.as_uri())
            # Pinned checkout v5 uses this full-history refspec without --unshallow on fresh repos.
            git(owned, "fetch", "-q", "--prune", "--no-recurse-submodules", "origin",
                "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*")
            git(owned, "checkout", "-q", "--detach", head)
            git(owned, "merge-base", "--is-ancestor", base, head)
            self.assertEqual(git(owned, "rev-parse", "HEAD"), head)
            self.assertNotEqual(git(owned, "rev-parse", "HEAD^{tree}"), git(owned, "rev-parse", base + "^{tree}"))
            self.assertEqual(git(owned, "rev-parse", "HEAD^{tree}"), git(origin, "rev-parse", "HEAD^{tree}"))
            self.assertEqual(git(owned, "rev-parse", "--is-shallow-repository"), "false")
            env["MODEL_PROOF_CWD"] = "."
            self.assertNotEqual(run_step(cleanup, check=False).returncode, 0)
            self.assertTrue(owned.is_dir())
            env["MODEL_PROOF_CWD"] = owned.name
            run_step(cleanup)
            self.assertFalse(owned.exists())
            self.assertEqual(git(workspace, "rev-parse", "--is-shallow-repository"), "true")
            self.assertEqual(git(workspace, "rev-parse", "HEAD"), head)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

            # SCAIL needs a complete tip tree for its fixture overlay, but no
            # paired migration base. Reproduce checkout v5's SHA-only fetch.
            run_step(create)
            git(owned, "init", "-q")
            git(owned, "fetch", "-q", "--no-tags", "--depth=1", origin.as_uri(), head)
            git(owned, "checkout", "-q", "--detach", "FETCH_HEAD")
            self.assertEqual(git(owned, "rev-parse", "--is-shallow-repository"), "true")
            scratch = origin.parent / "scail-build"
            git(owned, "clone", "--quiet", "--shared", "--no-checkout", str(owned), str(scratch))
            git(scratch, "checkout", "--quiet", "--detach", head)
            self.assertEqual(git(scratch, "rev-parse", "HEAD^{tree}"), git(origin, "rev-parse", head + "^{tree}"))
            (scratch / "source").write_text("fixture overlay", encoding="utf-8")
            self.assertEqual((owned / "source").read_text(encoding="utf-8"), "after migration")
            run_step(cleanup)
            self.assertFalse(owned.exists())
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_owned_paths_and_runner_context_are_step_not_job_environment(self):
        for filename, name in (('model-inference-proofs.yml', 'prove'), ('real-weights.yml', 'model-proof-execute')):
            with self.subTest(workflow=filename):
                job = document(filename)['jobs'][name]
                self.assertNotIn('MODEL_PROOF_EVIDENCE', job['env'])
                self.assertNotIn('MODEL_PROOF_RUNNER_ENVIRONMENT', job['env'])
                setup = next(step for step in job['steps'] if step.get('name') == 'Set owned proof paths and actual runner environment')
                self.assertIn('${{ runner.temp }}', setup['env']['OWNED_PROOF_EVIDENCE'])
                self.assertEqual(setup['env']['ACTUAL_RUNNER_ENVIRONMENT'], '${{ runner.environment }}')
                validator = next(step for step in job['steps'] if step.get('id') == 'evidence')
                uploads = [
                    step for step in job['steps']
                    if step.get('uses', '').startswith('actions/upload-artifact@')
                    and step.get('with', {}).get('path') == '${{ env.MODEL_PROOF_EVIDENCE }}'
                ]
                self.assertEqual(len(uploads), 1)
                upload = uploads[0]
                self.assertLess(job['steps'].index(validator), job['steps'].index(upload))
                self.assertIn('--verify-artifacts', validator['run'])
                self.assertIn("steps.evidence.outcome == 'success'", upload['if'])

    def test_proof_endpoints_select_rustup_before_reporting_or_building(self):
        selected = []
        bridge_raw = yaml.safe_load((WORKFLOWS / 'real-weights.yml').read_text(encoding='utf-8'))
        dedicated_raw = yaml.safe_load((WORKFLOWS / 'model-inference-proofs.yml').read_text(encoding='utf-8'))
        for name in ('Select real pinned Rust toolchain on Windows',
                     'Report actual host and pinned toolchain (no model execution)'):
            bridge_step = next(step for step in bridge_raw['jobs']['model-proof-execute']['steps']
                               if step.get('name') == name)
            dedicated_step = next(step for step in dedicated_raw['jobs']['prove']['steps']
                                  if step.get('name') == name)
            self.assertEqual(bridge_step['run'], dedicated_step['run'])
        for filename, name in (('model-inference-proofs.yml', 'prove'), ('real-weights.yml', 'model-proof-execute')):
            steps = document(filename)['jobs'][name]['steps']
            posix = next(step for step in steps if step.get('name') == 'Select Rustup proxies on Linux and macOS')
            windows = next(step for step in steps if step.get('name') == 'Select real pinned Rust toolchain on Windows')
            report = next(step for step in steps if step.get('name') == 'Report actual host and pinned toolchain (no model execution)')
            self.assertEqual(posix['if'], "runner.os != 'Windows'")
            self.assertEqual(windows['if'], "runner.os == 'Windows'")
            self.assertEqual(windows['shell'], 'powershell')
            self.assertIn('rust-toolchain.toml', windows['run'])
            self.assertIn("@('cargo', 'rustc')", windows['run'])
            self.assertIn('MODEL_PROOF_RUST_BIN=', windows['run'])
            self.assertIn('$env:GITHUB_PATH', windows['run'])
            self.assertIn('$proofRustupHome', windows['run'])
            self.assertIsNone(re.search(r'(?im)^\s*\$(?:home|env:home)\s*=', windows['run']))
            self.assertNotIn('CARGO_HOME', windows['run'])
            self.assertLess(steps.index(posix), steps.index(report))
            self.assertLess(steps.index(windows), steps.index(report))
            self.assertIn('cargo --version --verbose', report['run'])
            self.assertIn('rustc -vV', report['run'])
            self.assertIn('command -v cargo', report['run'])
            self.assertIn('command -v rustc', report['run'])
            # Both endpoints run the same selector; the Wan route runs it in its fresh checkout.
            selected.append(tuple({k: v for k, v in s.items() if k != "working-directory"} for s in (posix, windows)))
        self.assertEqual(selected[0], selected[1])

    def test_bridge_preserves_iris_asset_setup_from_validated_plan(self):
        bridge = document('real-weights.yml')['jobs']
        dedicated = document('model-inference-proofs.yml')['jobs']['prove']
        plan = next(step for step in bridge['model-proof-plan']['steps'] if step.get('id') == 'plan')
        self.assertIn('"asset_setup":p["asset_setup"]', plan['run'])
        steps = bridge['model-proof-execute']['steps']
        for platform, backend in (('macOS', 'mlx'), ('Windows', 'candle-cuda')):
            step = next(step for step in steps if step.get('name') ==
                        f'Verify pinned Iris quant snapshots on {"macOS" if platform == "macOS" else "Windows"}')
            self.assertIn("matrix.asset_setup == 'iris-quant'", step['if'])
            self.assertIn(f'--backend {backend}', step['run'])
            self.assertEqual(step, next(item for item in dedicated['steps'] if item.get('name') == step['name']))
            self.assertLess(steps.index(step), next(i for i, item in enumerate(steps)
                              if item.get('name', '').startswith('Run exact registered model tests')))

    @unittest.skipUnless(os.name == 'posix', 'POSIX shell mock; Windows selector is source-checked')
    def test_rustup_selection_precedes_shadow_tools_and_rejects_missing_proxy(self):
        steps = document('model-inference-proofs.yml')['jobs']['prove']['steps']
        command = next(step['run'] for step in steps if step.get('name') == 'Select Rustup proxies on Linux and macOS')
        for custom_home, missing_proxy in ((False, False), (True, False), (True, True)):
            with self.subTest(custom_home=custom_home, missing_proxy=missing_proxy), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                home = root / 'home'
                cargo_home = root / 'custom cargo' if custom_home else home / '.cargo'
                rustup_bin = cargo_home / 'bin'
                shadow = root / 'shadow'
                rustup_bin.mkdir(parents=True)
                shadow.mkdir()
                for tool in ('cargo', 'rustc', 'rustup'):
                    (shadow / tool).write_text('#!/bin/sh\nprintf shadow\\n\n', encoding='utf-8')
                    (shadow / tool).chmod(0o755)
                    if missing_proxy and tool == 'rustc':
                        continue
                    (rustup_bin / tool).write_text('#!/bin/sh\nprintf rustup\\n\n', encoding='utf-8')
                    (rustup_bin / tool).chmod(0o755)
                destination = root / 'github-path'
                env = dict(os.environ, HOME=str(home), PATH=str(shadow) + os.pathsep + os.environ['PATH'], GITHUB_PATH=str(destination))
                env.pop('CARGO_HOME', None)
                if custom_home:
                    env['CARGO_HOME'] = str(cargo_home)
                result = subprocess.run(['/bin/bash', '-eo', 'pipefail', '-c', command], env=env, capture_output=True, text=True, encoding="utf-8")
                if missing_proxy:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(destination.exists())
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(destination.read_text(encoding='utf-8'), str(rustup_bin) + '\n')
                    env['PATH'] = str(rustup_bin) + os.pathsep + env['PATH']
                    resolved = subprocess.run(['/bin/bash', '-c', 'command -v cargo; command -v rustc; command -v rustup'], env=env, capture_output=True, text=True, check=True, encoding="utf-8")
                    self.assertEqual(resolved.stdout.splitlines(), [str(rustup_bin / tool) for tool in ('cargo', 'rustc', 'rustup')])

    @unittest.skipUnless(os.name == 'posix', 'POSIX shell mock; Windows selector is source-checked')
    def test_hosted_macos_selects_the_homebrew_rustup_proxies(self):
        steps = document('model-inference-proofs.yml')['jobs']['prove']['steps']
        command = next(step['run'] for step in steps if step.get('name') == 'Select Rustup proxies on Linux and macOS')
        for environment, selected in (('github-hosted', True), ('self-hosted', False)):
            with self.subTest(environment=environment), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                brew_rustup = root / 'homebrew' / 'opt' / 'rustup'
                (brew_rustup / 'bin').mkdir(parents=True)
                tools = root / 'tools'
                tools.mkdir()
                (tools / 'brew').write_text(f'#!/bin/sh\n[ "$*" = "--prefix rustup" ] && printf "%s\\n" "{brew_rustup}"\n', encoding='utf-8')
                (tools / 'brew').chmod(0o755)
                for tool in ('cargo', 'rustc', 'rustup'):
                    (brew_rustup / 'bin' / tool).write_text('#!/bin/sh\n', encoding='utf-8')
                    (brew_rustup / 'bin' / tool).chmod(0o755)
                destination = root / 'github-path'
                env = dict(os.environ, HOME=str(root / 'home'), PATH=str(tools) + os.pathsep + os.environ['PATH'],
                           GITHUB_PATH=str(destination), RUNNER_OS='macOS', MODEL_PROOF_RUNNER_ENVIRONMENT=environment)
                env.pop('CARGO_HOME', None)
                result = subprocess.run(['/bin/bash', '-eo', 'pipefail', '-c', command], env=env, capture_output=True, text=True, encoding='utf-8')
                if selected:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(destination.read_text(encoding='utf-8'), str(brew_rustup / 'bin') + '\n')
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(destination.exists())

    def test_kv_gpu_boundaries_retain_frozen_targets_and_include_controller_lease(self):
        workflow = document('kv-poc-campaign.yml')
        seen = set()
        for name, job in workflow['jobs'].items():
            for step in job.get('steps', []):
                command = step.get('run', '')
                if ('.github/kv-poc/phase.sh run ' not in command
                        and command.strip() not in ('bash .github/kv-poc/probe.sh', 'bash .github/kv-poc/build.sh models',
                                                    'bash .github/kv-poc/build.sh w2-models', 'bash .github/kv-poc/build.sh w2-inputs')):
                    continue
                seen.add(name)
                self.assertIn('python3.12 -I', step['shell'])
                self.assertIn('scripts/ci/inference_metal_launcher.py', step['shell'])
                self.assertIn('--wait-seconds', step['shell'])
                self.assertIn('{0}', step['shell'])
                checkout = next(item for item in job['steps'] if 'checkout@' in item.get('uses', ''))
                self.assertEqual(set(checkout['with']['sparse-checkout'].splitlines()), {'.github', 'scripts/ci'})
        self.assertTrue(seen)

    def test_yue_precision_uses_controller_helper_without_changing_frozen_engine_workdir(self):
        cases = (('yue2-precision-proof.yml', 'engine', 14400,
                  {'Run exactly one Metal precision test with external sampling'}),
                 ('yue2-app-precision-profile.yml', 'app', 28800,
                  {'Install pinned BF16 model and both decoders through the app, without acceptance cases',
                   'Capture exactly seven Metal app precision profiles'}))
        for filename, cwd, budget, names in cases:
            job = document(filename)['jobs']['metal']
            self.assertEqual(yue_metal_launcher_errors(job, cwd, budget, names), [])
            for field, value in (('shell', 'bash'),
                                 ('shell', 'python3.12 -I "${{ github.workspace }}/control/scripts/ci/inference_metal_launcher.py" --wait-seconds 14400 -- /bin/bash -e {0}'),
                                 ('working-directory', 'control')):
                mutated = copy.deepcopy(job)
                step = next(step for step in mutated['steps'] if step.get('name') in names)
                step[field] = value
                self.assertTrue(yue_metal_launcher_errors(mutated, cwd, budget, names))
            for before, after in (('../control/', './control/'), ('-I ', ''),
                                  (str(budget), '1'), ('--noprofile ', '')):
                mutated = copy.deepcopy(job)
                step = next(step for step in mutated['steps'] if step.get('name') in names)
                step['shell'] = step['shell'].replace(before, after)
                self.assertTrue(yue_metal_launcher_errors(mutated, cwd, budget, names))
        ci = document('ci.yml')['jobs']['macos-nax']
        self.assertIn('inference_metal_launcher.py', ci['defaults']['run']['shell'])
        self.assertTrue(ci['defaults']['run']['shell'].endswith('/bin/bash -e {0}'))


class GlimmerMacChoice(unittest.TestCase):
    """`glimmer_mac` picks one Mac for one dispatch. Without it every label stays as planned."""
    # Profile, its plan step, and the job that runs the model for MLX.
    ROUTES = {'glimmer-quant-native': ('plan', 'native'), 'glimmer-adapter-native': ('plan', 'native'),
              'glimmer-draft-native': ('plan', 'native'), 'glimmer-bf16-native': ('plan', 'native'),
              'glimmer-native-training': ('plan', 'native'), 'glimmer-memory-terminal': ('metadata', 'mlx')}
    CUDA = ['self-hosted', 'windows', 'cuda', 'real-weights']
    MAC = ['self-hosted', 'macOS', 'ARM64']
    # The labels of the registered Macs on 2026-12-28, without the weight sets that no proof asks for.
    MACS = {'nax-macos': {*MAC, 'nax', 'real-weights', 'rw-llm'},
            'nax-macos-2': {*MAC, 'nax', 'real-weights', 'rw-llm', 'cv-validation'},
            'nax-macos-3': {*MAC, 'nax'},
            'devworks-mac-mlx-qualification': {*MAC, 'real-weights', 'rw-llm', 'cv-validation'}}

    def planned(self, profile):
        """Every MLX label set the controller of this profile can plan."""
        quant = glimmer_quant_native
        hosts = [quant.runner_for(dict(backend='mlx', policy=name))
                 for name in (*(name for name in quant.POLICIES if '-mlx-' in name), *quant.MLX_STEP_POLICIES)]
        hosts = [list(value) for value in sorted(set(map(tuple, hosts)))]
        self.assertEqual(len(hosts), 3)
        nax = glimmer_bf16_native.native.NAX_ROUTES['nax']['labels']
        return {'glimmer-bf16-native': [nax, nax + [glimmer_bf16_native.CV_LABEL]],
                'glimmer-native-training': [glimmer_native_training.guard.RUNNERS['mlx'],
                                            [*self.MAC, 'cv-validation', 'rw-llm', 'real-weights']],
                'glimmer-memory-terminal': [[*self.MAC, 'rw-llm']]}.get(profile, hosts)

    def dispatch(self, profile, backend, planned, choice):
        """Run the real inline script of the plan job, then resolve `runs-on` of the model job."""
        jobs = document(profile + '.yml')['jobs']
        step_id, name = self.ROUTES[profile]
        step, = [step for step in jobs['plan']['steps'] if step.get('id') == step_id]
        # The caller cannot pass the choice: the controllers fix its `with:` to one line.
        self.assertEqual(step['env']['GLIMMER_MAC'], '${{ github.event.inputs.glimmer_mac }}')
        script, = re.findall(r"<<'PYTHON'\n(.*?)\nPYTHON\n", step['run'], re.S)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = dict(runner=planned, backend=backend, build='bf16', proof={}, native_files={}, request=dict(policy='p'))
            stem = 'glimmer-memory' if step_id == 'metadata' else profile
            (root / f'{stem}-plan.json').write_text(json.dumps(plan), encoding='utf-8')
            result = subprocess.run([sys.executable, '-I', '-'], input=script, encoding='utf-8', capture_output=True, cwd=ROOT,
                                    env=os.environ | dict(RUNNER_TEMP=str(root), GITHUB_OUTPUT=str(root / 'out'), GLIMMER_MAC=choice))
            if result.returncode:
                raise ValueError(result.stderr)
            outputs = dict(line.split('=', 1) for line in (root / 'out').read_text(encoding='utf-8').splitlines())
        self.assertEqual(jobs['plan']['outputs']['runner'], '${{ steps.%s.outputs.runner }}' % step_id)
        self.assertEqual(jobs[name]['runs-on'], '${{ fromJSON(needs.plan.outputs.runner) }}')
        self.assertIn(jobs[name]['needs'], ('plan', ['plan']))
        return json.loads(outputs['runner']), outputs

    def test_the_input_is_optional_and_off_by_default(self):
        inputs = document('real-weights.yml')[True]['workflow_dispatch']['inputs']
        choice = inputs[glimmer_mac.INPUT]
        self.assertEqual((choice['type'], choice['required'], choice['default'], choice['options']),
                         ('choice', False, glimmer_mac.ANY, [glimmer_mac.ANY, glimmer_mac.CV_VALIDATION]))
        self.assertLessEqual(len(inputs), 25)

    def test_every_mlx_proof_keeps_its_labels_or_asks_for_the_one_mac(self):
        for profile in self.ROUTES:
            for planned in self.planned(profile):
                with self.subTest(profile=profile, planned=planned):
                    # An older dispatch has no such input, which reads as an empty value.
                    for off in ('', 'any'):
                        same, before = self.dispatch(profile, 'mlx', planned, off)
                        self.assertEqual(same, planned)
                    chosen, after = self.dispatch(profile, 'mlx', planned, 'cv-validation')
                    self.assertEqual(chosen[:len(planned)], planned)
                    self.assertEqual(sorted(chosen), sorted({*planned, 'nax', 'cv-validation'}))
                    self.assertEqual([mac for mac, carried in self.MACS.items() if carried >= set(chosen)], ['nax-macos-2'])
                    # The plan digest, which the model job checks again, does not depend on the choice.
                    self.assertEqual(before | dict(runner=None), after | dict(runner=None))

    def test_cuda_and_unknown_values_are_refused(self):
        for profile in self.ROUTES:
            with self.subTest(profile=profile):
                self.assertEqual(self.dispatch(profile, 'candle-cuda', self.CUDA, 'any')[0], self.CUDA)
                with self.assertRaisesRegex(ValueError, 'MLX proofs only'):
                    self.dispatch(profile, 'candle-cuda', self.CUDA, 'cv-validation')
                for value in ('nax-macos', 'CV-VALIDATION', 'cv-validation ', 'true', '["x"]'):
                    with self.assertRaisesRegex(ValueError, 'must be any or cv-validation'):
                        self.dispatch(profile, 'mlx', self.planned(profile)[0], value)
        cuda = document('glimmer-memory-terminal.yml')['jobs']['cuda']
        self.assertEqual(cuda['runs-on'], self.CUDA)

    def test_the_controllers_accept_the_caller_and_an_event_with_the_choice(self):
        text = (WORKFLOWS / 'real-weights.yml').read_text(encoding='utf-8')
        glimmer_quant_native.caller_fragment(text)
        glimmer_native_training.caller(text)
        for kind in ('adapter', 'draft', 'bf16'):
            glimmer_native.caller_fragment(kind, text)
        source, request = 'a'*40, {'source_sha': 'a'*40}
        with tempfile.TemporaryDirectory() as directory:
            event = Path(directory) / 'event.json'
            env = dict(GITHUB_ACTIONS='true', GITHUB_EVENT_NAME='workflow_dispatch', GITHUB_REPOSITORY='SceneWorks/inference',
                       GITHUB_REF='refs/heads/x', GITHUB_SHA=source, GITHUB_WORKFLOW_SHA=source, GITHUB_EVENT_PATH=str(event),
                       GITHUB_WORKFLOW_REF='SceneWorks/inference/.github/workflows/real-weights.yml@refs/heads/x')

            def write(profile, field):
                event.write_text(json.dumps(dict(inputs={'profile': profile, field: json.dumps(request),
                                                         glimmer_mac.INPUT: glimmer_mac.CV_VALIDATION})), encoding='utf-8')
            write(glimmer_quant_native.SELECTION, glimmer_quant_native.INPUT)
            glimmer_quant_native.require_caller(env, request, source)
            write(glimmer_native_training.NAME, glimmer_native_training.FIELD)
            glimmer_native_training.require_caller(env, request, source)
            for kind in ('adapter', 'draft', 'bf16'):
                write(glimmer_native.selection(kind), glimmer_native.INPUT)
                glimmer_native.require_caller(kind, env, request, source)


class RawCudaProofAggregation(unittest.TestCase):
    PROOFS = {
        'raw_streaming': 'training_attention::tests::streaming_forward_backward_matches_composable',
        'raw_reference': 'reference_training_attention::tests::dense_reference_forward_backward_matches_composable',
        'raw_rms': 'train::norm::ownership_tests::shared_rms_contracts_match_composable',
        'raw_rope': 'train::krea_ops::tests::rms_rope_forward_backward_matches_composable',
        'raw_graph': 'train::norm::ownership_tests::graph_retaining_norm_rope_attention_fallbacks',
        'raw_half': 'train::projection::tests::half_precision_keeps_output_scale_rounding',
    }

    def assert_contract(self, job):
        steps = {step.get('id'): step for step in job['steps'] if step.get('id')}
        gate = steps['raw_proofs_gate']
        self.assertEqual(gate['if'], 'always()')
        self.assertFalse(gate.get('continue-on-error', False))
        self.assertEqual(gate['shell'], 'bash')
        self.assertEqual(set(gate['env'].values()),
                         {f'${{{{ steps.{key}.outcome }}}}' for key in self.PROOFS})
        for key, selector in self.PROOFS.items():
            step = steps[key]
            self.assertIs(step['continue-on-error'], True)
            # Runs even after the package test step fails, so its own outcome is known; failure is
            # normalized only until the final outcome gate.
            self.assertEqual(step['if'], "${{ !cancelled() && steps.gpu1.outcome == 'success' "
                                         "&& steps.cuda_build_space.outcome == 'success' }}")
            self.assertIn(selector + ' -- --exact --ignored --nocapture', step['run'])
            self.assertIn('test result: ok. 1 passed; 0 failed; 0 ignored;', step['run'])
            self.assertLess(job['steps'].index(step), job['steps'].index(gate))
        self.assertEqual(steps['raw_graph']['env']['CANDLE_GRAD_DO_NOT_DETACH'], '1')
        self.assertNotIn('CANDLE_GRAD_DO_NOT_DETACH', job.get('env', {}))
        self.assertFalse(job.get('continue-on-error', False))

    def test_six_independent_exact_proofs_have_a_non_suppressed_outcome_gate(self):
        workflow = document('ci.yml')
        job = workflow['jobs']['windows-cuda']
        self.assert_contract(job)
        for field, value in [('if', 'success()'), ('continue-on-error', True)]:
            mutated = copy.deepcopy(job)
            gate = next(step for step in mutated['steps'] if step.get('id') == 'raw_proofs_gate')
            gate[field] = value
            with self.assertRaises(AssertionError):
                self.assert_contract(mutated)
        mutated = copy.deepcopy(job)
        gate = next(step for step in mutated['steps'] if step.get('id') == 'raw_proofs_gate')
        gate['env'] = {key: value.replace('.outcome', '.conclusion') for key, value in gate['env'].items()}
        with self.assertRaises(AssertionError):
            self.assert_contract(mutated)
        self.assertIn('windows-cuda', workflow['jobs']['gate']['needs'])
        self.assertIn('always()', workflow['jobs']['gate']['if'])

    def test_raw_only_dispatch_is_explicit_validated_and_preserves_default_full_suite(self):
        from scripts.tests.test_ci_workflow_policy import evaluate_policy, posix_shell
        workflow = document('ci.yml')
        flag = workflow[True]['workflow_dispatch']['inputs']['raw_training_math_only']
        self.assertEqual(flag['type'], 'boolean')
        self.assertIs(flag['default'], False)
        job = workflow['jobs']['windows-cuda']
        broad = {'Build Candle CUDA packages', 'Test Candle CUDA packages',
                 'Test LLM-only CUDA bundle', 'Test LLM+audio CUDA bundle'}
        skipped = {step['name'] for step in job['steps']
                   if step.get('if') == '${{ !inputs.raw_training_math_only }}'}
        self.assertEqual(skipped, broad)
        for raw_only in [False, True]:
            for step in job['steps']:
                if step.get('name') in broad:
                    expression = step['if'].removeprefix('${{').removesuffix('}}').strip()
                    self.assertEqual(evaluate_policy(expression, lanes_include_cuda=True,
                                                     event_name='workflow_dispatch', head_repository='',
                                                     dispatch_lanes='windows-cuda', raw_training_math_only=raw_only),
                                     not raw_only)
        self.assert_contract(job)  # all six exact proofs still run in either mode
        self.assertNotIn('raw_training_math_only', str(workflow['jobs']['windows-cuda-check']))
        validation = next(step for step in workflow['jobs']['changes']['steps']
                          if step.get('name') == 'Validate manual raw-only selection')
        self.assertNotIn('if', validation)
        self.assertFalse(validation.get('continue-on-error', False))
        shell = posix_shell()
        if shell is None:
            self.skipTest('POSIX shell unavailable')
        for lane in ['all', 'windows-cuda', 'windows-gpu-diagnostic']:
            for raw_only in [False, True]:
                result = subprocess.run([shell, '-e', '-c', validation['run']],
                                        env={**os.environ, 'EVENT_NAME': 'workflow_dispatch',
                                             'DISPATCH_LANES': lane, 'RAW_ONLY': str(raw_only).lower()},
                                        capture_output=True, text=True, encoding='utf-8', timeout=10)
                self.assertEqual(result.returncode == 0, not raw_only or lane == 'windows-cuda')
                # Invalid diagnostic+raw-only still creates the validation job;
                # the normal diagnostic does not start the CI lane fan-out.
                changes = evaluate_policy(workflow['jobs']['changes']['if'], lanes_include_cuda=False,
                                          event_name='workflow_dispatch', head_repository='',
                                          dispatch_lanes=lane, raw_training_math_only=raw_only)
                self.assertEqual(changes, lane != 'windows-gpu-diagnostic' or raw_only)
        self.assertIn('inputs.raw_training_math_only', workflow['jobs']['gate']['if'])
        self.assertIn('!inputs.raw_training_math_only', workflow['jobs']['windows-gpu-diagnostic']['if'])

    def test_real_aggregate_script_rejects_each_failed_skipped_or_missing_proof(self):
        # Execute only the tiny gate over mocked status strings, never a cargo,
        # tensor, GPU, or model command. Use the existing cross-platform shell finder.
        from scripts.tests.test_ci_workflow_policy import posix_shell
        shell = posix_shell()
        if shell is None:
            self.skipTest('POSIX shell unavailable')
        workflow = document('ci.yml')
        gate = next(step for step in workflow['jobs']['windows-cuda']['steps']
                    if step.get('id') == 'raw_proofs_gate')
        names = list(gate['env'])
        def run(outcomes):
            return subprocess.run([shell, '-e', '-o', 'pipefail', '-c', gate['run']],
                                  env={**os.environ, **outcomes}, capture_output=True,
                                  text=True, encoding='utf-8', timeout=10)
        success = dict.fromkeys(names, 'success')
        self.assertEqual(run(success).returncode, 0)
        for name in names:
            for outcome in ['failure', 'cancelled', 'skipped', '']:
                with self.subTest(name=name, outcome=outcome):
                    result = run({**success, name: outcome})
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(f'::error::{name}', result.stdout)
                    # A proof that did not run is reported as such, never as a failure.
                    if outcome == 'failure':
                        self.assertIn(f'::error::{name} raw CUDA proof failed', result.stdout)
                    else:
                        self.assertIn(f'::error::{name} raw CUDA proof did not run', result.stdout)
        # An unsuppressed failure in windows-cuda must also fail the top CI gate.
        ci_gate = workflow['jobs']['gate']['steps'][0]
        result = subprocess.run([shell, '-e', '-o', 'pipefail', '-c', ci_gate['run']],
                                env={**os.environ, 'RESULTS': 'success failure skipped'},
                                capture_output=True, text=True, encoding='utf-8', timeout=10)
        self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
