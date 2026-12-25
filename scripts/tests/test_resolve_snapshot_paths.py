import re
import copy
import unittest
from pathlib import Path

import yaml

from scripts.ci.real_weights_workflow import inline_text as real_weights_inline_text
from scripts.release.resolve_snapshot_paths import resolve
from scripts.tests.test_manual_model_workflow_relocation import (
    CURRENT_STEP_DIGESTS, REPINNED_UPLOAD_ARTIFACT, REVIEWED_ACTION_PINS,
    UPLOAD_ARTIFACT_V4, UPLOAD_ARTIFACT_V7, digest, receipt_action_pins,
    receipt_markers, receipt_upload_pin, receipt_windows_slot,
)


WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/real-weights.yml"
RESOLVE_STEP = "Resolve runner-local snapshot paths"
REPORT_STEP = "Report runner disk headroom"
REPORT_SCRIPT = "scripts/ci/report_runner_disk_headroom.sh"
REPORT_SCRIPT_PATH = Path(__file__).resolve().parents[2] / REPORT_SCRIPT


# SW-7611 packs Glimmer Q8 on either Mac that stores the LLM set. Only publishing needs the second label.
GLIMMER_Q8_ROUTE = (
    "${{ fromJSON(toJSON(fromJSON(inputs.glimmer_q8_request).publish) == 'true' && "
    """'["self-hosted","macOS","ARM64","rw-llm","cv-validation"]' || """
    """'["self-hosted","macOS","ARM64","rw-llm"]') }}"""
)


class ResolveTests(unittest.TestCase):
    def test_leading_tilde_resolves_against_the_runner_home(self) -> None:
        self.assertEqual(
            resolve("~/.cache/huggingface/hub/models--x/snapshots/y", "/Users/MTrefry"),
            "/Users/MTrefry/.cache/huggingface/hub/models--x/snapshots/y",
        )

    def test_a_path_containing_spaces_survives(self) -> None:
        self.assertEqual(
            resolve("~/Library/Application Support/SceneWorks/oracles/x", "/Users/mt"),
            "/Users/mt/Library/Application Support/SceneWorks/oracles/x",
        )

    def test_absolute_posix_values_pass_through_untouched(self) -> None:
        """This is what lets each variable be flipped to `~/` on its own, with no cutover."""
        value = "/Users/michael/.cache/huggingface/hub/models--x/snapshots/y"
        self.assertEqual(resolve(value, "/Users/MTrefry"), value)

    def test_absolute_windows_values_pass_through_untouched(self) -> None:
        """The CUDA pool's `E:\\huggingface\\hub` values must never be rewritten."""
        value = r"E:\huggingface\hub\models--x\snapshots\y"
        self.assertEqual(resolve(value, "/Users/MTrefry"), value)

    def test_a_bare_tilde_and_an_interior_tilde_are_distinguished(self) -> None:
        self.assertEqual(resolve("~", "/Users/mt"), "/Users/mt")
        # Only a LEADING `~/` is a home reference; `~` inside a path is a literal character.
        self.assertEqual(resolve("/srv/we~ird/x", "/Users/mt"), "/srv/we~ird/x")


class WorkflowWiringTests(unittest.TestCase):
    """Every macOS job that reads a snapshot variable must resolve it before consuming it.

    A job that reads one of these variables without the step is not a loud failure — on the
    box whose home matches the variable it passes, and it only breaks once the OTHER macOS
    runner claims that job. That is exactly the kind of gap a scheduled weekly lane hides,
    so it is asserted here rather than left to review.
    """

    def setUp(self) -> None:
        self.workflow = yaml.safe_load(real_weights_inline_text())
        self.raw = real_weights_inline_text()

    def macos_jobs_reading_variables(self) -> dict[str, set[str]]:
        """Map each macOS job to the ENV VAR NAMES it defines from a `vars.` reference.

        Keying on the env var name rather than the repository variable name is the whole
        correctness of this check. `mlx-request-memory-scope` defines
        `MAGE_REQUEST_SCOPE_SNAPSHOT: ${{ vars.MAGE_SNAPSHOT }}` — the names differ. The
        resolver rewrites ENVIRONMENT variables, so handing it `MAGE_SNAPSHOT` there resolves
        nothing at all and the job receives a literal `~/...` path. An earlier version of this
        test compared variable names against variable names and passed while that exact bug
        was live, which is why it now derives the expected set from `env` keys.
        """
        found: dict[str, set[str]] = {}
        for name, job in self.workflow["jobs"].items():
            runs_on = job.get("runs-on") or []
            if "macOS" not in runs_on:
                continue
            if runs_on == GLIMMER_Q8_ROUTE:
                # Its one variable is a model root, which stage_pinned_hub_snapshots.resolve_hub_root expands itself.
                self.assertEqual((name, [key for key, value in job["env"].items() if "vars." in value]),
                                 ("glimmer-q8", ["MODEL_PROOF_HUB_ROOT"]))
                continue
            names = {
                key
                for key, value in (job.get("env") or {}).items()
                if re.search(r"vars\.[A-Z0-9_]+", str(value))
            }
            if names:
                found[name] = names
        return found

    def test_no_step_reads_a_variable_directly(self) -> None:
        """A `${{ vars.X }}` inside a step is expanded by Actions, not read from the
        environment, so the resolve step cannot reach it — it would keep the literal `~/`."""
        for name, job in self.workflow["jobs"].items():
            if "macOS" not in (job.get("runs-on") or []):
                continue
            for index, step in enumerate(job.get("steps", [])):
                with self.subTest(job=name, step=index):
                    self.assertNotRegex(
                        yaml.dump(step),
                        r"vars\.[A-Z0-9_]+",
                        f"{name} step {index} reads a variable directly, bypassing the resolver",
                    )

    def test_every_macos_job_reading_variables_resolves_them(self) -> None:
        for name, variables in self.macos_jobs_reading_variables().items():
            with self.subTest(job=name):
                steps = self.workflow["jobs"][name]["steps"]
                resolvers = [s for s in steps if s.get("name") == RESOLVE_STEP]
                self.assertEqual(
                    len(resolvers), 1, f"{name} must carry exactly one {RESOLVE_STEP!r} step"
                )
                resolved = set(re.findall(r"[A-Z0-9_]{4,}", resolvers[0]["run"]))
                missing = variables - resolved
                self.assertFalse(
                    missing, f"{name} reads {sorted(missing)} without resolving them"
                )

    def test_the_resolve_step_precedes_every_consumer(self) -> None:
        for name in self.macos_jobs_reading_variables():
            with self.subTest(job=name):
                steps = self.workflow["jobs"][name]["steps"]
                index = next(
                    i for i, s in enumerate(steps) if s.get("name") == RESOLVE_STEP
                )
                for step in steps[:index]:
                    body = yaml.dump(step)
                    self.assertNotIn(
                        "SNAPSHOT",
                        body.upper().replace("RESOLVE RUNNER-LOCAL SNAPSHOT PATHS", ""),
                        f"{name} consumes a snapshot path before resolving it",
                    )

    def test_windows_jobs_are_left_alone(self) -> None:
        """The CUDA pool's values are absolute Windows paths; resolving them is a no-op."""
        for name, job in self.workflow["jobs"].items():
            runs_on = job.get("runs-on") or []
            if "windows" not in runs_on:
                continue
            with self.subTest(job=name):
                names = [s.get("name") for s in job.get("steps", [])]
                self.assertNotIn(RESOLVE_STEP, names)


def headroom_wiring_errors(workflow: dict) -> list[str]:
    """Return every way the headroom report has drifted from the resolve step it shadows.

    Kept as a free function so the mutation twin below can feed it a doctored workflow and
    prove the gate actually discriminates, rather than passing because it checks nothing.
    """
    errors: list[str] = []
    for name, job in workflow["jobs"].items():
        steps = job.get("steps", [])
        names = [step.get("name") for step in steps]
        if RESOLVE_STEP not in names:
            # No `~/`-relative snapshot to cost, so no report is owed. This is what excuses
            # the `rw-chroma` and `rw-sa3` lanes: they materialize into `RUNNER_TEMP` and
            # never touch the shared Hugging Face cache the report exists to account for.
            if REPORT_STEP in names:
                errors.append(f"{name} reports headroom without resolving any snapshot path")
            continue
        if names.count(REPORT_STEP) != 1:
            errors.append(f"{name} must carry exactly one {REPORT_STEP!r} step")
            continue

        resolve_at = names.index(RESOLVE_STEP)
        report_at = names.index(REPORT_STEP)
        report = steps[report_at]

        # Ordering: the report reads RESOLVED absolute paths, and it has to be a record of
        # what the box held BEFORE the transfer, so it sits strictly between the two.
        if not resolve_at < report_at:
            errors.append(f"{name} reports headroom before resolving the paths it reports")
        materialize = [
            i for i, step in enumerate(names) if str(step).startswith("Materialize")
        ]
        if materialize and not report_at < materialize[0]:
            errors.append(f"{name} reports headroom after the transfer it is meant to precede")

        # The two lists must name the same variables: a lane that resolves a snapshot the
        # report omits silently stops accounting for it, which is exactly the drift that
        # left `mlx-media`'s cache root and three Mage snapshots unreported when this step
        # was first written.
        resolved = steps[resolve_at]["run"].split()[2:]
        reported = report["run"].split()[1:]
        if resolved != reported:
            errors.append(
                f"{name} resolves {resolved} but reports {reported}"
            )

        if report["run"].split()[0] != REPORT_SCRIPT:
            errors.append(f"{name} does not call {REPORT_SCRIPT}")
        # Report-only means report-only: this step must never be able to red the lane.
        if report.get("continue-on-error") is not True:
            errors.append(f"{name} lets a report-only step fail the job")
    return errors


class ReportHeadroomWiringTests(unittest.TestCase):
    """Every lane that resolves a snapshot path must also record what holding it costs.

    Neither box is reachable from the other and `gh api /orgs/.../actions/runners` needs
    `admin:org`, so a run log is the only measurement of either Mac's disk anyone gets --
    and `release/real-weight-models.toml` records `size_class`, never bytes, so the cost is
    not derivable from the repo. A lane that resolves without reporting is silently exempt
    from that accounting, which is a gap only a scheduled weekly lane would hide.
    """

    def setUp(self) -> None:
        self.workflow = yaml.safe_load(real_weights_inline_text())

    def test_the_report_script_is_committed_executable(self) -> None:
        """`continue-on-error` keeps a lost exec bit from redding a lane, but the step would
        still record nothing, so the bit itself is asserted rather than assumed."""
        self.assertTrue(REPORT_SCRIPT_PATH.is_file(), f"{REPORT_SCRIPT} is missing")
        self.assertTrue(
            REPORT_SCRIPT_PATH.stat().st_mode & 0o111,
            f"{REPORT_SCRIPT} is committed without an executable bit",
        )

    def test_every_resolving_lane_reports_what_it_costs(self) -> None:
        self.assertEqual(headroom_wiring_errors(self.workflow), [])

    def test_headroom_wiring_discriminates_mutations(self) -> None:
        """The positive case alone cannot tell "the wiring is right" from "the gate is inert"."""
        import copy

        def doctor(mutate) -> dict:
            workflow = copy.deepcopy(self.workflow)
            steps = workflow["jobs"]["candle-audio-chatterbox"]["steps"]
            index = [s.get("name") for s in steps].index(REPORT_STEP)
            mutate(workflow, steps, index)
            return workflow

        def drop_step(_workflow, steps, index):
            del steps[index]

        def drop_a_variable(_workflow, steps, index):
            steps[index]["run"] = " ".join(steps[index]["run"].split()[:-1])

        def allow_failure(_workflow, steps, index):
            steps[index]["continue-on-error"] = False

        def move_after_materialize(_workflow, steps, index):
            steps.append(steps.pop(index))

        def call_something_else(_workflow, steps, index):
            steps[index]["run"] = "true " + " ".join(steps[index]["run"].split()[1:])

        def report_without_resolving(workflow, _steps, _index):
            steps = workflow["jobs"]["same-l-metal"]["steps"]
            steps.insert(0, {"name": REPORT_STEP, "run": f"{REPORT_SCRIPT} X"})

        mutations = {
            "report step deleted": drop_step,
            "a resolved variable goes unreported": drop_a_variable,
            "report-only step can red the lane": allow_failure,
            "report moved after the transfer": move_after_materialize,
            "report no longer calls the script": call_something_else,
            "a non-resolving lane reports anyway": report_without_resolving,
        }
        for mutation, mutate in mutations.items():
            with self.subTest(mutation=mutation):
                self.assertNotEqual(
                    headroom_wiring_errors(doctor(mutate)),
                    [],
                    f"the gate accepted a workflow where {mutation}",
                )


KNOWN_WEIGHT_SET_LABELS = {
    "rw-mage",
    "rw-sa3",
    "rw-krea",
    "rw-audio",
    "rw-llm",
    "rw-chroma",
    "rw-starvector",
}


# Reuse the source-preservation receipts for committed-fixture execution. These
# are command contracts, independent of job names: an added snapshot reader or
# changed controller no longer matches and must select a provisioned weight set.
FIXTURE_ROUTES = {
    ('macOS', CURRENT_STEP_DIGESTS['moss-edit-metal']):
        "github.event_name == 'workflow_dispatch' && inputs.profile == 'moss-edit-metal'",
    ('windows', CURRENT_STEP_DIGESTS['moss-edit-cuda']):
        "github.event_name == 'workflow_dispatch' && inputs.profile == 'moss-edit-cuda'",
    ('windows', CURRENT_STEP_DIGESTS['synthetic-w4a8-cuda']):
        "github.event_name == 'workflow_dispatch' && (inputs.profile == 'synthetic-w4a8-cuda' || inputs.profile == 'synthetic-w4a8-both')",
}
REPINNED_FIXTURE_ROUTES = {
    (platform, receipt): route
    for (platform, receipt), route in FIXTURE_ROUTES.items()
    if receipt in {CURRENT_STEP_DIGESTS[name] for name in REPINNED_UPLOAD_ARTIFACT}
}


def committed_fixture_route(job, platform):
    steps = receipt_action_pins(receipt_markers(job.get('steps', [])))
    if platform == 'windows':
        # SW-7254: the exact dev-host slot step changes where Cargo builds, not what runs.
        steps = receipt_windows_slot(steps)
    if platform == 'macOS':
        # The relocation receipt predates the reviewed python3.12 spelling.
        # Match that receipt only after rejecting the unpinned old interpreter.
        for step in steps:
            command = step.get('run', '')
            if re.search(r'\bpython3\s', command):
                return False
            if 'run' in step:
                step['run'] = command.replace('python3.12 ', 'python3 ')
    expected = FIXTURE_ROUTES.get((platform, digest(steps)))
    if expected is None:
        # sc-27365: only the MOSS receipts predate the upload-artifact repin.
        expected = REPINNED_FIXTURE_ROUTES.get((platform, digest(receipt_upload_pin(steps))))
    return expected is not None and job.get('if') == expected


def primary_cpu_cache_route_errors(job):
    """The pinned CPU converter fetches into the runner cache of whichever Mac `rw-chroma` selects."""
    errors = []
    if job.get('runs-on') != ['self-hosted', 'macOS', 'ARM64', 'nax', 'rw-chroma']:
        errors.append('CPU cache conversion must select the rw-chroma label set')
    if job.get('if') != "github.event_name == 'workflow_dispatch' && inputs.profile == 'ios-prequant'":
        errors.append('CPU cache conversion must remain explicitly dispatched')
    if any('RUNNER_NAME' in step.get('run', '') for step in job.get('steps', [])):
        errors.append('CPU cache conversion must not check which Mac it landed on')
    if job.get('env', {}).get('IOS_PREQUANT_BINDING') != '${{ inputs.ios_pricing_compile_binding }}':
        errors.append('CPU conversion lost its frozen source/route binding')
    return errors


def cuda_weight_route_errors(workflow):
    errors = []
    for name, job in workflow['jobs'].items():
        labels = job.get('runs-on') or []
        fixture = committed_fixture_route(job, 'windows')
        if not fixture and 'windows' not in [label.lower() for label in labels]:
            continue
        if fixture:
            if labels != ['self-hosted', 'windows', 'cuda']:
                errors.append(f'{name} changed its committed-fixture CUDA pool selector')
        elif 'real-weights' not in labels:
            errors.append(f'{name} requires provisioned snapshots or a reviewed committed-fixture route')
    return errors


def weight_set_label_errors(workflow: dict) -> list[str]:
    """Return weight-set routing violations, including drift in the one local exception."""
    errors: list[str] = []
    macos = {
        name: job
        for name, job in workflow["jobs"].items()
        if "macOS" in (job.get("runs-on") or [])
        or committed_fixture_route(job, 'macOS')
        or any(step.get('run', '').strip() == 'python3.12 -I scripts/ci/ios_prequant.py'
               for step in job.get('steps', []))
    }
    if not macos:
        return ["found no macOS jobs — the label scheme moved"]

    for name, job in macos.items():
        runs_on = job.get("runs-on") or []
        if name == "glimmer-q8":
            if runs_on != GLIMMER_Q8_ROUTE or job.get("if") != (
                "github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-q8'"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name == "mlx-qwen-image-2-1":
            # Expand only this exact dispatch choice. Other expressions still fail below.
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ inputs.qwen_image_2_1_lora_runner || 'rw-mage' }}"]
            inputs = workflow.get(True, {}).get("workflow_dispatch", {}).get("inputs", {})
            choice = inputs.get("qwen_image_2_1_lora_runner", {})
            if (runs_on != expected or choice.get("type") != "choice"
                    or choice.get("default") != "rw-mage"
                    or choice.get("options") != ["rw-mage", "rw-starvector"]
                    or job.get("if") != "github.event_name == 'workflow_dispatch' && inputs.profile == 'qwen-image-2-1-lora-mlx'"):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name == "mlx-minimax-h3-image-publish":
            # SW-7104: `rw-mage` by default; exactly one dispatch-only profile family picks
            # `rw-starvector` (the `-nax-macos` profiles, both stages or `-pe` only).
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ startsWith(inputs.profile, 'minimax-h3-image-publish-mlx-nax-macos') && "
                        "'rw-starvector' || 'rw-mage' }}"]
            if runs_on != expected or job.get("if") != (
                "github.event_name == 'workflow_dispatch' && "
                "(inputs.profile == 'minimax-h3-image-publish' || "
                "inputs.profile == 'minimax-h3-image-publish-mlx' || "
                "inputs.profile == 'minimax-h3-image-publish-mlx-pe' || "
                "inputs.profile == 'minimax-h3-image-publish-mlx-nax-macos' || "
                "inputs.profile == 'minimax-h3-image-publish-mlx-nax-macos-pe')"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name == "mlx-minimax-h3-image-refmod":
            # SW-7366: `rw-mage` by default; the two dispatch-only `-cv-validation` profiles pick that label.
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ endsWith(inputs.profile, '-cv-validation') && 'cv-validation' || 'rw-mage' }}"]
            if runs_on != expected or job.get("if") != (
                "github.event_name == 'workflow_dispatch' && "
                "(inputs.profile == 'minimax-h3-image-refmod' || "
                "inputs.profile == 'minimax-h3-image-refmod-mlx' || "
                "inputs.profile == 'minimax-h3-image-refmod-cv-validation' || "
                "inputs.profile == 'minimax-h3-image-refmod-mlx-cv-validation')"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name in ("mlx-qwen4", "mlx-qwen4-tiers"):
            # LoRA qualification uses cv-validation. Other requests choose it explicitly.
            request = "fromJSON(inputs.qwen4_request || '{}')"
            cv_validation = f"{request}.mac_runner == 'cv-validation'"
            if name == "mlx-qwen4":
                cv_validation = f"({request}.lora || {cv_validation})"
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ " + cv_validation + " && 'cv-validation' || 'rw-llm' }}"]
            profile = {"mlx-qwen4": "qwen4-mlx", "mlx-qwen4-tiers": "qwen4-tiers-mlx"}[name]
            if runs_on != expected or job.get("if") != (
                f"github.event_name == 'workflow_dispatch' && inputs.profile == '{profile}'"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name in ("mlx-gemma4", "mlx-gemma4-tiers", "mlx-gemma4-verify-tiers"):
            # SW-7414 / SW-7416: `rw-llm` by default; the dispatched request can pick `cv-validation`.
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ fromJSON(inputs.gemma4_request || '{}').mac_runner == 'cv-validation' "
                        "&& 'cv-validation' || 'rw-llm' }}"]
            profile = {
                "mlx-gemma4": "gemma4-mlx",
                "mlx-gemma4-tiers": "gemma4-tiers-mlx",
                "mlx-gemma4-verify-tiers": "gemma4-verify-tiers-mlx",
            }[name]
            if runs_on != expected or job.get("if") != (
                f"github.event_name == 'workflow_dispatch' && inputs.profile == '{profile}'"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue
        if name == "mlx-decode-speedups-bench":
            # SW-7200: the dispatched matrix picks nax-macos-2 (`cv-validation`) or either Mac
            # (`rw-llm`); every other value runs on `rw-starvector`, the owner's dev Mac on a loan.
            expected = ["self-hosted", "macOS", "ARM64",
                        "${{ fromJSON(inputs.decode_bench_matrix || '{}').runner == 'cv-validation' "
                        "&& 'cv-validation' || "
                        "fromJSON(inputs.decode_bench_matrix || '{}').runner == 'rw-llm' "
                        "&& 'rw-llm' || 'rw-starvector' }}"]
            if runs_on != expected or job.get("if") != (
                "github.event_name == 'workflow_dispatch' && inputs.profile == 'decode-speedups-bench-mlx'"
            ):
                errors.append(f"{name} changed its bounded weight-set dispatch route")
            continue

        if any(step.get('run', '').strip() == 'python3.12 -I scripts/ci/ios_prequant.py'
               for step in job.get('steps', [])):
            errors.extend(f'{name}: {error}' for error in primary_cpu_cache_route_errors(job))
            continue
        if committed_fixture_route(job, 'macOS'):
            if runs_on != ['self-hosted', 'macOS', 'ARM64', 'nax']:
                errors.append(f'{name} changed its snapshot-free NAX fixture route')
            continue
        selected = KNOWN_WEIGHT_SET_LABELS.intersection(runs_on)
        if len(selected) != 1:
            errors.append(f"{name} selects {sorted(selected) or 'no'} weight-set label")
        if "real-weights" in runs_on:
            errors.append(
                f"{name} carries the retired shared macOS label instead of a weight set"
            )
    return errors


class WeightSetLabelTests(unittest.TestCase):
    """Snapshot jobs select their weight set; other routes prove their asset contract.

    Snapshot lanes must identify their provisioned set. Primary-cache conversion
    instead proves its label set, frozen source and dispatch contract. Committed
    fixtures prove the reviewed commands without requiring a shared snapshot set.
    """

    def setUp(self) -> None:
        self.workflow = yaml.safe_load(real_weights_inline_text())

    def test_every_macos_job_selects_exactly_one_known_weight_set(self) -> None:
        self.assertEqual(weight_set_label_errors(self.workflow), [])

    def test_former_local_campaign_route_is_an_ordinary_weight_set_route(self) -> None:
        """qwen38-bonsai-mlx lost its machine-pinned exception; the generic label rule governs it."""
        import copy
        self.assertEqual(self.workflow["jobs"]["qwen38-bonsai-mlx"]["runs-on"],
                         ["self-hosted", "macOS", "ARM64", "nax", "rw-llm"])
        for mutation in ("rw-llm removed", "retired shared label added"):
            with self.subTest(mutation=mutation):
                workflow = copy.deepcopy(self.workflow)
                runs_on = workflow["jobs"]["qwen38-bonsai-mlx"]["runs-on"]
                if mutation == "rw-llm removed":
                    runs_on.remove("rw-llm")
                else:
                    runs_on.append("real-weights")
                self.assertTrue(weight_set_label_errors(workflow), mutation)

    def test_every_declared_label_is_documented_with_its_host(self) -> None:
        """The header table is the only record of which box stores which set — keep it honest."""
        header = real_weights_inline_text().split("\non:", 1)[0]
        used = {
            label
            for job in self.workflow["jobs"].values()
            for label in (job.get("runs-on") or [])
            if label.startswith("rw-")
        }
        for label in used:
            with self.subTest(label=label):
                self.assertIn(label, header, f"{label} is used but absent from the header table")

    def test_bounded_qwen_runner_choice_discriminates_mutations(self) -> None:
        import copy
        for field, value in [("type", "string"), ("default", "nax"),
                             ("options", ["rw-mage", "nax"])]:
            workflow = copy.deepcopy(self.workflow)
            workflow[True]["workflow_dispatch"]["inputs"]["qwen_image_2_1_lora_runner"][field] = value
            self.assertTrue(weight_set_label_errors(workflow), field)
        for field, value in [("if", "github.event_name == 'workflow_dispatch'"),
                             ("runs-on", ["self-hosted", "macOS", "ARM64", "nax"])]:
            workflow = copy.deepcopy(self.workflow)
            workflow["jobs"]["mlx-qwen-image-2-1"][field] = value
            self.assertTrue(weight_set_label_errors(workflow), field)
        workflow = copy.deepcopy(self.workflow)
        workflow["jobs"]["unbounded-copy"] = copy.deepcopy(workflow["jobs"]["mlx-qwen-image-2-1"])
        self.assertTrue(weight_set_label_errors(workflow), "copied expression")

    def test_the_cuda_pool_keeps_its_shared_label(self) -> None:
        """Snapshot jobs use the provisioned pair; committed fixtures may use all four."""
        self.assertEqual(cuda_weight_route_errors(self.workflow), [])
        for name in ('moss-edit-cuda', 'synthetic-w4a8-cuda'):
            # CI_IMPACT: three source-only negative cases per existing job; no execution/build.
            for mutation in ('snapshot reader', 'dispatch widened', 'cuda removed', 'platform removed',
                             'cleanup removed', 'cleanup changed', 'model command changed'):
                workflow = copy.deepcopy(self.workflow)
                job = workflow['jobs'][name]
                if mutation == 'snapshot reader':
                    job['steps'].append({'run': 'python read_snapshot.py --root E:/huggingface/hub'})
                elif mutation == 'dispatch widened':
                    job['if'] = "github.event_name == 'workflow_dispatch'"
                elif mutation.startswith('cleanup '):
                    cleanup = next(step for step in job['steps']
                                   if step.get('uses') == './.github/actions/cleanup-runner-storage')
                    if mutation == 'cleanup removed':
                        job['steps'].remove(cleanup)
                    else:
                        cleanup['with'] = {'moss': 'true'}
                elif mutation == 'model command changed':
                    # Changing a model body's assertions or the controller invocation must
                    # invalidate the committed-fixture receipt just like a new asset reader.
                    model = next(step for step in reversed(job['steps']) if 'run' in step)
                    if name == 'synthetic-w4a8-cuda':
                        self.assertIn('-ExpectedCount 14', model['run'])
                        model['run'] = model['run'].replace('-ExpectedCount 14', '-ExpectedCount 13')
                    else:
                        self.assertIn('-m scripts.ci.moss_edit_cuda', model['run'])
                        model['run'] = model['run'].replace('-m scripts.ci.moss_edit_cuda',
                                                            '-m scripts.ci.moss_edit_cuda_changed')
                else:
                    job['runs-on'].remove('cuda' if mutation == 'cuda removed' else 'windows')
                self.assertTrue(cuda_weight_route_errors(workflow), (name, mutation))
        workflow = copy.deepcopy(self.workflow)
        snapshot_job = next(job for job in workflow['jobs'].values()
                            if 'windows' in (job.get('runs-on') or [])
                            and 'real-weights' in job['runs-on'])
        snapshot_job['runs-on'].remove('real-weights')
        self.assertTrue(cuda_weight_route_errors(workflow))

    def test_primary_cache_and_snapshot_free_routes_discriminate_mutations(self):
        for name in ('ios-prequant', 'moss-edit-metal'):
            for mutation in ('identity', 'platform', 'command', 'dispatch'):
                workflow = copy.deepcopy(self.workflow)
                job = workflow['jobs'][name]
                if mutation == 'identity':
                    job['runs-on'].remove('nax')
                elif mutation == 'platform':
                    job['runs-on'].remove('macOS')
                elif mutation == 'command':
                    if name == 'ios-prequant':
                        # A runner-name comparison is a machine pin, never a route contract.
                        job['steps'][0]['run'] += '\n[[ "$RUNNER_NAME" == nax-macos ]]'
                    else:
                        job['steps'].append({'run': 'python read_snapshot.py'})
                else:
                    job['if'] = "github.event_name == 'workflow_dispatch'"
                self.assertTrue(weight_set_label_errors(workflow), (name, mutation))
        # A copied name cannot grant permission; identical source-bound commands
        # retain the same asset requirements under a different name.
        workflow = copy.deepcopy(self.workflow)
        workflow['jobs']['renamed-fixture-route'] = workflow['jobs'].pop('moss-edit-metal')
        self.assertEqual(weight_set_label_errors(workflow), [])
        source = (WORKFLOW.parents[2] / 'scripts/ci/ios_prequant.py').read_text(encoding='utf-8')
        for marker in ('cache = runner_hub_cache()',
                       'binding["source_sha"]', 'input_headers(name, source)',
                       'admit_memory(', 'run_guarded(', 'metal_trap_required'):
            self.assertIn(marker, source)
        metal = (WORKFLOW.parents[2] / 'scripts/ci/moss_edit_metal.py').read_text(encoding='utf-8')
        for marker in ("HF_HUB_OFFLINE='1'", "HF_HOME=str(out / 'hf')",
                       "'--exact', '--ignored'", 'frozen_edit_oracle_on_metal'):
            self.assertIn(marker, metal)

    def test_reviewed_action_upgrades_preserve_only_exact_fixture_contracts(self):
        upgrades = {old: new for new, old in REVIEWED_ACTION_PINS.items()}
        upgrades[UPLOAD_ARTIFACT_V4] = UPLOAD_ARTIFACT_V7
        for name, platform in (('moss-edit-metal', 'macOS'),
                               ('moss-edit-cuda', 'windows'),
                               ('synthetic-w4a8-cuda', 'windows')):
            job = copy.deepcopy(self.workflow['jobs'][name])
            for step in job['steps']:
                if step.get('uses') in upgrades:
                    step['uses'] = upgrades[step['uses']]
            self.assertTrue(committed_fixture_route(job, platform), name)
            for mutation in ('unknown pin', 'changed inputs', 'snapshot reader', 'dispatch'):
                mutant = copy.deepcopy(job)
                action = next(s for s in mutant['steps'] if 'uses' in s)
                if mutation == 'unknown pin':
                    action['uses'] = action['uses'].split('@')[0] + '@' + '0' * 40
                elif mutation == 'changed inputs':
                    action.setdefault('with', {})['ref'] = 'main'
                elif mutation == 'snapshot reader':
                    mutant['steps'].append({'run': 'python read_snapshot.py'})
                else:
                    mutant['if'] = "github.event_name == 'workflow_dispatch'"
                self.assertFalse(committed_fixture_route(mutant, platform), (name, mutation))


if __name__ == "__main__":
    unittest.main()
