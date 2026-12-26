"""Refuse a native MLX Glimmer receipt whose build is not the app's (SW-7690).

The app is optimized and built for macOS 26.2, so on an M5 MLX uses its accelerator kernels. The test
binary records its own build and MLX's answer at run time (crates/llm/test-support/glimmer_app_build.rs),
and its log is part of every receipt. This module reads that record again beside the prepared MLX.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SOURCES = ("scripts/ci/glimmer_app_build.py", "crates/llm/test-support/glimmer_app_build.rs")
APP = dict(cargo_profile="release", deployment_target="26.2")
PREPARED = dict(prebuilt="verified existing archive", build_type="Release", deployment_target="26.2")
MARKER, OLDER_MARKER = "GLIMMER_APP_BUILD ", "GLIMMER_OLDER_MAC "
# Only these can run the whole model with the kernels of an older Mac, when their request says so.
FULL_MODEL = {"provider::glimmer_proof::bf16_native_reference_and_generation",
              "provider::glimmer_proof::glimmer_packed_native_provider", "provider::glimmer_draft_proof::paired_peft"}
# These repeat their kernel checks in one process for each imitated older Mac.
EVERY_PATH = FULL_MODEL | {"provider::glimmer_draft_proof::paired_draft", "provider::glimmer_proof::packed::glimmer_q8_kernels",
                           "provider::glimmer_proof::attention::glimmer_attention_kernels"}
# All of it runs on an M5. MLX only picks its kernels and matrix block sizes by these names.
IMITATED = {"applegpu_g16s": "an M4 Max", "applegpu_g13s": "an M1 Max", "applegpu_g16g": "a base M4"}
FULL_MODEL_ARCHITECTURE = "applegpu_g16s"
# A BF16 request names the architecture in this field, a packed request in its policy.
FIELD = "metal_architecture"
OLDER_POLICY_PREFIX = f"glimmer-quant-native-mlx-nax-{FULL_MODEL_ARCHITECTURE}-"
# The Q8 build alone with its adapter. Adapted prefills take LoRA products that no generation proof runs.
OLDER_ADAPTER_POLICY = f"glimmer-adapter-native-mlx-nax-{FULL_MODEL_ARCHITECTURE}-q8-resident-v1"
# The step checks beside the generation proof of an INT4 mode with those kernels.
OLDER_STEP_POLICY = f"glimmer-w4a8-steps-mlx-{FULL_MODEL_ARCHITECTURE}-v2"
OLDER_W4A16_STEP_POLICY = f"glimmer-w4a16-steps-mlx-{FULL_MODEL_ARCHITECTURE}-v1"


def has_accelerator(chip):
    generation = re.match(r"Apple M(\d+)(?: |$)", chip)
    return generation is not None and int(generation[1]) >= 5


def requested(request):
    """The architecture whose kernels this request runs the whole model with. None is the Mac's own."""
    if FIELD in request:
        if request[FIELD] != FULL_MODEL_ARCHITECTURE:
            raise ValueError(f"only {FULL_MODEL_ARCHITECTURE} is a registered older Mac")
        return request[FIELD]
    policy = request.get("policy")
    older = isinstance(policy, str) and (
        policy.startswith(OLDER_POLICY_PREFIX) or policy in (OLDER_ADAPTER_POLICY, OLDER_STEP_POLICY, OLDER_W4A16_STEP_POLICY))
    return FULL_MODEL_ARCHITECTURE if older else None


def older_environment(architecture):
    """What the test process needs. MLX reads the first, and the test refuses the first without the second."""
    return {} if architecture is None else dict(MLX_METAL_GPU_ARCH=architecture, GLIMMER_OLDER_MAC_MODEL=architecture)


def expected(chip, architecture=None):
    return dict(profile="release", deployment_target="26.2", chip=chip, metal_architecture=architecture, enable_tf32=None,
                imitates=None if architecture is None else f"the kernels of {IMITATED[architecture]}, not run on one",
                nax_available=architecture is None and has_accelerator(chip))


def check_record(record, architecture=None):
    chip = record.get("chip") if isinstance(record, dict) else None
    if not isinstance(chip, str) or not chip.startswith("Apple M") or record != expected(chip, architecture):
        raise ValueError(f"the native proof did not run the app's build: {record}")
    return record


def require_prepared(proof, preparation):
    """Before anything is built or run: without the app's MLX no check of the log can pass."""
    if proof["backend"] == "mlx" and (not isinstance(preparation, dict)
                                      or any(preparation.get(key) != value for key, value in PREPARED.items())):
        raise ValueError(f"the native proof was not linked with the app's MLX: {preparation}")


def verify(proof, preparation, text, architecture=None):
    """The build records of one MLX proof, or None for another backend. `architecture` is what its request names."""
    if proof["backend"] != "mlx":
        if architecture is not None:
            raise ValueError("only an MLX proof can take the kernels of an older Mac")
        return None
    if architecture is not None and proof["fqn"] not in FULL_MODEL:
        raise ValueError("this proof has no run of the whole model with the kernels of an older Mac")
    if any(proof.get(key) != value for key, value in APP.items()):
        raise ValueError("the native proof is not registered with the app's build")
    require_prepared(proof, preparation)

    def records(marker):
        return [json.loads(line[len(marker):]) for line in text.splitlines() if line.startswith(marker)]

    return check_records(proof, records(MARKER), records(OLDER_MARKER), architecture)


def check_records(proof, app, older, architecture=None):
    # The whole model with older kernels has them in its only process.
    imitated = list(IMITATED) if architecture is None and proof["fqn"] in EVERY_PATH else []
    if len(app) != 1 or len(older) != len(imitated):
        raise ValueError(f"expected exactly one {MARKER.strip()} and {len(imitated)} {OLDER_MARKER.strip()} records")
    result = dict(app=check_record(app[0], architecture), older_mac=[check_record(*pair) for pair in zip(older, imitated)])
    if any(record["chip"] != result["app"]["chip"] for record in result["older_mac"]):
        raise ValueError("the kernel paths ran on different Macs")
    return result


def body(folder):
    return "\n".join((folder / f"body.{stream}.log").read_text(encoding="utf-8") for stream in ("stdout", "stderr"))


def verify_folder(folder):
    """A published receipt beside its body logs. Its own controller has authenticated both."""
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    return verify(receipt["proof"], receipt["build_preparation"], body(folder), requested(receipt["request"]))


def verify_or_set_aside(folder, diagnostic):
    """Keep the evidence of a refused proof, under the name that the workflow uploads after a failure.

    Its receipt still says that the numbers passed, so it gets a name that no replay reads.
    """
    try:
        return verify_folder(folder)
    except Exception:
        folder.rename(diagnostic)
        (diagnostic / "receipt.json").rename(diagnostic / "refused-build-receipt.json")
        raise


def verify_case(folder, row, receipt, architecture=None):
    """The only case of an authenticated model-proof receipt."""
    case, = receipt["cases"]
    text = body(folder / "00000") if row["backend"] == "mlx" else ""
    return verify(row, case.get("build_preparation"), text, architecture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--diagnostic", required=True, type=Path, help="where a refused proof goes")
    args = parser.parse_args()
    print(json.dumps(verify_or_set_aside(args.folder, args.diagnostic), sort_keys=True))
