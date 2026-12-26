"""Run a packed MLX Glimmer proof with the kernels of an older Mac (SW-7690).

M1 to M4 run the same app without MLX's accelerator kernels. MLX can be told at run time to choose the
kernels of an M4 Max, so the app's build proves that path on an M5 too. The policy names it: request,
plan and receipt all carry it, and `glimmer_app_build.py` compares it with what the test binary recorded.

`glimmer_quant_native.py` is sealed. This adds two policies to it for the length of one call and changes
nothing else: the caps, limits, references and replay are those of the normal policies.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_app_build as app_build, glimmer_quant_native as native

POLICIES = {app_build.OLDER_POLICY_PREFIX + "q8-resident-v1": native.MLX_Q8_POLICY,
            app_build.OLDER_POLICY_PREFIX + "packed-resident-v1": native.MLX_PACKED_POLICY}


@contextmanager
def registered():
    if POLICIES.keys() & native.POLICIES.keys():
        raise ValueError("the policies of an older Mac are already registered")
    native.POLICIES.update(POLICIES)
    try:
        yield
    finally:
        for name in POLICIES:
            del native.POLICIES[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    native.require_caller(os.environ, request, args.expected_sha)
    if request["policy"] not in (*POLICIES, app_build.OLDER_STEP_POLICY, app_build.OLDER_W4A16_STEP_POLICY):
        raise ValueError("this controller runs only the policies of an older Mac")
    with registered():
        document = native.plan(request, args.expected_sha)
        if args.plan:
            print(json.dumps(document, allow_nan=False))
        else:
            os.environ.update(app_build.older_environment(app_build.requested(request)))
            native.execute(document)


if __name__ == "__main__":
    main()
