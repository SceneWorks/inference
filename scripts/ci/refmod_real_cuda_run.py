#!/usr/bin/env python3
"""Run one registered Candle/CUDA RefMod real-weight case under the shared CUDA resource guard.

    refmod_real_cuda_run.py --artifacts <cargo --no-run JSON> --selected <cuda-selected-device.json>
                            --tier <q4|q8> --fqn refmod_real::<test> --log <combined log> --output <dir>

SW-6062 (PR #1557 review): the Windows CUDA RefMod lane used to run `cargo test` straight on the
card. This runs the already-built `integration` test binary the way the other guarded Windows CUDA
proofs do (`cuda_memory_envelope_proof.py`, `model_inference_proofs.py`):

* `model_proof_resources.execution_claim` takes the host-global UUID lock on the operator's card
  (`CUDA_VISIBLE_DEVICES`, the UUID `decode_bench_select_cuda_card.py` verified) and admits on
  headroom: the stated device estimate plus the reserve free on that card. A short or shared card
  is a queueing condition, waited out until the deadline; another process on the card is never a
  refusal by itself.
* `media_campaign_supervisor.run_guarded` runs the binary in an owned Windows Job with the device
  and host caps enforced live, the same estimate checked again just before spawn, and the owned
  tree reaped before the claim is released.

The device estimate is the manifest's measured candle `vramGbByTier` pool high-water for the tier
at the shipped 1344x768x124 geometry (q4 40.068 GB, q8 74.696 GB, base-10), an upper bound for
these 576x320x124 renders and the encode-only extractions. The device cap is the card's total
memory less the reserve. The combined stdout+stderr log is what `verify_model_inference_log.py`
reads afterwards.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GIB = 1 << 30
MIB = 1 << 20
UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
FQN = re.compile(r'refmod_real::[a-z0-9_]+')
# Measured candle vramGbByTier pool high-waters (SceneWorks builtin.models.jsonc, base-10 GB).
TIER_ESTIMATE_BYTES = {'q4': 40_068_000_000, 'q8': 74_696_000_000}
GPU_FREE_RESERVE_BYTES = 4 * GIB
HOST_FREE_RESERVE_BYTES = 8 * GIB
HOST_FOOTPRINT_CAP_BYTES = 64 * GIB
DEADLINE_SECONDS = 4 * 3600


def executable_from_artifacts(path: Path) -> Path:
    """The one `integration` test executable cargo built for candle-gen-minimax-h3."""
    expected_source = (ROOT / 'crates/media/candle-gen/candle-gen-minimax-h3/tests/main.rs').resolve()
    selected = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.startswith('{'):
            continue
        row = json.loads(line)
        target = row.get('target', {})
        if (row.get('reason') == 'compiler-artifact' and row.get('executable')
                and target.get('name') == 'integration' and target.get('kind') == ['test']
                and Path(target.get('src_path', '')).resolve() == expected_source
                and {'cuda', 'model-inference-proof'} <= set(row.get('features', []))):
            selected.append(Path(row['executable']).resolve())
    if len(selected) != 1 or not selected[0].is_file():
        raise ValueError('exactly one built cuda,model-inference-proof candle-gen-minimax-h3 integration executable required')
    return selected[0]


def policy_payload(uuid: str, total_mib: int, tier: str) -> tuple[dict, tuple[str, int]]:
    """The supervisor policy and the stated device estimate for one case on the selected card."""
    if not UUID.fullmatch(uuid):
        raise ValueError('CUDA_VISIBLE_DEVICES must be the selected card UUID')
    if tier not in TIER_ESTIMATE_BYTES:
        raise ValueError(f'no measured device estimate for tier {tier!r}')
    cap = total_mib * MIB - GPU_FREE_RESERVE_BYTES
    estimate = TIER_ESTIMATE_BYTES[tier]
    if not 0 < estimate <= cap:
        raise ValueError(f'the {tier} estimate ({estimate} B) does not fit this card ({total_mib} MiB less the reserve)')
    payload = dict(schemaVersion=1, backend='windows-cuda', deadlineSeconds=DEADLINE_SECONDS,
                   pollMillis=250, termGraceMillis=10000,
                   hostFreeReserveBytes=HOST_FREE_RESERVE_BYTES, childFootprintCapBytes=HOST_FOOTPRINT_CAP_BYTES,
                   stdoutCapBytes=256 * MIB, stderrCapBytes=256 * MIB, eventCapBytes=256 * MIB,
                   cudaDeviceUuid=uuid, gpuFreeReserveBytes=GPU_FREE_RESERVE_BYTES, childGpuCapBytes=cap)
    source = f'manifest candle vramGbByTier {tier} pool high-water at 1344x768x124 (upper bound)'
    return payload, (source, estimate)


def run(args, env: dict[str, str], *, claim=None, supervise=None, load=None, clock=time.monotonic) -> dict:
    if claim is None:
        from scripts.ci.model_proof_resources import execution_claim as claim
    if supervise is None or load is None:
        from scripts.media_campaign_supervisor import load_policy, run_guarded
        supervise = supervise or run_guarded
        load = load or load_policy
    if not FQN.fullmatch(args.fqn):
        raise ValueError('a refmod_real case FQN is required')
    uuid = env.get('CUDA_VISIBLE_DEVICES', '')
    selected = json.loads(args.selected.read_text(encoding='utf-8'))
    if str(selected.get('uuid', '')).lower() != uuid.lower() or env.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID':
        raise ValueError('the run must see exactly the UUID-selected card, in PCI_BUS_ID order')
    payload, estimate = policy_payload(uuid, int(selected['memory.total']), args.tier)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    stem = args.fqn.split('::', 1)[1]
    policy_path = output / f'{stem}.policy.json'
    policy_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    policy = replace(load(policy_path), claim_gpu_estimate=estimate)
    deadline = clock() + policy.deadline_seconds
    argv = [str(args.executable), args.fqn, '--exact', '--ignored', '--nocapture', '--test-threads=1']
    child_env = dict(env, MODEL_INFERENCE_CASE_FQN=args.fqn)
    receipt = {'fqn': args.fqn, 'command': argv, 'policy': payload,
               'claim_gpu_estimate': {'source': estimate[0], 'bytes': estimate[1]}, 'accepted': False}
    stdout, stderr = output / f'{stem}.stdout.log', output / f'{stem}.stderr.log'
    try:
        with claim('candle-cuda', policy, output, env, constraints={'required_cuda_device_uuid': uuid},
                   original_deadline_monotonic=deadline, require_owned_completion=True) as physical:
            receipt['physical_execution'] = physical
            remaining = deadline - clock()
            if remaining <= policy.term_grace_millis / 1000:
                raise TimeoutError('deadline expired while queueing for the CUDA card')
            run_path = output / f'{stem}.execution-policy.json'
            run_path.write_text(json.dumps({**payload, 'deadlineSeconds': remaining}, indent=2) + '\n',
                                encoding='utf-8')
            run_policy = replace(load(run_path), claim_gpu_estimate=estimate)
            try:
                result = supervise(argv, cwd=ROOT, env=child_env, policy=run_policy,
                                   stdout_path=stdout, stderr_path=stderr,
                                   event_path=output / f'{stem}.events.jsonl',
                                   static_floor_gpu_bytes=estimate[1], gpu_estimate_source=estimate[0],
                                   require_gpu_sample=False, retain_owned_completion=True,
                                   claim_deadline_monotonic=physical['claim_deadline_monotonic'])
            except Exception as error:
                completion = getattr(error, 'owned_completion', None)
                if isinstance(completion, dict):
                    physical['owned_execution_completion'] = completion
                raise
            completion = getattr(result, 'owned_completion', None)
            if not isinstance(completion, dict):
                raise ValueError('the supervisor omitted its owned completion record')
            physical['owned_execution_completion'] = completion
            receipt['supervision'] = asdict(result)
            receipt['returncode'] = result.returncode
        if not receipt['physical_execution'].get('post_execution_verified'):
            raise ValueError('the CUDA release verification did not complete')
        receipt['accepted'] = result.returncode == 0
        return receipt
    except BaseException as error:
        receipt['error'] = {'type': type(error).__name__, 'detail': str(error)}
        raise
    finally:
        parts = [path.read_text(encoding='utf-8', errors='replace') for path in (stdout, stderr) if path.is_file()]
        args.log.write_text('\n'.join(parts), encoding='utf-8')
        (output / f'{stem}.execution.json').write_text(json.dumps(receipt, indent=2, default=str) + '\n',
                                                        encoding='utf-8')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--selected', type=Path, required=True)
    parser.add_argument('--tier', required=True)
    parser.add_argument('--fqn', required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        args.executable = executable_from_artifacts(args.artifacts)
        receipt = run(args, os.environ.copy())
    except Exception as error:  # the step reports every case; the gate fails on a nonzero exit
        print(f'::error::{args.fqn}: guarded CUDA run refused or failed: {type(error).__name__}: {error}',
              file=sys.stderr)
        return 1
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
