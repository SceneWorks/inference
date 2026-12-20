#!/usr/bin/env python3
"""Produce a deterministic CPU F32 forward from NVIDIA's frozen PiD v1.5 Flux student.

Use the upstream Apache-2.0 Python network and strict-load the original NVIDIA EMA
checkpoint. No MLX implementation participates in the generation of this fixture.
The fixture contains only synthetic inputs and the output tensor, not model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

from .pid_v1pt5_reference_environment import validate_reference_environment

UPSTREAM_COMMIT = '2c8814c2b91cc41a2be7809962c891e0d0ccff5f'
UPSTREAM_REPOSITORY = 'https://github.com/nv-tlabs/PiD.git'
MODEL_REPOSITORY = 'nvidia/PiD'
MODEL_REVISION = '1b9b0872cef786e527ecc5f12b5ab2e6a02d55a4'
MODEL_FILE = 'checkpoints/PiD_v1pt5_res2kto4k_sr4x_official_flux_distill_4step/model_ema_bf16.pth'
MODEL_SHA256 = '768522b34f12e4e9fe939103ee719dda0ecd13fc18513a0859d1e14abdc5aa5e'
CONVERTED_PIN = 'SceneWorks/pid-flux@6d5c1f1049e863f1757f68fd81c6bc850a95609d/pid_flux_2kto4k_v1pt5.safetensors'
CONVERTED_SHA256 = '075ea9aceedbb275f534e824793e14e4c562c9eb2ddb71ce6be69744c7766ae9'
INPUTS = {
    'x': ([1, 3, 64, 64], 12142),
    'y': ([1, 8, 2304], 12143),
    'lq_latent': ([1, 16, 2, 2], 12144),
    't': ([1], 500.0),
    'sigma': ([1], 0.25),
}


def input_bytes(name: str) -> bytes:
    """Fixed F32 values independent of Torch's random generators or global RNG state."""
    shape, seed = INPUTS[name]
    if name in ('t', 'sigma'):
        return struct.pack('<f', seed)
    values = bytearray()
    for _ in range(math.prod(shape)):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        values.extend(struct.pack('<f', ((seed >> 16) - 32768) / 32768))
    return bytes(values)


def sha256(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_upstream(root: Path) -> None:
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != UPSTREAM_COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError('PiD reference checkout does not match the clean frozen upstream commit')


def produce(upstream: Path, checkpoint: Path, output: Path) -> None:
    packages = validate_reference_environment()
    verify_upstream(upstream)
    if sha256(checkpoint) != MODEL_SHA256:
        raise RuntimeError('original PiD EMA checkpoint SHA-256 differs from pinned NVIDIA artifact')
    sys.path.insert(0, str(upstream.resolve()))
    import torch
    from safetensors.torch import save_file
    from pid._ext.imaginaire.lazy_config import instantiate
    from pid._src.configs.common.defaults.net import PID_SR4X_V1PT5
    from copy import deepcopy

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    config = deepcopy(PID_SR4X_V1PT5)
    # The official Flux1 experiment disables train_lq_proj_only, and PidDistillModel
    # disables the training-only auxiliary RGB head before constructing the EMA net.
    config.train_lq_proj_only = False
    config.lq_aux_rgb_head = False
    with torch.inference_mode():
        model = instantiate(config).eval().float()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if not state or any(not name.startswith('net.') or value.dtype != torch.bfloat16 for name, value in state.items()):
            raise RuntimeError('unexpected original EMA state dict')
        model.load_state_dict({name.removeprefix('net.'): value for name, value in state.items()}, strict=True)
        inputs = {name: torch.frombuffer(bytearray(input_bytes(name)), dtype=torch.float32).reshape(shape)
                  for name, (shape, _) in INPUTS.items()}
        out = model(inputs['x'], inputs['t'], inputs['y'], lq_latent=inputs['lq_latent'], degrade_sigma=inputs['sigma'])
        if list(out.shape) != INPUTS['x'][0] or not torch.isfinite(out).all() or out.abs().max() <= 1e-6:
            raise RuntimeError('degenerate PiD reference output')
        inputs['out'] = out.detach().contiguous()
        output.parent.mkdir(parents=True, exist_ok=True)
        provenance = {
            'upstream_commit': UPSTREAM_COMMIT,
            'model_repository': MODEL_REPOSITORY,
            'model_revision': MODEL_REVISION,
            'model_file': MODEL_FILE,
            'model_sha256': MODEL_SHA256,
            'converted_pin': CONVERTED_PIN,
            'converted_sha256': CONVERTED_SHA256,
            'reference_packages': packages,
            'reference_dtype': 'cpu-float32',
        }
        save_file(inputs, output, metadata={'provenance': json.dumps(provenance, sort_keys=True)})
        print(f'PiD reference shape={list(out.shape)} peak={out.abs().max().item():.9g} sha256={sha256(output)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    produce(args.upstream, args.checkpoint, args.output)
