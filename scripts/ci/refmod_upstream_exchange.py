#!/usr/bin/env python3
"""SW-6062 AT2: exchange MiniMax-H3 RefMod files with the frozen upstream implementation.

TEST TOOLING ONLY. torch and safetensors are installed into a private, hash-locked, CPU-only venv
(`.github/requirements/refmod-upstream-exchange-linux-x64-py312.txt`) by the
`refmod-upstream-exchange` job; neither is ever a product dependency. Only the `upstream-*`
phases import torch, and they import the upstream `core.py` by file path (never the ComfyUI node
package), after its SHA-256 has been verified against the frozen commit.

The exchange, both directions, over one work directory (`--work`):

1. `fetch` (no torch): download upstream `core.py` at the frozen commit and the pinned community
   files, verifying every SHA-256 and size; write `fetch.json`.
2. `cargo test -p sceneworks-gen-core --test refmod_upstream_exchange
   refmod_exchange_writes_sceneworks_exports -- --exact --ignored` writes `sceneworks_export/`:
   the SceneWorks writer's files (provenance kept and stripped; image and video; encode and
   training; f16/bf16/f32) plus any real extracted artifacts handed to it.
3. `upstream-roundtrip` (torch): upstream `H3RefMod.load` + `save` of every SceneWorks export into
   `upstream_resaved/`; upstream-made files into `upstream_made/`; legacy fixtures (sidecar json,
   `full`/`pooled` aliases, no-`kind` T>1) into `legacy/`; upstream's verdict on each community
   file; all recorded in `upstream_manifest.json`.
4. `cargo test ... refmod_exchange_reads_upstream_files -- --exact --ignored` reads everything
   upstream wrote with the SceneWorks reader, writes `sceneworks_reexport/` and
   `sceneworks_import_report.json`.
   `upstream-resave` (torch) is that leg alone, for the SceneWorks app campaign's local exchange.
5. `upstream-verify` (torch): upstream loads every SceneWorks re-export and compares it with the
   upstream original (`upstream_verify.json`).
6. `compare` (no torch): the gate. SceneWorks export -> upstream load/save is bit-exact in the
   tensor and key-for-key in `refmod_meta`; every upstream/legacy/community verdict matches its
   declared expectation on both sides; writes `exchange_summary.json` and exits non-zero on any
   failure.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any

UPSTREAM_REPOSITORY = 'Luisacaotica/ComfyUI-MiniMaxH3Mod'
UPSTREAM_COMMIT = 'd0aea3429393cb8517ce9720a54c539371f0f363'
UPSTREAM_CORE_SHA256 = 'ea9cdf599a5490ae5696a9057c4f983e1ca4bd6db07ed02b179920ba212742ce'
UPSTREAM_CORE_URL = f'https://raw.githubusercontent.com/{UPSTREAM_REPOSITORY}/{UPSTREAM_COMMIT}/core.py'

COMMUNITY_REPOSITORY = 'malcolmrey/minimaxh3'
COMMUNITY_REVISION = '10f31036a851b78add2619ea7d17d87d76a9ec70'
COMMUNITY_LICENSE = 'apache-2.0'
# file -> (sha256, bytes, expected verdict on BOTH readers)
COMMUNITY_FILES = {
    'minimaxh3_adele_v1_refmod.safetensors': (
        '4cba69e765827d3947f09db59916f6921f1db3402b9108c7211a3124e12635cb', 1573616, 'load'),
    'minimaxh3_agusia_v1_refmod.safetensors': (
        '75f899e61679161112367ce1f7837734d4ceb4999bdbe3e0a8d17f82b20b0809', 488576, 'load'),
    # A RefLoRA bundle (LoRA + `ref_N` latents): not a RefMod. SceneWorks must refuse it by name;
    # upstream's H3RefMod.load has no `latent` tensor to read and fails too.
    'minimaxh3_aaliyah_v1_reflora.safetensors': (
        '472a0eb4a9630d65592470332c364bf28c10fd8fce210fc6d5c7f7e2280db3f7', 150247288, 'refuse'),
}

# The fourteen keys upstream `H3RefMod.save` writes (core.py `save`), in its order.
UPSTREAM_META_KEYS = ('name', 'kind', 'latent_h', 'latent_w', 'latent_t', 'mode', 'source', 'source_shape',
                      'pool', 'optimize_steps', 'tags', 'description', 'concept_type', '_format_version')
META_KEY = 'refmod_meta'
SAFETENSORS_DTYPE_BYTES = {'F16': 2, 'BF16': 2, 'F32': 4}
MAX_HEADER = 1024 * 1024


class ExchangeError(RuntimeError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_safetensors(path: Path) -> dict[str, Any]:
    """Parse a safetensors file without torch: header JSON, metadata and raw tensor payloads."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ExchangeError(f'{path.name}: shorter than a safetensors length prefix')
    (length,) = struct.unpack('<Q', data[:8])
    if length <= 0 or length > MAX_HEADER or 8 + length > len(data):
        raise ExchangeError(f'{path.name}: invalid header length {length}')
    header = json.loads(data[8:8 + length])
    payload = data[8 + length:]
    tensors = {}
    for name, entry in header.items():
        if name == '__metadata__':
            continue
        start, end = entry['data_offsets']
        if not 0 <= start <= end <= len(payload):
            raise ExchangeError(f'{path.name}: tensor {name} offsets out of range')
        tensors[name] = {'dtype': entry['dtype'], 'shape': entry['shape'], 'bytes': payload[start:end]}
    return {'metadata': header.get('__metadata__') or {}, 'tensors': tensors}


def refmod_view(path: Path) -> dict[str, Any]:
    """The comparable identity of a RefMod file: latent dtype/shape/payload digest and its meta."""
    parsed = read_safetensors(path)
    latent = parsed['tensors'].get('latent')
    if latent is None:
        raise ExchangeError(f'{path.name}: no `latent` tensor')
    raw = parsed['metadata'].get(META_KEY)
    meta = json.loads(raw) if raw is not None else None
    return {'dtype': latent['dtype'], 'shape': latent['shape'], 'latent_sha256': sha256_bytes(latent['bytes']),
            'meta': meta}


def compare_export_to_resave(export: dict[str, Any], resaved: dict[str, Any], *, stripped: bool) -> list[str]:
    """SceneWorks export -> upstream load -> upstream save: bit-exact tensor, key-for-key metadata.

    Upstream writes exactly its fourteen keys, so a stripped export must match key for key; an
    export that keeps the SceneWorks provenance must match on upstream's keys, and upstream must
    have dropped only keys outside that set.
    """
    problems = []
    for field in ('dtype', 'shape', 'latent_sha256'):
        if export[field] != resaved[field]:
            problems.append(f'{field}: export {export[field]!r} != upstream re-save {resaved[field]!r}')
    a, b = export['meta'] or {}, resaved['meta'] or {}
    if set(b) != set(UPSTREAM_META_KEYS):
        problems.append(f'upstream re-save wrote keys {sorted(b)} instead of its fourteen')
    for key in UPSTREAM_META_KEYS:
        if key == 'mode':
            # Upstream normalizes the legacy alias on load; the export may keep it as written.
            if normalize_mode(a.get(key)) != b.get(key):
                problems.append(f'meta.mode: {a.get(key)!r} -> {b.get(key)!r}')
        elif a.get(key) != b.get(key):
            problems.append(f'meta.{key}: export {a.get(key)!r} != upstream {b.get(key)!r}')
    extra = sorted(set(a) - set(UPSTREAM_META_KEYS))
    if stripped and extra:
        problems.append(f'a provenance-stripped export still carries non-upstream keys {extra}')
    return problems


def normalize_mode(mode: Any) -> Any:
    return {'full': 'encode', 'pooled': 'training'}.get(mode, mode)


def fetch(url: str, expected_sha256: str, expected_bytes: int | None, destination: Path) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'refmod-upstream-exchange'})
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    actual = sha256_bytes(data)
    if actual != expected_sha256 or (expected_bytes is not None and len(data) != expected_bytes):
        raise ExchangeError(f'{url}: sha256 {actual} / {len(data)} bytes, expected {expected_sha256} / {expected_bytes}')
    destination.write_bytes(data)
    return {'url': url, 'sha256': actual, 'bytes': len(data), 'path': destination.name}


def phase_fetch(work: Path, *, opener=fetch) -> dict[str, Any]:
    record = {'upstream': opener(UPSTREAM_CORE_URL, UPSTREAM_CORE_SHA256, None, work / 'upstream' / 'core.py'),
              'upstream_repository': UPSTREAM_REPOSITORY, 'upstream_commit': UPSTREAM_COMMIT,
              'community_repository': COMMUNITY_REPOSITORY, 'community_revision': COMMUNITY_REVISION,
              'community_license': COMMUNITY_LICENSE, 'community': []}
    for name, (digest, size, verdict) in COMMUNITY_FILES.items():
        url = f'https://huggingface.co/{COMMUNITY_REPOSITORY}/resolve/{COMMUNITY_REVISION}/{name}'
        entry = opener(url, digest, size, work / 'community' / name)
        entry['expect'] = verdict
        record['community'].append(entry)
    (work / 'fetch.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def load_upstream_core(work: Path):
    core = work / 'upstream' / 'core.py'
    if sha256_file(core) != UPSTREAM_CORE_SHA256:
        raise ExchangeError('upstream core.py does not match the frozen commit')
    spec = importlib.util.spec_from_file_location('h3refmod_upstream_core', core)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def upstream_fixtures(core, torch, work: Path) -> list[dict[str, Any]]:
    """Independently produced upstream files plus the legacy fixtures, with declared verdicts."""
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(6062)
    made, legacy = work / 'upstream_made', work / 'legacy'
    made.mkdir(parents=True, exist_ok=True)
    legacy.mkdir(parents=True, exist_ok=True)

    def latent(t: int, h: int, w: int, dtype=None):
        return torch.randn((1, 24, t, h, w), generator=generator).to(dtype or torch.float16)

    rows = []
    for stem, kind, t, mode, concept, steps in (
            ('up_identity_image_encode', 'image', 1, 'encode', 'identity', 0),
            ('up_motion_video_training', 'video', 4, 'training', 'pose_motion', 500),
            ('up_style_image_training', 'image', 1, 'training', 'style', 0)):
        mod = core.H3RefMod(name=stem, kind=kind, latent=latent(t, 8, 6), latent_h=8, latent_w=6, latent_t=t,
                            mode=mode, source='image' if kind == 'image' else 'video', source_shape=f'{t}x8x6',
                            pool='8x6', optimize_steps=steps, tags=['exchange', kind], description=f'{stem} fixture',
                            concept_type=concept)
        mod.save(str(made / stem))
        rows.append({'dir': 'upstream_made', 'stem': stem, 'expect': 'load'})

    # Legacy 1: no header metadata, the metadata in a `<stem>.json` sidecar (pre-v2 upstream).
    stem = 'legacy_sidecar_pooled'
    save_file({'latent': latent(1, 4, 4)}, str(legacy / f'{stem}.safetensors'))
    (legacy / f'{stem}.json').write_text(json.dumps({'name': 'legacy sidecar', 'kind': 'image', 'latent_h': 4,
                                                      'latent_w': 4, 'latent_t': 1, 'mode': 'pooled'}), encoding='utf-8')
    rows.append({'dir': 'legacy', 'stem': stem, 'expect': 'load'})
    # Legacy 2/3: the old mode names in the header.
    for stem, mode, t in (('legacy_full_alias', 'full', 1), ('legacy_pooled_alias_video', 'pooled', 3)):
        meta = {'name': stem, 'kind': 'image' if t == 1 else 'video', 'latent_h': 4, 'latent_w': 4, 'latent_t': t,
                'mode': mode}
        save_file({'latent': latent(t, 4, 4)}, str(legacy / f'{stem}.safetensors'), metadata={META_KEY: json.dumps(meta)})
        rows.append({'dir': 'legacy', 'stem': stem, 'expect': 'load'})
    # Legacy 4: no `kind` with T > 1. Both readers LOAD it: upstream defaults the kind, and the
    # SceneWorks engine infers `video` from the tensor's frame count. The SceneWorks re-export must
    # carry kind `video` and latent_t 3 (checked by `compare`).
    stem = 'legacy_no_kind_multi_frame'
    meta = {'name': stem, 'latent_h': 4, 'latent_w': 4, 'mode': 'pooled'}
    save_file({'latent': latent(3, 4, 4)}, str(legacy / f'{stem}.safetensors'), metadata={META_KEY: json.dumps(meta)})
    rows.append({'dir': 'legacy', 'stem': stem, 'expect': 'load', 'sceneworks_object': {'kind': 'video', 'latent_t': 3}})
    return rows


def upstream_object(mod) -> dict[str, Any]:
    """What upstream holds after a load: every field plus the latent's raw little-endian bytes."""
    import torch

    latent = mod.latent.cpu().contiguous()
    raw = latent.view(-1).view(torch.uint8).numpy().tobytes()
    return {'name': mod.name, 'kind': mod.kind, 'latent_t': mod.latent_t, 'latent_h': mod.latent_h,
            'latent_w': mod.latent_w, 'mode': mod.mode, 'source': mod.source, 'source_shape': mod.source_shape,
            'pool': mod.pool, 'optimize_steps': mod.optimize_steps, 'tags': list(mod.tags),
            'description': mod.description, 'concept_type': mod.concept_type,
            'dtype': str(latent.dtype).replace('torch.', ''), 'shape': list(latent.shape),
            'latent_sha256': sha256_bytes(raw)}


def try_upstream_load(core, path_no_ext: Path) -> dict[str, Any]:
    try:
        return {'verdict': 'load', 'object': upstream_object(core.H3RefMod.load(str(path_no_ext)))}
    except Exception as error:  # upstream raises ValueError/KeyError/etc.; record which
        return {'verdict': 'refuse', 'error': f'{type(error).__name__}: {error}'}


def phase_upstream_roundtrip(work: Path) -> dict[str, Any]:
    import torch  # noqa: F401 - imported only inside the private CPU venv

    core = load_upstream_core(work)
    exports = sorted((work / 'sceneworks_export').glob('*.safetensors'))
    if not exports:
        raise ExchangeError('sceneworks_export/ is empty: run the SceneWorks export phase first')
    resaved = work / 'upstream_resaved'
    resaved.mkdir(parents=True, exist_ok=True)
    manifest = {'torch': torch.__version__, 'resaved': [], 'fixtures': [], 'community': []}
    for path in exports:
        mod = core.H3RefMod.load(str(path.with_suffix('')))
        mod.save(str(resaved / path.stem))
        manifest['resaved'].append({'stem': path.stem, 'object': upstream_object(mod)})
    for row in upstream_fixtures(core, torch, work):
        row['upstream'] = try_upstream_load(core, work / row['dir'] / row['stem'])
        manifest['fixtures'].append(row)
    for name, (_, _, verdict) in COMMUNITY_FILES.items():
        path = work / 'community' / name
        manifest['community'].append({'file': name, 'expect': verdict,
                                      'upstream': try_upstream_load(core, path.with_suffix(''))})
    (work / 'upstream_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def phase_upstream_resave(work: Path) -> dict[str, Any]:
    """Only the SceneWorks-export -> upstream load/save leg (the app campaign's local exchange of
    real extracted RefMods, which never leave the runner). Needs `upstream/core.py` (from `fetch`)."""
    import torch  # noqa: F401

    core = load_upstream_core(work)
    exports = sorted((work / 'sceneworks_export').glob('*.safetensors'))
    if not exports:
        raise ExchangeError('sceneworks_export/ is empty')
    out = work / 'upstream_resaved'
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in exports:
        mod = core.H3RefMod.load(str(path.with_suffix('')))
        mod.save(str(out / path.stem))
        problems = compare_export_to_resave(refmod_view(path), refmod_view(out / path.name), stripped='strip' in path.stem)
        rows.append({'stem': path.stem, 'object': upstream_object(mod), 'ok': not problems, 'problems': problems})
    record = {'torch': torch.__version__, 'upstream_commit': UPSTREAM_COMMIT, 'rows': rows,
              'status': 'passed' if all(r['ok'] for r in rows) else 'failed'}
    (work / 'upstream_resave.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def phase_upstream_verify(work: Path) -> dict[str, Any]:
    import torch  # noqa: F401

    core = load_upstream_core(work)
    manifest = json.loads((work / 'upstream_manifest.json').read_text(encoding='utf-8'))
    report = []
    for row in manifest['fixtures'] + [{'dir': 'community', 'stem': Path(c['file']).stem, 'expect': c['expect'],
                                        'upstream': c['upstream']} for c in manifest['community']]:
        if row['expect'] != 'load':
            continue
        reexport = work / 'sceneworks_reexport' / row['stem']
        got = try_upstream_load(core, reexport)
        original = row['upstream'].get('object')
        same = got['verdict'] == 'load' and original is not None and all(
            got['object'][key] == original[key] for key in original if key != 'mode') and \
            normalize_mode(got['object']['mode']) == normalize_mode(original['mode'])
        report.append({'stem': row['stem'], 'verdict': got['verdict'], 'identical': same,
                       'error': got.get('error')})
    (work / 'upstream_verify.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return {'rows': report}


def phase_compare(work: Path) -> dict[str, Any]:
    failures: list[str] = []
    rows: list[dict[str, Any]] = []
    exports = sorted((work / 'sceneworks_export').glob('*.safetensors'))
    if not exports:
        failures.append('no SceneWorks exports')
    for path in exports:
        resave = work / 'upstream_resaved' / path.name
        if not resave.is_file():
            failures.append(f'{path.stem}: upstream did not re-save it')
            continue
        problems = compare_export_to_resave(refmod_view(path), refmod_view(resave), stripped='strip' in path.stem)
        rows.append({'direction': 'sceneworks->upstream', 'stem': path.stem, 'ok': not problems, 'problems': problems})
        failures += [f'{path.stem}: {p}' for p in problems]

    manifest = json.loads((work / 'upstream_manifest.json').read_text(encoding='utf-8'))
    imported = json.loads((work / 'sceneworks_import_report.json').read_text(encoding='utf-8'))
    by_stem = {row['stem']: row for row in imported['files']}
    expectations = [(f['stem'], f['expect'], f.get('upstream_expect', f['expect']), f['upstream']['verdict'])
                    for f in manifest['fixtures']]
    expected_objects = {f['stem']: f.get('sceneworks_object') for f in manifest['fixtures']}
    expectations += [(Path(c['file']).stem, c['expect'], c['expect'], c['upstream']['verdict'])
                     for c in manifest['community']]
    for stem, expect, upstream_expect, upstream_verdict in expectations:
        sceneworks = by_stem.get(stem)
        problems = []
        if upstream_verdict != upstream_expect:
            problems.append(f'upstream {upstream_verdict}, expected {upstream_expect}')
        if sceneworks is None:
            problems.append('SceneWorks never read it')
        elif sceneworks['verdict'] != expect:
            problems.append(f"SceneWorks {sceneworks['verdict']} ({sceneworks.get('error')}), expected {expect}")
        elif expect == 'refuse' and not sceneworks.get('error'):
            problems.append('SceneWorks refused without an actionable message')
        for key, want in (expected_objects.get(stem) or {}).items():
            got = (sceneworks or {}).get('object', {}).get(key)
            if got != want:
                problems.append(f'SceneWorks read {key}={got!r}, expected {want!r}')
        rows.append({'direction': 'upstream->sceneworks', 'stem': stem, 'expect': expect, 'ok': not problems,
                     'problems': problems})
        failures += [f'{stem}: {p}' for p in problems]
    for row in imported.get('resaved', []):
        rows.append({'direction': 'upstream-resave->sceneworks', **row})
        if not row['ok']:
            failures.append(f"{row['stem']}: SceneWorks reading upstream's re-save differs: {row['problems']}")
    verify = json.loads((work / 'upstream_verify.json').read_text(encoding='utf-8'))
    for row in verify:
        rows.append({'direction': 'sceneworks-reexport->upstream', **row, 'ok': row['identical']})
        if not row['identical']:
            failures.append(f"{row['stem']}: upstream reading the SceneWorks re-export differs ({row.get('error')})")
    summary = {'status': 'passed' if not failures else 'failed', 'upstream_commit': UPSTREAM_COMMIT,
               'community_revision': COMMUNITY_REVISION, 'rows': rows, 'failures': failures}
    (work / 'exchange_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('phase', choices=('fetch', 'upstream-roundtrip', 'upstream-resave', 'upstream-verify', 'compare'))
    parser.add_argument('--work', type=Path, required=True, help='exchange work directory')
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    phase = {'fetch': phase_fetch, 'upstream-roundtrip': phase_upstream_roundtrip, 'upstream-resave': phase_upstream_resave,
             'upstream-verify': phase_upstream_verify, 'compare': phase_compare}[args.phase]
    result = phase(args.work)
    if args.phase == 'upstream-resave':
        return 0 if result['status'] == 'passed' else 1
    if args.phase == 'compare':
        print(json.dumps({'status': result['status'], 'failures': result['failures']}, indent=2))
        return 0 if result['status'] == 'passed' else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
