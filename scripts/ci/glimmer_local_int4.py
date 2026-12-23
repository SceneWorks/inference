"""Private APFS copy for an explicit manual Glimmer INT4 proof on a Mac."""
import hashlib
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import stat
import subprocess

from scripts.ci import glimmer_model_snapshot as snapshots, glimmer_quant_reference as oracle
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest
from scripts.media_campaign_supervisor import canonical
from scripts.release.ensure_model_snapshot import runner_cache_snapshot, runner_hub_cache

POLICY = 'verified-local-int4-v1'
SCRIPT = 'scripts/ci/glimmer_local_int4.py'
# Keep the managed build reserve plus the complete native archive budget.
RESERVE = (20 << 30) + (384 << 20)
MARKER = 'local-int4-owner.json'


def scratch():
    root = Path(os.environ['DEV_HOST_ROOT'])
    folder = root / 't'
    if (not root.is_absolute() or not folder.is_dir() or folder.resolve(strict=True) != folder
            or not Path(os.environ['CARGO_TARGET_DIR']).resolve().is_relative_to(root)):
        raise ValueError('expected local dev-host scratch')
    mount = next(parent for parent in (folder, *folder.parents) if parent.is_mount())
    info = plistlib.loads(subprocess.check_output(['/usr/sbin/diskutil', 'info', '-plist', str(mount)]))
    if info['FilesystemType'] != 'apfs' or info['Internal'] is not True or info['MountPoint'] != str(mount):
        raise ValueError('INT4 proof scratch must be internal APFS')
    return folder


def owner_name(run, attempt):
    return f'glimmer-int4-{run}-{attempt}'


def allocation(model):
    # Include allocation block rounding and private directories/owner metadata.
    return 4 * 4096 + sum((n + 4095) // 4096 * 4096 for n in model['file_sizes'].values())


def publisher(model, hub):
    if model != snapshots.staged_model('int4'):
        raise ValueError('local materialization requires the exact official INT4 inventory')
    return runner_cache_snapshot(dict(repository=model['repo'], revision=model['revision']), hub)


def copy_member(source, destination, size, expected):
    h = hashlib.sha256()
    with source.open('rb') as reader, destination.open('xb') as writer:
        while size:
            chunk = reader.read(min(size, 4 << 20))
            if not chunk:
                raise ValueError('short INT4 snapshot member')
            h.update(chunk)
            writer.write(chunk)
            size -= len(chunk)
        if reader.read(1) or h.hexdigest() != expected:
            raise ValueError('wrong INT4 snapshot member during copy')
    destination.chmod(0o400)


def identity(folder):
    s = folder.lstat()
    if not stat.S_ISDIR(s.st_mode) or folder.resolve(strict=True) != folder:
        raise ValueError('not a private INT4 directory')
    return s.st_dev, s.st_ino


def seal(folder, model):
    def stamps():
        result = {'directory': identity(folder)}
        if {p.name for p in folder.iterdir()} != set(model['sha256']):
            raise ValueError('local INT4 snapshot inventory changed')
        for name, size in model['file_sizes'].items():
            s = (folder / name).lstat()
            if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_size != size
                    or s.st_dev != result['directory'][0] or stat.S_IMODE(s.st_mode) != 0o400):
                raise ValueError('invalid local INT4 snapshot member')
            result[name] = (s.st_dev, s.st_ino, size, s.st_mtime_ns, s.st_ctime_ns)
        return result
    before = stamps()
    if ({name: digest(folder / name) for name in model['sha256']} != model['sha256']
            or before != stamps()):
        raise ValueError('local INT4 snapshot changed during verification')
    return hashlib.sha256(canonical(before)).hexdigest()


def stage(model, work, run, attempt, source):
    hub = runner_hub_cache({}).resolve(strict=True)
    original = publisher(model, hub)
    tmp = scratch()
    free = shutil.disk_usage(tmp).free
    if free < allocation(model) + RESERVE:
        raise ValueError(f'INT4 snapshot needs {allocation(model) + RESERVE} bytes, {free} free')
    # Read-only. A cold cache cannot be filled under this explicit policy.
    oracle.verify_source_bytes(original, model, hub)
    owner = tmp / owner_name(run, attempt)
    owner.mkdir(mode=0o700)
    pending = owner / 'pending'
    pending.mkdir(mode=0o700)
    with (work / MARKER).open('xb') as marker:
        marker.write(canonical([source, owner.name, identity(owner), identity(pending)]))
    for name, expected in model['sha256'].items():
        member = (original / name).resolve(strict=True)
        size = model['file_sizes'][name]
        if not member.is_relative_to(hub) or not member.is_file() or member.stat().st_size != size:
            raise ValueError('wrong INT4 snapshot location or member size')
        copy_member(member, pending / name, size, expected)
    snapshot = owner / model['revision']
    pending.rename(snapshot)
    before = seal(snapshot, model)
    remaining = shutil.disk_usage(tmp).free
    if remaining < RESERVE:
        raise ValueError('insufficient managed build reserve after INT4 snapshot')
    return snapshot, dict(policy=POLICY, publisher=str(original), snapshot=str(snapshot), allocation_bytes=allocation(model),
                          reserve_bytes=RESERVE, free_before=free, free_after=remaining, before=before)


def verify(snapshot, model, receipt):
    hub = runner_hub_cache({}).resolve(strict=True)
    original = publisher(model, hub)
    oracle.verify_source_bytes(original, model, hub)
    after = seal(snapshot, model)
    if receipt['before'] != after or receipt['publisher'] != str(original):
        raise ValueError('INT4 materialization changed after staging')
    receipt['after'] = after


def verify_receipt(receipt, model, path, run, attempt):
    root = PurePosixPath(path)
    # Replay on every supported OS against the fleet Mac Hub coordinate.
    publisher_path = publisher(model, PurePosixPath(runner_hub_cache({}, os_name='posix').as_posix()))
    required = {'policy', 'publisher', 'snapshot', 'allocation_bytes', 'reserve_bytes', 'free_before', 'free_after', 'before', 'after'}
    if (not root.is_absolute() or str(root) != path or '..' in root.parts or root.is_relative_to(publisher_path.parents[2])
            or root.parts[-3:] != ('t', owner_name(run, attempt), model['revision'])
            or not isinstance(receipt, dict) or set(receipt) != required or receipt['policy'] != POLICY
            or receipt['publisher'] != str(publisher_path) or receipt['snapshot'] != str(root)
            or any(type(receipt[k]) is not int for k in ('allocation_bytes', 'reserve_bytes', 'free_before', 'free_after'))
            or receipt['allocation_bytes'] != allocation(model) or receipt['reserve_bytes'] != RESERVE
            or receipt['free_before'] < allocation(model) + RESERVE or receipt['free_after'] < RESERVE
            or not isinstance(receipt['before'], str) or receipt['before'] != receipt['after']
            or not re.fullmatch('[0-9a-f]{64}', receipt['before'])):
        raise ValueError('wrong local INT4 staging receipt')


def cleanup(model, work, run, attempt, source):
    # Called only after the workflow has published successful or failed evidence.
    marker = work / MARKER
    if not marker.exists():
        return
    native.unlinked_path(marker, work.parent)
    record = marker.lstat()
    if not stat.S_ISREG(record.st_mode) or record.st_nlink != 1 or record.st_size > 4096:
        raise ValueError('invalid INT4 staging marker')
    tmp = scratch()
    owner = tmp / owner_name(run, attempt)
    native.unlinked_path(owner, tmp)
    identity(owner)
    entries = list(owner.iterdir())
    if (len(entries) != 1 or entries[0].name not in ('pending', model['revision'])
            or marker.read_bytes() != canonical([source, owner.name, identity(owner), identity(entries[0])])):
        raise ValueError('wrong INT4 staging owner')
    folder, = entries
    files = list(folder.iterdir())
    if any(p.name not in model['sha256'] or not stat.S_ISREG(p.lstat().st_mode)
           or p.lstat().st_nlink != 1 for p in files):
        raise ValueError('unknown entry in private INT4 directory')
    for p in files:
        p.unlink()
    folder.rmdir()
    owner.rmdir()
    marker.unlink()
