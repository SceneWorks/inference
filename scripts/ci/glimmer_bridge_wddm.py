"""Dedicated-memory attribution for the direct, owned Glimmer CUDA capture.

The existing SystemProbe remains the full Windows Job watchdog and its
NVIDIA/global cap readings are returned unchanged. PDH supplies independent
positive root-process evidence, never a substitute for the cap input.
"""
from pathlib import Path
import os

from scripts.ci.model_inference_proofs import unlinked_path
from scripts.ci.wddm_process_memory import DedicatedSamples, preflight, sampled_peak
from scripts.media_campaign_supervisor import SupervisionError, SystemProbe

BASIS = 'windows-pdh-gpu-process-dedicated-usage'


def selected_adapter(uuid):
    # CUDA driver metadata only; the bridge child is separately bound to the
    # exact UUID by the physical execution claim. Restore the controller env.
    previous = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    try:
        return preflight(uuid)
    finally:
        if previous is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = previous


class RootSampleOwner:
    """Scope the PDH reader to one assigned root, not to its metadata children.

    The real Job, including every descendant, is passed to SystemProbe. This
    view only limits the PID selected by DedicatedSamples. Every identity read
    uses the original Job's retained process handle.
    """

    def __init__(self, owner, pid):
        self.owner = owner
        self.pid = pid

    def members(self):
        members = self.owner.members()
        if self.pid in members:
            return {self.pid}
        if members or self.owner.exited_root_and_empty(self.pid) is not True:
            raise ValueError('dedicated sample root is missing from the owned Windows Job')
        return set()

    def root_identity(self, pid):
        if pid != self.pid:
            raise ValueError('dedicated sample is not for the assigned bridge root')
        return self.owner.root_identity(pid)

    def exited_root_and_empty(self, pid):
        return pid == self.pid and self.owner.exited_root_and_empty(pid)


class BridgeCudaProbe:
    def __init__(self, policy, adapter, output: Path):
        self.policy = policy
        self.system = SystemProbe(policy)
        self.dedicated = DedicatedSamples(adapter, policy.cuda_device_uuid)
        self.adapter = adapter
        self.output = output
        self.root_pid = None
        self.owner = None
        self.phase_closed = False
        self.completed_with_root = False

    def __getattr__(self, name):
        return getattr(self.system, name)

    def bind_root(self, pid, pgid):
        if self.root_pid is not None or type(pid) is not int or pid <= 0 or pgid is not None:
            raise SupervisionError('probe-failure', 'bridge must spawn one direct Windows Job root')
        self.root_pid = pid

    def _end_of_draw(self):
        # The pinned capture creates its fresh output directory only after
        # draw() returns and fences/releases the model. Subsequent transport
        # uses a metadata-only --job-spec child inside the same Windows Job.
        unlinked_path(self.output, self.output.parent)
        if self.output.exists() and not self.output.is_dir():
            raise ValueError('bridge capture boundary is not an owned directory')
        return self.output.is_dir()

    def _confirm_root(self, owner, *, allow_exit=False):
        if self.root_pid is None:
            raise ValueError('bridge Job root was never bound')
        created, exited = owner.root_identity(self.root_pid)
        recorded = self.dedicated.record['created_filetime']
        if (type(created) is not int or created <= 0 or (recorded is not None and recorded != created)
                or (exited and not (allow_exit and owner.exited_root_and_empty(self.root_pid) is True))):
            raise ValueError('bridge Job root creation identity changed or exited prematurely')

    def _poll(self, owner, *, cuda_active):
        if self.owner is None:
            self.owner = owner
        if self.owner is not owner:
            raise SupervisionError('probe-failure', 'bridge dedicated samples changed Windows Job')
        if self.phase_closed:
            return
        try:
            if self._end_of_draw():
                self._confirm_root(owner, allow_exit=True)
                self.dedicated.close()
                self.phase_closed = True
                return
            self.dedicated.poll(RootSampleOwner(owner, self.root_pid), cuda_active=cuda_active)
            samples = self.dedicated.record['samples']
            if samples and samples[-1][1] > self.policy.child_gpu_cap_bytes:
                raise SupervisionError('device-memory', 'bridge dedicated process use exceeds child GPU cap')
        except (OSError, RuntimeError, ValueError) as error:
            if isinstance(error, SupervisionError):
                raise
            self.dedicated.record['error'] = str(error)

    def gpu_free_and_tree_bytes(self, owner):
        try:
            free, used = self.system.gpu_free_and_tree_bytes(owner)
        except SupervisionError:
            self._poll(owner, cuda_active=True)
            raise
        self._poll(owner, cuda_active=self.system.gpu_usage_basis == 'global-used-upper-bound' or used > 0)
        return free, used

    def close(self):
        self.dedicated.close()

    def completed_process_gpu_sample(self, pid):
        # Supervisor calls this while the Job object and retained root handle
        # are still live, after a successful root exit and an empty Job.
        try:
            if pid != self.root_pid or self.owner is None or not self._end_of_draw():
                return False
            self._confirm_root(self.owner, allow_exit=True)
            if self.owner.exited_root_and_empty(pid) is not True:
                return False
            self.close()
            peak = sampled_peak(self.dedicated.record, pid=pid, adapter=self.adapter)
            self.completed_with_root = peak is not None and 0 < peak <= self.policy.child_gpu_cap_bytes
            return self.completed_with_root
        except (OSError, RuntimeError, ValueError) as error:
            self.dedicated.record['error'] = str(error)
            return False

    def summary(self, pid=None, completion=None):
        self.close()
        row = self.dedicated.record
        expected = self.root_pid if pid is None else pid
        positive = sum(value > 0 for _, value in row['samples'])
        peak = None
        if expected is not None:
            try:
                peak = sampled_peak(row, pid=expected, adapter=self.adapter)
            except ValueError as error:
                row['error'] = str(error)
        # If the NVIDIA watchdog already has a positive peak, it need not
        # call the fallback callback. Its retained exact root/empty-Job
        # completion can still close the boundary after the last PDH poll.
        if (completion is not None and self.root_pid == expected and isinstance(completion, dict)
                and completion.get('scope') == 'supervisor-owned-windows-job'
                and completion.get('root_pid') == expected and completion.get('root_returncode') == 0
                and completion.get('waited_returncode') == 0 and completion.get('job_member_pids') == []
                and completion.get('owned_pids') == [] and self._end_of_draw()):
            self.completed_with_root = peak is not None
        reason = None
        if row['error'] is not None:
            reason = 'dedicated-sample-error'
        elif row['missing_active_polls']:
            reason = 'missing-active-dedicated-samples'
        elif peak is None:
            reason = 'insufficient-positive-dedicated-samples'
        elif not self.phase_closed and not self.completed_with_root:
            # An independently attributed NVIDIA peak may bypass the supervisor's
            # fallback callback. Require the actual post-draw phase boundary in
            # that case, so we never stop observing a still-running model.
            reason = 'post-draw-boundary-unconfirmed'
        elif peak > self.policy.child_gpu_cap_bytes:
            reason = 'dedicated-sample-exceeds-cap'
        return dict(basis=BASIS, adapter=self.adapter, root_pid=row['pid'],
                    created_filetime=row['created_filetime'], positive_samples=positive,
                    sample_count=len(row['samples']), missing_active_polls=row['missing_active_polls'],
                    dedicated_peak_bytes=peak, phase_closed=self.phase_closed or self.completed_with_root,
                    accepted=reason is None, reason=reason)
