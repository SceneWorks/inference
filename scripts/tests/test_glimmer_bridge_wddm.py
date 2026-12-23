"""Root-scoped independent WDDM attribution; no native device initialization."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.ci import glimmer_bridge_wddm as bridge
from scripts.ci import wddm_process_memory as wddm
from scripts.media_campaign_supervisor import SupervisionError

GPU = 'GPU-00000000-1234-4567-8888-123456789abc'
ADAPTER = dict(cuda_uuid=GPU, luid='luid_0x11111111_0x22222222', node_mask=1,
               physical_node=0, counter=wddm.COUNTER)
PID = 101


class Job:
    def __init__(self):
        self.pids = {PID}
        self.created = 123456
        self.exited = False

    def members(self):
        return set(self.pids)

    def root_identity(self, pid):
        if pid != PID:
            raise ValueError('different assigned root')
        return self.created, self.exited

    def exited_root_and_empty(self, pid):
        return pid == PID and self.exited and self.pids == set()


class ProbeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='bridge-wddm-')
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / 'capture'
        self.policy = SimpleNamespace(cuda_device_uuid=GPU, child_gpu_cap_bytes=100)
        self.job = Job()
        self.raw_job_members = []
        def read(owner):
            self.raw_job_members.append(owner.members())
            return 500, 70
        self.system = SimpleNamespace(gpu_free_and_tree_bytes=read, gpu_usage_basis='global-used-upper-bound',
                                      last_global_used_upper_bound_bytes=90)
        self.patcher = patch.object(bridge, 'SystemProbe', return_value=self.system)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.probe = bridge.BridgeCudaProbe(self.policy, ADAPTER, self.output)
        self.addCleanup(self.probe.close)
        self.probe.bind_root(PID, None)

    def poll(self, samples, *, mutate=None):
        @contextmanager
        def query(adapter, pid):
            self.assertEqual((adapter, pid), (ADAPTER, PID))
            values = iter(samples)
            def read():
                sample = next(values)
                if mutate:
                    mutate()
                return sample
            yield read
        with patch.object(wddm, '_query', side_effect=query):
            for _ in samples:
                self.assertEqual(self.probe.gpu_free_and_tree_bytes(self.job), (500,70))
        self.assertEqual(self.probe.gpu_usage_basis, self.system.gpu_usage_basis)

    def complete(self):
        self.output.mkdir(exist_ok=True)
        self.job.exited = True
        self.job.pids.clear()
        return self.probe.completed_process_gpu_sample(PID)

    def test_two_distinct_positive_samples_bind_direct_root_not_metadata_descendants(self):
        self.poll([[1,30], [2,60]])
        self.output.mkdir()
        self.job.pids.add(102)
        self.assertEqual(self.probe.gpu_free_and_tree_bytes(self.job), (500,70))
        self.assertEqual(self.raw_job_members[-1], {PID,102})
        self.assertTrue(self.probe.phase_closed)
        self.assertTrue(self.complete())
        summary = self.probe.summary(PID)
        self.assertTrue(summary['accepted'])
        self.assertEqual((summary['positive_samples'], summary['dedicated_peak_bytes'], summary['created_filetime']), (2,60,123456))
        self.assertNotIn('samples', summary)

    def test_root_identity_is_checked_on_both_sides_when_job_has_child(self):
        self.job.pids.add(102)
        self.poll([[1,30]], mutate=lambda: setattr(self.job, 'created', 123457))
        self.assertEqual(self.raw_job_members[-1], {PID,102})
        self.assertFalse(self.complete())
        self.assertFalse(self.probe.summary()['accepted'])

    def test_no_positive_attribution_from_global_bound_or_cached_timestamp(self):
        self.poll([[1,30], [1,30]])
        self.assertFalse(self.complete())
        self.assertEqual(self.probe.summary()['reason'], 'insufficient-positive-dedicated-samples')

    def test_missing_active_pdh_sample_refuses_even_with_other_positive_samples(self):
        self.poll([[1,30], None, [2,40]])
        self.assertFalse(self.complete())
        self.assertEqual(self.probe.summary()['reason'], 'missing-active-dedicated-samples')

    def test_missing_root_while_other_owned_members_alive_is_refused(self):
        self.job.pids = {102}
        self.poll([[1,30]])
        self.assertFalse(self.complete())
        self.assertEqual(self.probe.summary()['reason'], 'dedicated-sample-error')

    def test_dedicated_cap_is_enforced_without_replacing_full_job_cap_input(self):
        @contextmanager
        def query(adapter, pid):
            yield lambda: [1,101]
        with patch.object(wddm, '_query', side_effect=query), self.assertRaises(SupervisionError):
            self.probe.gpu_free_and_tree_bytes(self.job)
        self.assertFalse(self.complete())
        self.assertFalse(self.probe.summary()['accepted'])

    def test_completion_requires_original_root_and_ended_draw(self):
        self.poll([[1,30], [2,60]])
        self.job.exited = True
        self.job.pids.clear()
        self.assertFalse(self.probe.completed_process_gpu_sample(PID))
        self.output.mkdir()
        self.assertFalse(self.probe.completed_process_gpu_sample(PID+1))
        self.job.created += 1
        self.assertFalse(self.probe.completed_process_gpu_sample(PID))

    def test_native_positive_nvidia_peak_does_not_waive_independent_samples(self):
        self.system.gpu_usage_basis = 'owned-process-attributed'
        self.poll([[1,30], [2,60]])
        self.output.mkdir()
        completion = dict(scope='supervisor-owned-windows-job', root_pid=PID, root_returncode=0,
                          waited_returncode=0, job_member_pids=[], owned_pids=[])
        self.assertTrue(self.probe.summary(PID, completion)['accepted'])
