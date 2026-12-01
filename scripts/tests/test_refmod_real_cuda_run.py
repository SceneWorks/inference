"""SW-6062: the Windows CUDA RefMod cases run under the shared CUDA claim and owned-Job supervisor."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import types
import unittest

from scripts.ci import refmod_real_cuda_run as guarded
from scripts.media_campaign_supervisor import load_policy

UUID = 'GPU-e4b79931-7be6-f216-460a-f5405cfafffe'
FQN = 'refmod_real::real_weight_refmod_conditions_seeded_renders'


@dataclass
class Result:
    returncode: int
    owned_completion: dict


class GuardedRefModRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.selected = self.root / 'cuda-selected-device.json'
        self.selected.write_text(json.dumps({'uuid': UUID, 'memory.total': '81920'}), encoding='utf-8')
        self.calls = {}

    def tearDown(self):
        self.tmp.cleanup()

    def args(self, tier='q8'):
        return types.SimpleNamespace(fqn=FQN, selected=self.selected, tier=tier, output=self.root,
                                     log=self.root / 'case.log', executable=self.root / 'integration.exe')

    def claim(self, backend, policy, output, env, **options):
        self.calls['claim'] = (backend, policy, options)

        @contextmanager
        def held():
            record = {'claim_deadline_monotonic': 10_000.0, 'post_execution_verified': False}
            yield record
            # The real claim seals only after the owned-Job record is attached.
            self.assertIn('owned_execution_completion', record)
            record['post_execution_verified'] = True
        return held()

    def supervise(self, argv, **kwargs):
        self.calls['supervise'] = (argv, kwargs)
        kwargs['stdout_path'].write_text('test result: ok. 1 passed\n', encoding='utf-8')
        kwargs['stderr_path'].write_text('MODEL_INFERENCE_DEVICE x candle-cuda\n', encoding='utf-8')
        return Result(0, {'scope': 'owned-job'})

    def run_case(self, env=None, tier='q8'):
        env = env or {'CUDA_VISIBLE_DEVICES': UUID, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'}
        return guarded.run(self.args(tier), env, claim=self.claim, supervise=self.supervise,
                           load=load_policy, clock=lambda: 0.0)

    def test_the_case_runs_inside_the_uuid_claim_with_its_stated_estimate(self):
        receipt = self.run_case()
        self.assertTrue(receipt['accepted'])
        backend, policy, options = self.calls['claim']
        self.assertEqual(backend, 'candle-cuda')
        self.assertEqual(policy.cuda_device_uuid, UUID)
        self.assertEqual(options['constraints'], {'required_cuda_device_uuid': UUID})
        self.assertTrue(options['require_owned_completion'])
        # Admission waits for the measured q8 estimate plus the reserve, never for the whole card.
        self.assertEqual(policy.claim_gpu_estimate[1], guarded.TIER_ESTIMATE_BYTES['q8'])
        self.assertLess(policy.claim_gpu_estimate[1], policy.child_gpu_cap_bytes)
        self.assertEqual(policy.child_gpu_cap_bytes, 81920 * guarded.MIB - guarded.GPU_FREE_RESERVE_BYTES)
        argv, kwargs = self.calls['supervise']
        self.assertEqual(argv[1:], [FQN, '--exact', '--ignored', '--nocapture', '--test-threads=1'])
        self.assertEqual(kwargs['env']['MODEL_INFERENCE_CASE_FQN'], FQN)
        self.assertEqual(kwargs['static_floor_gpu_bytes'], guarded.TIER_ESTIMATE_BYTES['q8'])
        self.assertTrue(kwargs['retain_owned_completion'])
        self.assertEqual(kwargs['claim_deadline_monotonic'], 10_000.0)
        log = (self.root / 'case.log').read_text(encoding='utf-8')
        self.assertIn('test result: ok. 1 passed', log)
        self.assertIn('MODEL_INFERENCE_DEVICE', log)

    def test_a_card_other_than_the_selected_uuid_is_refused_before_any_claim(self):
        other = 'GPU-00000000-0000-0000-0000-000000000000'
        with self.assertRaises(ValueError):
            self.run_case({'CUDA_VISIBLE_DEVICES': other, 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID'})
        self.assertNotIn('claim', self.calls)

    def test_an_estimate_that_cannot_fit_the_card_is_refused(self):
        self.selected.write_text(json.dumps({'uuid': UUID, 'memory.total': '40960'}), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_case()
        self.assertNotIn('claim', self.calls)


if __name__ == '__main__':
    unittest.main()
