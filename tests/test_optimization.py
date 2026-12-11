import json
import unittest
from project.optimize import PLAN, command, lineage

class OptimizationTests(unittest.TestCase):
    def setUp(self):self.plan=json.loads(PLAN.read_text())

    def test_unique_children_preserve_reference_and_parent(self):
        tags=[r['tag'] for r in self.plan['runs']]
        self.assertEqual(len(tags),len(set(tags)))
        self.assertNotIn(self.plan['reference'],tags)
        seen={'d8_local_final'}
        for r in self.plan['runs']:
            self.assertIn(r['parent'],seen)
            if r['stage']=='pretrain':seen.add(r['tag'])

    def test_reproduction_includes_continued_pretraining(self):
        chain=lineage('d8_opt_domain_balanced',self.plan)
        self.assertEqual(len(chain),3)
        self.assertIn('--init-from=d8_local_final:4000',chain[1])
        self.assertIn('--model-tag=d8_opt_domain_base',chain[2])
        self.assertIn('--model-step=800',chain[2])

    def test_reference_reproduction_pins_original_base(self):
        chain=lineage('d8_sft_balanced',self.plan)
        self.assertEqual(len(chain),2)
        self.assertIn('--num-iterations=4000',chain[0])
        self.assertIn('--model-step=4000',chain[1])
        self.assertIn('--output-tag=d8_sft_balanced',chain[1])

    def test_branch_compute_limits(self):
        flops={'d8_local_final':1.58330353876992e17}
        for r in self.plan['runs']:
            total=flops[r['parent']]+301991184*128*1024*r['steps']
            self.assertLess(total,3e18)
            if r['stage']=='pretrain':flops[r['tag']]=total
