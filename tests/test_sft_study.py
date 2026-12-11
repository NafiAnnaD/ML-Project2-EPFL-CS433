import json
import unittest
from project.sft_study import CONFIG, train_command

class SFTStudyTests(unittest.TestCase):
    def test_all_branches_start_from_same_base_and_preserve_reference(self):
        variants=json.loads(CONFIG.read_text())['variants']
        self.assertEqual(len({v['tag'] for v in variants}),3)
        for v in variants:
            cmd=train_command(v)
            self.assertIn('--source=base',cmd)
            self.assertIn('--model-tag=d8_local_final',cmd)
            self.assertIn('--model-step=4000',cmd)
            self.assertNotEqual(v['tag'],'d8_local_final')
            self.assertIn('--init-lr-frac=0.2',cmd)

    def test_controlled_factors(self):
        a,b,c=json.loads(CONFIG.read_text())['variants']
        self.assertEqual(a['sft_mixture'],b['sft_mixture'])
        self.assertEqual(b['sft_steps'],c['sft_steps'])
        self.assertEqual([v['sft_steps'] for v in [a,b,c]],[200,400,400])
        self.assertNotEqual(b['sft_mixture'],c['sft_mixture'])
