import json
import unittest
from project.continuation_study import CONFIG,train_command

class ContinuationTests(unittest.TestCase):
    def test_shared_incumbent_parent_and_identical_update_settings(self):
        variants=json.loads(CONFIG.read_text())['variants']
        self.assertEqual(len({v['tag'] for v in variants}),3)
        for v in variants:
            c=train_command(v)
            for flag in ['--source=sft','--model-tag=d8_sft_balanced','--model-step=400','--load-optimizer=0','--num-iterations=100','--init-lr-frac=0.05','--warmup-ratio=0.05']:
                self.assertIn(flag,c)
            self.assertNotEqual(v['tag'],'d8_sft_balanced')
