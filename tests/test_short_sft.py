import json
from pathlib import Path
import unittest
from project.optimize import command, lineage

ROOT=Path(__file__).resolve().parents[1]

class ShortSFTTests(unittest.TestCase):
    def test_shorter_horizons_preserve_best_recipe_and_reproduction(self):
        plan=json.loads((ROOT/'configs/studies/short_sft.json').read_text())
        best=json.loads((ROOT/'configs/studies/sft.json').read_text())['variants'][-1]
        self.assertEqual({r['steps'] for r in plan['runs']},{100,200})
        for r in plan['runs']:
            self.assertEqual(r['mixture'],best['sft_mixture'])
            self.assertEqual(r['lr'],best['sft_init_lr_frac'])
            self.assertEqual(r['parent_step'],4000)
            self.assertNotEqual(r['tag'],best['tag'])
            chain=lineage(r['tag'],plan)
            self.assertEqual(len(chain),2)
            self.assertEqual(chain[-1],command(r))
            self.assertIn('--model-tag=d8_local_final',chain[-1])
