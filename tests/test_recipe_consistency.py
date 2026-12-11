"""Prevent training/reproduction drift in the recipe that produced our scores."""
import json
from pathlib import Path
import shlex
import unittest
from project.scale_study import commands

ROOT = Path(__file__).resolve().parents[1]


def flags(tokens):
    return dict(t[2:].split('=', 1) for t in tokens if t.startswith('--') and '=' in t)


class RecipeConsistencyTests(unittest.TestCase):
    def test_d8_reproduction_matches_measured_sft_and_config(self):
        actual = flags(json.loads((ROOT/'results/d8_sft_balanced/train_command.json').read_text()))
        line = next(x for x in (ROOT/'runs/reproduce_d8_sft_balanced.sh').read_text().splitlines()
                    if ' scripts.chat_sft ' in x)
        reproduced = flags(shlex.split(line))
        for key in ('source', 'model-tag', 'model-step', 'output-tag', 'mixture',
                    'num-iterations', 'init-lr-frac', 'batch-size', 'device-batch-size', 'max-seq-len'):
            self.assertEqual(actual[key], reproduced[key], key)
        recipe = next(x for x in json.loads((ROOT/'configs/studies/sft.json').read_text())['variants']
                      if x['tag']=='d8_sft_balanced')
        self.assertEqual(actual['mixture'], recipe['sft_mixture'])
        self.assertEqual(int(actual['num-iterations']), recipe['sft_steps'])
        self.assertEqual(float(actual['init-lr-frac']), recipe['sft_init_lr_frac'])

    def test_d12_command_values_match_config_not_just_defaults(self):
        c = json.loads((ROOT/'configs/studies/scale.json').read_text())
        pre, sft = map(flags, commands(c))
        for cmd in (pre, sft):
            for flag, key in [('max-seq-len','sequence_length'), ('batch-size','batch_size')]:
                self.assertEqual(int(cmd[flag]), c[key])
        self.assertEqual(int(pre['depth']), c['depth'])
        self.assertEqual(int(pre['head-dim']), c['head_dim'])
        self.assertEqual(int(pre['num-iterations']), c['pretrain_steps'])
        self.assertEqual(int(sft['model-step']), c['pretrain_steps'])
        self.assertEqual(int(sft['num-iterations']), c['sft_steps'])
        self.assertEqual(float(sft['init-lr-frac']), c['sft_init_lr_frac'])
        self.assertEqual(sft['mixture'], c['sft_mixture'])
