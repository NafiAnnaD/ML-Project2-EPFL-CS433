import json
from pathlib import Path
import tempfile
import unittest
from project.scale_study import commands,prune_owned_checkpoints,CONFIG
from project.runner import budget_plan

class ScaleTests(unittest.TestCase):
    def test_plan_and_commands_are_consistent(self):
        c=json.loads(CONFIG.read_text());pre,sft=commands(c)
        self.assertIn('--depth=12',pre)
        self.assertIn(f'--num-iterations={c["pretrain_steps"]}',pre)
        self.assertIn(f'--model-step={c["pretrain_steps"]}',sft)
        self.assertEqual(budget_plan(c)['pretrain_tokens'],1048576000)
        self.assertLess(budget_plan(c)['total_flops_upper_bound'],3e18)

    def test_rolling_retains_replacement_and_ignores_unrelated_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'base_checkpoints/d12_scale';folder.mkdir(parents=True)
            for step in (500,1000):
                (folder/f'model_{step:06d}.pt').write_bytes(b'weights')
                (folder/f'optim_{step:06d}_rank0.pt').write_bytes(b'optimizer')
                (folder/f'meta_{step:06d}.json').write_text(json.dumps({'step':step}))
            (folder/'notes.txt').write_text('keep')
            prune_owned_checkpoints(folder,1000,Path(tmp)/'events.jsonl')
            self.assertFalse((folder/'model_000500.pt').exists())
            self.assertTrue((folder/'model_001000.pt').exists())
            self.assertTrue((folder/'notes.txt').exists())
            with self.assertRaises(ValueError):prune_owned_checkpoints(folder,1500,Path(tmp)/'events.jsonl')
            with self.assertRaises(ValueError):prune_owned_checkpoints(Path(tmp)/'unrelated',1000,Path(tmp)/'events.jsonl')
