"""Exercise the real runner setup without starting downloads or GPU training."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from project import runner


class FinalRunnerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.chdir, os.getcwd())
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.out = Path(cache.name).resolve() / 'results' / 'd16_final'
        env = patch.dict(os.environ, NANOCHAT_BASE_DIR=cache.name, DEVICE_TYPE='mps',
                         NPROC='1', DEVICE_BATCH_SIZE='2', TEAM_NAME='Original team')
        env.start()
        self.addCleanup(env.stop)

    def launch(self, *args):
        with patch('sys.argv', ['project.runner', *args]), patch('builtins.print'), \
                patch('torch.backends.mps.is_available', return_value=True), \
                patch('project.runner.subprocess.run', side_effect=InterruptedError) as stage:
            with self.assertRaises(InterruptedError):
                runner.main()
            self.assertIn('scripts.prepare_data', stage.call_args.args[0])

    def test_fresh_cache_and_resume_preserve_card(self):
        self.launch()
        card = self.out / 'data_card_narrative.json'
        original = json.loads(card.read_text())
        self.assertEqual(original['team'], 'Original team')
        self.assertIn('isolated sandbox', original['notes'])
        os.environ['TEAM_NAME'] = 'Different team'
        self.launch('--resume')
        self.assertEqual(json.loads(card.read_text()), original)

    def test_incompatible_resume_does_not_overwrite_metadata(self):
        self.launch()
        before = {p: p.read_bytes() for p in self.out.glob('*.json')}
        os.environ.update(DEVICE_BATCH_SIZE='4', TEAM_NAME='Different team')
        with self.assertRaisesRegex(ValueError, 'Resume provenance changed'):
            self.launch('--resume')
        self.assertEqual({p: p.read_bytes() for p in self.out.glob('*.json')}, before)
