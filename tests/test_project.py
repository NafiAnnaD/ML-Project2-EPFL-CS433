import copy
import json
from pathlib import Path
import unittest
from project.runner import ROOT, validate, budget_plan, commands, verify_protected
from project.analyze import summarize, paired_bootstrap, SUBSETS

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'configs/experiments/final.json').read_text())

    def test_protected_sources_match_original_zip(self):
        self.assertEqual(verify_protected(),23)

    def test_all_recipes_have_valid_budget(self):
        for path in (ROOT/'configs/experiments').glob('*.json'):
            c=json.loads(path.read_text())
            validate(c,1,16)
            self.assertLess(budget_plan(c)['total_flops_upper_bound'],3e18)

    def test_overbudget_rejected(self):
        self.c['pretrain_steps']=100000
        with self.assertRaises(ValueError):budget_plan(self.c)

    def test_invalid_distributed_batch_rejected(self):
        with self.assertRaises(ValueError):validate(self.c,3,16)

    def test_ddp_separator_and_fixed_tokenizer(self):
        cmds=commands(self.c,4,8,Path('results/test'),False)
        self.assertEqual(cmds[1][-1],'scripts.tok_train')
        pre=next(cmd for cmd in cmds if 'scripts.base_train' in cmd)
        self.assertEqual(pre[pre.index('scripts.base_train')+1],'--')
        self.assertIn(f'--batch-size={self.c["batch_size"]}',pre)
        self.assertNotIn('--smoke-test',sum(cmds,[]))

    def test_mps_commands_bound_inference_memory(self):
        c=json.loads((ROOT/'configs/experiments/local_candidate.json').read_text())
        cmds=commands(c,1,2,Path('results/test'),True,device='mps')
        for cmd in cmds:
            if any(name in cmd for name in ('scripts.base_train','scripts.chat_sft','scripts.evaluate')):
                self.assertIn('--device-type=mps',cmd)
            if 'scripts.evaluate' in cmd:
                self.assertEqual(cmd[cmd.index('--batch-size')+1],'4')
        base=next(cmd for cmd in cmds if 'scripts.base_train' in cmd)
        self.assertIn('--save-every=1000',base)

    def rows(self,correct):
        return [{'id':k,'family':k.split('/')[0],'subset':k.split('/')[1],'correct':correct} for k in SUBSETS]

    def test_incomplete_suite_has_no_final_score(self):
        self.assertIsNone(summarize(self.rows(True))['final_score'])

    def test_paired_bootstrap_identity_and_improvement(self):
        self.assertEqual(paired_bootstrap(self.rows(True),self.rows(True),100)['ci95'],[0,0])
        self.assertEqual(paired_bootstrap(self.rows(False),self.rows(True),100)['ci95'],[1,1])
        wrong=self.rows(True);wrong[0]['id']='unmatched'
        with self.assertRaises(ValueError):paired_bootstrap(self.rows(False),wrong,100)

if __name__=='__main__':unittest.main()
