import copy
import unittest
from unittest.mock import patch
from project.data_filters import simple_python

class StubTokenizer:
    def __init__(self,n):self.n=n
    def render_conversation(self,doc,max_tokens):
        doc['messages'][0]['content']='mutation in tokenizer'
        return list(range(min(self.n,max_tokens))),[]

class FilterTests(unittest.TestCase):
    def doc(self,code):return {'messages':[{'role':'user','content':'original prompt'},{'role':'assistant','content':code}]}
    def test_accepts_complete_function_without_mutation(self):
        doc=self.doc('```python\ndef f(x):\n    return x + 1\n```');original=copy.deepcopy(doc)
        with patch('project.data_filters._tokenizer',return_value=StubTokenizer(512)):
            self.assertTrue(simple_python(doc,{}))
        self.assertEqual(doc,original)
    def test_rejects_long_or_incomplete_programs(self):
        with patch('project.data_filters._tokenizer',return_value=StubTokenizer(513)):
            self.assertFalse(simple_python(self.doc('def f():\n return 1'),{}))
        with patch('project.data_filters._tokenizer',return_value=StubTokenizer(20)):
            self.assertFalse(simple_python(self.doc('def f(:'),{}))
            self.assertFalse(simple_python(self.doc('print(1)'),{}))
