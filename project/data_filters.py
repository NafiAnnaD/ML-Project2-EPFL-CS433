"""Filter catalog examples by length and Python syntax without changing their content."""
import ast
import copy
import re
from functools import lru_cache

@lru_cache(maxsize=1)
def _tokenizer():
    from nanochat.tokenizer import get_tokenizer
    return get_tokenizer()

def simple_python(document,record):
    # render_conversation can merge system messages in place, so use a copy.
    ids,_=_tokenizer().render_conversation(copy.deepcopy(document),max_tokens=513)
    if len(ids)>512:return False
    answers=[m['content'] for m in document['messages'] if m['role']=='assistant']
    if not answers or not isinstance(answers[-1],str):return False
    text=answers[-1]
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,re.S)
    code=blocks[0] if blocks else text
    if len([line for line in code.splitlines() if line.strip()])>40:return False
    try:tree=ast.parse(code)
    except (SyntaxError,ValueError):return False
    return any(isinstance(node,ast.FunctionDef) for node in tree.body)
