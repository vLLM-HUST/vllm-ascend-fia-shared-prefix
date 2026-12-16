"""Constructed 48K workloads. Run inside data/. Only the initial document bank and training examples are shared."""
from tokenizers import Tokenizer
from pathlib import Path
import json,hashlib
tok=Tokenizer.from_file('/models/Qwen3.5-35B-A3B/tokenizer.json')
def enc(s):
    return tok.encode(s,add_special_tokens=False).ids
head="<|im_start|>user\n"
tail="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
papers=json.loads(Path('qasper-test-v0.3.json').read_text())
def body(x):
    return x['title']+'\n'+x['abstract']+'\n'+'\n'.join(t for sec in x['full_text'] for t in sec["paragraphs"])
def read(n):
    return [json.loads(x) for x in open(n+'.jsonl')]
jobs=[]
length=49152+192
for key,p in papers.items():
    if len(p['qas'])<8: continue
    prefix=enc(head+'Read only the first paper. Answer in one short sentence.\nFirst paper:\n'+body(p))
    for other,doc in papers.items():
        if key!=other:
            prefix+=enc('\nOther paper:\n'+body(doc))
        if len(prefix)>=length:break
    prefix=prefix[:length]
    items=[[q['question_id'],prefix+enc('\nQuestion about the first paper: '+q['question']+tail)] for q in p['qas'][:8]]
    jobs.append(dict(ds='qasper',group='bank-'+key,items=items,seed=prefix+enc('\nSummarize the first paper in one sentence.'+tail)))
    if len(jobs)==3:break
train=read('train')
test=read('test')
prefix=enc(head+'Solve the final math problem. Return just its numeric answer. Examples:\n')
for x in train[:-1]:
    demo=enc('\nQuestion: '+x['question']+'\nAnswer: '+x['answer'])
    if len(prefix)+len(demo)<=length:
        prefix+=demo
    if len(prefix)>=49152:break
def prompt(x):
    return prefix+enc('\nQuestion: '+x['question']+'\nAnswer:'+tail)
for i in range(3):
    jobs.append(dict(ds='gsm8k',group='examples-'+str(i),items=[[str(j),prompt(test[j])] for j in range(i*8,i*8+8)],seed=prompt(train[-1])))
with open("long.jsonl","w") as f:
    for job in jobs:
        assert all(49152<len(p)<=57344 and p[:49152]==job['seed'][:49152] for k,p in job['items'])
        print(json.dumps(job,separators=(',',':')),file=f)
        print(job['group'],len(job['seed']),[len(p) for k,p in job['items']])
print(hashlib.sha256(Path('long.jsonl').read_bytes()).hexdigest())
