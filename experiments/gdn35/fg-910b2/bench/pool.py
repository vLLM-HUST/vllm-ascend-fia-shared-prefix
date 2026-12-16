"""Aggregate equal task batches with genuinely independent requests retained."""
from pathlib import Path
import json,math
root=Path(__file__).resolve().parents[1]
runs={'A':['n1/00-A','n2/02-A'],'F':['z1/00-F','z1/07-F'],'G':['n1/02-G','n2/00-G'],'FG':['z1/01-FG','z1/06-FG'],'D':['z1/02-D','z1/05-D'],'DG':['z1/03-DG','z1/04-DG']}
def pct(x):
    x=sorted(x)
    i=.95*(len(x)-1)
    return x[int(i)]+(x[math.ceil(i)]-x[int(i)])*(i-int(i))
def read(path):
    path=root/path
    f=path/'metrics.jsonl'
    return list(map(json.loads,(f if f.exists() else path/'raw.jsonl').read_text().splitlines()))
def total(a,mode):
    seconds=tokens=trunc=0
    latency=[]
    for path in runs[a]:
        for b in read(path):
            if b['phase']!='measure':continue
            if b['kind']=='seed':
                seed=b['elapsed']
                continue
            if b['ds'] in ['gsm8k','qasper'] and b['kind']!=('cold' if mode=='cold' else 'hot'):continue
            offset=seed if mode=='net' and b['kind']=='hot' else 0
            seconds+=b['elapsed']+offset
            for r in b['requests']:
                tokens+=r['length'] if 'length' in r else len(r['ids'])
                latency.append(r['seconds']+offset)
                trunc+=r['finish']=='length'
    assert len(latency)==32
    return tokens/seconds,len(latency)/seconds,pct(latency),tokens,trunc
for mode in ['cold','hot','net']:
    base=total('A',mode)
    for a in runs:
        values=total(a,mode)
        print(mode,a,*[round(v,3) for v in values],*[round(100*(v/t-1),2) for v,t in zip(values[:3],base)])
