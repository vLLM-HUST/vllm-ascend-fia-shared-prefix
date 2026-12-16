"""Run from data/. Pair complete runs by explicit A:variant arguments."""
import json,sys,random,statistics,math,itertools
from collections import Counter,defaultdict
from pathlib import Path
from scoring import quality,repetition
def pct(x,p=.95):
    x=sorted(x)
    if not x:return None
    v=(len(x)-1)*p
    lo=int(v)
    return x[lo]+(x[math.ceil(v)]-x[lo])*(v-lo)
def read(d):
    d=Path(d)
    assert any(l.startswith('COMPLETE') for l in (d/'engine.log').open()),d
    a=[json.loads(l) for l in (d/'raw.jsonl').open()]
    out={}
    seeds={}
    for b in a:
        key=b['phase'],b['ds'],b['group']
        if b['kind']=='seed':
            seeds[key]=b
        out[key+(b['kind'],)]=b
        if b['kind']=='hot':
            seed=seeds[key]
            out[key+('net',)]=dict(b,extra=seed['elapsed'],seed=seed)
    return out
def fraction(n,d):
    return 100*n/d if d else None

def describe(batches):
    cnt=[Counter(),Counter()]
    peaks=[Counter(),Counter()]
    sec=0
    users=[]
    for b in batches:
        extra=b.get('extra',0)
        sec+=b['elapsed']+extra
        for step in ([b['seed'],b] if extra else [b]):
            for i,st in enumerate(step['stats']):
                cnt[i].update(st['counts'])
                peaks[i]|=Counter({k:st[k] for k in ['allocated','reserved','peak','peak_reserved']})
                peaks[i]|=Counter(used=st['free_total'][1]-st['free_total'][0])
        users.extend((b['ds'],r,extra) for r in b['requests'])
    n=len(users)
    lens=[len(r['ids']) for d,r,e in users]
    mtp=[t for d,r,e in users for t in r['mtp']]
    q=[quality(d,r['id'],tuple(r['ids'])) for d,r,e in users if r['id']!='seed']
    return dict(n=n,seconds=sec,tps=sum(lens)/sec,rps=n/sec,
        p95=pct([r['seconds']+e for d,r,e in users]),
        ttft=statistics.mean(r['ttft']+e for d,r,e in users),
        tpot_ms=statistics.mean([(r['seconds']-r['ttft'])*1e3/(len(r['ids'])-1) for d,r,e in users if len(r['ids'])>1] or [0]),
        length=sum(lens)/n,finish=dict(Counter(r['finish'] for d,r,e in users)),
        trunc=fraction(sum(r['finish']=='length' for d,r,e in users),n),
        repeats=statistics.mean(repetition(r['ids']) for d,r,e in users),
        quality=statistics.mean(q) if q else None,
        cached=sum(r['cached'] for d,r,e in users),hits=sum(r['cached']>0 for d,r,e in users),
        accepted=sum(t[1] for t in mtp),drafts=sum(t[0] for t in mtp),
        mtp=fraction(sum(t[1] for t in mtp),sum(t[0] for t in mtp)),counts=list(map(dict,cnt)),mem=list(map(dict,peaks)))
def ci(batches):
    clusters=defaultdict(list)
    for a,b in batches:
        clusters[a['group']].append((a,b))
    if len(clusters)<8:return None
    def features(rows):
        r=describe(rows)
        return [r['n'],r['quality']*r['n'],r['accepted'],r['drafts'],r['finish'].get('length',0)]
    def calc(x):
        n,q,a,d,t=map(sum,zip(*x))
        return [q/n,fraction(a,d),fraction(t,n)]
    values=[[features(rows) for rows in zip(*c)] for c in clusters.values()]
    rng=random.Random(20261216)
    diffs=defaultdict(list)
    for i in range(5000):
        left,right=map(calc,zip(*rng.choices(values,k=len(values))))
        for k,a,b in zip(['quality','mtp','trunc'],left,right):
            if a is not None and b is not None:diffs[k].append(b-a)
    return {k:[pct(x,.025),pct(x,.975)] for k,x in diffs.items() if len(x)==5000}
def compare(paths):
    data=defaultdict(list)
    for idx,pair in enumerate(paths):
        a,b=map(read,pair.split(':'))
        assert a.keys()==b.keys()
        for k in a:
            phase,ds,grp,kind=k
            if phase=='warm': continue
            for run in ('all',str(idx+1)):
                data[phase,ds,kind,run].append((a[k],b[k]))
    for k,pairs in data.items():
        left,right=map(describe,zip(*pairs))
        diffs=[]
        for a,b in pairs:
            for x,y in zip(a['requests'],b['requests'],strict=True):
                assert (x['id'],x['sha'])==(y['id'],y['sha'])
                if (x['ids'],x['finish'],x['stop'],x['cached'])!=(y['ids'],y['finish'],y['stop'],y['cached']):
                    pos=next((i for i,(u,v) in enumerate(itertools.zip_longest(x['ids'],y['ids'])) if u!=v),None)
                    diffs.append([x['id'],pos,x['cached'],y['cached'],x['finish'],y['finish']])
        print(json.dumps(dict(key=k,left=left,right=right,diffs=diffs,
            delta={m:100*(right[m]/left[m]-1) for m in ['tps','rps','p95','ttft','tpot_ms'] if left[m]},
            ci=ci(pairs) if k[-1]=='all' and k[2]!='seed' else None)))
if __name__=='__main__':compare(sys.argv[1:])
