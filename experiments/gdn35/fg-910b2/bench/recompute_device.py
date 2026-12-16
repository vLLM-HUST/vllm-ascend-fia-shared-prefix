"""Recompute from raw msprof HBM databases. Standard library only."""
import json,sqlite3,itertools,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'evidence'

def recompute(tag):
    rows=[json.loads(line) for line in (root/(tag+'-windows.jsonl')).read_text().splitlines()]
    expected=json.loads((root/(tag+'.json')).read_text())
    with sqlite3.connect((root/(tag+'-hbm.db')).as_uri()+"?mode=ro",uri=True) as db:
        for event in ("read","write"):
            samples=db.execute("select timestamp,sum(bandwidth) from HBMbwData where event_type=? group by timestamp order by timestamp",(event,)).fetchall()
            for r,e in zip(rows,expected,strict=True):
                l,h=r["start"],r["end"]
                assert samples[0][0]<=l<h<=samples[-1][0]
                size=sum(max(0,min(h,b)-max(l,a))*bw for (a,_),(b,bw) in itertools.pairwise(samples))/1e12
                assert abs(size-e[event])<1e-8
                r[event]=size*1000/r["steps"]
                r["total"]=r.get("total",0)+r[event]
    for group in dict.fromkeys(x["prefix"] for x in rows):
        pairs=[x for x in rows if x["prefix"]==group]
        assert len(pairs)==4 and pairs[0]["arm"]==pairs[3]["arm"]=="A"
        def mean(key):
            a,b=(statistics.mean(x[key] for x in pair) for pair in (pairs[::3],pairs[1:3]))
            return f"{a:.4f} → {b:.4f} ({(b/a-1)*100:+.2f}%)"
        print('|',tag,group,'|',' | '.join(mean(k) for k in ['us','read','write','total']),'|')

if __name__=='__main__':
    print('| 路径 | 每步 μs | 读取 MiB | 写入 MiB | 合计 MiB |')
    print('|---|---:|---:|---:|---:|')
    for tag in ('fia','fia8','gdn','gdn320','copy','copy64','fla320'):
        recompute(tag)
