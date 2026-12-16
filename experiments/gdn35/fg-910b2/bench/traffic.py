"""Integrate per-device MiB/s samples in units of 1000 MiB over synchronized windows only."""
import sqlite3,json,itertools,sys,subprocess,time
from pathlib import Path
def profiler(dest,devices,seconds):
    log=open(dest+".log","w")
    proc=subprocess.Popen(["msprof","--sys-devices="+devices,"--sys-period="+str(seconds),
        "--sys-hardware-mem=on","--sys-hardware-mem-freq=100","--output="+str(Path(dest).absolute())],
        stdout=log,stderr=log)
    time.sleep(7)
    if proc.poll() is not None: raise RuntimeError(dest+".log")
    return proc

def integrate(root,rows):
    dbs=list(Path(root).glob("PROF*/device_*/sqlite/hbm.db"))
    assert dbs
    for p in dbs:
        with sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True) as db:
            for event in ("read","write"):
                samples=db.execute("select timestamp,sum(bandwidth) from HBMbwData where event_type=? group by timestamp order by timestamp",(event,)).fetchall()
                assert len(samples)>2
                for row in rows:
                    start,end=row['start'],row['end']
                    assert samples[0][0]<=start<end<=samples[-1][0],(start,end,samples[0],samples[-1])
                    gb=sum(max(0,min(end,b)-max(start,a))*bw for (a,_),(b,bw) in itertools.pairwise(samples))/1e12
                    row.setdefault('device',{}).setdefault(p.parents[1].name,{})[event]=gb
                    row[event]=row.get(event,0)+gb
    for row in rows:
        row["total"]=row["read"]+row["write"]
    return rows

if __name__=="__main__":
    print(json.dumps(integrate(sys.argv[1],[json.loads(line) for line in open(sys.argv[2])]),indent=2))
