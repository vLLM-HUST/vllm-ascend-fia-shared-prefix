"""Format a JSONL comparison without loading the model or tokenizer."""
import json,sys
from pathlib import Path
for path in map(Path,sys.argv[1:]):
    def pct(x):
        return '-' if x is None else f'{x:.2f}'
    print(path.stem)
    for row in map(json.loads,path.read_text().splitlines()):
        phase,ds,kind,run=row["key"]
        if kind=='seed':continue
        a,b=row['left'],row['right']
        d=row['delta']
        c=b['counts'][0]
        def pp(metric):
            return pct(b[metric]-a[metric]) if None not in (b[metric],a[metric]) else '-'
        print(run,ds,kind,b['n'],len(row['diffs']),*[pct(d[k]) for k in ['tps','rps','p95','ttft']],
              pp('quality'),pp('mtp'),c.get('parent_chunk',0),c.get('fia_shared',0))
