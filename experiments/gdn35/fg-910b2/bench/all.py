"""Run in $FG/data with the exact tokenizer, references and private raw results."""
from pathlib import Path
from contextlib import redirect_stdout
from compare import compare
import json
base=Path(__file__).resolve()
pairs=json.loads(base.with_name("pairs.json").read_text())
dest=base.parents[1]/"results"
dest.mkdir(exist_ok=True)
for name,points in pairs.items():
    args=[':'.join('../'+part for part in p.split(':')) for p in points]
    with (dest/(name+'.jsonl')).open('w') as out, redirect_stdout(out):
        compare(args)
    print(name,flush=True)
