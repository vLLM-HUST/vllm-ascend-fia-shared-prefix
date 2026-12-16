"""python bench/recompute_model.py RUN ... Reintegrate archival HBM traces."""
import sys,json,math
from pathlib import Path
from traffic import integrate
for folder in map(Path,sys.argv[1:]):
    orig=json.loads((folder/"model-hbm.json").read_text())
    inputs=[{k:v for k,v in row.items() if k not in ('device','read','write','total')} for row in orig]
    recomputed=integrate(folder/'model-hbm',inputs)
    for row,ref in zip(recomputed,orig,strict=True):
        assert set(row['device'])=={'device_0','device_1'}
        for k in ['read','write','total']:
            assert math.isclose(row[k],ref[k],rel_tol=1e-8)
        print(folder.name,row['folder'],row['ds'],row['kind'],row['tokens'],
              *(round(row[k]*1000/1024,3) for k in ['read','write','total']),round(row['total']*1000/1024/row['tokens'],4))
