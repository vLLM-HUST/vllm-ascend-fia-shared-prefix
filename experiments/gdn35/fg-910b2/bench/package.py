"""Archive source, per-request metrics without answers and paired summaries."""
import zipfile,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
files={}
def add(path):
    files[path.relative_to(root).as_posix()]=path.read_bytes()
for glob in ['*.md','*.sh','pyproject.toml','src/hust_fg/*.py','src/hust_fg/*.json','native/*.py','data/*.py','bench/*.py','bench/*.json',
             'evidence/*-hbm.db','evidence/*-windows.jsonl','evidence/*.json','evidence/DEVICE.md',
             'evidence/host.patch','evidence/wheels.sha256','evidence/hbm-units.txt','evidence/long.txt','evidence/native-sha.txt',
             'evidence/prof-AD.jsonl','evidence/check_stage.log','evidence/ub-overflow.txt','results/*.jsonl','wheels*/*.whl','*27.log']:
    for path in root.glob(glob):
        add(path)
for name in ('n1','n2','z1','d5','l2'):
    base=root/name
    if not base.exists():continue
    for glob in ['flags.txt','model-hbm.json','model-hbm/PROF*/device_*/sqlite/hbm.db','??-*/config.jsonl']:
        for path in base.glob(glob):add(path)
    if not (base/'config.jsonl').exists():
        add(base/'setup.json')
        for path in base.glob('??-*/metrics.jsonl'):
            add(path)
        continue
    init=list(map(json.loads,(base/'config.jsonl').read_text().splitlines()))
    files[name+'/setup.json']=json.dumps({**init[0],**{k:init[1][k] for k in ('init_s','cache','stats')}},indent=2).encode()
    for raw in base.glob('??-*/raw.jsonl'):
        lines=[]
        for b in map(json.loads,raw.read_text().splitlines()):
            for r in b['requests']:
                r.pop('text')
                ids=r.pop('ids')
                r['length']=len(ids)
                r['sha_output']=hashlib.sha256(str(ids).encode()).hexdigest()
            lines.append(json.dumps(b))
        files[name+'/'+raw.parent.name+'/metrics.jsonl']=('\n'.join(lines)+'\n').encode()
files['CHECKSUMS.sha256']=''.join(hashlib.sha256(data).hexdigest()+'  '+p+'\n' for p,data in sorted(files.items())).encode()
out=root/'fg-910b2.zip'
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for k,v in sorted(files.items()):z.writestr(k,v)
with zipfile.ZipFile(out) as z:
    assert not z.testzip()
    assert not any('raw.jsonl' in k for k in z.namelist())
print(len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
