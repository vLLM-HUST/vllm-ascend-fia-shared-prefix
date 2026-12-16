"""Strict request and device-evidence checks independent of all model libraries."""
import json,sys
from pathlib import Path

def check(path):
    root=Path(path)
    assert 'COMPLETE' in (root/'engine.log').read_text()
    rows=list(map(json.loads,(root/'raw.jsonl').open()))
    assert rows
    for b in rows:
        assert len(b['stats'])==2 and {x['device'] for x in b['stats']}=={0,1}
        for req in b['requests']:
            assert req['prompt']+8192<=65536
            assert req['finish'] in ('stop','length')
            assert 0<len(req['ids'])<=8192 and sum(req['chunks'])==len(req['ids'])
            assert req['ttft']<=req['seconds']<=b['elapsed']
            assert req['cached']<req['prompt']
            if b['kind']=='salt':assert req['cached']==0
        for st in b['stats']:
            assert st['installed']
            c=st['counts']
            # A cold arrival can hit a prompt produced earlier within the batch.
            if b['kind']=='salt' or not any(r['cached'] for r in b['requests']):
                assert not any(c.get(x) for x in ('parent_chunk','fia_shared','copy_elided_bytes'))
            if c.get('parent_chunk'):
                assert 'G' in b['arm']
                assert c['parent_chunk']==30*c['parent_valid']
                assert c['copy_elided_bytes']==c['parent_valid']*120*1048576
                assert all(r['cached']>0 for r in b['requests'])
                for x in st['samples']:
                    if x['event']=='parent_valid':
                        assert len(set(x['children']+[x['parent']]))==5
                        if 'groups' in x:
                            assert len(x['groups'])==3
                            assert all(len(set(g[1:]))==5 for g in x['groups'])
            if c.get('fia_shared'):
                assert 'F' in b['arm'] and c['target_replay']>=c['fia_shared']
                assert sum(r['cached']>0 for r in b['requests'])>=2
        for key in ('target_replay','draft_replay','parent_chunk','fia_shared','copy_elided_bytes'):
            assert len({x['counts'].get(key,0) for x in b['stats']})==1,key
    for key in ('target_replay','draft_replay'):
        assert sum(b['stats'][0]['counts'].get(key,0) for b in rows)>0,key
    counts=[t for b in rows for r in b['requests'] for t in r['mtp']]
    assert counts and all(0<=a<=d<=1 for d,a in counts)
    print(path,'ok',len(rows),'batches',sum(d for d,a in counts),'valid drafts')
if __name__=='__main__':
    for arg in sys.argv[1:]:check(arg)
