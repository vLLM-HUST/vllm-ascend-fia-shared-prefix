"""Generate the paired tables from already scored rows. No raw text required."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
out=[]
p=out.append
p("# 910B2 两轮配对明细")
p("每个数据集只有一个独立簇。重复测量不增加独立题数，不能给出质量非劣结论。各表的吞吐、P95 和首 token 时间均由逐请求记录复算。")
p("cold 指清空缓存后投递，批内可能自然命中。hot 排除种子。net 将种子时间计入整批墙钟以及每个请求的等待时间，分子仅计正式回答。seed 为种子本身。")
def fmt(x):
    return '—' if x is None else f'{x:.3f}'
def body(key):
    return [json.loads(x) for x in (root/'results'/(key+'.jsonl')).read_text().splitlines()]
def table(names):
    p('\n| '+' | '.join(names.split())+' |')
    p('|'+'---|'*len(names.split()))
def row(*items):
    p('| '+' | '.join(map(str,items))+' |')
arms={'A':('AFG','left'),'F':('AF','right'),'G':('AG','right'),'FG':('AFG','right'),'P':('AP','right'),'D':('AD','right'),'DG':('ADG','right')}
for a,(key,side) in arms.items():
    p('\n## '+a+' 组')
    table('任务 缓存 轮次 请求数 秒 token/s req/s P95秒 TTFT秒 TPOT毫秒 长度 正常停止 截断 质量% MTP% 命中请求 命中token 目标重放 草稿重放 共享FIA步 共读层')
    for r in body(key):
        phase,ds,kind,run=r['key']
        v=r[side]
        c=v['counts'][0]
        row(ds,kind,run,v['n'],*[fmt(v[k]) for k in ['seconds','tps','rps','p95','ttft','tpot_ms','length']],
            v['finish'].get('stop',0),v['finish'].get('length',0),fmt(v['quality']),fmt(v['mtp']),v['hits'],v['cached'],
            *[c.get(k,0) for k in ['target_replay','draft_replay','fia_shared','parent_chunk']])
    p('\n单卡占用，单位 GiB。used 为各批次结束后设备已使用量的最大观测值，另列进程分配器的峰值和预留峰值。')
    table('逻辑卡 used allocated peak reserved peak_reserved')
    for i in range(2):
        row(i,*[fmt(max(r[side]['mem'][i][k] for r in body(key))/2**30)
                for k in ('used','allocated','peak','reserved','peak_reserved')])
for key in json.loads(Path(__file__).with_name('pairs.json').read_text()):
    p('\n## '+key+' 配对变化')
    table('任务 缓存 轮次 差异请求 token/s% req/s% P95% TTFT% TPOT% 质量百分点 MTP百分点')
    for r in body(key):
        phase,ds,kind,run=r['key']
        if kind=='seed':continue
        row(ds,kind,run,len(r['diffs']),*[fmt(r['delta'].get(k)) for k in ['tps','rps','p95','ttft','tpot_ms']],
            *[fmt(r['right'][k]-r['left'][k]) if r['left'][k]!=None and r['right'][k]!=None else '—' for k in ['quality','mtp']])
p('\n## 双卡 HBM 单独采样')
p('单位为GiB。两卡 100 Hz 整窗积分。与主计时分开，GSM8K 使用另一组题。')
table('任务 缓存 组 输出 读 写 总量 GiB/token 读变化% 写变化% 总变化% 每token变化%')
ref={}
for run in ('n1','z1'):
    for r in json.loads((root/run/'model-hbm.json').read_text()):
        k=r['ds'],r['kind']
        v=[x*1000/1024 for x in (r["read"],r["write"],r["total"],r["total"]/r["tokens"])]
        if r['arm']=='A':ref[k]=v
        row(*k,r['arm'],r['tokens'],*map(fmt,v),*[fmt(100*(a/b-1)) for a,b in zip(v,ref[k])])
(root/'DETAILS.md').write_text('\n'.join(out)+'\n',encoding='utf-8',newline='\n')
