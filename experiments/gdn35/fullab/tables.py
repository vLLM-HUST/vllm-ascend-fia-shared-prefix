"""Render aggregate Markdown without storing any customer text or tokens."""
from statistics import mean
from pathlib import Path
import json,gzip
def read(name):
    return json.loads(Path("evidence",name+".json").read_text())
def row(*values):
    print("| "+" | ".join(f"{v:.3f}" if isinstance(v,float) else str(v) for v in values)+" |")
def title(name,labels):
    print("\n## "+name+"\n")
    row(*labels.split())
    print("|"+"---|"*len(labels.split()))
def label(k):
    return k.replace("qasper","QASPER").replace("gsm8k","GSM8K").replace("field","MultiFieldQA-en").replace("share","ShareGPT").removesuffix(".all")
def pair(p,key):
    return f"{p['A'][key]:.3f} → {p['B'][key]:.3f}"
def ci(p,key):
    return "[%.3f, %.3f]"%tuple(p["ci"][key])

def render():
    results=read("results")
    sets={k:v for k,v in results.items() if k.endswith(".all")}
    print("# 910B2 完整对照表\n\n时间单位为秒，变化为 B 相对 A 的百分比。负延迟变化表示改善。计数是两轮之和，质量区间按成对簇计算。cold 表示批前清缓存，hot 表示先生成一条公共种子，net 将该种子的整个生成耗时加回。")
    title("全部请求，含各批次实际回退","工作负载 请求记录 请求/s 变化% 有效输出/s 变化% P95 变化% TTFT 变化%")
    for k,v in sets.items():
        p=v["merged"]
        row(label(k),p["A"]["n"],*[x for key in ("rps","tps","p95","ttft") for x in (pair(p,key),p["delta"][key])])
    title("热测计入种子成本","工作负载 种子总秒 净请求/s 变化% 净有效输出/s 变化% 等待P95 变化% 等待TTFT 含种子输出/s")
    for k,v in sets.items():
        if ".hot." in k:
            p=v["merged"]
            row(label(k),pair(p,"seed_seconds"),*[x for key in ("net_rps","net_tps","net_p95") for x in (pair(p,key),p["delta"][key])],pair(p,"net_ttft"),pair(p,"net_all_tps"))
    title("逐轮变化及合并变化","工作负载 轮次 请求% 输出% P95% TTFT% 净请求% 净输出% 净P95% 评分差pp 接受率差pp")
    for k,v in sets.items():
        for turn,p in zip(("1","2","合并"),[*v["rounds"],v["merged"]]):
            row(label(k),turn,*[p["delta"][m] for m in ("rps","tps","p95","ttft","net_rps","net_tps","net_p95")],*[p["B"][m]-p["A"][m] for m in ("score","accept")])
    title("质量与不确定性","工作负载 簇数 评分% 分差95%区间pp MTP接受率% 接受率差95%区间pp 截断率差95%区间pp 净请求吞吐变化95%区间%")
    for k,v in sets.items():
        p=v["merged"]
        row(label(k),p["ci"]["clusters"],pair(p,"score"),ci(p,"score"),pair(p,"accept"),ci(p,"accept"),ci(p,"truncation"),ci(p,"net_rps"))
    title("逐轮绝对值，含生成与图计数","场景 轮次 组 请求/s 输出/s P95 TTFT 净请求/s 净输出/s 净P95 均长 EOS 截断 MTP% 目标 草稿 评分%")
    for k,v in sets.items():
        for i,p in enumerate(v["rounds"],1):
            for a in "AB":
                row(label(k),i,a,*[p[a][m] for m in ("rps","tps","p95","ttft","net_rps","net_tps","net_p95","length","eos","truncated","accept","target","draft","score")])
    title("输出诊断","工作负载 平均长度 EOS数A/B 截断数A/B 回答变化数 首token变化数 种子变化数 重复四元组率%")
    for k,v in sets.items():
        p=v["merged"]
        row(label(k),pair(p,"length"),*[str(p["A"][f])+"/"+str(p["B"][f]) for f in ("eos","truncated")],p["changed"],p["first"],p["summary_changed"],pair(p,"repeat4"))
    title("按批次分层","场景 记录数 请求/s 输出/s P95 净请求% 净输出% 净P95% 评分%")
    for k,v in results.items():
        if k in sets:continue
        p=v["merged"]
        row(label(k),p["A"]["n"],pair(p,"rps"),pair(p,"tps"),pair(p,"p95"),p["delta"]["net_rps"],p["delta"]["net_tps"],p["delta"]["net_p95"],pair(p,"score"))
    print("\n合格和回退是一组划分，实际命中、混合、未命中是另一组，不能跨划分相加。hit 表示 B 整批都有缓存命中，可能只有原生 2048。")
    title("调度与重放，每个 TP 组取一个 rank","场景 组 命中请求 命中token 预填充token 共读层次 目标重放 草稿重放 填充重放 种子目标重放 种子草稿重放")
    for k,v in sets.items():
        for arm in "AB":
            m=v["merged"][arm]
            row(label(k),arm,m["hits"],m["cached"],m["prompt"]-m["cached"],m["parent"],m["target"],m["draft"],m["padded"],m["seed_target"],m["seed_draft"])
    title("同批 16 题消融，单轮","组 热批秒 热请求/s 热输出/s 热P95 热TTFT 种子秒 净请求/s 净P95 F1")
    for arm,m in read("micro").items():
        row(arm,*[m[k] for k in ("elapsed","rps","tps","p95","ttft","seed_seconds","net_rps","net_p95","score")])
    title("双卡整模型 HBM，三次窗口均值","阶段 A读GB B读GB 变化% A写GB B写GB 变化% A总GB B总GB 变化%")
    data=read("traffic")
    for key in data["A"]:
        vals=[]
        for f in ("read","write","total"):
            a,b=[mean(x[f] for x in data[arm][key]) for arm in "AB"]
            vals.extend([a,b,100*(b/a-1)])
        row(key,*vals)
    title("初始化与动态编译诊断","进程 引擎初始化秒 预热诊断秒 KKT二进制数 批内新增二进制的次数 超4秒批次 两者交集")
    jit=read("jit")
    for name,v in read("runtime").items():
        if name not in jit:continue
        j=jit[name]
        row(name,v["initialization"],v["warm"],j["binaries"],*[sum(m[k] for m in j["groups"].values()) for k in ("compile","over4","over4_compile")])
    print("\n初始化从引擎创建计至配置确认。预热诊断为专用批次的 generate 累计时间，包含诊断钩子。文件落盘与慢批时间重叠是事后相关性分析。")
if __name__=="__main__":
    render()
