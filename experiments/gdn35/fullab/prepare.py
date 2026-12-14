"""Freeze workload before evaluating either arm. Never distribute prompt contents."""
import hashlib,json
from pathlib import Path
from tokenizers import Tokenizer

model=Path("/models/Qwen3.5-35B-A3B")
tok=Tokenizer.from_file(str(model/"tokenizer.json"))
def enc(text):
    return tok.encode(text,add_special_tokens=False).ids
def read(name):
    return [json.loads(s) for s in Path(name+".jsonl").read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

head="<|im_start|>user\n"
tail="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
share=Path("/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json")
files=[share,model/"tokenizer.json",model/"chat_template.jinja",Path("qasper-test-v0.3.json"),Path("test.jsonl"),Path("train.jsonl"),Path("multifieldqa_en.jsonl")]
manifest={str(p):sha(p) for p in files}
jobs=[]
def add(dataset,group,items,seed=None,clipped=0):
    assert all(0<len(p)<=65536-8192 for _,p in items)
    jobs.append(dict(ds=dataset,group=group,items=items,seed=seed,clipped=clipped))
papers=json.loads(Path("qasper-test-v0.3.json").read_text())
for k,p in papers.items():
    body=p["title"]+"\n"+p["abstract"]+"\n"+"\n".join(s for sec in p["full_text"] for s in sec["paragraphs"])
    full=enc(head+"Read the paper excerpt. Answer the question in one short sentence.\n"+body)
    prefix=full[:4096]
    qs=[[q["question_id"],prefix+enc("\nQuestion: "+q["question"]+tail)] for q in p["qas"]]
    seed=prefix+enc("\nSummarize this paper in a sentence."+tail)
    add("qasper",k,qs,seed,len(full)-len(prefix))
prefix=enc(head+"Solve the final math problem. Examples include reasoning. For the final problem return only the final numeric answer.")
paths={len(prefix):[]}
for x in read("train"):
    demo=enc("\nQuestion: "+x["question"]+"\nAnswer: "+x["answer"])
    for n,items in list(paths.items()):
        if n+len(demo)<=4096:
            paths.setdefault(n+len(demo),items+[demo])
    if 4096 in paths:
        prefix+=sum(paths[4096],[])
        break
assert len(prefix)==4096
math=[[str(i),prefix+enc("\nQuestion: "+x["question"]+"\nAnswer:"+tail)] for i,x in enumerate(read("test"))]
seed=prefix+enc("\nQuestion: "+read("train")[-1]["question"]+"\nAnswer:"+tail)
for i in range(0,len(math),4):
    add("gsm8k",str(i//4),math[i:i+4],seed)
mf=[]
for i,x in enumerate(read("multifieldqa_en")):
    tokens=enc(head+"Give only the short answer based on the text.\n"+x["context"]+"\nQuestion: "+x["input"]+tail)
    mf.append([str(i),tokens])
chats=[]
with open(share) as f:
    data=f.read(16*1024*1024)
pos=1
while len(chats)<32:
    while data[pos].isspace() or data[pos]==",":pos+=1
    item,pos=json.JSONDecoder().raw_decode(data,pos)
    turns=item["conversations"]
    if len(turns)<2 or turns[0]["from"]!="human" or turns[1]["from"]!="gpt":continue
    ids=enc(head+turns[0]["value"]+tail)
    if 32<=len(ids)<=512:
        chats.append([item["id"],ids])
for ds,array in (("field",mf),("share",chats)):
    for i in range(0,len(array),4):
        add(ds,str(i//4),array[i:i+4])
with open("jobs.jsonl","w") as f:
    for job in jobs:
        print(json.dumps(job,separators=(",",":")),file=f)
manifest["jobs"]=sha("jobs.jsonl")
for ds in ("qasper","gsm8k","field","share"):
    a=[j for j in jobs if j["ds"]==ds]
    lengths=[len(p) for j in a for k,p in j["items"]]
    manifest[ds]=[len(a),len(lengths),max(lengths),sum(j["clipped"]>0 for j in a)]
    assert len({k for j in a for k,p in j["items"]})==len(lengths)
assert manifest["jobs"]=="6c41f1302c7d8e5e99f1253810d402325ab3f16dc58a72482f3c46c7ee95e675"
Path("manifest.json").write_text(json.dumps(manifest,indent=2))
print(manifest,flush=True)
