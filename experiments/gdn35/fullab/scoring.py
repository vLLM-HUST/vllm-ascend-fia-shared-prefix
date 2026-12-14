"""Score unredacted answers locally. Only export aggregate statistics."""
import json,re,string
from decimal import Decimal
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tokenizers import Tokenizer

def words(s):
    s=s.lower().translate(str.maketrans("","",string.punctuation))
    return re.sub(r"\b(a|an|the)\b"," ",s).split()

def f1(a,b):
    x,y=words(a),words(b)
    return 200*sum((Counter(x)&Counter(y)).values())/(len(x)+len(y)) if x and y else 0.

def reference(a):
    if a["unanswerable"]: return "Unanswerable"
    if a["extractive_spans"]: return ", ".join(a["extractive_spans"])
    if a["free_form_answer"]: return a["free_form_answer"]
    assert a["yes_no"] is not None
    return "Yes" if a["yes_no"] else "No"

@lru_cache(1)
def load():
    tok=Tokenizer.from_file("/models/Qwen3.5-35B-A3B/tokenizer.json")
    refs={}
    for paper in json.loads(Path("qasper-test-v0.3.json").read_text()).values():
        for q in paper["qas"]:
            refs["qasper",q["question_id"]]=[reference(a["answer"]) for a in q["answers"]]
    for i,line in enumerate(open("test.jsonl")):
        refs["gsm8k",str(i)]=Decimal(json.loads(line)["answer"].split("####")[-1].strip().replace(",",""))
    for i,line in enumerate(open("multifieldqa_en.jsonl")):
        refs["field",str(i)]=json.loads(line)["answers"]
    want={k for line in open("jobs.jsonl") if '"ds":"share"' in line for k,p in json.loads(line)["items"]}
    with open("/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json") as f:
        text=f.read(16*1024*1024)
    pos=1
    while want:
        while text[pos].isspace() or text[pos]==",":pos+=1
        item,pos=json.JSONDecoder().raw_decode(text,pos)
        if item["id"] in want:
            refs["share",item["id"]]=[item["conversations"][1]["value"]]
            want.remove(item["id"])
    return tok,refs

@lru_cache(50000)
def quality(ds,k,ids):
    tok,refs=load()
    prediction=tok.decode(list(ids),skip_special_tokens=True)
    ref=refs[ds,k]
    if ds=="gsm8k":
        numbers=re.findall(r"-?\d+(?:\.\d+)?",prediction.replace(",",""))
        return 100.*bool(numbers and Decimal(numbers[-1])==ref)
    return max(f1(prediction,r) for r in ref)

def repetition(ids):
    windows=list(zip(ids,ids[1:],ids[2:],ids[3:]))
    return 100*(1-len(set(windows))/len(windows)) if windows else 0.
