"""The branch selector is a controlled first-token constraint, not a reference answer."""

import json
import os
import subprocess
import time
from pathlib import Path

from vllm import SamplingParams


def datasets(tok):
    def chat(text):
        return tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        )

    assert [tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"] == list(
        range(32, 36)
    )
    papers = json.loads(Path("qasper-test-v0.3.json").read_text())
    batches = []
    for key, p in papers.items():
        if len(p["qas"]) < 4:
            continue
        qs = "\n".join(f"{c}. {q['question']}" for c, q in zip("ABCD", p["qas"]))
        text = (
            p["title"]
            + "\n"
            + p["abstract"]
            + "\n"
            + "\n".join(s for sec in p["full_text"] for s in sec["paragraphs"])
        )
        pre = tok.encode(text, add_special_tokens=False)
        template = chat(
            "Paper excerpt:\n@@@\nQuestions:\n"
            + qs
            + "\nStart with one question letter, then answer only that question in one concise sentence."
        )
        mark = tok.encode("@@@", add_special_tokens=False)
        indices = [
            i for i in range(len(template)) if template[i : i + len(mark)] == mark
        ]
        if not indices or not 0 < 1024 - len(template) + len(mark) <= len(pre):
            continue
        i = indices[0]
        prompt = (
            template[:i]
            + pre[: 1024 - len(template) + len(mark)]
            + template[i + len(mark) :]
        )
        batches.append([(key + c, prompt) for c in "ABCD"])
        if len(batches) == 6:
            break
    assert len(batches) == 6
    path = Path("/models/datasets/ShareGPT/ShareGPT_V3_unfiltered_cleaned_split.json")
    with path.open() as fp:
        text = fp.read(16 * 1024 * 1024)
    decoder = json.JSONDecoder()
    at = 1
    unique = []
    while len(unique) < 16:
        while text[at] in " \n\r\t,":
            at += 1
        sample, at = decoder.raw_decode(text, at)
        turns = sample["conversations"]
        if (
            len(turns) >= 2
            and turns[0]["from"] == "human"
            and turns[1]["from"] == "gpt"
        ):
            tokens = chat(turns[0]["value"])
            if 32 <= len(tokens) <= 512:
                unique.append((sample["id"], tokens))
    return {"qasper": batches, "share": [unique[i : i + 4] for i in range(0, 16, 4)]}


def run(llm, tok, reps):
    data = datasets(tok)
    params = SamplingParams(temperature=0, max_tokens=8192, ignore_eos=False)
    step = llm.llm_engine.step
    done = {}

    def timed():
        outputs = step()
        now = time.perf_counter()
        for out in outputs:
            if out.finished:
                done[out.request_id] = now - start
        return outputs

    llm.llm_engine.step = timed
    llm.collective_rpc("graph_stats")
    arm = os.environ["ARM"]

    def batch(name, index, phase):
        nonlocal start
        samples = data[name][index]
        prompts = [{"prompt_token_ids": ids} for _, ids in samples]
        done.clear()
        wall = time.time_ns()
        start = time.perf_counter()
        results = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - start
        finish = time.time_ns()
        stats = llm.collective_rpc("graph_stats")
        rows = [
            {
                "id": k,
                "ids": list(r.outputs[0].token_ids),
                "finish": r.outputs[0].finish_reason,
                "seconds": done[r.request_id],
            }
            for (k, _), r in zip(samples, results, strict=True)
        ]
        print(
            "ROW",
            tag,
            phase,
            name,
            index,
            elapsed,
            stats,
            [len(r["ids"]) for r in rows],
            flush=True,
        )
        assert stats[0] == stats[1] and min(stats[0][:2]) > 0
        assert stats[0][2] == int(name == "qasper" and arm in "BDE")
        if name == "qasper":
            assert sorted(r["ids"][0] for r in rows) == list(range(32, 36))
        with open(tag + ".jsonl", "a") as f:
            print(
                json.dumps(
                    {
                        "phase": phase,
                        "dataset": name,
                        "batch": index,
                        "elapsed": elapsed,
                        "wall": wall,
                        "finish": finish,
                        "graphs": stats,
                        "requests": rows,
                    }
                ),
                file=f,
            )

    start = 0
    tag = arm + reps[0]
    batch("qasper", 0, "warm")
    if os.getenv("CHECK"):
        return
    for rep in reps:
        tag = arm + rep
        tasks = [
            (name, i) for name, batches in data.items() for i in range(1, len(batches))
        ]
        for name, i in tasks if rep == "1" else reversed(tasks):
            batch(name, i, "measure")
        with open(tag + ".prof.log", "w") as f:
            proc = subprocess.Popen(
                [
                    "msprof",
                    "--sys-devices=0,1",
                    "--sys-period=65" if arm == "A" else "--sys-period=35",
                    "--sys-hardware-mem=on",
                    "--sys-hardware-mem-freq=100",
                    "--output=" + str(Path("hbm_" + tag).resolve()),
                ],
                stdout=f,
                stderr=f,
            )
            time.sleep(7)
            for name in data:
                batch(name, 0, "profile")
            assert proc.wait() == 0
