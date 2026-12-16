"""Summarize paired repetitions without publishing generated text."""

import itertools
import json
import math
import sqlite3
import statistics
from pathlib import Path


def mb(tag, row):
    paths = sorted(Path("hbm_" + tag).glob("PROF*/device_*/sqlite/hbm.db"))
    assert len(paths) == 2, paths
    begin, end = row["wall"], row["finish"]
    result = [0.0, 0.0]
    for path in paths:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            for i, kind in enumerate(("read", "write")):
                samples = db.execute(
                    "select timestamp,sum(bandwidth) from HBMbwData where event_type=? group by timestamp order by timestamp",
                    (kind,),
                ).fetchall()
                assert samples[0][0] <= begin < end <= samples[-1][0], (
                    path,
                    begin,
                    end,
                )
                for (prev, _), (t, rate) in itertools.pairwise(samples):
                    result[i] += rate * max(0, min(end, t) - max(prev, begin)) / 1e9
    return result + [sum(result)]


def metrics(rows):
    reqs = [r for x in rows for r in x["requests"]]
    lat = sorted(r["seconds"] for r in reqs)
    tokens = sum(len(r["ids"]) for r in reqs)
    elapsed = sum(x["elapsed"] for x in rows)
    return {
        "requests": len(reqs),
        "tokens": tokens,
        "seconds": elapsed,
        "tps": tokens / elapsed,
        "rps": len(reqs) / elapsed,
        "p95": lat[math.ceil(0.95 * len(lat)) - 1],
        "capped": sum(r["finish"] == "length" for r in reqs),
        "hits": sum(x["graphs"][0][2] for x in rows),
        "fia_steps": sum(x["graphs"][0][3] for x in rows),
        "target": sum(x["graphs"][0][0] for x in rows),
        "draft": sum(x["graphs"][0][1] for x in rows),
    }


def diff(a, b):
    assert len(a) == len(b)
    mismatches = []
    for left, right in zip(a, b, strict=True):
        assert left["batch"] == right["batch"]
        for x, y in zip(left["requests"], right["requests"], strict=True):
            assert x["id"] == y["id"]
            if x["ids"] != y["ids"] or x["finish"] != y["finish"]:
                pos = next(
                    (i for i, (u, v) in enumerate(zip(x["ids"], y["ids"])) if u != v),
                    min(len(x["ids"]), len(y["ids"])),
                )
                mismatches.append([x["id"], pos])
    return mismatches


def main():
    report = {}
    for name, count in [("qasper", 5), ("share", 3)]:
        group = report[name] = {}
        baseline = []
        probes = []
        for arm in "ABCDE":
            allrows = []
            prof = []
            traffic = []
            rounds = []
            for rep in "12":
                tag = arm + rep
                rows = [
                    json.loads(line)
                    for line in Path(tag + ".jsonl").read_text().splitlines()
                ]
                rows = [
                    x for x in rows if x["dataset"] == name and x["phase"] != "warm"
                ]
                measured = [x for x in rows if x["phase"] == "measure"]
                assert sorted(x["batch"] for x in measured) == list(range(1, count + 1))
                (probe,) = [x for x in rows if x["phase"] == "profile"]
                for r in rows:
                    a, b = r["graphs"]
                    assert (
                        a == b
                        and min(a[:2]) > 0
                        and a[2] == int(name == "qasper" and arm in "BDE")
                    )
                allrows.extend(measured)
                prof.append(probe)
                traffic.append(mb(tag, probe))
                rounds.append(dict(**metrics(measured), profile_mb=traffic[-1]))
            if arm == "A":
                baseline = allrows
                probes = prof
            group[arm] = dict(
                **metrics(allrows),
                rounds=rounds,
                mismatch=diff(baseline, allrows),
                profile_mismatch=diff(probes, prof),
                profile_tokens=metrics(prof)["tokens"],
                profile_mb=list(map(statistics.mean, zip(*traffic))),
            )
            print(name, arm, {k: v for k, v in group[arm].items() if k != "rounds"})
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
