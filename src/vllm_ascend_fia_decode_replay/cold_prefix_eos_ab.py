"""Paired, cache-disabled QASPER generation with natural EOS on 910B2."""

import argparse
import hashlib
import json
import tarfile
from collections import defaultdict
from copy import copy
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from .plugin import policy_for
from .qasper_shared_kv_cache_ab import SINGLETON_CAPACITIES, make_policies

GROUPS = ("2K-4K", "4K-8K", "8K+", "all", "near-8K")
ARCHIVE_HASH = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"


def read_cases(path, max_tokens):
    strata = defaultdict(list)
    boundary = []
    limit = max(SINGLETON_CAPACITIES)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        first = row["questions"][0]
        prompt = row["prefix"] + first["suffix"]
        size = len(prompt)
        group = (
            "2K-4K"
            if 2048 <= size <= 4096 - 32
            else "4K-8K"
            if 4096 < size <= 8192 - 32
            else "8K+"
            if 8192 < size <= 16000
            else None
        )
        if group:
            strata[group].append((group, row["id"], first["id"], prompt))
        for question in row["questions"]:
            size = len(row["prefix"]) + len(question["suffix"])
            if limit - (max_tokens - 2) <= size < limit:
                boundary.append(
                    (
                        "near-8K",
                        row["id"],
                        question["id"],
                        row["prefix"] + question["suffix"],
                    )
                )
    cases = []
    for group, count in zip(GROUPS[:3], (6, 6, 4), strict=True):
        pool = strata[group]
        cases.extend(pool[(2 * i + 1) * len(pool) // (2 * count)] for i in range(count))
    baseline_ids = {case[2] for case in cases}
    boundary = sorted(
        (case for case in boundary if case[2] not in baseline_ids),
        key=lambda c: -len(c[3]),
    )
    return cases + boundary[:16]


def score_fn(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
        raise ValueError("QASPER v0.3 test archive SHA-256 mismatch")
    with tarfile.open(archive, "r:gz") as source:
        gold_data = json.load(source.extractfile("qasper-test-v0.3.json"))
        evaluator_source = source.extractfile("qasper_evaluator.py").read()
    evaluator = {"__name__": "qasper_publisher_evaluator"}
    exec(compile(evaluator_source, "qasper_evaluator.py", "exec"), evaluator)
    gold = evaluator["get_answers_and_evidence"](gold_data, False)

    def score(rows):
        predictions = {
            row["id"]: {"answer": row["text"], "evidence": []} for row in rows
        }
        if len(predictions) != len(rows):
            raise ValueError("Repeated questions within one scoring run")
        return evaluator["evaluate"](
            {id_: gold[id_] for id_ in predictions}, predictions
        )["Answer F1"]

    return score


def percentile(values, p):
    return (
        quantiles(values, n=100, method="inclusive")[p - 1]
        if len(values) > 1
        else (values[0] if values else None)
    )


def summarize(rows, score):
    report = {}
    for group in GROUPS:
        selected = [
            row
            for row in rows
            if row["group"] == group or (group == "all" and row["group"] != "near-8K")
        ]
        if not selected:
            continue
        report[group] = {}
        for arm in ("native", "singleton"):
            values = [row for row in selected if row["arm"] == arm]
            first = [row for row in values if row["repeat"] == 0]
            output_lengths = [row["output_length"] for row in values]
            seconds = sum(row["e2e_ms"] for row in values) / 1000
            gaps = [gap for row in values for gap in row["itl_ms"]]
            repeat_scores = [
                score([row for row in values if row["repeat"] == repeat])
                for repeat in sorted({row["repeat"] for row in values})
            ]
            report[group][arm] = {
                "unique_requests": len(first),
                "request_runs": len(values),
                "output_tokens_mean": mean(output_lengths),
                "output_tokens_median": median(output_lengths),
                "output_tokens_range": [min(output_lengths), max(output_lengths)],
                "truncated": sum(row["finish_reason"] == "length" for row in values),
                "truncation_rate": mean(
                    row["finish_reason"] == "length" for row in values
                ),
                "ttft_mean_ms": mean(row["ttft_ms"] for row in values),
                "ttft_p95_ms": percentile([row["ttft_ms"] for row in values], 95),
                "decode_mean_ms": mean(sum(row["itl_ms"]) for row in values),
                "itl_mean_ms": mean(gaps) if gaps else None,
                "itl_p95_ms": percentile(gaps, 95),
                "e2e_requests_s": len(values) / seconds,
                "e2e_output_tokens_s": sum(output_lengths) / seconds,
                "e2e_p95_ms": percentile([row["e2e_ms"] for row in values], 95),
                "answer_f1": mean(repeat_scores),
                "answer_f1_by_repeat": repeat_scores,
                "crossed_8k_unique": len(
                    {row["id"] for row in values if row["first_cross_kv"] is not None}
                ),
                "crossed_8k_runs": sum(
                    row["first_cross_kv"] is not None for row in values
                ),
                "fallback_8k_unique": len(
                    {
                        row["id"]
                        for row in values
                        if row["first_fallback_kv"] is not None
                    }
                ),
                "fallback_8k_runs": sum(
                    row["first_fallback_kv"] is not None for row in values
                ),
            }
        pairs = {
            (row["id"], row["repeat"]): row
            for row in selected
            if row["arm"] == "native"
        }
        report[group]["token_mismatch_pairs"] = sum(
            row["token_ids"] != pairs[row["id"], row["repeat"]]["token_ids"]
            for row in selected
            if row["arm"] == "singleton"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--managed",
        action="store_true",
        help="Use the worker policy activated by Extension Manager",
    )
    args = parser.parse_args()
    score = score_fn(args.archive)
    cases = read_cases(args.prompts, args.max_tokens)
    print(
        json.dumps(
            {
                "cases": [
                    (group, paper, id_, len(prompt))
                    for group, paper, id_, prompt in cases
                ]
            }
        ),
        flush=True,
    )

    from transformers import GenerationConfig
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    llm = LLM(
        model="/models/Qwen3-0.6B",
        dtype="bfloat16",
        skip_tokenizer_init=False,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": list(range(1, 17)),
        },
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_model_len=32768,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        disable_log_stats=True,
        kv_cache_memory_bytes=6 * 1024**3,
    )
    generation_eos = GenerationConfig.from_pretrained(
        "/models/Qwen3-0.6B", local_files_only=True
    ).eos_token_id
    eos_ids = set(
        generation_eos if isinstance(generation_eos, list) else [generation_eos]
    )
    eos_ids.add(llm.get_tokenizer().eos_token_id)
    engine = llm.llm_engine
    runner = (
        engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    )
    if args.managed:
        registered = policy_for(runner)
        if registered is None:
            raise RuntimeError("The installed MOD did not attach to the worker")
        control, counters = registered
    else:
        if policy_for(runner) is not None:
            raise RuntimeError("Use --managed with an activated MOD")
        control, counters = make_policies(runner, ("singleton",))["singleton"]
    warm = SamplingParams(
        temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=args.max_tokens,
        min_tokens=0,
        ignore_eos=False,
        detokenize=True,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    control.activate(True)
    for capacity in SINGLETON_CAPACITIES:
        before = counters["captures"]
        prompt = [1800 + i % 109 for i in range(capacity - 3)]
        llm.generate([{"prompt_token_ids": prompt}], warm, use_tqdm=False)
        if counters["captures"] != before + 1:
            raise RuntimeError(f"Expected one warmed singleton graph for {capacity}")
    control.allow_capture(False)
    control.activate(False)

    original_step = engine.step
    original_add_request = engine.add_request
    active = None

    def add_streamed_request(request_id, prompt, params, *a, **kw):
        # The offline frontend normally replaces the requested output kind.
        # Keep one visible engine output per token for TTFT and ITL timing.
        if active is not None:
            params = copy(params)
            params.output_kind = RequestOutputKind.CUMULATIVE
        return original_add_request(request_id, prompt, params, *a, **kw)

    def timed_step(*a, **kw):
        replays = counters["singleton_replays"]
        fallbacks = counters["singleton_capacity_fallbacks"]
        outputs = original_step(*a, **kw)
        if active is not None:
            if counters["singleton_replays"] > replays:
                active["replays"] += 1
            if (
                counters["singleton_capacity_fallbacks"] > fallbacks
                and active["replays"]
            ):
                if active["fallback"] is None:
                    active["fallback"] = counters["last_capacity_length"]
            for output in outputs:
                if not output.outputs:
                    continue
                count = len(output.outputs[0].token_ids)
                if count > len(active["times"]):
                    if count != len(active["times"]) + 1:
                        raise RuntimeError(
                            "Expected exactly one token per visible singleton engine step"
                        )
                    active["times"].append(perf_counter())
        return outputs

    engine.step = timed_step
    engine.add_request = add_streamed_request
    rows = []
    with args.output.with_suffix(".jsonl").open("w", encoding="utf-8") as destination:
        for repeat in range(args.repeats):
            for index, (group, paper, id_, prompt) in enumerate(cases):
                order = (
                    ("native", "singleton")
                    if (repeat + index) % 2 == 0
                    else ("singleton", "native")
                )
                for arm in order:
                    control.activate(arm == "singleton")
                    active = {"times": [], "fallback": None, "replays": 0}
                    start = perf_counter()
                    (request,) = llm.generate(
                        [{"prompt_token_ids": prompt}], params, use_tqdm=False
                    )
                    elapsed = perf_counter() - start
                    (output,) = request.outputs
                    tokens = list(output.token_ids)
                    times = active["times"]
                    if (
                        request.num_cached_tokens
                        or not tokens
                        or len(tokens) != len(times)
                    ):
                        raise RuntimeError(
                            "Expected a nonempty, fully observed, uncached singleton request"
                        )
                    if len(tokens) > args.max_tokens or output.finish_reason not in (
                        "stop",
                        "length",
                    ):
                        raise RuntimeError(f"Unexpected finish state for {id_}")
                    end_kv = len(prompt) + len(tokens) - 1
                    limit = max(SINGLETON_CAPACITIES)
                    row = {
                        "group": group,
                        "paper": paper,
                        "id": id_,
                        "prompt_tokens": len(prompt),
                        "arm": arm,
                        "repeat": repeat,
                        "finish_reason": output.finish_reason,
                        "stop_reason": output.stop_reason,
                        "text": output.text,
                        "token_ids": tokens,
                        "output_length": len(tokens) - int(tokens[-1] in eos_ids),
                        "num_cached_tokens": request.num_cached_tokens,
                        "generated_ids": len(tokens),
                        "e2e_ms": elapsed * 1000,
                        "ttft_ms": (times[0] - start) * 1000,
                        "itl_ms": [
                            (b - a) * 1000
                            for a, b in zip(times[:-1], times[1:], strict=True)
                        ],
                        "singleton_replays": active["replays"],
                        "first_cross_kv": limit + 1
                        if len(prompt) <= limit < end_kv
                        else None,
                        "first_fallback_kv": active["fallback"],
                    }
                    if (
                        row["first_fallback_kv"] is not None
                        and row["first_fallback_kv"] != row["first_cross_kv"]
                    ):
                        raise RuntimeError(f"Inconsistent 8K fallback for {id_}: {row}")
                    if (
                        active["replays"]
                        and row["first_cross_kv"] != row["first_fallback_kv"]
                    ):
                        raise RuntimeError(
                            f"An 8K crossing after graph replay was not traced for {id_}"
                        )
                    rows.append(row)
                    destination.write(json.dumps(row) + "\n")
                    destination.flush()
                    active = None
            print(f"Completed repeat {repeat + 1}/{args.repeats}", flush=True)
    control.activate(False)
    report = {
        "managed": args.managed,
        "prefix_cache": False,
        "max_tokens": args.max_tokens,
        "summary": summarize(rows, score),
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
