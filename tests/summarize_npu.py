"""Require observed real worker paths and preserve evidence for the published MOD."""

import argparse
import json
from pathlib import Path


def events(root, name):
    prefix = "FIA_MOD "
    return [
        json.loads(line.removeprefix(prefix))
        for line in (root / f"{name}.log").read_text().splitlines()
        if line.startswith(prefix)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory

    def load(name):
        return json.loads((root / name).read_text())

    def output_from(name):
        for line in (root / f"{name}.log").read_text().splitlines():
            if line.startswith('{"disabled_worker":'):
                return json.loads(line)["output"]
        raise ValueError(f"Missing rollback evidence in {name}.log")

    operator = [
        json.loads(line)
        for line in (root / "operator.jsonl").read_text().splitlines()
        if line.startswith("{")
    ]
    assert len(operator) == 6
    cold = load("cold.json")
    shared = load("shared.summary.json")
    quality = load("shared-quality.json")
    assert cold["managed"] and shared["managed"]
    assert all(row["num_cached_tokens"] == 0 for row in cold["rows"])
    assert cold["summary"]["all"]["singleton"]["request_runs"] == 16
    boundary = [
        row
        for row in cold["rows"]
        if row["arm"] == "singleton" and row["group"] == "near-8K"
    ]
    assert len(boundary) == 13 and all(
        row["first_cross_kv"] == row["first_fallback_kv"] == 8193 for row in boundary
    )
    assert (
        shared["papers"] == 416 and shared["summary"]["singleton"]["requests"] == 1451
    )
    assert shared["summary"]["singleton"]["singleton_replays"] > 0
    timed_shared = 0
    for line in (root / "shared.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == "singleton":
            stats = row["candidate"]
            timed_shared += stats["model_replays"] - stats["singleton_replays"]
    assert timed_shared > 0
    lifecycle = {
        arm: events(root, arm) for arm in ("cold", "shared", "killed", "disabled")
    }
    for arm, routes in (
        ("cold", {"singleton"}),
        ("shared", {"singleton", "shared_prefix"}),
    ):
        log = lifecycle[arm]
        assert {"installed", "worker_attached", "runtime_effective"} <= {
            row["event"] for row in log
        }
        assert {
            row["route"] for row in log if row["event"] == "runtime_effective"
        } == routes
    assert not lifecycle["killed"] and not lifecycle["disabled"]
    assert output_from("killed") == output_from("disabled")

    result = {
        "classification": "real 910B2 offline engine, wheel installed and launched by Extension Manager",
        "cold_summary": cold["summary"],
        "cold_singleton_replays": sum(row["singleton_replays"] for row in cold["rows"]),
        "shared": shared,
        "timed_shared_prefix_replays": timed_shared,
        "shared_quality": quality,
        "boundary_fallback_at_8193": len(boundary),
        "operator_checks": operator,
        "rollback_outputs_equal": True,
        "launch": load("launch.json"),
        "lifecycle": lifecycle,
    }
    (root / "mod-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "pass",
                "boundary_fallbacks": len(boundary),
                "papers": shared["papers"],
            }
        )
    )


if __name__ == "__main__":
    main()
