#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 PROMPTS.jsonl QASPER-v0.3.tgz NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
prompts=$(realpath "$1")
archive=$(realpath "$2")
mkdir "$3"
output=$(realpath "$3")
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
id=org.vllm-hust.ascend-fia-decode-replay
mod=vllm_ascend_fia_decode_replay
export VLLM_HUST_EXT_CONFIG="$output/manager.json"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_PLUGINS=ascend
unset VLLM_HUST_FIA_DECODE_REPLAY_ENABLE VLLM_HUST_FIA_DECODE_REPLAY_KILL_SWITCH

manager() {
    python3 -c 'from vllm_hust_ext.cli import main; raise SystemExit(main())' "$@"
}
say() { printf '%s\n' "$1" > "$output/stage"; }

say operator
python3 -m "$mod.verify_shared_kv_replay" > "$output/operator.jsonl" 2> "$output/operator.log"

say discover
manager extension validate "$id" > "$output/manifest.json"
manager extension enable "$id" > "$output/enable.json"
manager extension check "$id" > "$output/check.json"
manager run --dry-run -- python3 -m "$mod.cold_prefix_eos_ab" > "$output/launch.json"

say cold
manager run -- python3 -m "$mod.cold_prefix_eos_ab" "$prompts" "$archive"     "$output/cold.json" --managed --max-tokens 128 --repeats 1 > "$output/cold.log" 2>&1

say shared
manager run -- python3 -m "$mod.qasper_shared_kv_cache_ab" "$prompts" "$prompts" "$prompts"     "$output/shared.jsonl" --managed --single-tail --full --winner singleton > "$output/shared.log" 2>&1
python3 - "$output" <<'PY'
from pathlib import Path
import json
import sys

root = Path(sys.argv[1])
groups = {"wide": [], "singleton": []}
for line in (root / "shared.jsonl").read_text().splitlines():
    groups[json.loads(line)["arm"]].append(line)
for arm, lines in groups.items():
    (root / f"shared-{arm}.jsonl").write_text("\n".join(lines) + "\n")
PY
python3 -m "$mod.score_qasper_replay" "$archive" /models/Qwen3-0.6B     "$output/shared-wide.jsonl" "$output/shared-singleton.jsonl" > "$output/shared-quality.json" 2> "$output/quality.log"

say rollback
VLLM_HUST_FIA_DECODE_REPLAY_KILL_SWITCH=1 manager run -- python3 "$here/npu_disabled.py" > "$output/killed.log" 2>&1
manager extension disable "$id" > "$output/disable.json"
VLLM_PLUGINS=ascend,ascend_fia_decode_replay manager run -- python3 "$here/npu_disabled.py" > "$output/disabled.log" 2>&1

say attest
python3 "$here/summarize_npu.py" "$output"
say complete
