#!/usr/bin/env bash
# Isolated benchmark. Never place a writable symlink to a host source under the output directory.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
: "${QASPER_ARCHIVE:?Set QASPER_ARCHIVE to qasper-test-and-evaluator-v0.3.tgz}"
out=${1:?Give a new working directory}
mkdir -- "$out"
cp "$base"/*.py "$base/setup.sh" "$base/../delta/compact.py" "$base/../delta/fusion/"{install_layout,layout}.py "$out/"
tar xzf "$QASPER_ARCHIVE" -C "$out" qasper-test-v0.3.json
cd "$out"
for arm in A C D B E; do
    ARM="$arm" bash setup.sh 1 2 > "$arm.log" 2>&1 || { tail -50 "$arm.log"; exit 1; }
done
python3 report.py
