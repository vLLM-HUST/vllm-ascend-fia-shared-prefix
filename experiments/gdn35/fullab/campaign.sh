#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p "$PWD/home"
function run_arm {
    name=$1; shift
    if [ ! -f "$name/done" ]; then
        echo "BEGIN $name $(date -Ins)"
        bash start.sh "$name" "$@"
    fi
    python3 audit.py "$name"
    echo "END $name $(date -Ins)"
}
python3 audit.py Asmoke Bsmoke
ASCEND_PROCESS_LOG_PATH="$PWD/home" HOME="$PWD/home" PYTHONUSERBASE="$HOME/.local" python3 -u device_test.py >device.log 2>&1
test "$(grep -c PASS device.log)" -eq 48
for arm in A T L Q D R B; do
    run_arm "${arm}micro" micro
done
for arm in A1 B1 B2 A2; do
    run_arm "$arm" "${arm:1}" qasper gsm8k field
done
for arm in A1 B1 B2 A2; do
    run_arm "${arm}share" "${arm:1}" share
done
touch completed
