# Run after the independent native baseline. All arms share the same graphs.
set -eu
source env.sh
export VLLM_USE_V2_MODEL_RUNNER=0 HUST_FG_BENCH=1
export BATCH="${BATCH:-4}"
mode="$2"
export ORDER="${ORDER:-A,P,G,G,P,A}"
export HUST_FG_ADMISSION="${HUST_FG_ADMISSION:-1}"
case "$ORDER" in *D*|*F*) export HUST_FG_PLANES=1 ;; *) export HUST_FG_PLANES=0 ;; esac
CYCLE=$(python3 - "$mode" "$ORDER" <<'PY'
import json,os,sys
mode=sys.argv[1]
order=sys.argv[2].split(',')
mn=int(os.environ.get('HUST_FG_MIN_PREFIX','32768'))
mx=int(os.environ.get('HUST_FG_MAX_PRIVATE','4'))
assert all(a in ('A','P','FP','F','G','FG','D','DG','DP') for a in order)
assert all(('D' in a or 'F' in a)==(os.environ['HUST_FG_PLANES']=='1') for a in order)
entries=[[a,mode,mn,mx] for a in order]
for a in filter(None,os.getenv("PROFILE_ORDER","").split(",")):
    assert a in order
    entries.append([a,"profile",mn,mx])
print(json.dumps(entries))
PY
)
export CYCLE
bash run.sh FG "$1" cycle
