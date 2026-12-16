# Resume the isolated build after the ACLNN generation target has completed.
set -euo pipefail
cd "${FG:-/tmp/fjj-fg-1216}"
source env.sh
cd asc
shopt -s nullglob
pkg=(csrc/build/cann-ops-transformer*.run)
test "${#pkg[@]}" -eq 1
chmod u+x "${pkg[0]}"
"${pkg[0]}" --install-path="$PWD/vllm_ascend/_cann_ops_custom"
test -d vllm_ascend/_cann_ops_custom/vendors/custom_transformer
# The native package was just installed. Skip its duplicate build command.
python3 - <<'PY'
from pathlib import Path
import sys
p=Path("setup.py").resolve()
s=p.read_text()
call='self.run_command("build_aclnn")'
assert s.count(call)==1
sys.argv=[str(p),"build_ext","--inplace"]
exec(compile(s.replace(call,"pass"),str(p),"exec"),dict(__name__="__main__",__file__=str(p)))
PY
cp -a vllm_ascend/*.so "$FG/compat/vllm_ascend/"
cp -a vllm_ascend/_cann_ops_custom/. "$FG/compat/vllm_ascend/_cann_ops_custom/"
cd "$FG"
export PYTHONPATH="$FG/compat:$PYTHONPATH"
python3 -c 'import torch,torch_npu;import vllm_ascend.vllm_ascend_C as ext;print(ext.__file__)'
sha256sum compat/vllm_ascend/*.so
date -u
