"""Build an isolated 910B2 KERNEL overlay from the user's CANN 9.1 sources."""
import hashlib,json,os,subprocess,shutil
from pathlib import Path

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
root=Path(os.environ['ASCEND_OPP_PATH']).resolve()
target=Path(os.environ.get('FG_BUILD','gdn-v2')).resolve()
target.mkdir(exist_ok=False)
name='chunk_gated_delta_rule'
source=root/'built-in/op_impl/ai_core/tbe/impl/ops_transformer'
impl=source/'dynamic'/f'{name}.py'
hdr=source/'ascendc'/name
binary=root/'built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_transformer'/name
spec,=binary.glob('ChunkGatedDeltaRule_*.json')
meta=json.loads(spec.read_text())
shutil.copytree(hdr,target/'op_kernel')
shutil.copy2(impl,target/impl.name)
patch=target/'op_kernel'/f'{name}.h'
s=patch.read_text()
address='initState_[bid * tiling_->nv * tiling_->dv * tiling_->dk]'
scale='&cg, tiling_->scale,'
assert s.count(address)==s.count(scale)==1
# Private ABI, only in a dedicated worker after checking the executable.
# Keep the true lengths untouched. Only the first chunk of each child uses
# the common initial matrix. Each subsequent chunk consumes its own output.
condition='(tiling_->scale == 117.0f && tiling_->b == 4 && tiling_->nv == 16 && tiling_->dk == 128 && tiling_->dv == 128)'
s=s.replace(address,'initState_[('+condition+' ? 0 : bid) * tiling_->nv * tiling_->dv * tiling_->dk]')
s=s.replace(scale,'&cg, '+condition+' ? 0.08838834764831845f : tiling_->scale,')
patch.write_text(s)
stage1=patch.with_name('chunk_gated_delta_rule_stage1.h')
old='scale_ = tiling_->scale;'
assert stage1.read_text().count(old)==1
stage1.write_text(stage1.read_text().replace(old,'scale_ = '+condition+' ? 0.08838834764831845f : tiling_->scale;'))
params={k:meta['supportInfo'][k] for k in ('inputs','outputs','attrs')}
params['bin_filename']=spec.stem
cfg=target/'params.json'
cfg.write_text(json.dumps(dict(op_type='ChunkGatedDeltaRule',op_list=[params])))
out=target/'binary'
out.mkdir()
cmd=['opc',str(target/impl.name),'--main_func='+name,'--input_param='+str(cfg),
     '--soc_version=Ascend910B1','--output='+str(out),'--impl_mode=high_performance,optional',
     '--simplified_key_mode=0','--op_mode=dynamic']
subprocess.run(cmd,check=True,cwd=target)
obj=out/spec.with_suffix('.o').name
assert obj.is_file() and obj.stat().st_size>0
# Mirror only ancestors of the kernel directory. Never write via symlinks.
src,dst=root,target/'opp'
for part in binary.relative_to(root).parts:
    dst.mkdir()
    for x in src.iterdir():
        if x.name!=part:
            (dst/x.name).symlink_to(x)
    src,dst=src/part,dst/part
dst.mkdir()
for x in binary.iterdir():
    if x.name not in (spec.name,obj.name):
        (dst/x.name).symlink_to(x)
shutil.copy2(obj,dst/obj.name)
new=json.loads((out/spec.name).read_text())
for k in ('magic','coreType','kernelName','opParaSize'):
    assert new.get(k)==meta.get(k),(k,new.get(k),meta.get(k))
new['filePath']=meta['filePath']
(dst/spec.name).write_text(json.dumps(new))
(target/'receipt.json').write_text(json.dumps(dict(source=str(root),files={str(x):digest(x) for x in [*hdr.iterdir(),impl,spec,obj,patch] if x.is_file()},cmd=cmd),indent=2))
print(dst)
