"""Specialize only the A2 BF16 + FP32 state FLA wheel in a private directory."""
import hashlib,json,os,shutil,subprocess
from pathlib import Path
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
fg=Path(os.environ['FG'])
base=fg/'extra/fla_npu'
target=Path(os.environ.get("FG_FLA_BUILD",fg/'parent-fla')).resolve()
name='chunk_gated_delta_rule_fwd'
target.mkdir(exist_ok=False)
copy=target/'fla_npu'
shutil.copytree(base,copy)
tbe=copy/'opp/vendors/fla_npu_transformer/op_impl/ai_core/tbe'
spec,=(tbe/'kernel/ascend910b'/name).glob('ChunkGatedDeltaRuleFwd_bd8b*.json')
meta=json.loads(spec.read_text())
info=meta['supportInfo']
assert [info['inputs'][i]['dtype'] for i in (0,7)]==['bfloat16','float32']
src=tbe/'fla_npu_transformer_impl'
hdr=target/'op_kernel'
shutil.copytree(src/'ascendc'/name,hdr)
arch=hdr/'internal/arch22'
impl=target/(name+'.py')
s=(src/'dynamic'/impl.name).read_text()
old='/release/build-a2/fla/ops/ascendc/gdn/chunk_gdn_fwd/'+name+'/op_host/../op_kernel'
s=s.replace(old,str(hdr))
s=s.replace("custom_compile_options = {'__ALLSOC__': [","custom_compile_options = {'__ALLSOC__': ['-I"+str(copy/'offline/third_party/catlass/include')+"', ")
s=s.replace("-I"+str(copy/"offline"),"-I"+str(src/"ascendc/common")+"', '-I"+str(copy/"offline"))
s=s.replace("-I"+str(copy/"offline"),"-I"+str(src/"ascendc/solve_tri")+"', '-I"+str(copy/"offline"))
impl.write_text(s)
patched={}
def edit(file,old,new):
    p,=arch.rglob(file)
    s=p.read_text()
    assert s.count(old)==1,(file,old,s.count(old))
    p.write_text(s.replace(old,new))
    patched[str(p.relative_to(target))]=digest(p)
kernel='gdn_fwd_h_kernel.hpp'
edit(kernel,'public:', 'public:\n    bool fgParent = false;')
# Rebase just the initial H input. Never change the per-child H workspace
# or the final-state address. The second site reads FP32 for the epilogue.
edit(kernel,'(batchIdx * vNumHead + vHeadIdx) * stateBlockSize + vBlockOffset;',
    '((fgParent ? 0 : batchIdx) * vNumHead + vHeadIdx) * stateBlockSize + vBlockOffset;')
edit(kernel,'gmInitialState[vec2Offsets.initialStateOffset]',
    'gmInitialState[fgParent ? (vec2Offsets.initialStateOffset % (16u*128u*128u)) : vec2Offsets.initialStateOffset]')
ho='chunk_recompute_wu_fwd_ho.cpp'
edit(ho,'kernel.Init(k, w, u, g, gk, initialState,', '''kernel.fgParent = reinterpret_cast<const __gm__ GdnMegaArch22FwdOTilingData *>(
        tiling + AlignTilingSize(sizeof(GdnMegaArch22FwdHTilingData)))->scale == 117.0f;
    kernel.Init(k, w, u, g, gk, initialState,''')
edit(ho,'dst.scale = src->scale;', 'dst.scale = src->scale == 117.0f ? 0.08838834764831845f : src->scale;')
params={k:info[k] for k in ('inputs','outputs','attrs')}
params['bin_filename']=spec.stem
cfg=target/'params.json'
cfg.write_text(json.dumps(dict(op_type='ChunkGatedDeltaRuleFwd',op_list=[params])))
out=target/'binary'
out.mkdir()
cmd=['opc',str(impl),'--main_func='+name,'--input_param='+str(cfg),
     '--soc_version=Ascend910B1','--output='+str(out),'--impl_mode=high_performance,optional',
     '--simplified_key_mode=0','--op_mode=dynamic']
subprocess.run(cmd,check=True,cwd=target)
obj=out/spec.with_suffix('.o').name
new=json.loads((out/spec.name).read_text())
for k in ('magic','coreType','kernelName','opParaSize'):
    assert new.get(k)==meta.get(k),(k,new.get(k),meta.get(k))
if 'filePath' in meta: new['filePath']=meta['filePath']
orig=digest(spec.with_suffix('.o'))
shutil.copy2(obj,spec.with_suffix('.o'))
spec.write_text(json.dumps(new))
(target/'receipt.json').write_text(json.dumps(dict(original=orig,object=digest(obj),patch=patched,cmd=cmd),indent=2))
print(spec,flush=True)
