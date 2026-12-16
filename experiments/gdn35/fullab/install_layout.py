from pathlib import Path

path = Path('vllm_ascend/ops/gdn.py')
source = Path('original_gdn.py').read_text()
split = 'query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)'
assert split in source
source = source.replace(split,'''if spec_sequence_masks is not None:
            query_spec, key_spec, value_spec = __import__("layout").run(mixed_qkv_spec)''')
for line in ('query_spec = l2norm_fwd(query_spec)', 'key_spec = l2norm_fwd(key_spec)'):
    assert source.count(line)==1
    source=source.replace(line,'')
path.write_text(source)
