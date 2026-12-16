"""Rebind only the target graph's attention tasks. Never reuse a past step's mask."""
import os
import torch
import torch_npu
from .evidence import note,counts
from .fia import qualify,planes
from .prepare import Fixed

class Dispatch:
    def __init__(self):
        self.buffers={}
        self.sizes={}
        self.cohort=()
        self.admitted={}
        self.hit=0
        self.checked={}
        self.min_prefix=int(os.environ.get('HUST_FG_MIN_PREFIX','32768'))
        self.max_private=int(os.environ.get('HUST_FG_MAX_PRIVATE','4'))

    def capture(self,graph,args,provider):
        from vllm_ascend.attention.attention_v1 import FIAParamProvider
        if (not isinstance(provider,FIAParamProvider) or provider.is_draft_model
            or provider.is_non_pa or provider.sliding_window or args['input_layout']!='TND'
            or args['block_table'] is None or args['block_size']!=128
            or tuple(args['query'].shape[1:])!=(8,256) or args['num_key_value_heads']!=1
            or args['key'].dtype!=torch.bfloat16):
            return args
        k,v=args['key'],args['value']
        view=planes(k,v)
        if view is None:
            note("unknown_layout",shape=list(k.shape),stride=list(k.stride()),delta=v.data_ptr()-k.data_ptr())
            return args
        if view[2]==1:
            return args
        if not hasattr(graph,'fg_views'):
            graph.fg_views={}
            graph.fg_remap={}
            graph.fg_capture={}
        graph.fg_views[provider]=view
        table=args['block_table']
        ident=(table.data_ptr(),tuple(table.shape))
        if ident not in graph.fg_capture:
            graph.fg_capture[ident]=table*2
        note('interleaved_capture',shape=list(k.shape),stride=list(k.stride()))
        return dict(args,key=view[0],value=view[1],block_table=graph.fg_capture[ident])

    def replay(self,graph,r,tasks,share):
        views=getattr(graph,'fg_views',{})
        if share:
            result=self.resolve(r,tasks,views)
            if result is not tasks:
                return result
        if not views:
            return tasks
        # Even a singleton fallback uses the same dense alias ABI as capture.
        # Only the page address changes. Keep the native TND causal operation.
        prepared={}
        updated=[]
        for x in tasks:
            if x.provider not in views:
                updated.append(x)
                continue
            table=x.kwargs['block_table']
            ident=(table.data_ptr(),tuple(table.shape))
            if ident not in prepared:
                if ident in graph.fg_capture:
                    mapped=graph.fg_capture[ident]
                else:
                    if ident not in graph.fg_remap:
                        graph.fg_remap[ident]=torch.empty_like(table)
                    mapped=graph.fg_remap[ident]
                    torch.mul(table,2,out=mapped)
                prepared[ident]=mapped
            updated.append(x.bind(dict(block_table=prepared[ident])))
        counts["dense_tnd"]+=1
        return tuple(updated)

    def update(self,o):
        ids=set(o.num_scheduled_tokens)
        retired=set(getattr(o,'finished_req_ids',()) or ())|set(o.preempted_req_ids or ())
        for k in retired:
            self.admitted.pop(k,None)
            self.checked.pop(k,None)
        if not o.scheduled_new_reqs and ids==set(self.cohort) and not ids.intersection(retired):
            return
        self.cohort=()
        self.hit=0
        for v in o.scheduled_new_reqs:
            if v.num_computed_tokens>=self.min_prefix:
                self.admitted[v.req_id]=v
        if len(ids) not in (2,4,8) or not ids.issubset(self.admitted):
            return
        new=[self.admitted[k] for k in o.num_scheduled_tokens]
        if any(getattr(x,k,None) is not None for x in new for k in ('lora_request','prompt_embeds')) or any(getattr(x,'mm_features',None) for x in new):
            return
        hit=min(x.num_computed_tokens for x in new)
        if hit<self.min_prefix or len({getattr(x,'cache_salt',None) for x in new})!=1:
            return
        if any(not x.prompt_token_ids or x.prompt_token_ids[:hit]!=new[0].prompt_token_ids[:hit] for x in new):
            return
        self.cohort=tuple(x.req_id for x in new)
        self.hit=hit

    def private_ends(self,r,gid,host,lens,page,mul,views):
        # A logical APC block is 9 kernel pages. Only the incomplete last
        # page of a live request can contain uninitialised padding. Never
        # alter a complete, preempted, shared or checkpointed block.
        if page!=128 or mul!=2 or self.hit%1152 or len(views)!=10:
            return False
        pending=[]
        for i,rid in enumerate(r.input_batch.req_ids):
            n=int(lens[i])
            if not n%page:
                continue
            group_col,offset=divmod((n-1)//page,9)
            block=int(host[i,(n-1)//page])
            if block<=0 or self.admitted[rid].num_computed_tokens>group_col*1152:
                return False
            old=self.checked.get(rid)
            if old and old[0]==block and old[1]<=n:
                continue
            ids=r.requests[rid].block_ids[gid]
            if group_col>=len(ids) or block!=ids[group_col]*9+offset:
                return False
            if sum(list(g).count(ids[group_col]) for req in r.requests.values()
                   for g in req.block_ids)!=1:
                return False
            pending.append((rid,block,n))
        audit=os.getenv('HUST_FG_AUDIT')=='1'
        for rid,block,n in pending:
            slices=[v[block*mul,n%page:] for pair in views for v in pair[:2]]
            if audit:
                live=[v[block*mul,:n%page] for pair in views for v in pair[:2]]
                before=torch.stack(live).view(torch.int16)
                note('tail_check',block=block,n=n,nonfinite=int((~torch.isfinite(torch.stack(slices))).sum().item()))
            for x in slices:
                x.zero_()
            if audit and (torch.count_nonzero(torch.stack(slices)).item() or
                          not torch.equal(before,torch.stack(live).view(torch.int16))):
                raise RuntimeError('private tail integrity')
            self.checked[rid]=(block,n)
            counts['tail_bytes']+=sum(x.nbytes for x in slices)
        return True

    def resolve(self,r,tasks,aliases):
        from vllm_ascend.attention.attention_v1 import FIAParamProvider
        attention=[x for x in tasks if isinstance(x.provider,FIAParamProvider)
                   and not x.provider.is_draft_model and not x.provider.is_non_pa]
        if not attention:
            counts['other_graph']+=1
            return tasks
        kw=attention[0].kwargs
        q=kw['query']
        b=len(r.input_batch.req_ids)
        table=kw['block_table']
        lens=kw['actual_seq_lengths_kv']
        if counts['fia_shape']<2:
            note('fia_shape',q=list(q.shape),k=list(kw['key'].shape),
                 n=len(attention),rows=b,layout=kw['input_layout'],page=kw['block_size'],
                 lengths=list(map(int,lens)),q_ends=list(map(int,kw['actual_seq_lengths'])))
        if not self.cohort or set(r.input_batch.req_ids)!=set(self.cohort):
            counts['no_cohort']+=1
            return tasks
        if b!=len(lens) or q.ndim!=3 or q.shape[0]!=b*2 or tuple(q.shape[1:])!=(8,256):
            counts['padding']+=1
            return tasks
        if not isinstance(lens,(list,tuple)) or table is None or table.dtype!=torch.int32:
            return tasks
        if q.dtype!=torch.bfloat16 or not q.is_contiguous():
            return tasks
        page=kw['block_size']
        if page!=128:
            counts['unsupported_page']+=1
            return tasks
        gids=[]
        for gid in range(len(r.kv_cache_config.kv_cache_groups)):
            arr=r.input_batch.block_table[gid]
            if arr.get_device_tensor(b).data_ptr()==table.data_ptr():
                gids.append(gid)
        if len(gids)!=1:
            counts['table_alias']+=1
            return tasks
        host=r.input_batch.block_table[gids[0]].get_numpy_array()[:b,:table.shape[1]]
        for x in attention:
            a=x.kwargs
            if (x.provider.sliding_window or a['block_table'] is None or
                a['block_table'].data_ptr()!=table.data_ptr() or a['block_size']!=page or
                a['input_layout']!='TND' or a['sparse_mode']!=3 or a['num_key_value_heads']!=1 or
                a['num_heads']!=8 or a['key'].ndim!=3 or a['key'].shape[-1]!=256 or
                a['query'].shape!=q.shape or not a['query'].is_contiguous() or
                a['out'][0].shape!=q.shape or list(a['actual_seq_lengths'])!=list(range(2,b*2+1,2))
                or list(a['actual_seq_lengths_kv'])!=list(lens)):
                counts['mixed_attention']+=1
                return tasks
        plan=qualify(host.tolist(),list(lens),[self.cohort]*b,2,page,self.max_private)
        if not plan or plan.common*page<self.min_prefix or plan.common*page>self.hit:
            counts['not_qualified']+=1
            return tasks
        if plan not in self.buffers:
            if len(self.buffers)>=8:
                counts['buffer_limit']+=1
                return tasks
            self.buffers[plan]=(Fixed(plan,q.device),torch.empty(b,dtype=torch.int32,device=q.device))
        fixed,lengths=self.buffers[plan]
        # Derive live suffix length from current native metadata. Copy from a
        # fresh pinned allocation, allowing the allocator to track DMA lifetime.
        lengths.copy_(torch.tensor(lens,dtype=torch.int32,pin_memory=True),non_blocking=True)
        views=[aliases.get(x.provider) or planes(x.kwargs['key'],x.kwargs['value']) for x in attention]
        if any(v is None for v in views) or len({v[2] for v in views})!=1:
            note("unsupported_planes",stride=list(kw["key"].stride()),v_stride=list(kw["value"].stride()),
                 delta=kw["value"].data_ptr()-kw["key"].data_ptr())
            return tasks
        mul=views[0][2]
        if mul==2 and not all(x.provider in aliases for x in attention):
            return tasks
        if any(int(host[i,:(length+page-1)//page].max())*mul>=views[0][0].shape[0] for i,length in enumerate(lens)):
            return tasks
        if not self.private_ends(r,gids[0],host,lens,page,mul,views):
            counts['unverified_owner']+=1
            return tasks
        if plan.common==27 and b<=4 and plan.stride<=12:
            pages,mask=fixed.refresh(table,lengths,mul)
        else:
            pages,mask=fixed.stage(host,lens,mul)
            counts["pinned_stage"]+=1
        if os.getenv('HUST_FG_AUDIT')=='1':
            from .fia import Packed
            ref,m=Packed(plan,q.device).refresh(table,lengths)
            if not torch.equal(ref*mul,pages) or not torch.equal(mask,m):
                raise RuntimeError('FIA packed metadata mismatch')
            if not torch.equal(table[:b].cpu(),torch.from_numpy(host)):
                raise RuntimeError('FIA CPU/device page disagreement')
        replacements={}
        for x,(key,value,_) in zip(attention,views):
            a=x.kwargs
            updates=dict(key=key,value=value,query=a['query'].unsqueeze(0),input_layout='BSND',block_table=pages,
                atten_mask=mask,sparse_mode=0,actual_seq_lengths=[b*2],actual_seq_lengths_kv=[mask.shape[-1]],
                out=[a['out'][0].unsqueeze(0),a['out'][1]])
            if plan not in self.sizes:
                work=torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                    **{k:v for k,v in {**a,**updates}.items() if k not in ('out','workspace')})
                self.sizes[plan]=work.nbytes
            if self.sizes[plan]>a['workspace'].nbytes:
                counts['small_workspace']+=1
                return tasks
            replacements[id(x)]=x.bind(updates)
        note('fia_shared',rows=b,prefix=plan.common*page,lengths=list(map(int,lens)))
        counts['fia_layers']+=len(attention)
        return tuple(replacements.get(id(x),x) for x in tasks)
