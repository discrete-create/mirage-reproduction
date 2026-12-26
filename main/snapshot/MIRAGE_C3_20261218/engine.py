import os,sys,time,json
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import torch

from assets import ROOT, BASE, LAYERS, load_frozen_manifest
from common import load_model_stack

# Reuse the existing equivalence-preserving Qwen Conv3d replacement.
sys.path.insert(0,str(BASE/'MIRAGE_ACL_supp_v26_W2W3/scripts'))
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear

LIMIT=80_000_000_000


def load_engine(model):
    m=load_frozen_manifest(model)
    _,_,adapter,_=load_model_stack(model)
    engine=adapter.OneVisionAdapter.from_pretrained(
        m['cfg']['model'],'cuda:0',torch.bfloat16,m['cfg']['decoder']['attention_backend'])
    if model=='qwen3vl':
        patch_qwen_conv3d_to_linear(engine.model)
    assert not any(p.requires_grad for p in engine.model.parameters())
    return engine,m


class PrefillCapture:
    def __init__(self,engine,model):
        self.engine=engine
        self.model=model
        with np.load(ROOT/'assets'/model/'basis.npz',allow_pickle=False) as f:
            self.U=torch.tensor(f['basis'],device=engine.device,dtype=torch.float32)
            self.hx=f['hx'].tolist()
            self.orth=torch.tensor(f['orthogonal'],device=engine.device,dtype=torch.float32)
        self.hpl=engine.heads_per_layer
        self.orth_layers={}
        for index,h in enumerate(self.hx):
            layer,col=divmod(h,self.hpl)
            self.orth_layers.setdefault(layer,[]).append((index,col))
        self.none_id=engine.tokenizer.encode('None',add_special_tokens=False)[0]

    @torch.inference_mode()
    def run(self,enc,keep_residuals):
        engine=self.engine
        n,width=enc['input_ids'].shape
        valid=enc['attention_mask'].bool()
        assert valid[:,-1].all() and not (valid[:,:-1]&~valid[:,1:]).any()
        coords={}
        orth={}
        res={}
        def capture(layer):
            a=self.U[layer*self.hpl:(layer+1)*self.hpl]
            selected=self.orth_layers.get(layer,[])
            if selected:
                ix,cols=zip(*selected)
            def hook(_m,args):
                assert layer not in coords
                st=args[0]
                assert st.shape[:2]==(n,width)
                live=st[:,-1].reshape(n,self.hpl,engine.head_dim).float()
                coords[layer]=torch.einsum('bhd,hdk->bhk',live,a)
                if selected:
                    orth[layer]=torch.einsum('bhd,shdk->bshk',live[:,list(cols)],self.orth[:,list(ix)])
            return hook
        def residual(layer):
            def hook(_m,_args,out):
                assert layer not in res
                st=out[0] if isinstance(out,(tuple,list)) else out
                assert st.shape[:2]==(n,width)
                res[layer]=st[:,-1].to(torch.float32)
            return hook
        counts={'vision':0,'prefill':0}
        old_vision=engine.decoder.get_image_features
        def vision(*a,**k):
            counts['vision']+=1
            return old_vision(*a,**k)
        def first(_m,args):
            counts['prefill']+=1
        engine.decoder.get_image_features=vision
        try:
            with ExitStack() as stack:
                stack.callback(engine.layers[0].register_forward_pre_hook(first).remove)
                for layer,m in enumerate(engine.layers):
                    stack.callback(m.self_attn.o_proj.register_forward_pre_hook(capture(layer)).remove)
                if keep_residuals:
                    for layer in LAYERS[self.model]:
                        stack.callback(engine.layers[layer].register_forward_hook(residual(layer)).remove)
                logits=engine.prefill_logits(enc).float()
            assert counts=={'vision':int('pixel_values' in enc),'prefill':1},counts
            assert len(coords)==engine.n_layers
            target=logits[:,self.none_id]
            competitor=logits.clone()
            competitor[:,self.none_id]=-torch.inf
            result=dict(c=torch.cat([coords[l] for l in sorted(coords)],1).cpu().numpy().astype(np.float32),
                        orth=np.concatenate([orth[l].cpu().numpy() for l in sorted(orth)],axis=2).astype(np.float32),
                        none_margin=(target-competitor.max(1).values).cpu().numpy(),
                        input_tokens=valid.sum(1).cpu().numpy(),
                        vision_tokens=((enc['input_ids']==engine.image_token_id)&valid).sum(1).cpu().numpy())
            for l,x in res.items():
                result[f'r{l}']=x.cpu().numpy().astype(np.float16)
            return result
        finally:
            engine.decoder.get_image_features=old_vision


def plan_batches(rows,model,max_batch=128,token_budget=48000,shard=0,nshards=1):
    # Qwen visual merge is 2x2; Gemma uses fixed 256 vision tokens. Account for text.
    def estimate(r):
        return (r['estimated_image_tokens']//4 if model=='qwen3vl' else 256)+90
    ordered=sorted(rows,key=lambda r:(estimate(r),r['question_id']))
    ordered=ordered[shard::nshards]
    batches=[]
    start=0
    while start<len(ordered):
        end=start
        while end<len(ordered) and end-start<max_batch and (end-start+1)*estimate(ordered[end])<=token_budget:
            end+=1
        end=max(start+1,end)
        batches.append(ordered[start:end])
        start=end
    return batches


def native_rows(batch,condition,development=False):
    if condition in ('O','S','T'):
        return [dict(question=r['question'],image_path=r['paths'][condition]) for r in batch]
    if not development:
        raise ValueError('Counterfactual inputs restricted to development')
    if condition in ('T_blur','O_blur','T_unrelated'):
        return [dict(question=r['question'],image_path=str(ROOT/'images'/condition/f"{r['question_id']}.png")) for r in batch]
    if condition=='T_AUDIT':
        return [dict(question=r['question'],image_path=r['paths']['T']) for r in batch]
    if condition=='X_AUDIT':
        return [dict(question=r['question']) for r in batch]
    raise ValueError(condition)


def peaks():
    return {'cuda_peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),
            'cuda_peak_reserved_bytes':int(torch.cuda.max_memory_reserved())}
