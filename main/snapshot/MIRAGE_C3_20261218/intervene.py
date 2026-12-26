import json
import time
from contextlib import ExitStack
import numpy as np
import torch

from assets import ROOT, BASE, LAYERS, load_frozen_manifest


class Correction:
    """All computations occur in the receiver's original first forward."""
    def __init__(self,engine,model):
        self.engine=engine
        self.model=model
        self.folder=ROOT/'fit'/model
        self.device=engine.device
        self.layers=LAYERS[model]
        self.readouts={l:self.load_npz(self.folder/f'readout_L{l}.npz') for l in self.layers}
        self.cls={l:self.load_npz(self.folder/f'classifier_L{l}.npz') for l in self.layers}
        self.stats=json.loads((self.folder/'readout_metrics.json').read_text())
        self.U=self.load_npz(ROOT/'assets'/model/'basis.npz')
        self.z=self.load_npz(self.folder/'z.npz')
        self.residual=self.load_npz(self.folder/'residual_baselines.npz')
        self.static_circuit=self.load_npz(self.folder/'static_circuit.npz')
        manifest=load_frozen_manifest(model)
        self.old_lr=self.load_npz(manifest['probe_npz'])
        self.old_lr_layer=manifest['decoder_layer']
        old_md=torch.load(BASE/'MIRAGE_ACL_supp_v25_P0/scripts/p0_dmd_cache.pt',map_location='cpu',
                          weights_only=False)[model]
        self.old_md=old_md['d_md_main'].to(self.device,dtype=torch.float32)
        self.old_md_layer=int(old_md['main_layer'])
        self.none_id=engine.tokenizer.encode('None',add_special_tokens=False)[0]
        self.hpl=engine.heads_per_layer
        self.d=engine.head_dim
        self.cache={}

    def load_npz(self,path):
        with np.load(path,allow_pickle=False) as d:
            return {k:torch.as_tensor(d[k],device=self.device,
                         dtype=torch.long if d[k].dtype.kind in 'iu' else torch.float32)
                    for k in d.files if d[k].dtype.kind in 'iufb'}

    def read_score(self,h,layer):
        p=self.readouts[layer]
        scores=torch.stack((h.float()@p['md'],h.float()@p['w']+p['bias']),dim=1)
        return (scores-p['score_mu'])/p['score_sd']

    def config(self,cfg):
        kind=cfg['kind']
        layer=int(cfg.get('layer',self.layers[0]))
        if kind in ('native','audit','residual_md','residual_cov'):
            return None
        if cfg['tag'] in self.cache:return self.cache[cfg['tag']]
        if kind in ('adaptive','scalar','fixed_norm'):
            p=self.load_npz(self.folder/f"{cfg['tag']}.npz")
        elif kind in ('scene','did','did_dynamic'):
            file=self.load_npz(self.folder/f'constant_L{layer}.npz')
            p={'heads':file['heads'],'constant':file['scene' if kind=='scene' else 'did']}
        elif kind=='static_circuit':
            p={'heads':self.static_circuit['heads'],'constant':self.static_circuit['delta_c']}
            mask=p['heads']//self.hpl>layer
            p={k:v[mask] for k,v in p.items()}
        else:raise ValueError(kind)
        assert (p['heads']//self.hpl>layer).all(),(layer,p['heads'])
        self.cache[cfg['tag']]=p
        return p

    @torch.inference_mode()
    def generate(self,enc,cfg,cap):
        engine=self.engine
        n,width=enc['input_ids'].shape
        mask=enc['attention_mask'].bool()
        assert width>1 and mask[:,-1].all() and not (mask[:,:-1]&~mask[:,1:]).any()
        kind=cfg['kind']
        layer=int(cfg.get('layer',self.layers[0]))
        strength=float(cfg.get('lambda',0.))
        p=self.config(cfg)
        edits={} if p is None else {l:torch.where(p['heads']//self.hpl==l)[0] for l in range(engine.n_layers)}
        edits={l:indices for l,indices in edits.items() if len(indices)}
        # Z and the diagnostic classifier are evaluated on actual head states after
        # the write. They are read only and never feed the intervention.
        diagnostic_heads=set(self.z['shared'].tolist())
        for cls in self.cls.values():
            diagnostic_heads.update(cls['heads'].tolist())
        selected=sorted(diagnostic_heads.union(set() if p is None else set(p['heads'].tolist())))
        head_indices={l:[h%self.hpl for h in selected if h//self.hpl==l] for l in range(engine.n_layers)}
        head_indices={l:cols for l,cols in head_indices.items() if cols}
        state={'vision_calls':0,'vision_encoder_calls':0,'prefill_calls':0,'decode_calls':0,'prefill':False,'scores':{},'coords':{},
               'writes':[],'margin':None,'old_scores':{},'norm2':torch.zeros(n,device=self.device),
               'drift_sum':torch.zeros(n,device=self.device),'drift_n':0,'drift_by_layer':{}}
        start_event=torch.cuda.Event(enable_timing=True)
        end_event=torch.cuda.Event(enable_timing=True)
        original=engine.decoder.get_image_features
        def vision(*a,**k):
            assert state['prefill']
            state['vision_calls']+=1
            return original(*a,**k)
        engine.decoder.get_image_features=vision
        vision_encoder=getattr(engine.decoder,'visual',None)
        if vision_encoder is None:vision_encoder=getattr(engine.decoder,'vision_tower',None)
        assert isinstance(vision_encoder,torch.nn.Module),'Native vision encoder not found'
        def vision_forward(*_):
            assert state['prefill']
            state['vision_encoder_calls']+=1
        def model_pre(_m,args,kwargs):
            ids=kwargs.get('input_ids')
            if ids is None and args:ids=args[0]
            if state['prefill_calls']==0:
                assert ids is not None and ids.shape==(n,width)
                state['prefill']=True
                state['prefill_calls']+=1
                start_event.record()
            else:
                assert ids is not None and ids.shape[1]==1,(ids.shape if ids is not None else None)
                state['prefill']=False
                state['decode_calls']+=1
        def model_post(_m,args,out):
            if state['prefill']:end_event.record()
        def residual_after(l):
            def hook(_m,args,out):
                if not state['prefill']:return None
                h=out[0] if isinstance(out,(tuple,list)) else out
                assert h.shape[:2]==(n,width) and l not in state['scores']
                h_last=h[:,-1].float()
                if l in self.layers:
                    state['scores'][l]=self.read_score(h_last,l)
                if l==self.old_lr_layer:
                    q=self.old_lr
                    state['old_scores']['existing_s_LR']=((h_last-q['mean'])/q['scale'])@q['weights']+q['bias'].reshape(())
                if l==self.old_md_layer:
                    state['old_scores']['existing_s_MD']=h_last@self.old_md
                if kind in ('residual_md','residual_cov') and l==self.layers[1] and strength:
                    # Conditional cov score from strictly earlier L18/L14. Static MD has no condition.
                    scale=torch.ones((n,1),device=self.device)
                    if kind=='residual_cov':
                        score=state['scores'][self.layers[0]][:,1]
                        tau=self.stats[str(self.layers[0])]['conditional_tau_fit']
                        temp=self.stats[str(self.layers[0])]['conditional_temperature']
                        scale=torch.sigmoid((score-tau)/temp)[:,None]
                    delta=strength*scale*self.residual['md' if kind=='residual_md' else 'cov']
                    new=h.clone()
                    new[:,-1]=(h[:,-1].float()+delta).to(h.dtype)
                    state['norm2']+=delta.square().sum(1)
                    state['writes'].append(f'residual:{l}')
                    return (new,*out[1:]) if isinstance(out,tuple) else [new,*out[1:]] if isinstance(out,list) else new
            return hook
        def at_head(l):
            cols=head_indices[l]
            allids=[l*self.hpl+h for h in cols]
            Udiag=self.U['basis'][allids]
            edit=edits.get(l)
            def hook(_m,args):
                if not state['prefill']:return None
                assert l not in state['coords']
                x=args[0]
                assert x.shape==(n,width,engine.head_width)
                anchor=x[:,-1].reshape(n,self.hpl,self.d)
                final=anchor
                result=None
                if edit is not None and strength:
                    assert layer in state['scores'] and l>layer
                    heads=p['heads'][edit]
                    columns=(heads%self.hpl).tolist()
                    live=anchor[:,columns].float()
                    axis=self.U['basis'][heads]
                    if int(p.get('orth_seed',torch.tensor(-1)).item())>=0:
                        seed=int(p['orth_seed'])
                        ix=[self.U['hx'].tolist().index(h) for h in heads.tolist()]
                        axis=self.U['orthogonal'][seed,ix]
                    if kind in ('adaptive','scalar','fixed_norm'):
                        coord=torch.einsum('bhd,hdk->bhk',live,axis)
                        score=state['scores'][layer][:,None,:].expand(-1,len(heads),-1)
                        features=torch.cat((coord,score),-1)[:,:,p['features']]
                        f=(features-p['mu'][edit])/p['sd'][edit]
                        state['drift_sum']+=f.square().sum((1,2))
                        state['drift_n']+=f.shape[1]*f.shape[2]
                        state['drift_by_layer'][l]=f.square().mean((1,2)).sqrt()
                        aug=torch.cat((f,torch.ones((*f.shape[:2],1),device=self.device)),dim=-1)
                        dc=torch.einsum('bhi,hik->bhk',aug,p['coef'][edit])
                        if kind=='scalar':
                            u=p['mean_target'][edit]
                            u=u/u.norm(dim=-1,keepdim=True).clamp_min(1e-8)
                            dc=(dc*u).sum(-1,keepdim=True)*u
                        elif kind=='fixed_norm':
                            dc=dc/dc.norm(dim=-1,keepdim=True).clamp_min(1e-8)*p['target_rms'][edit,None]*2
                    else:
                        dc=p['constant'][edit][None].expand(n,-1,-1)
                        if kind=='did_dynamic':
                            score=state['scores'][layer][:,1]
                            tau=self.stats[str(layer)]['conditional_tau_fit']
                            temp=self.stats[str(layer)]['conditional_temperature']
                            dc=dc*torch.sigmoid((score-tau)/temp)[:,None,None]
                    change=strength*torch.einsum('bhk,hdk->bhd',dc,axis)
                    new=(live+change).to(anchor.dtype)
                    result=x.clone()
                    final=result[:,-1].reshape(n,self.hpl,self.d)
                    final[:,columns]=new
                    state['norm2']+=(new.float()-live).square().sum((1,2))
                    state['writes'].append(l)
                    if cfg.get('verify_untouched',False):
                        untouched=[h for h in range(self.hpl) if h not in columns]
                        assert torch.equal(result[:,:-1],x[:,:-1])
                        assert torch.equal(final[:,untouched],anchor[:,untouched])
                state['coords'][l]=(allids,torch.einsum('bhd,hdk->bhk',final[:,cols].float(),Udiag))
                return (result,*args[1:]) if result is not None else None
            return hook
        def margin(_m,_args,out):
            if state['prefill']:
                assert state['margin'] is None
                y=out[:,-1].float()
                none=y[:,self.none_id]
                y=y.clone()
                y[:,self.none_id]=-torch.inf
                state['margin']=none-y.max(1).values
        try:
            with ExitStack() as stack:
                stack.callback(engine.model.register_forward_pre_hook(model_pre,with_kwargs=True).remove)
                stack.callback(engine.model.register_forward_hook(model_post).remove)
                stack.callback(vision_encoder.register_forward_hook(vision_forward).remove)
                for l in sorted(set(self.layers)|{self.old_lr_layer,self.old_md_layer}):
                    stack.callback(engine.layers[l].register_forward_hook(residual_after(l)).remove)
                for l in head_indices:
                    stack.callback(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(at_head(l)).remove)
                stack.callback(engine.lm_head.register_forward_hook(margin).remove)
                t0=time.perf_counter()
                rows,*_=engine.generate(enc,cap=cap)
                torch.cuda.synchronize()
                inference_ms=(time.perf_counter()-t0)*1000
            assert state['prefill_calls']==1 and state['vision_calls']==1 and state['vision_encoder_calls']==1
            assert set(state['scores'])==set(self.layers) and state['margin'] is not None
            assert (not state['writes']) if strength==0 else True
            if p is not None and strength:
                assert state['writes']==sorted(edits),(state['writes'],sorted(edits))
            if kind in ('residual_md','residual_cov') and strength:
                assert state['writes']==[f'residual:{self.layers[1]}']
            coord={h:arr[:,i] for ids,arr in state['coords'].values() for i,h in enumerate(ids)}
            z=torch.stack([coord[h] for h in self.z['shared'].tolist()],dim=1)
            z=(torch.einsum('bhk,hk->b',z,self.z['axis'])-self.z['offset'])/self.z['scale']
            diagnostics={'z':z,'none_margin':state['margin'],'correction_norm':state['norm2'].sqrt()}
            diagnostics.update(state['old_scores'])
            if state['drift_n']:
                diagnostics['standardized_feature_rms']=(state['drift_sum']/state['drift_n']).sqrt()
                diagnostics.update({f'feature_rms_L{l}':v for l,v in state['drift_by_layer'].items()})
            for l in self.layers:
                sc=state['scores'][l]
                diagnostics[f's_MD_L{l}']=sc[:,0]
                diagnostics[f's_LR_L{l}']=sc[:,1]
                cls=self.cls[l]
                inp=torch.cat((torch.cat([coord[h] for h in cls['heads'].tolist()],dim=1),sc),dim=1)
                diagnostics[f'feature_classifier_L{l}']=((inp-cls['mu'])/cls['sd'])@cls['coef']+cls['bias']
            arrays={k:v.cpu().numpy().tolist() for k,v in diagnostics.items()}
            for i,row in enumerate(rows):
                row.update({k:values[i] for k,values in arrays.items()})
                row.update(prefill_calls=1,vision_calls=1,vision_encoder_calls=1,decode_calls=state['decode_calls'],
                           n_write_layers=len(state['writes']),prefill_gpu_batch_ms=start_event.elapsed_time(end_event),
                           inference_batch_ms=inference_ms,batch_size=n)
            return rows
        finally:
            engine.decoder.get_image_features=original
