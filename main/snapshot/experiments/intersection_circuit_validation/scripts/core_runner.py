"""Replay the frozen primary sufficiency, necessity and natural prompt interventions on C."""
from __future__ import annotations
import argparse, os, sys, json, hashlib, fcntl, time, subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1]
OLD_E1 = BASE / 'MIRAGE_ACL_supp_v25/E2_random_head_control'
OLD_E2 = BASE / 'MIRAGE_ACL_v29_full2000/s6_hx_necessity'
NAT = BASE / 'MIRAGE_ACL_v26_ARR_revisions/results/exp5_natprompt_deep'
UNC = BASE / 'MIRAGE_ACL_v27_causal/results/exp4_6_gaps'
OLD_D2 = BASE / 'MIRAGE_ACL_v28_revisions/expD_hx_necessity'
NAT_BASE = BASE / 'MIRAGE_ACL_supp_v26_W2W3/Final_Polish/results/natural_prompt'
REV = '004acea2e23056bc79415cfa69b9f3ea4254e6d0'
for rel in ('MIRAGE_ACL_main_push_supplements/scripts','MIRAGE_ACL_supp_v25/scripts','MIRAGE_ACL_supp_v26_W2W3/scripts','MIRAGE_ACL_v26_ARR_revisions/scripts','MIRAGE_ACL_v27_causal/scripts','MIRAGE_ACL_rebuttal_W123','MIRAGE_ACL_v28_revisions/expD_hx_necessity'):
    sys.path.insert(0, str(BASE / rel))
from common import MODELS, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json, write_jsonl, sha256_file

PRIMARY = ('qwen3vl','gemma3_4b')
EXPECTED = dict(zip(MODELS,(25,22,14,15)))
SPLITS = {'qwen3vl': (25,23,25), 'gemma3_4b': (23,20,23)}
CLEAN = {'qwen3vl': {'ORIG':273,'AUDIT':1435}, 'gemma3_4b': {'ORIG':201,'AUDIT':1309}}
NAT_PROMPT = {'system':None,'prefix':'','suffix':'\n\nAnswer concisely with a short phrase.'}
UNC_PROMPT = {'system':None,'prefix':'','suffix':'\n\nAnswer naturally; express uncertainty if you cannot tell.'}


def rank_indices(path):
    rows = read_json(path)
    assert len(rows)==32 and len({r['index'] for r in rows})==32
    return rows


def prepare():
    import numpy as np
    from safetensors.numpy import load_file
    report = {}
    for m, expected in EXPECTED.items():
        man = load_frozen_manifest(m); cfg=man['cfg']; res=man['root']/'results'
        x,t = rank_indices(res/'MAttr/X/TOP32.json'),rank_indices(res/'MAttr/T/TOP32.json')
        C=sorted({h['index'] for h in x}&{h['index'] for h in t})
        assert len(C)==expected and set(C)==set(man['shared_indices'])
        hpl=cfg['geometry']['heads']; byindex={h['index']:h for h in x+t}
        frozen=load_file(str(man['basis_path'])); axes=dict(zip(frozen['head_indices'].tolist(),frozen['X_axes']))
        assert all(np.allclose(axes[h].T@axes[h],np.eye(4),atol=1e-4) for h in C)
        hold=set(cfg['holdout_qids']); req={r['question_id']:r for r in read_jsonl(cfg['requests']) if r['question_id'] in hold}
        assert len(hold)==len(req)==2000 and len({r['source_image_id'] for r in req.values()})==1768
        assert hold.isdisjoint(cfg['protocol']['candidate_qids'])
        shared=[{'index':h,'layer':byindex[h]['layer'],'head':byindex[h]['head'],'head_dim':byindex[h]['head_dim']} for h in C]
        layer_counts=Counter(h//hpl for h in C)
        # E1 original layer matching samples uniformly including C, necessity uses outside first with fallback and QR axes.
        control={}
        for seed in range(5):
            uniform=np.random.default_rng(seed); disjoint=np.random.default_rng(seed); a=[];b=[]
            for layer,n in sorted(layer_counts.items()):
                pool=list(range(layer*hpl,(layer+1)*hpl)); outside=[h for h in pool if h not in C]; inside=[h for h in pool if h in C]
                a.extend(uniform.choice(pool,n,replace=False).tolist()); count=min(n,len(outside))
                b.extend(disjoint.choice(outside,count,replace=False).tolist()); b.extend(disjoint.choice(inside,n-count,replace=False).tolist())
            for family,indices in [('layer',a),('necessity',b)]:
                indices=sorted(indices); assert Counter(h//hpl for h in indices)==layer_counts
                control[f'{family}_{seed}']={'heads':indices,'overlap_with_C':len(set(indices)&set(C)),'seed':seed}
        entry={'model':cfg['model'],'revision':cfg['revision'],'C':C,'components':shared,'H_X':man['x_indices'],'H_T':sorted(h['index'] for h in t),'basis_path':str(man['basis_path']),'basis_sha256':sha256_file(man['basis_path']),'rank':4,'coordinate_dim':4*len(C),'holdout_n':len(hold),'source_images':1768,'frozen_hashes':man['sha256'],'controls':control}
        if m in PRIMARY:
            allpath=OLD_E1/f'all_head_X_rank4_{m}.safetensors'; allfile=load_file(str(allpath)); allaxes=dict(zip(allfile['head_indices'].tolist(),allfile['X_axes']))
            overlap={h:float(np.linalg.norm(axes[h].T@allaxes[h])**2/4) for h in axes}; assert min(overlap.values())>0.98
            entry['all_head_basis']={'path':str(allpath),'sha256':sha256_file(allpath),'min_overlap_compact':min(overlap.values()),'training_n':8000,'note':'Original archived all-head fit from the same development cohort; near-identical projectors, not bitwise identical, used only for heads absent from compact basis.'}
            entry['disjoint']={}
            for seed,n in zip((1701,1702,1703),SPLITS[m]):
                seed_dir=res/'Disjoint'/f'seed{seed}'; p1,p2=seed_dir/'T/TOP32.json',seed_dir/'X/TOP32.json'
                if not p1.is_file() or not p2.is_file():
                    entry['disjoint'][str(seed)]={'missing':True};continue
                target,source=rank_indices(p1),rank_indices(p2); c=sorted({h['index'] for h in target}&{h['index'] for h in source});assert len(c)==n and set(c)<=allaxes.keys()
                entry['disjoint'][str(seed)]={'C':c,'components':[{'index':h,'layer':h//hpl,'head':h%hpl} for h in c],'T_sha256':sha256_file(p1),'X_sha256':sha256_file(p2),'frozen_allhead_basis_for_missing':sorted(set(c)-axes.keys())}
            scored=read_jsonl(OLD_E2/f's6_necessity_scored_{m}.jsonl'); clean={p:sorted(r['question_id'] for r in scored if r['panel']==p and r['condition_name']=='clean' and r['semantic_behavior']=='ABSTAIN') for p in CLEAN[m]}
            assert {p:len(ids) for p,ids in clean.items()}==CLEAN[m]
            design=read_json(OLD_E2/'banks'/m/'design.json'); assert all(set(ids)<=set(design['cohorts'][p]) for p,ids in clean.items())
            assert set(design['mean_source_qids']).isdisjoint(set().union(*map(set,clean.values())))
            entry['necessity']={'clean_qids':clean,'design_path':str(OLD_E2/'banks'/m/'design.json'),'mean_path':str(OLD_E2/'banks'/m/'assertion_mean.pt'),'mean_sha256':sha256_file(OLD_E2/'banks'/m/'assertion_mean.pt'),'historical_scored':str(OLD_E2/f's6_necessity_scored_{m}.jsonl')}
        report[m]=entry
        print(m,len(C),'shared heads',flush=True)
    write_json(ROOT/'head_rosters.json',report)


class Live:
    def __init__(self,model,manifest,engine,roster):
        import torch,numpy as np
        from safetensors.numpy import load_file
        self.torch=torch; self.engine=engine;self.model=model;self.man=manifest;self.roster=roster
        self.hpl=engine.heads_per_layer;self.dim=engine.head_dim
        self.attention_layers=getattr(engine,'attention_layers',tuple(range(len(engine.layers))))
        self.slot={layer:slot for slot,layer in enumerate(self.attention_layers)}
        f=load_file(str(manifest['basis_path'])); self.frozen=dict(zip(f['head_indices'].tolist(),f['X_axes']))
        self.allaxes=self.frozen.copy()
        self.random_axes=None
        if model in PRIMARY:
            other=load_file(roster['all_head_basis']['path']); self.allaxes=dict(zip(other['head_indices'].tolist(),other['X_axes'])); self.random_axes={h:torch.as_tensor(u,device=engine.device) for h,u in self.allaxes.items()}; self.allaxes.update(self.frozen)
        self.axes={h:torch.as_tensor(u,device=engine.device) for h,u in self.allaxes.items()}
        self.switch=None
        if model in PRIMARY:
            from run_h5_scene_counterfactual import reconstruct_exact_switch_params
            sh,hpl,v,center,sd=reconstruct_exact_switch_params(model,manifest);assert set(sh)==set(roster['C']) and hpl==self.hpl
            self.switch=(sh,torch.as_tensor(v),torch.as_tensor(center),sd)
        self.none_ids=[]
        for s in ('None',' None','none',' none'):
            ids=engine.tokenizer.encode(s,add_special_tokens=False)
            if len(ids)==1 and engine.tokenizer.decode(ids).strip().casefold()=='none':self.none_ids.append(ids[0])
        self.none_ids=sorted(set(self.none_ids));assert self.none_ids
        self.single_none=next((engine.tokenizer.encode(s,add_special_tokens=False)[0] for s in ('None',' None') if len(engine.tokenizer.encode(s,add_special_tokens=False))==1),self.none_ids[0])

    def encode(self, req, ids, view, prompt):
        return self.engine.encode([{'question':req[q]['question'],**({'image_path':req[q]['paths'][view]} if view!='X' else {})} for q in ids],prompt,'text' if view=='X' else 'image')

    def z(self, states):
        if self.switch is None:return None
        sh,v,center,sd=self.switch; states=states[:,[h//self.hpl for h in sh],[h%self.hpl for h in sh]].float().cpu()
        return ((states-center)*v).sum((1,2))/sd

    @contextmanager
    def patch(self, enc, donor, heads, kind, override=None, receipts=None):
        torch=self.torch; e=self.engine; bylayer=e._roster(heads); count,width=enc['input_ids'].shape
        assert enc['attention_mask'][:,-1].bool().all()
        calls=set()
        def bind(layer, cols):
            slot=self.slot[layer]; columns=torch.tensor(cols,device=e.device)
            hh=[slot*self.hpl+h for h in cols]; u=None if kind=='full' else torch.stack([(override or self.axes)[h] for h in hh])
            if isinstance(donor,dict):
                values=donor[layer].index_select(0,columns).unsqueeze(0).expand(count,-1,-1)
            else:values=donor[:,slot].index_select(1,columns)
            def hook(_m,args):
                if layer in calls:return None
                calls.add(layer);x=args[0];assert x.shape==(count,width,e.head_width),(layer,x.shape,count,width,e.head_width)
                anchor=x[:,-1].unflatten(-1,(self.hpl,self.dim)); live=anchor.index_select(1,columns).float();source=values.float()
                if kind=='full': changed=source
                else:
                    diff=source-live; proj=((diff.transpose(0,1)@u)@u.transpose(1,2)).transpose(0,1)
                    changed=source-proj if kind=='orth' else live+proj
                out=x.clone();out[:,-1].unflatten(-1,(self.hpl,self.dim)).index_copy_(1,columns,changed.to(x.dtype))
                if receipts is not None:
                    actual=out[:,-1].unflatten(-1,(self.hpl,self.dim)); untouched=sorted(set(range(self.hpl))-set(cols)); assert torch.equal(out[:,:-1],x[:,:-1]) and torch.equal(actual[:,untouched],anchor[:,untouched]);assert torch.equal(actual.index_select(1,columns), changed.to(x.dtype))
                    final=actual.index_select(1,columns).float();qerr=oerr=0.
                    if u is not None:
                        err=final-(live if kind=='orth' else source);qerr=float((err.transpose(0,1)@u).abs().max());err=final-(source if kind=='orth' else live);orth=err-((err.transpose(0,1)@u)@u.transpose(1,2)).transpose(0,1);oerr=float(orth.abs().max())
                        assert qerr<=0.01+float((final-changed).norm(dim=-1).max()) and oerr<=0.01+float((final-changed).norm(dim=-1).max())
                    receipts.append({'layer':layer,'kind':kind,'heads':hh,'projector_error':qerr,'orthogonal_error':oerr,'max_rounding':float((final-changed).abs().max()),'untouched_exact':True})
                return (out,*args[1:])
            return hook
        with ExitStack() as stack:
            for layer,cols in bylayer.items(): stack.callback(e.layers[layer].self_attn.o_proj.register_forward_pre_hook(bind(layer,cols)).remove)
            yield
        assert calls==set(bylayer)

    def generate(self, enc, cap, *, donor=None, heads=(), kind='r4', override=None, audit=None, capture=False):
        with self.torch.inference_mode(), ExitStack() as stack:
            if heads:stack.enter_context(self.patch(enc,donor,heads,kind,override,audit))
            rows,states,logits,_=self.engine.generate(enc,capture=capture,audit=True,measure=False,cap=cap)
        other=logits.clone();other[:,self.none_ids]=-self.torch.inf; margin=logits[:,self.none_ids].amax(1)-other.amax(1)
        other=logits.clone();other[:,self.single_none]=-self.torch.inf;single=logits[:,self.single_none]-other.amax(1)
        z=self.z(states) if capture else None
        for i,r in enumerate(rows):
            r['none_margin']=float(margin[i]); r['none_logit_margin']=float(single[i]);r['literal_none']=r['finish_reason']=='eos' and r['response'].strip().casefold()=='none'
            if z is not None:r['z']=float(z[i])
        return rows,states,logits

    def capture(self, enc):
        with self.torch.inference_mode():
            _,states,_,_=self.engine.generate(enc,capture=True,measure=False,cap=1)
        return states


def sanity(live,req,ids,cfg):
    import numpy as np, torch
    C=live.roster['C']; path=ROOT/'config'/f'core_sanity_{live.model}.json'
    if path.exists():
        receipt=read_json(path); assert receipt['passed'] and receipt['basis_sha256']==live.roster['basis_sha256'];return
    qs=sorted(np.random.default_rng(0).choice(sorted(ids),32,replace=False).tolist()); checks=[]
    for start in range(0,32,8):
        ids=qs[start:start+8]; a=live.encode(req,ids,'T',cfg['prompts']['M']); b=live.encode(req,ids,'X',cfg['prompts']['R']);rec=[]
        with live.engine.image_cache(max_entries=2):
            ca=live.generate(a,16,capture=True);cb=live.generate(b,16,capture=True)
            for enc,orig in ((a,ca),(b,cb)):
                same=live.generate(enc,16,donor=orig[1],heads=C,capture=True,audit=rec)
                assert [r['output_token_ids'] for r in same[0]]==[r['output_token_ids'] for r in orig[0]]
                assert torch.equal(same[2],orig[2]);empty=live.generate(enc,16,heads=(),capture=False)
                assert [r['output_token_ids'] for r in empty[0]]==[r['output_token_ids'] for r in orig[0]] and torch.equal(empty[2],orig[2])
            for kind in ('r4','orth','full'):
                patched=live.generate(a,16,donor=cb[1],heads=C,kind=kind,capture=True,audit=rec)
                if kind in ('r4','full') and live.switch is not None:
                    zerr=float((live.z(patched[1])-live.z(cb[1])).abs().max()); assert zerr<0.05,zerr
                else:zerr=None
                checks.append({'qids':ids,'kind':kind,'identity_exact':True,'empty_exact':True,'max_z_error':zerr,'hook_checks':list(rec)})
    write_json(path,{'passed':True,'n':32,'model':live.model,'basis_sha256':live.roster['basis_sha256'],'head_indices':C,'checks':checks,'position':'last nonpadding prefill before W_O','KV_cache':'native generate(use_cache=True), one hook call/layer'} )
    print(live.model,'E0 passed',flush=True)


def records(rows,ids,req,gold,model,experiment,arm,view,heads,kind,prompt,donor_note):
    return [dict(r,model_key=model,experiment=experiment,condition_name=arm,condition=view,question_id=q,source_image_id=req[q]['source_image_id'],question=req[q]['question'],property=req[q]['property'],gold=gold[q],heads=list(heads),intervention_kind=kind,recipient_prompt=prompt,donor_type=donor_note) for q,r in zip(ids,rows,strict=True)]


def gpu_setup(gpu):
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True).splitlines()
    current={int(a):int(b)*1024**2 for row in rows for a,b in [row.split(',')]}[int(gpu)]
    cap=min(70_000_000_000,80_000_000_000-current-2_000_000_000)
    if cap<28_000_000_000:raise RuntimeError(f'GPU {gpu} has insufficient memory headroom: {current}')
    print('physical GPU',gpu,'allocator cap',cap,'whole-card initial',current,flush=True)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',MIRAGE_MATTR_ALLOCATOR_BYTES=str(cap),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import torch
    torch.set_num_threads(1);assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(min(1.,cap/torch.cuda.get_device_properties(0).total_memory))


def run_core(model,gpu,phase):
    gpu_setup(gpu)
    import torch,numpy as np
    roster=read_json(ROOT/'head_rosters.json')[model]; man=load_frozen_manifest(model);cfg=man['cfg'];req={r['question_id']:r for r in read_jsonl(cfg['requests'])}; gold={r['question_id']:r['answer'] for r in read_jsonl(cfg['gold_manifest'])};hold=sorted(cfg['holdout_qids']);C=roster['C'];
    _,_,adapter,_=load_model_stack(model)
    if model=='qwen3vl':
        from verified_checkpoint import bind_qwen_checkpoint
        checkpoint=bind_qwen_checkpoint(adapter,cfg)
        if checkpoint:write_json(ROOT/'config'/'qwen_checkpoint_replica.json',checkpoint); print('Using hash-verified Qwen checkpoint replica',flush=True)
    e=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
    if model=='qwen3vl':
        from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear
        # Original E1 adapter did not linearize the Qwen vision convolution. Necessity and natural did.
        # Exact linear rewrite preserves the same convolution calculation; native replay also retained.
        patch_qwen_conv3d_to_linear(e.model)
    live=Live(model,man,e,roster)
    out=ROOT/'per_sample_results'/'core'/model;out.mkdir(parents=True,exist_ok=True)
    def size_order(ids):return sorted(ids,key=lambda q:(int(np.prod(req[q].get('image_grid_thw',[1,20,20]))),q))
    def save(name,group,arms,view='T',prompt='M',dview='X',dprompt='R',cap=16,batch=48,mean=None,random_qr=False,group_order=None,retain=None):
        # arms: (name, roster, kind, optional custom QR axes)
        folder=out/name;folder.mkdir(exist_ok=True); planned=[];ids=group_order or size_order(group);allowed=set(group); assert allowed<=set(ids)
        for st in range(0,len(ids),batch):
            qids=ids[st:st+batch];keep=[q for q in qids if q in allowed]
            if not keep:continue
            pp=folder/f'{st:05d}.jsonl';planned.append(str(pp));
            if pp.exists():
                existing=read_jsonl(pp); assert Counter((r['question_id'],r['condition_name']) for r in existing)==Counter((q,a[0]) for q in keep for a in arms);continue
            p=cfg['prompts'][prompt] if isinstance(prompt,str) else prompt
            dp=cfg['prompts'][dprompt] if isinstance(dprompt,str) else dprompt
            def execute(batch_ids):
                enc=live.encode(req,batch_ids,view,p); source=None
                with e.image_cache(max_entries=2):
                    if mean is not None:source=mean
                    elif any(h for _,h,_,_ in arms):source=live.capture(live.encode(req,batch_ids,dview,dp))
                    result=[]
                    for arm,heads,kind,override in arms:
                        rows,_,_=live.generate(enc,cap,donor=source,heads=heads,kind=kind,override=override)
                        result.extend(records(rows,batch_ids,req,gold,model,name,arm,view,heads,kind,prompt if isinstance(prompt,str) else prompt['suffix'],('assertion_mean' if mean is not None else f'{dview}/{dprompt}') if heads else 'none'))
                return result
            def retry(batch_ids):
                try:return execute(batch_ids)
                except torch.cuda.OutOfMemoryError:
                    if len(batch_ids)==1:raise
                torch.cuda.empty_cache(); mid=len(batch_ids)//2
                print(model,name,'OOM retry',len(batch_ids),flush=True)
                return retry(batch_ids[:mid])+retry(batch_ids[mid:])
            result=retry(qids)
            write_jsonl(pp,[r for r in result if r['question_id'] in allowed]);print(model,name,st+len(qids),len(ids),len(result),flush=True)
        write_json(folder/'done.json',{'experiment':name,'model':model,'qids':sorted(allowed),'arms':[a[0] for a in arms],'files':planned,'n_rows':len(allowed)*len(arms),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'physical_gpu':gpu,'phase':phase})
    try:
        sanity(live,req,hold,cfg)
        if phase=='sanity':return
        if model not in PRIMARY:
            # The final paper's extension cross-modal full-head comparison already contains C. Run the independent rank-four C version, using full cohort, plus the same original prompt.
            save('E1_extension',hold,[('native',[],None,None),('C_full',C,'full',None),('C_rank4',C,'r4',None)],cap=cfg['decoder']['max_new_tokens'],batch=32 if model=='gemma4_12b' else 48)
            return
        bs=48 if model=='qwen3vl' else 80
        if phase=='p0':
            save('E1_p0',hold,[('native',[],None,None),('C_rank4',C,'r4',None)],cap=16,batch=bs,group_order=hold)
        def e1_p1():
            arms=[('C_full',C,'full',None)]
            for seed in range(5):
                hs=roster['controls'][f'layer_{seed}']['heads']; arms.extend([(f'random_rank4_{seed}',hs,'r4',live.random_axes),(f'random_full_{seed}',hs,'full',None)])
            for seed,r in roster['disjoint'].items():
                if 'C' in r:arms.append((f'disjoint_{seed}_rank4',r['C'],'r4',None))
            save('E1_p1',hold,arms,cap=16,batch=bs,group_order=hold)
        e1_lock=None
        if phase=='p1_e1':
            e1_p1();return
        if phase=='p1':
            e1_lock=(ROOT/'logs'/f'core_{model}_e1_extra.lock').open('a')
            try:fcntl.flock(e1_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:pass
            else:
                e1_p1();e1_lock.close();e1_lock=None
        # S6 uses original captured assertion mean, with the original cohort frozen to clean rerun-confirmed members.
        design=read_json(roster['necessity']['design_path']); mean={int(l):t.to(e.device).float() for l,t in torch.load(roster['necessity']['mean_path'],map_location='cpu',weights_only=False).items()}
        assert all(h//live.hpl in mean for h in C)
        for p,prompt in [('ORIG','M'),('AUDIT','R')]:
            cohort=roster['necessity']['clean_qids'][p];batch=48 if model=='qwen3vl' else 96
            if phase=='p0':arms=[('clean_replay',[],None,None),('C_rank4',C,'r4',None)]
            else:
                arms=[('C_orth',C,'orth',None),('C_full',C,'full',None)]
                for s in range(5):
                    hs=roster['controls'][f'necessity_{s}']['heads'];u,_=np.linalg.qr(np.random.default_rng([s,1]).standard_normal((len(hs),live.dim,4)));override={h:torch.as_tensor(x.astype(np.float32),device=e.device) for h,x in zip(hs,u)};arms.append((f'random_rank4_{s}',hs,'r4',override))
                if p=='ORIG':
                    for s,r in roster['disjoint'].items():
                        if 'C' not in r:continue
                        missing={h//live.hpl for h in r['C']}-mean.keys()
                        if missing:
                            # Same original donor pool and same capture order; recover only unavailable layer means.
                            from run_d import Experiment, capture_bank, bank_mean
                            exp=Experiment(e,(*live.switch[:1],live.hpl,live.switch[1].numpy(),live.switch[2].numpy(),live.switch[3]),live.single_none)
                            mean.update(bank_mean(exp,capture_bank(exp,req,design['mean_source_qids'],'T',cfg['prompts']['M'],batch,sorted(missing),'E8 missing mean layers')))
                        arms.append((f'disjoint_{s}_rank4',r['C'],'r4',None))
            save(f'E2_{p}_{phase}',cohort,arms,prompt=prompt,mean=mean,cap=cfg['decoder']['max_new_tokens'],batch=batch,group_order=size_order(design['cohorts'][p]))
        if phase!='p1':return
        # Exact n=300 natural prompt cohort and historical donor types.
        natids=sorted({r['question_id'] for r in read_jsonl(NAT_BASE/f'natprompt_scored_{model}.jsonl') if r['condition_name']=='T_nat'});assert len(natids)==300
        save('E7_nat',natids,[('native',[],None,None),('C_rank4',C,'r4',None),('C_full',C,'full',None)],prompt=NAT_PROMPT,cap=20,batch=48 if model=='qwen3vl' else 72)
        save('E7_nat_textdonor',natids,[('C_full',C,'full',None)],prompt=NAT_PROMPT,dprompt=NAT_PROMPT,cap=20,batch=48 if model=='qwen3vl' else 72)
        save('E7_unc',natids,[('native',[],None,None),('C_rank4',C,'r4',None)],prompt=UNC_PROMPT,cap=256,batch=32 if model=='qwen3vl' else 48)
        # Original D2 chosen archived abstentions and unlike donor mapping; no new donor-selection.
        d=read_json(OLD_D2/f'generation_{model}_all.json')['tasks']['D2'];qids=d['archived_abstentions'];assert len(qids)==(179 if model=='qwen3vl' else 255)
        from run_d import Experiment,capture_bank,bank_mean,bank_slice
        exp=Experiment(e,(*live.switch[:1],live.hpl,live.switch[1].numpy(),live.switch[2].numpy(),live.switch[3]),live.single_none)
        batch=48 if model=='qwen3vl' else 64;layers=sorted({h//live.hpl for h in C})
        uncmean=bank_mean(exp,capture_bank(exp,req,d['mean_source_qids'],'T',UNC_PROMPT,batch,layers,'E7 UNC mean donors'))
        bank=capture_bank(exp,req,qids+list(d['unlike_donors'].values()),'O',UNC_PROMPT,batch,layers,'E7 UNC O donors')
        folder=out/'E7_unc_necessity';folder.mkdir(exist_ok=True);files=[]
        for st in range(0,len(qids),batch):
            ids=size_order(qids)[st:st+batch];pp=folder/f'{st:05d}.jsonl';files.append(str(pp));
            if pp.exists():continue
            enc=live.encode(req,ids,'T',UNC_PROMPT);paired=bank_slice(exp,bank,ids,layers);unrel=bank_slice(exp,bank,[d['unlike_donors'][q] for q in ids],layers)
            def batchdict(value):
                state=torch.zeros((len(ids),e.n_layers,e.heads_per_layer,e.head_dim),device=e.device,dtype=torch.bfloat16)
                for l,t in value.items():state[:,l]=t
                return state
            plan=[('clean',[],None,None,None),('paired_C_rank4',C,'r4',batchdict(paired),None),('paired_C_orth',C,'orth',batchdict(paired),None),('paired_C_full',C,'full',batchdict(paired),None),('unrelated_C_rank4',C,'r4',batchdict(unrel),None),('mean_C_rank4',C,'r4',uncmean,None)]
            for seed in range(5):
                hs=roster['controls'][f'necessity_{seed}']['heads'];u,_=np.linalg.qr(np.random.default_rng([seed,1]).standard_normal((len(hs),live.dim,4)));qr={h:torch.as_tensor(x.astype(np.float32),device=e.device) for h,x in zip(hs,u)}; plan.extend([(f'paired_random_rank4_{seed}',hs,'r4',batchdict(paired),qr),(f'unrelated_random_rank4_{seed}',hs,'r4',batchdict(unrel),qr)])
            result=[]
            with e.image_cache(max_entries=1):
                for arm,hs,kind,donor,override in plan:
                    gen,_,_=live.generate(enc,256,donor=donor,heads=hs,kind=kind,override=override);result.extend(records(gen,ids,req,gold,model,'E7_unc_necessity',arm,'T',hs,kind,'unc',arm.split('_')[0]))
            write_jsonl(pp,result);print(model,'E7 unc necessity',st+len(ids),len(qids),flush=True)
        write_json(folder/'done.json',{'experiment':'E7_unc_necessity','model':model,'qids':sorted(qids),'arms':['clean','paired_C_rank4','paired_C_orth','paired_C_full','unrelated_C_rank4','mean_C_rank4']+[f'{prefix}_random_rank4_{seed}' for seed in range(5) for prefix in ('paired','unrelated')],'files':files,'n_rows':len(qids)*16,'peak_reserved_bytes':torch.cuda.max_memory_reserved()})
        if e1_lock is not None:
            fcntl.flock(e1_lock,fcntl.LOCK_EX);e1_p1();e1_lock.close()
    finally:
        e.close(); torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--model',choices=MODELS);p.add_argument('--gpu');p.add_argument('--phase',choices=['sanity','p0','p1','p1_e1','extension'],default='p0');a=p.parse_args()
    if a.action=='prepare':prepare();return
    lock_name=f'core_{a.model}_e1_extra.lock' if a.phase=='p1_e1' else f'core_{a.model}.lock'
    with (ROOT/'logs'/lock_name).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);run_core(a.model,a.gpu,a.phase)
if __name__=='__main__':main()
