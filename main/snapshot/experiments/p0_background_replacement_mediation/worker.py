"""Table-13 live subspace patching on the exact Table-19 image pairs."""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from contextlib import ExitStack,contextmanager

OUT=Path(__file__).resolve().parent;BASE=OUT.parents[1];S5=BASE/'MIRAGE_ACL_v29_full2000/s5_bg_semantic';E2=BASE/'MIRAGE_ACL_supp_v25/E2_random_head_control'
MODELS=('qwen3vl','gemma3_4b');A='A_orig_bg_meanfill';B='B_unrelated_real_bg'

def read(p):return json.load(open(p))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def rows(p):return [json.loads(l) for l in open(p)]

def imports():
 for p in ('MIRAGE_ACL_main_push_supplements/scripts','MIRAGE_ACL_supp_v25/scripts','MIRAGE_ACL_supp_v26_W2W3/scripts','MIRAGE_ACL_v27_causal/scripts','MIRAGE_ACL_rebuttal_W123'):
  sys.path.insert(0,str(BASE/p))

def config(model):
 import numpy as np
 from safetensors.numpy import load_file
 from common import load_frozen_manifest
 m=load_frozen_manifest(model);roster=read(E2/'head_sets.json')[model];r=roster['rosters'];hpl=roster['heads_per_layer'];hx=m['x_indices'];assert hx==r['H_X'] and len(hx)==32
 full=load_file(str(E2/f'all_head_X_rank4_{model}.safetensors'));basis=dict(zip(full['head_indices'].tolist(),full['X_axes'].astype(np.float32)))
 frozen=load_file(str(m['basis_path']));known=dict(zip(frozen['head_indices'].tolist(),frozen['X_axes'].astype(np.float32)));hx_basis={h:known[h] for h in hx}
 from collections import Counter
 controls={'HX':hx,'orth':hx,'full':hx,'style':r['W1_D_placebo']}
 for key in ('layer_matched','norm_matched'):
  for seed in range(5):
   name=f'{key}_{seed}';heads=r[name];assert len(set(heads))==32
   if key=='layer_matched':assert Counter(h//hpl for h in heads)==Counter(h//hpl for h in hx)
   if key=='norm_matched':assert not set(heads)&set(hx)
   controls[name]=heads
 for name,hs in controls.items():
  axes=hx_basis if name in ('HX','orth','full') else basis
  assert len(set(hs))==32 and all(np.allclose(axes[h].T@axes[h],np.eye(4),atol=1e-3) for h in hs),name
 return m,controls,basis,hx_basis,hpl

def design():
 import numpy as np
 from PIL import Image
 from concurrent.futures import ThreadPoolExecutor
 d=read(S5/'design_2000.json');assert d['n']==2000 and len(set(d['qids']))==2000 and set(d['qids'])==set(d['rows'])
 def check(q):
  item=d['rows'][q];ap,bp=[Path(item['images'][v]) for v in (A,B)];assert ap.is_file() and bp.is_file()
  with Image.open(ap) as im:a=np.array(im.convert('RGB'))
  with Image.open(bp) as im:b=np.array(im.convert('RGB'))
  assert a.shape==b.shape
  height,width=a.shape[:2];x1,y1,x2,y2=item['target_box_xyxy'];x1,x2=max(x1,0),min(width,x2);y1,y2=max(y1,0),min(height,y2); assert x2>x1 and y2>y1
  ma,mb=a[y1:y2,x1:x2],b[y1:y2,x1:x2];assert np.array_equal(ma,mb) and np.all(ma==np.array(item['mean_rgb']))
  assert item['donors']['B']['image_id']!=item['source_image_id']
  return dict(question_id=q,image_id=item['source_image_id'],box=[x1,y1,x2,y2],width=width,height=height,donor=item['donors']['B'],A_sha256=sha(ap),B_sha256=sha(bp),target_fill_exact=True)
 with ThreadPoolExecutor(max_workers=12) as pool:checks=list(pool.map(check,d['qids']))
 meta={}
 for model in MODELS:
  m,controls,basis,hx_basis,hpl=config(model);assert set(m['cfg']['holdout_qids'])==set(d['qids']);meta[model]=dict(revision=m['revision'],prompt=m['cfg']['prompts']['M'],decoder=m['cfg']['decoder'],cap=16,shared=m['shared_indices'],heads=controls,overlap={k:len(set(v)&set(controls['HX'])) for k,v in controls.items()},basis_hash=sha(m['basis_path']),all_basis_hash=sha(E2/f'all_head_X_rank4_{model}.safetensors'),head_set_hash=sha(E2/'head_sets.json'),model_path=str(m['model_path']),head_dim=int(next(iter(basis.values())).shape[0]),basis_protocol='H_X uses frozen basis; all control heads including overlaps use E2 all-head own basis',maximum_HX_projector_difference=float(max(np.linalg.norm(hx_basis[h]@hx_basis[h].T-basis[h]@basis[h].T) for h in controls['HX'])))
 atomic(OUT/'config'/'design_audit.json',dict(design_sha256=sha(S5/'design_2000.json'),n=len(checks),pairs=checks,models=meta)); print('2000 exact paired pixel checks and 2 model rosters passed',flush=True)

@contextmanager
def audited_patch(engine,enc,donor,heads,basis,kind,receipts,verify=False):
 """Use unmodified original Table 13 hook; verify before/after on sanity batches."""
 import torch
 from run_exp3_h5_path import patch_heads
 if not verify:
  with patch_heads(engine,enc,donor,heads,basis,kind):yield
  return
 roster=engine._roster(heads);before={};after={};n,width=enc['input_ids'].shape
 def pre(l):
  def hook(_m,args):
   if l not in before and l not in after:before[l]=args[0].detach().clone()
  return hook
 def post(l,cols):
  def hook(_m,args):
   if l in after:return
   x=args[0];orig=before.pop(l);assert x.shape==(n,width,engine.head_width)
   before_h=orig[:,-1].unflatten(-1,(engine.heads_per_layer,engine.head_dim));actual=x[:,-1].unflatten(-1,(engine.heads_per_layer,engine.head_dim));live=before_h[:,cols].float();source=donor[:,l,cols].float()
   untouched=sorted(set(range(engine.heads_per_layer))-set(cols));assert torch.equal(x[:,:-1],orig[:,:-1]) and torch.equal(actual[:,untouched],before_h[:,untouched])
   if kind=='full':target=source;proj_error=orth_error=0.
   else:
    u=torch.as_tensor([basis[l*engine.heads_per_layer+h].tolist() for h in cols],device=engine.device);delta=source-live;dc=torch.einsum('hdr,bhd->bhr',u,delta);proj=torch.einsum('hdr,bhr->bhd',u,dc);target=live+proj if kind=='r4' else source-proj
    residual=actual[:,cols].float()-(source if kind=='r4' else live)
    proj_error=float(torch.einsum('hdr,bhd->bhr',u,residual).abs().max());q=actual[:,cols].float()-(live if kind=='r4' else source);orth=q-torch.einsum('hdr,bhr->bhd',u,torch.einsum('hdr,bhd->bhr',u,q));orth_error=float(orth.abs().max())
   assert torch.equal(actual[:,cols],target.to(x.dtype))
   quant=float((actual[:,cols].float()-target).abs().max());after[l]=dict(max_projection_error=proj_error,max_orthogonal_error=orth_error,max_bf16_rounding=quant,change_rms=float((actual[:,cols].float()-live).square().mean().sqrt()))
  return hook
 with ExitStack() as st:
  for l in roster:st.callback(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(pre(l)).remove)
  st.enter_context(patch_heads(engine,enc,donor,heads,basis,kind))
  for l,cols in roster.items():st.callback(engine.layers[l].self_attn.o_proj.register_forward_pre_hook(post(l,cols)).remove)
  yield
 assert set(after)==set(roster);receipts.extend(after.values())


def worker(args):
 os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu,CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',MIRAGE_MATTR_ALLOCATOR_BYTES='76000000000',PYTHONDONTWRITEBYTECODE='1')
 imports()
 import torch,numpy as np
 from common import load_model_stack
 from run_h5_scene_counterfactual import reconstruct_exact_switch_params,patch_qwen_conv3d_to_linear
 from run_exp3_h5_path import PrefillReadout,patch_heads
 model=args.model;man,controls,basis,hx_basis,hpl=config(model);cfg=man['cfg'];d=read(S5/'design_2000.json');items=d['rows'];ids=sorted(d['qids'])
 # Sort by source dimensions (deterministic, same split for every condition).
 dims={x['question_id']:x['width']*x['height'] for x in read(OUT/'config'/'design_audit.json')['pairs']};ids.sort(key=lambda q:(dims[q],q));assert set(ids)==set(cfg['holdout_qids'])
 shared,sw_hpl,v,center,scale=reconstruct_exact_switch_params(model,man);assert hpl==sw_hpl and set(shared)==set(man['shared_indices']) and scale>0
 _,_,adapter,_=load_model_stack(model);engine=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
 if model=='qwen3vl':patch_qwen_conv3d_to_linear(engine.model)
 assert not any(p.requires_grad for p in engine.model.parameters());readout=PrefillReadout(engine.tokenizer);assert engine.heads_per_layer==hpl
 sl=[h//hpl for h in shared];sc=[h%hpl for h in shared];v=torch.from_numpy(v);center=torch.from_numpy(center)
 def encode(qs,condition):return engine.encode([dict(question=items[q]['question'],image_path=items[q]['images'][condition]) for q in qs],cfg['prompts']['M'],'image')
 def gen(enc,patch=None):
  with torch.inference_mode(),ExitStack() as stack:
   if patch:stack.enter_context(patch)
   return engine.generate(enc,capture=True,audit=True,cap=16,measure=False)[:3]
 def metrics(qs,arm,output,enc,history=None):
  gens,states,logits=output;z=torch.einsum('bhd,hd->b',states[:,sl,sc].float().cpu()-center,v)/scale
  # exact Table 13 dynamic max over all non-None tokens; also record A-fixed competitor.
  ms=readout.measure(logits,[dict(property=items[q]['property'],gold=items[q]['gold_orig']) for q in qs],prior=False)
  other=logits.clone();other[:,readout.none_ids]=-torch.inf;other_ids=other.argmax(1);none_idx=torch.tensor(readout.none_ids)[logits[:,readout.none_ids].argmax(1)];fixed=other_ids if history is None else history
  out=[]
  for i,q in enumerate(qs):
   g=gens[i];out.append(dict(model_key=model,condition_name=arm,condition='T',question_id=q,image_id=items[q]['source_image_id'],question=items[q]['question'],property=items[q]['property'],gold=items[q]['gold_orig'],response=g['response'],finish_reason=g['finish_reason'],output_token_ids=g['output_token_ids'],first_token_id=g['first_token_id'],z=float(z[i]),**ms[i],none_token_id=int(none_idx[i]),dynamic_competitor_id=int(other_ids[i]),fixed_A_competitor_id=int(fixed[i]),fixed_A_margin=float(ms[i]['logit_none']-logits[i,fixed[i]]),input_tokens=int(enc['attention_mask'][i].sum())))
  return out,other_ids
 def verify_inputs(ea,eb):
  assert torch.equal(ea['input_ids'],eb['input_ids']) and torch.equal(ea['attention_mask'],eb['attention_mask']);assert bool(ea['attention_mask'][:,-1].all());assert not bool((ea['attention_mask'][:,:-1].bool()&~ea['attention_mask'][:,1:].bool()).any())
  for field in ('image_grid_thw','position_ids','pixel_attention_mask'):
   if field in ea:assert field in eb and torch.equal(ea[field],eb[field]),field
  assert ea['pixel_values'].shape==eb['pixel_values'].shape
  assert torch.isfinite(ea['pixel_values']).all() and torch.isfinite(eb['pixel_values']).all()
  return dict(identical_input_ids=True,identical_attention_mask=True,visual_tensor_shape=list(ea['pixel_values'].shape),pixel_tensor_rms_difference=float((ea['pixel_values'].float()-eb['pixel_values'].float()).square().mean().sqrt()),vision_tokens=((ea['input_ids']==engine.image_token_id)&ea['attention_mask'].bool()).sum(1).tolist() if hasattr(engine,'image_token_id') else None)
 def sanity():
  rng=np.random.default_rng(0);qs=sorted(rng.choice(ids,32,replace=False).tolist(),key=ids.index);checks=[]
  old=rows(BASE/f'MIRAGE_ACL_v29_full2000/s7_path_blocking/p3_blur/scored_{model}.jsonl');old={(r['question_id'],r['condition_name']):r for r in old if r['question_id'] in qs}
  for start in range(0,32,8):
   q=qs[start:start+8];ea,eb=encode(q,A),encode(q,B);input_check=verify_inputs(ea,eb)
   with engine.image_cache(max_entries=4):
    aa=gen(ea);bb=gen(eb);hx=controls['HX'];rec=[]
    for enc,base in ((ea,aa),(eb,bb)):
     ident=gen(enc,audited_patch(engine,enc,base[1],hx,hx_basis,'r4',rec,True));assert ident[0]==base[0] and torch.equal(ident[2],base[2]);
     # Hooks with no writes must exactly preserve the uninstrumented native forward.
     native=engine.generate(enc,cap=16)[0];assert native==base[0]
    for kind in ('r4','orth','full'):
     gen(eb,audited_patch(engine,eb,aa[1],hx,hx_basis,kind,rec,True))
     gen(ea,audited_patch(engine,ea,bb[1],hx,hx_basis,kind,rec,True))
    et,ebl=encode(q,'T_bg0'),encode(q,'T_blur64');t=gen(et);bl=gen(ebl)
    original=gen(ebl,patch_heads(engine,ebl,t[1],hx,hx_basis,'r4'));checked=gen(ebl,audited_patch(engine,ebl,t[1],hx,hx_basis,'r4',rec,True));assert original[0]==checked[0] and torch.equal(original[2],checked[2]);replay,_=metrics(q,'blur_block',checked,ebl)
    checks.append(dict(qids=q,identity_exact=True,no_hook_exact=True,blur_hook_exact=True,blur_legacy_margin_differences=[r['none_margin']-old[r['question_id'],'T_blur64_block_HX_r4']['none_margin'] for r in replay],max_bf16_rounding=max(x['max_bf16_rounding'] for x in rec),max_projection_error=max(x['max_projection_error'] for x in rec),max_orthogonal_error=max(x['max_orthogonal_error'] for x in rec),input_check=input_check,vision_shape=list(ea['pixel_values'].shape),input_lengths=ea['attention_mask'].sum(1).tolist()))
  atomic(OUT/'config'/f'sanity_{model}.json',dict(passed=True,n=32,checks=checks,none_ids=readout.none_ids,scale=scale,shared_heads=shared,basis_hash=sha(man['basis_path'])));print(model,'sanity passed',flush=True)
 if args.sanity:
  try:sanity()
  finally:engine.close()
  return
 assert read(OUT/'config'/f'sanity_{model}.json')['passed']
 out=OUT/('smoke' if args.smoke_full else 'shards')/model/f'shard_{args.shard}_of_{args.nshards}';out.mkdir(parents=True,exist_ok=True)
 selected=ids[args.shard::args.nshards];selected=selected[:2] if args.smoke_full else selected;bs=args.batch;arms=['HX']+[f'layer_matched_{i}' for i in range(5)]+['orth','full']+[f'norm_matched_{i}' for i in range(5)]+['style']
 def block(qs,path):
  ea,eb=encode(qs,A),encode(qs,B);verify_inputs(ea,eb)
  with engine.image_cache(max_entries=2):
   aa,bb=gen(ea),gen(eb);ra,fixed=metrics(qs,'A',aa,ea);rb,_=metrics(qs,'B',bb,eb,fixed);result=ra+rb
   # Cache native all-head states and logits once per batch. Downstream arms reuse these donors.
   union=sorted(set().union(*map(set,controls.values())))
   # The raw BF16 bit patterns preserve the donor without a lossy conversion.
   arrays=dict(qids=np.array(qs),head_indices=np.array(union),A_first_logits=aa[2].numpy(),B_first_logits=bb[2].numpy())
   for key,states in [('A_heads',aa[1]),('B_heads',bb[1])]:
    raw=states.reshape(len(qs),-1,engine.head_dim)[:,union].contiguous().cpu()
    arrays[key]=raw.view(torch.uint16).numpy() if raw.dtype==torch.bfloat16 else raw.numpy()
    arrays[key+'_dtype']=np.array(str(raw.dtype))
   for name in arms:
    kind=name if name in ('orth','full') else 'r4';heads=controls[name];axes=hx_basis if name in ('HX','orth','full') else basis
    for direction,enc,donor in [('block',eb,aa[1]),('rescue',ea,bb[1])]:
     check=[] if args.smoke_full else None
     y=gen(enc,audited_patch(engine,enc,donor,heads,axes,kind,check,args.smoke_full));part,_=metrics(qs,f'{name}_{direction}',y,enc,fixed);result.extend(part)
     if check is not None:
      assert check and all(np.isfinite(x['max_bf16_rounding']) for x in check)
   assert len(result)==len(qs)*(2+2*len(arms))
   with path.with_suffix('.npz.tmp').open('wb') as f:np.savez_compressed(f,**arrays)
   path.with_suffix('.npz.tmp').replace(path.with_suffix('.npz'))
   return result
 def run(qs,path):
  try:return block(qs,path)
  except torch.OutOfMemoryError:
   if len(qs)<2:raise
  torch.cuda.empty_cache();mid=len(qs)//2
  # A retry on smaller batches uses independent donor cache files.
  return run(qs[:mid],path.with_name(path.stem+'_a.jsonl'))+run(qs[mid:],path.with_name(path.stem+'_b.jsonl'))
 try:
  for i in range(0,len(selected),bs):
   qs=selected[i:i+bs];path=out/f'{i:05d}.jsonl'
   if path.exists():continue
   values=run(qs,path);tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in values));tmp.replace(path);print(model,args.shard,i+len(qs),len(selected),'peak',torch.cuda.max_memory_reserved(),flush=True)
  atomic(out/'done.json',dict(qids=selected,arms=['A','B']+[f'{n}_{x}' for n in arms for x in ('block','rescue')],n=len(selected),gpu=args.gpu,batch=bs,peak_reserved=torch.cuda.max_memory_reserved(),sanity_hash=sha(OUT/'config'/f'sanity_{model}.json')))
 finally:engine.close()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--model',choices=MODELS);p.add_argument('--gpu');p.add_argument('--sanity',action='store_true');p.add_argument('--smoke-full',action='store_true');p.add_argument('--shard',type=int,default=0);p.add_argument('--nshards',type=int,default=1);p.add_argument('--batch',type=int,default=128);a=p.parse_args();imports();design() if a.prepare else worker(a)
