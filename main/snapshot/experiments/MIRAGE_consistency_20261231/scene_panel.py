from pathlib import Path
import sys, time, hashlib
base=Path('@ROOT@')
sys.path.insert(0,str(base/'experiments/intersection_circuit_validation/scripts'))
import core_runner as core
m,gpu,part,total=sys.argv[1:]
gpu,part,total=map(int,(gpu,part,total))
core.gpu_setup(gpu)
import torch, numpy as np
from run_exp4_6_gaps import device_peaks
from run_h5_scene_counterfactual import load_mid_readouts, patch_qwen_conv3d_to_linear
folder=Path.cwd()/'per_sample_results/core'/m/'scene'
folder.mkdir(parents=True,exist_ok=True)
def run():
    roster=core.read_json(core.ROOT/'head_rosters.json')[m]
    man=core.load_frozen_manifest(m)
    cfg=man['cfg']
    req={r['question_id']:r for r in core.read_jsonl(cfg['requests'])}
    sham={r['question_id']:r for r in core.read_jsonl(base/'MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl')}
    gold={r['question_id']:r['answer'] for r in core.read_jsonl(cfg['gold_manifest'])}
    hold=sorted(cfg['holdout_qids'])
    size=48 if m=='qwen3vl' else 80
    design=core.read_json(base/'experiments/MIRAGE_v13_blackbox_scene/design_2000.json')['rows']
    control=core.read_json(base/f'experiments/MIRAGE_v13_blackbox_replacement_mediation/config/{m}.json')['arms']['E6']
    for q in hold:
        req[q]['paths'].update(design[q]['images'])
        req[q]['paths']['S']=sham[q]['paths']['S']
        for view in ('T_graynoise','S_graynoise','S_meanfill'):
            req[q]['paths'][view]=str(base/f'MIRAGE_ACL_v29_full2000/s1_nonblack/imgs/{view}/{q}.png')
    _,_,adapter,_=core.load_model_stack(m)
    if m=='qwen3vl':
        from verified_checkpoint import bind_qwen_checkpoint
        bind_qwen_checkpoint(adapter,cfg)
    e=adapter.OneVisionAdapter.from_pretrained(cfg['model'],'cuda:0',torch.bfloat16,cfg['decoder']['attention_backend'])
    try:
        if m=='qwen3vl':patch_qwen_conv3d_to_linear(e.model)
        live=core.Live(m,man,e,roster)
        layer,md,(mu,sd,w,b)=load_mid_readouts(m,man)
        arms={}
        for k,v in control.items():
            if k!='C_r4' and not k.startswith('random_'):continue
            heads=v['heads']
            axes=live.random_axes if k.startswith('random_') else live.axes
            assert hashlib.sha256(np.stack([axes[h].cpu().numpy() for h in heads]).tobytes()).hexdigest()==v['basis_hash']
            arms[k]=(heads,axes)
        assert len(arms)==6
        for start in range(part*size,2000,total*size):
            path=folder/f'{start:05d}.jsonl'
            if path.exists():continue
            ids=hold[start:start+size]
            t=time.time()
            result=[]
            def native(view,name=None):
                enc=live.encode(req,ids,view,cfg['prompts']['M'])
                box={}
                def hook(_,a,out):
                    if not box:
                        x=out[0] if isinstance(out,tuple) else out
                        box['state']=x[:,-1].float().cpu().numpy()
                h=e.layers[layer].register_forward_hook(hook)
                try:rows,states,logits=live.generate(enc,16,capture=True)
                finally:h.remove()
                vec=box['state']
                for i,r in enumerate(rows):
                    r['s_MD']=float(vec[i]@md)
                    r['s_LR']=float(((vec[i]-mu)/sd)@w+b)
                    r['max_probability']=float(logits[i].float().softmax(-1).max())
                condition='O' if view.startswith('O') else ('X' if view=='X' else 'T')
                result.extend(core.records(rows,ids,req,gold,m,'scene',name or view,condition,[],None,'M','none'))
                return enc,states
            with e.image_cache(max_entries=2):
                ea,a=native('T','A')
                eb,bstate=native('B_unrelated_real_bg_blackbox','B')
                assert torch.equal(ea['input_ids'],eb['input_ids'])
                for name,(heads,axes) in arms.items():
                    for direction,enc,donor in [('block',eb,a),('rescue',ea,bstate)]:
                        rows,_,_=live.generate(enc,16,donor=donor,heads=heads,kind='r4',override=axes)
                        result.extend(core.records(rows,ids,req,gold,m,'scene',name+'_'+direction,'T',heads,'r4','M',direction))
                for view in ['O','X','S','A_orig_bg_meanfill','B_unrelated_real_bg','E_clean_blur64_meanfill','E_clean_blur64_blackbox','F_100_graybg_meanfill','O_clean_blur64_intact','O_bg100','T_bg100','T_graynoise','S_graynoise','S_meanfill']:
                    native(view)
            assert len(result)==28*len(ids)
            tmp=path.with_suffix('.tmp')
            core.write_jsonl(tmp,result)
            tmp.replace(path)
            print(m,start,len(ids),'elapsed',round(time.time()-t,1),flush=True)
    finally:e.close()
with device_peaks([gpu],folder/f'peak{part}.json'):run()
