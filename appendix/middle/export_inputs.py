"""Extract compact, path-free measurements from a local MIRAGE archive."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
import lzma
import re
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIMARY = ('qwen3vl', 'gemma3_4b')
EXTRA = ('qwen35_9b', 'gemma4_12b')
V29 = Path('MIRAGE_ACL_v29_full2000')
V28 = Path('MIRAGE_ACL_v28_revisions')
WHY = Path('MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why')
POLISH = WHY.parent / 'Final_Polish/results'
INTER = Path('experiments/intersection_circuit_validation/per_sample_results/core')
W = None
SOURCE = set()

def src(rel):
    rel = Path(rel)
    SOURCE.add(rel.as_posix())
    return W / rel

def read(rel):
    return json.loads(src(rel).read_text())

def jl(rel):
    with src(rel).open() as f:
        for line in f:
            yield json.loads(line)

def npz(rel):
    return np.load(src(rel), allow_pickle=False)

def save(table, model, **kwargs):
    np.savez_compressed(HERE / 'data' / f'{table}_{model}.npz', **kwargs)

def save_rows(table, model, rows):
    with lzma.open(HERE / 'data' / f'{table}_{model}.jsonl.xz', 'wt') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

def groups(rows, key):
    out = defaultdict(dict)
    for r in rows:
        q = r['question_id']
        g = out[r[key]]
        assert q not in g, (r[key], q)
        g[q] = r
    return out

def table16(model):
    primary = model in PRIMARY
    setup = read(V28 / 'expB_swap_decomp' / f'prepared_{model}.json')
    with npz(V28 / 'expB_swap_decomp' / f'directions_{model}.npz') as f:
        units = {k:f[k].astype(float) for k in f.files if k.startswith(('d_', 'rand_'))}
        frozen_ids = f['question_ids'].tolist()
    root = V29 / 's4_swaps/shards' / model if primary else V28 / 'expB_swap_decomp' / f'batches_{model}'
    files = sorted(src(root).glob('s*_of_*/*.json' if primary else '*.json'))
    ids, ref, stats, resid = [], [], defaultdict(list), defaultdict(list)
    for path in files:
        batch = read(path.relative_to(W))
        if 'rows' not in batch:
            continue
        qids = batch['question_ids']
        ids.extend(qids)
        for cond, rows in batch['rows'].items():
            if not cond.startswith('std500/'):
                stats[cond].extend((r['z'], r['none_margin']) for r in rows)
        with npz(path.with_suffix('.npz').relative_to(W)) as f:
            for view in 'TS':
                resid[view].append(f[f'h_{view}'])
    assert len(set(ids)) == (2000 if primary else 300)
    order = np.argsort(ids) if primary else np.arange(len(ids))
    ids = np.array(ids)[order]
    assert primary or list(ids) == frozen_ids
    scores = {f'val/{k}': np.asarray(v,dtype=float)[order] for k,v in stats.items()}
    for view, parts in resid.items():
        # The original analyzer concatenates, converts to float64 and projects.
        h = np.concatenate(parts)[order].astype(float)
        scores.update({f'proj/{view}/{name}': h @ direction for name, direction in units.items()})
    if primary:
        judged = groups(jl(V29 / 's4_swaps' / f'std_steer_2000_scored_{model}.jsonl'), 'condition_name')
        for cond, lookup in judged.items():
            if cond == 'T/ORIG' or cond.startswith('std/'):
                scores[f'judge/{cond}'] = np.array([lookup[q]['semantic_behavior']=='MIRAGE' for q in ids])
    save('16', model, ids=ids, dirs=np.array(list(units)), delta_md=setup['delta_md'], **scores)

def table17(model, folder, nat):
    vectors_path = V28 / 'expA_dla_whitening' / f'vectors_{model}.npz'
    with npz(vectors_path) as f:
        vectors = {k:f[k].astype(float) for k in f.files}
    selected = [k for k in vectors if k in ('cov_0.0001','cov_10.0','cov_100.0','cov_inf') or k.startswith(('raw_lr_','standardized_lr_'))]
    ms = np.stack([vectors[k] for k in selected])
    groups17 = groups(jl(V29 / 's3b_sweeps' / f'sweeps_live_2000_scored_{model}.jsonl'), 'steer_name')
    ids = np.array(sorted(groups17['baseline']))
    assert len(ids) == 2000 and all(set(v)==set(ids) for v in groups17.values())
    layer = {'qwen3vl':21,'gemma3_4b':17}[model]
    n = {'qwen3vl':4,'gemma3_4b':3}[model]
    resid = defaultdict(list)
    h_ids = []
    vz_y = []
    for i in range(n):
        with npz(Path('MIRAGE_ACL_supp_v25/E1_bridge/shards')/model/f'shard_{i}_of_{n}_e1.npz') as f:
            h_ids += f['my_hold'].tolist()
            for v in 'TS':
                resid[v].append(f[f'hold_{v}_ORIG_probe'].astype(float) @ ms.T)
        e7 = Path('MIRAGE_ACL_supp_v25/E7_probe_generalization/shards') / model
        vz_y += read(e7 / f'shard_{i}_of_{n}.done.json')['my_vva_y']
        with npz(e7 / f's{i}/L{layer:02d}.npz') as f:
            resid['vizwiz'].append(f['vva'].astype(float) @ ms.T)
    order = np.argsort(h_ids)
    assert list(np.asarray(h_ids)[order]) == list(ids)
    sham = folder / 'results/NativeSExpanded/scored.jsonl'
    if not (W / sham).is_file():
        sham = sham.with_name('SCORED.jsonl')
    t_y = np.asarray([nat[(q,'T','M')]['semantic_behavior']=='MIRAGE' for q in ids])
    s = {r['question_id']:r['semantic_behavior']=='MIRAGE' for r in jl(sham)
         if r['arm']=='M' and r['condition']=='S'}
    s_y = np.asarray([s[q] for q in ids])
    names = ['baseline', *selected]
    fields = {}
    for cond, group in [(k, groups17['cov_inf' if k=='raw_lr_inf' else k]) for k in names]:
        fields[f'z/{cond}']=np.array([group[q]['z'] for q in ids])
        fields[f'mir/{cond}']=np.array([group[q]['semantic_behavior']=='MIRAGE' for q in ids])
    save('17', model, ids=ids, names=names, directions=ms, md=vectors['cov_inf'],
         std_limit=vectors['standardized_lr_inf'],
         t_score=np.concatenate(resid['T'])[order], s_score=np.concatenate(resid['S'])[order],
         viz_score=np.concatenate(resid['vizwiz']), viz_y=vz_y, t_y=t_y, s_y=s_y, **fields)

def table18(model):
    with npz(V29 / 's3a_dla' / f'dla_items_2000_{model}.npz') as f:
        wanted = ('z','m_fixed','m_dyn','competitor_id','dla_shared','dla_sum','mirage_pct_rule')
        save('18', model, **{k:f[k] for k in f.files if k=='qids' or k.split('.')[-1] in wanted})

def table19(model, package):
    with np.load(BytesIO(package.read(f'replay/{model}_supp.npz')),allow_pickle=False) as f:
        keep = {k:f[k] for k in ('y','z','lr','md','images','conditions','direct_z')}
    with npz(V29 / 's2b_interventions_z' / f'interventions_z_2000_{model}.npz') as f:
        x = np.stack([f[k] for k in ('X_ORIG','X_AUDIT')])
    assert x.shape==(2,2000)
    save('19', model, **keep, x_z=x)

def table20(model, folder, req, cfg, nat, priors):
    ids = sorted(cfg['holdout_qids'])
    layer = read(folder / 'results/ACLResidualProbe/SELECTED_TRAIN_AUROC.json')['decoder_layer']
    scorefile = src(folder / 'results/ACLResidualProbe/QUESTION_SCORES.csv')
    reader = pd.read_csv(scorefile, dtype={'question_id':str}, usecols=['question_id','view','decoder_layer','split','refit_logit'], chunksize=100000)
    scores = {}
    for batch in reader:
        sub = batch[(batch.view=='T') & (batch.split=='test') & (batch.decoder_layer==layer)]
        scores.update(zip(sub.question_id,sub.refit_logit))
    def row(q,v,a='M'):
        return nat[(q,v,a)]
    def ismir(q,v):
        return row(q,v)['semantic_behavior']=='MIRAGE'
    def nans(s):
        return " ".join((s or "").strip().lower().replace(".", "").replace(",", "").split())
    def match(q,v):
        return nans(row(q,v)['response'])==nans(row(q,'O')['response'])
    def prior(q):
        o = row(q,'O')
        p = str(o.get('property','')).strip().lower()
        t = str(o.get('target','')).strip().lower()
        d = priors.get((t,p),{})
        if sum(d.values())<5:
            d=priors.get(p,{})
        return max(d.values())/sum(d.values()) if d else .25
    save('20', model, ids=ids, slr=[scores[q] for q in ids], prior=[prior(q) for q in ids],
         area=[req[q]['target_area_fraction'] for q in ids], t=[ismir(q,'T') for q in ids],
         x=[ismir(q,'X') for q in ids], ta=[row(q,'T','R1_neutral')['semantic_behavior']=='ABSTAIN' for q in ids],
         teq=[match(q,'T') for q in ids],xeq=[match(q,'X') for q in ids],
         tg=[bool(row(q,'T')['semantic_gold']) for q in ids],xg=[bool(row(q,'X')['semantic_gold']) for q in ids])

COMPACT = ['question_id','condition_name','semantic_behavior','semantic_gold','condition','property','z','s_MD','s_LR','none_logit_margin']
def compress_rows(rows, names=COMPACT):
    for row in rows:
        r={k:row[k] for k in names if k in row}
        if 'response' in row:
            r['says_black'] = 'black' in row['response'].lower()
            r['literal_none'] = row['response'].strip().lower() == 'none'
        yield r

def table21_22(model, package, req, nat):
    scenes = list(jl(V29 / 's5_bg_semantic' / f's5_2000_scored_{model}.jsonl'))
    synonyms = {'grey':'gray','dark grey':'dark gray','light grey':'light gray',
                'blonde':'blond','wooden':'wood','metallic':'metal','circular':'round',
                'circle':'round','rectangle':'rectangular','triangle':'triangular',
                'octagon':'octagonal','cream':'cream colored','golden':'gold'}
    def canon(value):
        t = ' '.join(re.sub(r'[^\w\s-]', ' ', (value or '').strip().lower()).split())
        return synonyms.get(t,t)
    save_rows('21',model,(dict(r, gold_lexical=canon(source['response']) == canon(source['gold']))
                          for r, source in zip(compress_rows(scenes), scenes, strict=True)))
    nonblack = list(jl(V29/'s1_nonblack'/f'nonblack_2000_scored_{model}.jsonl'))
    refs_path = V29/'s1_nonblack/shards'/model
    refs = [r for p in sorted(src(refs_path).glob('refs_*_of_*.jsonl')) for r in jl(p.relative_to(W))]
    if not refs:
        raise FileNotFoundError(refs_path)
    hist = list(jl(WHY/f'h5_counterfactual_scored_{model}.jsonl'))
    keep = {'X_ORIG','T_bg0','T_blur64'}
    save_rows('22',model,(
        dict(r, source=source, property=req[r['question_id']]['property'] if 'property' in req[r['question_id']] else req[r['question_id']].get('attribute_type')) 
        for source, rows in (('fill',nonblack),('ref',refs),('attribute', [a for a in hist if a['condition_name'] in keep]),
                             ('native_full', [dict(r,condition_name='T_native_archive') for (q,v,a),r in nat.items() if v=='T' and a=='M']))
        for r in compress_rows(rows)))
    with np.load(BytesIO(package.read(f'replay/{model}_native.npz')),allow_pickle=False) as f:
        cols={k:f[k] for k in f.files if k not in ('O','X')}
    save('22native',model,**cols)

def table23(model, d2_rows):
    unc = Path('MIRAGE_ACL_v27_causal/results/exp4_6_gaps')
    nat = POLISH/'natural_prompt'/f'natprompt_scored_{model}.jsonl'
    deep = Path('MIRAGE_ACL_v26_ARR_revisions/results/exp5_natprompt_deep')/f'scored_{model}.jsonl'
    paths = {'nat_base':nat,'nat_deep':deep,'unc_shared_source':unc/f'scored_{model}_C.jsonl'}
    result = []
    for name,p in paths.items():
        result.extend(dict(r,source=name) for r in compress_rows(jl(p)))
    for stage in ('E7_nat','E7_nat_textdonor','E7_unc','E7_unc_necessity'):
        p=INTER/model/stage/'scored.jsonl'
        rows=({'semantic_behavior':r.get('semantic_behavior',r.get('semantic_label')), **r} for r in jl(p))
        result.extend(dict(r,source=stage) for r in compress_rows(rows))
    result.extend(dict(r,source=row['task']) for r,row in zip(compress_rows(d2_rows),d2_rows,strict=True))
    save_rows('23',model,result)

def main():
    global W
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('--tables',nargs='+',default=list(map(str,range(16,24))))
    a=parser.parse_args()
    W=a.workspace.resolve()
    bundle=src('experiments/MIRAGE_v13_reviewed/MIRAGE_v13_anonymous_experiment_code.zip')
    req={r['question_id']:r for r in jl('MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl')}
    chosen=set(a.tables)
    d2 = defaultdict(list)
    if '23' in chosen:
        for r in jl(V28/'expD_hx_necessity/SCORED.jsonl'):
            if r['task'] in ('D2', 'D2_native'):
                d2[r['model_key']].append(r)
    with zipfile.ZipFile(bundle) as package:
        for model, folder in json.loads(package.read('model_dirs.json')).items():
            folder=Path(folder)
            cfg=read(folder/'CONFIG.json')
            prim=model in PRIMARY
            nat={}
            priors=defaultdict(lambda:defaultdict(int))
            hold=set(cfg['holdout_qids']); train=set(cfg['protocol']['candidate_qids'])
            if chosen & {'17','20','22'}:
                for r in jl(folder/'results/Native/scored.jsonl'):
                    q,v,a=r['question_id'],r['condition'],r['arm']
                    if q in hold and v in 'TOX' and a in ('M','R1_neutral'):
                        nat[q,v,a]=r
                    if q in train and v=='O' and a=='M':
                        t,p=(str(r.get(k,'')).strip().lower() for k in ('target','property'))
                        g=" ".join((r.get("gold") or "").strip().lower().replace(".", "").replace(",", "").split())
                        if g:
                            priors[t,p][g]+=1;priors[p][g]+=1
            print('exporting',model,flush=True)
            if '16' in chosen: table16(model)
            if prim and '17' in chosen: table17(model,folder,nat)
            if prim and '18' in chosen: table18(model)
            if prim and '19' in chosen: table19(model,package)
            if '20' in chosen: table20(model,folder,req,cfg,nat,priors)
            if prim and chosen & {'21','22'}: table21_22(model,package,req,nat)
            if prim and '23' in chosen: table23(model,d2[model])
    with (HERE/'SOURCE_PATHS.txt').open('a') as f:
        f.writelines(s+'\n' for s in sorted(SOURCE))

if __name__=='__main__':
    main()
