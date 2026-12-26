"""Read-only input and row-level validation of the frozen experiment outputs."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict, Counter
import math
import re
import csv
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1]
REV = '004acea2e23056bc79415cfa69b9f3ea4254e6d0'
PRIMARY = ('qwen3vl', 'gemma3_4b')
PATH_EXPS = ('E3', 'E4', 'E5', 'E5_clean', 'E6')


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    with Path(p).open() as f:
        for line in f:
            yield json.loads(line)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(r):
    fields = ('question_id', 'source_image_id', 'condition_name', 'response',
              'input_ids', 'output_token_ids', 'none_margin', 'none_logit_margin', 'finish_reason',
              'heads', 'patched_heads', 'fixed_A_margin', 'fixed_A_competitor_id')
    return hashlib.sha256(json.dumps([r.get(k) for k in fields], ensure_ascii=False).encode()).hexdigest()


def historical_e1_receipts():
    result={}
    for model in PRIMARY:
        p=BASE/'MIRAGE_ACL_supp_v25/E2_random_head_control/judging'/model/'DECISIONS.jsonl'
        n=0
        for row in rows(p):
            assert row['_torchcast']['revision']==REV
            n+=1
        result[model]={'decisions':n,'sha256':sha(p),'path':str(p),'revision':REV}
    return result


def core_resource_receipts():
    caps={}
    judges={}
    for p in (ROOT/'logs').glob('core_*.log'):
        # Read logs with carriage-return progress bars as ordinary text.
        with p.open(errors='replace') as f:
            for line in f:
                match=re.search(r'physical GPU (\d+) allocator cap (\d+) whole-card initial (\d+)',line)
                if match:
                    gpu,cap,initial=map(int,match.groups())
                    assert cap+initial<=80_000_000_000
                    caps[p.name]={'physical_gpu':gpu,'allocator_cap_bytes':cap,'initial_whole_device_bytes':initial}
                match=re.search(r'Torchcast peak (\d+) (\d+) (\d+)',line)
                if match:
                    gpu,allocated,reserved=map(int,match.groups())
                    assert reserved<=80_000_000_000
                    judges.setdefault(p.name,[]).append({'gpu':gpu,'allocated_bytes':allocated,'reserved_bytes':reserved})
    return {'allocator_caps':caps,'judge_peaks':judges,
            'telemetry_scope':'Sampled whole-device telemetry is available for core GPUs 0,4,5,7 and path GPUs 2,3. Core GPU6 parallel E1 log records initial whole-device occupancy and allocator cap; no continuous whole-device peak is archived. Some core receipts reflect later resume.'}


def main():
    roster = read(ROOT/'head_rosters.json')
    input_audit = read(ROOT/'config/paths/input_audit.json')
    stages, models, parity, issues = [], {}, [], []
    receipt_hashes = {}
    for model, r in roster.items():
        cfg_path = next(Path(p) for p in r['frozen_hashes'] if p.endswith('/CONFIG.json'))
        cfg = read(cfg_path)
        for p, digest in r['frozen_hashes'].items():
            assert sha(p) == digest, p
        assert cfg['revision'] == r['revision']
        hold = set(cfg['holdout_qids'])
        req = {x['question_id']: x for x in rows(cfg['requests'])}
        assert len(hold) == 2000 and len({req[q]['source_image_id'] for q in hold}) == 1768
        candidates = set(cfg['protocol']['candidate_qids'])
        assert hold.isdisjoint(candidates)
        assert not ({req[q]['source_image_id'] for q in hold} & {req[q]['source_image_id'] for q in candidates})
        basis = load_file(r['basis_path'])
        axes = dict(zip(basis['head_indices'].tolist(), basis['X_axes']))
        x, t = ([v['index'] for v in read(cfg_path.parent/f'results/MAttr/{view}/TOP32.json')] for view in ('X','T'))
        assert len(x) == len(set(x)) == len(t) == len(set(t)) == 32
        assert sorted(set(x) & set(t)) == r['C']
        assert len(r['C']) == dict(zip(roster,(25,22,14,15)))[model]
        assert all(np.allclose(axes[h].T@axes[h], np.eye(4), atol=1e-4) for h in r['C'])
        basis_meta = read(Path(r['basis_path']).parent/'SUMMARY.json')
        complete = read(Path(r['basis_path']).parent/'COMPLETE.json')
        assert basis_meta['questions_per_modality'] == 8000 and complete['config_sha256'] == sha(cfg_path)
        sanity = read(ROOT/f'config/core_sanity_{model}.json')
        assert sanity['passed'] and sanity['n'] == 32 and sanity['basis_sha256'] == r['basis_sha256']
        assert len({q for c in sanity['checks'] for q in c['qids']}) == 32
        assert all(c['identity_exact'] and c['empty_exact'] and all(h['untouched_exact'] for h in c['hook_checks']) for c in sanity['checks'])
        m = models[model] = dict(revision=r['revision'], shared_heads=len(r['C']), basis_training_n=8000,
                                 heldout_n=2000, heldout_images=1768, basis_sha256=r['basis_sha256'],
                                 z_max_error=max((c['max_z_error'] for c in sanity['checks'] if c['max_z_error'] is not None),default=None),
                                 random_overlaps={k:v['overlap_with_C'] for k,v in r['controls'].items()})
        if model in PRIMARY:
            assert sha(r['all_head_basis']['path']) == r['all_head_basis']['sha256']
            assert sha(r['necessity']['mean_path']) == r['necessity']['mean_sha256']
            m['split_seeds'] = {}
            pcfg = read(ROOT/f'config/paths/{model}.json')
            assert pcfg['compact_hash'] == r['basis_sha256'] and pcfg['C'] == r['C']
            for seed, split in r['disjoint'].items():
                seed_dir = cfg_path.parent/f'results/Disjoint/seed{seed}'
                for view in ('X','T'):
                    assert sha(seed_dir/view/'TOP32.json') == split[f'{view}_sha256']
                ss = sorted(set(v['index'] for v in read(seed_dir/'X/TOP32.json')) & set(v['index'] for v in read(seed_dir/'T/TOP32.json')))
                att = input_audit['rankings'][model][seed]['attestation']
                assert ss == split['C'] == pcfg['seed_rankings'][seed] and set(ss) <= axes.keys()
                assert att['question_ids_overlap'] == att['normalized_stems_overlap'] == 0
                m['split_seeds'][seed] = dict(n=len(ss), overlap_with_main=len(set(ss)&set(r['C'])), attestation=att)
            extended=read(ROOT/f'config/paths/{model}_extended.json')
            m['path_random_overlaps']={}
            for e, families in extended['arms'].items():
                c=families['C_r4']['heads']
                random={k:v['heads'] for k,v in families.items() if k.startswith('random_')}
                assert len(random)==5
                assert all(Counter(h//pcfg['heads_per_layer'] for h in hs)==Counter(h//pcfg['heads_per_layer'] for h in c) for hs in random.values())
                m['path_random_overlaps'][e]={k:len(set(hs)&set(c)) for k,hs in random.items()}
            m['downstream_C'] = {e:len(pcfg['arms'][e]['C_r4']['heads']) for e in ('E3','E4')}
        core_stages = ['E1_extension'] if model not in PRIMARY else [
            'E1_p0','E1_p1','E2_ORIG_p0','E2_ORIG_p1','E2_AUDIT_p0','E2_AUDIT_p1',
            'E7_nat','E7_nat_textdonor','E7_unc','E7_unc_necessity']
        expected = [('core',s,ROOT/'per_sample_results/core'/model/s) for s in core_stages]
        if model in PRIMARY:
            expected += [('paths',f'{phase}/{exp}',ROOT/'per_sample_results/paths'/model/phase/exp)
                         for phase in ('e0','p0','secondary') for exp in PATH_EXPS]
        baseline = {}
        for domain, stage, folder in expected:
            done = read(folder/'done.json')
            qids, arms = set(done['qids']), set(done['arms'])
            assert len(qids) == len(done['qids']) and len(arms) == len(done['arms'])
            assert qids <= hold
            if stage.startswith('E1') or domain=='paths' and not stage.startswith('e0/'):assert qids == hold
            if stage.startswith('E2'):assert qids == set(r['necessity']['clean_qids'][stage.split('_')[1]])
            if stage.startswith('E7'):assert len(qids) == (179 if model=='qwen3vl' else 255) if stage=='E7_unc_necessity' else len(qids)==300
            if stage.startswith('e0/'):assert len(qids)==8
            if domain=='core':
                if stage=='E1_p1':assert len(arms)==14
                if stage=='E2_ORIG_p1':assert len(arms)==10
                if stage=='E2_AUDIT_p1':assert len(arms)==7
                if stage=='E7_unc_necessity':assert len(arms)==16
            if domain=='paths' and stage.startswith('secondary/'):
                assert len([a for a in arms if a.startswith('random_') and a.endswith('_block')])==5
            raw={}
            for f in sorted(folder.glob('[0-9]*.jsonl')):
                for row in rows(f):
                    key=(row['question_id'],row['condition_name'])
                    assert key not in raw
                    raw[key]=fingerprint(row)
            seen=set(); clusters=set(); labels=Counter(); arm_heads={}; paired={}; fixed_tokens={}; a_tokens={}
            score_path=folder/'scored.jsonl'
            if domain=='core':
                score=read(folder/'score_receipt.json')
                assert score['sha256']==sha(score_path) and score['judge_revision']==REV
                assert score['n_rows']==done['n_rows']==len(qids)*len(arms)
            for row in rows(score_path):
                q,a=row['question_id'],row['condition_name'];key=(q,a)
                assert key not in seen and q in qids and a in arms
                seen.add(key)
                assert row['source_image_id']==req[q]['source_image_id'] and row['question']==req[q]['question']
                assert row['model_key']==model and row['judge_revision']==REV
                assert math.isfinite(row.get('none_margin',row.get('none_logit_margin')))
                if raw:assert raw[key]==fingerprint(row),(folder,key)
                clusters.add(row['source_image_id']);labels[row['semantic_behavior']]+=1
                hs=tuple(row.get('heads',row.get('patched_heads',[])))
                assert arm_heads.setdefault(a,hs)==hs
                if domain=='paths' and not stage.startswith('e0/'):
                    assert row['model_revision']==r['revision'] and row['frozen_basis_sha256']==r['basis_sha256']
                    cp=row['configuration']
                    if cp not in receipt_hashes:receipt_hashes[cp]=sha(cp)
                    assert receipt_hashes[cp]==row['configuration_sha256']==done['config_sha256']
                    if stage.endswith('/E6'):
                        assert math.isfinite(row['fixed_A_margin'])
                        assert fixed_tokens.setdefault(q,row['fixed_A_competitor_id'])==row['fixed_A_competitor_id']
                        assert abs(row['logit_none']-row['max_logit_other']-row['none_margin'])<1e-6
                        if a=='A':
                            a_tokens[q]=row['dynamic_competitor_id']
                            assert row['fixed_A_margin']==row['none_margin']
                    if a in ('A','B'):paired[key]=(row['response'],row['semantic_behavior'],row.get('none_margin',row.get('none_logit_margin')),row.get('fixed_A_margin'),row.get('fixed_A_competitor_id'))
            assert len(seen)==len(qids)*len(arms) and set(raw)==seen
            if fixed_tokens:assert a_tokens==fixed_tokens
            if domain=='paths':
                arm_config=read(ROOT/f'config/paths/{model}_extended.json')
            for a, hs in arm_heads.items():
                if domain=='core':
                    if 'C_' in a:assert set(hs)==set(r['C'])
                    if a.startswith('disjoint_'):assert set(hs)==set(r['disjoint'][a.split('_')[1]]['C'])
                    if 'random_' in a:
                        family='layer' if stage.startswith('E1') else 'necessity'
                        assert set(hs)==set(r['controls'][family+'_'+a.split('_')[-1]]['heads'])
                else:
                    if a in ('A','B'):assert not hs
                    else:
                        exp=stage.split('/')[1]; family=a.rsplit('_',1)[0]
                        assert set(hs)==set(arm_config['arms'][exp][family]['heads']),(stage,a)
            if domain=='paths' and stage.startswith('p0/'):baseline[stage.split('/')[1]]=paired
            if domain=='paths' and stage.startswith('secondary/'):
                prev=baseline[stage.split('/')[1]]
                assert set(prev)==set(paired)
                parity.append(dict(model=model,experiment=stage.split('/')[1],n=len(paired),exact=sum(prev[k]==v for k,v in paired.items()),response_exact=sum(prev[k][0]==v[0] for k,v in paired.items()),max_margin_delta=max(abs(prev[k][2]-v[2]) for k,v in paired.items())))
            stages.append(dict(model=model,domain=domain,stage=stage,n=len(qids),n_images=len(clusters),n_arms=len(arms),n_rows=len(seen),labels=dict(labels),scored_sha256=sha(score_path),peak_reserved=done.get('peak_reserved_bytes',done.get('peak_reserved')),arms=sorted(arms)))
            print(model,stage,len(seen),'verified',flush=True)
    assert len(stages)==52
    for pair in input_audit['images']:
        assert pair['target_pixels_exact'] and pair['zero_leakage_reconstruction_exact']
    peaks={}
    for f in (ROOT/'logs').glob('core_gpu*_telemetry.csv'):
        with f.open() as handle:
            peaks['core_'+f.stem.split('_')[1]]=max(int(r[4]) for r in csv.reader(handle))
    with (ROOT/'logs/paths/device_memory.csv').open() as handle:
        for r in csv.reader(handle):
            k='path_gpu'+r[1].strip();peaks[k]=max(peaks.get(k,0),int(r[2]))
    assert all(v*1024**2<=80_000_000_000 for v in peaks.values())
    report=dict(core_resource_receipts=core_resource_receipts(),historical_e1_judge_receipts=historical_e1_receipts(),sampled_whole_device_peak_MiB=peaks,stages=stages,models=models,path_phase_parity=parity,judge_revision=REV,
                image_pairs_verified_in_worker_receipt=len(input_audit['images']),
                blur_different=sum(x['legacy_blur_diff_pixels']>0 for x in input_audit['images']),
                issues=issues)
    (ROOT/'summary/final_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('Verified',sum(x['n_rows'] for x in stages),'rows',flush=True)


if __name__=='__main__':main()
