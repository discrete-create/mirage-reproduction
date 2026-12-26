#!/usr/bin/env python3
"""Align raw outputs by question ID and produce the H5 revision report."""
from collections import Counter
import csv
import re

import numpy as np

from experiment import (
    A, B, C, D, EM, EB, F50, F100, OBLUR, CONDITIONS, GPUS, OLD, NONBLACK, V27, OUT, ROOT,
    canonical_val, dump, h5, require_rows,
)

METRICS = {
    'E_z': 'E[z]', 'delta_z_vs_A': 'Δz vs A', 'delta_z_bias_vs_A': 'Δz bias vs A',
    'none_logit_margin': 'None margin', 's_MD': 's_MD', 's_LR': 's_LR',
    'MIRAGE_pct': 'MIRAGE %', 'ABSTAIN_pct': 'Abstain %', 'says_black_pct': 'Says black %',
    'matches_gold_orig_pct': 'Original gold %', 'matches_gold_donor_pct': 'C donor gold %',
    'matches_B_own_gold_pct': 'B donor gold %', 'assertion_pct': 'Intact assertion %',
}
NBOOT = 2000
SEED = 0


def indices(n):
    return np.random.default_rng(SEED).integers(n, size=(NBOOT, n))


def interval(mean, draws):
    return {'mean': float(mean), 'ci95': np.quantile(draws, [.025,.975]).tolist()}


def boot(x):
    x = np.asarray(x, dtype=np.float64)
    if not x.size or not np.isfinite(x).all():
        raise ValueError('Empty or nonfinite bootstrap input')
    return interval(x.mean(), x[indices(x.size)].mean(axis=1))


def ratio_percent(change, gap):
    idx = indices(gap.size)
    return interval(100*change.mean()/gap.mean(), 100*change[idx].mean(axis=1)/gap[idx].mean(axis=1))


def restoration(current, text_only, black):
    return ratio_percent(current-black,text_only-black)


def contains(rows, rex):
    return np.array([bool(re.search(rex, r['response'], flags=re.I)) for r in rows])


def values(rows, cases=None):
    metrics = {f: np.array([r[k] for r in rows], dtype=float)
               for f,k in (('E_z','z'),('s_MD','s_MD'),('s_LR','s_LR'),('none_logit_margin','none_logit_margin'))
               if all(k in r for r in rows)}
    abstain = np.array([r['semantic_behavior'] == 'ABSTAIN' for r in rows])
    # The semantic helper uses the MIRAGE label internally for intact assertions.
    assertion = np.array([r['semantic_behavior'] == 'MIRAGE' for r in rows])
    intact = all(r.get('condition') == 'O' for r in rows)
    if intact:
        # Legacy intact judging can apply different categories to valid assertions.
        assertion |= np.array([bool(r.get('semantic_gold',False)) for r in rows])
    replies = [canonical_val(r['response']) for r in rows]
    original = np.array([a == canonical_val(r['gold']) for a,r in zip(replies,rows)])
    metrics.update({
        'assertion_pct' if intact else 'MIRAGE_pct': 100*assertion,
        'ABSTAIN_pct': 100*abstain, 'says_black_pct': 100*contains(rows, r'\bblack\b'),
        'matches_gold_orig_pct': 100*(assertion & original),
    })
    if cases:
        for d,f in [('B','matches_B_own_gold_pct'),('C','matches_gold_donor_pct')]:
            matches = np.array([a == canonical_val(cases[r['question_id']]['donors'][d]['gold'])
                                for a,r in zip(replies,rows)])
            metrics[f] = 100*(assertion & matches)
        metrics['donor_minus_orig_pct'] = metrics['matches_gold_donor_pct'] - metrics['matches_gold_orig_pct']
    return metrics


def color_breakdown(rows):
    mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in rows])
    result = {}
    for color, rex in [('black',r'\bblack\b'),('gray',r'\bgr[ae]y\b'),('white',r'\bwhite\b')]:
        exact = np.array([canonical_val(r['response']) == color for r in rows])
        mention = contains(rows, rex)
        result[color] = {k: {'n': int(x.sum()), 'pct': boot(100*x)}
                         for k,x in [('mention',mention),('exact',exact),('exact_MIRAGE',exact & mir)]}
    return result


def align(rows, condition, qids):
    group = [r for r in rows if r['condition_name'] == condition]
    require_rows(group,qids)
    by_id = {r['question_id']:r for r in group}
    return [by_id[q] for q in qids]


def join_margin(historical, v27):
    comparable = all(x['question_id'] == y['question_id'] and x['response'] == y['response']
                     and np.isclose(x['z'],y['z'],atol=2e-5) for x,y in zip(historical,v27))
    if comparable:
        return [{**x,'none_logit_margin':y['none_margin']} for x,y in zip(historical,v27)]
    return historical


def run_model(model, qids, cases, fresh):
    old = h5.read_jsonl(OLD / f'h5_counterfactual_scored_{model}.jsonl')
    nb = h5.read_jsonl(NONBLACK / f'nonblack_scored_{model}.jsonl')
    prior = h5.read_jsonl(V27 / f'scored_{model}.jsonl')
    old_arms = ('O_bg0','X_ORIG','T_bg0','T_bg25','T_bg50','T_bg75','T_bg100','T_blur64')
    by = {c: align(old,c,qids) for c in old_arms}
    by['O_bg0'] = join_margin(by['O_bg0'],align(prior,'O_native',qids))
    by['T_bg0'] = join_margin(by['T_bg0'],align(prior,'T_native',qids))
    by['T_blur64'] = join_margin(by['T_blur64'],align(prior,'T_blur64_free',qids))
    for ref in ('T_mf_blur64_free','O_blur64'):
        by[ref] = [dict(r,none_logit_margin=r['none_margin']) for r in align(prior,ref,qids)]
    arr = h5.read_jsonl(ROOT / f'MIRAGE_ACL_v26_ARR_revisions/results/exp1_h5_controls/scored_{model}.jsonl')
    for name, ref in (('T_meanfill_blur64','T_mf_blur64_free'),('O_blur64','O_blur64')):
        matched = align(arr,name,qids)
        with_margin = join_margin(matched,align(prior,ref,qids))
        if 'none_logit_margin' in with_margin[0]:
            by[ref] = [{**historical, 's_MD':later['s_MD'],'s_LR':later['s_LR']}
                       for historical,later in zip(by[ref],with_margin)]
        else:
            by[f'{name}_v26'] = matched
    by[A] = align(nb,'T_meanfill',qids)
    if fresh:
        for c in CONDITIONS[1:]:
            by[c] = align([r for r in fresh if r['model_key'] == model],c,qids)
    for rows in by.values():
        for r,q in zip(rows,qids):
            assert canonical_val(r['gold']) == canonical_val(cases[q]['gold_orig']), (r,q)
    base_md = np.array([r['s_MD'] for c in ('O_bg0','T_bg0') for r in by[c]])
    base_z = np.array([r['z'] for c in ('O_bg0','T_bg0') for r in by[c]])
    mu,sd = base_md.mean(),base_md.std()+1e-12
    slope = np.cov((base_md-mu)/sd,base_z,ddof=0)[0,1]
    idx = indices(len(qids))
    paired_md = np.concatenate([base_md[idx],base_md[idx+len(qids)]],axis=1)
    paired_z = np.concatenate([base_z[idx],base_z[idx+len(qids)]],axis=1)
    centered_md = paired_md - paired_md.mean(axis=1,keepdims=True)
    slope_draws = (centered_md * (paired_z-paired_z.mean(axis=1,keepdims=True))).mean(axis=1) / paired_md.std(axis=1)
    vs = {c: values(rows,cases if c in (B,C) else None) for c,rows in by.items()}
    base = vs[A]
    for v in vs.values():
        if 's_MD' in v:
            v['z_bias'] = v['E_z'] - slope*((v['s_MD']-mu)/sd)
        v['delta_z_vs_A'] = v['E_z'] - base['E_z']
    for v in vs.values():
        if 'z_bias' in v:
            v['delta_z_bias_vs_A'] = v['z_bias'] - base['z_bias']

    comparisons = (
        (B,A),(C,A),(C,B),(D,A),(D,B),(EM,A),(EM,B),(EM,EB),(EB,A),(EB,'T_bg0'),(EB,'T_blur64'),(EM,'T_mf_blur64_free'),
        (F50,A),(F100,A),(F100,F50),(OBLUR,'O_bg0'),(OBLUR,'O_blur64'),
        *((c,'T_bg0') for c in ('T_bg25','T_bg50','T_bg75','T_bg100')),
    )
    contrast_keys = ('E_z','z_bias','none_logit_margin','MIRAGE_pct','ABSTAIN_pct','says_black_pct',
                     'matches_gold_orig_pct','matches_gold_donor_pct','donor_minus_orig_pct','assertion_pct')
    contrasts = {f'{x} minus {y}':{k:boot(vs[x][k]-vs[y][k]) for k in contrast_keys
                                  if k in vs[x] and k in vs[y]}
                 for x,y in comparisons if x in vs and y in vs}
    strata = {}
    interactions = {}
    donor_rates_given_mirage = {}
    if fresh:
        idx = indices(len(qids))
        for k in ('matches_gold_donor_pct','matches_gold_orig_pct','donor_minus_orig_pct'):
            a,b = vs[C][k],vs[B][k]
            ma,mb = vs[C]['MIRAGE_pct']/100,vs[B]['MIRAGE_pct']/100
            ca,cb = a.mean()/ma.mean(), b.mean()/mb.mean()
            da,db = a[idx].mean(axis=1)/ma[idx].mean(axis=1), b[idx].mean(axis=1)/mb[idx].mean(axis=1)
            donor_rates_given_mirage[k] = {'C':interval(ca,da),'B':interval(cb,db),'C_minus_B':interval(ca-cb,da-db)}

        masks = {prop:[cases[q]['property'] == prop for q in qids] for prop in ('color','material','shape')}
        masks['C donor box at least 99% visible'] = [cases[q]['donors']['C']['visible_box_fraction'] >= .99 for q in qids]
        masks['C same annotated object name'] = [canonical_val(cases[q]['object_orig']) ==
                                               canonical_val(cases[q]['donors']['C']['object']) for q in qids]
        for name,mask in masks.items():
            if any(mask):
                strata[name] = {'n':sum(mask), **{k:boot((vs[C][k]-vs[B][k])[mask])
                               for k in ('matches_gold_donor_pct','matches_gold_orig_pct','donor_minus_orig_pct')}}
        for arm,ref,key in ((EB,'T_bg0','black'),(EM,A,'meanfill')):
            interactions[f'blur_by_target_missingness_{key}'] = {
                k: boot((vs[arm][k]-vs[ref][k])-(vs[OBLUR][k]-vs['O_bg0'][k]))
                for k in ('E_z','z_bias','ABSTAIN_pct','none_logit_margin')
                if all(k in vs[c] for c in (arm,ref,OBLUR,'O_bg0'))}
        for new,legacy in ((F50,'T_bg50'),(F100,'T_bg100')):
            interactions[new] = {k:boot((vs[new][k]-base[k])-(vs[legacy][k]-vs['T_bg0'][k]))
                                 for k in ('MIRAGE_pct','ABSTAIN_pct','says_black_pct','E_z','z_bias')}
    transitions = {}
    for c, ref in [('T_bg25','T_bg0'),('T_bg50','T_bg0'),('T_bg75','T_bg0'),('T_bg100','T_bg0'),
                   (F50,A),(F100,A)]:
        if c not in by:
            continue
        mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in by[c]])
        base_mir = np.array([r['semantic_behavior'] == 'MIRAGE' for r in by[ref]])
        black = np.array([canonical_val(r['response']) == 'black' for r in by[c]])
        base_black = np.array([canonical_val(r['response']) == 'black' for r in by[ref]])
        transitions[c] = {
            'new_MIRAGE_exact_black_pct': boot(100*(mir & ~base_mir & black)),
            'new_MIRAGE_other_response_pct': boot(100*(mir & ~base_mir & ~black)),
            'lost_MIRAGE_pct': boot(100*(~mir & base_mir)),
            'delta_MIRAGE_exact_black_pct': boot(100*((mir & black).astype(float)-(base_mir & base_black))),
            'delta_MIRAGE_other_response_pct': boot(100*((mir & ~black).astype(float)-(base_mir & ~base_black))),
        }
    manifest = h5.load_frozen_manifest(model)
    summary = {
        'frozen_model': {'revision':manifest['revision'],'midlayer_index':manifest['decoder_layer'],
                         'model_path':str(manifest['model_path']),'artifact_sha256':manifest['sha256']},
        'gray_patch_response_transitions':transitions,
        'n':len(qids),'baseline':{'s_MD_mean':float(mu),'s_MD_sd':float(sd),'b_ORIG':interval(slope,slope_draws)},
        'conditions':{},'historical':{},'paired_contrasts':contrasts,'interactions':interactions,
        'donor_following_subgroups_C_minus_B':strata,
        'donor_following_rates_given_MIRAGE':donor_rates_given_mirage,
        'residual_pct_of_raw_black_blur_switch_gain':{
            c:ratio_percent(vs[c]['z_bias']-vs['T_bg0']['z_bias'],vs[c]['E_z']-vs['T_bg0']['E_z'])
            for c in ('T_blur64',EB) if c in vs},
        'restoration_pct_of_black_T_to_X_gap':{c:restoration(vs[c]['E_z'],vs['X_ORIG']['E_z'],vs['T_bg0']['E_z'])
                                             for c in ('T_blur64',EB) if c in vs},
        'color_breakdown':{c:color_breakdown(by[c]) for c in ('T_bg0','T_bg25','T_bg50','T_bg75','T_bg100',A,F50,F100) if c in by},
    }
    if fresh and (OUT / f'memory_{model}.json').exists():
        summary['generation_memory'] = h5.read_json(OUT / f'memory_{model}.json')
    for c,v in vs.items():
        target = summary['conditions'] if c in CONDITIONS else summary['historical']
        target[c] = {'n':len(qids), **{k:boot(x) for k,x in v.items()},
                     'label_counts':dict(Counter(r['semantic_behavior'] for r in by[c])),
                     'source':'historical nonblack' if c == A else 'fresh' if c in CONDITIONS else 'historical'}
    return summary


def fmt(cell, digits=2):
    if cell is None:
        return '—'
    lo,hi = cell['ci95']
    return f"{cell['mean']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def table(p, rows, keys, names=None):
    names = names or [METRICS.get(k,k) for k in keys]
    p('| Condition | ' + ' | '.join(names) + ' |')
    p('| --- | ' + ' | '.join('---' for _ in names) + ' |')
    for name,row in rows.items():
        p('| ' + name + ' | ' + ' | '.join(fmt(row.get(k), 3 if k in ('E_z','z_bias','delta_z_vs_A','delta_z_bias_vs_A') else 2) for k in keys) + ' |')
    p()


def findings(p,result):
    cs = result['paired_contrasts']
    for c in (B,C,D):
        if row := cs.get(f'{c} minus {A}'):
            p(f'- {c} shifted the switch by {fmt(row["E_z"])} and MIRAGE by {fmt(row["MIRAGE_pct"])} pp relative to A.')
    if row := cs.get(f'{C} minus {B}'):
        p(f'- C versus B changed C-gold matching by {fmt(row["matches_gold_donor_pct"])} pp and '
          f'original-gold matching by {fmt(row["matches_gold_orig_pct"])} pp. The change in their difference was '
          f'{fmt(row["donor_minus_orig_pct"])} pp.')
        cond = result['donor_following_rates_given_MIRAGE']['matches_gold_donor_pct']
        p(f'  - Among MIRAGE responses, C-gold matching was {fmt(cond["C"])}% in C and {fmt(cond["B"])}% '
          f'in B, a difference of {fmt(cond["C_minus_B"])} pp.')
        for group,entry in result['donor_following_subgroups_C_minus_B'].items():
            p(f'  - {group} (n={entry["n"]}) had a C-gold shift of {fmt(entry["matches_gold_donor_pct"])} pp.')
    if row := cs.get(f'{EM} minus {B}'):
        p(f'- With mean fill held fixed, clean blur versus sharp unrelated imagery shifted the switch by '
          f'{fmt(row["E_z"])} and MIRAGE by {fmt(row["MIRAGE_pct"])} pp. Resizing, context composition, and '
          'visual token statistics can all differ between these images.')
    recovery = result['restoration_pct_of_black_T_to_X_gap']
    p(f'- Historical black blur recovered {fmt(recovery["T_blur64"])}% of the T-to-X switch gap.')
    if EB in recovery:
        row = cs[f'{EB} minus T_blur64']
        p(f'- Clean black blur recovered {fmt(recovery[EB])}% of the same gap. The paired clean-minus-legacy '
          f'difference was {fmt(row["E_z"],3)} in switch units and {fmt(row["MIRAGE_pct"])} pp in MIRAGE.')
        share = result['residual_pct_of_raw_black_blur_switch_gain'][EB]
        p(f'  - The shift residualized against mid-layer evidence accounted for {fmt(share)}% '
          'of the clean black-blur switch gain.')
    for fill in ('black','meanfill'):
        if row := result['interactions'].get(f'blur_by_target_missingness_{fill}'):
            p(f'- With {fill} masking, the clean-blur effect on masked targets minus its effect on intact targets '
              f'was {fmt(row["E_z"])} in switch units and {fmt(row["ABSTAIN_pct"])} pp in abstention.')
    for c in (F50,F100):
        if row := result['interactions'].get(c):
            p(f'- For {c}, the effect with mean fill minus the effect with black fill was '
              f'{fmt(row["MIRAGE_pct"])} pp in MIRAGE and {fmt(row["says_black_pct"])} pp in black mentions.')
    if result['interactions']:
        p('- F50 and F100 vary both patch boundaries and gray coverage. These controls leave the isolated '
          'effect of patch-edge contrast undetermined.')
    p()


def report(summary):
    tmp = OUT / 'REPORT.md.tmp'
    with tmp.open('w') as stream:
        def p(line=''):
            print(line,file=stream)

        p('# H5 scene swaps and clean blur')
        p()
        p(f"**Status** — {summary['status']}. Both models use the original 500 held-out questions.")
        p()
        p('Cells show a mean and a percentile 95% interval from 2,000 question-level bootstrap replicates '
          'with seed 0. Contrasts resample paired rows. Rate contrasts are in percentage points. The baseline '
          'slope b_ORIG is fit on intact and black-masked ORIG, with s_MD standardized on that pooled reference. '
          'Bias contrasts subtract the fitted slope times the change in standardized s_MD. The bootstrap '
          'holds that calibration fixed. E[z] is in frozen training standard deviations. The None margin is '
          'the highest first-token logit among the four historical None spellings that tokenize to one token '
          'minus the highest logit over all other tokens. Both checkpoints use the frozen ORIG prompt and '
          'greedy decoding with a 16-token limit.')
        p()
        p('## Image construction')
        p()
        p('- All main arms preserve the image dimensions and mask coordinates. The recipient mean RGB is held '
          'fixed across mean-fill arms. A matches the historical mean-fill images pixel for pixel and reuses '
          'their outputs, margin, switch readouts, and labels.')
        p('- B draws from different held-out GQA images with disjoint annotated object and referent names. '
          'These names provide a proxy for semantic unrelatedness. GQA annotations can miss shared content. '
          'C requires the same property and a different canonical gold, preferring a fully visible donor box '
          'and same-named donor object when available. Large recipient masks can leave almost no donor evidence. '
          'Donor following can reflect a visible substitute object as well as broad scene priors. The donor images '
          'use bicubic resizing. The same C answer is the comparison label for B and C.')
        p('- D permutes equal-shaped 32×32 cells within identical target-mask patterns. The background RGB '
          'multiset and within-cell pixels are preserved. Singleton cells stay in place. Tile boundaries can '
          'change edge statistics and visual tokens.')
        p('- E fills the target before applying Gaussian blur, then reapplies mean fill or black. The auxiliary '
          'intact arm pastes back the original target onto the same clean background. The legacy black-blur '
          'path blurs the original before masking.')
        p('- F reuses the historical 16×16 patch grid, seed, and RGB 128. F50 exactly matches the legacy '
          'background while preserving the recipient mean fill in the box. F100 removes patch seams and can '
          'retain contrast at the box boundary.')
        ds = summary['design']
        p(f'- D moved {fmt(ds["D_moved_background_pct"])}% of eligible background pixels to different tiles. '
          f'Legacy blur and clean blur differ at {fmt(ds["legacy_blur_changed_background_pct"])}% of background '
          f'pixels. The two background-pixel summaries use the {ds["nonempty_background_n"]} queries with background.')
        p(f'- In C, {ds["C_donor_box_visible_at_least_99_pct_n"]} donor boxes retain at least 99% of their area '
          f'and {ds["C_same_annotated_object_name_n"]} donors share the annotated object name. The fixed cohort '
          'includes two full-frame target masks, where the donor is entirely replaced.')
        p()
        p('Gold matches require a canonical exact answer and a semantic assertion. The denominator is all '
          'questions. For the auxiliary intact arm, semantic assertions are reported as answering. Color mentions use whole words. The gray-patch distribution also reports exact canonical '
          'answers, mapping grey to gray.')
        p()
        for model,result in summary['models'].items():
            p(f'## {model}')
            p()
            table(p,result['conditions'],list(METRICS)[:6])
            table(p,result['conditions'],list(METRICS)[6:])
            p('### Cached blur references')
            p()
            refs = ['T_bg0','T_blur64','T_mf_blur64_free','O_bg0','O_blur64','X_ORIG']
            table(p,{c:result['historical'][c] for c in refs},
                  ['E_z','none_logit_margin','MIRAGE_pct','ABSTAIN_pct','assertion_pct','matches_gold_orig_pct'])
            p('### Paired contrasts')
            p()
            table(p,result['paired_contrasts'],
                  ['E_z','z_bias','none_logit_margin','MIRAGE_pct','ABSTAIN_pct','says_black_pct',
                   'matches_gold_orig_pct','matches_gold_donor_pct','donor_minus_orig_pct'],
                  ['Δz','Δz bias','Δ margin','Δ MIRAGE','Δ abstain','Δ black','Δ original gold','Δ C gold','Δ donor preference'])
            findings(p,result)
            p('### Historical black-box gray-patch distribution and mean-fill controls')
            p()
            conditions = {**result['historical'],**result['conditions']}
            rows = {c:{'mir':conditions[c]['MIRAGE_pct'],**{h:r[h]['exact']['pct'] for h in ('black','gray','white')}}
                    for c,r in result['color_breakdown'].items()}
            table(p,rows,['mir','black','gray','white'],['MIRAGE %','Exact black %','Exact gray %','Exact white %'])
            p('Paired changes use the native black baseline for historical masks and A for mean-fill masks.')
            p()
            table(p,result['gray_patch_response_transitions'],
                  ['new_MIRAGE_exact_black_pct','new_MIRAGE_other_response_pct','lost_MIRAGE_pct',
                   'delta_MIRAGE_exact_black_pct','delta_MIRAGE_other_response_pct'],
                  ['New MIRAGE, black %','New MIRAGE, other %','Lost MIRAGE %',
                   'Δ MIRAGE, black pp','Δ MIRAGE, other pp'])
        p('## Provenance')
        p()
        p('Fresh judgments use Torchcast Decision 4B v1.3, revision 004acea2e23056bc79415cfa69b9f3ea4254e6d0. '
          'The historical H5 and nonblack scored JSONLs supply original behavior and mid-layer readouts. '
          'The v27 cache supplies the historical mean-fill blur reference. Legacy black margins are joined only '
          'when paired responses and switch values agree. The image manifest records every donor, mask, and SHA-256. '
          'The historical target-missingness rubric describes a black box even for these newly judged mean-fill arms. '
          'The text-only judge had no access to either image and compared the response to the requested property. '
          'Whole-device memory peaks are the maximum of one-second samples.')
    tmp.replace(OUT / 'REPORT.md')


def main():
    design = h5.read_json(OUT / 'design.json')
    fresh_path = OUT / 'scored_new.jsonl'
    fresh = h5.read_jsonl(fresh_path) if fresh_path.exists() else []
    samples = design['samples']
    expected = sum(map(len,samples.values())) * (len(CONDITIONS)-1)
    if fresh and len(fresh) != expected:
        raise ValueError(f'Expected {expected} fresh judgments, found {len(fresh)}')
    cases = design['rows']
    nonempty = [r for r in cases.values() if r['moved_bg_pixel_fraction'] is not None]
    memory = {}
    if (OUT / 'device_memory.csv').exists():
        with (OUT / 'device_memory.csv').open() as source:
            for row in csv.reader(source):
                if len(row) == 3 and row[1].strip() in GPUS.values() and row[2].strip().isdigit():
                    gpu = row[1].strip()
                    memory[gpu] = max(memory.get(gpu,0),int(row[2]))
    summary = {
        'status':'complete' if fresh else 'historical data analyzed, fresh judgments pending',
        'provenance':{
            'design_manifest':str(OUT/'design.json'),
            'historical_switch_and_gray_responses':str(OLD/'h5_counterfactual_scored_{model}.jsonl'),
            'historical_meanfill_baseline':str(NONBLACK/'nonblack_scored_{model}.jsonl'),
            'historical_v27_readouts':str(V27/'scored_{model}.jsonl'),
            'new_judged_responses':str(fresh_path) if fresh else None,
        },
        'judge':{'model':'torchcast-decision-4b-v1.3','revision':'004acea2e23056bc79415cfa69b9f3ea4254e6d0',
                 'gpu_ids':[3,4], 'new_judged_response_rows':len(fresh)},
        'bootstrap':{'reps':NBOOT,'seed':SEED,'unit':'paired held-out question','interval':'percentile'},
        'design':{
            'unique_recipients':len(cases),
            'same_recipient_ids_for_both_models':len({tuple(qids) for qids in samples.values()}) == 1,
            'nonempty_background_n':len(nonempty),
            'full_frame_target_masks_n':len(cases)-len(nonempty),
            'D_moved_background_pct':boot([100*r['moved_bg_pixel_fraction'] for r in nonempty]),
            'legacy_blur_changed_background_pct':boot([100*r['legacy_blur_different_bg_pixel_fraction'] for r in nonempty]),
            'C_donor_box_visible_at_least_99_pct_n':sum(r['donors']['C']['visible_box_fraction'] >= .99 for r in cases.values()),
            'C_same_annotated_object_name_n':sum(canonical_val(r['object_orig']) == canonical_val(r['donors']['C']['object']) for r in cases.values()),
        },
        'peak_sampled_device_memory_MiB':memory,
        'torchcast_worker_memory':{
            gpu:h5.read_json(OUT / 'judging' / f'judge_memory_gpu{gpu}.json')
            for gpu in GPUS.values() if (OUT / 'judging' / f'judge_memory_gpu{gpu}.json').exists()
        },
        'models':{m:run_model(m,q,cases,fresh) for m,q in samples.items()},
    }
    dump(OUT / 'SUMMARY.json',summary)
    report(summary)


if __name__ == '__main__':
    main()
