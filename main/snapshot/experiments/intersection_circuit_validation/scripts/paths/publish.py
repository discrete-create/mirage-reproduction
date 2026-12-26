"""Publish complete primary/secondary results, provenance, and paper-ready tables."""
import hashlib
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'config/paths/mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import OUT, SUMMARY, ROOT, BASE, S7, P0, MODELS, EXPS, historical, read_jsonl

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def json_write(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def main():
    stages=[s for s in ('p0','secondary') if (SUMMARY/f'{s}.json').exists()]
    if not stages:raise RuntimeError('No completed primary statistics.')
    all_rows=[];all_stats=[];all_comparisons=[];sources={}
    for phase in stages:
        r=json.loads((SUMMARY/f'{phase}.json').read_text());all_stats+=r['results'];all_comparisons+=r['paired_comparisons']
        for model in MODELS:
            for exp in EXPS:
                p=OUT/model/phase/exp/'scored.jsonl';sources[str(p)]=sha(p)
                data=pd.DataFrame(read_jsonl(p));data['phase']=phase
                done=json.loads((p.parent/'done.json').read_text())
                keys=list(zip(data.question_id,data.condition_name))
                assert len(keys)==len(set(keys)) and set(keys)=={(q,a) for q in done['qids'] for a in done['arms']}
                assert len(done['qids'])==2000 and data.source_image_id.nunique()==1768
                assert data.semantic_label.isin(['MIRAGE','ABSTAIN','OTHER']).all()
                config=ROOT/'config/paths'/f'{model}.json'
                if exp=='E5_clean' and (config.parent/f'{model}_extended.json').exists():config=config.parent/f'{model}_extended.json'
                meta=json.loads(config.read_text())
                data['model_revision']=meta['revision']
                data['frozen_basis_sha256']=meta['compact_hash']
                data['all_head_basis_sha256']=meta['all_head_hash']
                ext=config.parent/f'{model}_extended.json'
                if phase=='p0' and ext.exists():
                    implementation=json.loads(ext.read_text())['source_hashes'][str(ROOT/'scripts/paths/runner.py')]
                    data['implementation_sha256']=implementation
                data['analysis_experiment']=np.where(data.condition_name.str.startswith('split_'),'E8',data.experiment)
                all_rows.append(data)
    df=pd.concat(all_rows,ignore_index=True)
    # Arrow can infer only uniform physical column types; all fields are scalar/list JSON.
    parquet=OUT/('complete.parquet' if 'secondary' in stages else 'primary.parquet')
    tmp=parquet.with_suffix('.tmp');df.to_parquet(tmp,index=False);tmp.replace(parquet)
    stats=pd.DataFrame(all_stats);stats.to_csv(SUMMARY/'all_completed_statistics.csv',index=False)
    pd.DataFrame(all_comparisons).to_csv(SUMMARY/'all_paired_comparisons.csv',index=False)
    for m in MODELS:
        for p in [S7/'p1_upstream'/f'scored_{m}.jsonl',S7/'p2_swap'/f'scored_{m}.jsonl',S7/'p3_blur'/f'scored_{m}.jsonl',P0/'per_sample_results.parquet']:
            if str(p) not in sources:sources[str(p)]=sha(p)
    json_write(SUMMARY/'source_provenance.json',dict(sources=sources,statistics='paired image cluster bootstrap 10000 draws seed 0',stages=stages,legacy_blur='Table 13: intact original blurred then target blacked',clean_blur='mean-filled target before 64-sigma Gaussian blur, then black mask'))
    t=stats[(stats.family=='C_r4')&stats.metric.isin(['margin','ABSTAIN','MIRAGE'])].copy()
    figures=ROOT/'figures/path_results';figures.mkdir(parents=True,exist_ok=True)
    for metric in ('margin','ABSTAIN','MIRAGE'):
        q=t[t.metric==metric].reset_index(drop=True)
        fig,ax=plt.subplots(figsize=(7,7))
        for i,r in q.iterrows():
            lo,hi=r.ratio_ci
            if lo is not None:ax.hlines(i,lo,hi,color='tab:blue')
            if r.ratio_pct is not None:ax.plot(r.ratio_pct,i,'o',color='tab:blue')
            if r.HX_ratio_pct is not None:ax.plot(r.HX_ratio_pct,i,'D',color='tab:orange',markersize=4)
        ax.set_yticks(range(len(q)),[f'{r.experiment} {r.model} {r.direction}' for r in q.itertuples()],fontsize=8)
        ax.axvline(0,color='gray',lw=.8);ax.axvline(100,color='gray',lw=.8,ls=':')
        ax.set_xlabel('Signed percentage of paired free effect')
        ax.set_title(f'{metric} | C (blue circle), H_X (orange diamond)')
        ax.invert_yaxis();fig.tight_layout();fig.savefig(figures/f'{metric}.pdf');fig.savefig(figures/f'{metric}.png',dpi=200);plt.close(fig)
    tables=ROOT/'paper_tables/path_results';tables.mkdir(parents=True,exist_ok=True)
    lines=[r'\begin{tabular}{lllrrrr}',r'\toprule',r'Model & Experiment & Outcome & Free & Block (\%) & Rescue (\%) & $|C|/|H_X|$ \\',r'\midrule']
    for (m,e,metric),g in t.groupby(['model','experiment','metric']):
        b=g[g.direction=='block'].iloc[0];r=g[g.direction=='rescue'].iloc[0]
        def fmt(x):return '--' if x is None or not np.isfinite(x) else f'{x:.1f}'
        def ratio(x):return f'{fmt(x.ratio_pct)} [{fmt(x.ratio_ci[0])}, {fmt(x.ratio_ci[1])}]'
        lines.append(' & '.join([m.replace('_',r'\_'),e.replace('_',r'\_'),metric,fmt(b.free),ratio(b),ratio(r),f'{fmt(b.retention)}/{fmt(r.retention)}'])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (tables/'primary.tex').write_text('\n'.join(lines)+'\n')
    t.to_csv(tables/'primary.csv',index=False)
    if 'secondary' in stages:
        secondary=stats[stats.phase.eq('secondary')]
        secondary.to_csv(tables/'secondary.csv',index=False)
        q=secondary[secondary.experiment.isin(['E6','E8'])&secondary.metric.eq('margin')&~secondary.family.str.startswith('random_') | (secondary.experiment.eq('E6')&secondary.metric.eq('margin')&secondary.family.eq('random_mean'))].reset_index(drop=True)
        fig,ax=plt.subplots(figsize=(7,8))
        for i,r in q.iterrows():
            lo,hi=r.ratio_ci
            if lo is not None:ax.hlines(i,lo,hi,color='tab:blue')
            if r.ratio_pct is not None:ax.plot(r.ratio_pct,i,'o',color='tab:blue')
        ax.set_yticks(range(len(q)),[f'{r.model} {r.family} {r.direction}' for r in q.itertuples()],fontsize=7)
        ax.axvline(0,color='gray',lw=.8);ax.axvline(100,color='gray',lw=.8,ls=':')
        ax.set_xlabel('Signed percentage of paired free effect');ax.set_title('Background replacement secondary arms')
        ax.invert_yaxis();fig.tight_layout();fig.savefig(figures/'background_secondary.pdf');fig.savefig(figures/'background_secondary.png',dpi=200);plt.close(fig)
    report = [
        '# Path results',
        '',
        f'Completed phases {", ".join(stages)} with {len(df):,} per-question forward records.',
        'The signed effects use 10,000 paired image-cluster bootstrap draws with seed 0.',
        'See summary/paths/all_completed_statistics.csv for effects and confidence intervals.',
        'See summary/paths/source_provenance.json for the hashes of the inputs.',
        '',
        '## Denominator checks',
        '',
    ]
    unstable = stats[stats.near_zero]
    for r in unstable.itertuples():
        report.append(f'- {r.model} {r.experiment} {r.family} {r.metric} {r.direction}, free {r.free:.3f}, absolute {r.absolute_effect:.3f}.')
    report_path = SUMMARY / 'PATHS.md'
    report_tmp = report_path.with_suffix('.tmp')
    report_tmp.write_text('\n'.join(report)+'\n')
    report_tmp.replace(report_path)
    print('Published',len(df),'per-question rows and',len(stats),'mediation statistics',flush=True)
if __name__=='__main__':main()
