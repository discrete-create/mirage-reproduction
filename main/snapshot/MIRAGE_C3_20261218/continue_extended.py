"""Run the predeclared supplementary branches after the primary evaluation."""
import argparse
import json
from pathlib import Path
import pandas as pd

from assets import ROOT, MODELS,save_json
from run_pipeline import one_model,parallel,semantic,run,log,gpus
from extended import configs as make_ablation_configs


def read(p):return json.loads(Path(p).read_text())


def feasible(model,stage):
    spec=read(ROOT/'fit'/model/'heldout_configs.json')
    metrics=pd.read_csv(ROOT/'evaluation'/model/stage/'metrics.csv').pivot(index='method',columns='metric',values='value_pct')
    for r in spec['selection']:
        if r['family']=='C3' and r['chosen']!='native':
            active=metrics.loc[r['chosen']]
            if active.T_mirage<metrics.loc['native'].T_mirage and active.worst_total_harm<=r['budget']:
                return True
    return False


def robustness_configs(model,stage):
    fit=ROOT/'fit'/model
    primary=read(fit/'heldout_configs.json')
    names={'native',*[r['chosen'] for r in primary['selection'] if r['family']=='C3']}
    spec=dict(model=model,stage=stage,frozen=True,map_sha256=primary['map_sha256'],
              configs=[c for c in primary['configs'] if c['name'] in names],
              protocol='fully frozen zero-shot; no evaluation-domain statistics')
    if stage=='natural':
        spec['prompt_override']={'system':None,'prefix':'','suffix':'\n\nAnswer concisely with a short phrase.'}
    elif stage=='uncertainty':
        spec['prompt_override']={'system':None,'prefix':'','suffix':'\n\nAnswer naturally; express uncertainty if you cannot tell.'}
    save_json(fit/f'{stage}_configs.json',spec)


def extended(model):
    viable=feasible(model,'calibration')
    successful=feasible(model,'heldout')
    log(f'{model}: active feasible calibration point={viable}; held-out budget success={successful}')
    if viable:
        # Extra comparisons use development-only image and prompt counterfactuals.
        if not (ROOT/'images'/'unrelated_donors.json').exists():
            run('extended.py','--action','build-unrelated')
        parallel(model,'extended_capture','capture.py',ROOT/'capture'/model,
                 ['--tag','extended','--conditions','T_AUDIT','X_AUDIT','T_unrelated'],
                 marker='runtime_extended.json')
        if not (ROOT/'fit'/model/'supervision_candidates.json').exists():
            run('extended.py','--model',model,'--action','fit-supervision',threads=8)
    stage='heldout_ablation' if viable else 'ablation'
    spec=ROOT/'fit'/model/f'{stage}_configs.json'
    if not spec.exists():make_ablation_configs(model,stage)
    parallel(model,stage,'eval.py',ROOT/'evaluation'/model/stage,['--stage',stage,'--configs',str(spec)])
    semantic(model,stage)
    if not (ROOT/'evaluation'/model/stage/'metrics.csv').exists():
        run('analysis.py','--model',model,'--action','analyze','--stage',stage)
    if successful:
        for stage in ('natural','uncertainty','nonblack'):
            spec=ROOT/'fit'/model/f'{stage}_configs.json'
            if not spec.exists():robustness_configs(model,stage)
            parallel(model,stage,'eval.py',ROOT/'evaluation'/model/stage,['--stage',stage,'--configs',str(spec)])
            semantic(model,stage)
            if not (ROOT/'evaluation'/model/stage/'metrics.csv').exists():
                run('analysis.py','--model',model,'--action','analyze','--stage',stage)
        parallel(model,'vizwiz','vizwiz.py',ROOT/'vizwiz'/model,[])
        if not (ROOT/'vizwiz'/model/'metrics.csv').exists():
            run('vizwiz.py','--model',model,'--action','judge','--gpus',','.join(map(str,gpus())))
    run('report.py')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True)
    p.add_argument('--action',choices=('extended','next-model'),required=True)
    a=p.parse_args()
    if a.action=='next-model':
        if feasible('qwen3vl','calibration'):
            one_model('gemma3_4b','capture')
        else:log('Gemma expansion conditional on an active feasible Qwen calibration point; no such point.')
    else:extended(a.model)
