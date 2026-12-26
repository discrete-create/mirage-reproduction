"""Durable, resumable queue for the requested remaining C3 work."""
import json
import subprocess
import sys
import time
from pathlib import Path

from assets import ROOT, MODELS, save_json
from run_pipeline import ENV, log


STEPS = [
    (f'{model}_strength_scan', 'strength_scan.py', ['--models',model], ROOT/'evaluation'/model/'strength_scan'/'metrics.csv')
    for model in MODELS
] + [
    (f'{model}_extended', 'continue_extended.py', ['--model',model,'--action','extended'], ROOT/'evaluation'/model/'heldout_ablation'/'metrics.csv')
    for model in MODELS
] + [
    (f'{model}_sequential', 'sequential_fit.py', ['--model',model,'--action','fit'], ROOT/'evaluation'/model/'sequential'/'metrics.csv')
    for model in MODELS
]


def main():
    status_path=ROOT/'results'/'deployment_status.json'
    status={}
    for name,script,args,receipt in STEPS:
        status[name]=dict(state='queued',receipt=str(receipt))
    save_json(status_path,status)
    for name,script,args,receipt in STEPS:
        for attempt in range(1,4):
            status[name].update(state='running',attempt=attempt,updated=time.strftime('%F %T'))
            save_json(status_path,status)
            log(f'Deploy {name} attempt {attempt}')
            with (ROOT/'logs'/f'deploy_{name}.log').open('a') as output:
                result=subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT.parent,
                                      env=ENV,stdout=output,stderr=subprocess.STDOUT)
            if result.returncode==0 and receipt.is_file():
                status[name].update(state='complete',updated=time.strftime('%F %T'))
                break
            status[name].update(state='retry_pending',exit_code=result.returncode,
                                updated=time.strftime('%F %T'))
            save_json(status_path,status)
            if attempt<3:time.sleep(20)
        else:
            status[name].update(state='failed',updated=time.strftime('%F %T'))
        save_json(status_path,status)
    log('Remaining C3 queue ended: '+json.dumps({k:v['state'] for k,v in status.items()}))
    sys.exit(any(v['state']!='complete' for v in status.values()))


if __name__=='__main__':main()
