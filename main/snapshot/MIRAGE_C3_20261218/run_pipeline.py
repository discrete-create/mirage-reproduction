"""Run C3 stages on the idle cards. Completed shards are resumable."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PYTHON=ROOT.parent/'torchcast_decision_deploy/.venv/bin/python'
ENV={**os.environ,'LD_LIBRARY_PATH':'@RUNTIME_LIB@','OMP_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1'}
LOG=ROOT/'EXPERIMENT_LOG.md'
LOGDIR=ROOT/'logs'
LOGDIR.mkdir(exist_ok=True)


def log(message):
    text=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}'
    print(text,flush=True)
    with LOG.open('a') as f:f.write('\n- '+text+'\n')


def run(script,*args,threads=1):
    command=[str(PYTHON),str(ROOT/script),*map(str,args)]
    env={**ENV,'OMP_NUM_THREADS':str(threads),'OPENBLAS_NUM_THREADS':str(threads)}
    log('Run '+subprocess.list2cmdline(command))
    subprocess.run(command,cwd=ROOT.parent,env=env,check=True)


def available():
    lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'],text=True)
    return [int(parts[0]) for line in lines.splitlines() if (parts:=line.split(',')) and int(parts[1])<=50 and int(parts[2])<10]


def gpus():
    while True:
        a=available()
        if a:return a
        log('All GPUs occupied; waiting before next GPU phase')
        time.sleep(20)


def gpu_snapshot(ids):
    return subprocess.check_output(['nvidia-smi','-i',','.join(map(str,ids)),
                                    '--query-gpu=timestamp,index,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)


def parallel(model,stage,script,base,extra,marker=None):
    base.mkdir(parents=True,exist_ok=True)
    existing=sorted(base.glob('shard_*_of_*'))
    cards=gpus()
    n=int(existing[0].name.rsplit('_',1)[1]) if existing else len(cards)
    indices=list(range(n))
    if script=='capture.py':
        complete=lambda i:(base/f'shard_{i}_of_{n}'/(marker or 'runtime.json')).exists()
    else:
        def complete(i):
            path=base/f'shard_{i}_of_{n}'/'done.json'
            if not path.exists():return False
            if script=='eval.py' and '--configs' in extra:
                config=Path(extra[extra.index('--configs')+1])
                with config.open('rb') as f:expected=hashlib.file_digest(f,'sha256').hexdigest()
                assert json.loads(path.read_text())['config_sha256']==expected
            return True
    pending=[i for i in indices if not complete(i)]
    if not pending:
        log(f'{model} {stage} already completed')
        return
    while pending:
        cards=gpus()
        running=[]
        logs=[]
        try:
            for i,gpu in zip(pending[:len(cards)],cards):
                if complete(i):continue
                f=(LOGDIR/f'{model}_{stage}_shard{i}.log').open('a')
                command=[str(PYTHON),str(ROOT/script),'--model',model,'--gpu',str(gpu),
                         '--shard',str(i),'--nshards',str(n),*extra]
                log('Launch '+subprocess.list2cmdline(command))
                child=subprocess.Popen(command,cwd=ROOT.parent,env=ENV,stdout=f,stderr=subprocess.STDOUT)
                logs.append(f)
                running.append((i,gpu,child))
            if not running:break
            with (LOGDIR/f'{model}_{stage}_memory.csv').open('a') as memory:
                while any(c.poll() is None for _,_,c in running):
                    current=[g for _,g,c in running if c.poll() is None]
                    if current:
                        snapshot=gpu_snapshot(current)
                        memory.write(snapshot)
                        memory.flush()
                        for line in snapshot.splitlines():
                            parts=line.split(',')
                            assert int(parts[2])*1024**2<80_000_000_000,('whole GPU memory cap',line)
                    time.sleep(2)
            failures=[(i,c.returncode) for i,_,c in running if c.wait()]
            if failures:raise RuntimeError(f'{model} {stage}: failed shards {failures}; inspect worker logs')
            assert all(complete(i) for i,_,c in running)
            pending=[i for i in pending if not complete(i)]
        finally:
            for i,gpu,c in running:
                if c.poll() is None:c.terminate()
            for _,_,c in running:c.wait()
            for f in logs:f.close()


def semantic(model,stage):
    if (ROOT/'evaluation'/model/stage/'scored.jsonl').exists():return
    cards=gpus()
    command=[str(PYTHON),str(ROOT/'semantic_eval.py'),'--model',model,'--stage',stage,'--gpus',','.join(map(str,cards))]
    log('Run '+subprocess.list2cmdline(command))
    child=subprocess.Popen(command,cwd=ROOT.parent,env=ENV)
    try:
        with (LOGDIR/f'{model}_{stage}_judge_memory.csv').open('a') as f:
            while child.poll() is None:
                snapshot=gpu_snapshot(cards)
                f.write(snapshot)
                f.flush()
                for line in snapshot.splitlines():
                    assert int(line.split(',')[2])*1024**2<80_000_000_000,('judge whole GPU memory cap',line)
                time.sleep(2)
        if child.wait():raise RuntimeError(f'{model} {stage} judge failed')
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


def one_model(model,start):
    fit=ROOT/'fit'/model
    capture=ROOT/'capture'/model
    if start=='capture':
        parallel(model,'capture','capture.py',capture,['--max-batch','128','--token-budget','48000'])
    elif start=='fit':
        assert all((p/'runtime.json').is_file() for p in capture.glob('shard_*_of_*'))
        assert len(list(capture.glob('shard_*_of_*')))>0
    if not (fit/'done.json').exists():
        run('fit.py','--model',model,threads=8)
    if not (fit/'pilot_configs.json').exists():
        run('analysis.py','--model',model,'--action','pilot')
    for stage in ('pilot','calibration','heldout'):
        config=fit/f'{stage}_configs.json'
        parallel(model,stage,'eval.py',ROOT/'evaluation'/model/stage,
                 ['--stage',stage,'--configs',str(config)])
        semantic(model,stage)
        if not (ROOT/'evaluation'/model/stage/'metrics.csv').exists():
            run('analysis.py','--model',model,'--action','analyze','--stage',stage)
        if stage!='heldout':
            following='calibration' if stage=='pilot' else 'heldout'
            if not (fit/f'{following}_configs.json').exists():
                run('analysis.py','--model',model,'--action','select','--stage',stage)
    parallel(model,'latency','latency.py',ROOT/'latency'/model,['--n-items','200'])
    run('report.py')
    log(f'{model} core completed')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True)
    ap.add_argument('--start',choices=('capture','fit'),default='capture')
    args=ap.parse_args()
    one_model(args.model,args.start)
