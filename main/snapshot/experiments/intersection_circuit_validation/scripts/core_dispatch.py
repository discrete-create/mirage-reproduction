"""Resume main-agent experiment jobs with bounded retries and device telemetry."""
import os,sys,time,subprocess,fcntl,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parents[1];LOG=ROOT/'logs'
TC=BASE/'torchcast_decision_deploy/.venv/bin/python'
PYTHON={'qwen3vl':TC,'gemma3_4b':TC,'qwen35_9b':TC,'gemma4_12b':BASE/'MIRAGE_exp/formal/mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204/.venv-vllm/bin/python'}
P0=('E1_p0','E2_ORIG_p0','E2_AUDIT_p0');P1=('E1_p1','E2_ORIG_p1','E2_AUDIT_p1','E7_nat','E7_nat_textdonor','E7_unc','E7_unc_necessity');EXT=('E1_extension',)
PLANS={0:[('qwen3vl','p0',P0),('qwen3vl','p1',P1),('qwen35_9b','extension',EXT)],4:[('gemma3_4b','p0',P0),('gemma3_4b','p1',P1),('gemma4_12b','extension',EXT)],5:[('qwen35_9b','extension',EXT)],7:[('gemma4_12b','extension',EXT)]}
ENV={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
def atomic(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def complete(model,stages,key='done.json'):
    return all((ROOT/'per_sample_results/core'/model/s/key).is_file() for s in stages)
def card_memory():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines();return {int(x[0]):(int(x[1]),int(x[2])) for row in rows if (x:=row.split(','))}
def running(model):
    with (LOG/f'core_{model}.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return False
        except BlockingIOError:return True

def worker(gpu):
    import traceback
    state=LOG/f'core_dispatch_gpu{gpu}.json'; status=lambda **kw:atomic(state,{'gpu':gpu,'updated':time.strftime('%F %T'),**kw})
    with (LOG/f'core_dispatch_gpu{gpu}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for model,phase,stages in PLANS[gpu]:
            # Existing P0 foreground jobs are adopted through durable shard receipts and locks.
            while running(model):status(state='waiting_for_existing',model=model,phase=phase);time.sleep(8)
            for attempt in range(3):
                if complete(model,stages):break
                while card_memory()[gpu][0] > (30000 if gpu in (5,7) else 6000) or (gpu not in (5,7) and card_memory()[gpu][1]>10):
                    status(state='waiting_for_gpu',model=model,phase=phase);time.sleep(15)
                path=LOG/f'core_{model}_{phase}_dispatch{attempt}.log'
                with path.open('a') as f:
                    cmd=[str(PYTHON[model]),'-Bu',str(ROOT/'scripts/core_runner.py'),'run','--model',model,'--gpu',str(gpu),'--phase',phase]
                    p=subprocess.Popen(cmd,cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT)
                    status(state='generating',model=model,phase=phase,pid=p.pid,attempt=attempt,log=str(path))
                    while p.poll() is None:
                        memory,util=card_memory()[gpu]
                        with (LOG/f'core_gpu{gpu}_telemetry.csv').open('a') as tele:tele.write(f'{time.time()},{model},{phase},{p.pid},{memory},{util}\n')
                        if memory*1024**2>80_000_000_000:p.terminate();break
                        time.sleep(5)
                    rc=p.wait()
                if rc==0 and complete(model,stages):break
                status(state='retry',model=model,phase=phase,rc=rc,attempt=attempt,log=str(path))
            if not complete(model,stages):
                status(state='failed_generation',model=model,phase=phase);return 1
            for attempt in range(3):
                if complete(model,stages,'score_receipt.json'):break
                while card_memory()[gpu][0] > (30000 if gpu in (5,7) else 6000) or (gpu not in (5,7) and card_memory()[gpu][1]>10):
                    status(state='waiting_for_judge_gpu',model=model,phase=phase);time.sleep(15)
                path=LOG/f'core_judge_{model}_{phase}_{attempt}.log'
                with path.open('a') as f:
                    p=subprocess.Popen([str(TC),'-Bu',str(ROOT/'scripts/core_judge.py'),'--model',model,'--gpus',str(gpu)],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT)
                    status(state='judging',model=model,phase=phase,pid=p.pid,log=str(path));rc=p.wait()
                if rc==0 and complete(model,stages,'score_receipt.json'):break
            if not complete(model,stages,'score_receipt.json'):
                status(state='failed_judging',model=model,phase=phase);return 1
            subprocess.run([str(TC),'-Bu',str(ROOT/'scripts/core_stats.py')],cwd=ROOT,env={**ENV,'CUDA_VISIBLE_DEVICES':''},check=False)
            status(state='phase_complete',model=model,phase=phase)
        status(state='complete');return 0
if __name__=='__main__':
    sys.exit(worker(int(sys.argv[1])))
