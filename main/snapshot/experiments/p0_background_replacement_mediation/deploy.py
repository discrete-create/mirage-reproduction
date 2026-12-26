"""Detached, resumable GPU scheduler; global 32-question sanity gate per model."""
import json,os,sys,subprocess,time,fcntl
from pathlib import Path
from worker import OUT,BASE,MODELS,atomic,read
PY=BASE/'torchcast_decision_deploy/.venv/bin/python'
ENV={**os.environ,'LD_LIBRARY_PATH':'@RUNTIME_LIB@','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','MPLCONFIGDIR':str(OUT/'config'/'mpl')}

def gpus():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 return [int(x[0]) for l in s.splitlines() if (x:=l.split(',')) and int(x[1])<=50 and int(x[2])<10]

def log(s):print(time.strftime('%F %T'),s,flush=True)
def spawn(script,args,name):
 f=(OUT/'logs'/f'{name}.log').open('a');cmd=[str(PY),str(OUT/script),*map(str,args)];log('launch '+subprocess.list2cmdline(cmd));return subprocess.Popen(cmd,cwd=BASE,env=ENV,stdout=f,stderr=subprocess.STDOUT),f

def status(state,**kw):atomic(OUT/'deployment_status.json',dict(state=state,updated=time.strftime('%F %T'),**kw))
def active_sanity(model):
 for proc in Path('/proc').glob('[0-9]*/cmdline'):
  try:cmd=proc.read_bytes().split(b'\x00')
  except (OSError,PermissionError):continue
  if str(OUT/'worker.py').encode() in cmd and b'--sanity' in cmd and model.encode() in cmd:return True
 return False

def main():
 with (OUT/'deployment.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (OUT/'config'/'design_audit.json').exists():subprocess.run([str(PY),str(OUT/'worker.py'),'--prepare'],env=ENV,check=True)
  status('sanity')
  for model in MODELS:
   receipt=OUT/'config'/f'sanity_{model}.json'
   while not receipt.exists() and active_sanity(model):time.sleep(10)
   if not receipt.exists():
    for attempt in range(3):
     while not (available:=gpus()):time.sleep(20)
     c,f=spawn('worker.py',['--model',model,'--gpu',available[0],'--sanity'],f'sanity_{model}_retry');rc=c.wait();f.close()
     if rc==0 and receipt.exists():break
    else:raise RuntimeError(f'{model} sanity failed; inspect logs')
   assert read(receipt)['passed'] and read(receipt)['n']==32
  atomic(OUT/'sanity_check_report.json',{m:read(OUT/'config'/f'sanity_{m}.json') for m in MODELS})
  status('end_to_end_smoke')
  pending=[m for m in MODELS if not (OUT/'smoke'/m/'shard_0_of_1'/'done.json').exists()]
  while pending:
   while not (cards:=gpus()):time.sleep(10)
   jobs=[]
   for model,gpu in zip(pending,cards):
    c,f=spawn('worker.py',['--model',model,'--gpu',gpu,'--smoke-full','--batch',2],f'smoke_final_{model}');jobs.append((model,c,f))
   for model,c,f in jobs:
    rc=c.wait();f.close();assert rc==0,f'{model} full smoke failed'
    pending.remove(model)
  import numpy as np
  checks={}
  for model in MODELS:
   path=OUT/'smoke'/model/'shard_0_of_1';rec=read(path/'done.json');assert rec['n']==2 and len(rec['arms'])==30
   records=[json.loads(l) for f in path.glob('*.jsonl') for l in f.open()];assert len(records)==60 and len({(x['question_id'],x['condition_name']) for x in records})==60
   with np.load(path/'00000.npz',allow_pickle=False) as data:
    assert len(data['qids'])==2 and data['A_heads'].shape==data['B_heads'].shape and data['A_first_logits'].shape==data['B_first_logits'].shape and np.isfinite(data['A_first_logits']).all() and np.isfinite(data['B_first_logits']).all()
   while not (cards:=gpus()):time.sleep(10)
   c,f=spawn('analyze.py',['--judge',model,'--gpus',str(cards[0]),'--smoke'],f'smoke_judge_{model}');rc=c.wait();f.close();assert rc==0,f'{model} smoke judge failed'
   scored=[json.loads(l) for l in (OUT/'smoke_judging'/model/'scored.jsonl').open()];assert len(scored)==60 and all(x['judge_revision']=='004acea2e23056bc79415cfa69b9f3ea4254e6d0' for x in scored)
   checks[model]=dict(n_questions=2,n_conditions=30,n_rows=60,donor_cache_verified=True,semantic_judge_verified=True)
  atomic(OUT/'config'/'end_to_end_smoke.json',checks)
  log('All generation controls, donor caches and Torchcast scoring passed end-to-end checks')

  # Put each free card to work, roughly evenly splitting the two models. Stable shards resume.
  while len(available:=gpus())<2:time.sleep(15)
  counts={}
  for i,m in enumerate(MODELS):
   folder=OUT/'shards'/m;folder.mkdir(parents=True,exist_ok=True);existing=list(folder.glob('shard_*_of_*'))
   counts[m]=int(existing[0].name.rsplit('_',1)[1]) if existing else (len(available)+1-i)//2
   for j in range(counts[m]):(folder/f'shard_{j}_of_{counts[m]}').mkdir(exist_ok=True)
  tasks=[(m,j) for j in range(max(counts.values())) for m in MODELS if j<counts[m]]
  def complete(m,j):return (OUT/'shards'/m/f'shard_{j}_of_{counts[m]}'/'done.json').exists()
  attempts={key:0 for key in tasks};running={};status('generation',shards=counts)
  while not all(complete(*key) for key in tasks):
   for key,(gpu,process,f) in list(running.items()):
    result=process.poll()
    if result is None:continue
    f.close();del running[key];log(f'{key} exited {result}')
    if not complete(*key) and attempts[key]>=3:raise RuntimeError(f'{key} failed after 3 attempts')
   free=[gpu for gpu in gpus() if gpu not in {v[0] for v in running.values()}]
   for key,gpu in zip([k for k in tasks if k not in running and not complete(*k)],free):
    model,j=key;attempts[key]+=1;c,f=spawn('worker.py',['--model',model,'--gpu',gpu,'--shard',j,'--nshards',counts[model],'--batch',128],f'{model}_shard{j}');running[key]=(gpu,c,f)
   status('generation',shards=counts,done=sum(complete(*k) for k in tasks),total=len(tasks),running=[dict(model=k[0],shard=k[1],gpu=v[0],pid=v[1].pid) for k,v in running.items()])
   if running:
    with (OUT/'logs'/'device_memory.csv').open('a') as f:
     f.write(subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True))
   time.sleep(10)
  for _,c,f in running.values():c.wait();f.close()
  for m in MODELS:
   status('judging',model=m)
   for attempt in range(3):
    while not (cards:=gpus()):time.sleep(15)
    c,f=spawn('analyze.py',['--judge',m,'--gpus',','.join(map(str,cards))],f'judge_{m}');rc=c.wait();f.close()
    if rc==0:break
   else:raise RuntimeError(f'{m} judge failed')
  status('analysis');c,f=spawn('analyze.py',[],'analysis');rc=c.wait();f.close();assert rc==0
  for name in ('per_sample_results.parquet','mediation_summary.csv','random_seed_results.csv','bootstrap_results.json','behavior_transition_results.csv','report.md','paper_table.tex'):assert (OUT/name).is_file(),name
  status('complete',shards=counts);log('All mediation stages completed')

if __name__=='__main__':
 try:main()
 except Exception as ex:status('failed',error=repr(ex));raise
