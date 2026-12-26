"""Official Torchcast CLI with one per-card allocator budget below the whole-card cap."""
import os,sys,json,subprocess
from pathlib import Path
TC=Path('@ROOT@/torchcast_decision_deploy');sys.path.insert(0,str(TC))
import runtime
original=runtime._worker

def capped(gpu,model,jobs,results):
    os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID';os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    import torch
    caps=json.loads(os.environ['INTERSECTION_TORCHCAST_CAPS'])
    torch.cuda.set_per_process_memory_fraction(min(1.,caps[str(gpu)]/torch.cuda.get_device_properties(0).total_memory))
    try:original(gpu,model,jobs,results)
    finally:print('Torchcast peak',gpu,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__':
    import decide
    runtime._worker=capped;decide.main()
