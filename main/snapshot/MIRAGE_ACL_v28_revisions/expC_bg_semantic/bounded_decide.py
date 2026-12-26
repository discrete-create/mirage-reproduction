"""Run the official local CLI with a per-replica allocator ceiling."""
import json
import os
from pathlib import Path
import sys

DEPLOY = Path('@ROOT@/torchcast_decision_deploy')
sys.path.insert(0, str(DEPLOY))
import decide
import runtime

original_worker = runtime._worker


def bounded_worker(gpu, model, jobs, results):
    if gpu not in (3, 4):
        raise ValueError(f'GPU {gpu} is outside the experiment assignment')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    import torch
    torch.cuda.set_per_process_memory_fraction(
        78_500_000_000 / torch.cuda.get_device_properties(0).total_memory, 0
    )
    try:
        original_worker(gpu, model, jobs, results)
    finally:
        out = Path(__file__).resolve().parent / 'judging' / f'judge_memory_gpu{gpu}.json'
        out.write_text(json.dumps({
            'gpu': gpu, 'allocator_bytes': 78_500_000_000,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(0),
        }) + '\n')


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3,4':
        raise ValueError('Expected judging visibility of 3,4')
    runtime._worker = bounded_worker
    decide.main()
