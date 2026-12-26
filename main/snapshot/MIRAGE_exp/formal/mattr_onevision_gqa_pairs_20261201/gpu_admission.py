"""Select experiment GPUs, including GPU 2 with its known idle image service."""

from collections import defaultdict
from subprocess import check_output


def query(field):
    return [tuple(value.strip() for value in row.split(",")) for row in check_output(
        ["nvidia-smi", field, "--format=csv,noheader,nounits"], text=True, timeout=8).splitlines()]


def compute_processes():
    grouped = defaultdict(dict)
    for uuid, pid, name, memory in query("--query-compute-apps=gpu_uuid,pid,process_name,used_memory"):
        grouped[uuid][int(pid)] = name, int(memory)
    return grouped


def admit(index, memory, utilization, processes):
    if utilization != 0:
        return False
    if not processes:
        return memory <= 256
    if index == 2 and memory <= 1024 and len(processes) == 1:
        name, process_memory = next(iter(processes.values()))
        return "/video_generate/runtime/" in name and "/venvs/comfy/" in name and process_memory <= 1000
    return False


def available_inventory():
    processes = compute_processes()
    eligible = []
    for index, uuid, memory, util in query("--query-gpu=index,uuid,memory.used,utilization.gpu"):
        index, memory, util = int(index), int(memory), int(util)
        active = processes[uuid]
        if 0 <= index < 8 and admit(index, memory, util, active):
            eligible.append((index, uuid, memory, frozenset(active)))
    # Prefer completely idle cards and retain the existing ranks when adding GPU 2.
    eligible.sort(key=lambda card: (bool(card[3]), card[0]))
    return {index: (uuid, memory * 2**20, pids) for index, uuid, memory, pids in eligible}
