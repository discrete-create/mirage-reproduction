"""Wave 1 process isolation and checked local judging. No ML imports at startup."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
TC = ROOT.parents[1] / "torchcast_decision_deploy"
ALLOWED = frozenset("01234567")
REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"
ALLOCATOR_BYTES = 76_000_000_000
sys.dont_write_bytecode = True


def check_gpu_allowed(gpus):
    ids = str(gpus).split(",")
    if not set(ids) <= ALLOWED or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid Wave 1 GPU list: {gpus!r}")


def isolate(gpu=""):
    if gpu:
        check_gpu_allowed(gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", MIRAGE_MATTR_ALLOCATOR_BYTES=str(ALLOCATOR_BYTES))
    runtime_dir = ROOT / ".runtime"
    runtime_dir.mkdir(exist_ok=True)
    cache = Path(tempfile.mkdtemp(prefix=f"{gpu or 'cpu'}-", dir=runtime_dir))
    tempfile.tempdir = str(cache)
    for key in ("TMPDIR", "TMP", "TEMP"):
        os.environ[key] = str(cache)
    for key in ("TRITON_CACHE_DIR", "TRITON_HOME", "CUDA_CACHE_PATH", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "HF_HOME", "HF_HUB_CACHE",
                "HF_MODULES_CACHE", "XDG_CACHE_HOME", "MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        os.environ[key] = str(cache / key)


def prepare(script, main):
    if not __debug__:
        raise RuntimeError("Wave 1 requires enabled integrity assertions")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--tc-gpus", default="0")
    parser.add_argument("--model", choices=("qwen3vl", "gemma3_4b"))
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--build-imgs", action="store_true")
    args, _ = parser.parse_known_args(sys.argv[1:] if main else [])
    check_gpu_allowed(args.tc_gpus)
    if args.gpu not in ALLOWED or not 0 <= args.shard_idx < args.num_shards <= 2000:
        raise ValueError("Invalid GPU or shard index/count")
    worker = main and args.model and not (args.analyze or args.build_imgs)
    isolate(args.gpu if worker else "")
    if main:
        # Reject overlapping writers, including duplicate manually launched shards.
        tag = f"{args.model}-{args.shard_idx}" if worker else "analysis"
        global _lock, _stage_lock
        _stage_lock = (ROOT / ".runtime" / f"{Path(script).stem}.lock").open("a")
        fcntl.flock(_stage_lock, (fcntl.LOCK_SH if worker else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        _lock = (ROOT / ".runtime" / f"{Path(script).stem}-{tag}.lock").open("a")
        fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def activate(gpu):
    if gpu not in ALLOWED or os.environ["CUDA_VISIBLE_DEVICES"] != gpu:
        raise ValueError("Worker visibility must be fixed before importing torch")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    torch.cuda.set_per_process_memory_fraction(min(1., ALLOCATOR_BYTES / torch.cuda.get_device_properties(0).total_memory), 0)


def peak():
    import torch
    return {"cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


def judge_worker(gpu, model, jobs, results):
    # Spawned fresh by the official runtime. Bind before any CUDA imports.
    import runtime
    isolate(str(gpu))
    activate(str(gpu))
    try:
        runtime._worker(gpu, model, jobs, results)
    finally:
        print(f"Torchcast GPU {gpu} {peak()}", flush=True)


def run_torchcast(cases, output, gpus):
    from common import read_jsonl
    check_gpu_allowed(gpus)
    subprocess.run([str(TC / ".venv/bin/python"), "-B", str(Path(__file__).resolve()),
                    "--input", str(cases), "--output", str(output), "--gpus", gpus, "--overwrite"],
                   cwd=ROOT, check=True)
    for case, row in zip(read_jsonl(cases), read_jsonl(output), strict=True):
        meta = row["_torchcast"]
        assert row["id"] == case["id"] and str(meta["gpu"]) in gpus.split(",")
        assert meta["revision"] == REVISION and meta["model"] == "torchcast-decision-4b-v1.3"


def score_rows_with_torchcast(rows, work_dir, gpus, default_condition="T"):
    import tc_judge_helper
    check_gpu_allowed(gpus)
    with patch.object(tc_judge_helper, "run_torchcast", run_torchcast):
        return tc_judge_helper.score_rows_with_torchcast(
            rows, work_dir, gpus=gpus, default_condition=default_condition)


if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(TC))
    if __name__ == "__main__":
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--gpus", required=True)
        parser.add_argument("--input", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--overwrite", action="store_true")
        args = parser.parse_args()
        if not Path(args.output).resolve().is_relative_to(ROOT):
            parser.error("Judge output must stay under Wave 1")
        check_gpu_allowed(args.gpus)
        isolate()
        import runtime
        import decide
        runtime._worker = judge_worker
        decide.main()


def shard_files(directory, pattern):
    """Accept exactly one complete layout. Ignore unpublished temporary files."""
    import re
    files = list(directory.glob(pattern.format(i="*", n="*")))
    if not files:
        raise FileNotFoundError(f"No shards for {directory}/{pattern}")
    match = re.fullmatch(re.escape(pattern).replace(r"\{i\}", r"([0-9]+)").replace(r"\{n\}", r"([0-9]+)"), files[0].name)
    if not match or not 1 <= int(match[2]) <= 2000:
        raise ValueError(f"Bad shard name {files[0]}")
    n = int(match[2])
    expected = [directory / pattern.format(i=i, n=n) for i in range(n)]
    if set(files) != set(expected):
        raise ValueError(f"Incomplete or mixed layouts for {directory}/{pattern}")
    return expected


def judge_or_resume(rows, scored_path, gpus):
    from common import read_jsonl, write_jsonl
    if scored_path.is_file():
        scored = read_jsonl(scored_path)
        if len(rows) == len(scored) and all(
            s.get("judge_revision") == REVISION and "semantic_behavior" in s
            and "semantic_gold" in s and r.items() <= s.items()
            for r, s in zip(rows, scored)
        ):
            return scored
    score_rows_with_torchcast(rows, scored_path.parent / "judging" / rows[0]["model_key"],
                              gpus=gpus, default_condition="T")
    for row in rows:
        row.update(judge="Torchcast Decision 4B v1.3", judge_revision=REVISION)
    write_jsonl(scored_path, rows)
    return rows
