"""Eight independent official BF16 model replicas, with length-aware batching."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model"
REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"


def configure(model):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache/triton"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.path.insert(0, str(model))


def _worker(gpu, model, jobs, results):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    configure(model)
    try:
        import torch
        torch.set_num_threads(4)
        from torchcast_decision import TorchcastDecision
        engine = TorchcastDecision(str(model), device="cuda:0", graphs=False,
                                  images=False, max_length=16384)
        results.put(("ready", gpu, None))
    except BaseException:
        results.put(("fatal", gpu, traceback.format_exc()))
        return

    def infer(items, budget):
        engine.max_batch_tokens = budget
        try:
            answers = engine.decide_batch([(r["state"], r["questions"]) for _, r in items])
            return [(idx, {**record, "answers": ans, "_torchcast": {
                "model": "torchcast-decision-4b-v1.3", "revision": REVISION, "gpu": gpu,
            }}) for (idx, record), ans in zip(items, answers)]
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "Triton Error [CUDA]: invalid argument" not in str(exc):
                raise
            if len(items) == 1 and budget <= 16384:
                raise
        # Leave the exception handler before retrying: its traceback can retain
        # large forward activations until the handler has finished.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        reduced = max(16384, budget // 2)
        if len(items) == 1:
            return infer(items, reduced)
        mid = len(items) // 2
        return infer(items[:mid], reduced) + infer(items[mid:], reduced)

    while True:
        job = jobs.get()
        if job is None:
            return
        jid, items, budget = job
        try:
            start = time.perf_counter()
            out = infer(items, budget)
            results.put(("done", jid, (out, time.perf_counter() - start, gpu)))
        except BaseException:
            results.put(("error", jid, traceback.format_exc()))


class DecisionPool:
    def __init__(self, gpus="0,1,2,3,4,5,6,7", model=MODEL, tuning=None):
        self.model = Path(model).resolve()
        configure(self.model)
        from transformers import AutoTokenizer
        from torchcast_decision import jevfmt
        self.tok = AutoTokenizer.from_pretrained(str(self.model), local_files_only=True)
        self.fmt = jevfmt
        self.tuning = tuning or json.loads((ROOT / "batch_config.json").read_text())
        self.gpus = [int(g) for g in gpus.split(",")]
        if len(set(self.gpus)) != len(self.gpus) or not self.gpus:
            raise ValueError("gpus must list unique GPU indices")
        self.lock = threading.Lock()
        ctx = mp.get_context("spawn")
        self.jobs, self.results = ctx.Queue(), ctx.Queue()
        self.workers = [ctx.Process(target=_worker, args=(g, self.model, self.jobs, self.results)) for g in self.gpus]
        try:
            for worker in self.workers:
                worker.start()
            for _ in self.workers:
                kind, gpu, detail = self._receive(timeout=1800)
                if kind != "ready":
                    raise RuntimeError(f"GPU {gpu} initialization failed: {detail}")
                print(f"GPU {gpu} ready", file=sys.stderr, flush=True)
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout=1800):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                return self.results.get(timeout=2)
            except queue.Empty:
                failed = [p.pid for p in self.workers if p.exitcode is not None]
                if failed:
                    raise RuntimeError(f"GPU worker exited unexpectedly: {failed}")
        raise TimeoutError("GPU workers did not respond within 30 minutes")

    def _shape(self, record):
        if not isinstance(record, dict) or "state" not in record:
            raise ValueError("each case needs a state and questions object")
        if "answers" in record or "_torchcast" in record:
            raise ValueError("reserved output fields answers and _torchcast already exist")
        if record.get("images"):
            raise ValueError("this deployment accepts text cases only")
        qs = record.get("questions")
        if not isinstance(qs, dict) or not qs or not all(isinstance(q, dict) for q in qs.values()):
            raise ValueError("questions must be a nonempty object of question objects")
        longest, rows = 0, 0
        for spec in qs.values():
            row = self.fmt.from_systemone(record["state"], spec)
            n = len(row["options"])
            # Wide choices are grouped by the official runtime; budget conservatively.
            groups = [row]
            if n > 26:
                groups = [dict(row, options=row["options"][i:i+25]) for i in range(0, n, 25)]
                if len(groups[-1]["options"]) == 1:
                    groups[-1]["options"].append(groups[0]["options"][0])
            for group in groups:
                if len(group["options"]) == 1 and row["type"] == "choice":
                    continue
                ids, _ = self.fmt.render_ids(group, self.tok, max_length=16384)
                longest = max(longest, len(ids))
                rows += 1
        return max(longest, 128), max(rows, 1)

    def _batches(self, records):
        bins = {}
        profiles = sorted(self.tuning["profiles"], key=lambda p: p["max_prompt_tokens"])
        for idx, record in enumerate(records):
            try:
                length, count = self._shape(record)
            except (ValueError, TypeError, KeyError, AttributeError) as e:
                raise ValueError(f"case {idx}: {e}") from e
            profile = next((p for p in profiles if length <= p["max_prompt_tokens"]), profiles[-1])
            key = profile["max_prompt_tokens"]
            bins.setdefault(key, (profile, []))[1].append((length, count, idx, record))
        jobs = []
        for profile, items in bins.values():
            items.sort(key=lambda x: x[0])
            batch, rows = [], 0
            for length, count, idx, record in items:
                if batch and rows + count > profile["batch_size"]:
                    jobs.append((batch, profile["max_batch_tokens"], sum(x[2] for x in batch)))
                    batch, rows = [], 0
                batch.append((idx, record, length * count))
                rows += count
            if batch:
                jobs.append((batch, profile["max_batch_tokens"], sum(x[2] for x in batch)))
        # Start expensive jobs first so long cases do not create a tail on one GPU.
        # A small file may contain fewer full batches than GPUs: split its tail
        # so every available GPU can work, keeping tuned size as the upper bound.
        while len(jobs) < len(self.gpus) and any(len(j[0]) > 1 for j in jobs):
            largest = max(range(len(jobs)), key=lambda i: len(jobs[i][0]))
            batch, budget, cost = jobs.pop(largest)
            mid = len(batch) // 2
            for part in (batch[:mid], batch[mid:]):
                jobs.append((part, budget, sum(x[2] for x in part)))
        return [([(idx, record) for idx, record, _ in batch], budget)
                for batch, budget, cost in sorted(jobs, key=lambda j: -j[2])]

    def decide(self, records):
        with self.lock:
            batches = self._batches(records)
            start = time.perf_counter()
            for jid, (items, budget) in enumerate(batches):
                self.jobs.put((jid, items, budget))
            output, errors, devices = [None] * len(records), [], set()
            for _ in batches:
                kind, jid, payload = self._receive()
                if kind == "error":
                    errors.append(f"batch {jid}: {payload}")
                    continue
                if kind != "done":
                    raise RuntimeError(f"unexpected worker result: {kind}")
                items, elapsed, gpu = payload
                devices.add(gpu)
                for idx, record in items:
                    output[idx] = record
            if errors:
                raise RuntimeError("\n".join(errors))
            elapsed = time.perf_counter() - start
            self.last_stats = {"cases": len(records), "batches": len(batches), "gpus_used": sorted(devices),
                               "seconds": elapsed, "cases_per_second": len(records) / max(elapsed, 1e-9)}
            print(json.dumps(self.last_stats), file=sys.stderr, flush=True)
            return output

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        workers = getattr(self, "workers", [])
        for worker in workers:
            if worker.is_alive():
                self.jobs.put(None)
        for worker in workers:
            if worker.pid:
                worker.join(timeout=15)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=10)
        for name in ("jobs", "results"):
            q = getattr(self, name, None)
            if q is not None:
                q.close()
                q.cancel_join_thread()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
