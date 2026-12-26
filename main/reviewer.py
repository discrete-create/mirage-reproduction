#!/usr/bin/env python3
"""Prepare an isolated reproduction workspace and launch the archived runners."""
from argparse import ArgumentParser, REMAINDER
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import lzma
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "snapshot"
INTERSECTION = Path("experiments/intersection_circuit_validation")
GQA = Path("MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125")
G1 = Path("MIRAGE_exp/formal/mattr_qwen3vl_gqa_pairs_20261125/acl_todo/G1")
SCENE = Path("MIRAGE_ACL_v29_full2000/s5_bg_semantic/design_2000.json")
MODEL_DIRS = json.loads((ROOT / "model_dirs.json").read_text())
TEXT = {".py", ".json", ".jsonl", ".csv", ".md", ".txt", ".sh", ".yml", ".yaml", ".toml"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def link(target, source):
    if target.exists() or target.is_symlink():
        if target.is_symlink() and target.resolve() == source.resolve():
            return
        if target.is_file() and source.is_file() and digest(target) == digest(source):
            return
        raise ValueError(f"Conflicting existing workspace path: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source)


def bind_dataset(work, dataset):
    rows = {r["question_id"]: r for r in lines(dataset / "questions.jsonl")}
    for name in (G1 / "REQUESTS.jsonl", GQA / "sham_expanded_20261204/REQUESTS.jsonl"):
        requests = lines(work / name)
        for row in requests:
            rebuilt = rows.get(row["question_id"])
            if rebuilt is None:
                continue
            if row["source_image_id"] != rebuilt["source_image_id"]:
                raise ValueError(f"Source image ID changed for {row['question_id']}")
            for view in ("O", "S", "T"):
                old = row["paths"].get(view)
                new = rebuilt["paths"].get(view)
                if new and old:
                    new = dataset / new
                    if not new.is_file():
                        raise FileNotFoundError(new)
                    link(Path(old), new)
    scene_rows = {}
    scene_path = dataset / "scene.jsonl"
    if scene_path.is_file():
        scene_rows = {r["question_id"]: r for r in lines(scene_path)}
        pairs = read(work / SCENE)["rows"]
        expected = {}
        for q, record in scene_rows.items():
            pair = pairs[q]
            if (record["donor_image_id"], record["mean_rgb"]) != (
                pair["donors"]["B"]["image_id"], pair["mean_rgb"]
            ):
                raise ValueError(f"Scene donor or target fill changed for {q}")
            for arm, rel in record["paths"].items():
                target, source = Path(pair["images"][arm]), dataset / rel
                if not source.is_file():
                    raise FileNotFoundError(source)
                link(target, source)
            expected[q] = record["rgb_sha256"]
        dump(work / "frozen/scene_rgb_sha256.json", expected)
    print(f"Bound {len(rows)} rebuilt questions and {len(scene_rows)} scene sets.")


def prepare(args, work):
    present = work / "REPRODUCTION_READY.json"
    if not present.exists():
        work.mkdir(parents=True, exist_ok=True)
        for name, entry in read(ROOT / "SOURCE_MANIFEST.json").items():
            rel = Path(name)
            p = SNAPSHOT / entry.get("stored_as", name)
            target = work / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel.suffix in TEXT:
                # Stream large archived target and result JSONLs without loading them into RAM.
                source_file = lzma.open(p, "rt", encoding="utf-8") if p.suffix == ".xz" else p.open(encoding="utf-8")
                with source_file as source, target.open("w", encoding="utf-8") as output:
                    for line in source:
                        output.write(line.replace("@ROOT@", str(work))
                                     .replace("@RUNTIME_LIB@", "")
                                     .replace("@PYTHON@", sys.executable))
            else:
                shutil.copyfile(p, target)
        for p in (INTERSECTION / "logs/paths", INTERSECTION / "config/paths",
                  INTERSECTION / "summary", Path("frozen")):
            (work / p).mkdir(parents=True, exist_ok=True)
        dump(present, {"model_dirs": MODEL_DIRS, "release": "anonymous"})
    # Keep the executable path as passed, including a virtualenv bin/python link.
    current = Path(sys.executable)
    for rel, py in {
        "edit/bin/python": args.vl_python or current,
        "torchcast_decision_deploy/.venv/bin/python": args.judge_python or current,
        f"{MODEL_DIRS['gemma4_12b']}/.venv-vllm/bin/python": args.gemma4_python or current,
    }.items():
        path = Path(py).expanduser().absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        # Executing a symlink to a venv's Python can bypass that venv's pyvenv.cfg.
        launcher = work / rel
        launcher.parent.mkdir(parents=True, exist_ok=True)
        tmp = launcher.with_suffix(".tmp")
        tmp.write_text(f'#!/bin/sh\nexec {shlex.quote(str(path))} "$@"\n', encoding="utf-8")
        tmp.chmod(0o755)
        tmp.replace(launcher)
    if args.dataset:
        bind_dataset(work, args.dataset.resolve())
    print(f"Reproduction workspace is ready: {work}")


def fetch(args, work):
    from huggingface_hub import snapshot_download

    models = read(ROOT / "checkpoints.json")
    for name in args.models:
        entry = models[name]
        target = work / entry["local_dir"]
        snapshot_download(repo_id=entry["repo_id"], revision=entry["revision"],
                          local_dir=target, ignore_patterns=["*.gguf", "*.bin", "*.msgpack"])
        for rel, expected in entry["sha256"].items():
            file = target / rel
            if digest(file) != expected:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {entry['repo_id']}/{rel}")
        print(f"Verified {entry['repo_id']} at {entry['revision']}")
        dump(work / "frozen" / f"checkpoint_{name}.json", {
            "repo_id": entry["repo_id"], "revision": entry["revision"],
            "verified_files": sorted(entry["sha256"]),
        })


def cli(work, script, flags, python, extra_env=None, cwd=None):
    if not (work / script).is_file():
        raise FileNotFoundError(work / script)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    env.setdefault("MIRAGE_MATTR_ALLOCATOR_BYTES", "76000000000")
    if extra_env:
        env.update(extra_env)
    subprocess.run([str(python), "-u", str(work / script), *flags],
                   cwd=cwd or work, env=env, check=True)


def verify(args, work):
    for name, sha in read(ROOT / "REPLAY_MANIFEST.json").items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Replay hash mismatch: {name}")
    manifest = read(ROOT / "SOURCE_MANIFEST.json")
    for rel, entry in manifest.items():
        file = SNAPSHOT / entry.get("stored_as", rel)
        if digest(file) != entry.get("stored_sha256", entry["packaged_sha256"]):
            raise ValueError(f"Source snapshot hash mismatch: {rel}")
    for m, rel in MODEL_DIRS.items():
        paths = [SNAPSHOT / rel / "results/MAttr" / view / "TOP32.json"
                 for view in ("X", "T")]
        left, right = [{r["index"] for r in read(p)} for p in paths]
        if len(left) != 32 or len(right) != 32:
            raise ValueError(f"Unexpected frozen roster: {m}")
        print(f"{m}: {len(left & right)} shared heads")
    print(f"Verified {len(manifest)} files in the immutable source snapshot.")


def mattr(args, work):
    # Feed the original workers the frozen jobs, target strings, token IDs and exposure order.
    source = work / MODEL_DIRS[args.model]
    frozen = source / "results/MAttr"
    branch = source / "results/ReviewerMAttr" / args.view
    if args.gpus.count(",") + 1 != read(frozen / args.view / "protocol/TRAIN_CONFIG.json")["training_design"]["parallel_replicas"]:
        raise ValueError("The GPU count must equal the original training replica count")
    gpus = args.gpus.split(",")
    if any(not x.isdigit() for x in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError("Use distinct numeric GPU IDs")
    cfg_path = source / "CONFIG.json"
    cfg = read(cfg_path)
    plan = read(frozen / "PAIR_PLAN.json")
    jobs = [j for j in plan["capture"] if j["condition"] == args.view and not Path(j["output"]).is_file()]
    assignment = {g: jobs[i::len(gpus)] for i, g in enumerate(gpus)}
    job_file = branch / "jobs.json"
    dump(job_file, {"config_sha256": digest(cfg_path), "work": assignment})
    script = Path(MODEL_DIRS[args.model]) / "e_pipeline.py"
    shared = source.parent / "mattr_gqa_neutral_mainline_20261204"
    worker_env = {"PYTHONPATH": str(shared), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "MIRAGE_MATTR_ALLOCATOR_BYTES": str(args.memory_bytes)}
    def capture(gpu):
        if assignment[gpu]:
            cli(work, script, ["worker", "--jobs", str(job_file), "--gpu", gpu],
                sys.executable, {**worker_env, "CUDA_VISIBLE_DEVICES": gpu})
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(capture, gpus))

    for rel in ("data/TRAIN_COHORT.json", "data/TRAIN_TARGETS_J16.jsonl"):
        (branch / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(frozen / args.view / rel, branch / rel)
    config = read(frozen / args.view / "protocol/TRAIN_CONFIG.json")
    config["source_config_sha256"] = digest(cfg_path)
    config["data"]["targets_sha256"] = digest(branch / "data/TRAIN_TARGETS_J16.jsonl")
    config["data"]["cohort_sha256"] = digest(branch / "data/TRAIN_COHORT.json")
    dump(branch / "protocol/TRAIN_CONFIG.json", config)
    rendezvous = branch / "ddp-rendezvous"
    if rendezvous.is_file():
        rendezvous.unlink()
    def train(item):
        rank, gpu = item
        env = {**worker_env, "CUDA_VISIBLE_DEVICES": gpu,
               "RANK": str(rank), "WORLD_SIZE": str(len(gpus)),
               "MATTR_RENDEZVOUS": str(rendezvous),
               "MIRAGE_MATTR_MODEL_PATH": cfg["model"]}
        cli(work, Path(MODEL_DIRS[args.model]) / "e_train.py", [], sys.executable, env, cwd=branch)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(train, enumerate(gpus)))
    print(f"Refit ranking: {branch / 'TOP32.json'}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", default=Path("work"), type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--dataset", type=Path)
    for option in ("vl-python", "judge-python", "gemma4-python"):
        p.add_argument("--" + option, type=Path)
    p.set_defaults(func=prepare)
    p = commands.add_parser("fetch")
    p.add_argument("models", nargs="+", choices=(*MODEL_DIRS, "judge"))
    p.set_defaults(func=fetch)
    commands.add_parser("verify").set_defaults(func=verify)
    p = commands.add_parser("exec")
    p.add_argument("--gpu", type=int)
    p.add_argument("--judge-gpus", default="0")
    p.add_argument("script", type=Path)
    p.add_argument("flags", nargs=REMAINDER)
    p.set_defaults(func=lambda a, w: cli(w, a.script, a.flags, sys.executable, {
        "MIRAGE_REVIEWER_JUDGE_GPUS": a.judge_gpus, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        **({"CUDA_VISIBLE_DEVICES": str(a.gpu)} if a.gpu is not None else {}),
    }))
    p = commands.add_parser("mattr")
    p.add_argument("--model", required=True, choices=MODEL_DIRS)
    p.add_argument("--view", required=True, choices=("T", "X"))
    p.add_argument("--gpus", required=True)
    p.add_argument("--memory-bytes", type=int, default=76_000_000_000)
    p.set_defaults(func=mattr)
    args = parser.parse_args()
    args.func(args, args.work.resolve())


if __name__ == "__main__":
    main()
