"""Score new generations using the deployed local Torchcast rubric and GPU 0."""
import argparse
import os
import subprocess
import sys

import numpy as np

from audit_cached import BASE, OUT, V26, interval, read, write
from run_sweeps import MODELS, bootstrap_weights, read_jsonl

TC = BASE / "torchcast_decision_deploy"
REVISION = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"


def capped_torchcast_worker(gpu, model, jobs, results):
    """Apply the study allocator cap in the spawned worker before model load."""
    import runtime
    assert str(gpu) == os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    import torch
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 80_000_000_000 / total), 0)
    runtime_worker(gpu, model, jobs, results)


def runtime_worker(gpu, model, jobs, results):
    # Spawn imports this module fresh. The official worker is unchanged here.
    import runtime
    runtime._worker(gpu, model, jobs, results)


def run_deployment():
    import runtime
    import decide
    runtime._worker = capped_torchcast_worker
    decide.main()


def run_torchcast(input_path, output_path, gpus):
    assert gpus == os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    script = OUT / "score_steering.py"
    subprocess.run([sys.executable, str(script), "--deployment", "--input", str(input_path),
                    "--output", str(output_path), "--gpus", "0", "--overwrite"],
                   check=True, env={**os.environ, "PYTHONPATH": str(TC),
                                    "TRITON_CACHE_DIR": str(OUT / "triton_cache")})
    for row in read_jsonl(output_path):
        assert row["_torchcast"]["revision"] == REVISION and row["_torchcast"]["gpu"] == 0
    return output_path


def summarize(groups, historical=False):
    base = groups["baseline"]
    qids = sorted(base)
    assert len(qids) == 500 and all(sorted(rows) == qids for rows in groups.values())
    weights = bootstrap_weights(qids)

    def values(rows, key):
        if key in ("rule_behavior", "semantic_behavior"):
            return np.array([100.0 * (rows[q][key] == "MIRAGE") for q in qids])
        if key == "full_label_agreement":
            return np.array([100.0 * (rows[q]["rule_behavior"] == rows[q]["semantic_behavior"]) for q in qids])
        if key == "mirage_agreement":
            return np.array([100.0 * ((rows[q]["rule_behavior"] == "MIRAGE") ==
                                       (rows[q]["semantic_behavior"] == "MIRAGE")) for q in qids])
        return np.array([rows[q][key] for q in qids])

    by_condition = {}
    for name, current in groups.items():
        stats = {}
        for key in ("z", "m_dyn", "rule_behavior", "semantic_behavior",
                    "full_label_agreement", "mirage_agreement"):
            if key == "m_dyn" and historical:
                continue
            x, y = values(current, key), values(base, key)
            label = {"rule_behavior": "rule_MIRAGE_pp", "semantic_behavior": "Torchcast_MIRAGE_pp"}.get(key, key)
            stats[label] = interval(weights @ x / len(qids))
            stats["delta_" + label] = interval(weights @ (x - y) / len(qids))
        by_condition[name] = stats
    return by_condition


def group(rows):
    groups = {}
    for row in rows:
        current = groups.setdefault(row["steer_name"], {})
        q = row["question_id"]
        assert q not in current
        current[q] = row
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    model = args.model
    if args.historical:
        source = V26 / "exp3_lambda_continuum" / f"steer_scored_{model}.jsonl"
        write(OUT / f"a2_historical_{model}.json", summarize(group(read_jsonl(source)), historical=True))
        return
    import tc_judge_helper
    tc_judge_helper.run_torchcast = run_torchcast
    directions = np.load(OUT / f"vectors_{model}.npz", allow_pickle=False)
    names = ["baseline", *[name for name in directions.files if name != "raw_lr_inf"]]
    directions.close()
    rows = [row for name in names for row in read_jsonl(OUT / f"live_{model}_{name}.jsonl")]
    tc_judge_helper.score_rows_with_torchcast(rows, OUT / "judging" / model, gpus="0")
    groups = group(rows)
    groups["raw_lr_inf"] = groups["cov_inf"]
    write(OUT / f"a2_live_{model}.json", {
        "judge": "Torchcast Decision 4B v1.3", "judge_revision": REVISION,
        "n_questions": 500, "conditions": summarize(groups),
    })


if __name__ == "__main__":
    if sys.argv[1:2] == ["--deployment"]:
        del sys.argv[1]
        run_deployment()
    else:
        main()
