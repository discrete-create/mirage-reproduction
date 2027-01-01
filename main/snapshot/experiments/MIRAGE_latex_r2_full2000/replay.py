"""Expand Table 25 to 2,000 held-out questions without refitting the score directions."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
V26 = ROOT / "MIRAGE_ACL_v26_ARR_revisions"
W2 = ROOT / "MIRAGE_ACL_supp_v26_W2W3"
SWAPS = ROOT / "MIRAGE_ACL_v28_revisions/expB_swap_decomp"
sys.path[:0] = [str(ROOT / "MIRAGE_ACL_main_push_supplements/scripts"),
                str(W2 / "scripts"), str(V26 / "scripts")]
from common import FORMAL, MODELS, load_frozen_manifest, load_model_stack, read_json, read_jsonl, write_json

LAYERS = {"qwen35_9b": 19, "gemma4_12b": 28}
ARMS = {"ORIG": "M", "AUDIT": "R"}
VIEWS = ("O", "S", "T")
REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
CAP = 76_000_000_000


def qwen_archive():
    parts = W2 / "Mechanism_Why/qwen35_n1000"
    rows = {}
    for path in sorted(parts.glob("shard_*.npz")):
        with np.load(path, allow_pickle=False) as part:
            qids = part["hold_qids"].tolist()
            for prompt in ARMS:
                for view in VIEWS:
                    rows.setdefault((view, prompt), {}).update(
                        zip(qids, part[f"wo_{view}_{prompt}"], strict=True))
    assert all(len(panel) == 1000 for panel in rows.values()) and len(rows) == 6
    return rows


def project(wo, switch):
    return np.einsum("bkd,kd->b", wo.astype(np.float32) - switch["means"], switch["vectors"]) / float(switch["sd"])


def load_switch(model):
    with np.load(SWAPS / f"switch_{model}.npz", allow_pickle=False) as value:
        return dict(value)


def capture(model, shard):
    import torch
    from exp6b_gemma4_h4 import capture_wo_only
    from run_qwen35_n1000 import capture_fast, get_first_token_ids, patch_qwen_conv3d_to_linear

    manifest = load_frozen_manifest(model)
    cfg = manifest["cfg"]
    switch = load_switch(model)
    shared = switch["shared"].tolist()
    assert sorted(shared) == sorted(manifest["shared_indices"])
    hpl = int(cfg["geometry"]["heads"])
    qids = sorted(cfg["holdout_qids"])
    assert len(qids) == 2000 == len(set(qids))
    qwen = model == "qwen35_9b"
    if qwen:
        archive = qwen_archive()
        assert all(set(panel) == set(qids[:1000]) for panel in archive.values())
        qids = qids[1000:]
    qids = qids[shard::2]
    wanted = set(qids)
    requests = {r["question_id"]: r for r in read_jsonl(REQUESTS) if r["question_id"] in wanted}
    assert len(requests) == len(qids)
    dest = OUT / "captures"
    dest.mkdir(exist_ok=True)
    all_paths = [dest / f"{model}_{shard}_{v}_{p}.npz" for p in ARMS for v in VIEWS]
    if all(path.is_file() for path in all_paths):
        return

    torch.cuda.set_per_process_memory_fraction(CAP / torch.cuda.get_device_properties(0).total_memory, 0)
    _, _, adapter, _ = load_model_stack(model)
    print(f"{model} shard {shard}: starting on GPU {os.environ['CUDA_VISIBLE_DEVICES']}, {len(qids)} QIDs", flush=True)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    try:
        if qwen:
            patch_qwen_conv3d_to_linear(engine.model)
            none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
            lengths = [int(np.prod(requests[q].get("image_grid_thw", [1, 20, 20]))) for q in qids]
        for prompt, arm in ARMS.items():
            for view in VIEWS:
                output = dest / f"{model}_{shard}_{view}_{prompt}.npz"
                if output.is_file():
                    continue
                rows = [{"question": requests[q]["question"], "image_path": requests[q]["paths"][view]} for q in qids]
                if qwen:
                    wo, _, _ = capture_fast(engine, rows, lengths, cfg["prompts"][arm],
                                             "image", shared, hpl, none_ids, bs=48)
                else:
                    wo = capture_wo_only(engine, rows, cfg["prompts"][arm], shared, hpl, 32)
                z = project(wo, switch)
                assert z.shape == (len(qids),) and np.isfinite(z).all()
                tmp = output.with_suffix(".tmp.npz")
                np.savez(tmp, qids=np.array(qids), z=z)
                tmp.replace(output)
                print(f"{view}/{prompt}: {len(z)} scores, mean {z.mean():.5f}", flush=True)
        write_json(dest / f"{model}_{shard}_memory.json",
                   {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "allocator_limit_bytes": CAP,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)})
    finally:
        engine.close()


def readout_scores(model, manifest, qids):
    probe_dir = manifest["root"] / "results/ACLResidualProbe"
    config = read_json(probe_dir / "CONFIG.json")
    fit = config["qids"]["fit"]
    layer = LAYERS[model]
    positions = [layer + 1] + ([38] if model == "gemma4_12b" else [])
    states = {pos: {v: {} for v in VIEWS} for pos in positions}
    wanted = set(fit) | set(qids)
    assert not set(fit).intersection(qids) and set(config["qids"]["test"]) == set(qids)
    for job in config["jobs"]:
        view = job["condition"]
        if view not in VIEWS or wanted.isdisjoint(job["qids"]):
            continue
        data = np.load(job["output"], mmap_mode="r", allow_pickle=False)
        for pos in positions:
            panel = np.array(data[pos], dtype=np.float32)
            states[pos][view].update((q, row) for q, row in zip(job["qids"], panel, strict=True) if q in wanted)
    scores = {}
    for pos, by_view in states.items():
        means = {v: np.stack([by_view[v][q] for q in fit]).mean(axis=0, dtype=np.float64) for v in VIEWS}
        heldout = np.stack([[by_view[v][q] for q in qids] for v in VIEWS]).astype(np.float64)
        d_to = means["T"] - means["O"]
        d_tos = means["T"] - (means["O"] + means["S"]) * .5
        if pos == layer + 1:
            scores["sMD_TO"] = heldout @ (d_to / np.linalg.norm(d_to))
            scores["sMD_TOS"] = heldout @ (d_tos / np.linalg.norm(d_tos))
            probes = {"sLR": manifest["probe_npz"]}
            if model == "gemma4_12b":
                selection = read_json(probe_dir / "SELECTED.json")
                assert selection["completed_blocks"] == pos
                probes = {"sLR_main": selection["model_path"], "sLR_original_manifest": manifest["probe_npz"]}
            for name, path in probes.items():
                with np.load(path, allow_pickle=False) as params:
                    mean, scale, weights, bias = [params[k].astype(np.float64) for k in ("mean", "scale", "weights", "bias")]
                scores[name] = ((heldout - mean) / np.where(scale < 1e-6, 1.0, scale)) @ weights + float(bias.reshape(()))
        else:
            scores[f"sMD_TO_L{pos - 1}"] = heldout @ (d_to / np.linalg.norm(d_to))
    return scores


def summarize(model, archived_only):
    manifest = load_frozen_manifest(model)
    qids = sorted(manifest["cfg"]["holdout_qids"])
    hist = read_json(V26 / f"results/exp6_4model_h4/h4_{model}.json")
    archive = qwen_archive() if model == "qwen35_9b" else {}
    switch = load_switch(model)
    all_z = {}
    for prompt in ARMS:
        all_z[prompt] = []
        for view in VIEWS:
            values = {}
            if archive:
                panel = archive[(view, prompt)]
                values.update(zip(qids[:1000], project(np.stack([panel[q] for q in qids[:1000]]), switch), strict=True))
            if not archived_only:
                for shard in range(2):
                    with np.load(OUT / "captures" / f"{model}_{shard}_{view}_{prompt}.npz", allow_pickle=False) as saved:
                        shard_ids = saved["qids"].tolist()
                        assert not set(values).intersection(shard_ids)
                        values.update(zip(shard_ids, saved["z"], strict=True))
            expected = set(qids[:1000] if archived_only else qids)
            assert set(values) == expected
            all_z[prompt].append([values[q] for q in qids if q in expected])
    scores = readout_scores(model, manifest, qids)
    candidates = ["sLR"] if model == "qwen35_9b" else ["sLR_main", "sLR_original_manifest"]
    parity_errors = {
        key: max(abs(calc(scores[key][:, :1000], np.array(all_z[prompt])[:, :1000]) -
                     hist[f"R2_{prompt}_sLR_same"]) for prompt in ARMS)
        for key in candidates
    }
    table25_slr_key = min(parity_errors, key=parity_errors.get)
    for prompt in ARMS:
        validate_keys = {
            table25_slr_key: hist[f"R2_{prompt}_sLR_same"], "sMD_TO": hist[f"R2_{prompt}_sMD_TO_same"],
            "sMD_TOS": hist[f"R2_{prompt}_sMD_TOS_same"]}
        if model == "gemma4_12b":
            validate_keys["sMD_TO_L37"] = hist["layer_sMD_R2"]["L37"][f"r2_{prompt.lower()}"]
        for key, expected in validate_keys.items():
            predicted = calc(scores[key][:, :1000], np.array(all_z[prompt])[:, :1000])
            print(model, prompt, key, "historical", expected, "replay", predicted, flush=True)
            assert abs(predicted - expected) < .002, (model, prompt, key, expected, predicted)
    n = len(all_z["ORIG"][0])
    summary = {"model": model, "layer": LAYERS[model], "n_holdout": n, "n_states_per_prompt": 3*n,
               "table25_slr_key": table25_slr_key, "historical_slr_max_errors": parity_errors,
               "scores": {p: {k: calc(v[:, :n], np.array(all_z[p])) for k, v in scores.items()} for p in ARMS}}
    write_json(OUT / f"{model}_{n}_r2.json", summary)
    if n == 2000 and all((OUT / f"{name}_2000_r2.json").is_file() for name in LAYERS):
        status_dir = OUT / "status"
        temporary = status_dir / f".queue.exit.{os.getpid()}"
        temporary.write_text("0\n")
        temporary.replace(status_dir / "queue.exit")


def calc(scores, z):
    return float(np.corrcoef(scores.ravel(), z.ravel())[0, 1] ** 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["capture", "summarize", "archive"])
    parser.add_argument("model", choices=LAYERS)
    parser.add_argument("--shard", type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.model, args.shard)
    else:
        summarize(args.model, args.mode == "archive")
