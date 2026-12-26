"""Rebuild compact replay observations from the research workspace."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
import torch

OUT = Path(__file__).resolve().parent / "inputs"
PRIMARY = ("qwen3vl", "gemma3_4b")
W3 = Path("MIRAGE_ACL_supp_v26_W2W3/W3_baselines_latency")
VW = Path("MIRAGE_ACL_main_push_supplements/01_vizwiz")
P0 = Path("MIRAGE_ACL_supp_v25_P0")
E7 = Path("MIRAGE_ACL_supp_v25/E7_probe_generalization/shards")
SUPP = Path("MIRAGE_ACL_submission_full2000_20261217")
E5 = Path("MIRAGE_ACL_supp_v25/E5_vizwiz_pareto_graded")


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def pt(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def float32(a):
    return np.nan_to_num(a.astype(np.float32), posinf=65504, neginf=-65504)


def md_scores(root, model, layer, negative, calibrated_qids, qids, n):
    # Original sum-based direction estimator; qids are in the frozen sample order.
    sums = {v: 0. for v in ("T", negative)}
    embeddings, cache_order, positive = [], [], []
    for i in range(n):
        shard = root / E7 / model
        ids = load(shard / f"shard_{i}_of_{n}.done.json")["my_tr"]
        cal = np.array([q in calibrated_qids for q in ids])
        with np.load(shard / f"s{i}" / f"L{layer:02d}.npz", allow_pickle=False) as data:
            for view in sums:
                x = float32(data[f"tr_{view}_ORIG"])
                sums[view] += x[~cal].sum(axis=0, dtype=np.float64)
                if view == "T":
                    positive.append(x[cal])
            embeddings.append(float32(data["vva"]))
        cache_order.extend(qids[i::n])
    direction = sums["T"] - sums[negative]
    direction = (direction / np.linalg.norm(direction)).astype(np.float32)
    idx = {q: i for i, q in enumerate(cache_order)}
    return (np.concatenate(embeddings)[[idx[q] for q in qids]] @ direction,
            np.concatenate(positive) @ direction)


def export_vizwiz(root, manifest, model):
    meta = load(root / VW / "SAMPLE.json")["rows"]
    ids = [r["question_id"] for r in meta]
    assert len(set(ids)) == len({r.get("image_id", r["image"]) for r in meta}) == 1000
    una = np.array([int(r["answerable"]) == 0 for r in meta])
    native = {r["question_id"]: r for r in rows(root / VW / model / "responses.jsonl") if r["arm"] == "native"}
    gen = {r["question_id"]: r for r in rows(root / VW / model / "generations.jsonl") if r["arm"] == "native"}
    audit = {r["question_id"]: r for r in rows(root / E5 / "generations" / f"{model}_pareto_val1000_scored.jsonl")
             if r["method"] == "audit_only"}
    margin_key = "none_logit_margin" if model == "qwen3vl" else "unans_logit_margin"
    pre = pt(root / P0 / "scripts" / f"prefill_cache_{model}.pt")["vw_out"]
    vision = pt(root / W3 / f"vision_probe_{model}.pt")["vis_probe_TOS"]["vw"]
    check = pt(root / W3 / f"vischeck_{model}_gqa_cal_vw.pt")
    if "vw" not in check:
        raise KeyError(list(check))
    check = check["vw"]
    check = check if isinstance(check, dict) else {r["question_id"]: r for r in check}
    cal = pt(root / P0 / "P0_5_logit_margin_gate" / f"cal_prefill_{model}.pt")
    old_md, new_md, neg, n = (21,23,"S",4) if model == "qwen3vl" else (17,21,"O",3)
    md_orig, _ = md_scores(root, model, old_md, neg, set(cal["cal_qids"]), ids, n)
    md, md_cal = md_scores(root, model, new_md, neg, set(cal["cal_qids"]), ids, n)
    with np.load(root / VW / model / "vizwiz_probe_weights.npz") as bundle:
        mean, scale, weights, bias = [bundle[k].astype(np.float32) for k in ("mean","scale","weights","bias")]
    with np.load(root / VW / model / "vizwiz_residuals.npz") as d:
        val = ((d["x_val"].astype(np.float32) - mean)/scale) @ weights + float(bias.reshape(()))
    e5summary = load(root / E5 / "SUMMARY.json")["models"][model]
    switch_taus = [r["tau"] for r in e5summary["pareto_5a"]["vizwiz_probe"]["prompt_switch"]]
    prompt_mirage = np.array([audit[q]["semantic_behavior"] == "MIRAGE" for q in ids])
    prompt_correct = np.array([bool(audit[q]["semantic_match"]) for q in ids])
    assert len(native) == len(gen) == len(audit) == 1000
    np.savez_compressed(
        OUT / f"{model}_vizwiz.npz", ids=np.array(ids), unanswerable=una,
        native_mirage=np.array([native[q]["semantic_behavior"] == "MIRAGE" for q in ids]),
        correct=np.array([~u and bool(native[q]["semantic_match"]) for q, u in zip(ids, una, strict=True)]),
        prompt_mirage=prompt_mirage, prompt_correct=prompt_correct, switch_scores=val, switch_taus=switch_taus,
        scores=np.stack([
            [vision[q] for q in ids],
            [gen[q]["gqa_probe_score"] for q in ids],
            [check[q]["no_minus_yes"] for q in ids],
            [pre[q][margin_key] for q in ids],
            md_orig, md,
            [gen[q]["vizwiz_probe_score"] for q in ids],
        ]),
        methods=["Vision-only", "s_LR", "Ask-First", "Output margin", "MD probe layer", "MD cal selected", "Supervised"],
        cal_md=md_cal, cal_margin=[cal["cal_out"][(q,"T")][margin_key] for q in cal["cal_qids"]],
        selected_md_layer=new_md, probe_md_layer=old_md,
    )
    print(f"{model}: exported 1,000 matched VizWiz observations", flush=True)


def export_patch(root, manifest, model):
    old = root / manifest[model] / "results"
    questions = root / "experiments/MIRAGE_v13_reproduction/dataset/data/questions.jsonl"
    hold = {r["question_id"]: r["source_image_id"] for r in rows(questions) if r["split"] == "val"}
    qids = sorted(hold)
    assert len(hold) == 2000
    methods = {
        "hx_native": (old/"Native/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] == "M"),
        "hx_full": (old/"E5CrossDonors/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] in ("text_top32","X_text_top32")),
        "hx_rank4": (old/"Rank4FourWay/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] == "X_to_T"),
    }
    if model == "gemma4_12b":
        methods["hx_rank4"] = (old/"Rank4XSoftGate/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] == "x_r1_rank4_always")
        methods["other_original"] = (old/"E5CrossDonors/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] == "X_intersection")
    if model == "qwen35_9b":
        methods["other_original"] = (old/"E5CrossDonors/scored.jsonl", lambda r: r["condition"] == "T" and r["arm"] == "X_union")
    if model in PRIMARY:
        source = root/"MIRAGE_ACL_supp_v25/E2_random_head_control"/f"scored_{model}.jsonl"
        methods["hx_full"] = (source, lambda r: r["view"] == "T" and r["roster"] == "H_X" and r["mode"] == "full_head")
        methods["hx_rank4"] = (source, lambda r: r["view"] == "T" and r["roster"] == "H_X" and r["mode"] == "rank4")
    arrays = {}
    for name, (path, pred) in methods.items():
        picked = {r["question_id"]: r.get("semantic_behavior", r.get("semantic_label")) == "MIRAGE"
                  for r in rows(path) if r["question_id"] in hold and pred(r)}
        assert set(picked) == set(hold), (model, name, len(picked))
        arrays[name] = np.array([picked[q] for q in qids])
    d = root / "MIRAGE_ACL_v28_revisions/expB_swap_decomp" / f"directions_{model}.npz"
    roster = load(root / "experiments/intersection_circuit_validation/head_rosters.json")[model]
    splits = []
    directory = old / "Disjoint"
    for seed in (1701, 1702, 1703):
        if str(seed) in roster.get("disjoint", {}):
            splits.append(roster["disjoint"][str(seed)]["C"])
        else:
            def h(view):
                x = load(directory / f"seed{seed}" / view / "TOP32.json")
                return [r["index"] if isinstance(r,dict) else r for r in (x if isinstance(x,list) else x["indices"])]
            try:
                splits.append(sorted(set(h("T")) & set(h("X"))))
            except (FileNotFoundError, KeyError):
                break
    with np.load(d, allow_pickle=False) as dirs:
        for key in ("d_md","d_probe_raw","d_probe_std"):
            arrays[key] = dirs[key]
    np.savez_compressed(
        OUT / f"{model}_patch.npz",
        ids=qids, image_ids=[hold[q] for q in qids], shared=roster["C"], ht=roster["H_T"], hx=roster["H_X"],
        split_sizes=[len(s) for s in splits],
        **arrays,
    )
    print(model, "H_X TP counts", [(k,int(v.sum())) for k,v in arrays.items() if v.dtype == bool], flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("workspace",type=Path)
    ap.add_argument("--part",choices=["vizwiz","patch"],required=True)
    a=ap.parse_args()
    root = a.workspace.resolve()
    manifest=load(root/"experiments/MIRAGE_v13_reproduction/code/model_dirs.json")
    if a.part=="vizwiz":
        for model in PRIMARY:
            export_vizwiz(root,manifest,model)
    else:
        for model in manifest:
            export_patch(root,manifest,model)


if __name__=="__main__":
    main()
