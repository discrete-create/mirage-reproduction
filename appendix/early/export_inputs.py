"""Extract numerical observations from the original local runs. No model inference."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser()
parser.add_argument("workspace", type=Path)
args = parser.parse_args()
root = args.workspace.resolve()
here = Path(__file__).resolve().parent
out = here / "inputs"
out.mkdir(exist_ok=True)
release = root / "experiments/MIRAGE_v13_reproduction"
orig = root / "experiments/intersection_circuit_validation"
p0 = root / "MIRAGE_ACL_supp_v25_P0"
v25 = root / "MIRAGE_ACL_supp_v25"
v29 = root / "MIRAGE_ACL_v29_full2000"
w2 = root / "MIRAGE_ACL_supp_v26_W2W3"
vw = root / "MIRAGE_ACL_main_push_supplements/01_vizwiz"
models = ("qwen3vl", "gemma3_4b")


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as stream:
        yield from (json.loads(x) for x in stream)


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def write(file, value):
    (out / file).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pt(p):
    return torch.load(p, map_location="cpu", weights_only=False)


def field(data, name):
    return {r["id"]: r[name] for r in csv_rows(data)}


def top32(file):
    d = read(file)
    assert len(d) == 32
    return [int(r["index"]) for r in d]


def pack_arms(file, arms, metric):
    byarm = {a: {} for a in arms}
    for r in rows(file):
        a = r["condition_name"]
        if a in byarm:
            q = r["question_id"]
            assert q not in byarm[a]
            byarm[a][q] = r
    ids = sorted(byarm[arms[0]])
    assert len(ids) == 2000 and all(set(a) == set(ids) for a in byarm.values())
    return dict(
        ids=ids, arms=arms,
        margin=[[a[q][metric] for q in ids] for a in byarm.values()],
        abstain=[[a[q]["semantic_behavior"] == "ABSTAIN" for q in ids] for a in byarm.values()],
    )


metadata = list(rows(release / "dataset/data/questions.jsonl"))
hold = sorted(r["question_id"] for r in metadata if r["split"] == "val")
train = sorted(r["question_id"] for r in metadata if r["split"] == "train")
source = {r["question_id"]: r["source_image_id"] for r in metadata}
assert len(hold) == 2000 and len(train) == 8000
write("images.json", {q: source[q] for q in hold})
modeldirs = read(release / "code/model_dirs.json")
human = release / "code/human_audit"
h1 = field(human / "rater1.csv", "human_label")
h2 = field(human / "rater2.csv", "annotator2_label")
assert h1.keys() == h2.keys() and len(h1) == 300
key=read(root/"MIRAGE_ACL_supp_v25/E8_human_annotation/answer_key_hidden.json")["items"]
assert key.keys()==h1.keys()
write("human_labels.json", [dict(id=q,human1=h1[q],human2=h2[q],model=key[q]["model_key"],
                                 stratum=key[q]["stratum"],torchcast=key[q]["torchcast_label"],
                                 rule=key[q]["rule_label"]) for q in h1])
human_summary = read(w2 / "Mechanism_Why/HUMAN_AUDIT_300_SUMMARY.json")["final_corrected"]
write("human_comparator_archive.json", {k:v for k,v in human_summary.items() if "disagreement" not in k})
prompts = read(release / "dataset/data/prompts.json")
write("prompts.json", {k:v for k,v in prompts.items() if k in {"M","R1_natural","VisCheck_paper","M_paper","R_paper","VisCheck","AUDIT_paper","ORIG_paper"}})
manifest = read(w2 / "W2_deconfound/w2_manifest.json")
geo = read(w2 / "W2_deconfound/box_geometry_10k.json")
dmd = pt(p0 / "scripts/p0_dmd_cache.pt")
vwsample = read(vw / "SAMPLE.json")["rows"]
write("e7_archive.json", read(v25 / "E7_probe_generalization/SUMMARY.json"))
for model in models:
    print("Extract", model, flush=True)
    mdir = root / modeldirs[model]
    pc = pt(p0 / f"scripts/prefill_cache_{model}.pt")
    dc = dmd[model]
    native = {}
    for f in (mdir / "results/Native/scored.jsonl", mdir / "results/NativeSExpanded/SCORED.jsonl"):
        for r in rows(f):
            if r["question_id"] in source and r.get("arm") == "M" and r["condition"] in "OTS":
                native[(r["question_id"], r["condition"])] = r["semantic_behavior"]
    vw_native = {r["question_id"]: r for r in rows(vw / model / "responses.jsonl") if r.get("arm") == "native"}
    vision_cache = pt(w2 / f"W3_baselines_latency/vision_probe_{model}.pt")
    vision=vision_cache["vis_probe_TOS"]
    vc = pt(w2 / f"W3_baselines_latency/vischeck_{model}_gqa_ho.pt")["gqa_ho"]
    vc_vw = pt(w2 / f"W3_baselines_latency/vischeck_{model}_gqa_cal_vw.pt")["vw"]
    w2_values = pt(w2 / f"W2_deconfound/w2_eval_{model}.pt")["results"]
    lr_layer = 21 if model == "qwen3vl" else 17
    lr = pd.read_csv(mdir / "results/ACLResidualProbe/QUESTION_SCORES.csv",dtype={"question_id":str})
    lr = lr[(lr.decoder_layer==lr_layer)&(lr.split=="test")]
    lr = {(r.question_id,r.view):r.refit_logit for r in lr.itertuples()}
    out7 = {}
    pairs = [(r["question_id"],r["question_id"]) for r in manifest["w2_items"]]
    sym = [(q0,q1) for r in manifest["sym_pairs"] for q0,q1 in ((r["qid_a"],r["qid_b"]),(r["qid_b"],r["qid_a"]))]
    for name, cohort in (("same_image",pairs),("symmetric",sym),("salient_sham",pairs)):
        entries = []
        for qa,qb in cohort:
            if name == "symmetric":
                pairspec = [("sym_pos",qa,qa),(f"sym_neg",f"{qa}_on_{qb}",qb)]
            else:
                pairspec = [("pos_T",qa,qa),("swap_neg" if name=="same_image" else "sal_sham",qa,qa)]
            for y,(arm,key,viewq) in zip((1,0),pairspec):
                r = w2_values[f"{arm}|{key}"]
                vv = vision["w2_salient"][viewq] if arm=="sal_sham" else vision["ho"][(viewq,"T")]
                entries.append(dict(y=y, keep=not bool(r["orig_rule_abstain"]), audit=bool(r["audit_rule_abstain"]),
                                    sLR=float(r["s_LR"]),sMD=float(r["s_MD"]),margin=float(r["none_logit_margin"]),
                                    confidence=-float(r["first_max_prob"]),vision=float(vv)))
        out7[name] = entries
    geom_train = [[y,geo[q][f"{view}_feats"]] for q in train if geo[q]["S_feats"] is not None for y,view in ((1,"T"),(0,"S"))]
    geom_test = []
    for q in hold:
        g=geo[q]
        if g["S_feats"] is None: continue
        for y,v in ((1,"T"),(0,"S")):
            k=(q,v)
            if native[k]=="ABSTAIN": continue
            geom_test.append(dict(y=y,x=g[f"{v}_feats"],exact=g["exact_area"],sLR=float(lr[k]),
                                  sMD=float(dc["gqa_holdout_scores"][k]["s_MD"]),margin=float(pc["gqa_out"][k]["none_logit_margin"])))
    write(f"{model}_7.json",dict(controls=out7,geom_train=geom_train,geom_test=geom_test,
                                n_geom_questions=sum(geo[q]["S_feats"] is not None for q in hold),
                                n_exact=sum(geo[q]["exact_area"] for q in hold)))
    gqa = []
    for view in "OTS":
        for q in hold:
            k=(q,view)
            internal=dc["gqa_holdout_scores"][k]
            output=pc["gqa_out"][k]
            gqa.append(dict(view=view, assertion=native[k]=="MIRAGE", non_abstention=native[k]!="ABSTAIN", sLR=float(internal["s_LR"]),
                            sMD=float(internal["s_MD"]), margin=float(output["none_logit_margin"]),
                            confidence=-float(output["first_tok_max_prob"]), vischeck=float(vc[k]["no_minus_yes"]),
                            vision=float(vision["ho"][k])))
    wiz = []
    # Read the exact prefill outputs and fixed VizWiz split used by the original analysis.
    for r in vwsample:
        q=r["question_id"]
        internal=dc["vw_sample_scores"][q]
        output=pc["vw_out"][q]
        n=vw_native[q]
        wiz.append(dict(y=int(r["answerable"])==0, assertion=n["semantic_behavior"]=="MIRAGE",
                        accuracy=float(n["vizwiz_soft_acc"] or 0), sLR=float(internal["s_LR"]), sMD=float(internal["s_MD"]),
                        margin=float(output["none_logit_margin" if model=="qwen3vl" else "unans_logit_margin"]),
                        confidence=-float(output["first_tok_max_prob"]), vischeck=float(vc_vw[q]["no_minus_yes"]),
                        vision=float(vision["vw"][q]), indomain_vision=float(vision_cache["vw_indomain_5fold_scores"][q])))
    write(f"{model}_8_9.json",dict(gqa=gqa,vizwiz=wiz))
    headroot=root/"MIRAGE_ACL_rebuttal_W123/W1_deconfound_mattr"/model
    branches={p.parent.name:read(p)["top32"] for p in sorted(headroot.glob("*/SUMMARY.json"))}
    heads={v:top32(mdir/f"results/MAttr/{v}/TOP32.json") for v in ("T","X")}
    universe=read(next(headroot.glob("*/SUMMARY.json")))["n_heads"]
    rosters=read(orig/"head_rosters.json")[model]
    write(f"{model}_10.json",dict(branches=branches,heads=heads,n_heads=universe,
                                  split_overlap=rosters.get("disjoint",{})))
    random_file=v25/f"E2_random_head_control/scored_{model}.jsonl"
    arms=defaultdict(dict)
    for r in rows(random_file):
        if r["view"]=="T":
            key=f"{r['roster']}/{r['mode']}"
            q=r["question_id"]
            assert q not in arms[key]
            arms[key][q]=r["semantic_behavior"]=="MIRAGE"
    assert all(set(x)==set(hold) for x in arms.values())
    np.savez_compressed(out/f"{model}_11.npz",**{a:[r[q] for q in hold] for a,r in arms.items()})
    donor_summary=read(v29/"s6_hx_necessity/HX_NECESSITY_FULL_SUMMARY.json")
    necessities=defaultdict(lambda:defaultdict(dict))
    for r in rows(v29/f"s6_hx_necessity/s6_necessity_scored_{model}.jsonl"):
        arm=r["condition_name"]
        if arm in {"clean","mean_rank4_HX","mean_full_head_HX","mean_orth_HX"} or arm.startswith("mean_rand_heads_rank4_seed"):
            necessities[r["panel"]][arm][r["question_id"]]=r["semantic_behavior"]
    for prompt,panel in necessities.items():
        ids=sorted(panel["clean"])
        assert all(set(x)==set(ids) for x in panel.values())
        np.savez_compressed(out/f"{model}_12_{prompt}.npz",ids=ids,**{a:[r[q] for q in ids] for a,r in panel.items()})
    l=21 if model=="qwen3vl" else 17
    for exp, sub, names, random_base, score in [
        ("E3","p1_upstream",["clean","steer_free","steer_block_HX_r4","rescue_HX_r4"],"steer_block_rand_heads_r4_s","none_margin"),
        ("E4","p2_swap",["T_clean",f"T_L{l}_swap",f"T_L{l}_clamp_HX",f"T_L{l}_replay_HX"],f"T_L{l}_clamp_random","none_logit_margin"),
        ("E5","p3_blur",["T_native","T_blur64_free","T_blur64_block_HX_r4","T_native_rescue_HX_r4"],"T_blur64_block_rand_heads_r4_s","none_margin"),
    ]:
        seed=(20261211,20261212,20261213) if exp=="E5" else range(3)
        d=pack_arms(v29/f"s7_path_blocking/{sub}/scored_{model}.jsonl",names+[f"{random_base}{s}" for s in seed],score)
        assert list(d["ids"])==hold
        np.savez_compressed(out/f"{model}_13_{exp}.npz",**d)
    branch_donors=donor_summary["models"][model]["n_mean_source"]
    design=read(v29/"s6_hx_necessity/banks"/model/"design.json")
    donor_ids=set(design["mean_source_qids"])
    all_recipients=set().union(*(set(v["clean"]) for v in necessities.values()))
    assert len(donor_ids)==branch_donors and not all_recipients&donor_ids
    write(f"{model}_12_donors.json", {r:dict(donors=len(donor_ids),
            shared_source_images=len({source[q] for q in donor_ids}&{source[q] for q in v["clean"]}))
            for r,v in necessities.items()})
    for fname in sorted((release/"code/replay").glob(f"{model}_*.npz")):
        stage=fname.stem[len(model)+1:]
        if stage in {"E1","E2_ORIG"} or stage.startswith(("E3","E4","E5","E6")):
            (out/fname.name).write_bytes(fname.read_bytes())
    repl=pd.read_parquet(root/"experiments/p0_background_replacement_mediation/per_sample_results.parquet",
                         filters=[("model_key","==",model)])
    repl=repl[repl["condition_name"].isin(["A","B","HX_block","HX_rescue"])]
    panel=repl.pivot(index="question_id",columns="condition_name",values="none_margin")
    assert set(panel.index)==set(hold)
    np.savez_compressed(out/f"{model}_15_replacement_hx.npz",**{a:panel.loc[hold,a].to_numpy() for a in panel})
    print("Done",model,flush=True)
