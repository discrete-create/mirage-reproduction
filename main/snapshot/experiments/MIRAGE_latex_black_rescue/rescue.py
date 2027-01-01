"""Matched random-rescue control for black-target Table 3B replacement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import importlib.util
import json
import os
import subprocess
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
PATHS = BASE / "experiments/intersection_circuit_validation/scripts/paths"
SOURCE = BASE / "experiments/MIRAGE_v13_blackbox_scene/design_2000.json"
HISTORICAL = OUT.with_name("MIRAGE_v13_blackbox_replacement_mediation")
A0 = "T_bg0"
B0 = "B_unrelated_real_bg_blackbox"
MODELS = {"qwen3vl": (48, 4), "gemma3_4b": (80, 4)}
BLOCK = "C_r4_block"
RESCUE = "C_r4_rescue"
RANDOM = [f"random_{seed}_rescue" for seed in range(5)]
ARMS = RANDOM
CONTROL_FIELDS = (
    "input_ids", "output_token_ids", "response", "dynamic_competitor_id",
    "fixed_A_competitor_id", "logit_none", "max_logit_other", "none_margin", "fixed_A_margin",
)

def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def runner():
    r=load_module("mirage_original_path_runner", PATHS/"runner.py")
    r.CONFIG=OUT/"config"
    return r

def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def verify_replay(rows, historical_rows, conditions):
    expected = {(row["question_id"], row["condition_name"]): row
                for row in historical_rows if row["condition_name"] in conditions}
    actual = {(row["question_id"], row["condition_name"]): row
              for row in rows if row["condition_name"] in conditions}
    assert len(actual) == len(expected) and actual.keys() == expected.keys()
    for key, row in actual.items():
        for field in CONTROL_FIELDS:
            if row[field] != expected[key][field]:
                raise ValueError(f"Historical control mismatch {key} in {field}: "
                                 f"{str(row[field])[:64]} vs {str(expected[key][field])[:64]}")


def prepare():
    import numpy as np
    from PIL import Image

    d=json.loads(SOURCE.read_text())
    ids=d["qids"]
    assert len(set(ids)) == 2000
    assert len({d["rows"][q]["source_image_id"] for q in ids}) == 1768

    def verify(q):
        r=d["rows"][q]
        x1,y1,x2,y2=r["target_box_xyxy"]
        with Image.open(r["images"][A0]) as im_a, Image.open(r["images"][B0]) as im_b:
            assert im_a.size==im_b.size
            w,h=im_a.size
            assert 0<=x1<x2<=w and 0<=y1<y2<=h
            aa=np.array(im_a.convert("RGB").crop((x1,y1,x2,y2)))
            bb=np.array(im_b.convert("RGB").crop((x1,y1,x2,y2)))
            assert (aa==0).all() and np.array_equal(aa,bb),q

    with ThreadPoolExecutor(12) as pool:
        for i,_ in enumerate(pool.map(verify,ids),start=1):
            if i%250==0:print("black target pixel pairs audited",i,flush=True)
    r=runner()
    previous = r.read(HISTORICAL / "config/input_receipt.json")
    assert previous["design_sha256"] == r.sha(SOURCE)
    for model in MODELS:
        r.configure(model)
        old = r.read(HISTORICAL / "config" / f"{model}.json")
        new = r.read(OUT / "config" / f"{model}.json")
        for field in ("revision", "prompt", "decoder", "all_head_hash", "compact_hash"):
            assert new[field] == old[field], (model, field)
        for family in ("C_r4", *(f"random_{seed}" for seed in range(5))):
            assert new["arms"]["E6"][family] == old["arms"]["E6"][family], (model, family)
        scored_path = HISTORICAL / f"scored_{model}.jsonl"
        scored = read_jsonl(scored_path)
        controls = [row for row in scored if row["condition_name"] in ("A", "B", RESCUE)]
        assert len(controls) == 3 * len(ids)
        assert {(row["question_id"], row["condition_name"]) for row in controls} == {
            (q, arm) for q in ids for arm in ("A", "B", RESCUE)}
        assert all(row["judge_revision"] == "004acea2e23056bc79415cfa69b9f3ea4254e6d0"
                   for row in controls)
    r.atomic(OUT/"config/input_receipt.json",dict(n=len(ids),source_images=1768,
             design_sha256=r.sha(SOURCE),original_view=A0,replacement_view=B0,
             expected_arms=ARMS,runner_sha256=r.sha(PATHS/"runner.py"),
             wrapper_sha256=r.sha(Path(__file__))))

def run(model, shard, preflight):
    import numpy as np
    import torch

    batch,nshards=MODELS[model]
    assert 0<=shard<nshards
    r=runner()
    receipt=r.read(OUT/"config/input_receipt.json")
    assert r.sha(SOURCE)==receipt["design_sha256"]
    man,switch,groups=r.configure(model)
    arms=groups["E6"]
    cfg=man["cfg"]; c,hpl,vec,center,scale=switch
    design=r.read(SOURCE)
    items=design["rows"]
    held,req,gold=r.load_holdout_reqs_and_gold(man)
    assert set(design["qids"])==set(held)
    ordered=r.shard_qids_sorted(model,held,req,0,1)
    batches=[(i,ordered[i:i+batch]) for i in range(0,len(ordered),batch) if (i//batch)%nshards==shard]
    folder=OUT/"batches"/model
    folder.mkdir(parents=True,exist_ok=True)
    def file(i):return folder/f"{i:05d}.jsonl"
    if not preflight and all(file(i).is_file() for i,_ in batches):return
    if not preflight:
        assert (OUT / "config" / f"{model}_preflight.json").is_file()

    gpu = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(76_000_000_000 / gpu.total_memory, 0)

    _,_,adapter,_=r.load_model_stack(model)
    engine=adapter.OneVisionAdapter.from_pretrained(cfg["model"],"cuda:0",torch.bfloat16,cfg["decoder"]["attention_backend"])
    if model=="qwen3vl":r.patch_qwen_conv3d_to_linear(engine.model)
    readout=r.PrefillReadout(engine.tokenizer)
    sl=[h//hpl for h in c]; sc=[h%hpl for h in c]
    families = [f"random_{seed}" for seed in range(5)]

    def compute(qs, audit=False, check_shared=False):
        rows=[]
        info=[dict(property=req[q]["property"],gold=gold[q]) for q in qs]
        def encode(view):
            return engine.encode([dict(question=req[q]["question"],image_path=items[q]["images"][view])
                                  for q in qs],cfg["prompts"]["M"],"image")
        def gen(enc,hook=None):
            with torch.inference_mode(),ExitStack() as st:
                if hook is not None:st.enter_context(hook)
                return engine.generate(enc,capture=True,audit=True,cap=16,measure=False)[:3]
        def emit(name, output, fixed=None, heads=()):
            g,states,logits=output
            z=torch.einsum("bhd,hd->b",states[:,sl,sc].float().cpu()-torch.from_numpy(center),torch.from_numpy(vec))/scale
            measures=readout.measure(logits,info,prior=False)
            other=logits.clone()
            other[:,readout.none_ids]=-torch.inf
            ids=other.argmax(1)
            fixed=ids if fixed is None else fixed
            for i,q in enumerate(qs):
                rows.append(dict(g[i],**measures[i],z=float(z[i]),dynamic_competitor_id=int(ids[i]),
                    fixed_A_competitor_id=int(fixed[i]),
                    fixed_A_margin=float(measures[i]["logit_none"]-logits[i,fixed[i]]),
                    model_key=model,experiment="replacement_blackbox",condition_name=name,
                    condition="T",question_id=q,source_image_id=items[q]["source_image_id"],
                    question=req[q]["question"],property=req[q]["property"],gold=gold[q],
                    patched_heads=list(heads),model_revision=man["revision"],prompt="M"))
            return fixed
        with engine.image_cache(max_entries=2):
            ea,eb=encode(A0),encode(B0)
            assert torch.equal(ea["input_ids"],eb["input_ids"])
            assert torch.equal(ea["attention_mask"],eb["attention_mask"])
            a,b=gen(ea),gen(eb)
            fixed=emit("A",a)
            emit("B",b,fixed)
            for k in (["C_r4", *families] if check_shared else families):
                heads,basis,kind=arms[k]
                assert kind=="r4"
                checks=[]
                if audit:
                    same=gen(ea,r.legacy.audited_patch(engine,ea,a[1],heads,basis,kind,checks,True))
                    assert same[0]==a[0] and torch.equal(same[2],a[2])
                y = gen(ea, r.legacy.audited_patch(
                    engine, ea, b[1], heads, basis, kind, checks, audit))
                emit(k + "_rescue", y, fixed, heads)
                if audit:
                    assert checks
        assert len(rows) == len(qs) * (2 + len(ARMS) + int(check_shared))
        return rows

    def memory():
        gpu_index = os.environ["CUDA_VISIBLE_DEVICES"]
        used = subprocess.check_output([
            "nvidia-smi", "-i", gpu_index, "--query-gpu=memory.used",
            "--format=csv,noheader,nounits"], text=True)
        return dict(device_used_bytes=int(used.strip()) * 1024**2,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(0))

    try:
        if preflight:
            i, qs = batches[0]
            compute(qs[:4], audit=True, check_shared=True)
            rows = compute(qs, check_shared=True)
            saved = read_jsonl(HISTORICAL / "batches" / model / file(i).name)
            verify_replay(rows, saved, ("A", "B", RESCUE))
            r.atomic(OUT / "config" / f"{model}_preflight.json",
                     dict(batch=i, qids=qs, equality=["A", "B", RESCUE],
                          identity=True, projection_checks=True, **memory()))
            print(model, "preflight passed", memory(), flush=True)
            return
        for i, qs in batches:
            target = file(i)
            if target.exists():
                continue
            rows = compute(qs)
            saved = read_jsonl(HISTORICAL / "batches" / model / target.name)
            verify_replay(rows, saved, ("A", "B"))
            temporary = target.with_suffix(".tmp")
            with temporary.open("w") as handle:
                for row in rows:
                    if row["condition_name"] in ARMS:
                        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            temporary.replace(target)
            print(model, shard, i, len(qs), "completed", memory(), flush=True)
    finally:
        engine.close()

def score_and_summarize(gpus):
    import pandas as pd
    import wave1_runtime as wave

    runner()  # Exposes the historical judge rubric and metric modules.
    a = load_module("mirage_original_path_statistics", PATHS / "analyze.py")
    summaries = []
    for model in MODELS:
        paths = sorted((OUT / "batches" / model).glob("[0-9]*.jsonl"))
        generated = [row for path in paths for row in read_jsonl(path)]
        original = [row for row in read_jsonl(HISTORICAL / f"scored_{model}.jsonl")
                    if row["condition_name"] in ("A", "B")]
        ids = sorted({row["question_id"] for row in original})
        keys = [(row["question_id"], row["condition_name"]) for row in generated]
        assert len(ids) == 2000 and len(keys) == len(set(keys))
        assert set(keys) == {(q, arm) for q in ids for arm in ARMS}
        scored = wave.judge_or_resume(generated, OUT / f"scored_{model}.jsonl", gpus)
        d = pd.DataFrame([*original, *scored])
        assert d.judge_revision.eq(wave.REVISION).all()
        assert d.groupby("question_id").source_image_id.nunique().eq(1).all()
        d["semantic_label"] = d.semantic_behavior.map(a.label)
        source = d.drop_duplicates("question_id").set_index("question_id").loc[ids, "source_image_id"]
        assert source.nunique() == 1768
        boot = a.Bootstrap(source.to_numpy())
        for metric in ("margin", "fixed_margin", "ABSTAIN", "MIRAGE"):
            w = a.metric_frame(d, metric)
            free = (w.B - w.A).to_numpy()
            controls = {arm: w[arm] for arm in ARMS}
            controls["random_mean_rescue"] = w[ARMS].mean(axis=1)
            for arm, values in controls.items():
                effect = (values - w.A).to_numpy()
                summaries.append(dict(model=model, outcome=metric, arm=arm, n=len(ids),
                    source_images=source.nunique(), A=float(w.A.mean()), B=float(w.B.mean()),
                    rescue=float(values.mean()), **a.stat(boot, effect, free)))

    destination = OUT / "random_rescue.csv"
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run", "score"))
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--gpus")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "run":
        if args.model is None:
            parser.error("--model is required for generation")
        run(args.model, args.shard, args.preflight)
    else:
        if not args.gpus:
            parser.error("--gpus is required for scoring")
        score_and_summarize(args.gpus)
