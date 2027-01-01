"""Compute Table 2A on all held-out ORIG attribute assertions, separately by view."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
FORMAL = BASE / "MIRAGE_exp/formal"
MODELS = {
    "qwen35_9b": ("mattr_qwen35_9b_gqa_pairs_neutral_20261202_mainline_20261204", 19, 36),
    "gemma4_12b": ("mattr_gemma4_12b_gqa_pairs_neutral_20261206_mainline_20261204", 28, 24),
}

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    tmp.replace(path)

def prepare(model):
    folder, layer, _ = MODELS[model]
    root = FORMAL / folder
    qids = sorted(json.loads((root / "CONFIG.json").read_text())["holdout_qids"])
    qset = set(qids)
    labels = {}
    for view, rel in (("T", "Native/scored.jsonl"), ("S", "NativeSExpanded/SCORED.jsonl")):
        with (root / "results" / rel).open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("condition") == view and row.get("arm") == "M" and row["question_id"] in qset:
                    key = row["question_id"], view
                    assert key not in labels
                    labels[key] = row["semantic_behavior"]
    scores = {}
    with (root / "results/ACLResidualProbe/QUESTION_SCORES.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["question_id"], row["view"]
            if row["decoder_layer"] == str(layer) and key in labels:
                scores[key] = float(row["refit_logit"])
    assert len(qids) == 2000 and len(labels) == len(scores) == 4000
    data = {v: [{"question_id": q, "label": labels[q,v], "probe": scores[q,v]} for q in qids] for v in "TS"}
    for v in "TS":
        print(model, v, dict(Counter(r["label"] for r in data[v])), flush=True)
    save(OUT / f"{model}_protocol.json", data)

def capture(model, view):
    import torch
    sys.path.insert(0, str(BASE / "MIRAGE_ACL_main_push_supplements/scripts"))
    from common import load_frozen_manifest, load_model_stack, read_jsonl

    dest = OUT / f"{model}_{view}_prefill.json"
    protocol = json.loads((OUT / f"{model}_protocol.json").read_text())[view]
    if dest.is_file():
        done = json.loads(dest.read_text())
        if [r["question_id"] for r in done] == [r["question_id"] for r in protocol]:
            return
    req = {r["question_id"]:r for r in read_jsonl(
        FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
    )}
    cfg = load_frozen_manifest(model)["cfg"]
    _, _, adapter, _ = load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    tokens = sorted({engine.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("None"," None")})
    batch_size = MODELS[model][2]
    try:
        for j in range(0, len(protocol), batch_size):
            part = protocol[j:j+batch_size]
            inputs = [{"question": req[r["question_id"]]["question"],
                       "image_path": req[r["question_id"]]["paths"][view]} for r in part]
            with torch.inference_mode():
                logits = engine.prefill_logits(engine.encode(inputs, cfg["prompts"]["M"], "image")).float()
                assert logits.ndim == 2 and logits.shape[0] == len(part)
                max_logit = logits.max(dim=-1).values
                margin = (logits[:, tokens].max(dim=-1).values - max_logit).tolist()
                confidence = torch.softmax(logits, dim=-1).max(dim=-1).values.tolist()
            for r, prob, gap in zip(part, confidence, margin, strict=True):
                r.update(confidence=prob, margin=gap)
            if j == 0 or j // batch_size % 10 == 9 or j+batch_size >= len(protocol):
                print(model, view, min(j+batch_size,len(protocol)), "/", len(protocol), flush=True)
    finally:
        engine.close()
    save(dest,protocol)

def analyze():
    from sklearn.metrics import roc_auc_score
    rows = [
        dict(model="Qwen3-VL-8B",layer=21,T_keep=1720,S_keep=1975,X_mirage=21.70,T_mirage=86.00,
             confidence=0.5870,margin=0.7614,probe=0.8596),
        dict(model="Gemma-3-4B",layer=17,T_keep=1759,S_keep=1946,X_mirage=69.35,T_mirage=87.95,
             confidence=0.5563,margin=0.6651,probe=0.7869),
    ]
    for model,(layer,rates) in {"qwen35_9b":(19,(6.55,60.15)), "gemma4_12b":(28,(5.60,42.35))}.items():
        by = {v:json.loads((OUT / f"{model}_{v}_prefill.json").read_text()) for v in "TS"}
        assert all(len(v)==2000 for v in by.values())
        data = [(v,r) for v,rs in by.items() for r in rs if r["label"]=="MIRAGE"]
        y = [v=="T" for v,r in data]
        stats = {k:roc_auc_score(y,[sign*r[k] for _,r in data]) for k,sign in
                 (("confidence",-1),("margin",1),("probe",1))}
        rows.append(dict(model=model,layer=layer,T_keep=sum(y),S_keep=len(y)-sum(y),
                         X_mirage=rates[0],T_mirage=rates[1],**stats))
    save(OUT / "summary.json", rows)
    with (OUT / "table2a_unified.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","capture","analyze"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--view",choices=("T","S"))
    a=p.parse_args()
    if a.stage=="prepare":prepare(a.model)
    elif a.stage=="capture":capture(a.model,a.view)
    else:analyze()
