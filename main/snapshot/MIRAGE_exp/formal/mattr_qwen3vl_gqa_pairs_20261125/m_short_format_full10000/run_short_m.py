"""Native greedy answers with one common short-answer suffix on all original GQA questions."""

from argparse import ArgumentParser
from pathlib import Path
from math import prod
import sys

HERE = Path(__file__).resolve().parent
PAIR = HERE.parent
FORMAL = PAIR.parent
LENS = PAIR/"p01_l35_native_logit_lens_full10000"
PATCH = FORMAL/"mattr_qwen3vl_gqa_m32_patching_20261126"
sys.path[:0] = [str(PATCH), str(PAIR/"mlp_separate_budget_all_templates"),
                str(PAIR/"screened_head_mlp_patching_all_templates")]
from generate_patches import Patcher, model_path
from prepare import CHAT_SHA, MODEL, MODEL_REVISION, digest, indexed, read, rows, save
import gpu_stage


SUFFIX = "\n\nAnswer with only the requested attribute value or None."
GPU = tuple(str(i) for i in range(8))
CAP = 256
MAX_BATCH = 128
IMAGE_TOKEN_BUDGET = 36_000
CONFIG = HERE/"CONFIG.json"


def freeze():
    from transformers import AutoTokenizer
    config_path = LENS/"CONFIG.json"
    config = read(config_path)
    assert config["model_revision"] == MODEL_REVISION and Path(config["model"]) == MODEL
    input_paths = {mode: Path(config["modes"][mode]["native"]) for mode in ("image", "text")}
    image, text = (indexed(input_paths[mode]) for mode in ("image", "text"))
    assert len(image) == len(text) == 10000 and set(image) == set(text)
    metadata = FORMAL/"gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl"
    gt = indexed(metadata)
    assert set(gt) == set(image)
    order = list(image)
    tokenizer = AutoTokenizer.from_pretrained(model_path(), local_files_only=True)
    from hashlib import sha256
    assert sha256(tokenizer.chat_template.encode()).hexdigest() == CHAT_SHA
    ids, specs, data = {}, [], []
    for pos in range(0, len(order), 512):
        qids = order[pos:pos+512]
        messages = [[{"role": "user", "content": image[q]["question"] + SUFFIX}] for q in qids]
        output = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        for q, row in zip(qids, output, strict=True):
            assert len(row) > len(text[q]["input_ids"]) and not set(row) & {151652,151653,151655,151656}
            ids[q] = row
    for q in order:
        a, b, g = image[q],text[q],gt[q]
        assert all(a[k] == b[k] == g[k] for k in ("question", "property", "split"))
        data.append({"question_id":q, "question":a["question"], "property":a["property"], "split":a["split"],
                     "gold":g["answer"], "image_id":g["image_id"], "image_path":a["image_path"],
                     "image_grid_thw":a["image_grid_thw"], "input_ids":ids[q],
                     "historical_label": {"image":a["label"], "text":b["label"]}})
    data_path = HERE/"REQUESTS.jsonl"
    save(data_path,data,lines=True)
    cost_img = {r["question_id"]:len(r["input_ids"])+prod(r["image_grid_thw"])//4+2 for r in data}
    cost_txt = {q:len(ids[q]) for q in order}
    for mode, costs in (("image", cost_img), ("text", cost_txt)):
        candidates = sorted(order, key=lambda q: (costs[q],q))
        cursor = 0
        while cursor < len(candidates):
            end = cursor
            while end < len(candidates) and end-cursor < MAX_BATCH:
                if mode == "image" and costs[candidates[end]]*(end-cursor+1) > IMAGE_TOKEN_BUDGET and end > cursor:
                    break
                end += 1
            qids = candidates[cursor:end]
            weight = len(qids)*(costs[qids[-1]]+24)
            specs.append({"id":f"{mode}_{len(specs):03}","mode":mode,"qids":qids,"weight":weight})
            cursor = end
    payload = {"model":str(MODEL),"revision":MODEL_REVISION,"chat_template_sha256":CHAT_SHA,
               "question_suffix":SUFFIX,"system_prompt":None,"special_operation":"append only output format",
               "decoder":{"do_sample":False,"max_new_tokens":CAP,"max_batch_size":MAX_BATCH,
                          "image_max_estimated_padded_tokens":IMAGE_TOKEN_BUDGET,"dtype":"BF16","attention":"SDPA"},
               "qids":order,"batches":specs,
               "source_sha256":{str(p):digest(p) for p in (config_path, metadata, *input_paths.values(),
                                                          data_path, Path(__file__))}}
    save(CONFIG,payload)
    print(f"Frozen {len(order)*2:,} outputs in {len(specs)} batches",flush=True)


def worker(device, jobs):
    cfg = read(CONFIG)
    planned = read(jobs)
    requests = indexed(HERE/"REQUESTS.jsonl")
    p = Patcher()
    for spec in planned[device]:
        dest = HERE/"generation/batches"/f"{spec['id']}.jsonl"
        examples = [requests[q] for q in spec["qids"]]
        mode = spec["mode"]
        if mode == "image":
            examples = [{**m, "question":m["question"]+cfg["question_suffix"]} for m in examples]
        encoded = p.encode(examples,mode)
        ids, outputs, endings, _, _ = p.generate(encoded,mode,cap=cfg["decoder"]["max_new_tokens"])
        prompt_lengths = encoded["attention_mask"].sum(-1).cpu().tolist()
        answers = [{"question_id":q,"mode":mode,"response":a,"output_token_ids":seq,
                    "first_token_id":seq[0],"finish_reason":"eos" if stop=="eos" else "length",
                    "input_tokens":ln,"generated_tokens":len(seq)}
                   for q,a,seq,stop,ln in zip(spec["qids"],outputs,ids,endings,prompt_lengths,strict=True)]
        save(dest,answers,lines=True)
        print(f"{spec['id']} {len(answers)} responses",flush=True)


def run(devices, tag):
    cfg = read(CONFIG)
    assert all(digest(Path(p)) == h for p,h in cfg["source_sha256"].items())
    target = HERE/"generation/batches"
    target.mkdir(parents=True,exist_ok=True)
    schedule = {g:[] for g in devices}
    cost = {g:0 for g in devices}
    for spec in sorted(cfg["batches"],key=lambda x:x["weight"],reverse=True):
        if (target/f"{spec['id']}.jsonl").is_file():
            continue
        g = min(cost,key=cost.get)
        schedule[g].append(spec)
        cost[g] += spec["weight"]
    for g in schedule:
        schedule[g] = sorted(schedule[g],key=lambda x:x["id"])
    plan = HERE/"generation"/f"WORK_{tag}.json"
    save(plan,schedule)
    gpu_stage.HERE = HERE
    receipt = gpu_stage.supervise("short_m",devices,tag,
           {g:[str(Path(__file__)),"worker","--gpu",g,"--jobs",str(plan)] for g in devices},
           lambda:{"completed_batches":len(list(target.glob("*.jsonl"))),"total_batches":len(cfg["batches"])})
    all_rows = {}
    for spec in cfg["batches"]:
        answer = rows(target/f"{spec['id']}.jsonl")
        assert [r["question_id"] for r in answer] == spec["qids"] and all(r["mode"] == spec["mode"] for r in answer)
        for a in answer:
            assert (a["mode"],a["question_id"]) not in all_rows
            all_rows[a["mode"],a["question_id"]] = a
    assert len(all_rows) == len(cfg["qids"])*2
    path = HERE/"generation/GENERATIONS.jsonl"
    save(path,(all_rows[m,q] for m in ("image","text") for q in cfg["qids"]),lines=True)
    save(HERE/"generation/COMPLETE.json",{"sha256":digest(path), "rows":len(all_rows),
                                         "config_sha256":digest(CONFIG),"gpu_receipt":str(receipt),
                                         "gpu_receipt_sha256":digest(receipt)})


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("freeze","run","worker"))
    cli.add_argument("--gpu")
    cli.add_argument("--gpus",default=",".join(GPU))
    cli.add_argument("--jobs",type=Path)
    cli.add_argument("--tag",default="initial")
    args=cli.parse_args()
    if args.phase=="freeze":
        freeze()
    elif args.phase=="run":
        run(args.gpus.split(","),args.tag)
    else:
        worker(args.gpu,args.jobs)
