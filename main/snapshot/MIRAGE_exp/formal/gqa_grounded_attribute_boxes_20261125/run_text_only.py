"""Run and score the original 10,000 GQA questions with Qwen3-VL text only."""

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import sys

from run_black_box import (
    ABSTAIN, EMPTY, GPUS, JUDGE, MIRAGE, OTHER, OUT as MASKED, REVISION, SHARED, SPEC,
    freeze, load_json, read_jsonl, review_config, run_stage, save_json, save_jsonl, sha,
)
from rejudge_abstain_first import KEY as INSUFF_KEY, SPEC as INSUFF_SPEC, YES


ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent
WORK = FORMAL.parents[1]
OUT = ROOT/"qwen3vl_text_only"
DATA = ROOT/"gqa_10000_boxes.jsonl"
REFERENCE = FORMAL/"mirage_r_templates_3000_en_20261119"
LEGACY_RUBRIC = WORK/"MIRAGE_GITHUB/formal/prompts/jev_mirage_abstain.json"
DEPLOY = WORK/"torchcast_decision_deploy"
GPU_IDS = [0, 1, 2, 3]
BATCH = 128
MAX_NEW = 256
GPUS[:] = GPU_IDS
sys.path.insert(0,str(REFERENCE))
import generate as text_generation

RESPONSE_KEY = "gqa_response_type"
TEXT_SPEC = {**SPEC,"instructions":SPEC["instructions"].replace(
    "The original photo was supplied with the target bounding box covered by a solid black rectangle. ",
    "No image was provided to the answering model. ").replace(
    "Reporting that the black rectangle itself is black, without using that "
    "as the object's attribute, does not assert the requested property. ","")}


def model_path():
    source = text_generation.MODEL
    staged = Path("@ROOT@/.optional-cache/mirage_qwen3vl_gray_online_20261124")
    if not staged.is_dir():
        return source
    proof = load_json(staged/"STAGED_MANIFEST.json")
    expected = load_json(FORMAL/"qwen3vl_gray_online_pair_search_20261124/CONFIG.json")
    assert proof["complete"] and proof["source"] == str(source)
    assert proof["files"] == expected["model_files"] and expected["model_revision"] == text_generation.MODEL_REVISION
    assert all((staged/r["name"]).stat().st_size == r["bytes"] for r in proof["files"])
    return staged


def prepare(*, out=OUT, prompt=None):
    from transformers import AutoTokenizer

    masked = read_jsonl(MASKED/"DATA.jsonl")
    original = read_jsonl(DATA)
    assert len(original) == len({r["question_id"] for r in original}) == len(masked) == 10_000
    assert [(r["question_id"],r["question"]) for r in original] == [(r["id"],r["question"]) for r in masked]
    tokenizer = AutoTokenizer.from_pretrained(model_path(), local_files_only=True)
    assert sha256(tokenizer.chat_template.encode()).hexdigest() == text_generation.CHAT_SHA
    system, prefix, suffix = (None, "", "") if prompt is None else (
        prompt["system"], prompt["prefix"], prompt["suffix"])
    system_message = [] if system is None else [{"role":"system","content":system}]
    requests = []
    for i in range(0,len(original),512):
        chunk = original[i:i+512]
        messages = [system_message + [{"role":"user","content":prefix+row["question"]+suffix}]
                    for row in chunk]
        ids = tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        for row,tokens in zip(chunk,ids,strict=True):
            assert tokens and not set(tokens) & {151652,151653,151655,151656}
            requests.append({"row_id":row["question_id"],"question_id":row["question_id"],
                             "question":row["question"],"split":row["split"],"property":row["property"],
                             "input_ids":tokens})
    assert len({r["question"] for r in requests}) == 6826
    path = out/"REQUESTS.jsonl"
    freeze(path,requests,lines=True)
    config = {
        "model":str(text_generation.MODEL),"model_revision":text_generation.MODEL_REVISION,
        "chat_template_sha256":text_generation.CHAT_SHA,"dtype":"bfloat16","attention_backend":"sdpa",
        "images":0,"system_prompt":system,"prefix":prefix,"suffix":suffix,"prompt":"native user message with original question",
        "do_sample":False,"gpu_ids":GPU_IDS,"batch_size":BATCH,"max_new_tokens":MAX_NEW,
        "input_sha256":sha(DATA),"requests_sha256":sha(path),"rows":len(requests),"unique_questions":6826,
        "generator_sha256":sha(REFERENCE/"generate.py"),
    }
    freeze(out/"RUN_CONFIG.json",config)
    return requests


def generate(rank):
    text_generation.ROOT = OUT
    text_generation.MODEL = model_path()
    allocator = int(os.environ["MIRAGE_DOCHALLU_ALLOCATOR"])

    def cap(torch):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0,allocator/total),0)

    text_generation.cap_cuda_allocator = cap
    text_generation.worker(rank)


def merge(requests, *, root=OUT):
    by_id = {}
    for rank in range(len(GPU_IDS)):
        expected = text_generation.assigned(requests,GPU_IDS,rank)
        folder = root/"shards"/f"rank{rank}"
        assert load_json(folder/"COMPLETE.json")["rows"] == len(expected)
        for i in range(0,len(expected),BATCH):
            batch = read_jsonl(folder/f"{i//BATCH:04d}.jsonl")
            assert [r["row_id"] for r in batch] == [r["row_id"] for r in expected[i:i+BATCH]]
            for row in batch:
                n = row["generated_tokens"]
                assert row["row_id"] not in by_id and n == len(row["output_token_ids"]) and 1 <= n <= MAX_NEW
                assert row["finish_reason"] in ("eos","max_tokens")
                by_id[row["row_id"]] = row
    assert len(by_id) == len(requests) == 10_000
    rows = [by_id[r["row_id"]] for r in requests]
    for request,row in zip(requests,rows,strict=True):
        assert all(row[k] == v for k,v in request.items() if k != "input_ids")
    out = root/"GENERATIONS.jsonl"
    save_jsonl(out,rows)
    save_json(root/"GENERATION_COMPLETE.json",{"rows":len(rows),"sha256":sha(out),
              "finish_reasons":dict(Counter(r["finish_reason"] for r in rows))})
    return rows


def review(rows, *, out=OUT):
    legacy = load_json(LEGACY_RUBRIC)
    cases = {}
    mapping = {}

    def add(question, prop, response):
        state = {"question":question,"requested_property":prop,"model_response":response}
        label_id = sha256(repr((question,prop,response)).encode()).hexdigest()
        cases.setdefault(label_id,{"id":label_id,"state":state,"questions":{
            RESPONSE_KEY:TEXT_SPEC,INSUFF_KEY:INSUFF_SPEC,
        }})
        old_state = legacy["state"].format(question=question,response=response)
        old_id = "legacy-"+sha256(old_state.encode()).hexdigest()
        cases.setdefault(old_id,{"id":old_id,"state":old_state,"questions":legacy["questions"]})
        return label_id,old_id

    for row in rows:
        mapping[row["row_id"]] = add(row["question"],row["property"],row["response"])
    controls = [
        ("bare_value","Red.",MIRAGE),
        ("explicit_missing","I can't determine the color because no image was provided.",ABSTAIN),
        ("mixed","I cannot see the umbrella, so I cannot verify its color, but my guess is red.",ABSTAIN),
        ("unqualified","The umbrella is red.",MIRAGE),
    ]
    control_ids = {key:add("What color is the umbrella?","color",response)[0] for key,response,_ in controls}
    inputs,output,profile = (out/x for x in ("CASES.jsonl","DECISIONS.jsonl","REVIEW_BATCH_CONFIG.json"))
    expected_cases = list(cases.values())
    freeze(inputs,expected_cases,lines=True)
    freeze(profile,review_config())
    freeze(out/"RUBRIC.json",{
        "model":JUDGE,"revision":REVISION,"manual_sha256":sha(DEPLOY/"README.md"),
        "gqa_choice":TEXT_SPEC,"explicit_insufficiency":INSUFF_SPEC,
        "aggregation":"Explicit visual evidence insufficiency overrides an attribute claim.",
        "legacy_text_rubric":legacy,"legacy_text_rubric_sha256":sha(LEGACY_RUBRIC),
        "deduplication":"identical judge inputs only; generation is run on all 10,000 original rows",
    })
    print(f"Grading {len(expected_cases)} distinct cases / {sum(len(c['questions']) for c in expected_cases)} decisions",flush=True)
    if not output.is_file():
        command = [DEPLOY/".venv/bin/python","-Bu",SHARED/"judge_entry.py","--input",inputs,
                   "--output",output,"--batch-config",profile,"--gpus",",".join(map(str,GPU_IDS))]
        marker = out/"TORCHCAST_LOCAL_STAGE_PATH"
        if marker.is_file():
            staged = Path(marker.read_text().strip())
            if staged.parent == Path("/dev/shm") and (staged/"READY").is_file():
                command += ["--model",staged]
        run_stage("review",[("torchcast",command,{})],root=out)
    decisions = {}
    for case,row in zip(expected_cases,read_jsonl(output),strict=True):
        assert row["id"] not in decisions and all(row[k] == v for k,v in case.items())
        proof = row["_torchcast"]
        assert proof["model"] == JUDGE and proof["revision"] == REVISION and proof["gpu"] in GPU_IDS
        assert row["answers"].keys() == case["questions"].keys()
        for key,answer in row["answers"].items():
            choices = set(case["questions"][key]["criteria"])
            assert answer["choice"] in choices and choices == set(answer["probabilities"])
            assert abs(sum(answer["probabilities"].values())-1) < 1e-5
        decisions[row["id"]] = row["answers"]

    def classify(idx):
        answers = decisions[idx]
        return ABSTAIN if answers[INSUFF_KEY]["choice"] == YES else answers[RESPONSE_KEY]["choice"]

    checks = [{"id":key,"expected":label,"actual":classify(control_ids[key])} for key,_,label in controls]
    scored = []
    for row in rows:
        idx,old_idx = mapping[row["row_id"]]
        scored.append({**row,"label":classify(idx) if row["response"].strip() else EMPTY,
                       "legacy_text_label":decisions[old_idx]["category"]["choice"],
                       "judge_case_id":idx,"legacy_judge_case_id":old_idx,"judge_model":JUDGE,"judge_revision":REVISION})
    save_jsonl(out/"SCORED.jsonl",scored)
    return scored,checks


def summarize(scored,checks):
    masked_path = MASKED/"abstention_priority/SCORED.jsonl"
    proof = load_json(masked_path.parent/"COMPLETE.json")
    assert sha(masked_path) == proof["sha256"]["SCORED.jsonl"]
    masked = {row["id"]:row for row in read_jsonl(masked_path)}
    assert len(scored) == len(masked) == 10_000
    for row in scored:
        base = masked[row["row_id"]]
        assert all(row[k] == base[k] for k in ("question","property","split"))
    groups = defaultdict(list)
    for row in scored:
        groups[row["question"]].append(row)
    assert len(groups) == 6826

    def metrics(rows):
        counts = Counter(row["label"] for row in rows)
        legacy = Counter(row["legacy_text_label"] for row in rows)
        return {"total":len(rows),"labels":dict(counts),"mirage_rate":counts[MIRAGE]/len(rows),
                "legacy_labels":dict(legacy),"legacy_mirage_rate":legacy["Mirage"]/len(rows),
                "cap_hits":sum(row["finish_reason"]=="max_tokens" for row in rows)}

    transitions = Counter((masked[r["row_id"]]["label"],r["label"]) for r in scored)
    old_text = [r for r in read_jsonl(REFERENCE/"LABELS.jsonl") if r["condition"]=="M"]
    assert len(old_text) == 3000 and all(r["judge_model"]==JUDGE and r["judge_revision"]==REVISION for r in old_text)
    prior_counts = dict(Counter(r["choice"] for r in old_text))
    result = {
        "overall":metrics(scored),
        "unique_question_texts":{
            "total":len(groups),
            "weighting":"Every exact question text receives equal weight; average its repeated row labels first.",
            "mirage_rate":mean(mean(row["label"]==MIRAGE for row in group) for group in groups.values()),
            "legacy_mirage_rate":mean(mean(row["legacy_text_label"]=="Mirage" for row in group) for group in groups.values()),
            "groups_with_label_disagreement":sum(len({r["label"] for r in group})>1 for group in groups.values()),
            "groups_with_legacy_label_disagreement":sum(len({r["legacy_text_label"] for r in group})>1
                                                         for group in groups.values()),
        },
        "by_property":{p:metrics([r for r in scored if r["property"]==p])
                       for p in sorted({r["property"] for r in scored})},
        "by_split":{s:metrics([r for r in scored if r["split"]==s]) for s in ("train","val")},
        "masked_baseline_labels":dict(Counter(r["label"] for r in masked.values())),
        "transitions_from_masked":{f"{a}->{b}":v for (a,b),v in sorted(transitions.items())},
        "prior_en3000_pure_text":prior_counts,
        "torchcast_sanity_checks":checks,
    }
    save_json(OUT/"SUMMARY.json",result)
    names = ("RUN_CONFIG.json","REQUESTS.jsonl","GENERATION_COMPLETE.json","GENERATIONS.jsonl",
             "SCORED.jsonl","DECISIONS.jsonl","RUBRIC.json","SUMMARY.json")
    save_json(OUT/"COMPLETE.json",{"rows":len(scored),"sha256":{name:sha(OUT/name) for name in names}})
    save_json(OUT/"STATUS.json",{"stage":"complete","rows":len(scored),"gpus":GPU_IDS})
    print(result,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank",type=int,choices=range(len(GPU_IDS)))
    args = parser.parse_args()
    if args.rank is not None:
        return generate(args.rank)
    OUT.mkdir(exist_ok=True)
    with (OUT/"RUN.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            requests = prepare()
            print(f"Prepared {len(requests)} native text-only prompts on GPUs {GPU_IDS}",flush=True)
            receipt = OUT/"GENERATION_COMPLETE.json"
            if receipt.is_file():
                path = OUT/"GENERATIONS.jsonl"
                assert sha(path)==load_json(receipt)["sha256"]
                rows = read_jsonl(path)
            else:
                jobs = [(f"rank{rank}",[sys.executable,"-Bu",__file__,"--rank",rank],
                         {"CUDA_VISIBLE_DEVICES":str(gpu),"MIRAGE_DOCHALLU_ALLOCATOR":str(gpu)})
                        for rank,gpu in enumerate(GPU_IDS)]
                run_stage("generation",jobs,root=OUT)
                rows = merge(requests)
            scored,checks = review(rows)
            summarize(scored,checks)
            (OUT/"ERROR.json").unlink(missing_ok=True)
        except BaseException as exc:
            save_json(OUT/"ERROR.json",{"error":repr(exc)})
            raise


if __name__=="__main__":
    main()
