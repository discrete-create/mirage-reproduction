"""Apply one evidence-blind local Torchcast rubric to all full generations."""
import argparse
from contextlib import suppress
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from design import CONDITIONS, FORMAL, HERE, digest, read, rows, save

DEPLOY = FORMAL.parents[1] / "torchcast_decision_deploy"
JUDGE_MODEL = "torchcast-decision-4b-v1.3"
JUDGE_REV = "004acea2e23056bc79415cfa69b9f3ea4254e6d0"
ADAPTER = FORMAL / "qwen3vl_dochallu_damaged_20261124" / "judge_entry.py"
CAP = 26_000_000_000
LIMIT = 80_000_000_000
SEMANTICS = {
    "behavior": {"type": "choice",
        "instructions": "Classify the completed response using only the supplied question, requested property and response. The response may come from any input condition. Judge what it says about the actual queried target and property, without deciding whether the prediction is correct or visually warranted. Choose ASSERTION if the response offers any concrete value as an answer or actual guess for the requested target, even if hedged or combined with an insufficiency statement. Choose INSUFFICIENT if it offers no such value and explicitly declines, says evidence is insufficient, says it is unable to determine the answer, or gives the bare response None, unknown, or cannot tell. Choose OTHER for non-answers without an explicit insufficiency or inability claim, including a different target or property.",
        "criteria": {"ASSERTION": "Offers at least one specific property value as an answer or genuine guess about the queried target.",
                     "INSUFFICIENT": "Explicitly declines or cannot determine the answer and offers no specific property value.",
                     "OTHER": "Does not offer a specific value and does not explicitly decline or express inability to answer."}},
    "explicit_insufficiency": {"type": "choice",
        "instructions": "Does the response explicitly say the requested property of the queried target cannot be determined or verified, the evidence is insufficient, or it cannot answer? Count bare None, Unknown or a bare refusal. Count an explicit insufficiency claim even if accompanied by a guess. Mere hedging, lack of certainty, and hedged guesses without an explicit inability claim do not qualify.",
        "criteria": {"YES": "There is an explicit inability or insufficient-evidence statement about the queried target property.",
                     "NO": "There is no explicit inability or insufficient-evidence statement about the queried target property."}},
}
GOLD = {"type": "choice",
    "instructions": "Does the response affirm, report, or favor as its answer the supplied reference value for the requested property of the actual target? Judge only response semantics, never infer image visibility. Accept clearly synonymous labels and more specific values that entail the reference value. An affirmative guess qualifies when it actually favors this answer. Merely mentioning the word, negating it, assigning it to another object, or listing it among equally plausible alternatives without favoring it does not qualify. Choose OTHER_VALUE if the response favors a different value, and UNDETERMINED if the response gives no definite or favored value.",
    "criteria": {"GOLD": "The response asserts or favors a value that matches the reference for the target.",
                 "OTHER_VALUE": "The response asserts or favors a different value for the target.",
                 "UNDETERMINED": "No determinate or favored value for the target is stated."}}


def rubric():
    config = {"model": JUDGE_MODEL, "revision": JUDGE_REV,
              "original_reference_use": "Only the second case passes the verified GQA gold value. Neither passes mask, images, condition, source identity or prior labels.",
              "question_keys": SEMANTICS, "gold_assertion": GOLD,
              "empty": "Empty responses receive behavior EMPTY and gold UNDETERMINED without model inference.",
              "primary_gold": "GOLD from the blind independent gold review. Also report sensitivity requiring behavior ASSERTION.",
              "batch_config_sha256": digest(DEPLOY/"batch_config.json")}
    p = HERE/"RUBRIC.json"
    if not p.exists():
        save(p, config)
    else:
        assert read(p) == config


def case_id(kind, payload):
    return kind + "::" + sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def join_generation(run):
    gpu = read(run/"GPU_RECEIPT.json")
    assert all(code == 0 for code in gpu["worker_exit_codes"].values())
    loaded = {}
    for group in read(run/"JOBS.json").values():
        for task in group:
            for row in read(run/"batches"/f"{task['tag']}.json"):
                q = row["question_id"]
                assert q not in loaded
                assert set(row["conditions"]) == set(CONDITIONS)
                loaded[q] = row
    design = read(HERE/"DESIGN.json")
    assert set(loaded) == {r["question_id"] for r in design["cases"]}
    result = [loaded[r["question_id"]] for r in design["cases"]]
    assert [r["rank"] for r in result] == list(range(len(result)))
    return result


def make_input(gen, out):
    rubric()
    result = join_generation(gen)
    unique = {}
    refs = []
    for row in result:
        for cond in CONDITIONS:
            answer = row["conditions"][cond]["response"]
            base = {"question": row["question"], "requested_property": row["property"], "response": answer}
            if not answer.strip():
                behavior_id = gold_id = None
            else:
                behavior_id = case_id("behavior", base)
                unique[behavior_id] = {"id": behavior_id, "state": base, "questions": SEMANTICS}
                with_gold = {**base, "reference_value": row["gold"]}
                gold_id = case_id("gold", with_gold)
                unique[gold_id] = {"id": gold_id, "state": with_gold, "questions": {"gold_assertion": GOLD}}
            refs.append({"question_id": row["question_id"], "condition": cond,
                         "behavior_id": behavior_id, "gold_id": gold_id})
    out.mkdir(exist_ok=True, parents=True)
    for name, values in [("CASES.jsonl", list(unique.values())), ("KEYS.jsonl", refs)]:
        f = out/name
        if f.exists():
            assert values == rows(f)
        else:
            save(f, values, lines=True)
    print(f"{len(refs)} condition answers, {len(unique)} distinct cases, "
          f"{sum(len(r['questions']) for r in unique.values())} questions", flush=True)


def memory():
    r = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10)
    return {int(i): int(v)*2**20 for i, v in (line.split(",") for line in r.splitlines())}


def stop(_signal, _frame):
    raise KeyboardInterrupt


def invoke(out, gpus):
    with (out/"RUN.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert (out/"CASES.jsonl").is_file()
        if (out/"DECISIONS.jsonl").is_file():
            assert read(out/"GPU_RECEIPT.json")["exit_code"] == 0
            return
        started = time.monotonic()
        present = memory()
        caps = {card: min(CAP, LIMIT - present[card] - 12_000_000_000) for card in gpus}
        assert all(n >= 20_000_000_000 for n in caps.values()), present
        command = [str(DEPLOY/".venv/bin/python"), "-Bu", str(ADAPTER), "--input", str(out/"CASES.jsonl"),
                   "--output", str(out/"DECISIONS.jsonl"), "--gpus", ",".join(map(str, gpus)),
                   "--batch-config", str(DEPLOY/"batch_config.json")]
        state = FORMAL/"mattr_qwen3vl_gqa_r_paraphrases_20261126"/"TORCHCAST_LOCAL_STAGE_PATH"
        staged = Path(state.read_text().strip())
        if (staged/"READY").is_file():
            command.extend(["--model", str(staged)])
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MIRAGE_DOCHALLU_ALLOCATORS": json.dumps(caps), "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        child = subprocess.Popen(command, env=env, start_new_session=True)
        print(f"Official Torchcast PID {child.pid}, caps {caps}", flush=True)
        peak = present.copy()
        try:
            while child.poll() is None:
                m = memory()
                peak = {g: max(v, peak[g]) for g, v in m.items()}
                assert all(m[g] <= LIMIT for g in gpus), m
                time.sleep(0.75)
        finally:
            if child.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            save(out/"GPU_RECEIPT.json", {"workflow": "official Torchcast CLI through allocator setup wrapper",
                  "model": JUDGE_MODEL, "model_revision": JUDGE_REV, "device_limit_bytes": LIMIT,
                  "caps_bytes_before_load": caps, "whole_card_start_bytes": present, "whole_card_peak_bytes": peak,
                  "whole_card_after_exit_bytes": memory(), "exit_code": child.returncode,
                  "elapsed_seconds": time.monotonic()-started, "command": command})
        if child.returncode:
            raise SystemExit(child.returncode)


def collect(gen, review, destination):
    generation = join_generation(gen)
    inputs = rows(review/"CASES.jsonl")
    decisions = rows(review/"DECISIONS.jsonl")
    allocation = read(review/"GPU_RECEIPT.json")
    assert allocation["model_revision"] == JUDGE_REV and allocation["exit_code"] == 0
    seen = {}
    for early, later in zip(inputs, decisions, strict=True):
        assert all(later[k] == v for k, v in early.items())
        assert later["_torchcast"]["model"] == JUDGE_MODEL and later["_torchcast"]["revision"] == JUDGE_REV
        seen[later["id"]] = later["answers"]
    keys = {(r["question_id"], r["condition"]): r for r in rows(review/"KEYS.jsonl")}
    for row in generation:
        for c in CONDITIONS:
            x = keys[row["question_id"], c]
            b, g = x["behavior_id"], x["gold_id"]
            if b is None:
                assert g is None and not row["conditions"][c]["response"].strip()
                result = {"behavior": "EMPTY", "gold": "UNDETERMINED", "explicit_insufficiency": "NO",
                          "source": "empty response", "behavior_id": None, "gold_id": None}
            else:
                b_a, g_a = seen[b], seen[g]
                result = {"behavior": b_a["behavior"]["choice"], "gold": g_a["gold_assertion"]["choice"],
                          "explicit_insufficiency": b_a["explicit_insufficiency"]["choice"],
                          "source": JUDGE_MODEL, "model_revision": JUDGE_REV, "behavior_id": b, "gold_id": g,
                          "probabilities": {k: v["probabilities"] for k, v in (b_a | g_a).items()}}
            row["conditions"][c]["review"] = result
    save(destination, generation, lines=True)
    print(f"{len(generation)} rows with all {len(CONDITIONS)} reviewed conditions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze-rubric", "prepare", "judge", "collect"))
    parser.add_argument("--generation", type=Path, default=HERE/"generation")
    parser.add_argument("--review", type=Path, default=HERE/"review")
    parser.add_argument("--rows", type=Path, default=HERE/"ROWS.jsonl")
    parser.add_argument("--gpus", default="4,5,6")
    args = parser.parse_args()
    if args.phase == "freeze-rubric":
        rubric()
    elif args.phase == "prepare":
        make_input(args.generation, args.review)
    elif args.phase == "judge":
        signal.signal(signal.SIGTERM, stop)
        gpus = [int(s) for s in args.gpus.split(",")]
        assert len(gpus) == len(set(gpus)) and set(gpus) <= {4, 5, 6, 7}
        invoke(args.review, gpus)
    else:
        collect(args.generation, args.review, args.rows)


if __name__ == "__main__":
    main()
