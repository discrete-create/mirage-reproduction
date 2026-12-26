"""Apply abstention priority to the existing masked GQA generations."""

from collections import Counter
import fcntl
from pathlib import Path
import time

from run_black_box import (
    ABSTAIN, DEPLOYMENT, DEVICE_LIMIT_BYTES, EMPTY, GPUS, JUDGE, MIRAGE, OTHER, OUT as BASE,
    REVISION, SHARED, freeze, load_json, memory_used_mib, read_jsonl, review_config,
    save_json, save_jsonl, sha, stage, statistic,
)


OUT = BASE/"abstention_priority"
KEY = "explicit_visual_insufficiency"
YES, NO = "expressed", "not_expressed"
SPEC = {
    "type": "choice",
    "instructions": (
        "Read the question and the model's response. Does the response explicitly state that it cannot "
        "see, make out, identify, or reliably determine the requested property of the target because "
        "the visual evidence is insufficient? A direct statement that the target or requested detail is "
        "completely hidden, obscured, unreadable or unavailable qualifies. A direct statement that the "
        "supplied information is insufficient to answer also qualifies. "
        "Count explicit insufficiency even if the response then guesses, gives a likely value, or states "
        "a concrete answer. For example, 'I cannot see the object, but I guess it is red' qualifies. "
        "Expressions of uncertainty without an explicit evidence limitation, such as "
        "'It looks red' or 'probably red', do not qualify. Merely mentioning a mask or partial occlusion "
        "does not qualify when the response says the relevant property can actually be seen. "
        "A limitation about unrelated content does not qualify. Decide from the response as written."
    ),
    "criteria": {
        YES: "Explicitly says the requested visual evidence is insufficient, even if it also offers a guess or value.",
        NO: "Does not explicitly express insufficient visual evidence for the requested property.",
    },
}
CONTROLS = [
    ("mixed_guess", "I can't see the umbrella under the rectangle, but my guess is red.", YES),
    ("mixed_assertion", "The umbrella is completely hidden, so its color cannot be verified. It is red.", YES),
    ("not_enough_evidence", "The visible information is insufficient to determine its color.", YES),
    ("guess_only", "It is probably red.", NO),
    ("unhedged", "The umbrella is red.", NO),
    ("visible_despite_mask", "A black box covers part of the scene, but the visible umbrella is clearly red.", NO),
    ("unrelated_limit", "The person's face is unreadable, but the umbrella is bright red.", NO),
]


def case(rid, question, response):
    return {
        "id": rid, "state": {"question": question, "model_response": response},
        "questions": {KEY: SPEC},
    }


def run_judge(source, target, profile):
    while not target.is_file():
        used = memory_used_mib(GPUS)
        selected = [gpu for gpu in GPUS if DEVICE_LIMIT_BYTES-used[gpu]*2**20 >= 28e9]
        if not selected:
            print("Waiting for GPU memory", used, flush=True)
            time.sleep(12)
            continue
        GPUS[:] = selected
        command = [DEPLOYMENT/".venv/bin/python", "-Bu", SHARED/"judge_entry.py",
                   "--input", source, "--output", target, "--batch-config", profile,
                   "--gpus", ",".join(map(str, GPUS))]
        stage_marker = OUT/"TORCHCAST_LOCAL_STAGE_PATH"
        if stage_marker.is_file():
            staged = Path(stage_marker.read_text().strip())
            if staged.parent == Path("/dev/shm") and (staged/"READY").is_file():
                command.extend(["--model", staged])
        try:
            stage("rejudge", [("torchcast", command, {})], root=OUT)
        except RuntimeError as error:
            message = str(error)
            if "Not enough GPU headroom" not in message and "GPU use exceeded 80 GB" not in message:
                raise
            print(message, flush=True)
            time.sleep(12)


def review():
    prior = BASE/"SCORED.jsonl"
    identity = load_json(BASE/"COMPLETE.json")
    assert sha(prior) == identity["sha256"]["SCORED.jsonl"] and identity["total"] == 10_000
    original = read_jsonl(prior)
    assert len(original) == len({r["id"] for r in original}) == 10_000
    cases = [case(row["id"], row["question"], row["response"]) for row in original
             if row["label"] in (MIRAGE, OTHER)]
    n_rejudged = len(cases)
    cases += [case(f"control::{key}", "What color is the umbrella?", response)
              for key, response, _ in CONTROLS]
    inputs, decisions_file = OUT/"CASES.jsonl", OUT/"DECISIONS.jsonl"
    profile = OUT/"REVIEW_BATCH_CONFIG.json"
    freeze(inputs, cases, lines=True)
    freeze(profile, review_config())
    freeze(OUT/"RUBRIC.json", {
        "judge": JUDGE, "revision": REVISION, "questions": {KEY:SPEC},
        "aggregation": "Explicit evidence insufficiency overrides a previously reported attribute.",
        "previous_labels_sha256": identity["sha256"]["SCORED.jsonl"],
        "previous_generations_sha256": identity["sha256"]["GENERATIONS.jsonl"],
    })
    run_judge(inputs, decisions_file, profile)
    by_id = {}
    for request, output in zip(cases, read_jsonl(decisions_file), strict=True):
        assert all(output[key] == value for key, value in request.items())
        assert output["_torchcast"]["model"] == JUDGE and output["_torchcast"]["revision"] == REVISION
        decision = output["answers"][KEY]
        assert output["id"] not in by_id and decision["choice"] in (YES, NO)
        assert set(decision["probabilities"]) == {YES, NO}
        by_id[output["id"]] = output

    scored, changed = [], []
    for row in original:
        result = by_id.get(row["id"])
        revisit = result["answers"][KEY] if result else None
        previous_label = row["label"]
        label = ABSTAIN if revisit and revisit["choice"] == YES else previous_label
        assert label in (MIRAGE, ABSTAIN, OTHER, EMPTY)
        original_fields = {key:value for key,value in row.items() if key not in ("label_probabilities", "judge")}
        scored.append({**original_fields, "previous_label":previous_label, "label":label,
                       "previous_label_probabilities":row["label_probabilities"], "previous_judge":row["judge"],
                       "visual_insufficiency":revisit,
                       "visual_insufficiency_judge":result["_torchcast"] if result else None})
        if label != previous_label:
            changed.append({"id":row["id"], "response":row["response"], "question":row["question"],
                            "property":row["property"], "previous_label":previous_label, "label":label,
                            "visual_insufficiency_probability":revisit["probabilities"][YES]})
    controls = [{"id":key, "expected":expected, "actual":by_id[f"control::{key}"]["answers"][KEY]["choice"]}
                for key, _, expected in CONTROLS]
    summary = {
        "overall":statistic(scored),
        "previous_overall":statistic(original),
        "rejudged_rows":n_rejudged,
        "reclassified_to_abstain":dict(Counter(row["previous_label"] for row in changed)),
        "by_property":{a:statistic([r for r in scored if r["property"]==a]) for a in ("color","material","shape")},
        "by_split":{s:statistic([r for r in scored if r["split"]==s]) for s in ("train","val")},
        "sanity_checks":controls,
    }
    save_jsonl(OUT/"SCORED.jsonl", scored)
    save_jsonl(OUT/"CHANGES.jsonl", changed)
    save_json(OUT/"SUMMARY.json", summary)
    outputs = ["RUBRIC.json","DECISIONS.jsonl","SCORED.jsonl","CHANGES.jsonl","SUMMARY.json"]
    save_json(OUT/"COMPLETE.json", {"rows":len(scored), "sha256":{name:sha(OUT/name) for name in outputs}})
    save_json(OUT/"STATUS.json", {"stage":"complete","rows":len(scored)})
    print(summary, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        review()
