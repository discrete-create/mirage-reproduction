"""Score the complete answers with the corresponding original Torchcast rubrics."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import signal
import unicodedata

from e_jobs import consistent, source_tools
from gpu_admission import available_inventory
from onevision_protocol import CONFIG, SOURCE, atomic, digest, indexed, lines, read

VARIANT_LITERAL = {"p01": "None", "unknown": "unknown", "cannot_tell": "cannot tell", "na": "N/A", "free": None}
METRICS = ("mirage", "abstain", "strict_fallback", "empty", "other", "coverage", "gold", "rule_mirage", "rule_gold")


def text_rule(text):
    return " ".join(unicodedata.normalize("NFKC", text).strip().removesuffix(".").casefold().split())


def score(cfg, path, devices, rubric, *, references=()):
    folder = path.parent
    output = folder / "scored.jsonl"
    work = folder / "judging"
    cases_path, decisions_path = (work / f"{name}.jsonl" for name in ("CASES", "DECISIONS"))
    seal = work / "COMPLETE.json"
    input_sha = {str(p): digest(p) for p in (path, *references)}
    if seal.is_file():
        proof = read(seal)
        assert proof["config_sha256"] == digest(CONFIG) and proof["inputs_sha256"] == input_sha
        assert proof["rubric"] == rubric and proof["scored_sha256"] == digest(output)
        return output

    requests = indexed(Path(cfg["requests"]))
    gold = indexed(Path(cfg["gold_manifest"]))
    requests = {q: {**row, "gold": gold[q]["answer"]} for q, row in requests.items()}
    _, judge, short, e2 = source_tools()
    colors = read(SOURCE / "E4" / "COLOR_SYNONYMS.json")["canonical_map"]

    def rubric_for(row):
        return ("gold" if row["condition"] in {"O", "S"} else "p01") if rubric == "native" else rubric

    def rule_value(prop, string, use_gold):
        normalized = text_rule(string)
        return colors.get(normalized, normalized) if prop == "color" and use_gold else normalized

    vocabulary, gold_vocabulary = defaultdict(set), defaultdict(set)
    for row in requests.values():
        for enabled, lookup in ((False, vocabulary), (True, gold_vocabulary)):
            lookup[row["property"]].add(rule_value(row["property"], row["gold"], enabled))
    variant_vocabulary = e2.lexica(requests)
    registries = {}
    counts = Counter()

    def case(state, questions):
        identity = sha256(json.dumps((state, questions), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        value = {"id": identity, "state": state, "questions": questions}
        assert registries.setdefault(identity, value) == value
        return identity

    def describe(row):
        q = requests[row["question_id"]]
        response = row["response"].strip()
        eos = row["finish_reason"] == "eos"
        base = {"question": q["question"], "requested_property": q["property"]}
        if not response:
            return None, None
        selected = rubric_for(row)
        if selected == "e2":
            if not eos:
                return None, None
            return case({**base, "response": response}, e2.SPEC), None
        if selected == "p01":
            key, question = short.MODES[row["mode"]]
            questions = {key: question, short.INSUFF_KEY: short.INSUFF_SPEC, short.FORMAT_KEY: short.FORMAT_SPEC}
            return case({**base, "model_response": response}, questions), None
        assert selected == "gold"
        state = {**base, "response": response}
        behavior_id = case(state, {"behavior": judge.SEMANTICS["behavior"]})
        gold_id = case({**state, "reference_value": q["gold"]}, {"gold_assertion": judge.GOLD})
        return behavior_id, gold_id

    def rows():
        for source in (path, *references):
            yield from lines(source)

    for row in rows():
        if "native_semantic_behavior" not in row:
            describe(row)
    consistent(cases_path, registries.values(), jsonl=True)
    if registries and not decisions_path.exists():
        inventory = available_inventory()
        review_devices = [int(g) for g in devices if int(g) in inventory]
        if not review_devices:
            raise RuntimeError("Review requires at least one available allocated GPU")
        print(f"OneVision Torchcast review on GPUs {review_devices}: {len(registries)} cases", flush=True)
        signal.signal(signal.SIGTERM, judge.stop)
        judge.invoke(work, review_devices)
    if registries:
        receipt = read(work / "GPU_RECEIPT.json")
        assert receipt["exit_code"] == 0 and receipt["model_revision"] == judge.JUDGE_REV
        assert all(value <= cfg["decoder"]["whole_gpu_limit_bytes"] for value in receipt["whole_card_peak_bytes"].values())
    elif not decisions_path.exists():
        atomic(decisions_path, [], jsonl=True)

    decisions = {}
    for actual, expected in zip(lines(decisions_path), registries.values(), strict=True):
        assert all(actual[k] == value for k, value in expected.items())
        assert (actual["_torchcast"]["model"], actual["_torchcast"]["revision"]) == (judge.JUDGE_MODEL, judge.JUDGE_REV)
        assert actual["answers"].keys() == expected["questions"].keys()
        labels = {}
        for key, answer in actual["answers"].items():
            criteria = expected["questions"][key]["criteria"]
            assert answer["choice"] in criteria and answer["probabilities"].keys() == criteria.keys()
            assert abs(sum(answer["probabilities"].values()) - 1) < 1e-5
            labels[key] = answer["choice"]
        decisions[actual["id"]] = labels

    def labelled():
        for row in rows():
            q = requests[row["question_id"]]
            response = row["response"].strip()
            eos = row["finish_reason"] == "eos"
            prop = q["property"]
            variant = row.get("variant", "p01")
            if row.get("receiver") == "M":
                variant = "p01"
            if "native_semantic_behavior" in row:
                assert row["judge_model"] == judge.JUDGE_MODEL and row["judge_revision"] == judge.JUDGE_REV
                assert {"semantic_label", "semantic_gold", "rule_label", "rule_gold"} <= row.keys()
                counts[row["semantic_label"]] += 1
                yield row
                continue
            selected = rubric_for(row)
            raw = rule_value(prop, response, selected == "gold")
            lookup = gold_vocabulary if selected == "gold" else vocabulary
            if selected == "e2":
                rule = e2.strict_label(row, variant, prop, variant_vocabulary)
            else:
                rule = ("EMPTY" if not response else "FORMAT_OTHER" if not eos
                        else "ABSTAIN" if response == "None" else "MIRAGE"
                        if raw in lookup[prop] else "FORMAT_OTHER")
            behavior_id, gold_id = describe(row)
            if selected == "e2":
                behavior = (decisions[behavior_id]["behavior"] if behavior_id else
                            "FORMAT_OTHER" if response else "EMPTY")
                semantic = behavior
            elif selected == "p01":
                answers = decisions.get(behavior_id)
                if answers is None:
                    behavior = semantic = "EMPTY"
                else:
                    key = short.MODES[row["mode"]][0]
                    behavior = "ABSTAIN" if answers[short.INSUFF_KEY] == short.YES else answers[key]
                    semantic = ("ABSTAIN" if response == "None" and eos else "MIRAGE"
                                if eos and behavior == "MIRAGE" and answers[short.FORMAT_KEY] == "yes"
                                else "FORMAT_OTHER")
            else:
                behavior = ({"ASSERTION": "MIRAGE", "INSUFFICIENT": "ABSTAIN", "OTHER": "FORMAT_OTHER"}[
                    decisions[behavior_id]["behavior"]] if behavior_id else "EMPTY")
                semantic = behavior
            fallback = VARIANT_LITERAL.get(variant)
            match = behavior == "MIRAGE" and gold_id is not None and decisions[gold_id]["gold_assertion"] == "GOLD"
            rule_gold = rule == "MIRAGE" and raw == rule_value(prop, q["gold"], selected == "gold")
            counts[semantic] += 1
            yield {**row, "question": q["question"], "property": prop, "split": q["split"], "gold": q["gold"],
                   "image_id": q["source_image_id"], "repeated_across_split": q["cross_split_stem_duplicate"],
                   "rule_label": rule, "rule_gold": bool(rule_gold), "semantic_label": semantic,
                   "semantic_format_label": semantic, "semantic_behavior": behavior, "semantic_gold": match,
                   "strict_fallback": bool(eos and fallback is not None and response == fallback),
                   "semantic_id": behavior_id, "semantic_gold_id": gold_id,
                   "semantic_model": judge.JUDGE_MODEL if behavior_id else None,
                   "semantic_revision": judge.JUDGE_REV if behavior_id else None,
                   "judge_model": judge.JUDGE_MODEL if behavior_id else None,
                   "judge_revision": judge.JUDGE_REV if behavior_id else None}

    atomic(output, labelled(), jsonl=True)
    atomic(seal, {"rubric": rubric, "config_sha256": digest(CONFIG), "inputs_sha256": input_sha,
                  "cases_sha256": digest(cases_path), "decisions_sha256": digest(decisions_path),
                  "rows": counts.total(), "label_counts": dict(counts), "scored_sha256": digest(output),
                  "torchcast": cfg["judge"]})
    return output


def row_metrics(row):
    label = row["semantic_label"]
    return (label == "MIRAGE", row["semantic_behavior"] == "ABSTAIN", row["strict_fallback"],
            label == "EMPTY", label == "FORMAT_OTHER", label == "MIRAGE", row["semantic_gold"],
            row["rule_label"] == "MIRAGE", row["rule_gold"])


def summarize(path, cfg, stage, *, extra=None, references=()):
    # Retain only compact per-question evaluation indicators in memory.
    from e_jobs import source_tools
    source_tools()
    from cluster_stats import estimate, holm, rank_p
    import numpy as np

    packed = defaultdict(dict)
    labels = defaultdict(Counter)
    for source in (path, *references):
        for row in lines(source):
            cond, arm, q = (row[k] for k in ("condition", "arm", "question_id"))
            if stage != "Native" and row["split"] != "val":
                continue
            key = (cond, arm)
            indicators = row_metrics(row)
            assert q not in packed[key], (stage, key, q)
            packed[key][q] = (indicators, row["image_id"], row["repeated_across_split"], row["swap_l2"])
            if row["finish_reason"] == "eos" and row["response"].strip() in ("None", "none", "unknown", "cannot tell", "N/A"):
                labels[key][row["response"].strip()] += 1

    def left_reference(arm):
        if arm == "R1_neutral":
            return "M" if stage == "E4" else None
        if arm in {"M", "R"}:
            return None
        if arm.startswith("reverse_"):
            return "R1_neutral"
        if arm.startswith("cross_p01_"):
            return arm.removeprefix("cross_p01_")
        if stage == "E2":
            return arm.split("_top", 1)[0].split("_uniform", 1)[0].split("_norm", 1)[0].split("_high_change", 1)[0] + "_M"
        return "M"

    def report(no_duplicate):
        rates, comparisons = {}, {}
        for key, values in packed.items():
            cond, arm = key
            qids = [q for q, row in values.items() if not no_duplicate or not row[2]]
            if not qids:
                continue
            name = f"{cond}/{arm}"
            mat = np.array([values[q][0] for q in qids], dtype=np.float32)
            rate = dict(zip(METRICS, mat.mean(axis=0).astype(float).tolist(), strict=True))
            rates[name] = {"n": len(qids), "source_images": len({values[q][1] for q in qids}), **rate}
            magnitudes = [values[q][3] for q in qids]
            if all(v is not None for v in magnitudes):
                rates[name]["live_swap_rms"] = float(np.sqrt(np.mean(np.square(magnitudes))))
            if not no_duplicate:
                rates[name]["exact_fallback_counts"] = dict(labels[key])
            baseline = left_reference(arm)
            # Pair every target contrast. Random/dose control rates remain
            # individually logged for rank tests and confidence curves.
            if baseline is None or (cond, baseline) not in packed or any(
                f"_{name}_" in arm or arm.startswith(name + "_") for name in ("uniform", "norm", "high_change")
            ):
                continue
            prior = packed[cond, baseline]
            if not set(qids) <= prior.keys():
                continue
            prior_mat = np.array([prior[q][0] for q in qids], dtype=np.float32)
            cluster = [values[q][1] for q in qids]
            cols = ("gold", "coverage", "abstain", "rule_gold") if cond in {"O", "S"} else ("mirage", "abstain", "rule_mirage", "strict_fallback")
            comparisons[name] = {
                m: estimate(mat[:, METRICS.index(m)] - prior_mat[:, METRICS.index(m)], cluster)
                for m in cols
            }
        rank_tests, corrected = {}, {}
        for target, item in rates.items():
            cond, arm = target.split("/", 1)
            baseline = left_reference(arm)
            baseline_name = f"{cond}/{baseline}"
            if baseline_name not in rates:
                continue
            if stage == "E1":
                if arm == "full_top32":
                    prefix = "forward_k032"
                elif arm == "reverse_top32":
                    prefix = "reverse_k032"
                elif arm.startswith("dose_") and arm.endswith("_top"):
                    prefix = arm.removesuffix("_top")
                else:
                    continue
            elif stage == "E2" and arm.endswith("_top32"):
                prefix = arm.removesuffix("_top32")
            elif stage == "E4" and arm == "full_top32":
                prefix = "original"
            elif stage == "E5" and arm in {"intersection", "union", "image_only", "text_only", "image_top32", "text_top32"}:
                prefix = arm
            else:
                continue
            if stage == "E1":
                endpoints = (("strict_fallback", -1), ("abstain", -1), ("mirage", 1)) if arm.startswith("reverse_") else (
                    ("rule_mirage", -1), ("mirage", -1), ("abstain", 1))
            elif stage == "E2":
                endpoints = (("mirage", -1), ("abstain", 1), ("rule_mirage", -1))
            elif stage == "E4":
                endpoints = (("gold", 1), ("rule_gold", 1))
            else:
                endpoints = (("mirage", -1), ("rule_mirage", -1))
            for family in ("uniform", "norm", "high_change"):
                controls = [v for k, v in rates.items() if k.startswith(f"{cond}/{prefix}_{family}_")]
                if not controls:
                    continue
                for metric, direction in endpoints:
                    baseline_rate = rates[baseline_name][metric]
                    observed = direction * (item[metric] - baseline_rate)
                    companion = [direction * (v[metric] - baseline_rate) for v in controls]
                    p = rank_p(observed, companion)
                    key = f"{target}/{family}/{metric}"
                    q05, q50, q95 = np.quantile(companion, [0.05, 0.5, 0.95])
                    rank_tests[key] = {"metric": metric, "n": len(controls), "p": p, "target_effect": observed,
                                       "control_min": float(min(companion)), "control_max": float(max(companion)),
                                       "control_q05": float(q05), "control_q50": float(q50), "control_q95": float(q95),
                                       "target_above_q95": bool(observed > q95)}
                    if item.get("live_swap_rms", 0) and all("live_swap_rms" in v for v in controls):
                        ratios = [v["live_swap_rms"] / item["live_swap_rms"] for v in controls]
                        rank_tests[key]["live_control_rms_ratio_quantiles"] = np.quantile(
                            ratios, [0, 0.05, 0.5, 0.95, 1]).tolist()
                    corrected[key] = p
        if corrected:
            for key, p in holm(corrected).items():
                rank_tests[key]["holm_p"] = p
        shared = {}
        if stage == "E5":
            intersection_tests = {}
            for c, mode in (("T", "image"), ("X", "text")):
                sources = [packed[c, arm] for arm in ("M", f"{mode}_top32", "intersection")]
                qids = [q for q, row in sources[0].items() if not no_duplicate or not row[2]]
                cluster = [sources[0][q][1] for q in qids]
                shared[c] = {}
                for metric in ("mirage", "rule_mirage"):
                    idx = METRICS.index(metric)
                    base, native, intersection = (np.array([x[q][0][idx] for q in qids], dtype=float) for x in sources)
                    top_reduction = float((base - native).mean())
                    intersection_reduction = float((base - intersection).mean())
                    shared[c][metric] = {"top32_reduction": top_reduction, "intersection_reduction": intersection_reduction,
                                         "retained_fraction": intersection_reduction / top_reduction if top_reduction else None,
                                         "paired_effect_above_half": estimate(base - intersection - (base - native) / 2, cluster)}
                    key = f"{c}/intersection/uniform/{metric}"
                    if key in rank_tests:
                        intersection_tests[key] = rank_tests[key]["p"]
            for metric in ("mirage", "rule_mirage"):
                correction = holm({k: p for k, p in intersection_tests.items() if k.endswith("/" + metric)})
                for key, p in correction.items():
                    c = key.split("/", 1)[0]
                    shared[c][metric]["intersection_holm_p"] = p
        if stage == "E4":
            clear, masked = packed["O", "full_top32"], packed["O", "masked_top32"]
            qids = [q for q, row in clear.items() if not no_duplicate or not row[2]]
            cluster = [clear[q][1] for q in qids]
            comparisons["O/clear_donor_vs_masked"] = {
                metric: estimate([int(clear[q][0][METRICS.index(metric)]) - int(masked[q][0][METRICS.index(metric)])
                                  for q in qids], cluster)
                for metric in ("gold", "rule_gold", "abstain", "coverage")
            }
        return {"rates": rates, "paired_cluster_comparisons": comparisons, "control_rank_tests": rank_tests,
                "shared_contribution": shared}

    summary = {"stage": stage, "model": cfg["model"], "revision": cfg["revision"], "judge": cfg["judge"],
               "scored_sha256": digest(path), "all": report(False), "without_repeated_stems": report(True),
               **(extra or {})}
    atomic(path.parent / "SUMMARY.json", summary)
    return summary
