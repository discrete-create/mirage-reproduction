"""Run mainline step 7 on the full Qwen3-VL T/O holdout."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import fcntl
import math

from onevision_protocol import ROOT, atomic, digest, freeze, indexed, lines, read, results

PROBE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_neutral_20261201/results/G1_head_output_linear_readout/layer_bands_80/full_holdout"
VIEWS = ("T", "O")


@lru_cache(maxsize=4)
def checked_gates(path, checksum):
    assert digest(path) == checksum
    return read(path)


def batch_gains(spec, condition, qids):
    if "constant" in spec:
        return [spec["constant"]] * len(qids)
    panel = checked_gates(spec["path"], spec["sha256"])["gains"][condition]
    return [panel[q] for q in qids]


def prepare_gates(cfg, folder):
    import numpy as np

    proof = read(PROBE / "COMPLETE.json")
    for filename, key in (("PLAN.json", "plan_sha256"), ("SUMMARY.json", "summary_sha256"),
                          ("SCORES.npz", "scores_sha256")):
        assert digest(PROBE / filename) == proof[key], filename
    plan = read(PROBE / "PLAN.json")
    assert all(cfg[k] == plan[k] for k in ("model", "revision", "decoder", "requests"))
    assert cfg["prompts"]["M"] == plan["prompt"] and digest(cfg["requests"]) == plan["requests_sha256"]
    ids = set(cfg["holdout_qids"])
    assert len(ids) == 2000 and ids == set(plan["holdout_ids"])
    threshold = read(PROBE / "SUMMARY.json")["metrics"]["middle/QKV"]["threshold"]
    with np.load(PROBE / "SCORES.npz", allow_pickle=False) as archive:
        ordered = archive["question_ids"].tolist()
        assert len(ordered) == len(ids) and set(ordered) == ids
        scores = {v: archive[f"middle_QKV_{v}"].astype(float) for v in VIEWS}
    assert math.isfinite(threshold) and all(x.shape == (len(ids),) and np.isfinite(x).all() for x in scores.values())
    gains = {v: dict(zip(ordered, (1 / (1 + np.exp(-np.clip(x-threshold, -700, 700)))).tolist(), strict=True))
             for v, x in scores.items()}
    path = folder / "GATES.json"
    from e_jobs import consistent
    consistent(path, {"probe": "middle/QKV", "threshold": threshold, "probe_receipt": proof,
                      "gains": gains, "scores": {v: dict(zip(ordered, x.tolist(), strict=True))
                                                 for v, x in scores.items()}})
    return {"path": str(path), "sha256": digest(path)}


def smoke(cfg, req, folder, devices, roster):
    from e_controls import patch_arm
    from e_jobs import batches, generate

    ids = sorted(cfg["holdout_qids"])[:8]
    arms = [{"arm": "M", "prompt": "M"}]
    for v in VIEWS:
        base = {**patch_arm("rank4", roster, v), "rank4": True}
        arms.extend((base, {**base, "arm": "g0", "gate": {"constant": 0.0}},
                     {**base, "arm": "g1", "gate": {"constant": 1.0}}))
    generated = generate(cfg, req, folder, batches(cfg, req, VIEWS, ids), arms, devices)
    rows = {(r["condition"], r["question_id"], r["arm"]): r for r in lines(generated)}
    assert len(rows) == 64
    for v in VIEWS:
        for q in ids:
            for a,b in (("g0","M"), ("g1","rank4")):
                x,y = (rows[v,q,k] for k in (a,b))
                assert x["output_token_ids"] == y["output_token_ids"], (v,q,a,b)
                assert abs((x["swap_l2"] or 0) - (y["swap_l2"] or 0)) < 1e-5
    atomic(folder / "PARITY.json", {"questions_per_view": 8, "exact_gate_0_and_1": True,
                                   "generations_sha256": digest(generated)})


def summarize(scored, req, ids, folder):
    from e_jobs import source_tools
    source_tools()
    from cluster_stats import estimate

    data = {(r["condition"],r["arm"],r["question_id"]): r for r in lines(scored)}
    ids = sorted(ids)
    arms = ("M", "rank4_forward", "rank4_gate")
    assert set(data) == {(v,a,q) for v in VIEWS for a in arms for q in ids}
    images = [req[q]["source_image_id"] for q in ids]
    report = {}
    doc = ["# 第 7 步｜Qwen3-VL 中层读出软门控 Rank‑4", "",
           "每个输入条件覆盖完整 2,000 道留出题。三个条件使用同一套完整回答判别口径。",
           "", "| 条件 | T MIRAGE | O 正确率 | O 原本正确后被改错 |",
           "|---|---:|---:|---:|"]
    for a in arms:
        mirage = [int(data["T",a,q]["semantic_label"] == "MIRAGE") for q in ids]
        gold = [int(data["O",a,q]["semantic_gold"]) for q in ids]
        if a == "M":
            native = (mirage, gold)
        harm = sum(x and not y for x,y in zip(native[1], gold, strict=True))
        report[a] = {"T_mirage_count": sum(mirage), "O_correct_count": sum(gold),
                     "O_lost_native_correct_count": harm, "O_native_correct_count": sum(native[1]),
                     "delta_vs_native": {k: estimate([x-y for x,y in zip(cur, orig, strict=True)], images)
                                         for k,cur,orig in zip(("T_mirage","O_correct"), (mirage,gold), native, strict=True)}}
        doc.append(f"| {a} | {sum(mirage)/len(ids):.2%} | {sum(gold)/len(ids):.2%} | {harm}/{sum(native[1])} |")
    atomic(folder / "SUMMARY.json", report)
    atomic(folder / "REPORT_ZH.md", "\n".join(doc)+"\n")


def main(devices):
    from e_controls import patch_arm
    from e_jobs import batches, consistent, generate
    from e_pipeline import _core as pipeline
    from e_score import score

    cfg = freeze()
    req = indexed(cfg["requests"])
    ids = set(cfg["holdout_qids"])
    folder = results("Rank4Gate")
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gate = prepare_gates(cfg, folder)
        pipeline.receipt("Native")
        pipeline.receipt("E1")
        pipeline.receipt("Rank4Fit")
        roster = pipeline.get_ranks(results("MAttr"))["T"][:32]
        refs = []
        for stage in ("Native", "E1"):
            for r in lines(results(stage) / "generations.jsonl"):
                v,a,q = (r[k] for k in ("condition","arm","question_id"))
                if q not in ids or not ((stage=="Native" and v in VIEWS and a=="M")
                                        or (stage=="E1" and (v,a)==("T","rank4_forward"))):
                    continue
                if stage == "E1":
                    assert r["indices"] == roster and (r["receiver"], r["donor"], r["donor_condition"]) == ("M","R","T")
                refs.append(r)
        keys = {(r["condition"],r["arm"],r["question_id"]) for r in refs}
        assert len(refs) == 6000 and keys == ({(v,"M",q) for v in VIEWS for q in ids}
                                               | {("T","rank4_forward",q) for q in ids})
        reference = folder / "REFERENCES.jsonl"
        consistent(reference, refs, jsonl=True)
        if not (folder/"smoke/PARITY.json").is_file():
            smoke(cfg, req, folder/"smoke", devices, roster)
        arms = [{**patch_arm("rank4_gate", roster, v), "rank4": True, "gate": gate} for v in VIEWS]
        arms.append({**patch_arm("rank4_forward", roster, "O"), "rank4": True})
        raw = generate(cfg, req, folder, batches(cfg, req, VIEWS, ids), arms, devices)
        scored = score(cfg, raw, devices, "gold", references=(reference,))
        summarize(scored, req, ids, folder)
        pipeline.seal("Rank4Gate", raw, scored, reference, folder/"GATES.json", folder/"SUMMARY.json",
                      folder/"REPORT_ZH.md", folder/"smoke/PARITY.json", generated=6000, holdout_questions=2000)


if __name__ == "__main__":
    from full_workers import physical_devices
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True)
    main(tuple(map(str, physical_devices(parser.parse_args().gpus))))
