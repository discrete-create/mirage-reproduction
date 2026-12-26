"""Blindly re-review 500 OneVision answers with two isolated GPT-6.2 Sol passes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from onevision_protocol import ROOT, SOURCE, atomic, complete, digest, read, registry, results

sys.path.insert(0, str(SOURCE / "E6"))
import run_sol_response_review as reviewer
from audit import GOLD_LABELS, LABELS, agreement
from score_sol_review import checked_pair, read_sheet


def verify_gold():
    gold = SOURCE / "E6"
    audited = gold / "sol_blind_review"
    receipt = audited / "GOLD_SUMMARY.json"
    spec = read(receipt)
    assert spec["review_model"] == reviewer.MODEL and spec["statistics"]["all"]["n"] == 200
    originals = [gold / "gold_packet" / f"gold_annotator_{side}.csv" for side in "AB"]
    outputs = [audited / f"gold_{side}.csv" for side in "AB"]
    for path in originals + outputs:
        assert digest(path) == spec["file_sha256"][path.name], path
    checked_pair(originals, outputs, GOLD_LABELS, 200)
    return {"covers": "same GQA images, questions and official reference answers",
            "source_receipt": str(receipt), "source_receipt_sha256": digest(receipt),
            "n": 200, "agreement": spec["statistics"]["all"]["agreement"]}


def main():
    if sys.argv[1:] != ["E6"]:
        raise SystemExit("Expected stage E6")
    pack_root = results("E6_packets")
    packet = pack_root / "response_packet"
    if not packet.exists():
        packet = pack_root
    paths = [packet / f"behavior_annotator_{side}.csv" for side in "AB"]
    a, b = map(read_sheet, paths)
    if len(a) != 500 or set(a) != set(b) or any(a[i] != b[i] for i in a):
        raise ValueError("A and B must get identical sealed answers with unique blinded IDs")
    if any(row["label"].strip() for row in a.values()):
        raise ValueError("The review sheets already contain labels")
    gold = verify_gold()
    key = packet / "PRIVATE_KEY.json"
    hidden = read(key)["response"]
    ids = set(a)
    assert {row["audit_id"] for row in hidden} == ids and len(hidden) == len(ids)
    reviewer.OUT = out = results("E6")
    out.mkdir(parents=True, exist_ok=True)

    outputs = [out / f"behavior_{side}.csv" for side in "AB"]
    pending = [(side, rows) for side, rows, path in zip("AB", (a, b), outputs, strict=True) if not path.is_file()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(reviewer.review, side, rows) for side, rows in pending]
        for run in runs:
            run.result()

    a, b = checked_pair(paths, outputs, LABELS, 500)
    a = {i: a[i]["label"] for i in ids}
    b = {i: b[i]["label"] for i in ids}
    torchcast = {r["audit_id"]: r["semantic"] for r in hidden}
    rule = {r["audit_id"]: r["rule"] for r in hidden if r["rule"] is not None}

    scores = {
        "reviewer_a_vs_b": agreement(a, b, ids),
        "reviewer_a_vs_torchcast": agreement(a, torchcast, ids),
        "reviewer_b_vs_torchcast": agreement(b, torchcast, ids),
        "reviewer_a_vs_rule": agreement(a, rule, set(rule)) if rule else None,
        "reviewer_b_vs_rule": agreement(b, rule, set(rule)) if rule else None,
    }
    summary = out / "SUMMARY.json"
    report = out / "REPORT_ZH.md"
    evidence = {str(p): digest(p) for p in (*paths, *outputs, key)}
    atomic(summary, {"review_model": reviewer.MODEL, "response_agreement": scores,
                     "answers_per_pass": 500, "original_image_reference_audit": gold, "files_sha256": evidence})
    labels = {
        "reviewer_a_vs_b": "评审 A 与 B",
        "reviewer_a_vs_torchcast": "评审 A 与 Torchcast",
        "reviewer_b_vs_torchcast": "评审 B 与 Torchcast",
        "reviewer_a_vs_rule": "评审 A 与规则",
        "reviewer_b_vs_rule": "评审 B 与规则",
    }
    table = ["| 比较 | 回答数 | 一致率 | Cohen κ |", "|---|---:|---:|---:|"]
    for name, row in scores.items():
        if row:
            kappa = f"{row['cohen_kappa']:.3f}" if row["cohen_kappa"] is not None else "—"
            table.append(f"| {labels[name]} | {row['n']} | {row['agreement']:.1%} | {kappa} |")
    atomic(report, "\n".join([
        f"# {registry()[1].name} E6 双盲复审", "",
        "两位独立 GPT-6.2 Sol 评审分别判断同一批 500 条该模型的回答。"
        "评审只看到题目、属性类型和完整回答，隐藏实验条件及历史标签。", "",
        *table, "",
        "原图参考答案沿用已复审的同一批 200 道 GQA 题。该审核以原图和官方答案为输入。", "",
    ]))
    complete("E6", answers_per_pass=500, review_model=reviewer.MODEL,
             artifacts_sha256={**evidence, str(summary): digest(summary), str(report): digest(report)})


if __name__ == "__main__":
    main()
