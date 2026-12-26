"""Compare independently fitted T/R1 and X/R1 per-head rank-four subspaces."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import io
import json
import time
import fcntl

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
from threadpoolctl import threadpool_limits

from e5_cross_donors import head_rosters
from onevision_protocol import CONFIG, atomic, digest, freeze, read, results


def fit(moments, side, n, rank):
    sums, products = moments[side]
    mean = sums/n
    values, vectors = np.linalg.eigh(products/n - mean[:, :, None] * mean[:, None, :])
    values = np.maximum(values, 0)
    basis = np.ascontiguousarray(vectors[:, :, -rank:][:, :, ::-1])
    np.testing.assert_allclose(basis.transpose(0,2,1)@basis,
                               np.broadcast_to(np.eye(rank),(len(basis),rank,rank)),atol=1e-9)
    total = values.sum(axis=1)
    retained = np.divide(values[:, -rank:].sum(axis=1), total, out=np.zeros_like(total), where=total > 0)
    return basis, retained


def calculate(cfg, plan, fit_proof, rosters):
    ids = set(cfg["protocol"]["candidate_qids"])
    assert len(ids) == len(cfg["protocol"]["candidate_qids"]) == 8000
    assert ids.isdisjoint(cfg["holdout_qids"])
    assert plan["prompt"] == cfg["prompts"]["R"]
    heads = plan["head_indices"]
    rank = plan["rank"]
    dim = cfg["geometry"]["head_dim"]
    assert rank == 4 and dim >= rank and heads == rosters["union"]
    tags = {h: name for name in ("intersection", "image_only", "text_only") for h in rosters[name]}
    assert set(tags) == set(heads)
    seen = {"T":set(),"X":set()}
    moments = {side:(np.zeros((len(heads),dim)),np.zeros((len(heads),dim,dim))) for side in seen}
    with threadpool_limits(limits=8,user_api="blas"):
        for job in plan["jobs"]:
            side, qids, path = (job[k] for k in ("condition","qids","output"))
            assert job["basis_heads"] == heads
            assert len(qids) == len(set(qids)) and set(qids).isdisjoint(seen[side])
            assert digest(path)==fit_proof["capture_sha256"][path]
            with safe_open(path,framework="pt",device="cpu") as shard:
                assert json.loads(shard.metadata()["question_ids"]) == qids
                x = shard.get_tensor("heads").double().numpy().transpose(1,0,2).copy()
            assert x.shape==(len(heads),len(qids),dim) and np.isfinite(x).all()
            sums, products = moments[side]
            sums += x.sum(axis=1)
            products += x.transpose(0,2,1)@x
            seen[side].update(qids)
        assert seen["T"]==seen["X"]==ids
        t, t_var = fit(moments,"T",len(ids),rank)
        x, x_var = fit(moments,"X",len(ids),rank)
    corr = t.transpose(0,2,1) @ x
    cosines = np.linalg.svd(corr,compute_uv=False)
    angles = np.degrees(np.arccos(cosines.clip(0,1)))
    overlaps = (cosines**2).mean(axis=1)
    np.testing.assert_allclose(overlaps, (corr**2).sum(axis=(1,2))/rank)
    rows = []
    for i,h in enumerate(heads):
        slot, head = divmod(h, cfg["geometry"]["heads"])
        layer = cfg["geometry"].get("full_attention_layers", range(cfg["geometry"]["layers"]))[slot]
        rows.append({"head_index":h, "layer_zero_based":layer,"head_zero_based":head,"group":tags[h],
                     "overlap":float(overlaps[i]),"T_rank4_variance":float(t_var[i]),
                     "X_rank4_variance":float(x_var[i]),
                     **{f"angle{i+1}_degrees":float(angle) for i,angle in enumerate(angles[i])}})
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)

    def summarize(group):
        if not group:
            return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                    "above_random_expectation": 0, "median_principal_angles_degrees": None}
        values = np.array([r["overlap"] for r in group])
        angle = np.array([[r[f"angle{i + 1}_degrees"] for i in range(rank)] for r in group])
        return {"n": len(group), "mean": float(values.mean()), "median": float(np.median(values)),
                "min": float(values.min()), "max": float(values.max()),
                "above_random_expectation": int((values > rank / dim).sum()),
                "median_principal_angles_degrees": np.median(angle, axis=0).tolist()}

    axes = {"head_indices": np.array(heads), "T_axes": t.astype("float32"), "X_axes": x.astype("float32")}
    metrics = {name: summarize(groups[name]) for name in ("intersection", "image_only", "text_only")}
    summary = {"questions_per_modality": len(ids), "rank": rank, "head_dim": dim,
               "random_expected_overlap": rank / dim, "groups": metrics,
               "top_shared": sorted(groups["intersection"], key=lambda row: -row["overlap"])[:5]}
    return axes, rows, summary


def validate_archive(paths, axes, rows, summary):
    basis_path, summary_path, csv_path, _ = paths
    existing_basis = load_file(basis_path)
    for key, value in axes.items():
        np.testing.assert_allclose(existing_basis[key], value, atol=2e-6)
    existing_summary = read(summary_path)
    assert all(digest(path) == value for path, value in existing_summary["inputs_sha256"].items())
    with csv_path.open(newline="") as stream:
        for left, right in zip(csv.DictReader(stream), rows, strict=True):
            assert set(left) == set(right)
            for key, value in right.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(float(left[key]), value, atol=1e-9)
                else:
                    assert left[key] == str(value)
    for key in ("questions_per_modality", "rank", "head_dim", "random_expected_overlap"):
        assert existing_summary[key] == summary[key]
    for name, values in summary["groups"].items():
        for key, value in values.items():
            np.testing.assert_allclose(existing_summary["groups"][name][key], value, atol=1e-9)


def write_results(cfg, paths, axes, rows, summary):
    basis_path, summary_path, csv_path, report_path = paths
    temp = basis_path.with_suffix(".tmp")
    save_file(axes, temp)
    temp.replace(basis_path)
    atomic(summary_path, summary)
    buf = io.StringIO()
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(csv_path, buf.getvalue())
    model = Path(cfg["model"]).name
    rank, dim = summary["rank"], summary["head_dim"]
    doc = [f"# {model}｜有图与无图 R1 的逐头 Rank‑4 几何对齐", "",
           "T/R1 与 X/R1 使用同一批 8,000 道训练题。分别提取末位有效 prefill、W_O 前的头输出，"
           f"逐头中心化并拟合前四个主方向。{dim} 维空间内随机各向同性子空间的期望重合度为 {rank / dim:.3%}。",
           "", "| 头名单 | 头数 | 平均重合 | 中位重合 | 最低–最高 | 超过随机期望 | 主夹角中位数 |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for name, label in (("intersection", "共享"), ("image_only", "有图独有"), ("text_only", "无图独有")):
        row = summary["groups"][name]
        if not row["n"]:
            doc.append(f"| {label} | 0 | — | — | — | — | — |")
            continue
        angles = " / ".join(f"{value:.1f}°" for value in row["median_principal_angles_degrees"])
        doc.append(f"| {label} | {row['n']} | {row['mean']:.2%} | {row['median']:.2%} | "
                   f"{row['min']:.2%}–{row['max']:.2%} | {row['above_random_expectation']} | {angles} |")
    doc.extend(("", "重合度为四个主夹角的余弦平方均值。逐头角度与解释方差见 [HEAD_ALIGNMENT.csv](HEAD_ALIGNMENT.csv)。"))
    atomic(report_path, "\n".join(doc) + "\n")


def run():
    from e_pipeline import _core as pipeline

    stage = "Rank4ModalityAlignment"
    folder = results(stage)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / "COMPLETE.json").is_file():
            return pipeline.receipt(stage)
        start = time.monotonic()
        archived = (folder / "run.py").is_file()
        cfg = read(CONFIG) if archived else freeze()
        rosters = head_rosters(cfg, pipeline)
        pipeline.receipt("Rank4Fit")
        fit_folder = results("Rank4Fit")
        plan_path, fit_path = (fit_folder / name for name in ("PLAN.json", "FIT.json"))
        axes, rows, summary = calculate(cfg, read(plan_path), read(fit_path), rosters)
        paths = tuple(folder / name for name in ("BASES.safetensors", "SUMMARY.json", "HEAD_ALIGNMENT.csv", "REPORT_ZH.md"))
        if archived:
            validate_archive(paths, axes, rows, summary)
        else:
            inputs = (plan_path, fit_path, results("MAttr") / "COMPLETE.json", Path(__file__).resolve())
            summary["inputs_sha256"] = {str(path): digest(path) for path in inputs}
            summary["seconds"] = time.monotonic() - start
            write_results(cfg, paths, axes, rows, summary)
        return pipeline.seal(stage, *paths, archived=archived,
                             questions_per_modality=summary["questions_per_modality"], rank=summary["rank"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", help="Uniform queue argument. This stage runs on the CPU.")
    parser.parse_args()
    run()
