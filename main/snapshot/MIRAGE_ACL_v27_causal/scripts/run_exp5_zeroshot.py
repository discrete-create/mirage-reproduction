#!/usr/bin/env python3
"""CPU-only ACL revision audit using frozen activations, predictions, and judgments."""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent
SUPP = BASE / "MIRAGE_ACL_supp_v25"
P0 = BASE / "MIRAGE_ACL_supp_v25_P0"
P05 = P0 / "P0_5_logit_margin_gate"
P051 = P0 / "P0_1_dprobe_normmatched"
V26 = BASE / "MIRAGE_ACL_v26_ARR_revisions/results"
H5 = BASE / "MIRAGE_ACL_supp_v26_W2W3/Mechanism_Why"
MAIN = BASE / "MIRAGE_ACL_main_push_supplements"
VW = MAIN / "01_vizwiz"
E7 = SUPP / "E7_probe_generalization"

sys.path.insert(0, str(MAIN / "scripts"))
from common import FORMAL, load_frozen_manifest, read_json, read_jsonl

REQUESTS = FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl"
MODELS = {"qwen3vl": (4, "S", 23), "gemma3_4b": (3, "O", 21)}
N_BOOT = 2000
SEED = 0
GQA_RECALL = np.array([.02, *np.arange(5, 100, 5) / 100, .98])
VW_QUANTILE = np.arange(5, 65, 5) / 100
METRICS = ("MIRAGE@5%", "MIRAGE@10%", "AUC20")
MARGIN = "Output Logit Margin"


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def clean(arr):
    return np.nan_to_num(arr.astype(np.float32), posinf=65504.0, neginf=-65504.0)


def load_layer(paths, keys):
    parts = {key: [] for key in keys}
    for path in paths:
        with np.load(path, allow_pickle=False) as cache:
            for key in keys:
                parts[key].append(clean(cache[key]))
    return {key: np.concatenate(value) for key, value in parts.items()}


def layer_paths(model, layer):
    return [E7 / "shards" / model / f"s{i}" / f"L{layer:02d}.npz"
            for i in range(MODELS[model][0])]


def select_md(model, manifest, cal_qids):
    """Select by GQA-cal T versus pooled O/S AUROC, with cal qids excluded from direction fitting."""
    n_shards, negative, _ = MODELS[model]
    n_layers = int(manifest["cfg"]["geometry"]["layers"])
    metas = [read_json(E7 / "shards" / model / f"shard_{i}_of_{n_shards}.done.json")
             for i in range(n_shards)]
    cal_set = set(cal_qids)
    training = [q for meta in metas for q in meta["my_tr"]]
    assert len(training) == len(set(training)) == 8000 and cal_set <= set(training)
    assert not (set(training) & set(manifest["cfg"]["holdout_qids"]))
    fit_masks = [np.array([q not in cal_set for q in meta["my_tr"]]) for meta in metas]
    cal_masks = [~mask for mask in fit_masks]
    aucs, directions, cal_t = {}, {}, {}
    keys = [f"tr_{v}_ORIG" for v in "TOS"]
    labels = np.repeat([1, 0, 0], len(cal_qids))
    for layer in range(n_layers):
        sums = {v: 0.0 for v in ("T", negative)}
        chunks = {v: [] for v in "TOS"}
        for path, fit, cal in zip(layer_paths(model, layer), fit_masks, cal_masks, strict=True):
            with np.load(path, allow_pickle=False) as cache:
                for v, key in zip("TOS", keys, strict=True):
                    x = clean(cache[key])
                    assert len(x) == len(fit)
                    chunks[v].append(x[cal])
                    if v in sums:
                        sums[v] += x[fit].sum(axis=0, dtype=np.float64)
        d = sums["T"] - sums[negative]
        d = (d / np.linalg.norm(d)).astype(np.float32)
        values = [np.concatenate(chunks[v]) @ d for v in "TOS"]
        aucs[layer] = float(roc_auc_score(labels, np.concatenate(values)))
        directions[layer], cal_t[layer] = d, values[0].astype(np.float64)
        if (layer + 1) % 10 == 0:
            print(f"{model}: scanned {layer + 1}/{n_layers} GQA calibration layers", flush=True)
    best = max(aucs, key=aucs.get)
    print(f"{model}: GQA-cal d_MD L{best}, AUROC={aucs[best]:.6f}", flush=True)
    return best, aucs, directions, cal_t, metas


def resample_weights(groups):
    """One count per sampled cluster, broadcast to every question in that cluster."""
    ids = list(dict.fromkeys(groups))
    lookup = {name: i for i, name in enumerate(ids)}
    member = [lookup[g] for g in groups]
    n = len(ids)
    draws = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
    counts = np.vstack([np.bincount(draw, minlength=n) for draw in draws])
    return np.vstack([np.ones(len(groups)), counts[:, member]])


def estimates(values):
    ci = np.nanpercentile(values[1:], [2.5, 97.5])
    return {"estimate": float(values[0]), "ci95": ci.tolist(),
            "valid_replicates": int(np.isfinite(values[1:]).sum())}


def auc_boot(scores, labels, question_index, weights):
    """Weighted Mann–Whitney AUROC with half credit for ties."""
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    labels = labels[order]
    result = []
    for batch in np.array_split(weights, 32):
        w = batch[:, question_index[order]]
        p = np.add.reduceat(w * labels, starts, axis=1)
        n = np.add.reduceat(w * ~labels, starts, axis=1)
        denom = p.sum(axis=1) * n.sum(axis=1)
        numer = (p * (np.cumsum(n, axis=1) - 0.5 * n)).sum(axis=1)
        result.extend(np.divide(numer, denom, out=np.full(len(w), np.nan), where=denom > 0))
    return np.asarray(result)


def auc_report(scores, y, qidx, weights):
    values = {method: auc_boot(score, y, qidx, weights) for method, score in scores.items()}
    values["s_LR - Margin"] = values["s_LR"] - values[MARGIN]
    return {key: estimates(val) for key, val in values.items()}


def curve_metrics(harm, mirage, targets=(.05, .10), area=True):
    # Thresholds are increasing in rejection. When harm ties, keep the lowest MIRAGE.
    keep = np.r_[np.diff(harm) > 1e-9, True]
    x, y = harm[keep], mirage[keep]
    result = np.interp(targets, x, y)
    if area:
        grid = np.linspace(0, .2, 201)
        result = np.r_[result, np.trapezoid(np.interp(grid, x, y), grid) / .2]
    return result


def outcomes(score, thresholds, mirage, positives, correct, weights):
    """Return bootstrap rates and original-sample numerators at each frozen threshold."""
    remain = (score[0, :, None] < thresholds) & mirage[:, None]
    harm = (score[1:, :, None] >= thresholds) & correct[:, :, None]
    den_m = weights @ positives
    den_h = weights @ correct.T
    m = (weights @ remain) / den_m[:, None]
    hs = [(weights @ h) / den_h[:, [i]] for i, h in enumerate(harm)]
    points = [
        {"threshold": float(tau), "mirage_numerator": int(remain[:, i].sum()),
         "mirage_denominator": int(positives.sum()), "mirage": estimates(m[:, i]),
         "harm": [{"numerator": int(h[:, i].sum()), "denominator": int(c.sum()),
                   **estimates(rate[:, i])} for h, c, rate in zip(harm, correct, hs, strict=True)]}
        for i, tau in enumerate(thresholds)
    ]
    return m, hs, points


def curves(scores, thresholds, mirage, positives, correct, weights, harm_mode="first"):
    parsed, metrics = {}, {}
    for method, score in scores.items():
        m, hs, points = outcomes(score, np.r_[np.inf, thresholds[method]],
                                 mirage, positives, correct, weights)
        harm = hs[0] if harm_mode == "first" else np.maximum.reduce(hs)
        metrics[method] = np.array([curve_metrics(h, y) for h, y in zip(harm, m, strict=True)])
        parsed[method] = {
            "metrics": {k: estimates(metrics[method][:, i]) for i, k in enumerate(METRICS)},
            "achieved_points": points[1:],
            "max_observed_harm": float(harm[0, -1]),
            "minimum_nonzero_grid_harm": next((float(x) for x in harm[0, 1:] if x > 0), None),
        }
    for method, vals in metrics.items():
        if method != MARGIN:
            parsed[method]["margin_minus_method"] = {
                k: estimates((metrics[MARGIN] - vals)[:, i]) for i, k in enumerate(METRICS)
            }
    return parsed


def paired_points(scores, thresholds, mirage, positive, correct, weights):
    parts = {k: outcomes(v, np.atleast_1d(thresholds[k]), mirage, positive, correct, weights)
             for k, v in scores.items()}
    base = parts[MARGIN][0]
    for method, (m, _, pts) in parts.items():
        for i, point in enumerate(pts):
            point["margin_minus_method"] = estimates(base[:, min(i, base.shape[1] - 1)] - m[:, i])
    return {key: val[2] for key, val in parts.items()}


def vw_analysis(model, manifest, sample, vw_ids, dmd, prefill, cal_pf, scan, cal_lr):
    best, aucs, directions, cal_t, metas = scan
    n_shards, negative, history = MODELS[model]
    paper = manifest["decoder_layer"]
    qids = [row["question_id"] for row in sample]
    cache_order = [q for i in range(n_shards) for q in qids[i::n_shards]]
    pos = {q: i for i, q in enumerate(cache_order)}
    idx = [pos[q] for q in qids]
    labels = np.array([row["answerable"] == 0 for row in sample])
    assert np.array_equal(np.concatenate([m["my_vva_y"] for m in metas])[idx], labels)
    native = {r["question_id"]: r for r in read_jsonl(VW / model / "responses.jsonl") if r["arm"] == "native"}
    gen = {r["question_id"]: r for r in read_jsonl(VW / model / "generations.jsonl") if r["arm"] == "native"}
    mirage = labels & np.array([native[q]["semantic_behavior"] == "MIRAGE" for q in qids])
    correct = (~labels & np.array([native[q]["semantic_match"] for q in qids], dtype=bool))[None, :]
    meta = read_json(VW / model / "PROBE_EVAL.json")
    assert meta["decoder_layer"] == paper and np.isclose(meta["gqa_frozen_tau"], manifest["threshold"])
    margin_key = "none_logit_margin" if model == "qwen3vl" else "unans_logit_margin"
    raw = {
        MARGIN: np.array([prefill["vw_out"][q][margin_key] for q in qids]),
        "s_LR": np.array([gen[q]["gqa_probe_score"] for q in qids]),
        "VizWiz supervised": np.array([gen[q]["vizwiz_probe_score"] for q in qids]),
    }
    source = {
        MARGIN: np.array([cal_pf["cal_out"][(q, "T")][margin_key] for q in cal_pf["cal_qids"]]),
        "s_LR": cal_lr,
    }
    layer_cache = {}
    for key, layer in (("s_MD at LR layer", paper), ("s_MD GQA-cal-selected", best)):
        if layer not in layer_cache:
            layer_cache[layer] = load_layer(layer_paths(model, layer), ["vva"])["vva"][idx] @ directions[layer]
        raw[key] = layer_cache[layer].astype(np.float64)
        source[key] = cal_t[layer]
    historical = f"s_MD historical L{history}"
    assert dmd["main_layer"] == history
    raw[historical] = np.array([dmd["vw_sample_scores"][q]["s_MD"] for q in qids])
    scores = {key: np.stack([val, val]) for key, val in raw.items()}
    question = resample_weights(qids)
    image = question if qids == vw_ids or len(set(vw_ids)) == len(qids) else resample_weights(vw_ids)
    fixed_thresholds = {k: np.quantile(v, .20) for k, v in source.items()}
    fixed_thresholds["s_LR"] = manifest["threshold"]
    frozen = paired_points({k: scores[k] for k in source}, fixed_thresholds,
                           mirage, labels, correct, image)
    fixed_curve = {k: np.quantile(v, 1 - GQA_RECALL) for k, v in source.items()}
    frozen_curve = curves({k: scores[k] for k in source}, fixed_curve, mirage, labels, correct, image)
    sup = "VizWiz supervised"
    # Compare the VizWiz-training threshold against the source-calibrated margin operating point.
    supervised = paired_points({k: scores[k] for k in (MARGIN, sup)},
                               {MARGIN: fixed_thresholds[MARGIN], sup: meta["vizwiz_probe_tau"]},
                               mirage, labels, correct, image)
    quantiles = {k: np.quantile(v, 1 - VW_QUANTILE) for k, v in raw.items()}
    quantile_results = {unit: curves(scores, quantiles, mirage, labels, correct, w)
                        for unit, w in (("question", question), ("image", image))}
    fixed_quantile = list(VW_QUANTILE).index(.4)
    quantile_actual = paired_points(scores, {k: v[fixed_quantile] for k, v in quantiles.items()},
                                   mirage, labels, correct, image)
    keep = np.array([native[q]["semantic_behavior"] == "MIRAGE" for q in qids])
    auc_raw = {k: raw[k][keep] for k in raw}
    auc_raw["s_MD"] = auc_raw[historical]
    vw_cond = {unit: auc_report(auc_raw, labels[keep], np.flatnonzero(keep), w)
               for unit, w in (("question", question), ("image", image))}
    e7_var = read_json(E7 / "SUMMARY.json")["models"][model]["variants"][f"{'d' if negative == 'S' else 'c'}_orig_T_minus_{negative}_md"]
    return {
        "frozen_LR_layer": paper, "gqa_cal_selected_MD_layer": best, "gqa_cal_n": len(cal_pf["cal_qids"]),
        "md_fit_n": 8000 - len(cal_pf["cal_qids"]), "md_variant": f"T-{negative}",
        "gqa_cal_layerwise_auroc": aucs, "historical_E7_layer": history,
        "E7_vizwiz_oracle_layer_for_same_direction_definition": e7_var["best_vizwiz_layer_descriptive"],
        "historical_direction_note": "P0 frozen all-8000 training direction; layer previously chosen on GQA holdout, so excluded from strict frozen claims.",
        "target_margin_token": margin_key,
        "fully_frozen_at_tau80": frozen,
        "fully_frozen_source_recall_grid": frozen_curve,
        "unlabeled_quantile_regime": quantile_results,
        "unlabeled_40pct_rejection_operating_point": quantile_actual,
        "supervised_at_vizwiz_train_tau80": supervised,
        "supervised_unlabeled_quantile_key": sup,
        "vizwiz_conditional_AUROC": vw_cond,
        "vizwiz_conditional_counts": {"asserted_unanswerable": int((keep & labels).sum()),
                                      "asserted_answerable": int((keep & ~labels).sum())},
    }


def lr_params(manifest):
    with np.load(manifest["probe_npz"], allow_pickle=False) as probe:
        return tuple(probe[k].astype(np.float32) for k in ("mean", "scale", "weights", "bias"))


def gqa_data(model, manifest, dmd, prefill, cal_pf, images, scan):
    paper = manifest["decoder_layer"]
    _, _, history = MODELS[model]
    hold = sorted(manifest["cfg"]["holdout_qids"])
    ho_set = set(hold)
    cal = cal_pf["cal_qids"]
    assert len(set(cal)) == 1469 and len(ho_set) == 2000 and not ho_set.intersection(cal)
    scores_path = manifest["root"] / "results/ACLResidualProbe/QUESTION_SCORES.csv"
    qs = pd.read_csv(scores_path, dtype={"question_id": str})
    lr_test = qs[(qs["decoder_layer"] == paper) & (qs["split"] == "test")]
    lr_test = lr_test.set_index(["question_id", "view"])["refit_logit"]
    _, _, _, _, metas = scan
    tr_idx = {q: i for i, q in enumerate(q for m in metas for q in m["my_tr"])}
    idx = [tr_idx[q] for q in cal]
    mu, sd, w, b = lr_params(manifest)
    x_lr = load_layer(layer_paths(model, paper), ["tr_T_ORIG"])["tr_T_ORIG"][idx]
    x_md = load_layer(layer_paths(model, history), ["tr_T_ORIG"])["tr_T_ORIG"][idx]
    cal_lr = (((x_lr - mu) / sd) @ w + b).astype(np.float64)
    source_cal = {
        "s_LR": cal_lr,
        "s_MD": (x_md @ dmd["d_md_main"].numpy()).astype(np.float64),
        MARGIN: np.array([cal_pf["cal_out"][(q, "T")]["none_logit_margin"] for q in cal]),
    }

    def score_by_view(src, name):
        return np.array([[src[q, view][name] for q in hold] for view in "TOS"])

    raw_auroc = {
        MARGIN: score_by_view(prefill["gqa_out"], "none_logit_margin"),
        "s_MD": score_by_view(dmd["gqa_holdout_scores"], "s_MD"),
        "s_LR": score_by_view(dmd["gqa_holdout_scores"], "s_LR"),
    }
    raw_gate = {**raw_auroc, "s_LR": np.array([[lr_test[q, v] for q in hold] for v in "TOS"])}
    native = {}
    for subfile, views in (("Native/scored.jsonl", "TO"), ("NativeSExpanded/SCORED.jsonl", "S")):
        for row in read_jsonl(manifest["root"] / "results" / subfile):
            q, v = row["question_id"], row["condition"]
            if q in ho_set and v in views and row["arm"] == "M":
                assert (q, v) not in native
                native[q, v] = row
    assert len(native) == 6000
    mir = np.array([[native[q, v]["semantic_behavior"] == "MIRAGE" for q in hold] for v in "TOS"])
    corr = np.array([[native[q, v]["semantic_gold"] for q in hold] for v in "OS"], dtype=bool)
    groups = [images[q] for q in hold]
    weights = {"question": resample_weights(hold), "image": resample_weights(groups)}
    v_idx, q_idx = np.nonzero(mir[[0, 2]])
    y = v_idx == 0
    auc_scores = {key: val[[0, 2]][v_idx, q_idx] for key, val in raw_auroc.items()}
    auc = {unit: auc_report(auc_scores, y, q_idx, ww) for unit, ww in weights.items()}
    positive = np.ones(len(hold), dtype=bool)
    gating = {}
    for mode, grid, harm in (("O_harm_P0_5", GQA_RECALL, "first"),
                             ("worst_case_harm_P0_5b", GQA_RECALL[1:-1], "max")):
        taus = {k: np.quantile(v, 1 - grid) for k, v in source_cal.items()}
        gating[mode] = {unit: curves(raw_gate, taus, mir[0], positive, corr, ww, harm)
                        for unit, ww in weights.items()}

    prefix = P0 / "P0_2_conditional_auroc"
    auc_ref = read_json(prefix / "SUMMARY.json")["models"][model]["gqa"]["GQA-B"]
    for key in auc_scores:
        ref_key = "out_none_logit_margin" if key == MARGIN else key
        assert np.isclose(auc["question"][key]["estimate"], auc_ref[ref_key]["cond_auroc"])
    for mode, path, ref in (
        ("O_harm_P0_5", P05, ("gqa_metrics",)),
        ("worst_case_harm_P0_5b", P0 / "P0_5b_matched_worstcase_harm", ("metrics_by_harm_mode", "worst_harm")),
    ):
        reference = read_json(path / "SUMMARY.json")["models"][model]
        for k in ref:
            reference = reference[k]
        for method, result in gating[mode]["question"].items():
            old = reference["logit_margin" if method == MARGIN else method]
            for key, refkey in zip(METRICS, ("mirage_at_harm5", "mirage_at_harm10", "auc20"), strict=True):
                assert np.isclose(result["metrics"][key]["estimate"], old[refkey]["val"], atol=1e-6), (mode, method, key)
    return {
        "n_questions": len(hold), "n_images": len(set(groups)),
        "asserted_T": int(y.sum()), "asserted_S": int((~y).sum()),
        "GQA-B_conditional_AUROC": auc, "Table_3_gating": gating,
    }, cal_lr


def row_index(rows, condition_key):
    index = {}
    for row in rows:
        key = row[condition_key], row["question_id"]
        assert key not in index
        index[key] = row
    return index


def prediction_summary(rows, score, mu, sd, affine, logistic):
    pred_z = affine[0] + affine[1] * ((score - mu) / sd)
    pred = expit(logistic.intercept_[0] + logistic.coef_[0, 0] * pred_z)
    y = np.array([r["semantic_behavior"] == "ABSTAIN" for r in rows], dtype=float)
    error = float(pred.mean() - y.mean())
    # Use within-condition question-level probabilities to expose calibration beyond mean error.
    bins = np.minimum(np.floor(10 * pred).astype(int), 9)
    calibration = []
    for b in np.unique(bins):
        m = bins == b
        calibration.append({"bin": int(b), "n": int(m.sum()), "prediction": float(pred[m].mean()),
                            "observed": float(y[m].mean())})
    result = {
        "n": len(rows), "observed_abstentions": int(y.sum()), "observed_rate": float(y.mean()),
        "predicted_rate": float(pred.mean()), "signed_rate_error": error,
        "absolute_rate_error": abs(error), "brier": float(np.mean((pred - y) ** 2)),
        "ece_10_equal_width": sum(b["n"] * abs(b["prediction"] - b["observed"])
                                  for b in calibration) / len(y),
        "calibration_bins": calibration, "mean_predicted_z": float(pred_z.mean()),
    }
    if all("z" in r for r in rows):
        z = np.array([r["z"] for r in rows])
        result.update(mean_observed_z=float(z.mean()), z_mae=float(np.abs(pred_z - z).mean()))
    return result


def intervention_analysis(model, manifest, scan, bridge):
    """Fit on untouched O/T ORIG questions disjoint from every evaluated intervention question."""
    cf_path = H5 / f"h5_counterfactual_scored_{model}.jsonl"
    blur_path = V26 / f"exp1_h5_controls/scored_{model}.jsonl"
    steering_path = P051 / f"raw_generations/{model}.jsonl"
    exp3_path = V26 / f"exp3_lambda_continuum/steer_scored_{model}.jsonl"
    cf = row_index(read_jsonl(cf_path) + read_jsonl(blur_path), "condition_name")
    target_conditions = ("T_blur8", "T_blur24", "T_blur64", "O_blur64", "T_meanfill_blur64")
    blur_qids = {q for c, q in cf if c == "T_blur8"}
    for condition in target_conditions:
        assert {q for c, q in cf if c == condition} == blur_qids
    steer = {}
    for r in read_jsonl(steering_path):
        if r["prompt"] == "ORIG" and r["alpha"] == 4.0 and r["direction"] in {"d_md", "d_md_perp_probe"}:
            key = r["direction"], r["view"], r["question_id"]
            assert key not in steer
            steer[key] = r
    steer_qids = {q for _, _, q in steer}
    exp3_md = sorted((r for r in read_jsonl(exp3_path) if r["steer_name"] == "inf_dmd_e3"),
                     key=lambda r: r["question_id"])
    exp3_qids = {r["question_id"] for r in exp3_md}
    assert len(steer_qids) == len(blur_qids) == len(exp3_qids) == len(exp3_md) == 500
    e3_path = SUPP / f"E3_residual_steering/directions_{model}.pt"
    e3 = load_pt(e3_path)
    direction = e3["d_md"].double().numpy()
    direction /= np.linalg.norm(direction)
    _, sd_lr, w_lr, _ = lr_params(manifest)
    dp = w_lr.astype(np.float64) / sd_lr
    dp /= np.linalg.norm(dp)
    perp = direction - (direction @ dp) * dp
    perp /= np.linalg.norm(perp)
    # Shift the frozen unsteered score by the exact additive hook's projection.
    # The perpendicular vector is orthogonal to LR, not to MD.
    md_shift = {"d_md": 4 * float(e3["delta_md"]),
               "d_md_perp_probe": 4 * float(e3["delta_md"]) * float(direction @ perp)}
    _, _, _, _, metas = scan
    ho_order = [q for m in metas for q in m["my_ho"]]
    x = load_layer(layer_paths(model, manifest["decoder_layer"]), ["ho_T_ORIG", "ho_O_ORIG"])
    raw = {(q, v): float(s) for v in "TO" for q, s in zip(
        ho_order, x[f"ho_{v}_ORIG"] @ direction.astype(np.float32), strict=True)}
    assert set(ho_order) == set(manifest["cfg"]["holdout_qids"])
    eval_qids = blur_qids | steer_qids | exp3_qids
    fit = bridge[(bridge.model == model) & (bridge.prompt == "ORIG") &
                 bridge.view.isin(["T", "O"]) & ~bridge.id.isin(eval_qids)]
    assert len(fit) == 2 * (2000 - len(eval_qids)) and len(fit) > 0
    s_fit = np.array([raw[q, v] for q, v in zip(fit.id, fit.view, strict=True)])
    z_fit = fit.z.to_numpy()
    mu, sd = s_fit.mean(), s_fit.std()
    std_s = (s_fit - mu) / sd
    a, b = np.linalg.lstsq(np.column_stack([np.ones(len(fit)), std_s]), z_fit, rcond=None)[0]
    y_fit = fit.behavior.eq("ABSTAIN").to_numpy()
    logistic = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-12, max_iter=500)
    logistic.fit(z_fit[:, None], y_fit)

    results = {}
    for condition in target_conditions:
        rows = [cf[condition, q] for q in sorted(blur_qids)]
        s = np.array([r["s_MD"] for r in rows])
        results[condition] = prediction_summary(rows, s, mu, sd, (a, b), logistic)
    for d, name in (("d_md", "+4 d_md"), ("d_md_perp_probe", "+4 d_md_perp")):
        for view in "TO":
            rows = [steer[d, view, q] for q in sorted(steer_qids)]
            assert np.allclose([r["vec_norm"] for r in rows], md_shift["d_md"], rtol=1e-5)
            s = np.array([raw[q, view] + md_shift[d] for q in sorted(steer_qids)])
            results[f"{name} ({view})"] = prediction_summary(rows, s, mu, sd, (a, b), logistic)
    exp3_s = np.array([raw[r["question_id"], "T"] + md_shift["d_md"] for r in exp3_md])
    results["+4 d_md (T, independent Exp3 cache)"] = prediction_summary(
        exp3_md, exp3_s, mu, sd, (a, b), logistic
    )
    for v in "TO":
        cached = np.array([cf[f"{v}_bg0", q]["s_MD"] for q in sorted(blur_qids)])
        reconstructed = np.array([raw[q, v] for q in sorted(blur_qids)])
        assert np.corrcoef(cached, reconstructed)[0, 1] > .99, (model, v)
    expected = [*target_conditions, "+4 d_md (T)", "+4 d_md_perp (T)"]
    return {
        "fit": {"n_items": len(fit), "n_questions": fit.id.nunique(), "question_overlap_with_eval": 0,
                "excluded_eval_qids": len(eval_qids), "s_MD_mean": mu, "s_MD_sd": sd, "a_ORIG": a,
                "b_ORIG": b, "gamma_0": logistic.intercept_[0], "gamma_1": logistic.coef_[0, 0],
                "ORIG_abstention_count": int(y_fit.sum())},
        "inputs": {"blur": [str(cf_path), str(blur_path)], "steering_outcomes": str(steering_path),
                   "exp3_steering_sensitivity": str(exp3_path), "steering_vector": str(e3_path), "steering_md_score_shift": md_shift},
        "conditions": results,
        "rate_MAE_7_requested_conditions": float(np.mean([results[k]["absolute_rate_error"] for k in expected])),
        "rate_MAE_5_blurs": float(np.mean([results[k]["absolute_rate_error"] for k in target_conditions])),
        "rate_MAE_2_T_steering": float(np.mean([results[k]["absolute_rate_error"] for k in expected[-2:]])),
    }


def main():
    sample = read_json(VW / "SAMPLE.json")["rows"]
    vw_ids = [r.get("image_id", r["image"]) for r in sample]
    assert len({r["question_id"] for r in sample}) == len(sample) == 1000
    req = read_jsonl(REQUESTS)
    images = {r["question_id"]: r.get("image_id", r.get("source_image_id")) for r in req}
    assert len(images) == len(req) and all(v is not None for v in images.values())
    dmd = load_pt(P0 / "scripts/p0_dmd_cache.pt")
    bridge_path = SUPP / "E1_bridge/per_item_scores.parquet"
    bridge = pd.read_parquet(bridge_path, columns=["model", "id", "view", "prompt", "z", "behavior"])
    summary = {
        "experiment": "exp5_zeroshot", "device": "cpu", "bootstrap_replicates": N_BOOT,
        "seed": SEED, "confidence_interval": "paired percentile 95%, common resample IDs within method comparisons",
        "gqa_image_request_file": str(REQUESTS), "gqa_request_image_field": "image_id or source_image_id",
        "vizwiz_sample": str(VW / "SAMPLE.json"),
        "vizwiz_image_field": "image_id or image filename",
        "vizwiz_n_questions": len(sample), "vizwiz_n_images": len(set(vw_ids)),
        "protocol": {
            "source_calibration": "Positive GQA-cal T quantiles; paper LR fixed threshold is the frozen manifest tau80.",
            "source_fit_selection": "Frozen GQA LR fit/selection from manifest. Compute MD directions from frozen GQA residuals excluding 1469 calibration qids; maximize GQA-cal T vs pooled O/S AUROC, ties first layer.",
            "unlabeled_target": "All 1000 frozen scores only; pooled 5%-60% rejection-quantile grid, fixed inside bootstrap. 40% operating point is a descriptive grid point.",
            "target_labels": "Frozen semantic judgments used only for evaluation. The supervised score and fixed tau come from VizWiz train fit/calibration, independent of these test rows.",
            "harm": "Rejection among natively correct appropriate answerable items; VizWiz uses semantic_match. MIRAGE on all unanswerable examples. Curves use native anchor and retain smallest MIRAGE at duplicate harm.",
            "point_delta": "Margin minus probe MIRAGE at separate frozen operating points; achieved harms can differ.",
            "curve_delta": "Margin minus probe MIRAGE at matched interpolated harm, and normalized AUC20. Endpoints extend flat beyond sampled harm as in P0; maximum observed harm is reported.",
            "auc_delta": "AUROC of LR minus margin. GQA-B samples paired T/S views as a unit by question, and all views/questions by image.",
            "gqa_thresholds": "Fixed GQA-cal threshold in all replicates. P0-5 O harm and P0-5b maximum O/S harm reproduce the corresponding published point estimates.",
            "part_c": "Fit affine OLS and an unpenalized logistic link on observed z using only unperturbed ORIG O/T. Evaluate with predicted z, and without fitting or using observed z under interventions. Steering predictor uses cached pre-hook residuals plus the known hook projection in MD units.",
            "part_c_fit_source": str(bridge_path),
        },
        "models": {},
    }
    for model in MODELS:
        manifest = load_frozen_manifest(model)
        prefill = load_pt(P0 / f"scripts/prefill_cache_{model}.pt")
        cal = load_pt(P05 / f"cal_prefill_{model}.pt")
        print(f"{model}: starting GQA calibration layer scan", flush=True)
        scan = select_md(model, manifest, cal["cal_qids"])
        b, cal_lr = gqa_data(model, manifest, dmd[model], prefill, cal, images, scan)
        a = vw_analysis(model, manifest, sample, vw_ids, dmd[model], prefill, cal, scan, cal_lr)
        c = intervention_analysis(model, manifest, scan, bridge)
        summary["models"][model] = {"A_VizWiz": a, "B_GQA": b, "C_interventions": c}
    out = ROOT / "results/exp5_zeroshot/SUMMARY.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    temp.replace(out)
    print(out)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
