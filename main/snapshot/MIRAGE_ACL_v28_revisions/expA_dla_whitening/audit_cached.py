"""Reconstruct Table 16 and paired VizWiz tests from frozen experiment inputs."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import trapezoid
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
V26 = BASE / "MIRAGE_ACL_v26_ARR_revisions/results"
V27 = BASE / "MIRAGE_ACL_v27_causal"
def read(path):
    return json.loads(path.read_text())

def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

def import_exp5():
    path = V27 / "scripts/run_exp5_zeroshot.py"
    spec = importlib.util.spec_from_file_location("frozen_exp5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Legacy import sets visibility empty for CPU-only work.
    return module

def interval(values):
    assert len(values) == 2001 and np.isfinite(values).all()
    return {"estimate": float(values[0]),
            "ci95": np.percentile(values[1:], [2.5, 97.5]).tolist(),
            "ci90": np.percentile(values[1:], [5, 95]).tolist()}

def tests(values):
    result = interval(values)
    result["margins_pp"] = {}
    for margin in (2, 3, 5):
        upper_count = int(np.count_nonzero(values[1:] >= margin))
        lower_count = int(np.count_nonzero(values[1:] <= -margin))
        result["margins_pp"][str(margin)] = {
            "p_noninferiority": (upper_count + 1) / 2001,
            "p_tost_lower": (lower_count + 1) / 2001,
            "p_tost": (max(upper_count, lower_count) + 1) / 2001,
            "upper_tail_count": upper_count, "lower_tail_count": lower_count,
            "noninferior_90ci": result["ci90"][1] < margin,
            "equivalent_90ci": result["ci90"][0] > -margin and result["ci90"][1] < margin,
        }
    return result

def dla():
    out = {}
    for path in sorted((V26 / "exp2_disconnect_diag").glob("diag_*.json")):
        data = read(path)
        base = data["conditions"]["baseline_ORIG"]
        parts = ("direct_h_dl", "shared_switch_heads", "hx_only_heads",
                 "other_downstream_heads", "downstream_mlps")
        conditions = {}
        for name, row in data["conditions"].items():
            logits, original = row["logits"], base["logits"]
            comp = row["dla_margin_wbase"]
            fixed, dyn = logits["mean_margin_vs_wbase"], logits["mean_margin_vs_max_other"]
            df = fixed - original["mean_margin_vs_wbase"]
            dd = dyn - original["mean_margin_vs_max_other"]
            dn = logits["mean_logit_none"] - original["mean_logit_none"]
            dw = logits["mean_logit_wbase"] - original["mean_logit_wbase"]
            dparts = {key: round(comp[key] - base["dla_margin_wbase"][key], 4) for key in parts}
            rsum = sum(comp[key] for key in parts)
            dsum = sum(dparts.values())
            err = comp["max_abs_reconstruction_err"]
            bound = err + base["dla_margin_wbase"]["max_abs_reconstruction_err"]
            assert abs(df - (dn - dw)) <= .00021
            assert abs(rsum - fixed) <= err + .00031
            assert abs(dsum - df) <= bound + .00061
            is_baseline = name == "baseline_ORIG"
            conditions[name] = {
                "fixed": fixed, "dynamic": dyn, "delta_fixed": round(df, 4),
                "delta_dynamic": round(dd, 4), "competitor_gap": round(fixed - dyn, 4),
                "identity_rounding_residual": round(df - (dn - dw), 4),
                "logit_none": logits["mean_logit_none"], "logit_w_base": logits["mean_logit_wbase"],
                "logit_dynamic_competitor": logits["mean_logit_max_other"],
                "delta_logit_none": round(dn, 4), "delta_logit_w_base": round(dw, 4),
                "dla_parts": {key: comp[key] for key in parts}, "dla_sum": round(rsum, 4),
                "dla_delta_parts": dparts, "dla_delta_sum": round(dsum, 4),
                "dla_delta_minus_fixed_delta": round(dsum - df, 4),
                "max_abs_reconstruction_error": err,
                "delta_reconstruction_error_bound": 0 if is_baseline else round(bound, 5),
                "entropy": logits["mean_entropy"],
                "final_cos_vs_base": row["residual_distortion"]["final_cos_vs_base_mean"],
                "z": row["z_stats"]["mean"], "delta_z": round(row["z_stats"]["mean"] - base["z_stats"]["mean"], 4),
                "mirage_pct_rule": row["behavior_rule"]["mirage_pct"],
                "delta_mirage_pp_rule": round(row["behavior_rule"]["mirage_pct"] - base["behavior_rule"]["mirage_pct"], 2),
            }
        out[data["model_key"]] = {"input": str(path), "n": data["n"], "layer": data["layer"],
                                  "target_norm": data["target_norm"], "conditions": conditions}
    return out

def curve_metrics(harm, mirage):
    keep = np.r_[np.diff(harm) > 1e-9, True]
    x, y = harm[keep], mirage[keep]
    assert x[0] == 0 and x[-1] >= .2
    grid = np.r_[0., x[(x > 0) & (x < .2)], .2]
    return np.r_[np.interp([.05, .10], x, y), trapezoid(np.interp(grid, x, y), grid) / .2]

def vizwiz():
    exp = import_exp5()
    previous = read(V27 / "results/exp5_zeroshot/SUMMARY.json")
    p05 = read(exp.P05 / "SUMMARY.json")
    sample = read(exp.VW / "SAMPLE.json")["rows"]
    qids = [row["question_id"] for row in sample]
    images = [row.get("image_id", row["image"]) for row in sample]
    labels = np.array([row["answerable"] == 0 for row in sample])
    assert len(set(qids)) == len(qids) == 1000
    md_name, margin = "s_MD GQA-cal-selected", exp.MARGIN
    out = {}
    for model, (nshards, neg, _) in exp.MODELS.items():
        ref = previous["models"][model]["A_VizWiz"]
        layer = ref["gqa_cal_selected_MD_layer"]
        assert int(max(ref["gqa_cal_layerwise_auroc"], key=ref["gqa_cal_layerwise_auroc"].get)) == layer
        manifest = exp.load_frozen_manifest(model)
        cal = exp.load_pt(exp.P05 / f"cal_prefill_{model}.pt")
        prefill = exp.load_pt(exp.P0 / f"scripts/prefill_cache_{model}.pt")
        cal_set = set(cal["cal_qids"])
        sums = {v: np.zeros(1) for v in ("T", neg)}
        cal_t, cache_scores, cache_labels = [], [], []
        fit_qids = []
        for i, path in enumerate(exp.layer_paths(model, layer)):
            meta = read(exp.E7 / "shards" / model / f"shard_{i}_of_{nshards}.done.json")
            in_cal = np.array([q in cal_set for q in meta["my_tr"]])
            fit_qids.extend(np.asarray(meta["my_tr"])[~in_cal])
            with np.load(path, allow_pickle=False) as arr:
                for v in ("T", neg):
                    x = exp.clean(arr[f"tr_{v}_ORIG"])
                    sums[v] = sums[v] + x[~in_cal].sum(axis=0, dtype=np.float64)
                    if v == "T":
                        cal_t.append(x[in_cal])
                cache_scores.append(exp.clean(arr["vva"]))
            cache_labels.extend(meta["my_vva_y"])
        assert len(fit_qids) == len(set(fit_qids)) == 6531
        assert not (set(fit_qids) & (cal_set | set(manifest["cfg"]["holdout_qids"])))
        d = sums["T"] - sums[neg]
        d = np.asarray(d / np.linalg.norm(d), dtype=np.float32)
        index = np.argsort(np.concatenate([np.arange(i, len(qids), nshards) for i in range(nshards)]))
        assert np.array_equal(np.asarray(cache_labels)[index], labels)
        native = {r["question_id"]: r for r in exp.read_jsonl(exp.VW / model / "responses.jsonl")
                  if r["arm"] == "native"}
        asserted = np.array([native[q]["semantic_behavior"] == "MIRAGE" for q in qids])
        mirage = labels & asserted
        correct = (~labels & np.array([native[q]["semantic_match"] for q in qids], dtype=bool))[None, :]
        key = ref["target_margin_token"]
        assert key == p05["models"][model]["logit_margin_vw_key"]
        raw = {md_name: (np.concatenate(cache_scores)[index] @ d).astype(float),
               margin: np.array([prefill["vw_out"][q][key] for q in qids])}
        source = {md_name: (np.concatenate(cal_t) @ d).astype(float),
                  margin: np.array([cal["cal_out"][q, "T"][key] for q in cal["cal_qids"]])}
        rejection_grid = np.arange(5, 101, 5) / 100
        published_grid_n = len(exp.VW_QUANTILE)
        assert np.array_equal(rejection_grid[:published_grid_n], exp.VW_QUANTILE)
        quantiles = {k: np.quantile(vals, 1 - rejection_grid) for k, vals in raw.items()}
        score = {k: np.stack([v, v]) for k, v in raw.items()}
        analyses = {}
        for unit, groups in (("image", images), ("question", qids)):
            weights = exp.resample_weights(groups)
            statistics, max_harm, observed, support = {}, {}, {}, {}
            for k, s in score.items():
                m, hs, points = exp.outcomes(s, np.r_[np.inf, quantiles[k]], mirage, labels, correct, weights)
                h = hs[0]
                statistics[k] = np.array([curve_metrics(hh, mm) for hh, mm in zip(h, m, strict=True)])
                observed[k] = points
                observed[k][0]["threshold"] = "inf"
                max_harm[k] = interval(100 * h[:, published_grid_n])
                assert np.all(h[:, -1] == 1.)
                support[k] = {str(target): float(np.mean(h[1:, published_grid_n] >= target))
                              for target in (.05, .10, .20)}
                old = ref["unlabeled_quantile_regime"][unit][k]
                assert np.isclose(h[0, published_grid_n], old["max_observed_harm"], atol=1e-12)
                for i, metric in enumerate(exp.METRICS[:2]):
                    if h[0, published_grid_n] >= (.05, .10)[i]:
                        assert np.isclose(statistics[k][0, i], old["metrics"][metric]["estimate"], atol=1e-12)
            delta_pp = 100 * (statistics[md_name] - statistics[margin])
            direct = exp.paired_points(score, {k: np.quantile(s, .2) for k, s in source.items()},
                                       mirage, labels, correct, weights)
            q40 = exp.paired_points(score, {k: qs[7] for k, qs in quantiles.items()},
                                    mirage, labels, correct, weights)
            if unit == "image":
                for k in score:
                    assert np.isclose(direct[k][0]["threshold"], ref["fully_frozen_at_tau80"][k][0]["threshold"], atol=1e-8)
                    assert direct[k][0]["harm"] == ref["fully_frozen_at_tau80"][k][0]["harm"]
                    assert q40[k][0]["harm"] == ref["unlabeled_40pct_rejection_operating_point"][k][0]["harm"]
            ranking = {}
            for sub, keep in (("all", np.ones(len(labels), dtype=bool)), ("asserted", asserted)):
                auc = {k: exp.auc_boot(s[keep], labels[keep], np.flatnonzero(keep), weights) for k, s in raw.items()}
                ranking[sub] = {**{k: interval(v) for k, v in auc.items()},
                                "MD_minus_margin": interval(auc[md_name] - auc[margin])}
            analyses[unit] = {
                "n_clusters": len(set(groups)), "delta_pp": {k: tests(delta_pp[:, i]) for i, k in enumerate(exp.METRICS)},
                "method_metrics_pp": {k: {m: interval(100 * v[:, i]) for i, m in enumerate(exp.METRICS)}
                                      for k, v in statistics.items()},
                "direct_GQA_tau80": direct, "unlabeled_target_quantile_40pct": q40,
                "ranking_AUROC": ranking, "published_60pct_grid_max_harm_pct": max_harm,
                "published_60pct_grid_bootstrap_reach": support, "target_grid_observed_points": observed,
                "archived_exp5_metrics_with_flat_endpoint_rule": {
                    k: ref["unlabeled_quantile_regime"][unit][k]["metrics"] for k in score
                },
            }
        out[model] = {"layer": layer, "fit_contrast": f"T-{neg}", "fit_n_questions": len(fit_qids),
                      "cal_n_questions": len(cal_set), "n_questions": len(qids), "n_images": len(set(images)),
                      "margin_key": key, "analyzed": analyses}
        print("A3", model, flush=True)
    return out

if __name__ == "__main__":
    with threadpool_limits(limits=2):
        if sys.argv[1:] == ["a1"]:
            write(OUT / "a1_cache.json", dla())
        elif sys.argv[1:] == ["a3"]:
            write(OUT / "a3_cache.json", vizwiz())
        else:
            raise SystemExit("usage: audit_cached.py {a1,a3}")
