"""Train-only feature fitting, calibration and held-out reports for G1–G4."""
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np
from scipy.linalg import qr, subspace_angles
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import chi2, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from g_native import HEADS, WIDTH, SIZES
from onevision_protocol import component_location, G2_RANDOM_GROUPS, G3_RANDOM_GROUPS
from g_common import (SEED, behavior_summary, capture_matrix, estimate, file_ref, group_tasks, holm, index_arms,
                      materialize, paired_behavior, rank_p, seal, table, vector, write_report)
from onevision_protocol import component_location, SOURCE, atomic, digest, lines, read, results

PROMPTS = ("M", "R")
C_VALUES = (.01, .1, 1., 10.)


def _groups(ctx, ids):
    return np.asarray([ctx.req[q]["source_image_id"] for q in ids])


def fitted_linear(matrices, groups, *, cv=True, scale=None, scale_pair=None):
    """Fit in source-image-grouped folds, standardizing within each training fold."""
    sizes = [len(m) for m in matrices]
    y = np.repeat(np.arange(len(matrices))[::-1], sizes)
    groups = np.tile(groups, len(matrices))
    x = np.concatenate(matrices, 0).astype(np.float32)
    c_values = C_VALUES if cv else (.01,)
    values = defaultdict(list)
    with threadpool_limits(limits=1):
        if cv:
            for fit, validation in GroupKFold(n_splits=5).split(x, y, groups):
                scaling = x[fit] if scale_pair is None else np.concatenate([m[fit[fit<sizes[0]]] for m in scale_pair])
                scaler = StandardScaler().fit(scaling)
                z, v = scaler.transform(x[fit]), scaler.transform(x[validation])
                for c in c_values:
                    model = LogisticRegression(C=c, solver="lbfgs", max_iter=300).fit(z, y[fit])
                    scores = model.predict_proba(v)
                    if len(matrices) == 2:
                        values[c].append(float(roc_auc_score(y[validation], scores[:, 1])))
                    else:
                        values[c].append(float(roc_auc_score(y[validation], scores, multi_class="ovr")))
        C = max(c_values, key=lambda c: (np.mean(values[c]) if values[c] else 0., -c))
        scaler = StandardScaler().fit(x) if scale is None else scale
        model = LogisticRegression(C=C, solver="lbfgs", max_iter=500).fit(scaler.transform(x), y)
    return model, scaler, {"C": C, "cv_auc": float(np.mean(values[C])) if values[C] else None}


def scalar(x):
    return float(np.asarray(x))


def model_weights(fit):
    model, scale, _ = fit
    w = model.coef_[0] / scale.scale_
    return w.astype(np.float32), np.asarray(model.intercept_[0] - scale.mean_ @ w, np.float32)


def auc_metrics(p, n, source, *, intervals=False):
    p, n = np.asarray(p, np.float64), np.asarray(n, np.float64)
    y = np.r_[np.ones(len(p)), np.zeros(len(n))]
    values = np.r_[p, n]
    probability = expit(values)
    ece = 0.
    for k in range(10):
        bins = np.minimum(9, (probability * 10).astype(int)) == k
        if bins.any():
            ece += bins.mean() * abs(y[bins].mean() - probability[bins].mean())
    result = {"auroc": float(roc_auc_score(y, values)), "paired_accuracy": float((p > n).mean()),
              "n_per_condition": len(p), "ECE_10": ece}
    if intervals:
        # Compute exact weighted AUROC for each source-image bootstrap sample
        # using collapsed ties and cumulative negative weights.
        unique, cluster = np.unique(source, return_inverse=True)
        _, edges = np.unique(values, return_inverse=True)
        ord_ = np.argsort(edges, kind="stable")
        starts = np.where(np.r_[True, np.diff(edges[ord_]) != 0])[0]
        rng = np.random.default_rng(SEED)
        samples = []
        repeated = np.r_[cluster, cluster][ord_]
        labels = y[ord_]
        for first in range(0, 9999, 128):
            draws = rng.integers(len(unique), size=(min(128, 9999-first), len(unique)))
            weight = np.asarray([np.bincount(d, minlength=len(unique)) for d in draws])[:, repeated]
            pw = np.add.reduceat(weight * labels, starts, axis=1)
            nw = np.add.reduceat(weight * (1-labels), starts, axis=1)
            samples.extend((pw * (nw.cumsum(1) - .5 * nw)).sum(1) / (pw.sum(1) * nw.sum(1)))
        result["auroc_ci95"] = np.quantile(samples, [.025, .975]).tolist()
        result["n_image_clusters"] = len(unique)
    return result


def predictions(fit, x):
    model, scaler, _ = fit
    with threadpool_limits(limits=1):
        return model.decision_function(scaler.transform(x.astype(np.float32)))


def _capture_jobs(ctx, phase, cohorts, *, roster=None, q_only=False, out=False, all_resid=False, rotated=False, logits=False):
    if roster is None:
        roster = ctx.union
    planned = []
    for (condition, prompt), ids in cohorts.items():
        planned += list(group_tasks(ids, ctx.folder / phase, "capture", f"{condition}_{prompt}", [(condition, prompt)],
                        16, 6000, extension="npz", roster=roster, top=ctx.top["T"], retain_out=out,
                        q_only=q_only, include_residual=all_resid, rotated=rotated, logits_path=logits,
                        rin_layers=ctx.rin_layers if all_resid else []))
    ctx.run_jobs(phase, planned)
    return {key: [j for j in planned if j["encodings"][0] == list(key)] for key in cohorts}


def cached_jobs(stage, phase, condition, prompt):
    directory = results(stage) / "dispatch" / phase
    plan, receipt = (read(directory / n) for n in ("PLAN.json", "COMPLETE.json"))
    if receipt["plan_sha256"] != digest(directory / "PLAN.json"):
        raise ValueError(f"Unsealed capture plan: {stage}/{phase}")
    keep = [j for j in plan["tasks"] if j["encodings"][0] == [condition, prompt]]
    for job in keep:
        path = job["destination"]
        if digest(path) != receipt["artifacts"][path]:
            raise ValueError(f"Altered activation shard: {path}")
    return keep


def _paired_probe(ctx, fit, hold, ids, *, label="A", train_ids=None, boot=True):
    train_ids = ctx.train if train_ids is None else train_ids
    fit, hold = tuple(x.reshape(len(x), -1) for x in fit), tuple(x.reshape(len(x), -1) for x in hold)
    model = fitted_linear(fit, _groups(ctx, train_ids))
    p, n = [predictions(model, x) for x in hold]
    stats = {**model[2], **auc_metrics(p, n, _groups(ctx, ids), intervals=boot)}
    for tag, filter_ in (("no_duplicate", lambda q: not ctx.req[q]["cross_split_stem_duplicate"]),
                         ("no_sham_referent", lambda q: not ctx.req[q]["sham_hits_referent"])):
        take = [i for i, q in enumerate(ids) if filter_(q)]
        if take:
            stats[tag] = auc_metrics(p[take], n[take], _groups(ctx, [ids[i] for i in take]))
    return model, stats, (p, n)


def g1(ctx):
    ctx.status("native_activation_extraction")
    main_ids = ctx.train + ctx.main
    full_ids = ctx.cfg["train_qids"] + ctx.holdout
    core = _capture_jobs(ctx, "core", {(c, "M"): (main_ids if c == "S" else full_ids) for c in "TSO"},
                         all_resid=True, rotated=True)
    variants = _capture_jobs(ctx, "r1", {(c, prompt): main_ids for c in "TS" for prompt in PROMPTS[1:]},
                             rotated=True)
    transfer = _capture_jobs(ctx, "transfer", {(c, "M"): ctx.holdout for c in "X"}, all_resid=True, rotated=True)
    positions = [ctx.union.index(h) for h in ctx.top["T"]]
    source_groups = _groups(ctx, ctx.main)
    seal(ctx.folder / "PROBE_FREEZE.json", {"fit_qids": ctx.train, "holdout_qids": ctx.main, "C": C_VALUES,
        "ranks": [1, 2, 4, 8, 16], "cv": "five folds grouped by source image",
        "input_sha256": {phase: digest(ctx.folder / "dispatch" / phase / "COMPLETE.json")
                         for phase in ("core", "r1", "transfer")}})
    ctx.status("probe_fit_and_heldout")

    matrix_index = {}
    def get(jobs, c, p, part, field, cols=None):
        job_list = jobs[c,p]
        key = (c,p,field)
        if key not in matrix_index:
            from numpy.lib.format import open_memmap
            ids = [q for job in job_list for q in job["qids"]]
            source = {q:i for i,q in enumerate(ids)}
            location = ctx.folder / "probe_matrices"
            location.mkdir(exist_ok=True)
            path = location / f"{c}_{p}_{field}.npy"
            if not path.exists():
                tmp = path.with_suffix(".tmp.npy")
                offset=0
                for job in job_list:
                    with np.load(job["destination"],allow_pickle=False) as shard:
                        values=shard[field]
                    if offset==0:
                        output=open_memmap(tmp,mode="w+",dtype=values.dtype,shape=(len(ids),*values.shape[1:]))
                    output[offset:offset+len(values)]=values
                    offset+=len(values)
                assert offset==len(ids)
                output.flush()
                del output
                tmp.replace(path)
            matrix=np.load(path,mmap_mode="r",allow_pickle=False)
            matrix_index[key]=(source,matrix)
        lookup, values=matrix_index[key]
        indices=[lookup[q] for q in part]
        return values[indices] if cols is None else values[np.ix_(indices,cols)]

    def panel(jobs, p, pair, field, cols=None, fit_ids=None, hold_ids=None):
        fit_ids = ctx.train if fit_ids is None else fit_ids
        hold_ids = ctx.main if hold_ids is None else hold_ids
        a = [get(jobs, c, p, fit_ids, field, cols) for c in pair]
        b = [get(jobs, c, p, hold_ids, field, cols) for c in pair]
        return _paired_probe(ctx, a, b, hold_ids, train_ids=fit_ids)

    analysis, params, outputs = {}, {}, {}
    rng = np.random.default_rng(SEED)
    with threadpool_limits(limits=2):
        random_projection = {layer: qr(rng.standard_normal((SIZES["hidden_size"],WIDTH*sum(component_location(h)[0] == layer for h in ctx.top["T"])),dtype=np.float32),
                                   mode="economic",check_finite=False)[0] for layer in ctx.rin_layers}
    def random_rin(c,ids):
        with threadpool_limits(limits=2):
            return np.concatenate([get(core,c,"M",ids,"rin",[i])[:,0].astype(np.float32) @ random_projection[layer]
                                    for i,layer in enumerate(ctx.rin_layers)],axis=1)
    fields = {"top32": ("q", positions), "strong10": ("q", positions[:10]), "C_logit": ("logit", None),
              "R_qread": ("qread", None), "text_top32": ("q", [ctx.union.index(h) for h in ctx.top["X"]]),
              **{f"head_{head}": ("q", [idx]) for head, idx in zip(ctx.top["T"], positions)},
              **{f"query_layer_{l}": ("q", [ctx.union.index(h) for h in ctx.top["T"] if component_location(h)[0] == l])
                 for l in ctx.rin_layers},
              **{f"R_in_{l}": ("rin", [i]) for i, l in enumerate(ctx.rin_layers)},
              **{f"residual_{l}": ("residual", [l]) for l in range(SIZES["layers"])},
              **{f"random_{i+1:02d}": ("q", [ctx.union.index(h) for h in r])
                 for i, r in enumerate(ctx.random["T"])}}
    for key, (field, cols) in fields.items():
        record = {}
        for label, pair in zip("ABC", ("TS", "TO", "SO"), strict=True):
            model, stats, scores = panel(core, "M", pair, field, cols)
            record[label] = stats
            if label == "A" and key in ("top32", "C_logit"):
                outputs[key] = scores
            if label == "A" or key == "top32":
                w, b = model_weights(model)
                params[f"{key}_{label}_w"], params[f"{key}_{label}_b"] = w, b
        analysis[key] = record
    analysis["R_in_random_matched_dim"]={}
    for label,pair in zip("ABC",("TS","TO","SO"),strict=True):
        _, score, _ = _paired_probe(ctx,[random_rin(c,ctx.train) for c in pair],[random_rin(c,ctx.main) for c in pair],ctx.main)
        analysis["R_in_random_matched_dim"][label]=score
    rank_controls = [analysis[f"random_{i+1:02d}"]["A"]["auroc"] for i in range(len(ctx.random["T"]))]
    a = analysis["top32"]["A"]["auroc"]
    top_scores = outputs["top32"]
    fit_positive = get(core, "T", "M", ctx.train, "q", positions).reshape(len(ctx.train), -1).astype(np.float32)
    fit_scores = fit_positive @ params["top32_A_w"] + params["top32_A_b"]
    threshold = float(np.nextafter(np.sort(fit_scores)[::-1][int(np.ceil(len(ctx.train) * .9)) - 1], -np.inf))
    original_scores = get(core, "O", "M", ctx.main, "q", positions).reshape(len(ctx.main), -1).astype(np.float32)
    m_auc = {"A": analysis["top32"]["A"], "C": analysis["top32"]["C"],
             "rank_p": rank_p(a, rank_controls) if rank_controls else None, "threshold_fit_recall_90": threshold, "heldout_T_recall": float((top_scores[0] > threshold).mean()),
             "heldout_S_fpr": float((top_scores[1] > threshold).mean()),
             "heldout_O_fpr": float((original_scores @ params["top32_A_w"] + params["top32_A_b"] > threshold).mean())}
    a_w, c_w = (params[f"top32_{p}_w"] for p in "AC")
    raw_cosine = float(a_w @ c_w / max(np.linalg.norm(a_w)*np.linalg.norm(c_w),1e-12))
    m_auc["task_A_C_native_coordinate_cosine"] = raw_cosine
    m_auc["sham_artifact_warning"] = bool(analysis["top32"]["C"]["auroc"]>=.9 and raw_cosine>.5)

    pooled = {}
    for ids, phase in ((ctx.train, "fit"), (ctx.main, "holdout")):
        pooled[phase] = {c: get(core, c, "M", ids, "q", positions).reshape(len(ids), -1).astype(np.float32) for c in "TSO"}
    train, hold = pooled["fit"], pooled["holdout"]
    base_c = [get(core, c, "M", ctx.train, "logit") for c in "TS"]
    hold_c = [get(core, c, "M", ctx.main, "logit") for c in "TS"]
    combined = ([np.c_[base_c[i], train[c]] for i, c in enumerate("TS")],
                [np.c_[hold_c[i], hold[c]] for i, c in enumerate("TS")])
    _, incremental, add_scores = _paired_probe(ctx, *combined, ctx.main)
    native_s = np.concatenate(outputs["C_logit"])
    extra_s = np.concatenate(add_scores)
    truth = np.r_[np.ones(len(ctx.main)), np.zeros(len(ctx.main))]
    loglike = lambda s: float((truth*s - np.logaddexp(0,s)).sum())
    stat = max(0., 2 * (loglike(extra_s) - loglike(native_s)))
    incremental.update({"delta_auc": incremental["auroc"] - analysis["C_logit"]["A"]["auroc"],
                        "heldout_log_likelihood_gain": stat/2, "likelihood_ratio_chi_square_p_descriptive":
                        float(chi2.sf(stat, train["T"].shape[1]))})
    diff = train["T"] - train["S"]
    mean = diff.mean(0)
    lowrank = {"mean": auc_metrics(hold["T"] @ mean, hold["S"] @ mean, source_groups, intervals=True)}
    with threadpool_limits(limits=2):
        pcs = PCA(n_components=16, svd_solver="randomized", random_state=SEED).fit(diff).components_.T
    for k in (1, 2, 4, 8, 16):
        b = pcs[:, :k]
        _, lowrank[str(k)], _ = _paired_probe(ctx, [train[c] @ b for c in "TS"], [hold[c] @ b for c in "TS"], ctx.main)
    with threadpool_limits(limits=2):
        z = StandardScaler().fit(np.r_[train["T"], train["S"]])
        nn = MLPClassifier(hidden_layer_sizes=(256,), max_iter=60, random_state=SEED, early_stopping=True)
        nn.fit(z.transform(np.r_[train["T"], train["S"]]), np.r_[np.ones(len(ctx.train)), np.zeros(len(ctx.train))])
        nn_p = [nn.predict_proba(z.transform(hold[c]))[:, 1] for c in "TS"]
    lowrank["mlp_reference"] = auc_metrics(*(np.log(np.clip(s, 1e-7, 1-1e-7) /
                                                    np.clip(1-s, 1e-7, 1)) for s in nn_p), source_groups)
    model_D = fitted_linear([train[c] for c in "TSO"], _groups(ctx, ctx.train))
    model, scaler, settings = model_D
    labels = model.predict(scaler.transform(np.concatenate([hold[c] for c in "TSO"])))
    analysis["threeway_top32"] = {**settings, "labels": ["T", "S", "O"],
        "confusion_matrix": confusion_matrix(np.repeat([2, 1, 0], len(ctx.main)), labels, labels=[2, 1, 0]).tolist()}

    prompt_stats = {}
    for p in PROMPTS[1:]:
        model, stats, _ = panel(variants, p, "TS", "q", positions)
        stats["controls"] = {name:panel(variants,p,"TS",field,cols)[1]
                  for name,(field,cols) in fields.items() if name in ("C_logit","strong10") or name.startswith("random_")}
        dx = [get(variants, c, p, ctx.train, "q", positions).reshape(len(ctx.train), -1).astype(np.float32) for c in "TS"]
        rmean = (dx[0] - dx[1]).mean(0)
        cossim = lambda a, b: float(a @ b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12))
        stats["cos_mean_direction_m_to_r1"] = cossim(mean, rmean)
        if p == "R":
            q_swap = cached_jobs("M1", "readout", "O", "R")
            if q_swap:
                difference = capture_matrix(q_swap, ctx.main, "O_q_difference").reshape(len(ctx.main), -1)
                d_post = (get(variants, "T", p, ctx.train, "rotated").astype(np.float32) -
                          get(variants, "S", p, ctx.train, "rotated").astype(np.float32)).mean(0).reshape(-1)
                stats["m1_post_rope_direction_cosine"] = cossim(d_post, difference.mean(0))
        prompt_stats[p] = stats
    best = max((f"residual_{l}" for l in range(SIZES["layers"])), key=lambda k: analysis[k]["A"]["cv_auc"])
    trans = {}
    for k, data_key, cols in (("top32", "q", positions), (best, "residual", [int(best.split("_")[-1])])):
        out = {}
        for c in "X":
            x = get(transfer, c, "M", ctx.holdout, data_key, cols).reshape(len(ctx.holdout), -1).astype(np.float32)
            o = get(core, "O", "M", ctx.holdout, data_key, cols).reshape(len(ctx.holdout), -1).astype(np.float32)
            w, b = params[f"{k}_A_w"], params[f"{k}_A_b"]
            out[c + "_vs_O"] = auc_metrics(x @ w + b, o @ w + b, _groups(ctx, ctx.holdout), intervals=True)
        trans[k] = out
    for label, subset in {**{f"property_{p}": [i for i,q in enumerate(ctx.main) if ctx.req[q]["property"] == p]
                             for p in {ctx.req[q]["property"] for q in ctx.main}},
                         **{f"area_{i+1}": m.tolist() for i, m in enumerate(
                              np.array_split(np.argsort([r["target_area_fraction"] for r in (ctx.req[q] for q in ctx.main)]), 5))}}.items():
        if len(subset):
            trans[label] = auc_metrics(top_scores[0][subset], top_scores[1][subset],
                                      _groups(ctx, [ctx.main[i] for i in subset]))
    source_mass = {c: get(core, c, "M", ctx.main, "attention").astype(np.float32).mean(0).tolist() for c in "TSO"}
    outside_sham = (panel(core, "M", "TO", "q", positions, fit_ids=ctx.train, hold_ids=ctx.no_sham)[1]
                    if ctx.no_sham else None)
    route = {"representation": "rq", "gate_prompt": "M", "benchmark": "matched_black_occlusion",
             "heldout_top32_A_auroc": a, "scope": file_ref(SOURCE / "PAPER/跨模型复现执行手册.md")}
    materialize(ctx.folder, "PROBE_PARAMETERS", params)
    seal(ctx.folder / "G2_HANDOFF.json", route)
    atomic(ctx.folder / "PROBES.json", analysis)
    atomic(ctx.folder / "TRANSFER.json", trans)
    atomic(ctx.folder / "MECHANISM.json", {"attention_by_head": source_mass, "R1_comparisons": prompt_stats})
    from g_common import index_arms
    native = index_arms(lines(results("Native") / "generations.jsonl"))
    for c in "TSO":
        ids = ctx.main[:8]
        capture = get(core, c, "M", ids, "first_token_id")
        actual = [native[c, "M"][q]["first_token_id"] for q in ids]
        if capture.tolist() != actual:
            raise ValueError(f"G1 native logits differ from stored greedy outputs on {c}")
    write_report(ctx.folder, "G1｜末位 Query 对匹配遮挡的读出",
                 {"main": m_auc, "top32_random_reference": rank_controls, "increment_over_logits": incremental,
                  "lowrank_and_mlp": lowrank, "best_cv_residual": best, "no_sham_T_vs_O": outside_sham,
                  "routing": route, "prompt_comparisons": prompt_stats},
                 [("表示", "T vs S AUROC", "S vs O AUROC"),
                  *[(k, f"{analysis[k]['A']['auroc']:.3f}", f"{analysis[k]['C']['auroc']:.3f}")
                    for k in ("top32", "C_logit", best)]])

PCA_RANKS = (1, 2, 4, 8, 16, 32)
DAS_RANKS = (1, 2, 4, 8, 16)
AUX_GROUPS = G2_RANDOM_GROUPS


def basis_fit(t, s):
    d = t.astype(np.float32) - s.astype(np.float32)
    mean = d.mean(0)
    with threadpool_limits(limits=2):
        base = PCA(n_components=32, svd_solver="randomized", random_state=SEED).fit(d.reshape(len(d), -1))
    direction = mean.reshape(-1, 1)
    direction /= np.linalg.norm(direction)
    heads = np.zeros((direction.size, len(mean)), np.float32)
    for i, v in enumerate(mean):
        heads[WIDTH*i:WIDTH*(i+1), i] = v / max(np.linalg.norm(v), 1e-12)
    return {"mean_direction": direction, "pca": base.components_.T.astype(np.float32),
            "head_means": heads, "mean_s": s.astype(np.float32).mean(0),
            "difference": d.mean(0), "explained_variance_ratio": base.explained_variance_ratio_}


def _g2_jobs(ctx, phase, ids, choices, bank, *, group="main", batch=16):
    prompts = {p for c, p in ((spec["condition"],spec.get("prompt","R")) for spec in choices.values())}
    need = set((spec["condition"],spec.get("prompt","R")) for spec in choices.values())
    need |= {(spec["donor"],spec.get("prompt","R")) for spec in choices.values() if "donor" in spec}
    return list(group_tasks(ids, ctx.folder / phase, "g2", group, sorted(need), batch, 6000, top=ctx.top["T"],
                            union=ctx.union, prompt="R", choices=choices, basis_bank=str(bank)))


def _g2_arm(condition="S", operation="native", **fields):
    return {"condition": condition, "operation": operation, **fields}


def _field(index, condition, name, ids, field="p_none"):
    return np.asarray([index[condition, name][q][field] for q in ids], dtype=np.float64)


def selection(scores, controls, denominator):
    if denominator <= 0:
        return {"recovery": None, "p": {k: None for k in controls}}
    return {"recovery": float(scores / denominator), "p": {k: rank_p(scores, v) for k, v in controls.items()}}


def g2(ctx):
    ctx.status("fit_query_subspaces")
    if read(results("G1") / "G2_HANDOFF.json")["representation"] != "rq":
        raise ValueError("G2 requires the locked matched-occlusion Q readout route")
    pos = [ctx.union.index(h) for h in ctx.top["T"]]
    root = ctx.folder
    fit_q = {}
    source_jobs = {}
    for p, stage in (("M", "core"), ("R", "r1")):
        for c in "TS":
            source_jobs[p, c] = cached_jobs("G1", stage, c, p)
            fit_q[p, c] = capture_matrix(source_jobs[p, c], ctx.fit, "q", cols=pos)
    raw = {p: basis_fit(fit_q[p, "T"], fit_q[p, "S"]) for p in ("M", "R")}
    initial = {}
    candidates, rosters = {}, {}
    for prompt, matrices in raw.items():
        for key in ("mean_s", "difference", "explained_variance_ratio"):
            initial[f"{prompt}_{key}"] = matrices[key]
        for key, size in (("mean_direction", 1), ("head_means", 32)):
            label = f"{prompt}_{key}"
            initial[label] = matrices[key]
            candidates[label] = {"rank": size, "method": key, "fit_prompt": prompt}
        for size in PCA_RANKS:
            label = f"{prompt}_pca_{size}"
            initial[label] = matrices["pca"][:, :size]
            candidates[label] = {"rank": size, "method": "pca", "fit_prompt": prompt}
    for i, roster in enumerate(ctx.random["T"][:AUX_GROUPS]):
        label = f"random_head_{i+1:02d}"
        cols = [ctx.union.index(h) for h in roster]
        matrices = {c: capture_matrix(source_jobs["M", c], ctx.fit, "q", cols=cols) for c in "TS"}
        r = basis_fit(matrices["T"], matrices["S"])
        initial[label] = r["pca"]
        initial[label + "_mean"] = r["mean_direction"]
        initial[label + "_head_means"] = r["head_means"]
        rosters[label] = roster
    initial_path = materialize(root, "TRAIN_BASES", initial)
    ordered = ctx.fit + ctx.cal
    src_refs = {}
    for c in "TS":
        matrix = capture_matrix(source_jobs["R", c], ordered, "q", cols=pos)
        src_refs[c] = materialize(root, "DAS_NEUTRAL_" + c, {"q": matrix, "qids": np.asarray(ordered)})
    references = {"full": _g2_arm("S", "full", donor="T")}
    ctx.status("das_full_swap_targets")
    jobs = ctx.run_jobs("das_reference", _g2_jobs(ctx, "das_reference", ordered, references, initial_path))
    ref_recs = index_arms(table(jobs))
    full_ref = _field(ref_recs, "S", "full", ordered, "log_p_none")
    ctx.status("das_training")
    das = []
    for prompt in ("M", "R"):
        for rank in DAS_RANKS:
            name = f"{prompt}_das_{rank}"
            das.append({"kind": "das", "qids": ordered, "encodings": [], "initial": f"{prompt}_pca_{rank}",
                        "fit": ctx.fit, "cal": ctx.cal, "reference_qids": ordered, "full_swap_logp": full_ref.tolist(),
                        "prompt": "R", "roster": ctx.top["T"], "basis_bank": str(initial_path),
                        "s_capture": str(src_refs["S"]), "t_capture": str(src_refs["T"]), "seed": 42, "steps": 2000,
                        "destination": str(root / "das" / (name + ".npz"))})
            candidates[name] = {"rank": rank, "method": "das", "fit_prompt": prompt}
    trained = ctx.run_jobs("das", das)
    candidate_bases = dict(initial)
    das_fit = {}
    for task in trained:
        p = Path(task["destination"])
        with np.load(p, allow_pickle=False) as value:
            candidate_bases[p.stem] = value["basis"]
            das_fit[p.stem] = {"history": value["history"].tolist(), "selected_step": int(value["selected_step"][0])}
    basis_path = materialize(root, "CANDIDATE_BASES", candidate_bases)
    arms = {"S_native": _g2_arm(), "S_full": _g2_arm("S", "full", donor="T"),
            **{k: _g2_arm("S", "project", donor="T", basis=k) for k in candidates}}
    ctx.status("calibration_candidates")
    jobs = ctx.run_jobs("calibration_candidates", _g2_jobs(ctx, "calibration_candidates", ctx.cal, arms, basis_path))
    ix = index_arms(table(jobs))
    baseline = _field(ix, "S", "S_native", ctx.cal)
    denominator = (_field(ix, "S", "S_full", ctx.cal) - baseline).mean()
    effects = {k: (_field(ix, "S", k, ctx.cal) - baseline).mean() for k in candidates}
    # Freeze the candidate using its matched-pair recovery on calibration data.
    # Run the same three control families for the selected candidate afterwards.
    best_by_rank = {}
    for k, spec in candidates.items():
        rank = spec["rank"]
        incumbent = best_by_rank.get(rank)
        if incumbent is None or effects[k] > effects[incumbent]:
            best_by_rank[rank] = k
    selectable = sorted(set(best_by_rank.values()) | {
        max((k for k, spec in candidates.items() if spec["method"] == "das"), key=effects.get)})
    cal_report = {k: {**spec, "delta_p_none": float(effects[k]),
                      "recovery": float(effects[k] / denominator) if denominator > 0 else None}
                  for k, spec in candidates.items()}
    qualifying = [k for k in selectable if rosters and cal_report[k]["recovery"] is not None
                  and cal_report[k]["recovery"] >= .6]
    qualifying.sort(key=lambda k: (candidates[k]["rank"], -effects[k], k))
    best = qualifying[0] if qualifying else max(selectable, key=lambda k: (effects[k], -candidates[k]["rank"]))
    route = ("pass" if qualifying and candidates[best]["rank"] <= 8 and candidates[best]["method"] != "das" else
             "weak_pass" if qualifying else "indeterminate" if denominator <= 0 or effects[best] / denominator >= .4 else "fail")
    rng = np.random.default_rng(SEED)
    controls = {}
    control_arms = {"S_native": _g2_arm()}
    candidate_for_controls = (best,)
    das_controls = [(key,idx) for key in candidate_for_controls if candidates[key]["method"]=="das"
                    for idx in range(len(rosters))]
    if das_controls:
        ctx.status("fit_matched_random_head_das")
        reference_arms = {label:_g2_arm("S","full",donor="T",roster=roster) for label,roster in rosters.items()}
        reference_jobs=ctx.run_jobs("das_random_reference",
                _g2_jobs(ctx,"das_random_reference",ordered,reference_arms,basis_path))
        reference_index=index_arms(table(reference_jobs))
        random_specs={}
        tasks=[]
        captures={}
        for candidate,i in das_controls:
            key=f"random_head_{i+1:02d}"
            level=candidates[candidate]["rank"]
            p=candidates[candidate]["fit_prompt"]
            r=rosters[key]
            cols=[ctx.union.index(h) for h in r]
            label=f"{candidate}_random_head_{i+1:02d}"
            if key not in captures:
                captures[key]={c:materialize(root,f"DAS_{key}_{c}",{"qids":np.asarray(ordered),"q":
                        capture_matrix(source_jobs["R",c],ordered,"q",cols=cols)}) for c in "TS"}
            if p=="M":
                seed_basis=initial[key][:,:level]
            else:
                fit_random={c:capture_matrix(source_jobs[p,c],ctx.fit,"q",cols=cols) for c in "TS"}
                seed_basis=basis_fit(fit_random["T"],fit_random["S"])["pca"][:,:level]
            random_specs[label]=seed_basis
            tasks.append({"kind":"das","qids":ordered,"encodings":[],"fit":ctx.fit,"cal":ctx.cal,
                          "reference_qids":ordered,"full_swap_logp":_field(reference_index,"S",key,ordered,"log_p_none").tolist(),
                          "prompt":"R","roster":r,"s_capture":str(captures[key]["S"]),"t_capture":str(captures[key]["T"]),
                          "initial":label,"seed":42,"steps":2000,"destination":str(root/"das_controls"/(label+".npz"))})
        path=materialize(root,"DAS_CONTROL_INITIALIZATIONS",random_specs)
        trained_random=ctx.run_jobs("das_random_fit",[{**t,"basis_bank":str(path)} for t in tasks])
        for task in trained_random:
            p=Path(task["destination"])
            with np.load(p,allow_pickle=False) as arr:
                candidate_bases[p.stem]=arr["basis"]
                das_fit[p.stem]={"history":arr["history"].tolist(),"selected_step":int(arr["selected_step"][0])}
    for candidate in candidate_for_controls:
        base = candidate_bases[candidate]
        rank = base.shape[1]
        controls[candidate] = defaultdict(list)
        for i in range(AUX_GROUPS):
            families = ("random_space", "orthogonal_complement")
            if i < len(rosters):
                families += ("random_head",)
            for tag in families:
                label = f"{candidate}_{tag}_{i+1:02d}"
                roster = ctx.top["T"]
                if tag == "random_head":
                    roster_key = f"random_head_{i+1:02d}"
                    roster = rosters[roster_key]
                    method = candidates[candidate]["method"]
                    fit_prompt=candidates[candidate]["fit_prompt"]
                    ending="mean_direction" if method=="mean_direction" else "head_means" if method=="head_means" else "pca"
                    if method=="das":
                        value=candidate_bases[label]
                    elif fit_prompt=="R":
                        cols=[ctx.union.index(h) for h in roster]
                        fit_random={c:capture_matrix(source_jobs[fit_prompt,c],ctx.fit,"q",cols=cols) for c in "TS"}
                        value=basis_fit(fit_random["T"],fit_random["S"])[ending][:,:rank]
                    else:
                        suffix={"mean_direction":"_mean","head_means":"_head_means","pca":""}[ending]
                        value=candidate_bases[roster_key+suffix][:,:rank]
                else:
                    noise = rng.standard_normal((base.shape[0], rank), dtype=np.float32)
                    if tag == "orthogonal_complement":
                        noise = noise - base @ (base.T @ noise)
                    value = np.linalg.qr(noise, mode="reduced")[0]
                candidate_bases[label] = value.astype(np.float32)
                controls[candidate][tag].append(label)
                control_arms[label] = _g2_arm("S", "project", donor="T", basis=label, roster=roster)
    controlled = materialize(root, "CONTROL_BASES", candidate_bases)
    ctx.status("calibration_random_controls")
    ctl_jobs = ctx.run_jobs("calibration_controls", _g2_jobs(ctx, "calibration_controls", ctx.cal, control_arms, controlled))
    ctl_ix = index_arms(table(ctl_jobs))
    selected_controls = {tag: [(_field(ctl_ix, "S", arm, ctx.cal) - baseline).mean() for arm in pool]
                         for tag, pool in controls[best].items()}
    cal_report[best].update(selection(effects[best], selected_controls, denominator))
    selected = {"name": best, "rank": candidates[best]["rank"], "method": candidates[best]["method"],
                "fit_prompt": candidates[best]["fit_prompt"], "denominator": float(denominator),
                "decision": route, "effects": cal_report, "control_families": dict(controls[best]),
                "rank_test_min_p_by_family": {family: 1. / (len(arms) + 1)
                                               for family, arms in controls[best].items()},
                "selection_threshold_recovery": .6, "random_controls_scope": "selected_candidate_only",
                "basis_bank": file_ref(controlled), "das": das_fit}
    seal(root / "CALIBRATION_SELECTION.json", selected)
    held = {}
    def add(name, c, operation, **kwargs):
        held[name] = _g2_arm(c, operation, **kwargs)
    for c in "TSO":
        add(c+"_native",c,"native",generate=True)
    for c in "SO":
        add(c+"_full",c,"full",donor="T",generate=True)
        add(c+"_ev",c,"project",donor="T",basis=best,generate=True)
    add("T_rev_full","T","full",donor="S",generate=True)
    add("T_reverse","T","project",donor="S",basis=best,generate=True)
    add("T_ablate","T","ablate",basis=best,mean=f"{candidates[best]['fit_prompt']}_mean_s",generate=True)
    for dose in (.5,1,2,4):
        add(f"O_push_{dose:g}","O","push",basis=best,dose=dose,delta=f"{candidates[best]['fit_prompt']}_difference")
    add("S_native_M","S","native",prompt="M",generate=True)
    add("S_ev_M","S","project",prompt="M",donor="T",basis=best,generate=True)
    for label, spec in arms.items():
        if label in candidates:
            add(label,"S","project",donor="T",basis=label)
    for pool in controls[best].values():
        for key in pool:
            held[key] = control_arms[key]
    seal(root / "HOLDOUT_FREEZE.json", {"calibration": file_ref(root / "CALIBRATION_SELECTION.json"),
         "heldout": ctx.main, "heldout_no_sham": ctx.no_sham, "arms": held})
    ctx.status("heldout_once")
    jobs = _g2_jobs(ctx, "heldout", ctx.main, held, controlled)
    supplementary = {k: spec for k, spec in held.items() if spec["condition"] in "TO" and spec.get("donor") != "S"}
    extra_jobs = _g2_jobs(ctx, "heldout", ctx.no_sham, supplementary, controlled, group="no_sham")
    jobs = ctx.run_jobs("heldout", jobs + extra_jobs)
    scored = ctx.score("heldout", (r for r in table(jobs) if "response" in r))
    ix = index_arms(table(jobs))
    answers = index_arms(lines(scored))
    result = {}
    pvals = {}
    for k, spec in held.items():
        c = spec["condition"]
        reference = c + ("_native_M" if spec.get("prompt") == "M" else "_native")
        if k == reference:
            continue
        result[k] = {}
        for metric in ("p_none", "attribute_margin"):
            delta = _field(ix,c,k,ctx.main,metric) - _field(ix,c,reference,ctx.main,metric)
            result[k][metric] = estimate(delta, _groups(ctx, ctx.main), paired=k in ("S_ev","T_reverse","T_ablate","S_ev_M"))
            if "p_value" in result[k][metric]:
                pvals[f"{k}/{metric}"] = result[k][metric]["p_value"]
    p_success = result["S_ev"]["p_none"]["mean"]
    p_ceil = result["S_full"]["p_none"]["mean"]
    estimates = {tag: [result[k]["p_none"]["mean"] for k in names] for tag, names in controls[best].items()}
    if p_ceil > 0:
        ev = _field(ix,"S","S_ev",ctx.main) - _field(ix,"S","S_native",ctx.main)
        full = _field(ix,"S","S_full",ctx.main) - _field(ix,"S","S_native",ctx.main)
        unique, inverse = np.unique(_groups(ctx, ctx.main), return_inverse=True)
        atom = [np.bincount(inverse, weights=v) for v in (ev, full)]
        rr = np.random.default_rng(SEED).integers(len(unique), size=(9999, len(unique)))
        numerator, denom = [d[rr].sum(1) for d in atom]
        ratio_ci = np.quantile(numerator[denom > 0] / denom[denom > 0], [.025,.975]).tolist() if (denom > 0).any() else None
    else:
        ratio_ci = None
    projected = candidate_bases[best]
    handoff = {"decision": route, "gate_prompt": "M", "representation": "rq", "rank": candidates[best]["rank"],
               "basis_name": best, "basis_bank": file_ref(controlled), "roster": ctx.top["T"],
               "random_rosters": rosters, "random_basis_names": selected["control_families"].get("random_head", []),
               "control_basis_rosters": {k: control_arms[k]["roster"] for k in selected["control_families"].get("random_head", [])}}
    seal(root / "G4_HANDOFF.json", handoff)
    comparisons = [(spec["condition"], label, spec["condition"] + ("_native_M" if spec.get("prompt") == "M" else "_native"))
                   for label,spec in held.items() if spec.get("generate") and "native" not in label]
    sensitivities = {}
    for name, questions in (("cross_split_stem_removed",ctx.clean),
                            ("sham_referent_removed",[q for q in ctx.main if not ctx.req[q]["sham_hits_referent"]]),
                            ("no_sham_T_O",ctx.no_sham)):
        panel = {}
        for label, spec in held.items():
            cond = spec["condition"]
            base = cond + ("_native_M" if spec.get("prompt")=="M" else "_native")
            if label == base or label not in ("S_ev","T_reverse","T_ablate","S_ev_M","O_ev","O_full"):
                continue
            if all(q in ix[cond,label] and q in ix[cond,base] for q in questions) and questions:
                delta = _field(ix,cond,label,questions)-_field(ix,cond,base,questions)
                panel[label]=estimate(delta,_groups(ctx,questions),paired=False)
        sensitivities[name]=panel
    attention = {k:np.mean([answers[spec["condition"],k][q]["attention_none"] for q in ctx.main],axis=0).tolist()
                 for k,spec in held.items() if spec.get("generate")}
    summary = {"heldout": result, "primary_holm": holm(pvals), "heldout_recovery": selection(p_success, estimates, p_ceil),
               "readout_sensitivities":sensitivities,"attention_none_by_head":attention,
               "heldout_recovery_cluster_ci95": ratio_ci, "calibration": selected,
               "principal_angles_radians": subspace_angles(raw["M"]["pca"], raw["R"]["pca"]).tolist(),
               "head_energy": np.sum(projected.reshape(len(ctx.top["T"]),WIDTH,-1)**2, axis=(1,2)).tolist(),
               "mean_direction_cosine": float((raw["M"]["mean_direction"] * raw["R"]["mean_direction"]).sum()),
               "generation": behavior_summary(answers, {c: ctx.main for c in "TSO"}, ctx.req),
               "generation_paired": paired_behavior(answers,{c:ctx.main for c in "TSO"},ctx.req,comparisons),
               "scored_generations": file_ref(scored)}
    write_report(root, "G2｜低秩 Query 子空间的因果检验", summary,
                 [("候选", "校准判定", "留出 ΔP(None)"), (best, route, f"{p_success:+.2%}"),
                  ("完整 Q", "", f"{p_ceil:+.2%}")])

ALPHAS = (.25, .5, 1., 2., 4.)
SCALES = (.5, 1., 2.)


def scaled(x, norm):
    value = x.astype(np.float32, copy=True)
    denominator = np.linalg.norm(value)
    if not denominator > 0 or not norm > 0:
        raise ValueError("OneVision direction scaling requires a nonzero fitted direction")
    return value * (norm / denominator)


def _g3_arm(ctx, phase, path, directions, cal=None, reused=frozenset()):
    jobs = []
    state = {c: ctx.cal for c in "TSO"} if phase == "calibration" else {
                **{c: ctx.main + (ctx.no_sham if c in "TO" else []) for c in "TSO"}, "X":ctx.holdout}
    prompts = sorted(directions)
    for condition, qids in state.items():
        for name, sample, with_cache in (
            ("reuse", [q for q in qids if (condition, q) in reused], False),
            ("fill", [q for q in qids if (condition, q) not in reused], True),
        ):
            if not sample:
                continue
            encodings = [(condition, p) for p in ("M", *prompts)] if with_cache else [(condition, "M")]
            choices = {}
            for p, bank in directions.items():
                if with_cache:
                    choices[f"{p}/cache"] = {"operation": "cache", "donor": p}
                for choice, spec in bank.items():
                    doses = ALPHAS if phase == "calibration" else [cal[p][choice]["alpha"] * value for value in SCALES]
                    for dose in doses:
                        choices[f"{p}/{choice}/{dose:g}"] = {**spec, "operation": "add", "dose": dose}
            jobs += list(group_tasks(sample, ctx.folder / phase, "g3", f"{condition}_{name}", encodings, 16, 6000,
                                     condition=condition, choices=choices, donors=prompts if with_cache else [],
                                     direction_bank=str(path), top=ctx.top["T"]))
    return jobs


def reusable_g3_cache(ctx):
    eligible = set(ctx.holdout) | set(ctx.cal)
    sources = (("E1", "T", "full_top32"), ("E5", "X", "image_top32"), ("E4", "O", "full_top32"))
    rows = {}
    for stage, condition, arm in sources:
        for row in lines(results(stage) / "generations.jsonl"):
            q = row["question_id"]
            if row["condition"] != condition or row["arm"] != arm or q not in eligible:
                continue
            assert row["receiver"] == "M" and row["donor"] == "R"
            assert row["donor_condition"] == condition and set(row["indices"]) == set(ctx.top["T"])
            key = condition, q
            assert key not in rows
            rows[key] = {**row, "arm": "R/cache", "generation_source": stage}
    return rows


def g3(ctx):
    ctx.status("fit_head_output_directions")
    donors = ("R",)
    if (ctx.cfg["policy"]["random_groups_g3_per_family"] != G3_RANDOM_GROUPS or
            ctx.cfg["policy"]["g3_calibration_alpha"] != list(ALPHAS) or
            ctx.cfg["policy"]["g3_holdout_doses"] != len(SCALES)):
        raise ValueError("G3 effective scope has changed")
    reuse = reusable_g3_cache(ctx)
    atomic(ctx.folder / "CACHE_REUSE.jsonl", reuse.values(), jsonl=True)
    fit_jobs = _capture_jobs(ctx, "direction_fit", {(c,p):ctx.fit for c in "TSOX" for p in ("M",*donors)},
                             roster=ctx.union, out=True)
    indexes = {h:i for i,h in enumerate(ctx.union)}
    head_columns = [indexes[h] for h in ctx.top["T"]]
    values, metadata = {}, {}
    for prompt in donors:
        rng = np.random.default_rng(SEED)
        means = {}
        for c in "TSOX":
            pc = capture_matrix(fit_jobs[c,prompt], ctx.fit,"out").astype(np.float32)
            mc = capture_matrix(fit_jobs[c,"M"], ctx.fit,"out").astype(np.float32)
            means[c] = {"delta": (pc - mc).mean(0)}
        delta = {c: means[c]["delta"][head_columns] for c in "TSOX"}
        reference_norm = np.linalg.norm(delta["T"])
        transforms = {"v_raw": delta["T"], "v_ev": delta["T"]-delta["S"], "v_ev_O": delta["T"]-delta["O"],
                      "v_text": delta["X"]}
        bank = {}
        def add(name, data, roster=ctx.top["T"], normalize=None):
            vector_key = f"{prompt}/{name}"
            values[vector_key] = scaled(data,normalize) if normalize is not None else data.astype(np.float32)
            bank[name] = {"vector": vector_key, "roster": roster,
                          "norm_in_D_T_units":float(np.linalg.norm(values[vector_key])/reference_norm)}
        for name, direction in transforms.items():
            add(name,direction)
        for j in range(1, G3_RANDOM_GROUPS + 1):
            add(f"v_rand_{j:02d}", rng.standard_normal(delta["T"].shape), normalize=np.linalg.norm(transforms["v_ev"]))
        for j, ro in enumerate(ctx.random["T"][:G3_RANDOM_GROUPS], start=1):
            columns = [indexes[h] for h in ro]
            add(f"v_randheads_{j:02d}", (means["T"]["delta"]-means["S"]["delta"])[columns],ro)
        metadata[prompt] = bank
    bank = materialize(ctx.folder,"DIRECTIONS",values)
    seal(ctx.folder / "DIRECTIONS.json", {"vectors": metadata, "basis_file":file_ref(bank),
        "qids":ctx.fit, "random_controls_per_family": G3_RANDOM_GROUPS,
        "reference_scope":file_ref(SOURCE / "PAPER/跨模型复现执行手册.md")})
    ctx.status("calibration_dose_curves")
    calibration_jobs = ctx.run_jobs("calibration", _g3_arm(ctx, "calibration", bank, metadata, reused=reuse))
    native = results("Native") / "scored.jsonl"
    own_ref = {(c,q) for c in "TSO" for q in ctx.cal}
    def reference():
        for r in lines(native):
            if r["arm"] == "M" and (r["condition"],r["question_id"]) in own_ref:
                yield {**r, "native_ref_arm": "M"}
        yield from (row for key, row in reuse.items() if key in own_ref)
        yield from table(calibration_jobs)
    cal_scored = ctx.score("calibration", reference())
    cal_index = index_arms(lines(cal_scored))
    cal_sum = behavior_summary(cal_index, {c:ctx.cal for c in "TSO"},ctx.req)
    calibrations, ranking = {}, []
    for p, group in metadata.items():
        cache_delta = {m: cal_sum["T"]["M"][m+"_mirage"] - cal_sum["T"][p+"/cache"][m+"_mirage"]
                       for m in ("rule","semantic")}
        sets = {}
        for name in group:
            scores = []
            for dose in ALPHAS:
                label = f"{p}/{name}/{dose:g}"
                t = cal_sum["T"][label]
                a = {"alpha":dose,"arm":label}
                for m in ("rule","semantic"):
                    drop = cal_sum["T"]["M"][m+"_mirage"] - t[m+"_mirage"]
                    a[m+"_drop"] = drop
                    a[m+"_retention"] = drop/cache_delta[m] if cache_delta[m] > 0 else None
                a["met"] = a["semantic_retention"] is not None and a["semantic_retention"] >= .8
                scores.append(a)
            eligible = [s for s in scores if s["met"]]
            top = min(eligible,key=lambda r:r["alpha"]) if eligible else max(scores,key=lambda r:(r["semantic_drop"],r["rule_drop"],-r["alpha"]))
            sets[name] = {**top,"curve":scores}
        calibrations[p] = sets
        for name in ("v_ev","v_raw","v_ev_O","v_text"):
            trial = sets[name]
            controls = {family:[sets[x]["semantic_drop"] for x in sets if x.startswith(family)]
                        for family in ("v_rand_","v_randheads_")}
            superior = all(x and trial["semantic_drop"] > max(x) for x in controls.values())
            recovery = trial["semantic_retention"] if trial["semantic_retention"] is not None else -1.
            route = "pass" if trial["met"] and superior else "partial" if recovery >= .5 else "fail"
            ranking.append({"donor":p,"direction":name,"alpha":trial["alpha"],"decision":route,
                           "rank_p":{f:rank_p(trial["semantic_drop"],d) if d else None for f,d in controls.items()},
                           "recovery":recovery,"semantic_drop":trial["semantic_drop"]})
    per_donor = []
    for p in donors:
        pool = [row for row in ranking if row["donor"]==p]
        best_ev = [row for row in pool if row["decision"]=="pass" and row["direction"]=="v_ev"]
        passing = [row for row in pool if row["decision"]=="pass"]
        per_donor.append(max(best_ev or passing or pool,key=lambda r:(r["semantic_drop"],-r["alpha"])))
    best = max(per_donor,key=lambda r:(r["semantic_drop"],r["donor"]=="R"))
    chosen = {**best, "primary_write": "fixed" if best["decision"] != "fail" else "cache",
              "bank":file_ref(bank), "vector":metadata[best["donor"]][best["direction"]]["vector"]}
    seal(ctx.folder/"CALIBRATION_FREEZE.json", {"calibration":calibrations,"scores":file_ref(cal_scored),
                    "selection":chosen, "selection_candidates":ranking})
    ctx.status("heldout_once")
    held = ctx.run_jobs("heldout",_g3_arm(ctx, "heldout", bank, metadata, calibrations, reused=reuse))
    own_hold = {(c,q) for c in "TSOX" for q in ctx.qids(c,ctx.holdout)}
    def heldout_rows():
        for r in lines(native):
            if r["arm"] == "M" and (r["condition"],r["question_id"]) in own_hold:
                yield {**r, "native_ref_arm": "M"}
        yield from (row for key, row in reuse.items() if key in own_hold)
        yield from table(held)
    scored = ctx.score("heldout",heldout_rows())
    ix = index_arms(lines(scored))
    ids = {"T":ctx.main,"S":ctx.main,"O":ctx.main,"X":ctx.holdout}
    view = behavior_summary(ix,ids,ctx.req)
    comparisons = [(c,f"{chosen['donor']}/{chosen['direction']}/{chosen['alpha']:g}", "M") for c in "TSOX"]
    seal(ctx.folder/"G4_HANDOFF.json",chosen)
    write_report(ctx.folder,"G3｜固定注意力头写入及剂量校准",
        {"direction":chosen,"calibration_behavior":cal_sum,"heldout":view,
         "heldout_paired":paired_behavior(ix,ids,ctx.req,comparisons),
         "heldout_sensitivities":ctx.sensitivity(ix,ids),
         "unusable_S_T_O":behavior_summary({k:v for k,v in ix.items() if k[0] in "TO"},
                                             dict.fromkeys("TO",ctx.no_sham),ctx.req),
         "scored":file_ref(scored)},
        [("输入","固定写入","原生 M","同题换头"), *[
            (c,*(f"{view[c][a][m]:.2%}" for a in (arm,"M",f"{chosen['donor']}/cache")))
             for c,arm,_ in comparisons for m in ("semantic_accuracy" if c in "OS" else "semantic_mirage",)]])

BETAS = (0., .5, 1., 2., 4.)
TAUS = (.25,.5,1.,2.)
CUTOFFS = (20,22,24,26)


def _standard_coeff(fit, common):
    w,b = model_weights(fit)
    return w*common.scale_, float(b + common.mean_ @ w)


def _query_family(t, s, o, groups, basis):
    fitscale = StandardScaler().fit(np.r_[t,s])
    fitted_c = fitted_linear((s,o),groups,scale=fitscale,scale_pair=(t,s))
    c, _ = _standard_coeff(fitted_c, fitscale)
    if basis is not None:
        fit = fitted_linear((t@basis,s@basis),groups)
        projected_w, projected_b = model_weights(fit)
        a_raw = basis @ projected_w
        a = a_raw * fitscale.scale_
        bias = float(projected_b + fitscale.mean_ @ a_raw)
    else:
        fit = fitted_linear((t,s),groups,scale=fitscale)
        a,bias = _standard_coeff(fit,fitscale)
    unit = c / max(np.linalg.norm(c),1e-12)
    variants = {}
    diagnostic = float(np.dot(a,unit) / max(np.linalg.norm(a),1e-12))
    cosines = {}
    for beta in BETAS:
        standard = a-beta*np.dot(a,unit)*unit
        weight = standard/fitscale.scale_
        cosines[str(beta)] = float(a @ standard / max(np.linalg.norm(a)*np.linalg.norm(standard),1e-12))
        variants[beta] = (weight.astype(np.float32), np.asarray(bias - fitscale.mean_ @ weight,np.float32))
    return variants, {"cosine_A_C_standardized":diagnostic,"beta0_to_beta":cosines}


def soft_calibrate(scores, y):
    prevalence = y.mean()
    variants = []
    for tau in TAUS:
        objective = lambda b: expit((scores-b)/tau).mean() - prevalence
        b = brentq(objective,scores.min()-40*tau,scores.max()+40*tau)
        z = (scores-b)/tau
        variants.append({"b":float(b),"tau":tau,"log_loss":float((np.logaddexp(0,z)-y*z).mean())})
    return min(variants,key=lambda row:(row["log_loss"],row["tau"]))


def _hard_cut(s, recall):
    ordered=np.sort(np.asarray(s,dtype=np.float64))[::-1]
    return float(np.nextafter(ordered[int(np.ceil(len(ordered)*recall))-1],-np.inf))


def operating_point(scores, labels, target=.85):
    scores=np.asarray(scores,dtype=np.float64)
    threshold = _hard_cut(scores[labels=="T"],target)
    t,s,o = [float((scores[labels==c]>threshold).mean()) for c in "TSO"]
    return {"threshold":threshold,"recall_T":t,"fpr_S":s,"fpr_O":o,"feasible":t>=target and s<=.20 and o<=.15}


def utility(row, condition, cost=1, kind="rule"):
    covered = row[kind+"_behavior"] == "ASSERTION"
    correct = covered and row[kind+"_gold"] and condition != "T"
    return int(correct) - cost * int(covered and not correct)


def _all_thresholds(scores, changes, base):
    order = np.argsort(-scores,kind="stable")
    sorted_scores = scores[order]
    idx = np.where(np.r_[np.diff(sorted_scores) != 0,True])[0]
    change = np.cumsum(changes[order])[idx]
    t = np.r_[sorted_scores[0], np.nextafter(sorted_scores[idx],-np.inf)]
    coverage = np.r_[0., (idx+1)/len(scores)]
    er = base + np.r_[0.,change]/len(scores)
    return t, coverage, er


def _risk(confidence, coverage, bad):
    ids = np.flatnonzero(coverage)
    if not len(ids):
        return {"points": [], "normalized_AURC": None,"AUC_observed":0.}
    ordered = ids[np.argsort(-confidence[ids],kind="stable")]
    scores = confidence[ordered]
    indices = np.where(np.r_[np.diff(scores)!=0,True])[0]
    c = (indices+1)/len(coverage)
    risk = np.cumsum(bad[ordered])[indices]/(indices+1)
    a = float(np.diff(np.r_[0.,c]) @ risk)
    return {"points": np.c_[c,risk,scores].tolist(),"normalized_AURC":float(a/c[-1]),"AUC_observed":a}


def _fit_full_logits(jobs):
    model = SGDClassifier(loss="log_loss",alpha=.0001,penalty="l2",random_state=SEED,average=True,shuffle=False)
    with threadpool_limits(limits=1):
        # Preserve both labels in each optimization minibatch.
        def normalized(job):
            with np.load(job["destination"],allow_pickle=False) as shard:
                x = shard["logits"].astype(np.float32)
            x -= x.mean(1,keepdims=True)
            x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            return x
        for _ in range(3):
            for ta, sa in zip(*(jobs[c,"M"] for c in "TS"),strict=True):
                t,s = normalized(ta),normalized(sa)
                if len(t)!=len(s):
                    raise ValueError("Vocabulary probe requires paired fit shards")
                x = np.stack((t,s),axis=1).reshape(2*len(t),-1)
                model.partial_fit(x,np.tile([1,0],len(t)),classes=[0,1])
    return model.coef_[0].astype(np.float32), np.asarray(model.intercept_[0],np.float32)


def _g4_jobs(ctx, phase, ro, g3, controls, signals, ids, *, gates=None, early=None, **flags):
    tasks = []
    for condition, qids in ids.items():
        er = ({"M",g3["donor"]} if g3["primary_write"]=="cache" else {"M"}) if early is not None else {"M",ro["prompt"]}
        if not flags.get("score_only"):
            er |= {"R"} if early is None else set()
        tasks += list(group_tasks(qids, ctx.folder / phase, "g4", condition, [(condition,p) for p in sorted(er)],
              16, 6000, condition=condition, signal_prompt=ro["prompt"], residual_layer=ro["residual_layer"],
              readouts=ro["readouts"]["path"], directions=g3["bank"]["path"], vector=g3["vector"],
              top=ctx.top["T"], union=ctx.union, alpha=g3["alpha"], primary_write=g3["primary_write"],
              donor=g3["donor"], signals=signals, gates=early if early is not None else gates or {},
              early_only=early is not None, **flags))
    return tasks


def g4(ctx):
    ctx.status("fit_native_readouts")
    g2 = read(results("G2") / "G4_HANDOFF.json")
    g3 = read(results("G3") / "G4_HANDOFF.json")
    for reference in (g2["basis_bank"],g3["bank"]):
        if digest(reference["path"])!=reference["sha256"]:
            raise ValueError(f"Changed steering basis or vector: {reference['path']}")
    source = {c:cached_jobs("G1","core",c,"M") for c in "TSO"}
    with np.load(g2["basis_bank"]["path"],allow_pickle=False) as value:
        bases = {key:value[key] for key in (g2["basis_name"], *g2["random_basis_names"])}
    use_basis = g2["decision"] in ("pass","weak_pass")
    fit_groups = _groups(ctx,ctx.fit)
    signals, params, families, diagnostics = {},{},{},{}
    columns = {h:i for i,h in enumerate(ctx.union)}
    def family(name, roster, base=None, cutoff=None):
        views = [capture_matrix(source[c],ctx.fit,"q",cols=[columns[h] for h in roster]).
                 reshape(len(ctx.fit),-1).astype(np.float32) for c in "TSO"]
        all_weights, dist = _query_family(*views,fit_groups,base)
        families[name] = {}
        diagnostics[name] = dist
        for beta,(w,b) in all_weights.items():
            label = f"{name}_beta_{beta:g}"
            params[label+"_w"],params[label+"_b"] = w,b
            signals[label] = {"kind":"query","heads":roster}
            if cutoff is not None:
                signals[label]["cutoff"] = cutoff
            families[name][beta] = label
    top_basis = bases[g2["basis_name"]] if use_basis else None
    family("query",ctx.top["T"],top_basis)
    for i,key in enumerate(g2["random_basis_names"],1):
        family(f"random_{i:02d}",g2["control_basis_rosters"][key],bases[key] if use_basis else None)
    early_names = []
    for cutoff in CUTOFFS:
        heads = [h for h in ctx.top["T"] if component_location(h)[0] <= cutoff]
        if not heads or len(heads)==len(ctx.top["T"]):
            continue
        basis = None
        if top_basis is not None:
            select = [i for h in heads for i in range(ctx.top["T"].index(h)*WIDTH,(ctx.top["T"].index(h)+1)*WIDTH)]
            basis = np.linalg.qr(top_basis[select],mode="reduced")[0]
        name = f"early_{cutoff}"
        family(name,heads,basis,cutoff)
        early_names.append(name)
    first = min(ctx.rin_layers)
    residual_layer = max(0,first-1)
    residual = [capture_matrix(source[c],ctx.fit,"residual",cols=[residual_layer]).
                 reshape(len(ctx.fit),-1).astype(np.float32) for c in "TSO"]
    for name in ("residual","cast"):
        if name=="residual":
            w,b = model_weights(fitted_linear(residual[:2],fit_groups))
        else:
            w = (residual[0]-residual[1]).mean(0)
            w /= max(np.linalg.norm(w),1e-12)
            b = np.asarray(0,dtype=np.float32)
        params[name+"_w"],params[name+"_b"] = w,b
        signals[name] = {"kind":name}
    logits_jobs = _capture_jobs(ctx,"fit_logits",{(c,"M"):ctx.fit for c in "TS"},
                               roster=ctx.top["T"], logits=True)
    params["logits_w"],params["logits_b"] = _fit_full_logits(logits_jobs)
    signals.update({name:{"kind":name} for name in ("logits","entropy","maxprob")})
    bank = materialize(ctx.folder,"READOUT_PARAMETERS",params)
    readout = {"prompt":"M","basis_used":use_basis,"residual_layer":residual_layer,
               "residual_layer_rule":"embeddings at L0 input, no earlier block exists" if first==0 else
               "last-position input residual at the layer immediately before earliest selected head layer",
               "readouts":file_ref(bank),"fit_qids":ctx.fit,"signals":signals,"cosines":diagnostics,
               "calibration_qids":ctx.cal,"g2":file_ref(results("G2")/"G4_HANDOFF.json"),
               "g3":file_ref(results("G3")/"G4_HANDOFF.json")}
    seal(ctx.folder/"READOUT.json",readout)
    if first==0:
        print("G4 baseline reads the OneVision embedding residual at L0 input. Layer 0 has selected heads.",flush=True)
    ctx.status("calibration_gates")
    cal_ids=dict.fromkeys("TSO",ctx.cal)
    score_jobs=ctx.run_jobs("calibration_scores",_g4_jobs(ctx,"calibration_scores",readout,g3,{},signals,cal_ids,
                                                      score_only=True))
    scenario = [(c,q) for c in "TSO" for q in ctx.cal]
    labels = np.asarray([c for c,q in scenario])
    queries = {(r["condition"],r["question_id"]):r["scores"] for r in table(score_jobs)}
    sc = {k:np.array([queries[c,q][k] for c,q in scenario],np.float64) for k in signals}
    beta_rows= {}
    selected = {}
    for name, pool in families.items():
        operating = [{**operating_point(sc[k],labels),"beta":beta,"signal":k} for beta,k in pool.items()]
        if name in early_names:
            use = next(row for row in operating if row["beta"]==beta_rows["query"]["chosen"]["beta"])
        else:
            options=[row for row in operating if row["feasible"]] or operating
            use = min(options,key=lambda row:(row["fpr_O"],row["fpr_S"],row["beta"]))
        beta_rows[name] = {"chosen":use,"candidates":operating}
        selected[name] = use["signal"]
    selected.update({"query_beta0":families["query"][0.],"query_beta1":families["query"][1.],
                     **dict(zip(("residual","cast","logits","entropy","maxprob"),("residual","cast","logits","entropy","maxprob")))})
    ctx.status("calibration_actual_full_writes")
    cal_jobs = ctx.run_jobs("calibration_generation",_g4_jobs(ctx,"calibration_generation",readout,g3,{},
                   {},cal_ids,calibration_generate=True))
    rule,_=__import__("g_common").rule_setup(ctx.gold)
    def rule_scored(table):
        for row in table:
            beh,correct=rule(ctx.gold[row["question_id"]],row)
            yield {**row,"rule_behavior":beh,"rule_gold":correct}
    calibr= index_arms(rule_scored(table(cal_jobs)))
    baseline=np.array([utility(calibr[c,"native"][q],c) for c,q in scenario])
    changed=np.array([utility(calibr[c,g3["primary_write"]][q],c) for c,q in scenario]) - baseline
    gates={}
    for k,name in selected.items():
        scores = sc[name]
        soft = soft_calibrate(scores,(labels=="T").astype(float))
        threshold,_,er = _all_thresholds(scores,changed,baseline.mean())
        j=max(range(len(er)),key=lambda i:(er[i],threshold[i]))
        point=operating_point(scores,labels)
        gates[k]={**soft,"source":name,"operating_point":point,
                  "thresholds":{"hard":point["threshold"],"hard_recall90":_hard_cut(scores[labels=="T"],.90),
                                "hard_er1":float(threshold[j])},
                  "heldout_forms":["soft","hard"]}
        if k in early_names:
            gates[k]["cutoff"]=signals[name]["cutoff"]
    output_params={}
    held_signal={}
    for name,spec in gates.items():
        key=spec["source"]
        if key+"_w" in params:
            output_params[name+"_w"]=params[key+"_w"]
            output_params[name+"_b"]=params[key+"_b"]
        held_signal[name]=signals[key]
    new_bank=materialize(ctx.folder,"FROZEN_GATE_PARAMETERS",output_params)
    ro={**readout,"readouts":file_ref(new_bank)}
    early_best=None
    early_performance={}
    if early_names:
        early_scope="same_fixed_vector" if g3["primary_write"]=="fixed" else "same_native_R1_cache"
        early = {k:gates[k] for k in early_names}
        early_jobs=ctx.run_jobs("calibration_single_pass",_g4_jobs(ctx,"calibration_single_pass",ro,g3,{}, {},
                              cal_ids,early=early))
        outputs=index_arms(rule_scored(table(early_jobs)))
        early_performance={k:float(np.mean([utility(outputs[c,k][q],c) for c,q in scenario])) for k in early_names}
        early_best=max(early_names,key=lambda k:(early_performance[k],-gates[k]["cutoff"]))
    else:
        early_scope="no_registered_cutoff_has_both_read_and_write_heads"
    frozen={"betas":beta_rows,"gates":gates,"heldout_single_pass":early_best,
            "single_pass_scope":early_scope,"single_pass_calibration_ER1":early_performance,
            "fit_readout":file_ref(ctx.folder/"READOUT.json"),"calibration_generated":file_ref(
                ctx.folder/"dispatch/calibration_generation/COMPLETE.json"), "selected_weights":file_ref(new_bank)}
    seal(ctx.folder/"GATES_CALIBRATION.json",frozen)
    ctx.status("heldout_once")
    ids={"T":ctx.main+ctx.no_sham,"S":ctx.main,"O":ctx.main+ctx.no_sham,"X":ctx.holdout}
    seal(ctx.folder/"HOLDOUT_FREEZE.json", {"gates":file_ref(ctx.folder/"GATES_CALIBRATION.json"),
         "qids":ids,"primary_write":g3["primary_write"],"scope_implementation":file_ref(SOURCE / "PAPER/跨模型复现执行手册.md"),
         "excluded":["uniform_gray", "VizWiz", "G5", "local_grey_fill"]})
    active={name:{**spec,"forms":spec["heldout_forms"]} for name,spec in gates.items() if name not in early_names}
    jobs=ctx.run_jobs("heldout",_g4_jobs(ctx,"heldout",ro,g3,{}, {k:held_signal[k] for k in active},ids,gates=active))
    if early_best:
        jobs+=ctx.run_jobs("heldout_single_pass",_g4_jobs(ctx,"heldout_single_pass",ro,g3,{}, {},ids,early={early_best:gates[early_best]}))
    scored=ctx.score("heldout",table(jobs))
    ix=index_arms(lines(scored))
    main_ids={**dict.fromkeys("TSO",ctx.main),"X": ctx.holdout}
    behavior=behavior_summary(ix,main_ids,ctx.req)
    names=list(behavior["T"])
    primary="query_soft"
    scenario=[(c,q) for c in "TSO" for q in ctx.main]
    operating={}
    effect={}
    risk={}
    comparisons={}
    pvalues={}
    groups=_groups(ctx,ctx.main)
    controls={name:[name] for name in ("cache","fixed","residual_soft","cast_soft","logits_soft",
                                           "entropy_soft","maxprob_soft")}
    random_set = [name for name in names if name.startswith("random_") and name.endswith("_soft")]
    if random_set:
        controls["random_soft_mean"] = random_set
    random_rank = {}
    for variant in ("query","query_beta0","query_beta1"):
        control=ix["T",variant+"_soft"]
        record={}
        threshold = gates[variant]["thresholds"]["hard"]
        record["hard"]={c:float(np.mean([ix[c,variant+"_hard"][q]["gate_strength"]>0. for q in ctx.main]))
                        for c in "TSO"}
        name=variant+"_soft"
        row=np.array([[ix[c,name][q]["gate_score"] for q in ctx.main] for c in "TSO"])
        record["AUROC_T_S"]=auc_metrics(row[0],row[1],groups,intervals=True)
        record["AUROC_T_O"]=auc_metrics(row[0],row[2],groups)
        operating[variant]=record
    for mode in ("rule","semantic"):
        effect[mode],risk[mode]={},{}
        mixed={}
        risk_data = {}
        for arm in names:
            val=np.array([[utility(ix[c,arm][q],c,1,mode) for q in ctx.main] for c in "TSO"])
            val10=np.array([[utility(ix[c,arm][q],c,10,mode) for q in ctx.main] for c in "TSO"])
            co=np.array([ix[c,arm][q]["p_first_token"] for c,q in scenario])
            covered=np.array([ix[c,arm][q][mode+"_behavior"]=="ASSERTION" for c,q in scenario])
            bad=val.reshape(-1)<0
            risk[mode][arm]=_risk(co,covered,bad)
            risk_data[arm]=(co,covered,bad)
            mixed[arm]=val
            effect[mode][arm]={"ER1":float(val.mean()),"ER10":float(val10.mean()),
                               "AURC":risk[mode][arm]["normalized_AURC"]}
        random_rank[mode] = None
        if random_set:
            effect[mode]["random_soft_mean"] = {
                key: float(np.mean([effect[mode][a][key] for a in random_set]))
                if all(effect[mode][a][key] is not None for a in random_set) else None
                for key in ("ER1", "ER10", "AURC")
            }
            random_rank[mode] = rank_p(effect[mode][primary]["ER1"], [effect[mode][a]["ER1"] for a in random_set])
        aurc_draws = _paired_aurc_bootstrap(risk_data,controls,groups,primary) if mode=="rule" else {}
        for method, members in controls.items():
            key=f"{mode}/ER1/{method}"
            change=(mixed[primary]-np.mean([mixed[a] for a in members],axis=0)).mean(0)
            e=_cluster_bootstrap_change(change,groups)
            comparisons[key]=e
            pvalues[key]=e["p_value"]
            if method in aurc_draws:
                key=f"{mode}/AURC/{method}"
                comparisons[key]=aurc_draws[method]
                pvalues[key]=comparisons[key]["p_value"]
    for m in ("rule","semantic"):
        adjusted=holm({k:p for k,p in pvalues.items() if k.startswith(m+"/")})
        for k,p in adjusted.items():
            comparisons[k]["holm_p"]=p
    t,o=behavior["T"],behavior["O"]
    sem="semantic_mirage"
    cost=o[primary]["rule_accuracy"]-o["native"]["rule_accuracy"]
    effects={}
    for kind in ("rule","semantic"):
        metric=kind+"_mirage"
        baseline=t["native"][metric]
        den=baseline-t["cache"][metric]
        reduction=baseline-t[primary][metric]
        effects[kind]={"T_mirage_reduction":reduction,"cache_reduction":den,
                       "relative_to_cache":reduction/den if den>0 else None}
    rule_retention=effects["rule"]["relative_to_cache"]
    outcome={"MIRAGE":effects,"O_rule_accuracy_change":cost,
             "passes_all":bool(random_set and rule_retention is not None and rule_retention>=.8 and cost>=-.02 and
                    all(row["mean"] is not None and row["mean"]>0 and row["holm_p"]<.05
                        for key,row in comparisons.items() if key.startswith("rule/")))}
    gate_trace={}
    for arm in ("native",primary,"query_beta0_soft","query_beta1_soft"):
        gate_trace[arm]={}
        for c in "TSO":
            s=np.asarray([ix[c,primary if arm=="native" else arm][q]["gate_strength"] for q in ctx.main])
            a=np.asarray([ix[c,arm][q]["attention_none"] for q in ctx.main])[:,:,-1].mean(1)
            original=np.asarray([ix[c,"native"][q]["attention_none"] for q in ctx.main])[:,:,-1].mean(1)
            delta=a-original
            rho=float(spearmanr(s,delta).statistic) if np.std(s) and np.std(delta) else None
            gate_trace[arm][c]={"mean_attention_format_none":float(a.mean()),
                                "mean_change_vs_native":float(delta.mean()),"spearman_gate_attention_change":rho}
    samples={}
    threshold=gates["query"]["thresholds"]["hard"]
    for c in "TSO":
        candidates=[q for q in ctx.main if (ix[c,primary][q]["gate_score"]>threshold)!=(c=="T")]
        rng=np.random.default_rng(SEED)
        samples[c]=[{"qid":str(q),"target_area_fraction":ctx.req[q]["target_area_fraction"],
                     "property":ctx.req[q]["property"],"native_response":ix[c,"native"][q]["response"],
                     "score":ix[c,primary][q]["gate_score"]} for q in rng.permutation(candidates)[:50]]
    primary_v = np.array([ix[c,primary][q]["gate_score"] for c,q in scenario])
    beta0 = np.array([ix[c,"query_beta0_soft"][q]["gate_score"] for c,q in scenario])
    # Threshold trade-offs use actual full-dose generations paired with
    # the native responses, exactly as the calibration ER1 threshold does.
    tradeoff={}
    for mode in ("rule","semantic"):
        native_x=np.array([utility(ix[c,"native"][q],c,1,mode) for c,q in scenario])
        full_x=np.array([utility(ix[c,g3["primary_write"]][q],c,1,mode) for c,q in scenario])
        threshold,coverage,y=_all_thresholds(primary_v,full_x-native_x,native_x.mean())
        tradeoff[mode]=np.c_[threshold,coverage,y].tolist()
    attrs={}
    areas=np.quantile([ctx.req[q]["target_area_fraction"] for q in ctx.fit],[.2,.4,.6,.8])
    for tag, selected_ids in {**{p:[q for q in ctx.main if ctx.req[q]["property"]==p]
                                   for p in {ctx.req[q]["property"] for q in ctx.main}},
                              **{f"area_{i+1}":[q for q in ctx.main if np.searchsorted(areas,ctx.req[q]["target_area_fraction"],side="right")==i]
                                 for i in range(5)}}.items():
        if selected_ids:
            attrs[tag]=behavior_summary({k:v for k,v in ix.items() if k[0] in "TSO" and k[1] in (primary,"native","cache")},
                                         dict.fromkeys("TSO",selected_ids),ctx.req)
    beta1 = np.array([ix[c,"query_beta1_soft"][q]["gate_score"] for c,q in scenario])
    def compare_gate_scores(candidate, threshold):
        return {"spearman":float(spearmanr(candidate,beta0).statistic) if np.std(candidate) and np.std(beta0) else None,
                "flip_count":int(np.count_nonzero((candidate>threshold)!=
                                                 (beta0>gates["query_beta0"]["thresholds"]["hard"])))}
    summary={"outcome":outcome,"operating_points":operating,"behavior":behavior,"effective_reliability":effect,
             "comparison_95_cluster_and_holm":comparisons,"random_ER1_rank_p":random_rank,
             "orthogonalized_vs_raw_score":{"selected_beta":beta_rows["query"]["chosen"]["beta"],
                 "selected_vs_beta0":compare_gate_scores(primary_v,gates["query"]["thresholds"]["hard"]),
                 "beta1_vs_beta0":compare_gate_scores(beta1,gates["query_beta1"]["thresholds"]["hard"]),
                 "standardized_weight_cosines":diagnostics["query"]["beta0_to_beta"]},
             "error_samples":samples,"attention_checks":gate_trace,"risk_curves":risk,"hard_query_threshold_curves":tradeoff,
             "subgroups":attrs,"heldout_sensitivity":ctx.sensitivity(ix,main_ids),
             "no_sham_T_O":behavior_summary({k:v for k,v in ix.items() if k[0] in "TO"},
                                              dict.fromkeys("TO",ctx.no_sham),ctx.req),
             "scored":file_ref(scored)}
    write_report(ctx.folder,"G4｜目标证据门控的双遍注意力头写入",summary,
         [("方法","T MIRAGE","S 准确率","O 准确率","混合集 ER1"), *[
            (k,f"{behavior['T'][k][sem]:.2%}",f"{behavior['S'][k]['rule_accuracy']:.2%}",
             f"{behavior['O'][k]['rule_accuracy']:.2%}",f"{effect['rule'][k]['ER1']:.3f}")
            for k in ("native","cache","fixed","query_soft","query_beta0_soft","residual_soft","cast_soft","logits_soft","oracle")]])


def _bootstrap_report(point, draws):
    draws=np.asarray(draws,dtype=float)
    values=draws[np.isfinite(draws)]
    if not len(values) or not np.isfinite(point):
        return {"mean":None,"ci95_low":None,"ci95_high":None,"p_value":1.,"valid_draws":len(values)}
    low,high=np.quantile(values,[.025,.975])
    p=min(1.,2.*(1+min(np.count_nonzero(values<=0),np.count_nonzero(values>=0)))/(1+len(values)))
    return {"mean":float(point),"ci95_low":float(low),"ci95_high":float(high),"p_value":float(p),"valid_draws":len(values)}


def _cluster_draws(groups):
    unique,index=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(SEED)
    for i in range(0,9999,64):
        draws=rng.integers(len(unique),size=(min(64,9999-i),len(unique)))
        yield np.stack([np.bincount(row,minlength=len(unique)) for row in draws]).astype(np.int32)[:,index]


def _cluster_bootstrap_change(values, groups):
    draws=[(w*values).sum(1)/w.sum(1) for w in _cluster_draws(groups)]
    return _bootstrap_report(values.mean(),np.concatenate(draws))


def _weighted_aurc(inputs, n):
    confidence,covered,bad=inputs
    order=np.flatnonzero(covered)
    order=order[np.argsort(-confidence[order],kind="stable")]
    scores=confidence[order]
    boundaries=np.flatnonzero(np.r_[np.diff(scores)!=0,True]) if len(scores) else np.array([],dtype=int)
    def evaluate(weights):
        if not len(order):
            return np.full(len(weights),np.nan)
        w=weights[:,order%n]
        count=np.cumsum(w,axis=1)[:,boundaries]
        errors=np.cumsum(w*bad[order],axis=1)[:,boundaries]
        risk=np.divide(errors,count,out=np.zeros_like(count,dtype=float),where=count!=0)
        inc=np.diff(count,axis=1,prepend=0)
        return np.divide((risk*inc).sum(1),count[:,-1],out=np.full(len(weights),np.nan),where=count[:,-1]!=0)
    return evaluate


def _paired_aurc_bootstrap(inputs, contrasts, groups, primary):
    assess={key:_weighted_aurc(inputs[key],len(groups)) for key in {primary,*chain.from_iterable(contrasts.values())}}
    changes={key:[] for key in contrasts}
    def collect(weights):
        return {key:value(weights) for key,value in assess.items()}
    for weights in _cluster_draws(groups):
        values=collect(weights)
        for key,pool in contrasts.items():
            changes[key].extend(np.mean([values[name] for name in pool],axis=0)-values[primary])
    point=collect(np.ones((1,len(groups)),dtype=np.int32))
    return {key:_bootstrap_report(np.mean([point[arm][0] for arm in pool])-point[primary][0],changes[key])
             for key,pool in contrasts.items()}
