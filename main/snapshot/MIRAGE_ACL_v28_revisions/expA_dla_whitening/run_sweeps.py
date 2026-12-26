"""Fit exact-coordinate sweeps on frozen caches, then optionally steer on GPU 0."""
import argparse
import os
import sys
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from audit_cached import BASE, OUT, interval, read, write

SUPP = BASE / "MIRAGE_ACL_supp_v25"
P0 = BASE / "MIRAGE_ACL_supp_v25_P0"
for path in (BASE / "MIRAGE_ACL_main_push_supplements/scripts",
             SUPP / "scripts", BASE / "MIRAGE_ACL_supp_v26_W2W3/scripts",
             BASE / "MIRAGE_ACL_rebuttal_W123"):
    sys.path.insert(0, str(path))
from common import FORMAL, load_frozen_manifest, load_model_stack, read_jsonl, write_jsonl
from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params
from v25_rules import classify_gqa_rule

MODELS = {"qwen3vl": (4, 21), "gemma3_4b": (3, 17)}
COV_GRID = (1e-4, 1e-2, 1e-1, 1., 10., 1e2, 1e4, 1e6, "inf")
LR_GRID = (1e-4, 1e-2, 1., 1e2, 1e4, 1e6, 1e9, 1e12, "inf")
STEER_LR = {1e-4, 1., 1e4, 1e9, "inf"}


def unit(v):
    norm = np.linalg.norm(v)
    assert norm > 0
    return v / norm


def load_cached(model, manifest):
    ns, layer = MODELS[model]
    assert layer == manifest["decoder_layer"]
    e1 = SUPP / "E1_bridge"
    e7 = SUPP / "E7_probe_generalization/shards" / model
    e7_keys = ("tr_T_ORIG", "tr_O_ORIG", "vva")
    e7_parts = {k: [] for k in e7_keys}
    tr_qids, vw_y = [], []
    for i in range(ns):
        meta = read(e7 / f"shard_{i}_of_{ns}.done.json")
        tr_qids.extend(meta["my_tr"])
        vw_y.extend(meta["my_vva_y"])
        with np.load(e7 / f"s{i}/L{layer:02d}.npz", allow_pickle=False) as arr:
            for k in e7_keys:
                e7_parts[k].append(arr[k].astype(np.float64))
    assert len(tr_qids) == len(set(tr_qids)) == 8000
    tr_t, tr_o, vw = [np.concatenate(e7_parts[k]) for k in e7_keys]
    assert len(vw_y) == len(vw) == 1000

    shared, _, v, mu_z, sd_z = reconstruct_exact_switch_params(model, manifest)
    heads = read(e1 / f"head_sets_{model}.json")
    columns = [heads["union_heads"].index(h) for h in shared]
    views = [(prompt, view) for prompt in ("ORIG", "AUDIT") for view in "TOS"]
    x_parts, z_parts = ({key: [] for key in views} for _ in range(2))
    qids = []
    for i in range(ns):
        path = e1 / "shards" / model / f"shard_{i}_of_{ns}_e1.npz"
        with np.load(path, allow_pickle=False) as arr:
            qids.extend(arr["my_hold"].tolist())
            for prompt, view in views:
                x_parts[prompt, view].append(arr[f"hold_{view}_{prompt}_probe"].astype(np.float64))
                wo = arr[f"hold_{view}_{prompt}_wo"][:, columns].astype(np.float32)
                z_parts[prompt, view].append(np.einsum("bkd,kd->b", wo - mu_z[None], v) / sd_z)
    assert len(qids) == len(set(qids)) == 2000
    assert set(qids) == set(manifest["cfg"]["holdout_qids"]) and not set(qids) & set(tr_qids)
    order = np.argsort(qids)
    qids = np.asarray(qids)[order]
    x = {k: np.concatenate(parts)[order] for k, parts in x_parts.items()}
    z = {k: np.concatenate(parts)[order].astype(float) for k, parts in z_parts.items()}
    assert all(np.isfinite(a).all() for a in (tr_t, tr_o, vw, *x.values(), *z.values()))
    behaviors = {}
    native = manifest["root"] / "results"
    sham = native / "NativeSExpanded/scored.jsonl"
    if not sham.is_file():
        sham = sham.with_name("SCORED.jsonl")
    for view, path in (("T", native / "Native/scored.jsonl"), ("S", sham)):
        cached = {r["question_id"]: r["semantic_behavior"] for r in read_jsonl(path)
                  if r["arm"] == "M" and r["condition"] == view}
        behaviors[view] = np.array([cached[q] == "MIRAGE" for q in qids])
    return tr_t, tr_o, vw, np.array(vw_y, dtype=bool), x, z, qids, behaviors


def bootstrap_weights(groups):
    rng = np.random.default_rng(0)
    membership = np.unique(groups, return_inverse=True)[1]
    n = membership.max() + 1
    counts = [np.bincount(idx, minlength=n) for idx in rng.integers(n, size=(2000, n))]
    return np.vstack([np.ones(n), counts])[:, membership]


def auc_values(scores, labels, positions, weights):
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    labels = labels[order]
    values = []
    for chunk in np.array_split(weights, 32):
        w = chunk[:, positions[order]]
        p = np.add.reduceat(w * labels, starts, axis=1)
        n = np.add.reduceat(w * ~labels, starts, axis=1)
        values.extend((p * (np.cumsum(n, axis=1) - .5*n)).sum(1) / (p.sum(1)*n.sum(1)))
    return np.asarray(values)


def r2_values(scores, target, weights):
    # All three views of a question receive the same resampling weight.
    x, z = scores - scores.mean(), target - target.mean()
    moments = np.column_stack([a.sum(axis=0) for a in (x, z, x*x, z*z, x*z)])
    means = (weights @ moments) / (len(x) * weights.sum(axis=1, keepdims=True))
    mx, mz, xx, zz, xz = means.T
    return (xz - mx*mz)**2 / ((xx - mx**2) * (zz - mz**2))


def fit_lr(x, labels, eig, basis, penalty):
    """Minimize sum BCE + lambda/2 ||w||² using an invertible numerical preconditioner."""
    n, d = x.shape
    strength = penalty / n
    scale = 1. / np.sqrt(np.maximum(eig, 0.) * .25 + strength)
    transform = basis * scale
    ones_at_half = .5 - labels

    def loss_grad(params):
        w = transform @ params[:d]
        b = 2 * params[d]
        eta = x @ w + b
        # BCE-minus-log(2), evaluated stably around zero for strong penalties.
        loss = (np.logaddexp(eta / 2, -eta / 2) - np.log(2)).mean()
        loss += (ones_at_half @ eta) / n + .5 * strength * (w @ w)
        res = expit(eta) - labels
        grad_w = (x.T @ res) / n + strength * w
        return loss, np.r_[transform.T @ grad_w, 2 * res.mean()]

    initial = np.zeros(d + 1)
    initial_grad = np.linalg.norm(loss_grad(initial)[1])
    result = minimize(loss_grad, initial, method="L-BFGS-B", jac=True,
                      options={"maxiter": 900, "gtol": min(1e-10, initial_grad * 1e-9),
                               "ftol": 1e-16, "maxls": 60})
    relative_grad = np.linalg.norm(result.jac) / initial_grad
    if relative_grad > 7e-5:
        raise RuntimeError(f"LR stalled for lambda={penalty}: relative gradient {relative_grad}, {result.message}")
    return transform @ result.x[:d], {
        "optimizer_message": str(result.message), "iterations": int(result.nit),
        "relative_preconditioned_gradient_l2": float(relative_grad), "intercept": float(2 * result.x[d]),
    }


def cached(model):
    manifest = load_frozen_manifest(model)
    t, o, vw, vy, x, z, qids, asserted = load_cached(model, manifest)
    n, width = t.shape
    mt, mo = t.mean(axis=0), o.mean(axis=0)
    delta = mt - mo
    md = unit(delta)
    e3 = torch.load(SUPP / "E3_residual_steering" / f"directions_{model}.pt",
                    map_location="cpu", weights_only=False)
    e3_dir = unit(e3["d_md"].double().numpy())
    with np.load(manifest["probe_npz"]) as pm:
        probe = unit(pm["weights"].astype(float) / pm["scale"])
    tr = np.concatenate((t - (mt + mo) / 2, o - (mt + mo) / 2))
    labels = np.r_[np.ones(n), np.zeros(n)]
    cov = ((t - mt).T @ (t - mt) + (o - mo).T @ (o - mo)) / (2 * n - 2)
    ce, cb = eigh(cov, check_finite=False)
    assert ce[0] > 0, "Pooled covariance singular or numerically indefinite; inverse endpoint undefined"
    tr_scale = float(np.trace(cov) / width)
    marginal = tr.T @ tr / len(tr)
    scale = np.sqrt(np.diag(marginal))
    assert np.all(scale > 0)
    weights = bootstrap_weights(qids)
    vweights = bootstrap_weights(np.arange(len(vy)))
    t_idx, s_idx = (np.flatnonzero(asserted[view]) for view in "TS")
    gidx = np.r_[t_idx, s_idx]
    gy = np.repeat([True, False], [len(t_idx), len(s_idx)])
    gqa = np.concatenate([x["ORIG", "T"][t_idx], x["ORIG", "S"][s_idx]])
    zmat = {p: np.stack([z[p, v] for v in "TOS"]) for p in ("ORIG", "AUDIT")}
    xmat = {p: np.concatenate([x[p, v] for v in "TOS"]) for p in zmat}
    directions = {}
    p01 = read(P0 / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][model]
    result = {"model": model, "layer": manifest["decoder_layer"], "n_train_pairs": n, "width": width,
              "classes": "T/ORIG positive, O/ORIG negative, equal weights (frozen E3 MD definition)",
              "n_gqa_asserted_T": len(t_idx), "n_gqa_asserted_S": len(s_idx), "n_vizwiz": len(vy),
              "n_gqa_questions": len(qids), "n_r2_items_per_prompt": 3 * len(qids),
              "trace_over_d": tr_scale, "smallest_covariance_eigenvalue": float(ce[0]),
              "largest_covariance_eigenvalue": float(ce[-1]), "delta_mu_norm": float(np.linalg.norm(delta)),
              "cos_e7_md_with_frozen_e3_md": float(md @ e3_dir),
              "steering_target_norm": 4 * float(p01["geometry"]["delta_md"]),
              "bootstrap": "2000 percentile replicates, seed 0; fixed directions; paired GQA question across views",
              "covariance": [], "raw_lr": [], "standardized_lr": []}

    def evaluate(name, raw, for_live):
        if for_live:
            directions[name] = raw
        projected = {p: (a @ raw).reshape(3, len(qids)) for p, a in xmat.items()}
        return {"name": name, "steer_requested": for_live,
                "cos_raw_md": float(raw @ md), "cos_raw_probe_raw": float(raw @ probe),
                "gqa_b_asserted_auroc": interval(auc_values(gqa @ raw, gy, gidx, weights)),
                "vizwiz_auroc": interval(auc_values(vw @ raw, vy, np.arange(len(vy)), vweights)),
                **{f"r2_z_{p}": interval(r2_values(projected[p], zmat[p], weights)) for p in zmat}}

    in_basis = cb.T @ delta
    # Include the measured inverse-covariance endpoint in addition to the requested grid.
    for alpha in (0., *COV_GRID):
        raw = md if alpha == "inf" else unit(cb @ (in_basis / (ce + alpha * tr_scale)))
        row = evaluate(f"cov_{alpha}", raw, alpha != 0)
        row.update(alpha_trace_units=alpha, alpha_raw=alpha if alpha == "inf" else alpha * tr_scale)
        result["covariance"].append(row)

    for mode, sd in (("raw_lr", np.ones(width)), ("standardized_lr", scale)):
        eig, basis = eigh(marginal / sd[:, None] / sd[None, :], check_finite=False)
        design = np.ascontiguousarray(tr / sd)
        limit = unit(delta / sd)
        raw_limit = unit(delta / sd**2)
        for penalty in LR_GRID:
            if penalty == "inf":
                direction, opt = limit, None
            else:
                w, opt = fit_lr(design, labels, eig, basis, penalty)
                direction = unit(w)
            raw = unit(direction / sd)
            row = evaluate(f"{mode}_{penalty}", raw, penalty in STEER_LR)
            row.update(penalty_sum_bce=penalty, optimizer=opt,
                       cos_coordinate_with_limit=float(direction @ limit),
                       cos_raw_with_raw_limit=float(raw @ raw_limit))
            result[mode].append(row)
            print(model, mode, penalty, row["cos_raw_md"], flush=True)
    np.savez(OUT / f"vectors_{model}.npz", **directions)
    write(OUT / f"a2_cached_{model}.json", result)


def live(model, batch_size):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("CUDA GPU 0 is unavailable")
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = "91268055040"
    memory_limit = min(80_000_000_000, int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"]))
    memory_fraction = min(1.0, memory_limit / torch.cuda.get_device_properties(0).total_memory)
    set_fraction = torch.cuda.set_per_process_memory_fraction
    set_fraction(memory_fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    manifest = load_frozen_manifest(model)
    cfg, layer = manifest["cfg"], manifest["decoder_layer"]
    stats = read(OUT / f"a2_cached_{model}.json")
    p01 = read(P0 / "P0_1_dprobe_normmatched/SUMMARY.json")["models"][model]
    qids = sorted(p01.get("sample_qids") or cfg["holdout_qids"])[:500]
    assert len(set(qids)) == len(qids) == 500
    req = {r["question_id"]: r for r in read_jsonl(
        FORMAL / "gqa_grounded_attribute_boxes_20261125/sham_expanded_20261204/REQUESTS.jsonl")}
    if model == "qwen3vl":
        qids.sort(key=lambda q: int(np.prod(req[q].get("image_grid_thw", [1, 20, 20]))))
    shared, hpl, v, m, sd_z = reconstruct_exact_switch_params(model, manifest)
    sh_layers, sh_heads = zip(*(divmod(h, hpl) for h in shared))
    _, _, adapter, _ = load_model_stack(model)
    def cap_adapter_fraction(fraction, device=None):
        set_fraction(min(fraction, memory_fraction), device)

    with patch.object(torch.cuda, "set_per_process_memory_fraction", cap_adapter_fraction):
        engine = adapter.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                                          cfg["decoder"]["attention_backend"])
    patch_qwen_conv3d_to_linear(engine.model)
    none = next(ids[0] for s in ("None", " None") if len(ids := engine.tokenizer.encode(s, add_special_tokens=False)) == 1)
    try:
        with np.load(OUT / f"vectors_{model}.npz", allow_pickle=False) as vectors:
            # The two raw-MD limits are the same mathematical intervention.
            assert np.allclose(vectors["raw_lr_inf"], vectors["cov_inf"], rtol=1e-14, atol=1e-14)
            conditions = ["baseline", *[k for k in vectors.files if k != "raw_lr_inf"]]
            for condition in conditions:
                dest = OUT / f"live_{model}_{condition}.jsonl"
                if dest.is_file():
                    rows = read_jsonl(dest)
                    assert [r["question_id"] for r in rows] == qids
                    continue
                steered = None if condition == "baseline" else torch.from_numpy(
                    (vectors[condition] * stats["steering_target_norm"]).astype(np.float32))
                rows = []
                for start in range(0, len(qids), batch_size):
                    ids = qids[start:start + batch_size]
                    batch = [{"question": req[q]["question"], "image_path": req[q]["paths"]["T"]} for q in ids]
                    enc = engine.encode(batch, cfg["prompts"]["M"], "image")
                    mask = enc["attention_mask"].bool()
                    last = torch.where(mask, torch.arange(mask.shape[1], device=mask.device), -1).amax(dim=1)
                    bidx = torch.arange(len(ids), device=mask.device)
                    done = False

                    def steer(_module, _args, output):
                        nonlocal done
                        h = output[0] if isinstance(output, tuple) else output
                        if done or h.shape[1] != mask.shape[1]:
                            return output
                        done = True
                        h = h.clone()
                        h[bidx.to(h.device), last.to(h.device)] += steered.to(h)
                        return (h, *output[1:]) if isinstance(output, tuple) else h

                    handle = None if steered is None else engine.layers[layer].register_forward_hook(steer)
                    try:
                        with torch.inference_mode():
                            gens, heads, logits, _ = engine.generate(enc, capture=True, audit=True,
                                                                     cap=16, measure=False)
                        assert steered is None or done
                    finally:
                        if handle is not None:
                            handle.remove()
                    z = np.einsum("bkd,kd->b", heads[:, sh_layers, sh_heads].float().cpu().numpy() - m, v) / sd_z
                    logits = logits.float().cpu().clone()
                    ln = logits[:, none].clone()
                    logits[:, none] = -torch.inf
                    mdyn = (ln - logits.max(1).values).tolist()
                    if start == 0:
                        print(model, condition, "first batch logged", flush=True)
                    for q, g, zz, margin in zip(ids, gens, z, mdyn, strict=True):
                        rule = classify_gqa_rule(g["response"], g["finish_reason"], req[q]["property"], "")
                        rows.append({"model_key": model, "steer_name": condition, "question_id": q,
                                     "condition": "T", "question": req[q]["question"], "property": req[q]["property"],
                                     "response": g["response"], "finish_reason": g["finish_reason"],
                                     "rule_behavior": rule["rule_behavior"], "z": float(zz), "m_dyn": margin})
                temp = dest.with_suffix(".tmp")
                write_jsonl(temp, rows)
                temp.replace(dest)
                print(model, condition, "complete", flush=True)
    finally:
        engine.close()
        peak = {"allocated_bytes": torch.cuda.max_memory_allocated(0),
                "reserved_bytes": torch.cuda.max_memory_reserved(0)}
        write(OUT / f"peak_{model}.json", peak)
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["cached", "live"])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    with threadpool_limits(limits=5):
        if args.phase == "cached":
            cached(args.model)
        else:
            live(args.model, args.batch_size)


if __name__ == "__main__":
    main()
