"""Re-estimate the shared-head score and apply it to frozen probe scores."""
import json
import numpy as np
from safetensors import safe_open
from capture import OUT, replay, load_frozen_manifest, read_jsonl

def collect(model, ids, split, view, prompt):
    rows = {}
    for path in sorted((OUT / "captures").glob(f"{model}_*_{split}_{view}_{prompt}_*.npz")):
        with np.load(path) as data:
            keys = data["qids"].tolist()
            assert not set(keys) & rows.keys() and len(keys) == len(set(keys))
            rows.update(zip(keys, data["wo"], strict=True))
    assert set(rows) == set(ids)
    return np.stack([rows[q] for q in ids])

def fit(model):
    m = load_frozen_manifest(model)
    cfg = m["cfg"]
    shared = sorted(m["shared_indices"])
    ids = sorted(cfg["protocol"]["candidate_qids"])
    hold = sorted(cfg["holdout_qids"])
    assert len(ids) == len(set(ids)) == 8000 and len(hold) == len(set(hold)) == 2000
    labels = {(r["question_id"], r["arm"]): r["semantic_behavior"]
              for r in read_jsonl(m["root"] / "results/Native/scored.jsonl")
              if r["condition"] == "T" and r["arm"] in ("M", "R1_neutral")}
    affirm = [labels[q, "M"] == "MIRAGE" for q in ids]
    abstain = [labels[q, "R1_neutral"] == "ABSTAIN" for q in ids]
    orig, audit = [collect(model, ids, "dev", "T", p).astype(np.float64) for p in replay.ARMS]
    diff = audit[abstain].mean(0) - orig[affirm].mean(0)
    means = (0.5 * (orig.mean(0) + audit.mean(0))).astype(np.float32)
    with safe_open(m["basis_path"], framework="pt") as f:
        bases = dict(zip(f.get_tensor("head_indices").tolist(), f.get_tensor("X_axes").float().numpy(), strict=True))
    vectors = []
    for i, h in enumerate(shared):
        basis = bases[h][:diff.shape[1]].astype(np.float64)
        projected = basis @ (basis.T @ diff[i])
        vectors.append(projected / np.linalg.norm(projected))
    vectors = np.stack(vectors).astype(np.float32)
    scores = [np.einsum("bkd,kd->b", a.astype(np.float32) - means, vectors) for a in (orig, audit)]
    sd = float(np.concatenate(scores).std()) + 1e-12
    assert np.isfinite(sd) and sd > 0 and np.isfinite(vectors).all()
    switch = dict(shared=np.array(shared), means=means, vectors=vectors, sd=sd)
    np.savez(OUT / f"switch_{model}.npz", **switch)
    z = {p: np.stack([replay.project(collect(model, hold, "hold", v, p), switch)
                      for v in replay.VIEWS]) for p in replay.ARMS}
    assert all(x.shape == (3, 2000) and np.isfinite(x).all() for x in z.values())
    np.savez(OUT / f"hold_z_{model}.npz", qids=hold, **z)
    readouts = replay.readout_scores(model, m, hold)
    lr = "sLR_original_manifest" if model == "gemma4_12b" else "sLR"
    # Use the same default-prompt readout for both fits across all three views.
    assert readouts[lr].shape == (len(replay.VIEWS), len(hold))
    x = readouts[lr].ravel()
    x = (x - x.mean()) / x.std()
    ols = {}
    for p in replay.ARMS:
        y = z[p].ravel()
        ols["a_" + p.lower()] = float(y.mean())
        ols["b_" + p.lower()] = float(np.mean(x * y))
    ols["delta_a"] = ols["a_audit"] - ols["a_orig"]
    ols["delta_b"] = ols["b_audit"] - ols["b_orig"]
    ols["gain_ratio"] = ols["b_audit"] / ols["b_orig"]
    result = dict(model=model, n_train=8000, n_holdout=2000, n_states_per_prompt=6000,
                  n_prompt_fit=len(hold), layer=replay.LAYERS[model], table25_slr_key=lr,
                  ols_fixed_sORIG=ols, scores={p: {k: replay.calc(a, z[p]) for k,a in readouts.items()}
                                                  for p in replay.ARMS})
    (OUT / f"{model}_2000_r2.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result, flush=True)

if __name__ == "__main__":
    for model in replay.LAYERS:
        fit(model)
