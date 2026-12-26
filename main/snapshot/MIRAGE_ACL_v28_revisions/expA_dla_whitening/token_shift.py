"""Check token transitions and per-item identities from GPU 0 DLA replays."""
from collections import Counter

import numpy as np
from transformers import AutoTokenizer

from audit_cached import OUT, interval, read, write
from run_sweeps import MODELS, bootstrap_weights, load_frozen_manifest


for model in MODELS:
    source = OUT / f"dla_items_{model}.npz"
    if not source.is_file():
        continue
    replay = read(OUT / f"a1_live_{model}.json")
    history = read(OUT / "a1_cache.json")[model]
    run = read(OUT / f"diag_live_{model}.json")
    tokenizer = AutoTokenizer.from_pretrained(load_frozen_manifest(model)["model_path"], local_files_only=True)
    with np.load(source, allow_pickle=False) as all_items:
        qids = all_items["qids"]
        baseline = all_items["baseline_ORIG.competitor_id"]
        weights = bootstrap_weights(qids)
        outputs = {}
        for condition in replay["conditions"]:
            def get(key):
                return all_items[f"{condition}.{key}"]

            ids = get("competitor_id")
            changed = baseline != ids
            gap = get("m_fixed") - get("m_dyn")
            assert np.min(gap) >= 0 and np.all(gap[~changed] == 0)
            assert np.max(np.abs(get("m_fixed") - (get("logit_none") - get("logit_w_base")))) == 0
            assert np.max(np.abs(get("m_dyn") - (get("logit_none") - get("dynamic_competitor_logit")))) == 0
            old_error = run["conditions"][condition]["dla_margin_wbase"]["max_abs_reconstruction_err"]
            err = np.max(np.abs(get("dla_sum") - get("m_fixed")))
            assert abs(err - old_error) < 1e-5
            h = history["conditions"][condition]
            replay_hist_diff = {k: replay["conditions"][condition][j]["estimate"] - h[k] for k, j in
                                (("fixed", "m_fixed"), ("dynamic", "m_dyn"),
                                 ("dla_sum", "dla_sum"), ("final_cos_vs_base", "cosine"))}
            pairs = Counter(zip(baseline[changed].tolist(), ids[changed].tolist()))
            decoded = {i: tokenizer.decode([int(i)]) for i in np.union1d(baseline, ids)}
            whitespace_only = changed & np.array([decoded[a].strip() == decoded[b].strip()
                                                  for a, b in zip(baseline, ids, strict=True)])
            none_variant = np.array([decoded[i].strip() == "None" for i in ids])
            outputs[condition] = {
                "n_changed": int(changed.sum()), "n_strictly_higher": int((gap > 0).sum()),
                "n_changed_only_by_whitespace": int(whitespace_only.sum()),
                "n_dynamic_competitor_is_other_None_id": int(none_variant.sum()),
                "changed_only_by_whitespace_pct": interval(100 * (weights @ whitespace_only) / len(qids)),
                "dynamic_competitor_is_other_None_id_pct": interval(100 * (weights @ none_variant) / len(qids)),
                "competitor_gap": interval(weights @ gap / len(qids)),
                "top_changed_pairs": [
                    {"base_id": a, "steered_id": b, "base_token": tokenizer.decode([a]),
                     "steered_token": tokenizer.decode([b]), "count": n}
                    for (a, b), n in pairs.most_common(8)
                ],
                "replay_minus_original": replay_hist_diff,
                "max_abs_dla_reconstruction_error": float(err),
            }
    write(OUT / f"a1_tokens_{model}.json", outputs)
