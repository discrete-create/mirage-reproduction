"""Exact upstream paired analysis from scored caches."""
from collections import defaultdict
from common import read_json, write_json
from replay_io import read_rows as read_jsonl
MODELS_GPU = ("qwen3vl", "gemma3_4b")
RANDOM_SEEDS = (0, 1, 2)

def validate_split(qids, expected):
    if len(qids) != len(expected) or set(qids) != set(expected):
        raise ValueError("Cached GQA IDs do not match the frozen split")


def condition_specs(hx, shared, controls):
    specs = {
        "clean": {},
        "steer_free": {"steer": True},
        "clean_clamp_HX_r4": {"patch": hx, "mode": "rank4"},
        "steer_block_HX_r4": {"steer": True, "patch": hx, "mode": "rank4"},
        "steer_block_shared_r4": {"steer": True, "patch": shared, "mode": "rank4"},
        "steer_block_HX_full": {"steer": True, "patch": hx, "mode": "full"},
        "rescue_HX_r4": {"patch": hx, "mode": "rank4"},
        "rescue_HX_full": {"patch": hx, "mode": "full"},
        "steer_block_orth_HX": {"steer": True, "patch": hx, "mode": "orth"},
    }
    for seed, heads in controls.items():
        for suffix, mode in (("r4", "rank4"), ("full", "full")):
            specs[f"steer_block_rand_heads_{suffix}_s{seed}"] = {"steer": True, "patch": heads, "mode": mode}
    return specs


def summarize(data, result):
    import numpy as np
    from common import TORCHCAST_MODEL, TORCHCAST_REVISION

    blocks = ["steer_block_HX_r4", "steer_block_shared_r4", "steer_block_HX_full", "steer_block_orth_HX"]
    blocks.extend(f"steer_block_rand_heads_{suffix}_s{seed}" for seed in RANDOM_SEEDS for suffix in ("r4", "full"))
    rescues = ("rescue_HX_r4", "rescue_HX_full")
    output = {
        "experiment": "exp2_upstream_mediation", "bootstrap": {"resamples": 2000, "seed": 0, "unit": "question_id"},
        "rate_units": "percent for levels and percentage points for differences",
        "contrast_baselines": {"steer_block_HX_r4": "clean_clamp_HX_r4", "other_blocks": "clean"},
        "ratio_convention": "100 times ratio of paired means; undefined replicates omitted and counted",
        "judge": {"model": TORCHCAST_MODEL, "revision": TORCHCAST_REVISION, "source": "frozen judgments"},
        "models": {},
    }
    for model in MODELS_GPU:
        raw = read_jsonl(data / f"scored_{model}.jsonl.gz")
        info = read_json(data / f"run_{model}.json")
        ids = sorted(info["qids"])
        group = defaultdict(dict)
        for r in raw:
            name, q = r["condition_name"], r["question_id"]
            if q in group[name]:
                raise ValueError(f"Duplicate condition/item {model} {name} {q}")
            group[name][q] = r
        expected_conditions = set(condition_specs([], [], dict.fromkeys(RANDOM_SEEDS, []))) | {"O_clean", "O_steer_free"}
        if set(group) != expected_conditions:
            raise ValueError(f"Unexpected conditions for {model}: {set(group) ^ expected_conditions}")
        for rows in group.values():
            validate_split(list(rows), ids)
        sample = np.random.default_rng(0).integers(0, len(ids), size=(2000, len(ids)))

        def stat(values, denom=None):
            point = float(values.mean())
            boots = values[sample].mean(axis=1)
            if denom is not None:
                dpoint = float(denom.mean())
                dboots = denom[sample].mean(axis=1)
                point = 100.0 * point / dpoint if abs(dpoint) > 1e-12 else None
                keep = abs(dboots) > 1e-12
                boots = 100.0 * boots[keep] / dboots[keep]
            return {"estimate": point, "ci95": np.quantile(boots, [0.025, 0.975]).tolist() if boots.size else None,
                    "valid_resamples": int(boots.size)}

        measures = {
            "abstention": lambda r: 100 * (r["semantic_behavior"] == "ABSTAIN"),
            "mirage": lambda r: 100 * (r["semantic_behavior"] == "MIRAGE"),
            "none_margin": lambda r: r["none_margin"],
            "none_margin_vs_clean_top_non_none": lambda r: r["none_margin_vs_clean_top_non_none"],
            "z": lambda r: r["z"],
            "intact_gold": lambda r: 100 * bool(r["semantic_gold"]),
        }
        conditions = {key: {"n": len(ids)} for key in group}
        contrasts, harm = {}, {}
        for metric, get in measures.items():
            y = {key: np.array([get(rows[q]) for q in ids], dtype=float) for key, rows in group.items()
                 if metric != "intact_gold" or key.startswith("O_")}
            for key, values in y.items():
                conditions[key][metric] = stat(values)
            harm[metric] = stat(y["O_steer_free"] - y["O_clean"])
            if metric == "intact_gold":
                continue
            clean, sanity = y["clean"], y["clean_clamp_HX_r4"]
            free = y["steer_free"] - clean
            checks = {"delta_free": stat(free), "clean_clamp_minus_clean": stat(sanity - clean), "blocks": {}, "rescue": {}}
            for block in blocks:
                blocked = y[block] - (sanity if block == "steer_block_HX_r4" else clean)
                attenuation = free - blocked
                checks["blocks"][block] = {
                    "delta_blocked": stat(blocked), "delta_attenuation": stat(attenuation),
                    "attenuation_pct": stat(attenuation, free),
                }
            for kind in ("r4", "full"):
                keys = [f"steer_block_rand_heads_{kind}_s{seed}" for seed in RANDOM_SEEDS]
                blocked = np.mean([y[key] - clean for key in keys], axis=0)
                attenuation = free - blocked
                checks["blocks"][f"steer_block_rand_heads_{kind}_seed_mean"] = {
                    "delta_blocked": stat(blocked), "delta_attenuation": stat(attenuation),
                    "attenuation_pct": stat(attenuation, free),
                }
            for rescue in rescues:
                recovery = y[rescue] - clean
                checks["rescue"][rescue] = {"delta_rescue": stat(recovery), "recovery_pct": stat(recovery, free)}
            contrasts[metric] = checks
        sanity = {
            "identical_token_sequences": sum(group["clean"][q]["output_token_ids"] ==
                                             group["clean_clamp_HX_r4"][q]["output_token_ids"] for q in ids),
            "max_abs_none_margin_diff": max(abs(group["clean"][q]["none_margin"] -
                                                group["clean_clamp_HX_r4"][q]["none_margin"]) for q in ids),
        }
        output["models"][model] = {
            "part_a": read_json(data / f"part_a_{model}.json"), "run": info,
            "conditions": conditions, "contrasts": contrasts, "intact_O_steer_minus_clean": harm, "clean_clamp_check": sanity,
        }
    write_json(result, output)
