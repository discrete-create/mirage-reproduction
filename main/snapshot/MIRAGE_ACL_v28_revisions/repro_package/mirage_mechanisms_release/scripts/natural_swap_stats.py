"""Table 27 original bootstrap and aggregation."""
import numpy as np

DIRECTIONS = ("d_md", "d_md_perp", "d_probe_raw", "d_probe_std",
              "rand_0", "rand_1", "rand_2", "d_lambda10_std")


def estimate(point, replicates):
    return {"mean": float(point), "ci95": np.quantile(replicates, [.025, .975]).tolist()}


def means(values, draws):
    return {key: estimate(x.mean(), x[draws].mean(axis=1)) for key, x in values.items()}


def bootstrap_draws(n):
    return np.random.default_rng(42).integers(0, n, size=(5000, n))


def condition_values(rows):
    import re
    import unicodedata

    def normalized(text):
        return " ".join(unicodedata.normalize("NFKC", text).strip().removesuffix(".").split()).casefold()

    def tokens(text):
        return " ".join(re.findall(r"\w+", text))

    values = {
        "E_z": np.array([r["z"] for r in rows]),
        "abstain_pct": 100. * np.array([r["semantic_behavior"] == "ABSTAIN" for r in rows]),
    }
    assertions = np.array([r["semantic_behavior"] == "MIRAGE" for r in rows])
    if rows[0]["condition"] == "O":
        responses = [normalized(r["response"]) for r in rows]
        golds = [normalized(r["gold"]) for r in rows]
        gold_tokens = [tokens(g) for g in golds]
        values.update(
            answering_pct=100. * assertions,
            gold_exact_pct=100. * np.array([bool(g) and g == a for g, a in zip(golds, responses)]),
            gold_substring_pct=100. * np.array([bool(g) and f" {g} " in f" {tokens(a)} "
                                                  for g, a in zip(gold_tokens, responses)]),
            gold_semantic_pct=100. * np.array([r["semantic_gold"] for r in rows]),
        )
    else:
        values["mirage_or_assertion_pct"] = 100. * assertions
    if "none_margin" in rows[0]:
        values["none_margin"] = np.array([r["none_margin"] for r in rows])
    return values


def analyze_swaps(groups, qids):
    values = {name: condition_values([group[q] for q in qids]) for name, group in groups.items()}
    draws = bootstrap_draws(len(qids))
    t, s = values["T/ORIG"], values["S/ORIG"]
    gap = {k: t[k] - s[k] for k in ("none_margin", "E_z", "mirage_or_assertion_pct")}
    out = {
        "n": len(qids), "T/ORIG": means(t, draws), "S/ORIG": means(s, draws),
        "natural_gap_T_minus_S": means(gap, draws), "swaps": {},
    }
    for direction in DIRECTIONS:
        for receiver, donor, sign in (("T", "S", -1), ("S", "T", 1)):
            name = f"{receiver}<-{donor}/{direction}"
            base = values[f"{receiver}/ORIG"]
            changes = {k: values[name][k] - base[k] for k in gap}
            entry = {"delta_vs_receiver": means(changes, draws)}
            fractions = {}
            for k in ("E_z", "none_margin"):
                den = gap[k][draws].mean(axis=1)
                num = sign * changes[k][draws].mean(axis=1)
                stable = gap[k].mean() != 0 and np.all(np.abs(den) > 1e-12)
                fractions[k] = estimate(sign * changes[k].mean() / gap[k].mean(), num / den) if stable else None
            entry["fraction_natural_gap"] = fractions
            out["swaps"][name] = entry
    return out
