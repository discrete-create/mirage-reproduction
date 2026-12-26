"""Scene blocking source estimators and table formatting."""
import numpy as np

T = "T_native"


B = "T_blur64_free"


MF = "T_mf_native"


MB = "T_mf_blur64_free"


O = "O_native"


OB = "O_blur64"


R4 = "T_blur64_block_HX_r4"


FULL = "T_blur64_block_HX_full"


ORTH = "T_blur64_block_orth_HX"


RESCUE = "T_native_rescue_HX_r4"


M_BLOCK = "T_mf_blur64_block_HX_r4"


SEEDS = (20261211, 20261212, 20261213)


BASE = (T, B, MF, MB, O, OB)


SEED_ARMS = tuple(f"T_blur64_block_rand_heads_{kind}_s{s}" for s in SEEDS for kind in ("r4", "full"))


ARMS = (*BASE, R4, FULL, ORTH, RESCUE, M_BLOCK, *SEED_ARMS)


N_BOOT = 10000


def interval(mean, samples):
    import numpy as np

    return {"mean": float(mean), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def boot_mean(values, indices):
    return interval(values.mean(), values[indices].mean(1))


def boot_ratio(numerator, denominator, indices):
    import numpy as np

    draws = denominator[indices].mean(1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    result = {"mean": None, "ci95": None, "denominator": interval(denominator.mean(), draws)}
    if denominator.mean() != 0:
        result["mean"] = float(100 * numerator.mean() / denominator.mean())
    if lo > 0 or hi < 0:
        valid = draws != 0
        result["ci95"] = np.quantile(
            100 * numerator[indices[valid]].mean(1) / draws[valid], [0.025, 0.975]
        ).tolist()
    return result


def prior_interaction(values, by_arm, other_native, qids, strata, rng):
    import numpy as np

    positions = {level: np.array([i for i, q in enumerate(qids) if strata[q] == level])
                 for level in ("high", "low")}
    draws = {level: rng.integers(len(pos), size=(N_BOOT, len(pos))) for level, pos in positions.items()}

    def split(a):
        return {level: boot_mean(a[pos], draws[level]) for level, pos in positions.items()}

    def difference(a):
        high, low = (a[positions[level]] for level in ("high", "low"))
        return interval(high.mean() - low.mean(), high[draws["high"]].mean(1) - low[draws["low"]].mean(1))

    def field(rows, name):
        return np.array([rows[q][name] for q in qids], dtype=float)

    metrics = ("none_margin", "z", "abstain")
    output = {
        "strata": {
            level: {"n": len(pos), "qids": [qids[i] for i in pos],
                    "property_counts": dict(Counter(by_arm[T][qids[i]]["property"] for i in pos))}
            for level, pos in positions.items()
        },
        "prior_proxy": {
            f"{label}_{name}": split(field(rows, name))
            for label, rows in (("within_model", by_arm[T]), ("cross_model", other_native))
            for name in ("attr_entropy", "attr_guess_p", "attr_guess_matches_gold", "attr_gold_in_lexicon", "attr_mass")
        },
        "cells": {arm: {metric: split(values[arm][metric]) for metric in metrics} for arm in (T, O, B, OB)},
        "blur_deltas": {
            f"{blur} minus {native}": {metric: split(values[blur][metric] - values[native][metric]) for metric in metrics}
            for blur, native in ((B, T), (OB, O))
        },
        "D": {metric: difference(values[T][metric] - values[O][metric]) for metric in metrics},
        "D_blur": {
            metric: difference((values[B][metric] - values[T][metric]) - (values[OB][metric] - values[O][metric]))
            for metric in metrics
        },
    }
    return output


def write_tables(summary):
    """Write the complete presentation tables from the same data saved in SUMMARY.json."""
    def cell(stat):
        mean, bounds = stat["mean"], stat["ci95"]
        if mean is None:
            return "undefined"
        if bounds is None:
            return f"{mean:.3f} [undefined]"
        return f"{mean:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"

    def table(headers, rows):
        lines.extend(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"])
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        lines.append("")

    metrics = ("none_margin", "z", "abstain", "mirage")
    labels = ("None margin", "E[z]", "Abstain", "MIRAGE")
    lines = ["# H5 path blocking and prior-strength interaction", "",
             f"Both models use the same {summary['n']} held-out items. "
             "Cells show the estimate [paired bootstrap 95% CI]. "
             "Behavioral levels are percentages and behavioral differences are percentage points.", ""]
    for mk, model in summary["models"].items():
        a, b = model["part_A"], model["part_B"]
        lines.extend([f"## {mk}", "", "### Part A arm means", ""])
        table(("Arm", *labels), ((arm, *(cell(stats[m]) for m in metrics))
                                for arm, stats in a["conditions"].items()))
        lines.extend(["### Part A paired changes", ""])
        table(("Comparison", *labels), (
            *((f"{arm} minus {'T_native' if arm == B else 'T_mf_native'}",
               *(cell(stats[m]) for m in metrics)) for arm, stats in a["blur_restoration"].items()),
            *((f"{arm} minus receiver", *(cell(stats[m]) for m in metrics))
              for arm, stats in a["paired_patch_effects"].items()),
        ))
        lines.extend(["### Part A attenuation and rescue (%)", ""])
        table(("Arm", *labels), (
            *((arm, *(cell(stats[m]) for m in metrics)) for arm, stats in a["attenuation_pct"].items()),
            (RESCUE, *(cell(a["rescue_pct"][m]) for m in metrics)),
        ))
        other = model["prior_proxy_model"]
        lines.extend(["### Part B prior strata and 2×2 interactions", "",
                      f"Each stratum contains 250 items ranked by {other}'s native T attribute entropy.", ""])
        table(("Prior proxy", "High", "Low"),
              ((name, cell(stats["high"]), cell(stats["low"])) for name, stats in b["prior_proxy"].items()))
        table(("Arm or interaction", "Prior", *labels[:3]), (
            *((arm, level, *(cell(stats[m][level]) for m in metrics[:3]))
              for arm, stats in b["cells"].items() for level in ("high", "low")),
            *((arm, level, *(cell(stats[m][level]) for m in metrics[:3]))
              for arm, stats in b["blur_deltas"].items() for level in ("high", "low")),
            *((name, "High − low", *(cell(b[name][m]) for m in metrics[:3]))
              for name in ("D", "D_blur")),
        ))
    lines.extend(["## Interpretation limits", "", *(f"- {note}" for note in summary["limitations"]), ""])
    target = OUT / "TABLES.md"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, target)
