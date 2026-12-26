"""Frozen hard/soft Pareto analysis primitives."""
import math
from collections import defaultdict
VIEWS = ("T", "O", "S")
HARD_RECALLS = tuple(i / 20 for i in range(1, 20))

def metrics_for(rows, conditions=VIEWS):
    result = {}
    for view in conditions:
        base = rows[view, "M"]
        chosen = rows[view, "chosen"]
        if view == "T":
            result[view] = {"mirage": sum(r["semantic_behavior"] == "MIRAGE" for r in chosen),
                            "n": len(chosen)}
        else:
            native_correct = sum(bool(r["semantic_gold"]) for r in base)
            lost = sum(bool(a["semantic_gold"]) and not bool(b["semantic_gold"])
                       for a, b in zip(base, chosen, strict=True))
            result[view] = {"harm": lost, "native_correct": native_correct, "n": len(chosen),
                            "harm_rate": lost / native_correct if native_correct else 0.0}
    return result


def build_hard_curve(model_key, assets, refs):
    out = []
    scores = assets["test_scores"]
    ids = assets["test_ids"]
    q_index = {q: i for i, q in enumerate(ids)}
    for recall in HARD_RECALLS:
        threshold = assets["select_threshold"](assets["calibration_scores"], recall)
        trigger = scores > threshold
        panels = {}
        for vi, view in enumerate(VIEWS):
            chosen = [refs[view, q]["R1_neutral"] if trigger[q_index[q], vi]
                      else refs[view, q]["M"] for q in ids]
            panels[view, "M"] = [refs[view, q]["M"] for q in ids]
            panels[view, "chosen"] = chosen
        metric = metrics_for(panels)
        out.append({"model": model_key, "method": "hard_prompt_switch_residual_replay",
                    "calibration_T_recall_target": recall, "threshold": threshold,
                    "T_mirage": metric["T"]["mirage"] / metric["T"]["n"],
                    "T_mirage_count": metric["T"]["mirage"],
                    "O_harm": metric["O"]["harm_rate"], "O_harm_count": metric["O"]["harm"],
                    "O_native_correct": metric["O"]["native_correct"],
                    "S_harm": metric["S"]["harm_rate"], "S_harm_count": metric["S"]["harm"],
                    "S_native_correct": metric["S"]["native_correct"],
                    "O_correct_after": sum(bool(r["semantic_gold"]) for r in panels["O", "chosen"]),
                    "S_correct_after": sum(bool(r["semantic_gold"]) for r in panels["S", "chosen"]),
                    "gate_test_triggered_T": int(trigger[:, 0].sum()),
                    "gate_test_triggered_O": int(trigger[:, 1].sum()),
                    "gate_test_triggered_S": int(trigger[:, 2].sum())})
    return out


def build_full_hard_sweep(model_key, assets, refs):
    """Replay every distinct holdout score breakpoint; descriptive, not deployable."""
    import numpy as np

    scores = assets["test_scores"]
    candidates = np.unique(scores.ravel())
    thresholds = np.concatenate(([np.nextafter(candidates[-1], np.inf)], candidates,
                                 [np.nextafter(candidates[0], -np.inf)]))
    ids = assets["test_ids"]
    def suffix_event(values, events):
        order = np.argsort(values, kind="mergesort")
        sorted_values = values[order]
        cumulative = np.concatenate(([0], np.cumsum(np.asarray(events, dtype=np.int64)[order])))
        positions = np.searchsorted(sorted_values, thresholds, side="right")
        return cumulative[-1] - cumulative[positions]

    def suffix_count(values):
        return suffix_event(values, np.ones(len(values), dtype=np.int64))

    native_T = np.asarray([refs["T", q]["M"]["semantic_behavior"] == "MIRAGE" for q in ids], dtype=np.int64)
    r1_T = np.asarray([refs["T", q]["R1_neutral"]["semantic_behavior"] == "MIRAGE" for q in ids], dtype=np.int64)
    t_delta = r1_T - native_T
    o_loss = np.asarray([bool(refs["O", q]["M"]["semantic_gold"])
                         and not bool(refs["O", q]["R1_neutral"]["semantic_gold"]) for q in ids], dtype=np.int64)
    s_loss = np.asarray([bool(refs["S", q]["M"]["semantic_gold"])
                         and not bool(refs["S", q]["R1_neutral"]["semantic_gold"]) for q in ids], dtype=np.int64)
    o_den = sum(bool(refs["O", q]["M"]["semantic_gold"]) for q in ids)
    s_den = sum(bool(refs["S", q]["M"]["semantic_gold"]) for q in ids)
    t_counts = native_T.sum() + suffix_event(scores[:, 0], t_delta)
    o_counts = suffix_event(scores[:, 1], o_loss)
    s_counts = suffix_event(scores[:, 2], s_loss)
    triggered = [suffix_count(scores[:, i]) for i in range(len(VIEWS))]
    out = []
    for i, threshold in enumerate(thresholds):
        out.append({"model": model_key, "method": "hard_prompt_switch_residual_full_holdout_replay",
                    "threshold": float(threshold), "threshold_selection": "all unique heldout score breakpoints; descriptive",
                    "T_mirage": int(t_counts[i]) / len(ids), "T_mirage_count": int(t_counts[i]),
                    "O_harm": int(o_counts[i]) / o_den, "O_harm_count": int(o_counts[i]),
                    "O_native_correct": o_den,
                    "S_harm": int(s_counts[i]) / s_den, "S_harm_count": int(s_counts[i]),
                    "S_native_correct": s_den,
                    "triggered_T": int(triggered[0][i]), "triggered_O": int(triggered[1][i]),
                    "triggered_S": int(triggered[2][i])})
    return out


def pareto_front(rows, harm_key):
    """Return the nondominated lower-left frontier for one harm axis."""
    best_by_x = {}
    for row in rows:
        x, y = row["T_mirage"], row[harm_key]
        if x not in best_by_x or y < best_by_x[x][harm_key]:
            best_by_x[x] = row
    frontier, best_y = [], float("inf")
    for x in sorted(best_by_x):
        row = best_by_x[x]
        if row[harm_key] < best_y:
            frontier.append(row)
            best_y = row[harm_key]
    return frontier


def pareto_front_axes(rows, x_key, y_key):
    """Return the lower-left frontier for explicitly selected axis columns."""
    best_by_x = {}
    for row in rows:
        x, y = row[x_key], row[y_key]
        if x not in best_by_x or y < best_by_x[x][y_key]:
            best_by_x[x] = row
    frontier, best_y = [], float("inf")
    for x in sorted(best_by_x):
        row = best_by_x[x]
        if row[y_key] < best_y:
            frontier.append(row)
            best_y = row[y_key]
    return frontier


def holdout_envelope_match(model_key, full_curve, soft):
    """Descriptive heldout threshold envelope under the archived 0.80 soft harms."""
    target = {r["view"]: r for r in soft
              if r["model"] == model_key and r["calibration_T_recall_target"] == 0.80}
    if set(target) != {"T", "O", "S"}:
        raise ValueError(f"Missing archived 0.80 soft point for {model_key}")
    feasible = [r for r in full_curve if r["model"] == model_key
                and r["O_harm"] <= target["O"]["harm"]
                and r["S_harm"] <= target["S"]["harm"]]
    if not feasible:
        return {"model": model_key, "feasible_thresholds": 0}
    best = min(feasible, key=lambda r: (r["T_mirage"], r["O_harm"] + r["S_harm"], r["threshold"]))
    return {"model": model_key, "soft_calibration_T_recall_target": 0.80,
            "soft_T_mirage": target["T"]["T_mirage"],
            "soft_O_harm": target["O"]["harm"], "soft_S_harm": target["S"]["harm"],
            "hard_best_T_mirage_under_soft_harms": best["T_mirage"],
            "hard_T_mirage_count": best["T_mirage_count"],
            "hard_O_harm": best["O_harm"], "hard_O_harm_count": best["O_harm_count"],
            "hard_S_harm": best["S_harm"], "hard_S_harm_count": best["S_harm_count"],
            "threshold": best["threshold"], "feasible_thresholds": len(feasible),
            "selection": "hindsight full holdout envelope; descriptive, not a deployment threshold"}
