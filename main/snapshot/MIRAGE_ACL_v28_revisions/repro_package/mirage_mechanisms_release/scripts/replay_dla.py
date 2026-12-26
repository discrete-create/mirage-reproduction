"""Export Table 16 columns from the archived DLA results."""
import argparse
import csv
from pathlib import Path

from common import read_json

ROOT = Path(__file__).resolve().parents[1]


def table(data):
    baseline = data["conditions"]["baseline_ORIG"]
    components = ("direct_h_dl", "shared_switch_heads", "hx_only_heads", "other_downstream_heads", "downstream_mlps")
    for name, row in data["conditions"].items():
        b = name == "baseline_ORIG"
        delta = data["deltas_vs_baseline"].get(name, {})
        parts = row["dla_margin_wbase"] if b else delta["dla_deltas"]
        yield {"model": data["model_key"], "condition": name, "layer": data["layer"],
               "items": data["n"], "steering_norm": data["target_norm"],
               "z": row["z_stats"]["mean"], "delta_z": delta.get("delta_z_mean", 0),
               "margin_vs_max_other": row["logits"]["mean_margin_vs_max_other"],
               "margin_vs_wbase": row["logits"]["mean_margin_vs_wbase"],
               "delta_margin_vs_max_other": delta.get("delta_margin_other", 0),
               "delta_margin_vs_wbase": delta.get("delta_margin_wbase", 0),
               "logit_none_absolute_or_delta": row["logits"]["mean_logit_none"] if b else delta["delta_logit_none"],
               "logit_wbase_absolute_or_delta": row["logits"]["mean_logit_wbase"] if b else delta["delta_logit_wbase"],
               **{k: parts[k] for k in components},
               "mirage_pct": row["behavior_rule"]["mirage_pct"],
               "mirage_absolute_or_delta_pp": baseline["behavior_rule"]["mirage_pct"] if b else delta["delta_mirage_pp"],
               "max_absolute_reconstruction_error": row["dla_margin_wbase"]["max_abs_reconstruction_err"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path,
                        default=[ROOT / f"reference/dla/{m}.json" for m in ("qwen3vl","gemma3_4b")])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = [row for path in args.input for row in table(read_json(path))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        w.writeheader()
        w.writerows(rows)
