"""Report Rank-4 alignment against the actual width of each Gemma 4 head."""

from pathlib import Path
import fcntl

import numpy as np

from e5_cross_donors import head_rosters
from e_pipeline import _core as pipeline
from onevision_protocol import atomic, digest, freeze, read, results
from rank4_modality_alignment import calculate, write_results


def run():
    stage = "Rank4ModalityAlignment"
    out = results(stage)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "RUN.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "COMPLETE.json").exists():
            return pipeline.receipt(stage)
        cfg = freeze()
        rosters = head_rosters(cfg, pipeline)
        pipeline.receipt("Rank4Fit")
        origin = results("Rank4Fit")
        inputs = (origin / "PLAN.json", origin / "FIT.json",
                  results("MAttr") / "COMPLETE.json", Path(__file__).resolve())
        axes, rows, summary = calculate(cfg, read(inputs[0]), read(inputs[1]), rosters)
        dims = cfg["geometry"]["layer_head_dims"]
        for i, row in enumerate(rows):
            width = dims[row["layer_zero_based"]]
            for key in ("T_axes", "X_axes"):
                np.testing.assert_allclose(axes[key][i, width:, :], 0, atol=1e-6)
            row["native_head_dim"] = width
            row["random_expected_overlap"] = 4 / width
        for name, group in summary["groups"].items():
            entries = [row for row in rows if row["group"] == name]
            group["above_random_expectation"] = sum(r["overlap"] > r["random_expected_overlap"] for r in entries)
            group["random_expected_overlap"] = (float(np.mean([r["random_expected_overlap"] for r in entries]))
                                                if entries else None)
        summary.update(inputs_sha256={str(p): digest(p) for p in inputs},
                       random_expected_overlap=float(np.mean([r["random_expected_overlap"] for r in rows])))
        paths = tuple(out / name for name in ("BASES.safetensors", "SUMMARY.json", "HEAD_ALIGNMENT.csv", "REPORT_ZH.md"))
        write_results(cfg, paths, axes, rows, summary)
        report = paths[-1].read_text().replace(
            "512 维空间内随机各向同性子空间的期望重合度为 0.781%。",
            "逐头用实际宽度计算随机重合期望。256 维局部头为 1.5625%，512 维全局头为 0.78125%。")
        atomic(paths[-1], report)
        return pipeline.seal(stage, *paths, questions_per_modality=summary["questions_per_modality"], rank=4)


if __name__ == "__main__":
    run()
