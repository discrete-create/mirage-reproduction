"""Check deliverable consistency and coverage after all model and judge runs."""
import numpy as np

from audit_cached import OUT, read
from run_sweeps import MODELS


def check_stats(stat):
    assert np.isfinite(stat["estimate"])
    lo, hi = stat["ci95"]
    inner_lo, inner_hi = stat["ci90"]
    assert lo <= inner_lo <= inner_hi <= hi
    assert np.isfinite([lo, hi]).all()


def verify():
    summary = read(OUT / "SUMMARY.json")
    assert (OUT / "REPORT.md").is_file()
    assert summary["bootstrap"]["replicates"] == 2000 and summary["bootstrap"]["seed"] == 0
    for model in MODELS:
        a1 = summary["A1"]["models"][model]
        live = a1["GPU0_replay"]
        assert live["n"] == a1["n"] == 500
        assert a1["competitor_token_audit"]
        for key, row in a1["conditions"].items():
            stats = live["conditions"][key]
            assert abs(stats["m_fixed"]["estimate"] - row["fixed"]) < .01
            assert abs(stats["m_dyn"]["estimate"] - row["dynamic"]) < .01
            assert abs(stats["cosine"]["estimate"] - row["final_cos_vs_base"]) < .001
            for k, v in stats.items():
                if k != "n_competitor_changed":
                    check_stats(v)

        a2 = summary["A2"]["models"][model]
        caches = a2["cached_sweeps"]
        assert [len(caches[key]) for key in ("covariance", "raw_lr", "standardized_lr")] == [10, 9, 9]
        assert np.isclose(caches["covariance"][-1]["cos_raw_md"], 1., atol=1e-12)
        assert np.isclose(caches["raw_lr"][-1]["cos_raw_md"], 1., atol=1e-12)
        assert np.isclose(caches["standardized_lr"][-1]["cos_raw_with_raw_limit"], 1., atol=1e-12)
        assert np.isclose(caches["standardized_lr"][-1]["cos_coordinate_with_limit"], 1., atol=1e-12)
        live = a2["GPU0_steering"]
        assert live["n_questions"] == 500
        pending = {row["name"] for key in ("covariance", "raw_lr", "standardized_lr")
                   for row in caches[key] if row["steer_requested"]}
        assert pending | {"baseline"} == live["conditions"].keys()
        for stat in live["conditions"].values():
            for v in stat.values():
                check_stats(v)
        a3 = summary["A3"]["models"][model]
        assert a3["n_questions"] == a3["n_images"] == 1000
        for stat in a3["analyzed"]["image"]["delta_pp"].values():
            check_stats(stat)
            for margin, values in stat["margins_pp"].items():
                assert values["p_noninferiority"] == (values["upper_tail_count"] + 1) / 2001
                assert values["equivalent_90ci"] == (stat["ci90"][0] > -int(margin) and stat["ci90"][1] < int(margin))
        print(f"{model} coverage and numeric identities verified")


if __name__ == "__main__":
    verify()
