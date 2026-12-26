import json
from pathlib import Path
root = Path("@ROOT@/MIRAGE_ACL_v29_full2000")

print("=== S3a DUAL-MARGIN DLA (n=2000) ===")
d = json.loads((root / "s3a_dla/DLA_2000_SUMMARY.json").read_text())
for mk in ("qwen3vl", "gemma3_4b"):
    m = d["models"][mk]
    print(f"  {mk} (L{m['layer']}, max_err={m['max_abs_reconstruction_err']}):")
    for cname, c in m["conditions"].items():
        chg = c.get("competitor_changed_n", c.get("n_competitor_changed", 0))
        dsum = c.get("delta_dla_sum", {}).get("estimate", 0.0)
        derr = c.get("delta_recon_err", {}).get("estimate", 0.0)
        print(f"    {cname:18s}: dz={c['delta_z']['estimate']:+.3f} | dm_fix={c['delta_m_fixed']['estimate']:+.2f} | dm_dyn={c['delta_m_dyn']['estimate']:+.2f} | chg={chg}/{m['n']} | dDLA={dsum:+.2f} (err={derr:+.4f})")

print("\n=== S3b LIVE SWEEPS (n=2000) ===")
d = json.loads((root / "s3b_sweeps/SWEEPS_LIVE_2000_SUMMARY.json").read_text())
for mk in ("qwen3vl", "gemma3_4b"):
    m = d["models"][mk]
    print(f"  {mk}: n={m['n']}, n_conds={len(m['conditions'])}")
    for cname, c in m["conditions"].items():
        if cname in ("baseline", "d_md") or cname.startswith("d_alpha_") or cname.startswith("cov_"):
            mir_d = c.get("tc_MIRAGE_pp", c.get("rule_MIRAGE_pp"))
            dmir_d = c.get("delta_tc_MIRAGE_pp", c.get("delta_rule_MIRAGE_pp"))
            print(f"    {cname:22s}: dz={c['delta_z']['estimate']:+.3f} | dm_dyn={c['delta_m_dyn']['estimate']:+.2f} | MIR={mir_d['estimate']:.1f}% (d={dmir_d['estimate']:+.1f}pp)")
