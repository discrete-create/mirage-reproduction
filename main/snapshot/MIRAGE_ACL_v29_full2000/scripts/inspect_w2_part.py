import json
from pathlib import Path
root = Path("@ROOT@/MIRAGE_ACL_v29_full2000")

d = json.loads((root / "s2b_interventions_z/INTERVENTIONS_Z_2000_SUMMARY.json").read_text())
print("=== S2b INTERVENTIONS_Z (n=2000) ===")
for mk in ("qwen3vl", "gemma3_4b"):
    m = d["models"][mk]
    print(f"  {mk}: n={m.get('n')} E1_diff={m['self_check_mean_abs_diff_vs_E1']:.5f} X_ORIG={m['X_ORIG_E_z']:+.3f}")
    for k in ("baseline_ORIG", "AUDIT", "steer_d_md", "steer_d_md_perp", "steer_d_probe_raw", "steer_d_probe_std"):
        c = m["conditions"][k]
        print(f"    {k:18s}: a={c['a']:+.3f} (da={c.get('delta_a_vs_ORIG',0):+.3f}) b={c['b']:+.3f} (db={c.get('delta_b_vs_ORIG',0):+.3f}) Ez_T={c['E_z_T']:+.3f}")

d4 = json.loads((root / "s4_swaps/SWAPS_2000_SUMMARY.json").read_text())
print("\n=== S4 NATURAL 1D SWAPS & DECOMP (n=2000) ===")
for mk in ("qwen3vl", "gemma3_4b"):
    m = d4["models"][mk]["live"]["directions"]
    print(f"  {mk} (n={d4['models'][mk]['n']}):")
    for dk in ("d_probe_raw", "d_md", "d_md_perp", "d_cov_probe"):
        c = m[dk]
        ts_z = c["swap"]["T<-S"]["z"]["transfer_pct"]["estimate"]
        ts_m = c["swap"]["T<-S"]["margin"]["transfer_pct"]["estimate"]
        st_z = c["swap"]["S<-T"]["z"]["transfer_pct"]["estimate"]
        dz = c["natural_shift"]["cohens_dz"]["estimate"]
        dproj = c["natural_shift"]["mean_delta_proj"]["estimate"]
        dm = c["local_sensitivity"]["eps_0.25"]["dm_deps"]["estimate"]
        s2 = c["sd_steering"]["2sigma"]["delta_mirage_pp"]["estimate"]
        print(f"    {dk:12s}: dz={dz:.2f} dproj={dproj:6.2f} dm/de={dm:+.4f} | T<-S z={ts_z:+6.2f}% m={ts_m:+6.2f}% | S<-T z={st_z:+6.2f}% | 2sig_MIR={s2:+.1f}pp")
