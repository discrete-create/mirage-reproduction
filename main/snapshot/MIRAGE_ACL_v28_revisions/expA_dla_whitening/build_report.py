"""Assemble measured outputs and render the ARR report."""
import csv

from audit_cached import OUT, V26, read, write
from run_sweeps import MODELS

NAMES = {"gemma3_4b": "Gemma-3-4B", "qwen3vl": "Qwen3-VL-8B"}
CONDITIONS = {"baseline_ORIG": "Baseline", "steer_d_md": "+4 MD",
              "steer_d_md_perp": "+4 MD orthogonal to probe",
              "steer_d_probe_raw": "+4 raw probe", "steer_d_probe_std": "+4 standardized probe"}
OLD = read(V26 / "exp3_lambda_continuum/SUMMARY.json")["models"]
MD, MARGIN = "s_MD GQA-cal-selected", "Output Logit Margin"


def maybe(path):
    return read(path) if path.is_file() else None


def summary():
    a1, a2, peaks = read(OUT / "a1_cache.json"), {}, {}
    for path in OUT.glob("gpu0_*_memory.csv"):
        with path.open() as fh:
            values = [int(r[1]) for r in csv.reader(fh) if len(r) == 2 and r[1].strip().isdigit()]
        if values:
            peaks[path.stem] = {"peak_total_MiB_sampled_500ms": max(values), "n_samples": len(values)}
    for model in MODELS:
        a1[model]["GPU0_replay"] = maybe(OUT / f"a1_live_{model}.json")
        a1[model]["competitor_token_audit"] = maybe(OUT / f"a1_tokens_{model}.json")
        old = OLD[model]
        a2[model] = {
            "cached_sweeps": read(OUT / f"a2_cached_{model}.json"),
            "GPU0_steering": maybe(OUT / f"a2_live_{model}.json"),
            "live_rows_artifacts": sorted(p.name for p in OUT.glob(f"live_{model}_*.jsonl")),
            "historical_figure8": {
                "raw_first": old["raw_curve"][0], "raw_last_finite": old["raw_curve"][-3],
                "raw_limit_pooled_OS": old["raw_curve"][-2], "raw_limit_E3_T_minus_O": old["raw_curve"][-1],
                "std_last_finite": old["std_curve"][-1],
                "cos_pooled_OS_vs_frozen_E3": old["cos_dmd_os_vs_e3"],
                "historical_scored_steering": maybe(OUT / f"a2_historical_{model}.json"),
            },
        }
    return {
        "experiment": "MIRAGE v28 A / ARR W4, W1, W8",
        "bootstrap": {"replicates": 2000, "seed": 0, "interval_type": "percentile",
                      "between_example_uncertainty": "Fixed fit, direction, and thresholds"},
        "GPU0_whole_device_memory": peaks,
        "A1": {"models": a1,
               "identity": "m_dyn = m_fixed - (max_other - logit(w_base)); baseline gap is zero",
               "table_source": "Historical aggregate means at stored precision. Paired uncertainty comes from the GPU 0 replay.",
               "DLA_other": "H_X-only heads plus all other downstream attention heads."},
        "A2": {"models": a2, "historical_figure8_protocol":
               "Raw arm divides centered residuals by one scalar RMS SD. Its plotted endpoint is T minus mean(O,S). Standardized arm maps weights back by division by feature SD and has no infinity point.",
               "historical_audit_correction": "Exp3 used ORIG residuals for both ORIG and AUDIT z targets. New R² pairs each prompt's residuals with its corresponding z.",
               "lr_infinite_limits": {"raw_coordinates": "unit(Delta_mu)", "std_coordinates": "unit(D^-1 Delta_mu)",
                                      "std_mapped_to_raw": "unit(D^-2 Delta_mu)"}},
        "A3": {"models": read(OUT / "a3_cache.json"),
               "difference": "100*(MD minus Output Logit Margin); lower MIRAGE and AUC20 are better",
               "test": "NI H0 difference >= +margin. TOST adds H0 difference <= -margin. One-sided percentile bootstrap tail estimates use (1 + count) / 2001. The 90% percentile CI is compared against the two bounds.",
               "primary_bootstrap_unit": "image (1000 distinct images and questions)",
               "grid": "Frozen unlabeled target rejection quantiles 5%–60% plus native anchor. Duplicate harm retains lowest remaining MIRAGE. Linear interpolation and flat endpoint extension. AUC20 normalized by 0.20 using 201-point trapezoidal rule.",
               "pointwise": True},
    }


def ci(obs, digits=4, scale=1):
    lo, hi = obs["ci95"]
    return f'{scale*obs["estimate"]:.{digits}f} [{scale*lo:.{digits}f}, {scale*hi:.{digits}f}]'


def table(headers):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" + "---:|" * (len(headers) - 1)]


def line(*cells):
    return "| " + " | ".join(str(x) for x in cells) + " |"


def a1_report(models):
    text = [
        "## A1 · Table 16 and the competing token", "",
        "Let $w_{0i}$ be the highest-logit non-None token for item $i$ at baseline. The fixed margin is "
        r"$m_f=\ell_N-\ell_{w_0}$, and the dynamic margin is $m_d=\ell_N-\max_{w\ne N}\ell_w$. "
        r"Their difference is the nonnegative competitor gap, $m_f-m_d=\max_{w\ne N}\ell_w-\ell_{w_0}$. "
        "The gap is zero at baseline. The published Margin column used $m_d$. The attribution and the two logits used $w_{0i}$.", "",
        "The replacement table uses the original aggregate cache for 500 T/ORIG items per model. Baseline rows list absolute logits, DLA and MIRAGE. "
        "Intervention rows list logit shifts, DLA shifts and MIRAGE shifts. Other combines the $H_X$-only and remaining attention heads. "
        "The signed DLA residual is the change in reconstruction residuals. The fixed-margin identity holds across every row within stored rounding.", "",
        *table(["Model · condition", "z (Δ)", "Fixed (Δ)", "Dynamic (Δ)", "None / w₀", "Entropy / cosine",
                "Dir", "Shared", "Other", "MLP", "DLA sum", "Δ DLA − Δ fixed", "Rule MIRAGE"]),
    ]
    for model in ("gemma3_4b", "qwen3vl"):
        a = models[model]
        for key, row in a["conditions"].items():
            base = key == "baseline_ORIG"
            d = row["dla_parts" if base else "dla_delta_parts"]
            summed = row["dla_sum" if base else "dla_delta_sum"]
            lnone = row["logit_none" if base else "delta_logit_none"]
            lwbase = row["logit_w_base" if base else "delta_logit_w_base"]
            mir = f'{row["mirage_pct_rule"]:.1f}%' if base else f'{row["delta_mirage_pp_rule"]:+.1f} pp'
            text.append(line(f"{NAMES[model]} · {CONDITIONS[key]}",
                             f'{row["z"]:.4f} ({row["delta_z"]:+.4f})',
                             f'{row["fixed"]:.4f} ({row["delta_fixed"]:+.4f})',
                             f'{row["dynamic"]:.4f} ({row["delta_dynamic"]:+.4f})', f'{lnone:+.4f} / {lwbase:+.4f}',
                             f'{row["entropy"]:.4f} / {row["final_cos_vs_base"]:.4f}',
                             f'{d["direct_h_dl"]:+.4f}', f'{d["shared_switch_heads"]:+.4f}',
                             f'{d["hx_only_heads"]+d["other_downstream_heads"]:+.4f}',
                             f'{d["downstream_mlps"]:+.4f}', f'{summed:+.4f}',
                             f'{row["dla_delta_minus_fixed_delta"]:+.4f}', mir))
    g = models["gemma3_4b"]["conditions"]["steer_d_probe_raw"]
    text += ["", f'Gemma +4 raw probe lowers the baseline competitor by {abs(g["delta_logit_w_base"]):.4f} logits '
             f'and lowers the None logit by {abs(g["delta_logit_none"]):.4f}. On inputs where a stronger non-None '
             f'competitor overtakes the baseline token, this creates an average gap of {g["competitor_gap"]:.4f} logits '
             f'across the full sample. The fixed gain is {g["delta_fixed"]:+.4f}, the dynamic gain is {g["delta_dynamic"]:+.4f}, '
             f'and the DLA sum is {g["dla_delta_sum"]:+.4f}. The printed Table 16 components are individually rounded. '
             'The underlying attribution projects float32 components from BF16 forward states and carries the measured reconstruction residual.', ""]
    for model, a in models.items():
        error = max(r["max_abs_reconstruction_error"] for r in a["conditions"].values())
        text += [f'{NAMES[model]} original maximum per-item reconstruction error was {error:.5f} logits.', ""]
        replay = a["GPU0_replay"]
        if not replay:
            text += ["Replay estimates and token-switch counts are pending. The original diagnostic cache contains aggregate means.", ""]
            continue
        text += [f'{NAMES[model]} GPU 0 replay. Brackets give paired 95% intervals.', "",
                 *table(["Condition", "Competitor changed", "Δ fixed", "Δ dynamic", "Δ DLA", "Cosine"])]
        for key, row in replay["conditions"].items():
            text.append(line(CONDITIONS[key], f'{row["n_competitor_changed"]}/{replay["n"]}', ci(row["delta_m_fixed"]),
                             ci(row["delta_m_dyn"]), ci(row["delta_dla_sum"]), ci(row["cosine"])))
        text.append("")
        if model == "gemma3_4b" and a["competitor_token_audit"]:
            raw = a["competitor_token_audit"]["steer_d_probe_raw"]
            first, second = raw["top_changed_pairs"][:2]
            text += [
                f'Under the Gemma raw probe, {raw["n_strictly_higher"]}/{replay["n"]} inputs had a strictly higher competitor. '
                f'The mean competitor gap was {ci(raw["competitor_gap"])} logits. The most frequent transitions were '
                f'{first["base_token"]!r} to {first["steered_token"]!r} ({first["count"]}) and '
                f'{second["base_token"]!r} to {second["steered_token"]!r} ({second["count"]}). '
                f'The margin excludes the canonical {replay["none_token"]!r} token ID {replay["none_id"]}. '
                'Leading-space variants remain eligible competitors. These token changes include tokenization variants of the same word.', "",
            ]
    return text


def a2_report(models):
    text = [
        "## A2 · Covariance regularization and logistic regression", "",
        r"Figure 8’s principal series used centered raw residuals divided by a single scalar RMS training SD $s$. The scalar"
        r" scaling preserves geometry and changes the summed raw-space penalty to $\lambda_{\rm raw}=W s^2\lambda_{\rm old}$,"
        r" where $W$ is the sum of training weights. The plotted infinity endpoint uses $T-(O+S)/2$. Its cosine with the frozen"
        f" E3 $T-O$ direction is {OLD['qwen3vl']['cos_dmd_os_vs_e3']:.4f} for Qwen and {OLD['gemma3_4b']['cos_dmd_os_vs_e3']:.4f} for Gemma."
        " The finite standardized series divides weights by feature SD before scoring. At its last penalty, the raw-mapped"
        f" cosine with the pooled mean difference is {OLD['qwen3vl']['std_curve'][-1]['cos_raw_vs_dmd_os']:.4f} for Qwen and"
        f" {OLD['gemma3_4b']['std_curve'][-1]['cos_raw_vs_dmd_os']:.4f} for Gemma. The standardized series stops there.", "",
        r"For centered raw features $x_i$, positive prevalence $\pi$, and summed logistic loss, the slope satisfies "
        r"$\lambda w=\sum_i x_i(y_i-\sigma(w^\top x_i+b))$. As $\lambda\to\infty$, $w\to0$ and "
        r"$b\to\operatorname{logit}(\pi)$ by the unpenalized intercept condition. The right-hand side tends to "
        r"$n\pi(1-\pi)\Delta\mu$. For standardized features $D^{-1}x_i$ the right-hand side tends to a vector proportional "
        r"to $D^{-1}\Delta\mu$. Applying the score-preserving map $w_{\rm raw}=D^{-1}w_{\rm std}$ gives "
        r"$D^{-2}\Delta\mu$. In raw coordinates, standardized LR penalizes $\|Dw_{\rm raw}\|^2$. These limits "
        "describe unit directions because the unnormalized coefficients approach zero.", "",
        r"The pooled covariance uses E7 T/ORIG as positive and O/ORIG as negative, with equal class sizes and "
        r"each class centered at its own mean. This matches the frozen E3 contrast. Set "
        r"$a=\alpha\operatorname{tr}(\Sigma)/d$ and compute $d_\alpha=\operatorname{unit}[(\Sigma+aI)^{-1}\Delta\mu]$. "
        r"The measured inverse-covariance endpoint uses $a=0$. Multiplying the inverse by $a$ shows that the "
        r"infinity endpoint is $\operatorname{unit}(\Delta\mu)$. The covariance family and the two logistic paths are distinct estimators.", "",
        r"If $\Sigma=Q\operatorname{diag}(s_j)Q^\top$, the regularized solution weights the mean difference in each "
        r"eigenvector by $(s_j+a)^{-1}$. At $a=0$, whitening the residual by $\Sigma^{-1/2}$ and taking the mean "
        r"difference in that space gives $\Sigma^{-1/2}\Delta\mu$. Mapping the resulting score back to raw coordinates "
        r"gives $\Sigma^{-1}\Delta\mu$. Feature standardization instead uses the diagonal matrix $D$ of marginal "
        "training standard deviations. The standardized logistic objective inherits that diagonal scaling.", "",
        "The 95% intervals resample held-out questions at fixed directions using 2,000 seed-0 draws. GQA-B takes T as positive "
        "and S as negative among native asserted responses. VizWiz uses all 1,000 frozen answerability labels. Each prompt’s "
        "R² is squared Pearson correlation on 6,000 T/O/S items with a shared bootstrap weight per question and matched-prompt "
        "E1 states and z. Historical Exp3 used ORIG residual scores with both ORIG and AUDIT switch targets.", "",
        r"For standardized LR, the coordinate limit cosine compares $d_{\rm std}$ with $D^{-1}\Delta\mu$, and "
        r"the mapped limit cosine compares $d_{\rm raw}$ with $D^{-2}\Delta\mu$. The MD column compares $d_{\rm raw}$ "
        r"with $\Delta\mu$. Finite LR rows use float64 numerical solutions. The structured summary records the "
        "termination status and relative preconditioned gradient for every fitted point.", "",
    ]
    for model, record in models.items():
        a, live = record["cached_sweeps"], record["GPU0_steering"]
        text += [f"### {NAMES[model]}", "",
                 f'L{a["layer"]}, {a["n_train_pairs"]:,} training pairs, mean covariance eigenvalue {a["trace_over_d"]:.8g}, '
                 f'mean-difference norm {a["delta_mu_norm"]:.8g}, E7 MD cosine with frozen E3 MD {a["cos_e7_md_with_frozen_e3_md"]:.8f}, '
                 f'intervention norm {a["steering_target_norm"]:.6f}.', ""]
        for title, key in (("Covariance", "covariance"), ("Raw LR", "raw_lr"), ("Standardized LR", "standardized_lr")):
            text += [f"**{title}**", "", *table(["α (trace units) or λ (sum loss)", "Cos vs MD", "Cos vs raw probe",
                                                "Coordinate cos vs limit", "Mapped cos vs raw limit",
                                                "GQA-B AUROC", "VizWiz AUROC", "ORIG R²", "AUDIT R²"])]
            for row in a[key]:
                param = row.get("alpha_trace_units", row.get("penalty_sum_bce"))
                geom = [f'{row[k]:.6f}' if k in row else "—" for k in
                        ("cos_raw_md", "cos_raw_probe_raw", "cos_coordinate_with_limit", "cos_raw_with_raw_limit")]
                text.append(line(param, *geom, *(ci(row[k]) for k in
                                                 ("gqa_b_asserted_auroc", "vizwiz_auroc", "r2_z_ORIG", "r2_z_AUDIT"))))
            text.append("")
        if not live:
            text += ["New GPU 0 steering and check agreement are pending. The structured summary retains independently "
                     "computed agreement statistics for the archived Exp3 interventions.", ""]
            continue
        text += ["GPU 0 steering uses 500 paired T/ORIG questions and the norm above. MIRAGE agreement compares the "
                 "binary rule and Torchcast decisions. Full agreement uses all behavior labels.", "",
                 *table(["Intervention", "Δ z", "Δ dynamic margin", "Δ rule MIRAGE (pp)",
                         "Δ Torchcast MIRAGE (pp)", "MIRAGE agreement (%)", "Full agreement (%)"])]
        for name, row in live["conditions"].items():
            text.append(line(name, ci(row["delta_z"]), ci(row["delta_m_dyn"]), ci(row["delta_rule_MIRAGE_pp"], 2),
                             ci(row["delta_Torchcast_MIRAGE_pp"], 2), ci(row["mirage_agreement"], 2),
                             ci(row["full_label_agreement"], 2)))
        text.append("")
    return text


def a3_report(models):
    text = [
        "## A3 · VizWiz non-inferiority and equivalence", "",
        "The MD direction and layer are selected using GQA, with 6,531 fit and 1,469 disjoint calibration questions. "
        "Qwen uses T−S at L23 and Gemma uses T−O at L21. Both methods use unlabeled target rejection quantiles. "
        "Frozen VizWiz labels enter evaluation only. The paired image bootstrap includes all 1,000 images, with one question per image. "
        "Thresholds are fixed inside bootstrap replicates. Positive MD-minus-margin differences favor Output Logit Margin.", "",
        r"For each bound $\delta$, non-inferiority tests $H_0:\Delta\ge\delta$. TOST also tests $H_0:\Delta\le-\delta$. "
        r"The one-sided percentile-bootstrap p values use $(1+k)/2001$, where $k$ counts bootstrap replicates in the "
        r"relevant null tail. TOST uses the larger one-sided p value. The 90% percentile CI must lie strictly inside "
        r"$(-\delta,+\delta)$ for equivalence. These pointwise comparisons treat the three requested margins as sensitivity thresholds.", "",
        *table(["Model · endpoint", "Δ pp", "Paired 95% CI", "Paired 90% CI", "NI p at 2 / 3 / 5 pp",
                "TOST p at 2 / 3 / 5 pp", "Equivalent bounds (pp)"]),
    ]
    for model, row in models.items():
        for key, s in row["analyzed"]["image"]["delta_pp"].items():
            bounds = s["margins_pp"]
            p = [" / ".join(f'{b[k]:.6f}' for b in bounds.values()) for k in ("p_noninferiority", "p_tost")]
            equiv = ", ".join(k for k, v in bounds.items() if v["equivalent_90ci"]) or "—"
            intervals = ["[" + ", ".join(f"{v:.6f}" for v in s[k]) + "]" for k in ("ci95", "ci90")]
            text.append(line(f"{NAMES[model]} · {key}", f'{s["estimate"]:+.6f}', *intervals, *p, equiv))
    text += ["", "At 5 pp Qwen meets equivalence at all three endpoints. At 3 pp it meets equivalence on AUC20. "
             "Gemma meets non-inferiority at 2 pp on all three endpoints and equivalence at 5 pp on AUC20. "
             "Gemma’s 5% and 10% harm intervals extend beyond the favorable −5 pp equivalence bound.", "",
             *table(["Model", "Population", "MD AUROC", "Output Margin AUROC", "Paired AUROC Δ"])]
    for model, row in models.items():
        for pop, s in row["analyzed"]["image"]["ranking_AUROC"].items():
            text.append(line(NAMES[model], pop, ci(s[MD]), ci(s[MARGIN]), ci(s["MD_minus_margin"])))
    text += ["", *table(["Model", "Method", "Direct GQA τ80 harm %", "Unlabeled target q40 harm %", "Max target grid harm %"])]
    for model, row in models.items():
        info = row["analyzed"]["image"]
        for key in (MD, MARGIN):
            harm = [info[regime][key][0]["harm"][0]
                    for regime in ("direct_GQA_tau80", "unlabeled_target_quantile_40pct")]
            text.append(line(NAMES[model], key, *(f'{ci(h, 2, 100)} ({h["numerator"]}/{h["denominator"]})' for h in harm),
                             ci(info["max_grid_harm_pct"][key], 2)))
    text += ["", "AUROC measures ranking without a threshold. Direct GQA τ80 transfer changes the realized VizWiz harm substantially. "
             "The q40 operating point uses target scores alone, and score ties can change the achieved rejection fraction. "
             "AUC20 follows Exp5’s native anchor, matched-harm interpolation, and flat extension past the highest observed grid harm. "
             "All four evaluated grids fall short of 20% harm on the point sample, so each AUC20 estimate includes a flat tail.", ""]
    return text


if __name__ == "__main__":
    data = summary()
    write(OUT / "SUMMARY.json", data)
    text = ["# MIRAGE ARR verification", "", *a1_report(data["A1"]["models"]), *a2_report(data["A2"]["models"]),
            *a3_report(data["A3"]["models"]), "## Provenance", "",
            "- Table 16 and Figure 8 use the v27 appendix and archived v26 Exp2 and Exp3 sources.",
            "- A2 uses frozen E7 and E1 states and the frozen E3 and ACLResidualProbe artifacts.",
            "- A3 reconstructs GQA-selected MD and Output Logit Margin. Its method-level point estimates and 95% intervals reproduce the archived Exp5 results.",
            "- SUMMARY.json records full precision, paired uncertainty, sample counts and GPU memory telemetry.", ""]
    tmp = OUT / "REPORT.tmp"
    tmp.write_text("\n".join(text))
    tmp.replace(OUT / "REPORT.md")
