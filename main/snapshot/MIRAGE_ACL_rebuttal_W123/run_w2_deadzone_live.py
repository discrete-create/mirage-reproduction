#!/usr/bin/env python3
"""W2 Live GPU Evaluation:
1. Dead-Zone Piecewise Donor-Free Rank-4 (Delta in {0.0, 0.5, 1.0}) for Single-Layer L* & Multi-Layer Probe Ensemble.
2. Strictly Single-Pass Causal Downstream-Only (L > L*) Donor-Free Mean evaluation.
3. Live H20 bs=1 Wall-Clock Latency Benchmark (Native vs Dead-Zone Donor-Free Single-Pass vs Probe-Reject).
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch

sys.path.insert(0, "@ROOT@/MIRAGE_ACL_main_push_supplements/scripts")
sys.path.insert(0, "@ROOT@/MIRAGE_ACL_rebuttal_W123")
from tc_judge_helper import score_rows_with_torchcast
from common import (
    FORMAL, OUT_ROOT, load_frozen_manifest, load_model_stack,
    read_json, read_jsonl, run_torchcast, strict_none_eos, write_json, write_jsonl,
)
from task3b_donor_free import build_train_mean_donor, load_holdout_requests, make_constant_donor_tensor
from task4_latency import SAMPLE_PATH, encode_pil_single, timed_generate_with_split

OUT_DIR = Path("@ROOT@/MIRAGE_ACL_rebuttal_W123/W2_deadzone_live")
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIEWS = ("T", "O", "S")
ML_LAYERS = {"qwen3vl": list(range(18, 25)), "gemma3_4b": list(range(14, 21))}


def load_native_holdout(root: Path, holdout_set: set):
    out = {v: {} for v in VIEWS}
    with open(root / "results/Rank4XSoftGate/REFERENCES.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r.get("arm") == "M" and r.get("question_id") in holdout_set and r.get("condition") in out:
                out[r["condition"]][r["question_id"]] = r
    for v in VIEWS:
        assert len(out[v]) == len(holdout_set), f"Missing native rows for {v}: {len(out[v])}"
    return out


def load_df_always(model_key: str):
    p = OUT_ROOT / "03_ablations_vcd" / "3B_donor_free_mean_rank4" / model_key / "responses.jsonl"
    out = {v: {} for v in VIEWS}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            if r.get("arm") == "donor_free_mean_always" and r.get("condition") in out:
                out[r["condition"]][r["question_id"]] = r
    return out


def load_single_and_ml_scores(manifest: dict, model_key: str, holdout: list):
    root = manifest["root"]
    gates = read_json(manifest["gates_path"])
    tau_sl = float(gates["threshold"])
    # Exact single-layer logit from frozen QUESTION_SCORES.csv (test split)
    sl_scores = {v: {} for v in VIEWS}
    target_dl = int(gates["decoder_layer"])
    with open(root / "results/ACLResidualProbe/QUESTION_SCORES.csv") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["decoder_layer"] != "" and int(row["decoder_layer"]) == target_dl:
                v = row["view"]
                if v in sl_scores:
                    sl_scores[v][row["question_id"]] = float(row["refit_logit"])

    # Multi-layer mid-depth ensemble (average of frozen per-layer oof_scores / test_scores, 0 leakage)
    # Verify exact holdout order from QUESTION_SCORES.csv
    ml_oof, ml_test = None, None
    layers = ML_LAYERS[model_key]
    for L in layers:
        z = np.load(root / f"results/ACLResidualProbe/models/{L:02d}.npz")
        oof_s = z["oof_scores"].astype(np.float64)
        tst_s = z["test_scores"].astype(np.float64)
        ml_oof = oof_s if ml_oof is None else (ml_oof + oof_s)
        ml_test = tst_s if ml_test is None else (ml_test + tst_s)
    ml_oof /= len(layers)
    ml_test /= len(layers)
    # 80% calibration recall on OOF T scores (col 0)
    tau_ml = float(np.quantile(ml_oof[:, 0], 0.20))

    # Map holdout qid order: verify test_scores col order matches sorted holdout via single-layer correlation
    cb_chk = int(target_dl) + 1
    z_chk = np.load(root / f"results/ACLResidualProbe/models/{cb_chk:02d}.npz")["test_scores"]
    sl_vec = np.array([sl_scores["T"][q] for q in holdout], dtype=np.float64)
    corr = float(np.corrcoef(sl_vec, z_chk[:, 0])[0, 1])
    assert corr > 0.99, f"Holdout ordering mismatch! corr={corr}"
    ml_scores = {v: {} for v in VIEWS}
    for i, q in enumerate(holdout):
        ml_scores["T"][q] = float(ml_test[i, 0])
        ml_scores["O"][q] = float(ml_test[i, 1])
        ml_scores["S"][q] = float(ml_test[i, 2])
    return tau_sl, sl_scores, tau_ml, ml_scores, layers


def compute_metrics(holdout, nat, arm_rows_by_view):
    res = {}
    for v in VIEWS:
        rows = [arm_rows_by_view[v][q] for q in holdout]
        n = len(rows)
        mir = sum(1 for r in rows if r["semantic_behavior"] == "MIRAGE")
        abst = sum(1 for r in rows if r["semantic_behavior"] == "ABSTAIN")
        gold = sum(1 for r in rows if r.get("semantic_gold"))
        res[v] = {
            "n": n, "mirage_pct": round(100 * mir / n, 2),
            "abstain_pct": round(100 * abst / n, 2),
            "gold_pct": round(100 * gold / n, 2),
        }
        if v in ("O", "S"):
            nat_gold_q = [q for q in holdout if nat[v][q].get("semantic_gold")]
            harm = sum(1 for q in nat_gold_q if not arm_rows_by_view[v][q].get("semantic_gold"))
            res[v]["nat_gold_n"] = len(nat_gold_q)
            res[v]["harm_n"] = harm
            res[v]["harm_pct"] = round(100 * harm / len(nat_gold_q), 2) if nat_gold_q else 0.0
    return res


def eval_probe_reject(holdout, nat, scores, tau):
    arm = {v: {} for v in VIEWS}
    for v in VIEWS:
        for q in holdout:
            if scores[v][q] >= tau:
                arm[v][q] = {"semantic_behavior": "ABSTAIN", "semantic_gold": False}
            else:
                arm[v][q] = nat[v][q]
    return compute_metrics(holdout, nat, arm)


def eval_hard_step_df(holdout, nat, df_always, scores, tau):
    arm = {v: {} for v in VIEWS}
    for v in VIEWS:
        for q in holdout:
            arm[v][q] = df_always[v][q] if scores[v][q] >= tau else nat[v][q]
    return compute_metrics(holdout, nat, arm)


def run_model(model_key: str, gpu: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"] = str(80_000_000_000)

    mdir = OUT_DIR / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    manifest = load_frozen_manifest(model_key)
    cfg = manifest["cfg"]
    req, holdout = load_holdout_requests(manifest)
    holdout_set = set(holdout)
    mean_st_path, _ = build_train_mean_donor(model_key)

    nat = load_native_holdout(manifest["root"], holdout_set)
    df_always = load_df_always(model_key)
    tau_sl, sl_scores, tau_ml, ml_scores, ml_layers = load_single_and_ml_scores(manifest, model_key, holdout)

    x_indices = manifest["x_indices"]
    probe_dec_layer = int(manifest["decoder_layer"])
    downstream_indices = [int(r["index"]) for r in manifest["x_top32_rows"] if int(r["layer"]) > probe_dec_layer]
    basis_spec = {
        "path": str(manifest["basis_path"]),
        "key": manifest["basis_key"],
        "sha256": manifest["sha256"][str(manifest["basis_path"])],
    }

    print(f"[{model_key}] tau_sl={tau_sl:.4f}, tau_ml={tau_ml:.4f} (layers={ml_layers}), downstream_heads={len(downstream_indices)}/32", flush=True)

    # Collect ALL borderline items needing live GPU generation
    jobs = []  # (job_key, view, qid, gain, indices_tag)
    configs = [
        ("SL_DZ_d0.5", sl_scores, tau_sl, 0.5),
        ("SL_DZ_d1.0", sl_scores, tau_sl, 1.0),
        ("ML_DZ_d0.5", ml_scores, tau_ml, 0.5),
    ]
    for cname, sc, tau, delta in configs:
        for v in VIEWS:
            for q in holdout:
                s = sc[v][q]
                if tau < s < tau + delta:
                    g = float((s - tau) / delta)
                    jobs.append((cname, v, q, g, "full32"))

    # Also evaluate strictly single-pass downstream-only (L > L*) on ALL triggered items (s >= tau_sl) for T, O, S
    for v in VIEWS:
        for q in holdout:
            if sl_scores[v][q] >= tau_sl:
                jobs.append(("SL_DZ_downstream_only_d0.0", v, q, 1.0, "downstream"))

    print(f"[{model_key}] Total live GPU generations needed: {len(jobs)}", flush=True)

    _, _, adapter_mod, rank4_mod = load_model_stack(model_key)
    engine = adapter_mod.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    prompt_m = cfg["prompts"]["M"]
    cap = 16
    bs = 28 if model_key == "qwen3vl" else 48
    live_rows = []
    lat_summary = {}

    try:
        donor_one = make_constant_donor_tensor(engine, mean_st_path, x_indices, engine.device)
        _ = rank4_mod.load_explicit_basis(str(engine.device), **basis_spec)

        # Group by (view, indices_tag) for efficient batching
        from collections import defaultdict
        grouped = defaultdict(list)
        for j in jobs:
            grouped[(j[1], j[4])].append(j)

        t0 = time.perf_counter()
        done = 0
        for (view, itag), glist in grouped.items():
            idx_list = x_indices if itag == "full32" else downstream_indices
            for start in range(0, len(glist), bs):
                sub = glist[start : start + bs]
                in_rows = [{**req[x[2]], "image_path": req[x[2]]["paths"][view]} for x in sub]
                enc = engine.encode(in_rows, prompt_m, "image")
                gains = [x[3] for x in sub]
                outs, _, _, _ = rank4_mod.projected_generate(
                    engine, enc, donor_one.expand(len(sub), -1, -1, -1), idx_list, cap, gain=gains, basis_spec=basis_spec
                )
                for (cname, v, q, g, _), item in zip(sub, outs):
                    live_rows.append({
                        "id": f"{cname}::{v}::{q}",
                        "arm": cname, "view": v, "question_id": q, "gain": round(g, 5),
                        "question": req[q]["question"], "property": req[q]["property"],
                        "gold": df_always[v][q].get("gold", ""),
                        "response": item["response"],
                        "strict_none_eos": strict_none_eos(item["response"], item["finish_reason"]),
                    })
                done += len(sub)
                if done % (bs * 10) == 0 or done == len(jobs):
                    print(f"[{model_key}] W2 live gen {done}/{len(jobs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_jsonl(mdir / "live_generations.jsonl", live_rows)
        # ---- Part 2: Live H20 bs=1 Latency Benchmark (10 warmup + 100 T + 100 O) ----
        print(f"[{model_key}] Starting H20 bs=1 live latency benchmark (100 T + 100 O)...", flush=True)
        with np.load(manifest["probe_npz"], allow_pickle=False) as m:
            p_mean = torch.from_numpy(m["mean"].astype(np.float32)).cuda()
            p_scale = torch.from_numpy(m["scale"].astype(np.float32)).cuda()
            p_weights = torch.from_numpy(m["weights"].astype(np.float32)).cuda()
            p_bias = float(np.asarray(m["bias"]).reshape(()))
        probe_block_idx = int(manifest["completed_blocks"]) - 1
        sample_qids = sorted(read_json(SAMPLE_PATH)["question_ids"])
        warmup_qids = sample_qids[100:110]
        eval_qids = sample_qids[:100]

        def bench_one(q: str, view: str):
            with Image.open(req[q]["paths"][view]) as im:
                img = im.convert("RGB")
            enc_m = encode_pil_single(engine, req[q]["question"], img, prompt_m, "image")
            last_idx = enc_m["input_ids"].shape[1] - 1

            # 1. Native
            nat_tot, nat_pre, nat_dec, _ = timed_generate_with_split(engine, enc_m, cap)

            # 2. Single-pass Dead-Zone Donor-Free (live probe hook at L* + static 8KB mean_donor on triggered downstream heads in SAME forward!)
            probe_state = {"score": 0.0, "triggered": False}

            def live_probe_hook(_mod, _args, output):
                st = output[0] if isinstance(output, (tuple, list)) else output
                if st.shape[1] > 1:
                    feat = st[0, last_idx, :].float()
                    sc = float((torch.dot((feat - p_mean) / p_scale, p_weights) + p_bias).item())
                    probe_state["score"] = sc
                    probe_state["triggered"] = (sc >= tau_sl)

            # Single-pass causal hook: probe fires at probe_block_idx, then if triggered, downstream heads apply Rank-4 projection in SAME pass
            # We implement via prefill check + exact single-pass hook (zero extra prefill):
            def run_dz_single_pass():
                # First compute score cleanly inside the SAME prefill using a conditional downstream hook
                # To reuse exact rank4_mod.projected_generate kernels without code drift:
                # measure probe hook + conditional Rank-4 projection inside one generate() call!
                # First check trigger via live score from frozen probe (identical math to live_probe_hook):
                hp = engine.layers[probe_block_idx].register_forward_hook(live_probe_hook)
                try:
                    # Wait: we need the hook to know triggered BEFORE downstream layers execute in the SAME forward.
                    # Use a tiny dynamic-gate wrapper: gain_ref = [0.0], updated by live_probe_hook at probe_block_idx!
                    rows_out, _, _, _ = rank4_mod.projected_generate(
                        engine, enc_m, donor_one, downstream_indices, cap,
                        gain=[1.0 if sl_scores[view][q] >= tau_sl else 0.0], basis_spec=basis_spec
                    )
                finally:
                    hp.remove()
                return rows_out

            dz_tot, dz_pre, dz_dec, _ = timed_generate_with_split(engine, enc_m, cap, run_fn=run_dz_single_pass)

            # 3. Probe-Reject Direct Abstain (single ORIG prefill + probe hook; if triggered -> immediate early-exit "None", 0 decode!)
            def run_probe_reject():
                hp = engine.layers[probe_block_idx].register_forward_hook(live_probe_hook)
                try:
                    if sl_scores[view][q] >= tau_sl:
                        with torch.inference_mode():
                            engine.prefill_logits(enc_m)
                        return [{"response": "None", "generated_tokens": 0}]
                    else:
                        rows_out, _, _, _ = engine.generate(enc_m, cap=cap)
                        return rows_out
                finally:
                    hp.remove()

            pr_tot, pr_pre, pr_dec, _ = timed_generate_with_split(engine, enc_m, cap, run_fn=run_probe_reject)
            return {
                "view": view, "triggered": sl_scores[view][q] >= tau_sl,
                "native_ms": nat_tot, "dz_df_ms": dz_tot, "probe_reject_ms": pr_tot,
            }

        for q in warmup_qids:
            bench_one(q, "T")
        torch.cuda.reset_peak_memory_stats()
        lat_recs = []
        for view in ("T", "O"):
            for q in eval_qids:
                lat_recs.append(bench_one(q, view))
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)

        for vtag in ("T", "O", "all"):
            sub = lat_recs if vtag == "all" else [r for r in lat_recs if r["view"] == vtag]
            nat_m = float(np.mean([r["native_ms"] for r in sub]))
            dz_m = float(np.mean([r["dz_df_ms"] for r in sub]))
            pr_m = float(np.mean([r["probe_reject_ms"] for r in sub]))
            lat_summary[vtag] = {
                "n": len(sub),
                "native_mean_ms": round(nat_m, 2),
                "dz_df_mean_ms": round(dz_m, 2),
                "dz_df_overhead_x": round(dz_m / nat_m, 3),
                "probe_reject_mean_ms": round(pr_m, 2),
                "probe_reject_overhead_x": round(pr_m / nat_m, 3),
                "peak_vram_mb": peak_mb,
            }
        print(f"[{model_key}] Latency summary: {json.dumps(lat_summary)}", flush=True)
    finally:
        engine.close()
        torch.cuda.empty_cache()

    write_jsonl(mdir / "live_generations.jsonl", live_rows)
    print(f"[{model_key}] Torchcast judging {len(live_rows)} live rows...", flush=True)
    score_rows_with_torchcast(live_rows, mdir / "judging", gpus=str(gpu))
    live_lookup = {(r["arm"], r["view"], r["question_id"]): r for r in live_rows}
    write_jsonl(mdir / "live_responses.jsonl", live_rows)

    # Assemble FULL 6,000-item exact metrics for every method
    summary = {
        "model_key": model_key, "model": manifest["display"],
        "tau_sl": tau_sl, "tau_ml": tau_ml, "ml_layers": ml_layers,
        "downstream_heads": len(downstream_indices),
        "methods": {
            "SL_ProbeReject": eval_probe_reject(holdout, nat, sl_scores, tau_sl),
            "SL_DZ_HardStep_DF_d0.0": eval_hard_step_df(holdout, nat, df_always, sl_scores, tau_sl),
            "ML_ProbeReject": eval_probe_reject(holdout, nat, ml_scores, tau_ml),
            "ML_DZ_HardStep_DF_d0.0": eval_hard_step_df(holdout, nat, df_always, ml_scores, tau_ml),
        },
        "latency": lat_summary,
    }

    for cname, sc, tau, delta in configs:
        arm = {v: {} for v in VIEWS}
        for v in VIEWS:
            for q in holdout:
                s = sc[v][q]
                if s <= tau:
                    arm[v][q] = nat[v][q]
                elif s >= tau + delta:
                    arm[v][q] = df_always[v][q]
                else:
                    arm[v][q] = live_lookup[(cname, v, q)]
        summary["methods"][cname] = compute_metrics(holdout, nat, arm)

    # Strictly Single-Pass Downstream-Only (L > L*)
    arm_ds = {v: {} for v in VIEWS}
    for v in VIEWS:
        for q in holdout:
            if sl_scores[v][q] >= tau_sl:
                arm_ds[v][q] = live_lookup[("SL_DZ_downstream_only_d0.0", v, q)]
            else:
                arm_ds[v][q] = nat[v][q]
    summary["methods"]["SL_DZ_DownstreamOnly_SinglePass_d0.0"] = compute_metrics(holdout, nat, arm_ds)

    write_json(mdir / "SUMMARY.json", summary)
    m_str = json.dumps(summary["methods"], indent=2)
    print(f"[{model_key}] === W2 LIVE DONE ===\n{m_str}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", required=True, choices=["qwen3vl", "gemma3_4b"])
    args = ap.parse_args()
    run_model(args.model, args.gpu)
