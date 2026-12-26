"""Register and resume the isolated Qwen R1-neutral GQA queue."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess

from batch_profile import PROFILE
from onevision_protocol import CONFIG, LIMIT, PYTHON, ROOT, SOURCE, atomic, complete, digest, freeze, read, registry, results

QUEUE = ROOT / "QUEUE.json"
STATUS = ROOT / "QUEUE_STATUS.json"
PREFLIGHT = ROOT / "PREFLIGHT.json"
STAGE_PLAN = ROOT / "STAGE_PLAN.json"
STAGES = (
    ("Adapter", None, ()),
    ("Native", "e_pipeline.py", ("Adapter",)),
    ("MAttr", "e_pipeline.py", ("Native",)),
    ("Disjoint", "e_pipeline.py", ("MAttr",)),
    ("E1", "e_pipeline.py", ("Native", "MAttr")),
    ("E5", "e_pipeline.py", ("Native", "MAttr", "E1")),
    ("E2", "e_pipeline.py", ("Native", "MAttr")),
    ("E3", "e_pipeline.py", ("Native", "MAttr")),
    ("E4", "e_pipeline.py", ("Native", "MAttr", "E1")),
    ("E6_packets", "e_pipeline.py", ("E1", "E2", "E4")),
    ("M1", "g_pipeline.py", ("Native", "MAttr", "E1")),
    ("G1", "g_pipeline.py", ("Native", "MAttr", "M1")),
    ("G2", "g_pipeline.py", ("G1",)),
    ("G3", "g_pipeline.py", ("Native", "G1", "E1", "E4", "E5")),
    ("G4", "g_pipeline.py", ("Native", "G2", "G3")),
    ("E6", "review_e6.py", ("E6_packets",)),
)


def write_status(state, current=None, **values):
    atomic(STATUS, {"state": state, "current_stage": current, "model": str(registry()[1]),
                    "updated_utc": datetime.now(timezone.utc).isoformat(), **values})


def verify_adapter():
    folder = results("Adapter")
    proof_path = folder / "GPU_PREFLIGHT.json"
    proof = read(proof_path)
    for file, key in (("adapter.py", "adapter_sha256"),
                      ("model_qwen3vl_8b.py", "model_integration_sha256"),
                      ("adapter_smoke.py", "smoke_sha256")):
        assert digest(ROOT / file) == proof[key], file
    proof["archive_config_sha256"] = digest(SOURCE / "G0/CONFIG.json")
    assert proof["archive_config_sha256"] == proof["native_archive_configuration_sha256"]
    assert proof["revision"] == registry()[3] and Path(proof["model"]) == registry()[1]
    assert proof["complete"] and proof["full_checkpoint_weights"] and proof["device"].startswith("cuda")
    assert set(proof["checks"]) == {"T", "X"} and proof["checks"]["T"]["native_attention_reconstruction"]
    for check in proof["checks"].values():
        assert check["native_self_patch"] and check["teacher_forcing_gate_grad_norm"] > 0
        assert all(all(pair) for pair in check["archive_round_trip_token_match"].values())
    memory_path = folder / "GPU_MEMORY.json"
    memory = read(memory_path)
    assert digest(memory["receipt"]) == memory["sha256"] and memory["whole_card_peak_bytes"] <= LIMIT
    return proof_path, memory_path


def stage_plans(cfg):
    from e_mattr import disjoint_pick, select_pairs
    from e_pipeline import plan
    from e_jobs import request_rows
    from g_analyses import ALPHAS, AUX_GROUPS, SCALES, PROMPTS, _g3_arm
    from g_pipeline import STAGES as G_STAGES
    from native_audit import verify_audit
    from types import SimpleNamespace

    audit = verify_audit()
    req = request_rows(cfg)
    train, holdout, fitted, calibration = (set(cfg[k]) for k in ("train_qids", "holdout_qids", "fit_qids", "calibration_qids"))
    sources = lambda ids: {req[q]["source_image_id"] for q in ids}
    assert train.isdisjoint(holdout) and sources(train).isdisjoint(sources(holdout))
    assert fitted.isdisjoint(calibration) and sources(fitted).isdisjoint(sources(calibration))
    assert (fitted | calibration) <= train
    assert set(cfg["condition_qids"]) == {"T", "S", "O", "X"}
    assert set(cfg["condition_qids"]["S"]) == (fitted | calibration | set(audit["ids"]["val_with_s"]))
    assert cfg["training"]["steps"] == 2000 and cfg["training"]["effective_batch"] == 4
    assert cfg["training"]["top_k"] == 32 and len(cfg["training"]["disjoint_seeds"]) == 3
    assert all("The black rectangle covers a region" not in (p["system"] or "") for p in cfg["prompts"].values())
    assert G_STAGES == ("M1", "G1", "G2", "G3", "G4") and PROMPTS == ("M", "R")
    assert AUX_GROUPS == 5 and len(ALPHAS) == 5 and len(SCALES) == 3
    assert cfg["policy"]["random_groups_g1"] == 10 and cfg["policy"]["random_groups_g3_per_family"] == 2
    scratch = ROOT / "preflight" / "MAttr"
    pools, _, counts = select_pairs(cfg, req, scratch, "p01", results("Native") / "scored.jsonl")
    disjoint, rosters = {}, {c: list(v) for c, v in pools.items()}
    for seed in cfg["training"]["disjoint_seeds"]:
        picked, proof = disjoint_pick(rosters, req, seed)
        assert picked is not None and proof["question_ids_overlap"] == proof["normalized_stems_overlap"] == 0
        disjoint[str(seed)] = proof
    # Build real stage plans on a tiny set of eligible IDs to test arm expansion without GPU work.
    bank = {"R": {name: {"vector": f"R/{name}", "roster": list(range(32))}
                   for name in ("v_raw", "v_ev", "v_ev_O", "v_text",
                                "v_rand_01", "v_rand_02", "v_randheads_01", "v_randheads_02")}}
    probe = SimpleNamespace(cal=cfg["calibration_qids"][:2], main=audit["ids"]["val_with_s"][:2],
                            no_sham=[], holdout=cfg["holdout_qids"][:2],
                            folder=ROOT / "preflight" / "G3", top={"T": list(range(32))})
    sample_cal = _g3_arm(probe, "calibration", probe.folder / "bank.npz", bank)
    sample_holdout = _g3_arm(probe, "heldout", probe.folder / "bank.npz", bank,
                             {"R": {name: {"alpha": 1.0} for name in bank["R"]}})
    assert set(t["condition"] for t in sample_holdout) == set("TSOX")
    assert all(len(t["choices"]) == 8 * 5 + 1 for t in sample_cal)
    assert all(len(t["choices"]) == 8 * 3 + 1 for t in sample_holdout)
    return atomic(STAGE_PLAN, {"config_sha256": digest(CONFIG), "stage_counts": plan(cfg, req),
        "cohort_counts": audit["id_counts"], "source_image_overlap": 0, "training_pairs": counts,
        "disjoint_branches": disjoint, "e1_e2_control_calibration_cap": 512,
        "M1_heldout_count": len(holdout), "G1_random_groups": 10,
        "G2_controls": {"same_rank": 5, "orthogonal_complement": 5, "same_layer_heads": 5},
        "G3_data_directions": 4, "G3_controls": {"same_question": 1, "same_norm_random": 2, "same_layer_heads": 2},
        "G3_calibration_choices_per_question": 8 * 5 + 1, "G3_heldout_choices_per_question": 8 * 3 + 1,
        "G4_conditions": ["T", "S", "O", "X"], "formal_stage_results": "pending"})


def worker_proofs():
    folder = ROOT / "preflight" / "stages"
    proof_path, memory_path = (folder / name for name in ("GPU_WORKER.json", "GPU_MEMORY.json"))
    proof, memory = read(proof_path), read(memory_path)
    assert proof["complete"] and proof["config_sha256"] == digest(CONFIG)
    assert proof["qid"] in read(CONFIG)["fit_qids"]
    assert all(digest(ROOT / path) == expected for path, expected in proof["code_sha256"].items())
    assert digest(memory["receipt"]) == memory["sha256"] and memory["whole_card_peak_bytes"] <= LIMIT
    return proof_path, memory_path


def external_code():
    pair = SOURCE.parent
    formal = pair.parent
    files = [
        SOURCE / f for f in ("patch_common.py", "cluster_stats.py", "review_e2e3.py", "E1/run_e1.py",
                             "E1/live_norm_e1.py", "E4/score.py", "E6/audit.py", "E6/score_sol_review.py",
                             "E6/run_sol_response_review.py")
    ]
    files += [pair / f for f in ("m_short_format_full10000/run_short_m.py",
                                "m_short_format_full10000/review_short_m.py",
                                "mlp_separate_budget_all_templates/gpu_stage.py",
                                "screened_head_mlp_patching_all_templates/run_generation.py")]
    files.extend((formal / "mirage_mechanism_acl_20261127/evidence/judge.py",
                  formal / "mirage_circuits_v22_20261116/src/discovery/training/common.py",
                  formal / "mirage_circuits_v22_20261116/src/discovery/training/train.py",
                  formal / "mirage_circuits_v22_20261116/src/discovery/mattr/sigmoid_topk.py"))
    return {str(p): digest(p) for p in files}


def register():
    cfg = freeze()
    adapter, memory = verify_adapter()
    worker, worker_memory = worker_proofs()
    stage_plans(cfg)
    files = {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))}
    plan = {"model": cfg["model"], "revision": cfg["revision"], "config_sha256": digest(CONFIG),
            "batch_profile": str(PROFILE), "stage_plan_sha256": digest(STAGE_PLAN), "max_gpus": 8,
            "whole_card_limit_bytes": LIMIT, "code_sha256": files, "external_code_sha256": external_code(),
            "stages": [{"name": stage, "entrypoint": entrypoint, "dependencies": list(dependencies),
                        "gpu": stage not in ("Adapter", "Native", "E6_packets", "E6")}
                       for stage, entrypoint, dependencies in STAGES]}
    if QUEUE.exists() and read(QUEUE) != plan:
        existing = read(QUEUE)
        if read(STATUS)["state"] != "queued" or (results("Native") / "COMPLETE.json").is_file():
            raise ValueError("Frozen Qwen queue differs from an already-started plan")
        assert existing["model"] == plan["model"] and existing["config_sha256"] == plan["config_sha256"]
    atomic(QUEUE, plan)
    if not (results("Native") / "COMPLETE.json").exists():
        complete("Adapter", artifacts_sha256={str(p): digest(p) for p in (adapter, memory, worker, worker_memory, PROFILE)},
                 full_checkpoint_weights=True)
    atomic(PREFLIGHT, {"key": "qwen3vl8b", "model": cfg["model"], "revision": cfg["revision"], "state": "ready",
                       "stage": "batch_profile", "batch_profile": str(PROFILE), "cwd": str(ROOT),
                       "command": [str(PYTHON), "-Bu", str(Path(__file__).resolve()), "run"],
                       "status_path": str(STATUS), "queue_sha256": digest(QUEUE),
                       "config_sha256": digest(CONFIG), "stage_plan_sha256": digest(STAGE_PLAN),
                       "eligibility_sha256": digest(results("Native") / "ELIGIBILITY.json"),
                       "adapter_sha256": digest(adapter), "worker_preflight_sha256": digest(worker)})
    write_status("queued", "Native", reason="Preflight complete; awaiting formal multi-model queue start.")
    return PREFLIGHT


def receipt(stage):
    p = results(stage) / "COMPLETE.json"
    if not p.exists():
        return None
    record = read(p)
    assert (record["stage"], record["state"], record["config_sha256"]) == (stage, "complete", digest(CONFIG))
    assert record["artifacts_sha256"] and all(digest(ROOT / name) == expected
        for name, expected in record["artifacts_sha256"].items()), p
    return digest(p)


def run():
    from gpu_admission import available_inventory

    plan = read(QUEUE)
    cfg = freeze()
    assert read(PREFLIGHT)["queue_sha256"] == digest(QUEUE)
    assert plan["config_sha256"] == digest(CONFIG) and plan["model"] == cfg["model"]
    assert plan["stage_plan_sha256"] == digest(STAGE_PLAN)
    assert all(digest(ROOT / name) == checksum for name, checksum in plan["code_sha256"].items())
    assert all(digest(path) == checksum for path, checksum in plan["external_code_sha256"].items())
    completed = {}
    logdir = ROOT / "logs"
    logdir.mkdir(exist_ok=True)
    for spec in plan["stages"]:
        stage = spec["name"]
        if receipt(stage):
            completed[stage] = receipt(stage)
            continue
        assert all(receipt(dep) for dep in spec["dependencies"]), (stage, spec["dependencies"])
        command = [str(PYTHON), "-Bu", str(ROOT / spec["entrypoint"]), stage]
        if spec["gpu"]:
            devices = list(available_inventory())[:plan["max_gpus"]]
            if not devices:
                write_status("blocked", stage, reason="No admitted H20 GPU is available.", completed=completed)
                return 1
            command += ["--gpus", ",".join(map(str, devices))]
        elif stage == "E6":
            reviews = [results(stage) / f"behavior_{side}.csv" for side in ("A", "B")]
            if not all(path.is_file() for path in reviews) and not shutil.which(os.environ.get("MIRAGE_SOL_CODEX_BIN", "codex")):
                write_status("awaiting_review", stage, completed=completed,
                             reason="E6 packets are sealed and await two independent GPT-6.2 Sol review sheets.")
                return 2
        path = logdir / f"{stage}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log"
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
        if not spec["gpu"]:
            env["CUDA_VISIBLE_DEVICES"] = ""
        with path.open("ab") as log:
            process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            write_status("running", stage, completed=completed, log=str(path), stage_pid=process.pid)
            try:
                code = process.wait()
            except BaseException:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=45)
                write_status("paused", stage, completed=completed, log=str(path), reason="Runner interrupted.")
                raise
        if code != 0 or not receipt(stage):
            phase = "awaiting_review" if stage == "E6" else "failed"
            write_status(phase, stage, completed=completed, log=str(path),
                         reason=f"{stage} did not publish a complete receipt (exit {code}).")
            return 1
        completed[stage] = receipt(stage)
    write_status("complete", completed=completed)
    return 0


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "run"))
    opt = cli.parse_args()
    with (ROOT / "QUEUE.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opt.action == "register":
            print(register())
        else:
            signal.signal(signal.SIGTERM, interrupt)
            raise SystemExit(run())
