"""Register or run the Qwen3.5-9B replication through the multi-model queue."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
import os
import shutil
import signal
import subprocess

from gpu_admission import available_inventory
from onevision_protocol import (
    EXPERIMENT_CONFIG, KEY, LIMIT, MODEL, PYTHON, REVISION, ROOT, SHARED, atomic, base_config, checkpoint, digest, read, results,
)
from status import STATUS, write_status

PREFLIGHT = ROOT / "PREFLIGHT.json"
QUEUE = ROOT / "QUEUE.json"
PROFILE = results("Adapter") / "BATCH_PROFILE.json"
ADAPTER = results("Adapter") / "GPU_PREFLIGHT.json"
JUDGE = results("Adapter") / "TORCHCAST_PREFLIGHT.json"
WORKER = results("Adapter") / "GPU_WORKER.json"
NATIVE = results("Adapter") / "NATIVE_WORKER.json"
CHECKPOINT = results("Adapter") / "CHECKPOINT.json"
SHARING = results("Adapter") / "SHARED_GPU_PREFLIGHT.json"

STAGES = (
    ("Native", "native_pipeline.py", ()),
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


def inputs():
    local_files = sorted(ROOT.glob("*.py"))
    reused = [SHARED / name for name in (
        "onevision_protocol.py", "batch_sweep.py", "e_jobs.py", "e_pipeline.py",
        "e_mattr.py", "g_worker.py", "g_pipeline.py", "review_e6.py",
    )]
    return {str(p): digest(p) for p in [*local_files, *reused, MODEL / "download_provenance.json"]}


def register():
    paths = (PROFILE, ADAPTER, JUDGE, WORKER, NATIVE, SHARING)
    profile, proof, judge, worker, native, sharing = reports = tuple(read(path) for path in paths)
    assert all(report["complete"] and report["revision"] == REVISION for report in reports)
    assert all(report["whole_card_peak_bytes"] <= LIMIT for report in reports)
    staged = read(CHECKPOINT)
    assert (staged["revision"], staged["source"]) == (REVISION, str(MODEL))
    assert all(staged[key] == expected for key, expected in checkpoint().items())
    formal_cap = profile["formal_generation_allocator_cap_bytes"]
    assert all(max(row["peak_cuda_reserved_bytes"].values()) <= formal_cap
               for rows in profile["selected"].values() for row in rows)
    assert all(digest(path) == expected for path, expected in profile["report_sha256"].items())
    assert native["candidate_t_cases"] == 10000 and native["source_image_overlap"] == 0
    assert all(native["sample_t_selected"].values())
    assert native["selected_bidirectional_swap_rows"] >= 4
    policy = base_config()["policy"]
    assert policy["gqa_conditions"] == list("TSOX") and policy["skip_stages"] == ["G0"]
    assert (policy["random_groups_g1"], policy["random_groups_g2"], policy["random_groups_g3_per_family"]) == (10, 5, 2)
    assert all(digest(path) == expected for path, expected in proof["source_sha256"].items())
    assert all(digest(path) == expected for path, expected in worker["source_sha256"].items())
    assert sharing["peer_alive_after_workers"] and sharing["peer_baseline_bytes"] > sharing["before_peer_bytes"]
    assert all(digest(path) == expected for report in (judge, native, sharing)
               for path, expected in report["artifacts_sha256"].items())
    assert all(value["hard_self_patch_and_zero_write_exact"]
               and value["training"]["nonzero_finite_gate_gradient"] for value in proof["checks"].values())
    plan = {
        "model": str(MODEL), "revision": REVISION, "stages": list(STAGES), "whole_card_limit_bytes": LIMIT,
        "scope": "formal GQA only", "conditions": policy["gqa_conditions"], "code_sha256": inputs(),
        "g_controls": {
            "G1": {"same_layer_random_heads": 10},
            "G2": {"same_rank_random_subspace": 5, "orthogonal_complement": 5, "same_layer_random_heads": 5},
            "G3": {"same_norm_random_direction": 2, "same_layer_random_heads": 2, "same_question_R1": 1},
            "G4": {"holdout_conditions": list("TSOX")},
        },
        "preflight_sha256": {str(path): digest(path) for path in (*paths, CHECKPOINT)},
    }
    atomic(QUEUE, plan)
    atomic(PREFLIGHT, {
        "key": KEY, "model": str(MODEL), "revision": REVISION, "state": "ready",
        "stage": "batch_profile", "batch_profile": str(PROFILE), "cwd": str(ROOT),
        "command": [str(PYTHON), "-Bu", str(ROOT / "run_queue.py"), "run"],
        "status_path": str(STATUS), "queue_sha256": digest(QUEUE),
        "batch_profile_sha256": digest(PROFILE),
        "whole_card_limit_bytes": LIMIT,
        "whole_card_peak_bytes": max(report["whole_card_peak_bytes"] for report in reports),
        "adapter_sha256": digest(ADAPTER), "torchcast_preflight_sha256": digest(JUDGE),
        "worker_preflight_sha256": digest(WORKER),
        "native_worker_sha256": digest(NATIVE), "checkpoint_sha256": digest(CHECKPOINT),
        "shared_gpu_preflight_sha256": digest(SHARING),
        "native_sample_t_eligibility_counts": judge["sample_eligibility_counts"],
        "native_sample_x_eligibility_counts": native["sample_x_eligibility_counts"],
        "selected_bidirectional_swap_rows": native["selected_bidirectional_swap_rows"],
        "response_protocol": {
            "mode": "official_chat_template_enable_thinking_false",
            "assistant_prefix": proof["identity"]["assistant_prefix"],
            "model_source": proof["identity"]["response_protocol_source"],
            "teacher_forcing_target": "full native generated answer through EOS",
            "geometry": base_config()["geometry"],
        },
    })
    write_status("queued", "Native_T_generation")
    return PREFLIGHT


def receipt(stage):
    path = results(stage) / "COMPLETE.json"
    if not path.is_file():
        return None
    proof = read(path)
    assert proof["state"] == "complete" and proof["stage"] == stage
    assert proof["config_sha256"] == digest(EXPERIMENT_CONFIG)
    assert proof["artifacts_sha256"] and all(digest(ROOT / p) == h for p, h in proof["artifacts_sha256"].items())
    return digest(path)


def run():
    plan = read(QUEUE)
    assert digest(QUEUE) == read(PREFLIGHT)["queue_sha256"] and (plan["model"], plan["revision"]) == (str(MODEL), REVISION)
    assert all(digest(path) == value for path, value in {**plan["code_sha256"], **plan["preflight_sha256"]}.items())
    completed = {}
    for stage, script, dependencies in plan["stages"]:
        blocked_mattr = results("MAttr") / "BLOCKED.json"
        if stage == "Disjoint" and blocked_mattr.is_file() and receipt("MAttr"):
            outcome = read(blocked_mattr)
            reason = f"{outcome['reason']} ({', '.join(outcome['missing_conditions'])})"
            write_status("blocked", "MAttr", completed=completed, reason=reason)
            return 1
        if receipt(stage):
            completed[stage] = receipt(stage)
            continue
        assert all(receipt(dep) for dep in dependencies)
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
        env["HF_MODULES_CACHE"] = str(ROOT / "runtime/hf_modules")
        cmd = [str(PYTHON), "-Bu", str(ROOT / script)]
        if stage != "Native":
            cmd.append(stage)
        if stage in ("E6", "E6_packets"):
            env["CUDA_VISIBLE_DEVICES"] = ""
            if stage == "E6":
                reviews = [results(stage) / f"behavior_{side}.csv" for side in ("A", "B")]
                if not all(p.is_file() for p in reviews) and not shutil.which(os.environ.get("MIRAGE_SOL_CODEX_BIN", "codex")):
                    write_status("awaiting_review", stage, completed=completed,
                                 reason="The sealed E6 packet awaits two independent GPT-6.2 Sol review sheets.")
                    return 2
        else:
            devices = list(available_inventory())
            if not devices:
                write_status("blocked", stage, completed=completed, reason="No admitted H20 GPU is currently available.")
                return 1
            cmd += ["--gpus", ",".join(map(str, devices))]
        if stage == "Native":
            env["MIRAGE_ONEVISION_NEUTRAL_NATIVE"] = "1"
        else:
            env.pop("MIRAGE_ONEVISION_NEUTRAL_NATIVE", None)
        log = ROOT / "logs" / f"{stage}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("ab") as handle:
            process = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            write_status("running", stage, completed=completed, log=str(log), pid=process.pid)
            try:
                code = process.wait()
            except KeyboardInterrupt:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=45)
                write_status("paused", read(STATUS)["current_stage"], completed=completed, log=str(log))
                return 1
        if code or not receipt(stage):
            state = read(STATUS)
            if state["state"] == "blocked":
                return 1
            detail = state["current_stage"]
            last_lines = [line for line in log.read_text(errors="replace").splitlines() if line.strip()]
            reason = last_lines[-1][-600:] if code and last_lines else f"Exit {code} without a complete receipt"
            write_status("failed", detail, completed=completed, log=str(log), reason=reason)
            return 1
        completed[stage] = receipt(stage)
    write_status("complete", completed=completed)
    return 0


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "status"))
    args = parser.parse_args()
    if args.action == "status":
        print(read(STATUS))
    elif args.action == "register":
        print(register())
    else:
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        with (ROOT / "QUEUE.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(run())
