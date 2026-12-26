"""Monitor the MIRAGE queue and start a repair agent only for a concrete failure."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time

from run_queue import ROOT, atomic, digest, read


GPUS = "0,1,2,3,4,5,7"
RECOVERY = ROOT / "recovery"
JOURNAL = RECOVERY / "EVENTS.json"
ATTEMPTS = 2


def living(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.rpartition(") ")[2].split()[0] != "Z"


def failures(status, preflight):
    for model in status["models"]:
        if model["state"] == "failed" and model["stage"] == "registration":
            yield model, "registration", {"state": "failed", "reason": model["reason"]}
        for stage, issue in model.get("stage_issues", {}).items():
            if issue["state"] == "failed" or (preflight and stage == "Preflight" and issue["state"] == "blocked"):
                yield model, stage, issue


def attest_repair(workspace, proof, event_dir):
    """Keep the previous registration and record a verified model-local code change."""
    before = proof["code_sha256"]
    changed = {path: digest(path) for path, old in before.items()
               if digest(path) != old}
    if not changed:
        return False
    if any(not Path(path).resolve().is_relative_to(workspace) for path in changed):
        raise ValueError("Shared queue code changed. Refresh affected registrations before resuming.")
    for path in changed:
        compile(Path(path).read_text(), path, "exec")
    atomic(event_dir / "PRIOR_PREFLIGHT.json", proof)
    atomic(event_dir / "CODE_CHANGE.json", changed)
    atomic(workspace / "FULL_PREFLIGHT.json", {**proof, "code_sha256": {**before, **changed}})
    return True


def invoke_agent(model, stage, issue, journal, phase, skip_write=False):
    workspace = Path(model["workspace"])
    prior = read(workspace / "FULL_PREFLIGHT.json")
    event_dir = RECOVERY / f"{len(journal) + 1:03d}_{model['key']}_{stage}"
    event_dir.mkdir(parents=True, exist_ok=True)
    event = {"time": time.time(), "phase": phase, "model": model["key"], "stage": stage,
             "workspace": str(workspace), "issue": issue, "request": str(event_dir / "REQUEST.json")}
    atomic(event_dir / "REQUEST.json", event)
    journal.append(event)
    atomic(JOURNAL, journal)
    print(f"Activating repair agent for {model['key']}/{stage}", flush=True)
    prompt = f"""Diagnose the local MIRAGE queue failure recorded at {event['request']}.
This is an authorized repair of one research model workspace. Inspect the failed log and its worker logs.
Only edit versioned Python code in {workspace}, only for a demonstrated implementation error.
Do not edit datasets, prompts, labels, ranking or benchmark outputs, locks, GPU IDs or receipts.
Do not kill any process, start/restart GPU jobs, or affect other workspaces.
The immutable protocol independently screens all 8000 training questions for each modality,
tests all 2000 held-out questions and uses only physical GPUs 0-5 and 7. Keep its experimental semantics.
Use CPU-only verification. If the failure was temporary, data-related, or needs a shared code change,
report that clearly and leave files in place. Record the cause, exact code changed and verification."""
    try:
        with (event_dir / "AGENT.log").open("wb") as stream:
            proc = subprocess.run(
                ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-s",
                 "read-only" if skip_write else "workspace-write", "-C", str(workspace),
                 "-o", str(event_dir / "FINDING.md"), prompt],
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, timeout=1200,
            )
        changed = not skip_write and attest_repair(workspace, prior, event_dir)
        event.update(agent_exit=proc.returncode, repaired_code=changed)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        event.update(agent_error=str(error), repaired_code=False)
    atomic(event_dir / "RESULT.json", event)
    atomic(JOURNAL, journal)


def status():
    return read(ROOT / "QUEUE_STATUS.json")


def launch(through):
    args = [sys.executable, "-Bu", str(ROOT / "run_queue.py"), "run", "--through", through, "--gpus", GPUS]
    with (ROOT / f"{'GPU_PREFLIGHT' if through == 'Preflight' else 'FORMAL'}_RUN.log").open("ab") as log:
        return subprocess.Popen(args, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def monitor(pid, phase, journal, child=None, after=None):
    seen = set()
    attempts = Counter((r["phase"], r["model"], r["stage"]) for r in journal)
    while True:
        running = child.poll() is None if child is not None else living(pid)
        snapshot = status()
        if snapshot["updated_utc"] == after:
            if not running:
                return
            time.sleep(3)
            continue
        for model, stage, issue in failures(snapshot, phase == "Preflight"):
            key = phase, model["key"], stage
            if key not in seen and attempts[key] < ATTEMPTS:
                seen.add(key)
                attempts[key] += 1
                # A fault elsewhere may have left this model running a valid stage.
                read_only = model["state"] == "running"
                invoke_agent(model, stage, issue, journal, phase, read_only)
        if not running:
            return
        time.sleep(12)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-pid", type=int, required=True)
    args = parser.parse_args()
    journal = read(JOURNAL) if JOURNAL.is_file() else []
    monitor(args.preflight_pid, "Preflight", journal)

    for through in ("Preflight", "E4SExpanded"):
        if through == "E4SExpanded":
            smoke = ROOT / "MIMO_GRADIENT_SMOKE.json"
            pid_file = ROOT / "MIMO_GRADIENT_SMOKE.pid"
            if pid_file.is_file():
                while living(int(pid_file.read_text())):
                    time.sleep(5)
            if not smoke.is_file() or not read(smoke).get("passed"):
                model = next(row for row in status()["models"] if row["key"] == "mimo_vl7b")
                issue = {"state": "failed", "log": str(ROOT / "MIMO_GRADIENT_SMOKE.log"),
                         "reason": "The historical numerical replay did not pass."}
                invoke_agent(model, "GradientSmoke", issue, journal, "Preflight", skip_write=True)
                return 1
        for attempt in range(ATTEMPTS + 1):
            done = all(through in model.get("completed", []) for model in status()["models"])
            if done:
                break
            if attempt == ATTEMPTS:
                print(f"{through}: unresolved stages after repair attempts", flush=True)
                return 1
            previous = status()["updated_utc"]
            child = launch(through)
            monitor(child.pid, through, journal, child, after=previous)
    print("All models completed through E4 and the expanded S controls.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
