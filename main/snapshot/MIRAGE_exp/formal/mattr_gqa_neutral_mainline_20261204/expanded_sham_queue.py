"""Supplement sealed Native and E4 results without stopping the mainline queue."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess
import time

from expanded_sham_data import MANIFEST, RECEIPT
from full_workers import physical_devices
from run_queue import REGISTRY, ROOT, STATUS, atomic, read, settings


STAGES = {"native":"NativeSExpanded", "harm":"E4SExpanded"}
STATE = ROOT / "EXPANDED_SHAM_QUEUE_STATUS.json"


def main(devices):
    models = read(REGISTRY)["models"]
    dataset = read(RECEIPT)
    assert dataset["manifest"] == str(MANIFEST) and dataset["rows"] == 10000
    phases = [(m, phase) for phase in STAGES for m in models]
    old = {(m["key"],p):{"state":"waiting"} for m,p in phases}

    def emit():
        atomic(STATE, {"updated_utc":datetime.now(timezone.utc).isoformat(), "gpu_ids":list(devices),
                      "dataset":str(MANIFEST),
                      "jobs":[{"model":m["key"],"stage":STAGES[p],**old[m["key"],p]} for m,p in phases]})

    while True:
        mainline = {m["key"]:m for m in read(STATUS)["models"]}
        for m,phase in phases:
            key = m["key"],phase
            w = Path(m["workspace"])
            folder = w / "results" / STAGES[phase]
            seal = folder / "COMPLETE.json"
            if seal.is_file():
                old[key] = {"state":"complete","receipt":str(seal)}
            if phase=="harm" and old[m["key"],"native"]["state"]=="failed":
                old[key] = {"state":"blocked","reason":"step 1 supplement failed"}
            source = "Native" if phase=="native" else "E4"
            issue = mainline[m["key"]].get("stage_issues",{}).get(source,{})
            if mainline[m["key"]]["state"] in ("incomplete","failed") and issue.get("state") in ("blocked","failed"):
                old[key] = {"state":"blocked","reason":f"mainline {source} unavailable"}
        emit()
        ready = []
        for m,phase in phases:
            key = m["key"],phase
            if old[key]["state"] != "waiting":
                continue
            base = Path(m["workspace"]) / "results"
            needed = ["Native"] if phase=="native" else ["NativeSExpanded","E4"]
            if all((base/s/"COMPLETE.json").is_file() for s in needed):
                ready.append((m,phase))
        if not ready:
            states = {j["state"] for j in old.values()}
            if states <= {"complete","failed","blocked"}:
                return int(states != {"complete"})
            time.sleep(20)
            continue
        model,phase = ready[0]
        w = Path(model["workspace"])
        folder = w / "results" / STAGES[phase]
        folder.mkdir(parents=True,exist_ok=True)
        log = folder / "RUN.log"
        env = settings(model, "Native" if phase=="native" else STAGES[phase], devices)
        env["MIRAGE_SHAM_PHASE"] = phase
        command = [model["python"], "-Bu", str(ROOT/"expanded_sham_stage.py"), "run",
                   "--gpus", ",".join(map(str,devices))]
        key = model["key"],phase
        with log.open("ab") as fp:
            child = subprocess.Popen(command, cwd=w, env=env, stdout=fp, stderr=subprocess.STDOUT, start_new_session=True)
            old[key] = {"state":"running","log":str(log),"pid":child.pid}
            emit()
            print(f"{key}: {log}",flush=True)
            code = child.wait()
        receipt = folder / "COMPLETE.json"
        old[key] = {"state":"complete","receipt":str(receipt)} if code==0 and receipt.is_file() else {
            "state":"failed","log":str(log),"exit_code":code}
        emit()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus",default="0,5,7")
    args = parser.parse_args()
    with (ROOT/"expanded_sham_queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raise SystemExit(main(physical_devices(args.gpus)))
