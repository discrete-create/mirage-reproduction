"""JSONL CLI; importing DecisionPool from runtime.py supplies the Python interface."""
import argparse
import json
from pathlib import Path
import os
import tempfile
from runtime import DecisionPool, MODEL


def main():
    parser = argparse.ArgumentParser(description="Torchcast v1.3: independent GPU replicas, tuned batches, ordered JSONL")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--batch-config", help="optional path to a benchmark-generated batch configuration")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    target = Path(args.output).resolve()
    if target == Path(args.input).resolve():
        parser.error("input and output must be different")
    if target.exists() and not args.overwrite:
        parser.error("output exists; use --overwrite to replace")
    records = []
    with open(args.input, encoding="utf-8") as source:
        for lineno, line in enumerate(source, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    parser.error(f"line {lineno}: {e}")
    if records:
        tuning = json.loads(Path(args.batch_config).read_text()) if args.batch_config else None
        with DecisionPool(args.gpus, args.model, tuning=tuning) as pool:
            results = pool.decide(records)
    else:
        results = []
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            for record in results:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f"Wrote {len(results)} cases to {target}")


if __name__ == "__main__":
    main()
