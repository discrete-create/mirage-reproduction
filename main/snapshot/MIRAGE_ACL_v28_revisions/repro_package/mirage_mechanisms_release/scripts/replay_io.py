"""Read compact scored rows and enforce identical question IDs across paired arms."""
import gzip
import json
from collections import defaultdict


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def paired_groups(rows, ids):
    groups = defaultdict(dict)
    for row in rows:
        arm, qid = row["condition_name"], row["question_id"]
        if qid in groups[arm]:
            raise ValueError(f"Duplicate question {qid} in arm {arm}")
        groups[arm][qid] = row
    if not groups or any(set(arm) != set(ids) for arm in groups.values()):
        raise ValueError("Paired conditions must cover the same cohort")
    return dict(groups)
