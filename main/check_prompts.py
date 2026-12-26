"""Check the dataset templates against the frozen experiment configurations and training records."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(dataset, work):
    prompts = load(dataset / "data/prompts.json")
    expected = {"M": prompts["M"], "R": prompts["R1_natural"]}
    for model, directory in load(ROOT / "model_dirs.json").items():
        root = work / directory
        for name in ("CONFIG.json", "NATIVE_CONFIG.json"):
            settings = load(root / name)["prompts"]
            for key, value in expected.items():
                if settings[key] != value:
                    raise ValueError(f"{model} {name} {key} differs from the dataset")
        mattr = root / "results/MAttr"
        for view in ("T", "X"):
            counts = {"M": 0, "R": 0}
            file = mattr / view / "data/TRAIN_TARGETS_J16.jsonl"
            with file.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    key = row["condition"]
                    if row["prompt"] != expected[key]:
                        raise ValueError(f"{model} {view} {row['group_id']} {key} prompt mismatch")
                    counts[key] += 1
            if not counts["R"] or counts["M"] != counts["R"]:
                raise ValueError(f"{model} {view} incomplete target pairs")
            print(f"{model} {view} verified {counts['R']} M/R pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    args = parser.parse_args()
    check(args.dataset, args.work)
