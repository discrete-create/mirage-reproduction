"""Install the anonymized source overlay into a local reproduction workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    args = p.parse_args()
    workspace = args.workspace.resolve()
    root = Path(__file__).resolve().parent / "main"
    manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    for name, entry in manifest.items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid relative path: {name}")
        source = (root / "snapshot" / rel).read_bytes()
        if hashlib.sha256(source).hexdigest() != entry["packaged_sha256"]:
            raise ValueError(f"Source checksum mismatch: {name}")
        target = workspace / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        text = (source.decode().replace("@ROOT@", str(workspace))
                .replace("@RUNTIME_LIB@", "").replace("@PYTHON@", sys.executable))
        target.write_text(text)
    for job in ("MIRAGE_latex_full8000", "MIRAGE_latex_swaps_2000", "MIRAGE_latex_r2_full2000"):
        for folder in ("status", "logs", "cache"):
            (workspace / "experiments" / job / folder).mkdir(parents=True, exist_ok=True)
    print(f"Installed {len(manifest)} source files in {workspace}")


if __name__ == "__main__":
    main()
