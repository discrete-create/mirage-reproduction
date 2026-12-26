"""Combine newly generated W2/W3 records without writing into the reference tree."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODELS = ("qwen3vl", "gemma3_4b")
W2 = Path("MIRAGE_ACL_supp_v26_W2W3")
P0 = Path("MIRAGE_ACL_supp_v25_P0")

def link(target, source):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(source)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    workspace = HERE / "gpu_run"
    out = workspace / "joined_w2_w3"
    for name in ("w2_manifest.json", "box_geometry_10k.json"):
        link(out / "W2_deconfound" / name, project / W2 / "W2_deconfound" / name)
    link(out / "p0/scripts/p0_dmd_cache.pt", project / P0 / "scripts/p0_dmd_cache.pt")
    for model in MODELS:
        pairs = {
            f"W2_deconfound/w2_eval_{model}.pt": f"w2/W2_deconfound/w2_eval_{model}.pt",
            f"W3_baselines_latency/vision_probe_{model}.pt": f"vision_probe/vision_probe_{model}.pt",
            f"W3_baselines_latency/vischeck_{model}_gqa_ho.pt": f"ask_first/vischeck_{model}_all.pt",
            f"W3_baselines_latency/vischeck_{model}_gqa_cal_vw.pt": f"ask_first/vischeck_{model}_all.pt",
            f"W3_baselines_latency/latency_matched_10pct_{model}.json": f"latency/latency_matched_10pct_{model}.json",
            f"p0/P0_5_logit_margin_gate/cal_prefill_{model}.pt": f"cal_prefill/cal_prefill_{model}.pt",
            f"p0/scripts/prefill_cache_{model}.pt": f"test_prefill/scripts/prefill_cache_{model}.pt",
        }
        for dest, source in pairs.items():
            link(out / dest, workspace / source)
    path = W2 / "scripts/analyze_w2_w3.py"
    source = HERE / "gpu_sources" / path
    code = (source if source.exists() else project / path).read_text().replace("@PROJECT_ROOT@", str(project))
    # The calibration loader uses the frozen E7 training shards in the checkout.
    helper_dir = project / P0 / "scripts"
    if not (helper_dir / "run_p0_5b_analyze.py").is_file():
        raise FileNotFoundError(helper_dir / "run_p0_5b_analyze.py")
    code = code.replace("import sys\n", f"import sys\nsys.path.append({str(helper_dir)!r})\n", 1)
    for var, dest in (("OUT_ROOT", out), ("P0_ROOT", out / "p0")):
        code, n = re.subn(rf"^{var}\s*=.*$", f"{var} = Path({str(dest)!r})", code, flags=re.M)
        if n != 1:
            raise RuntimeError(f"Missing {var} in original analyzer")
    script = out / path.name
    script.write_text(code)
    subprocess.run([sys.executable, str(script)], check=True)

if __name__ == "__main__":
    main()
