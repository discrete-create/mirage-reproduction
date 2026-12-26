"""Stage the existing entrypoints with only output paths redirected."""
import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
INPUTS = {
    "nonblack": "MIRAGE_ACL_v29_full2000/s1_nonblack/imgs",
    "same_image": "MIRAGE_ACL_supp_v26_W2W3/W2_deconfound/w2_manifest.json",
    "hx_necessity": "MIRAGE_ACL_v29_full2000/s6_hx_necessity/banks",
    "frozen_latency": "MIRAGE_ACL_submission_full2000_20261217/gate_thresholds.csv",
    "vizwiz_gate": "MIRAGE_ACL_supp_v25/E5_vizwiz_pareto_graded/graded_sample.json",
}

def export(source, target, substitutions, project_root):
    content = source.read_bytes()
    text = content.decode().replace("@PROJECT_ROOT@", str(project_root))
    for name, expression in substitutions.items():
        text, n = re.subn(rf"^{name}\s*=.*$", f"{name} = {expression}", text, flags=re.M)
        if n != 1:
            raise ValueError(f"{source.name}: expected one occurrence of {name}, found {n}")
    target.write_text(text)
    return hashlib.sha256(content).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, default=HERE / "gpu_jobs.tsv")
    parser.add_argument("--project-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    source_root = HERE / "gpu_sources"
    if not source_root.is_dir():
        source_root = root
    dest = HERE / "gpu_run"
    scripts = dest / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for row in args.jobs.read_text().splitlines():
        if row.startswith("#") or not row:
            continue
        name, parent, script, output_var, folder, local_input, *_ = row.split("\t")
        out = dest / folder
        out.mkdir(exist_ok=True)
        source = source_root / parent / script
        target = scripts / f"{name}__{script}"
        digest = export(source, target, {output_var: f"Path({str(out)!r})"}, root)
        if name == "vizwiz_probe":
            # Match analyze_all's fixed shard counts and preserve its ordering.
            text = target.read_text()
            call = "run_capture_shard(args.model, args.gpu, args.shard_idx, args.num_shards)"
            if text.count(call) != 1:
                raise ValueError("Unexpected E7 capture entrypoint")
            text = text.replace(call, """counts = {"qwen3vl": 4, "gemma3_4b": 3}
        for shard in range(counts[args.model]):
            run_capture_shard(args.model, args.gpu, shard, counts[args.model])""")
            target.write_text(text)
        if name == "frozen_latency":
            text = target.read_text().replace("OUT.parent", f"Path({str(root)!r})")
            target.write_text(text)
        if name.startswith("hx_"):
            text = target.read_text().replace(
                "fcntl.flock(wave_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)",
                "fcntl.flock(wave_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)",
                1,
            )
            target.write_text(text)
        if name == "localization_control":
            frozen = root / "MIRAGE_ACL_supp_v25/E2_random_head_control"
            names = ["head_sets.json", "all_head_X_rank4_qwen3vl.safetensors", "all_head_X_rank4_gemma3_4b.safetensors"]
            for filename in names:
                link = out / filename
                if not link.exists():
                    link.symlink_to(frozen / filename)
            path = Path(parent) / "run_e2_analyze.py"
            analysis = scripts / path.name
            source_path = source_root / path
            provenance[path.name] = {"source": str(path), "sha256": export(
                source_path, analysis, {"OUT_DIR": f"Path({str(out)!r})"}, root)}
        if name == "test_prefill":
            (out / "scripts").mkdir(exist_ok=True)
            cache = out / "scripts/p0_dmd_cache.pt"
            if not cache.exists():
                cache.symlink_to(root / "MIRAGE_ACL_supp_v25_P0/scripts/p0_dmd_cache.pt")
        provenance[target.name] = {"source": f"{parent}/{script}", "sha256": digest, "output": folder}
        if local_input:
            target = out / local_input
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(root / INPUTS[name])
    runtime = source_root / "MIRAGE_ACL_v29_full2000/scripts/wave1_runtime.py"
    provenance[runtime.name] = {
        "source": str(runtime.relative_to(source_root)),
        "sha256": export(runtime, scripts / runtime.name, {
            "ROOT": f"Path({str(dest)!r})",
            "TC": f"Path({str(root / 'torchcast_decision_deploy')!r})",
            "ALLOWED": "frozenset('01234567')",
        }, root),
    }
    # Only touch the runtime staged for this queue.
    staged = scripts / runtime.name
    text = staged.read_text().replace('("HOME", "TMPDIR", "TMP", "TEMP")', '("TMPDIR", "TMP", "TEMP")')
    staged.write_text(text)
    (dest / f"source_provenance_{args.jobs.stem}.json").write_text(json.dumps(provenance, indent=2) + "\n")

if __name__ == "__main__":
    main()
