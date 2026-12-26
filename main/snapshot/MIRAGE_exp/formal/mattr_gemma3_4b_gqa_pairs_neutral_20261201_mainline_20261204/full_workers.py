"""Bind a versioned model's native worker to the full-source cohort runner."""

import os
from pathlib import Path


def validate_frozen_sources(cfg):
    """Keep data/code fingerprints frozen across the approved document revision."""
    from onevision_protocol import digest, read

    queue = Path(__file__).resolve().with_name("QUEUE.json")
    transition = read(queue).get("documentation_transition", {})
    for path, original in cfg["source_sha256"].items():
        current = digest(path)
        if current == original:
            continue
        if (path != transition.get("manual") or original not in transition.get("archived_hashes", ())
                or current != transition.get("current_sha256")):
            raise ValueError(f"Frozen input changed: {path}")


def physical_devices(raw=None):
    allowed = (0, 1, 2, 3, 4, 5, 7)
    if raw is None:
        return allowed
    devices = tuple(map(int, raw.split(",")))
    if not devices or len(set(devices)) != len(devices) or not set(devices).issubset(allowed):
        raise ValueError(f"Physical GPU IDs must be distinct and belong to {allowed}")
    return devices


def configured_devices():
    return physical_devices(os.environ.get("MIRAGE_QUEUE_GPU_IDS"))


def bind_jobs(jobs, namespace):
    """Keep the actual native decoder batch after any existing recursive OOM retry."""
    raw = jobs._generate_batch

    def generate(cfg, requests, adapter, job):
        return [{**row, "decode_batch_qids": list(job["qids"])} for row in raw(cfg, requests, adapter, job)]

    jobs._generate_batch = generate
    if namespace.get("_generate_batch") is raw:
        namespace["_generate_batch"] = generate

    def capture(cfg, requests, adapter, job):
        from onevision_protocol import ROOT

        if "basis_heads" in job:
            from rank4 import capture_basis
            return capture_basis(jobs, cfg, requests, adapter, job)

        condition, prompt, qids = (job[k] for k in ("condition", "prompt", "qids"))
        encoded = adapter.encode(jobs.inputs_for(requests, qids, condition), cfg["prompts"][prompt], jobs.PACK[condition])
        observed, heads, _, _ = adapter.generate(encoded, capture=True, cap=1)
        input_ids = [r["input_ids"] for r in observed]
        first_tokens = [r["first_token_id"] for r in observed]
        if input_ids != job["expected_prompt_ids"] or first_tokens != job["expected_first_tokens"]:
            differences = [q for i, q in enumerate(qids) if input_ids[i] != job["expected_prompt_ids"][i] or
                           first_tokens[i] != job["expected_first_tokens"][i]]
            raise ValueError(f"Native donor batch replay disagrees for {condition}/{prompt}: {differences}")
        output = Path(job["output"])
        if not output.is_relative_to(ROOT / "results"):
            raise ValueError(f"Invalid donor cache location: {output}")
        active = job["active"]
        jobs.save_take(output, heads[active], [qids[i] for i in active])

    jobs.capture = capture


def bind_pipeline(pipeline):
    import sys

    from full_cohort import native_run
    from rank4 import fit, crossword

    for i, arg in enumerate(sys.argv):
        if arg in ("--gpus", "--gpu"):
            picked = physical_devices(sys.argv[i + 1])
            if not set(picked).issubset(configured_devices()):
                raise ValueError(f"GPU selection {picked} exceeds this run's admitted cards")
    if len(sys.argv) > 1 and sys.argv[1] == "Native":
        from argparse import ArgumentParser
        parser = ArgumentParser(description="Full-source native GQA baseline")
        parser.add_argument("stage", choices=("Native",))
        parser.add_argument("--gpus", required=True)
        args = parser.parse_args()
        return native_run(tuple(map(str, physical_devices(args.gpus))))
    pipeline.STAGES += ("Preflight", "Rank4Fit", "Crossword")
    pipeline.DEPENDENCIES.update(Preflight=(), Rank4Fit=("Native", "MAttr"), Crossword=("Native", "Rank4Fit", "E1"))
    pipeline.DEPENDENCIES["E1"] += ("Rank4Fit",)
    pipeline.HANDLERS.update(Preflight=preflight, Rank4Fit=fit, Crossword=crossword)
    return pipeline.main()


def preflight(cfg, requests, folder, devices):
    from e_controls import patch_arm
    from e_jobs import batches, consistent, generate, source_tools
    from e_pipeline import _core as pipeline
    from full_cohort import row_index, stable_id
    from onevision_protocol import digest, indexed, lines

    # The Native config carries all IDs and the native measured batch profile.
    qids = sorted(cfg["protocol"]["candidate_qids"], key=lambda q: stable_id(["preflight", q]))[:16]
    arms = [{"arm": name, "prompt": name} for name in ("M", "R", "answer_prefix", "uppercase", "french")]
    for c in ("T", "X", "O"):
        arms.extend((patch_arm("M_self", [0], c, donor="M"), patch_arm("M_empty", [], c, donor="R"),
                     patch_arm("F_self", [0], c, prompt="answer_prefix", donor="answer_prefix"),
                     patch_arm("F_from_M", [0], c, prompt="answer_prefix", donor="M"),
                     patch_arm("M_from_R", [0], c, donor="R"),
                     {**patch_arm("M_proj_zero", [0], c, donor="R"), "smoke_rank": 0},
                     {**patch_arm("M_proj_self", [0], c, donor="M"), "smoke_rank": 4},
                     {**patch_arm("M_proj_full", [0], c, donor="R"), "smoke_rank": cfg["geometry"]["head_dim"]}))
    paths = generate(cfg, requests, folder / "native", batches(cfg, requests, ("T", "X", "O"), qids), arms, devices)
    native = row_index(paths)
    checks = []
    for c in ("T", "X", "O"):
        for q in qids:
            for check, base in (("M_self", "M"), ("M_empty", "M"), ("F_self", "answer_prefix"),
                                ("M_proj_zero", "M"), ("M_proj_self", "M"), ("M_proj_full", "M_from_R")):
                original, patched = native[c, base, q], native[c, check, q]
                assert original["output_token_ids"] == patched["output_token_ids"], (c, q, check)
                assert original["finish_reason"] == patched["finish_reason"], (c, q, check)
                expected_norm = original["swap_l2"] or 0
                assert abs(patched["swap_l2"] - expected_norm) < 1e-5, (c, q, check, patched["swap_l2"])
                checks.append({"condition": c, "question_id": q, "identity": check})
    source_tools()
    from g_common import score
    # Exercise the same local judge and memory supervisor used for the main run.
    scored = score(folder, "smoke", lines(paths), indexed(cfg["gold_manifest"]), [int(g) for g in devices])
    out = folder / "SMOKE.json"
    consistent(out, {"qids": qids, "checks": checks, "scored_sha256": digest(scored), "physical_gpu_ids": list(map(int, devices))})
    return pipeline.seal("Preflight", out, paths, scored)
