"""Prepare or run the full-cohort MIRAGE mainline through step 6."""

from argparse import ArgumentParser
import csv
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from contextlib import suppress
import shutil
import signal
import subprocess
from tempfile import NamedTemporaryFile
import time

from full_workers import physical_devices
from mixed_g import GPU_LANE

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT.parent
SHARED = FORMAL / "mattr_qwen3vl_gqa_pairs_neutral_20261201"
LEGACY = FORMAL / "mattr_gqa_neutral_multimodel_20261201"
REGISTRY = ROOT / "QUEUE.json"
STATUS = ROOT / "QUEUE_STATUS.json"
STAGES = ("Preflight", "Native", "NativeSExpanded", "MAttr", "Disjoint", "Rank4Fit", "E1",
          "E1OneVisionNormBackfill", "E5CrossDonors", "Rank4ModalityAlignment", "E5Crossword",
          "E4", "E4SExpanded", "ACLResidualProbe")
GPU_STAGES = set(STAGES) - {"Rank4ModalityAlignment"}
ACTIVE_MODELS = ("qwen3vl8b", "onevision2", "gemma3_4b", "glm46v_flash", "qwen35_9b")
SUPPLEMENT_SCRIPTS = {
    "E1OneVisionNormBackfill": ("e1_onevision_norm_backfill.py",),
    "E5CrossDonors": ("e5_cross_donors.py",),
    "Rank4ModalityAlignment": ("rank4_modality_alignment.py",),
    "E5Crossword": ("e5_crossword.py",),
    "ACLResidualProbe": ("acl_residual_probe.py", "run"),
}
E1_CONTROL_GROUPS = 5
E5_CONTROL_GROUPS = 5
MIXED = {"Native", "Rank4Fit"}
DEPENDENCIES = {
    "Native": ("Preflight",), "MAttr": ("Native",), "Disjoint": ("MAttr",),
    "NativeSExpanded": ("Native",),
    "Rank4Fit": ("Native", "MAttr"), "E1": ("Native", "MAttr", "Rank4Fit"),
    "E1OneVisionNormBackfill": ("E1",),
    "E5CrossDonors": ("Native", "MAttr", "E1"),
    "Rank4ModalityAlignment": ("MAttr", "Rank4Fit"),
    "E5Crossword": ("Native", "MAttr", "Rank4ModalityAlignment", "E5CrossDonors"),
    "E4": ("Native", "MAttr", "E1"),
    "E4SExpanded": ("NativeSExpanded", "MAttr", "E1", "E4"),
    "ACLResidualProbe": ("Native", "NativeSExpanded"),
}
COMMON = ("full_cohort.py", "full_workers.py", "model_stage.py", "rank4.py")
SCHEDULER_FILES = ("run_queue.py", "mixed_g.py", "expanded_sham_data.py", "expanded_sham_stage.py",
                   "crossword_full_swap.py")
OLD_DATA = ("BATCH_PROFILE.json", "TOKEN_LENGTHS.json", "TOKEN_LENGTHS_M.json", "GPU_PREFLIGHT.json",
            "TORCHCAST_PREFLIGHT.json", "GPU_WORKER.json", "NATIVE_WORKER.json", "CHECKPOINT.json",
            "SHARED_GPU_PREFLIGHT.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as handle:
        return sha256_file(handle)


def sha256_file(handle):
    state = sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        state.update(block)
    return state.hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def persist_file(path, code):
    if path.is_file() and path.read_text() == code:
        return
    if (path.parent / "RUN_STATE.json").exists():
        raise ValueError(f"The versioned workspace has already started: {path}")
    compile(code, str(path), "exec")
    path.write_text(code)


def replace_once(code, before, after):
    if code.count(before) != 1:
        raise ValueError(f"Expected one archived code anchor {before!r}")
    return code.replace(before, after)


def e1_control_code(code):
    code = replace_once(code, "COUNT = RANDOM_GROUPS", f"COUNT = RANDOM_GROUPS\nE1_COUNT = {E1_CONTROL_GROUPS}")
    start, stop = (code.index(f"def {name}(") for name in ("live_controls", "patch_arm"))
    code = code[:start] + code[start:stop].replace("COUNT", "E1_COUNT") + code[stop:]
    start, stop = (code.index(f"def {name}(") for name in ("e1_plan", "e2_plan"))
    stage = code[start:stop]
    stage = replace_once(stage, "controls_for(target, COUNT, SEED + specs * 1024 + k)",
        "controls_for(target, COUNT if k == 32 else E1_COUNT, SEED + specs * 1024 + k)")
    stage = replace_once(stage, '            if limitation:\n                gaps[c][f"uniform_k{k}"]',
        '            if limitation and len(masks) < E1_COUNT:\n                gaps[c][f"uniform_k{k}"]')
    stage = replace_once(stage, 'highs(energy[c], ranked[:32], COUNT,', 'highs(energy[c], ranked[:32], E1_COUNT,')
    stage = replace_once(stage, 'len(high_by[c]) < COUNT:', 'len(high_by[c]) < E1_COUNT:')
    stage = replace_once(stage, '("uniform", uniforms[c]["32"]),', '("uniform", uniforms[c]["32"][:E1_COUNT]),')
    return code[:start] + stage + code[stop:]


def e5_control_reuse_code(code):
    code = replace_once(code, '    same_masks = read(e1 / "UNIFORM_HEADS.json")',
        '    same_masks = read(e1 / "UNIFORM_HEADS.json")\n'
        '    already_generated = {(arm["condition"], arm["arm"]) for arm in read(e1 / "ARMS.json")["arms"]}')
    return replace_once(code, '''                masks, limitation = same_masks[c][:COUNT], None
                for i in range(len(masks)):
                    reuse[c, f"forward_k032_uniform_{i:03d}"] = f"{label}_uniform_{i:03d}"''',
        '''                masks = same_masks[c][:COUNT]
                limitation = f"Only {len(masks)} distinct feasible controls" if len(masks) < COUNT else None
                for i, group in enumerate(masks):
                    earlier = (c, f"forward_k032_uniform_{i:03d}")
                    name = f"{label}_uniform_{i:03d}"
                    if earlier in already_generated:
                        reuse[earlier] = name
                    else:
                        arms.append(patch_arm(name, group, c, target=label, family="uniform"))''')


def e5_control_count_code(code):
    start, stop = (code.index(f"def {name}(") for name in ("run_e5", "variant_branches"))
    stage = code[start:stop]
    for anchor in ("same_masks[c][:COUNT]", "len(masks) < COUNT", "controls_for(roster, COUNT,"):
        stage = replace_once(stage, anchor, anchor.replace("COUNT", str(E5_CONTROL_GROUPS)))
    return code[:start] + stage + code[stop:]


def e4_holdout_code(code):
    return replace_once(code, '    gen, scored = evaluate(cfg, req, folder, arms, ("O",), cfg["qids"], devices, "gold",',
                        '    gen, scored = evaluate(cfg, req, folder, arms, ("O",), qids, devices, "gold",')


def e6_packets_code(code):
    code = replace_once(code, '"E6_packets": ("E1", "E2", "E4")', '"E6_packets": ("E1", "E4")')
    code = replace_once(code, '    assert sum(row["n"] for row in specs) == 500',
                        '    assert sum(row["n"] for row in specs) == 500\n'
                        '    omitted = [row for row in specs if row["name"].startswith("E2_")]\n'
                        '    specs = [row for row in specs if row not in omitted]\n'
                        '    assert sum(row["n"] for row in specs) == 340')
    code = replace_once(code, '"sources": specs, "source_receipt": source_receipt, "gold_source": gold_source,',
                        '"sources": specs, "omitted_E2_strata": omitted, "original_behavior_samples": 500,\n'
                        '                   "source_receipt": source_receipt, "gold_source": gold_source,')
    return code


def e6_review_code(code):
    code = replace_once(code, '    a, b = map(read_sheet, paths)',
                        '    n = int(read(pack_root / "CONFIG.json")["behavior_samples"])\n'
                        '    a, b = map(read_sheet, paths)')
    return (code.replace('len(a) != 500', 'len(a) != n').replace('outputs, LABELS, 500)', 'outputs, LABELS, n)')
            .replace('"answers_per_pass": 500', '"answers_per_pass": n').replace('answers_per_pass=500', 'answers_per_pass=n')
            .replace('"两位独立 GPT-6.2 Sol 评审分别判断同一批 500 条该模型的回答。"',
                     'f"两位独立 GPT-6.2 Sol 评审分别判断同一批 {n} 条该模型的回答。"'))


def local_implementation(code, script):
    return ('from pathlib import Path\n' + code.replace(f'"{script}.py")',
            f'"{script}_impl.py", Path(__file__).resolve().parent)'))


def ready_rows():
    plan = read(LEGACY / "QUEUE.json")
    ready, excluded = [], []
    for model in plan["models"]:
        key = model["key"]
        receipt = LEGACY / "preflights" / f"{key}.json"
        old = read(receipt)
        why = plan["excluded_models"].get(key)
        if old["state"] != "ready" or why:
            excluded.append({**model, "reason": why or old["reason"], "source_receipt": str(receipt)})
            continue
        old_root = Path(old["cwd"])
        path = FORMAL / f"{old_root.name}_mainline_20261204"
        python = str(FORMAL.parents[1] / "edit/bin/python") if key == "qwen3vl8b" else old["command"][0]
        ready.append({**model, "source_receipt": str(receipt), "source_root": str(old_root),
                      "workspace": str(path), "python": python, "revision": old["revision"]})
    ready.sort(key=lambda row: row["key"] != "qwen3vl8b")
    return ready, excluded


def settings(model, stage=None, devices=()):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join((model["workspace"], str(ROOT))), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TOKENIZERS_PARALLELISM": "false", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "",
           "HF_MODULES_CACHE": str(Path(model["workspace"]) / "runtime/hf_modules")}
    env["MIRAGE_QUEUE_GPU_IDS"] = ",".join(map(str, devices or physical_devices()))
    if stage in ("prepare", "Preflight", "Native"):
        env["MIRAGE_ONEVISION_NEUTRAL_NATIVE"] = "1"
    else:
        env.pop("MIRAGE_ONEVISION_NEUTRAL_NATIVE", None)
    return env


def prepare_model(model):
    target, legacy = (Path(model[k]) for k in ("workspace", "source_root"))
    target.mkdir(exist_ok=True)
    receipts = target / "results/Adapter"
    receipts.mkdir(parents=True, exist_ok=True)
    measured = read(model["source_receipt"])
    old_profile = Path(measured["batch_profile"])
    if measured["batch_profile_sha256"] != digest(old_profile):
        raise ValueError(f"Frozen measured batch profile changed at {old_profile}")
    for filename in OLD_DATA:
        old = legacy / "results/Adapter" / filename
        new = receipts / filename
        if not old.is_file():
            continue
        if new.is_symlink():
            if new.resolve() != old:
                raise ValueError(f"Unexpected preflight source at {new}")
        else:
            new.symlink_to(old)
    modules = ("adapter.py", "onevision_protocol.py", "gpu_shared.py", "gpu_supervisor.py", "gpu_admission.py",
               "e_jobs.py", "e_controls.py", "e_mattr.py", "e_train.py", "e_pipeline.py", "e_score.py",
               "g_common.py", "native_pipeline.py", "status.py")
    qwen = model["key"] == "qwen3vl8b"
    modules += tuple(path.name for path in sorted(legacy.glob("model_*.py")))
    if qwen:
        persist_file(target / "MODEL.json", (SHARED / "MODEL.json").read_text())
    sources = {filename: legacy / filename for filename in modules}
    if qwen:
        wrapper = FORMAL / "mattr_onevision_gqa_pairs_neutral_20261201"
        for filename in ("e_jobs.py", "e_mattr.py", "e_pipeline.py", "native_pipeline.py", "status.py"):
            sources[filename] = wrapper / filename
    for filename, source in sources.items():
        code = source.read_text()
        if filename == "native_pipeline.py":
            filename = "native_rules.py"
        elif filename == "onevision_protocol.py":
            if qwen:
                code = replace_once(code, 'CONFIG = ROOT / "CONFIG.json"',
                    '''SHARED = ROOT.parent / "mattr_qwen3vl_gqa_pairs_neutral_20261201"
NATIVE_CONFIG = ROOT / "NATIVE_CONFIG.json"
EXPERIMENT_CONFIG = ROOT / "CONFIG.json"
CONFIG = NATIVE_CONFIG if os.environ.get("MIRAGE_ONEVISION_NEUTRAL_NATIVE") == "1" else EXPERIMENT_CONFIG


def load_source(name, script, folder=SHARED):
    from importlib.util import module_from_spec, spec_from_file_location
    import sys
    spec = spec_from_file_location(name, folder / script)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module''')
                code = code[:code.index("def freeze():")] + '''def freeze():
    cfg = read(EXPERIMENT_CONFIG)
    _, model, _, revision, _ = registry()
    assert (cfg["model"], cfg["revision"]) == (str(model), revision)
    assert all(digest(path) == expected for path, expected in cfg["source_sha256"].items())
    return cfg
'''
                code += "\n\n_, MODEL, _, REVISION, _ = registry()\n"
                code = replace_once(code, "RANDOM_GROUPS = 5\nEXPERIMENTS", "RANDOM_GROUPS = 10\nEXPERIMENTS")
            else:
                code = replace_once(code, "RANDOM_GROUPS = _shared.RANDOM_GROUPS", "RANDOM_GROUPS = 10")
        elif filename == "gpu_shared.py":
            code = code.replace("import fcntl\n", "import fcntl\nfrom full_workers import configured_devices\n")
            needle = "for index, uuid, name, memory in parsed}"
            if needle not in code:
                raise ValueError(f"Cannot bind physical GPU guards at {source}")
            code = code.replace(needle, "for index, uuid, name, memory in parsed if int(index) in configured_devices()}")
        elif filename == "e_controls.py":
            code = e1_control_code(code)
        elif filename == "e_jobs.py":
            implementation = (SHARED / filename).read_text()
            implementation = replace_once(implementation, '            outcomes, _, logits, norms = adapter.generate(',
                '''            if arm.get("rank4") or "smoke_rank" in arm:
                from rank4 import projected_generate
                outcomes, _, logits, norms = projected_generate(
                    adapter, encoded, options["donor"], options["indices"], cfg["decoder"]["max_new_tokens"],
                    smoke_rank=arm.get("smoke_rank"))
            else:
                outcomes, _, logits, norms = adapter.generate(''')
            implementation = replace_once(implementation,
                '                encoded, cap=cfg["decoder"]["max_new_tokens"], audit=arm.get("track_logits", False), **options)',
                '                    encoded, cap=cfg["decoder"]["max_new_tokens"], audit=arm.get("track_logits", False), **options)')
            persist_file(target / "e_jobs_impl.py", implementation)
            code = local_implementation(code, "e_jobs")
            if qwen:
                code += '\n_core.native_lengths = load_source("_mainline_qwen_lengths", "e_jobs.py").native_lengths\n'
            code += "\nfrom full_workers import bind_jobs\nbind_jobs(_core, globals())\n"
        elif filename == "e_mattr.py":
            code += ("\nfrom full_cohort import select_mirage_pairs\n"
                     "valid_mirage_pair = _core.eligible\nselect_pairs = select_mirage_pairs\n")
        elif filename == "e_pipeline.py":
            pipeline = (SHARED / filename).read_text()
            pipeline = replace_once(pipeline, '    baseline = baseline_reference(folder, ranks)',
                '    from rank4 import rank4_arms\n    specs = {**specs, "arms": [*specs["arms"], *rank4_arms(ranks)]}\n    baseline = baseline_reference(folder, ranks)')
            pipeline = replace_once(pipeline, '{"M", "R1_neutral", "full_top32", "reverse_top32"}',
                '{"M", "R1_neutral", "full_top32", "reverse_top32", "rank4_forward", "rank4_reverse"}')
            pipeline = e4_holdout_code(e5_control_count_code(e5_control_reuse_code(pipeline)))
            persist_file(target / "e_pipeline_impl.py", pipeline)
            code = local_implementation(code, "e_pipeline")
            if "    _core.main()" not in code:
                raise ValueError(f"Cannot bind full cohort stages at {source}")
            code = code.replace("    _core.main()", "    from full_workers import bind_pipeline\n    bind_pipeline(_core)")
        persist_file(target / filename, code)
    for name in COMMON:
        path = target / name
        if path.is_symlink():
            if path.resolve() != ROOT / name:
                raise ValueError(f"Unexpected full-cohort source at {path}")
        else:
            path.symlink_to(ROOT / name)
    completed = subprocess.run([model["python"], "-Bu", str(target / "model_stage.py"), "prepare"], cwd=target,
                               env=settings(model, "prepare"), check=True, capture_output=True, text=True)
    audit = json.loads(completed.stdout)
    old = Path(model["source_receipt"])
    code_paths = [*(ROOT / name for name in SCHEDULER_FILES), *target.glob("*.py"), *(SHARED / filename for filename in
                  ("onevision_protocol.py", "e_jobs.py", "e_mattr.py", "e_pipeline.py", "g_worker.py", "g_pipeline.py")),
                  SHARED / "CONFIG.json"]
    report = {**audit, "state": "cpu_preflight_complete", "model_key": model["key"], "revision": model["revision"],
              "native_gpu_smoke": "pending", "original_registration_sha256": {str(old): digest(old)},
              "batch_profile_sha256": digest(old_profile), "code_sha256": {str(p): digest(p) for p in code_paths}}
    atomic(target / "FULL_PREFLIGHT.json", report)
    return report


def limit_g_cards(code):
    code = replace_once(code, "not all(0 <= d < 8 for d in devices)", "not all(0 <= d < 6 for d in devices)")
    return replace_once(code, "physical GPU IDs 0–7", "physical GPU IDs 0–5")


def prepare(models, excluded):
    failures = []
    for model in models:
        try:
            report = prepare_model(model)
            print(f"{model['key']}: {report['native_coverage']}", flush=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            detail = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
            failures.append((model["key"], detail))
            print(f"{model['key']}: CPU preflight failed\n{detail}", flush=True)
    plan = {"version": "acl-steps1to6-20261205", "physical_gpu_ids": list(physical_devices()),
            "stages": list(STAGES), "dependencies": DEPENDENCIES, "models": models, "not_registered": excluded,
            "active_models": list(ACTIVE_MODELS),
            "supplement_ready": [stage for stage, (filename, *_) in SUPPLEMENT_SCRIPTS.items()
                                 if (ROOT / filename).is_file()],
            "mixed_cpu_gpu_stages": sorted(MIXED), "controls_per_family": 10,
            "e1_controls_per_family": E1_CONTROL_GROUPS,
            "e5_controls_per_roster": E5_CONTROL_GROUPS,
            "e4_generation_split": "val",
            "S_native_version": "max_background_20261204",
            "deferred_stages": {"step7": "Only steps 1–6 are authorized."}}
    atomic(REGISTRY, plan)
    update_status(plan)
    return 1 if failures else 0


def current(model):
    path = Path(model["workspace"], "RUN_STATE.json")
    return read(path) if path.is_file() else {"state": "queued", "stage": "Preflight", "completed": []}


def update_status(plan):
    content = {key: plan[key] for key in ("version", "physical_gpu_ids", "not_registered", "deferred_stages")}
    content["updated_utc"] = datetime.now(timezone.utc).isoformat()
    rows = []
    for model in plan["models"]:
        root = Path(model["workspace"])
        receipt = root / "FULL_PREFLIGHT.json"
        state = current(model)
        stage = state.get("stage")
        resource = None
        phase = None
        if state["state"] == "running":
            resource = "gpu" if stage in GPU_STAGES and stage not in MIXED else "cpu"
            marker = root / "results" / stage / "dispatch/RESOURCE.json"
            if stage in MIXED and marker.is_file():
                reported = read(marker)
                if reported["pid"] == state["pid"]:
                    resource, phase = reported["resource"], reported["phase"]
        rows.append({"key": model["key"], "model": model["directory"], "workspace": model["workspace"],
                     "cpu_preflight": str(receipt) if receipt.is_file() else None,
                     **state, "resource": resource, "phase": phase})
    content["models"] = rows
    content["cpu_queue"] = {"active": [row["key"] for row in rows if row["resource"] == "cpu"],
                            "waiting": [row["key"] for row in rows if row["resource"] == "waiting_cpu"]}
    content["gpu_queue"] = {"active": [row["key"] for row in rows if row["resource"] == "gpu"],
                            "waiting": [row["key"] for row in rows if row["resource"] == "waiting_gpu"
                                        or row["state"] in {"queued", "waiting_for_gpus"}]}
    atomic(STATUS, content)
    return content


def completed_stage(root, stage):
    path = root / "results" / stage / "COMPLETE.json"
    if not path.is_file():
        return False
    proof = read(path)
    config = root / ("NATIVE_CONFIG.json" if stage == "Preflight" else "CONFIG.json")
    if stage in {"NativeSExpanded", "E4SExpanded", "ACLResidualProbe"}:
        config = path.parent / "CONFIG.json"
    if stage == "ACLResidualProbe":
        plan = read(config)
        def verify_probe_source(path, expected):
            if digest(path) == expected:
                return True
            archived = ROOT / "acl_residual_probe_pre_gemma.py"
            return (Path(path) == ROOT / "acl_residual_probe.py" and archived.is_file()
                    and plan["capture_dtype"] == "float16" and digest(archived) == expected)

        if (Path(plan["native_config"]) != root / "NATIVE_CONFIG.json"
                or any(not verify_probe_source(p, h) for p, h in plan["sources_sha256"].items())):
            raise ValueError(f"Probe inputs do not match frozen data: {config}")
    if not (proof.get("state") == "complete" and proof.get("stage") == stage and proof.get("config_sha256") == digest(config)
            and proof.get("artifacts_sha256") and all(digest(root / p) == h for p, h in proof["artifacts_sha256"].items())):
        raise ValueError(f"Stage completion does not match frozen inputs: {path}")
    if stage == "ACLResidualProbe":
        record_probe_selection(path.parent, proof)
    return True


def record_probe_selection(folder, proof):
    """Select from all decoder layers using AUROC on the refit's training data."""
    table = folder / "LAYER_AUROC.csv"
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    layers = sorted((row for row in rows if row["decoder_layer"] != ""),
                    key=lambda row: int(row["decoder_layer"]))
    if [int(row["decoder_layer"]) for row in layers] != list(range(proof["positions"] - 1)) or not layers:
        raise ValueError(f"Incomplete decoder layer sweep: {table}")
    best = max(layers, key=lambda row: float(row["train_auc"]))
    model = folder / "models" / f"{int(best['completed_blocks']):02d}.npz"
    selection = {
        "selection_metric": "train_auc",
        "selection_rule": "maximum in-sample refit AUROC across all decoder layers; ties prefer the earlier layer",
        "decoder_layers_compared": len(layers),
        "decoder_layer": int(best["decoder_layer"]),
        "completed_blocks": int(best["completed_blocks"]),
        "train_auc": float(best["train_auc"]),
        "grouped_cv_validation_auc": float(best["cv_auc"]),
        "test_auc": float(best["test_auc"]),
        "test_T_O_auc": float(best["test_T_O"]),
        "test_T_S_auc": float(best["test_T_S"]),
        "model_path": str(model),
        "model_sha256": proof["artifacts_sha256"][str(model)],
        "source_table": str(table),
        "source_table_sha256": proof["artifacts_sha256"][str(table)],
    }
    output = folder / "SELECTED_TRAIN_AUROC.json"
    if not output.is_file() or read(output) != selection:
        atomic(output, selection)
    return selection


def admitted_cards(devices, stage, model):
    """Apply the resident workers' allocator budget to the allowed physical cards."""
    floor = 24_000_000_000 if model["key"] == "glm46v_flash" else 20_000_000_000
    minimum = min(4, len(devices)) if stage in {"MAttr", "E3", "Disjoint"} else 1
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).splitlines()
    pool = {int(i): (name, int(used) * 2**20) for i, name, used in (map(str.strip, row.split(",", 2)) for row in rows)}
    if any(g not in pool or "H20" not in pool[g][0] for g in devices):
        raise RuntimeError(f"Required physical H20 devices are missing: {devices}")
    admitted = tuple(g for g in sorted(devices, key=lambda g: (pool[g][1], g))
                     if 80_000_000_000 - 4_000_000_000 - pool[g][1] >= floor)
    return admitted if len(admitted) >= minimum else ()


def claim_gpu_lane():
    lock = GPU_LANE.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def verified_preflight(model):
    target = Path(model["workspace"])
    proof = read(target / "FULL_PREFLIGHT.json")
    if proof["revision"] != model["revision"] or proof["config_sha256"] != digest(target / "NATIVE_CONFIG.json"):
        raise ValueError(f"Versioned CPU preflight changed for {model['key']}")
    if any(digest(path) != sha for path, sha in {**proof["code_sha256"], **proof["original_registration_sha256"]}.items()):
        raise ValueError(f"Registered code or adapter receipt changed for {model['key']}")
    if proof["batch_profile_sha256"] != digest(target / "results/Adapter/BATCH_PROFILE.json"):
        raise ValueError(f"Registered measured batch profile changed for {model['key']}")


def stage_command(model, stage, devices):
    root = Path(model["workspace"])
    if stage == "Preflight":
        tail = [str(root / "model_stage.py"), "preflight"]
    elif stage in {"NativeSExpanded", "E4SExpanded"}:
        tail = [str(ROOT / "expanded_sham_stage.py"), "run"]
    elif stage in SUPPLEMENT_SCRIPTS:
        script, *arguments = SUPPLEMENT_SCRIPTS[stage]
        tail = [str(ROOT / script), *arguments]
    else:
        tail = [str(root / "e_pipeline.py"), stage]
    if stage in GPU_STAGES:
        tail += ["--gpus", ",".join(map(str, devices))]
    return [model["python"], "-Bu", *tail]


def launch_stage(model, stage, devices, log, lease):
    env = settings(model, stage, devices)
    if stage == "E4SExpanded":
        env["MIRAGE_SHAM_PHASE"] = "harm"
    elif stage == "NativeSExpanded":
        env["MIRAGE_SHAM_PHASE"] = "native"
    with log.open("ab") as stream:
        return subprocess.Popen(stage_command(model, stage, devices), cwd=model["workspace"], env=env,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                                pass_fds=(lease.fileno(),) if lease else ())


def child_alive(record, root):
    pid = record.get("pid")
    if record.get("state") != "running" or not pid:
        return False
    with suppress(FileNotFoundError, ProcessLookupError, PermissionError):
        proc = Path("/proc") / str(pid)
        return (proc / "cwd").resolve(strict=True) == root and os.getpgid(pid) == pid
    return False


def command_run(plan, selected, devices, through):
    stages = STAGES[:STAGES.index(through) + 1]
    lanes, failures = {}, []

    def mark(lane, state, stage, **fields):
        atomic(lane["root"] / "RUN_STATE.json", {"state": state, "stage": stage, "completed": lane["complete"],
               "stage_issues": lane["issues"], **fields})

    for model in selected:
        root = Path(model["workspace"])
        key = model["key"]
        lane = {"model": model, "root": root, "complete": [], "issues": {}, "next": 0, "active": None, "done": False}
        lanes[key] = lane
        try:
            verified_preflight(model)
            if child_alive(current(model), root):
                raise RuntimeError(f"An earlier standalone stage still has a live process for {key}")
            root.joinpath("logs").mkdir(exist_ok=True)
        except (RuntimeError, ValueError, OSError) as error:
            if not child_alive(current(model), root):
                mark(lane, "failed", "registration", reason=str(error))
            print(f"{key}: {error}", flush=True)
            lane["done"] = True
            failures.append(key)

    try:
        while not all(lane["done"] for lane in lanes.values()):
            for key, lane in lanes.items():
                active = lane["active"]
                if active is None:
                    continue
                child, stage, log = active
                code = child.poll()
                if code is None:
                    continue
                lane["active"] = None
                lane["next"] += 1
                try:
                    if code or not completed_stage(lane["root"], stage):
                        raise RuntimeError(f"Stage exited {code} without a valid completion receipt")
                    lane["complete"].append(stage)
                    mark(lane, "stage_complete", stage, log=str(log))
                except (RuntimeError, ValueError, OSError) as error:
                    blocked = lane["root"] / "results" / stage / "BLOCKED.json"
                    issue = {"state": "blocked" if blocked.is_file() else "failed", "exit_code": code,
                             "log": str(log), "reason": str(error), "detail": read(blocked) if blocked.is_file() else None}
                    lane["issues"][stage] = issue
                    mark(lane, issue["state"], stage, log=str(log))
                    print(f"{key}: {stage}: {error}. See {log}", flush=True)

            for key, lane in lanes.items():
                if lane["done"] or lane["active"] is not None:
                    continue
                model, root = lane["model"], lane["root"]
                while lane["next"] < len(stages):
                    stage = stages[lane["next"]]
                    if stage == "E1OneVisionNormBackfill" and key != "onevision2":
                        lane["next"] += 1
                        continue
                    lease = None
                    try:
                        if completed_stage(root, stage):
                            lane["complete"].append(stage)
                            lane["next"] += 1
                            continue
                        missing = set(DEPENDENCIES.get(stage, ())) - set(lane["complete"])
                        if missing:
                            lane["issues"][stage] = {"state": "blocked", "missing_dependencies": sorted(missing)}
                            lane["next"] += 1
                            continue
                        if stage in SUPPLEMENT_SCRIPTS and stage not in read(REGISTRY).get("supplement_ready", ()):
                            mark(lane, "waiting_for_implementation", stage)
                            break
                        active_devices = devices if stage in MIXED else ()
                        if stage in GPU_STAGES and stage not in MIXED:
                            lease = claim_gpu_lane()
                            active_devices = admitted_cards(devices, stage, model) if lease else ()
                            if not active_devices:
                                mark(lane, "waiting_for_gpus", stage, physical_gpu_ids=list(devices))
                                break
                        log = root / "logs" / f"{stage}.log"
                        process = launch_stage(model, stage, active_devices, log, lease)
                        lane["active"] = (process, stage, log)
                        mark(lane, "running", stage, physical_gpu_ids=list(active_devices), log=str(log), pid=process.pid)
                        print(f"{key}: {stage} ({log})", flush=True)
                        break
                    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
                        lane["issues"][stage] = {"state": "failed", "reason": str(error)}
                        lane["next"] += 1
                        print(f"{key}: {stage}: {error}", flush=True)
                    finally:
                        if lease:
                            lease.close()
                if lane["next"] == len(stages) and lane["active"] is None:
                    lane["done"] = True
                    unresolved = [stage for stage, issue in lane["issues"].items() if issue["state"] != "awaiting_review"]
                    if unresolved:
                        failures.append(key)
                        mark(lane, "incomplete", unresolved[0])
                    elif "E6" in lane["issues"]:
                        mark(lane, "awaiting_review", "E6")
                    else:
                        mark(lane, "complete" if through == STAGES[-1] else "paused", through)
            update_status(plan)
            if not all(lane["done"] for lane in lanes.values()):
                time.sleep(2)
    except (KeyboardInterrupt, InterruptedError):
        owned = [(lane, *lane["active"]) for lane in lanes.values() if lane["active"]]
        for _, process, _, _ in owned:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 45
        for lane, process, stage, log in owned:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            mark(lane, "paused", stage, log=str(log))
        update_status(plan)
        raise
    return 1 if failures else 0


def interrupted(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "status", "run"))
    parser.add_argument("--model", action="append")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,7")
    parser.add_argument("--through", choices=STAGES, default=STAGES[-1])
    args = parser.parse_args()
    try:
        devices = physical_devices(args.gpus)
    except ValueError as error:
        parser.error(str(error))
    if args.action == "status":
        print(json.dumps(update_status(read(REGISTRY)), ensure_ascii=False, indent=2))
        return 0
    signal.signal(signal.SIGTERM, interrupted)
    with (ROOT / "QUEUE.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            models, excluded = ready_rows()
            if args.model:
                parser.error("prepare registers the whole queue")
            return prepare(models, excluded)
        plan = read(REGISTRY)
        models = [m for m in plan["models"] if m["key"] in (args.model or ACTIVE_MODELS)]
        if not models or (args.model and set(args.model) != {m["key"] for m in models}):
            parser.error("--model must name a registered downstream checkpoint")
        return command_run(plan, models, devices, args.through)


if __name__ == "__main__":
    raise SystemExit(main())
