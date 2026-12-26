"""Freeze the isolated Qwen R1-neutral GQA configuration."""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


CODE = Path(__file__).resolve().parent
ROOT = CODE
PYTHON = ROOT.parents[2] / "edit/bin/python"
SOURCE = ROOT.parent / "mattr_qwen3vl_gqa_pairs_20261125" / "acl_todo"
DEPLOY = ROOT.parents[2] / "torchcast_decision_deploy"
CONFIG = ROOT / "CONFIG.json"
PARENT_CONFIG = ROOT.parent / "mattr_onevision_gqa_pairs_20261201/CONFIG.json"
LIMIT = 80_000_000_000
RANDOM_GROUPS = 5
EXPERIMENTS = {
    "qwen3vl_8b": ("Qwen3-VL-8B-Instruct", "qwen3_vl",
                   "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", (36, 32, 8, 128, 4096)),
}
G1_RANDOM_GROUPS = 10
G2_RANDOM_GROUPS = 5
G3_RANDOM_GROUPS = 2


def digest(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def lines(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def indexed(path, key="question_id"):
    rows = {}
    for row in lines(path):
        identifier = row[key]
        if identifier in rows:
            raise ValueError(f"Duplicate {key} {identifier} in {path}")
        rows[identifier] = row
    return rows


def atomic(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False) as out:
        temporary = Path(out.name)
        try:
            if jsonl:
                for row in value:
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            elif isinstance(value, str):
                out.write(value)
            else:
                json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
                out.write("\n")
            out.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return value


def results(stage):
    return ROOT / "results" / stage


def complete(stage, **details):
    return atomic(results(stage) / "COMPLETE.json", {
        **details, "stage": stage, "state": "complete", "config_sha256": digest(CONFIG),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })


def registry():
    key = read(ROOT / "MODEL.json")["key"]
    name, model_type, revision, sizes = EXPERIMENTS[key]
    model = ROOT.parents[2] / "models" / name
    return key, model, model_type, revision, sizes


def geometry():
    return dict(zip(("layers", "heads", "kv_heads", "head_dim", "hidden_size"), registry()[-1], strict=True))


def checkpoint():
    key, model, model_type, revision, _ = registry()
    if read(model / "config.json")["model_type"] != model_type:
        raise ValueError(f"Wrong local model type in {model}")
    files = {p.name: digest(p) for p in sorted(model.iterdir())
             if p.is_file() and p.suffix in (".json", ".jinja", ".model", ".txt")}
    weights = {}
    index = read(model / "model.safetensors.index.json")["weight_map"]
    for name in sorted(set(index.values())):
        path = model / name
        size = path.stat().st_size
        observed_revision, etag, *_ = (model / ".cache/huggingface/download" / f"{name}.metadata").read_text().splitlines()
        assert observed_revision == revision, (observed_revision, revision)
        assert re.fullmatch(r"[0-9a-f]{64}", etag), name
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            assert 0 < length <= 100_000_000, name
            header = json.loads(stream.read(length))
        tensors = {k for k, v in index.items() if v == name}
        assert tensors == set(header) - {"__metadata__"}, name
        assert 8 + length + max(header[k]["data_offsets"][1] for k in tensors) == size, name
        weights[name] = {"size": size, "hf_lfs_sha256": etag}
    return {"metadata_sha256": files, "weight_shards": weights}


def base_config():
    key, model, model_type, revision, _ = registry()
    base = read(PARENT_CONFIG)
    g0 = read(SOURCE / "G0/CONFIG.json")
    assert (g0["model"], g0["revision"]) == (str(model), revision)
    policy = {k: v for k, v in base["policy"].items() if k != "secondary_uniform_gray"}
    policy.update(random_groups_e=RANDOM_GROUPS, random_groups_g1=G1_RANDOM_GROUPS,
                  random_groups_g2=G2_RANDOM_GROUPS, random_groups_g3_per_family=G3_RANDOM_GROUPS,
                  g3_calibration_alpha=[0.25, 0.5, 1.0, 2.0, 4.0],
                  g3_holdout_doses=3, skip_stages=["G0"], eligibility="T_semantic_mirage_r1_strict_none_both_eos")
    prompts = {k: v for k, v in base["prompts"].items() if k != "R1_neutral"}
    prompts["R"] = g0["prompts"]["R1_neutral"]
    for role, prompt in prompts.items():
        if role.endswith("_R"):
            prompt["system"] = prompt["system"].replace(" The black rectangle covers a region of the image.", "")
    return {**base, "model": str(model), "model_key": key, "model_type": model_type, "revision": revision,
            "geometry": geometry(), "checkpoint": checkpoint(),
            "decoder": {**base["decoder"], **g0["decoder"], "image_batch_size": 16},
            "prompts": prompts, "policy": policy}


def freeze():
    from native_audit import ELIGIBILITY, verify_audit

    eligibility = verify_audit()
    base = base_config()
    sources = {Path(base["requests"]), Path(base["gold_manifest"]), PARENT_CONFIG,
               SOURCE / "PAPER/跨模型复现执行手册.md", SOURCE / "G1/FIT_CALIBRATION.json",
               SOURCE / "E4/COLOR_SYNONYMS.json", DEPLOY / "README.md", DEPLOY / "batch_config.json",
               ELIGIBILITY}
    from batch_profile import PROFILE
    batch = read(PROFILE)
    assert batch["revision"] == base["revision"] and batch["complete"]
    assert batch["whole_card_peak_bytes"] <= LIMIT
    assert all(digest(path) == expected for path, expected in batch["report_sha256"].items())
    base["decoder"]["batch_limits"] = batch["selected"]
    sources.add(PROFILE)
    qids = eligibility["ids"]
    for name in ("gray_image",):
        base.pop(name, None)
    frozen = {**base, "source_qids": base["qids"], "source_split_counts": base["split_counts"],
              "qids": sorted(qids["train"] + qids["val"]), "train_qids": qids["train"],
              "holdout_qids": qids["val"], "text_mattr_qids": qids["x_train_flip"],
              "fit_qids": qids["fit"], "calibration_qids": qids["calibration"],
              "condition_qids": {c: sorted(set(v) & set(qids["train"] + qids["val"]))
                                 for c, v in base["condition_qids"].items() if c in "TSOX"},
              "split_counts": {s: len(qids[s]) for s in ("train", "val")},
              "source_sha256": {str(p): digest(p) for p in sorted(sources)}}
    if CONFIG.exists():
        if read(CONFIG) != frozen:
            raise ValueError("Frozen Qwen configuration or its inputs changed")
    else:
        atomic(CONFIG, frozen)
    return frozen


if __name__ == "__main__":
    config = freeze()
    print(CONFIG, config["revision"], config["split_counts"], digest(CONFIG), flush=True)
