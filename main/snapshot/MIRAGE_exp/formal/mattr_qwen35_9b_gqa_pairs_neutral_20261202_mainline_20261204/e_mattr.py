"""Reuse the shared MAttr rules and preserve Qwen3.5's original donor batch layout."""

from collections import defaultdict

from e_jobs import consistent
from onevision_protocol import atomic, digest, lines, load_source, read

_core = load_source("_onevision_neutral_e_mattr", "e_mattr.py")
_core.__file__ = __file__
E2_VARIANTS, E3_VARIANTS, SIDES = _core.E2_VARIANTS, _core.E3_VARIANTS, _core.SIDES
disjoint_pick, overlap = _core.disjoint_pick, _core.overlap
read_pools, stem, top = _core.read_pools, _core.stem, _core.top


def attention_config(cfg):
    geometry = cfg["geometry"]
    return {**cfg, "geometry": {**geometry, "layers": len(geometry["full_attention_layers"])}}


def fit(cfg, *args, **kwargs):
    return _core.fit(attention_config(cfg), *args, **kwargs)


def select_pairs(cfg, requests, folder, variant, native, base=None):
    pools, captures, summary = _core.select_pairs(attention_config(cfg), requests, folder, variant, native, base)
    if not captures:
        return pools, captures, summary

    source_dirs = (native.parent / "T_candidates", native.parent / "SOX_selected") if variant == "p01" else (folder / "native",)
    donor_prompt = captures[0]["prompt"]
    source_batches, source_hashes = {}, {}
    for source in source_dirs:
        plan, emitted, receipt = (source / name for name in ("GENERATION_PLAN.json", "generations.jsonl",
                                                             "GENERATION_COMPLETE.json"))
        proof = read(receipt)
        if digest(plan) != proof["plan_sha256"] or digest(emitted) != proof["sha256"]:
            raise ValueError(f"Original Qwen3.5 generation changed at {source}")
        source_hashes.update({str(path): digest(path) for path in (plan, emitted, receipt)})
        planned = {(job["condition"], q): job["qids"] for job in read(plan)["jobs"]
                   if any(arm["prompt"] == donor_prompt for arm in job["arms"]) for q in job["qids"]}
        for row in lines(emitted):
            if row["receiver"] != donor_prompt:
                continue
            key = row["condition"], row["question_id"]
            batch = tuple(row.get("decode_batch_qids", planned[key]))
            if key in source_batches or row["question_id"] not in batch:
                raise ValueError(f"Ambiguous original Qwen3.5 batch for {key}")
            source_batches[key] = batch

    replay = []
    for job in captures:
        groups = defaultdict(list)
        for index in job["active"]:
            q = job["qids"][index]
            group = source_batches[job["condition"], q]
            groups[group].append(index)
        replay.append({**job, "native_batches": [{"qids": list(qids), "active": active}
                                                  for qids, active in groups.items()]})
    consistent(folder / "DONOR_NATIVE_BATCHES.json", {
        "method": "replay the actual native decoder batch and verify the original donor token",
        "source_sha256": source_hashes, "jobs": replay,
    })
    return pools, replay, summary


def capture_donors(cfg, folder, capture, devices):
    _core.capture_donors(attention_config(cfg), folder, capture, devices)
    contexts = folder / "DONOR_NATIVE_BATCHES.json"
    if contexts.is_file():
        path = folder / "DONORS_COMPLETE.json"
        existing = read(path)
        checksum = digest(contexts)
        if existing.get("native_batch_sha256", checksum) != checksum:
            raise ValueError("Frozen donor batch replay context changed")
        if "native_batch_sha256" not in existing:
            atomic(path, {**existing, "native_batch_sha256": checksum})

from full_cohort import select_mirage_pairs
valid_mirage_pair = _core.eligible
select_pairs = select_mirage_pairs
