"""Fit per-head R1 output subspaces and use them in the mainline evaluations."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from onevision_protocol import digest, lines, results


WORDS = ("nothing", "undetermined")
SIDES = ("T", "X")


def capture_basis(jobs, cfg, requests, adapter, job):
    """Capture selected W_O input states in one prefill per sample."""
    side, qids = job["condition"], job["qids"]
    enc = adapter.encode(jobs.inputs_for(requests, qids, side), cfg["prompts"]["R"], jobs.PACK[side])
    _, heads, _, _ = adapter.generate(enc, capture=True, cap=1)
    jobs.save_take(Path(job["output"]), heads.flatten(1, 2)[:, job["basis_heads"]].contiguous(), qids)


def fit(cfg, requests, folder, devices):
    import json
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from threadpoolctl import threadpool_limits

    from e_jobs import batches, consistent, launch
    from e_pipeline import _core as pipeline
    from mixed_g import gpu_phase, resource

    ranks = pipeline.get_ranks(results("MAttr"))
    if set(ranks) != set(SIDES):
        raise ValueError("The two modality-specific head rankings are required")
    heads = sorted({h for side in SIDES for h in ranks[side][:32]})
    candidate_ids = cfg["protocol"]["candidate_qids"]
    assert len(candidate_ids) == 8000 and set(candidate_ids).isdisjoint(cfg["holdout_qids"])
    jobs = [{**batch, "phase": "capture", "basis_heads": heads,
             "output": str(folder / "donors" / f"{batch['id']}.safetensors")}
            for batch in batches(cfg, requests, SIDES, candidate_ids)]
    expected = Counter((side, q) for side in SIDES for q in candidate_ids)
    assert Counter((j["condition"], q) for j in jobs for q in j["qids"]) == expected
    plan = folder / "PLAN.json"
    consistent(plan, {"prompt": cfg["prompts"]["R"], "head_indices": heads, "rank": 4, "jobs": jobs})
    missing = [job for job in jobs if not Path(job["output"]).is_file()]
    if missing:
        with gpu_phase(folder, "R1_capture", tuple(map(int, devices))) as admitted:
            launch(folder, "R1_capture", missing, tuple(map(str, admitted)), cfg)
    resource(folder, "cpu", "rank4_fit")
    width = cfg["geometry"]["head_dim"]
    sums = np.zeros((len(heads), width), dtype=np.float64)
    products = np.zeros((len(heads), width, width), dtype=np.float64)
    files = {}
    with threadpool_limits(limits=8, user_api="blas"):
        for job in jobs:
            path = Path(job["output"])
            with safe_open(path, framework="pt", device="cpu") as shard:
                assert json.loads(shard.metadata()["question_ids"]) == job["qids"]
                x = shard.get_tensor("heads").double().numpy().transpose(1, 0, 2).copy()
            assert x.shape == (len(heads), len(job["qids"]), width)
            sums += x.sum(axis=1)
            products += x.transpose(0, 2, 1) @ x
            files[str(path)] = digest(path)
        n = sum(expected.values())
        mean = sums / n
        values, vectors = np.linalg.eigh(products / n - mean[:, :, None] * mean[:, None, :])
    basis = np.ascontiguousarray(vectors[:, :, -4:][:, :, ::-1])
    assert np.isfinite(basis).all() and np.allclose(basis.transpose(0, 2, 1) @ basis, np.eye(4), atol=1e-9)
    basis_path = folder / "R1_RANK4.safetensors"
    tmp = basis_path.with_suffix(".tmp")
    save_file({"head_indices": torch.tensor(heads), "axes": torch.from_numpy(basis).float()}, tmp)
    tmp.replace(basis_path)
    detail = folder / "FIT.json"
    energy = values[:, -4:].sum(axis=1) / values.clip(min=0).sum(axis=1)
    consistent(detail, {"capture_sha256": files, "rows_per_head": n,
                        "median_centered_variance_retained": float(np.median(energy))})
    return pipeline.seal("Rank4Fit", plan, basis_path, detail)


@lru_cache(maxsize=1)
def load_basis(device):
    from safetensors.torch import load_file

    path = results("Rank4Fit") / "R1_RANK4.safetensors"
    from e_pipeline import _core as pipeline
    pipeline.receipt("Rank4Fit")
    data = load_file(path)
    return dict(zip(data["head_indices"].tolist(), data["axes"].to(device), strict=True))


@lru_cache(maxsize=2)
def load_explicit_basis(device, path, key, sha256):
    from safetensors.torch import load_file

    if digest(path) != sha256:
        raise ValueError(f"Frozen projection basis changed: {path}")
    data = load_file(path)
    return dict(zip(data["head_indices"].tolist(), data[key].to(device), strict=True))


def projected_generate(engine, encoded, donor, roster, cap, smoke_rank=None, gain=None, basis_spec=None):
    """Project the donor minus the live receiver at each edited layer."""
    import torch

    width = encoded["input_ids"].shape[1]
    delta = torch.zeros(donor.shape, dtype=torch.float32, device=engine.device)
    if gain is not None:
        if len(gain) != donor.shape[0] or not all(0 <= value <= 1 for value in gain):
            raise ValueError("Expected one finite gate in [0, 1] per recipient")
        gain = torch.as_tensor(gain, dtype=torch.float32, device=engine.device)[None, :, None]
    axes = None
    if basis_spec is not None:
        if smoke_rank is not None:
            raise ValueError("Specify either a frozen basis or the smoke-test projection")
        axes = load_explicit_basis(str(engine.device), **basis_spec)
    elif smoke_rank is None:
        axes = load_basis(str(engine.device))
    attention_layers = getattr(engine, "attention_layers", tuple(range(len(engine.layers))))
    assert donor.shape[1] == len(attention_layers)
    per_slot = defaultdict(list)
    for head in roster:
        slot, column = divmod(head, engine.heads_per_layer)
        per_slot[slot].append((head, column))

    handles = {}

    def bind(slot, columns, basis):
        target = donor[:, slot].index_select(1, columns).float()

        def prepare_delta(_module, args):
            handles[slot].remove()
            live = args[0][:, width - 1].unflatten(-1, (engine.heads_per_layer, engine.head_dim))
            diff = (target - live.index_select(1, columns).float()).transpose(0, 1)
            projected = (diff @ basis) @ basis.transpose(1, 2)
            if gain is not None:
                projected = projected * gain
            delta[:, slot].index_copy_(1, columns, projected.transpose(0, 1))

        return prepare_delta

    with ExitStack() as stack:
        for slot, items in per_slot.items():
            heads, columns = zip(*items, strict=True)
            columns = torch.tensor(columns, dtype=torch.long, device=engine.device)
            if axes is None:
                identity = torch.eye(engine.head_dim, dtype=torch.float32, device=engine.device)
                basis = identity[:, :smoke_rank].expand(len(heads), -1, -1)
            else:
                basis = torch.stack([axes[h] for h in heads])
            projection = engine.layers[attention_layers[slot]].self_attn.o_proj
            handles[slot] = projection.register_forward_pre_hook(bind(slot, columns, basis))
            stack.callback(handles[slot].remove)
        return engine.generate(encoded, indices=roster, delta=delta, cap=cap)


def rank4_arms(ranks):
    from e_controls import patch_arm

    return [{**patch_arm(f"rank4_{direction}", ranking[:32], side, prompt=receiver, donor=donor,
                         direction=direction, family="projection"), "rank4": True}
            for side, ranking in ranks.items()
            for direction, receiver, donor in (("forward", "M", "R"), ("reverse", "R", "M"))]


def crossword(cfg, requests, folder, devices):
    from copy import deepcopy

    from crossword_full_swap import paired_report, whole_head_arms
    from e_controls import patch_arm
    from e_jobs import consistent, source_tools
    from e_pipeline import _core as pipeline
    from onevision_protocol import read

    ranks = pipeline.get_ranks(results("MAttr"))
    arms = [{"arm": f"{word}_native", "prompt": f"{word}_M", "variant": "free"} for word in WORDS]
    arms.extend({**patch_arm(f"{word}_rank4", ranks[side][:32], side, prompt=f"{word}_M", variant="free",
                             family="projection"), "rank4": True}
                for side in SIDES for word in WORDS)
    _, _, _, reviewer = source_tools()
    rubric = deepcopy(reviewer.SPEC)
    original = rubric["behavior"]["instructions"]
    old, new = "None, unknown, cannot tell, or N/A.", "None, unknown, cannot tell, N/A, nothing, or undetermined."
    assert original.count(old) == 1
    rubric["behavior"]["instructions"] = original.replace(old, new)
    plan = folder / "ARMS.json"
    # Preserve an existing eight-arm receipt. New runs include the matched full swaps.
    has_full_swaps = not plan.exists() or any(row["arm"].endswith("_full") for row in read(plan)["arms"])
    if has_full_swaps:
        arms.extend(whole_head_arms(arms))
    consistent(plan, {"arms": arms, "rubric": rubric})
    holdout = set(cfg["holdout_qids"])
    before = reviewer.SPEC
    reviewer.SPEC = rubric
    try:
        raw, scored = pipeline.evaluate(cfg, requests, folder, arms, SIDES, holdout, devices, "e2")
    finally:
        reviewer.SPEC = before
    seen = defaultdict(set)
    counts = defaultdict(Counter)
    for row in lines(scored):
        panel = (row["condition"], row["arm"])
        q = row["question_id"]
        assert q not in seen[panel]
        seen[panel].add(q)
        word = row["arm"].split("_", 1)[0]
        counts[panel].update({"n": 1, "mirage": int(row["semantic_label"] == "MIRAGE"),
                              "abstain": int(row["semantic_label"] == "ABSTAIN"),
                              "literal": int(row["finish_reason"] == "eos" and row["response"].strip() == word)})
    assert len(seen) == (12 if has_full_swaps else 8) and all(ids == holdout for ids in seen.values())
    report = folder / "SUMMARY.json"
    consistent(report, {"/".join(k): v for k, v in sorted(counts.items())})
    paired = paired_report(folder, cfg, requests, [scored]) if has_full_swaps else ()
    return pipeline.seal("Crossword", plan, raw, scored, report, *paired)
