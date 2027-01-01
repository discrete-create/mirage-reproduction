"""Replay Gemma E7's original batch and arm order with post-patch capture."""
from pathlib import Path
import sys

from capture import CORE_PATH, OUT, publish_json

import core_runner as core


def main(gpu):
    core.gpu_setup(gpu)
    import torch

    model = "gemma3_4b"
    manifest = core.load_frozen_manifest(model)
    cfg = manifest["cfg"]
    roster = core.read_json(CORE_PATH / "head_rosters.json")[model]
    assert core.sha256_file(manifest["basis_path"]) == roster["basis_sha256"]
    req = {row["question_id"]: row for row in core.read_jsonl(cfg["requests"])}
    _, _, adapter, _ = core.load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(
        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"])
    hist = CORE_PATH / "per_sample_results" / "core" / model
    output, differences = [], []
    fields = ("input_ids", "output_token_ids", "response", "finish_reason",
              "none_margin", "none_logit_margin")
    try:
        live = core.Live(model, manifest, engine, roster)
        tests = (
            ("E7_nat", cfg["prompts"]["R"], (("native", None), ("C_rank4", "r4"), ("C_full", "full"))),
            ("E7_nat_textdonor", core.NAT_PROMPT, (("C_full", "full"),)),
        )
        for stage, donor_prompt, arms in tests:
            for path in sorted((hist / stage).glob("[0-9]*.jsonl")):
                ref = core.read_jsonl(path)
                ids = [row["question_id"] for row in ref if row["condition_name"] == arms[0][0]]
                enc = live.encode(req, ids, "T", core.NAT_PROMPT)
                with engine.image_cache(max_entries=2):
                    donor = live.capture(live.encode(req, ids, "X", donor_prompt))
                    for arm, kind in arms:
                        heads = roster["C"] if kind else ()
                        # Original arm order with the original generation on the same
                        # record, then capture at the same position in a second pass.
                        before, _, _ = live.generate(enc, 20, donor=donor, heads=heads, kind=kind)
                        patched, states, _ = live.generate(enc, 20, donor=donor, heads=heads, kind=kind, capture=True)
                        if kind == "full":
                            assert torch.equal(live.z(states), live.z(donor))
                        previous = [row for row in ref if row["condition_name"] == arm]
                        for q, baseline, captured, historic in zip(ids, before, patched, previous, strict=True):
                            assert q == historic["question_id"]
                            changed = [field for field in fields if baseline[field] != captured[field]]
                            assert not changed, (stage, arm, q, changed)
                            changed = [field for field in fields if captured[field] != historic[field]]
                            if changed:
                                differences.append(dict(condition=f"{stage}/{arm}", question_id=q,
                                    fields=changed,
                                    replay={field: captured[field] for field in changed},
                                    historical={field: historic[field] for field in changed}))
                            if kind:
                                output.append(dict(condition=f"{stage}/{arm}", question_id=q,
                                                   z=captured["z"], response=captured["response"]))
                print(stage, path.stem, "archive mismatch count", len(differences), flush=True)
    finally:
        engine.close()
        print("peak allocated", torch.cuda.max_memory_allocated(),
              "peak reserved", torch.cuda.max_memory_reserved(), flush=True)
    assert len(output) == 900 and len({(r["condition"], r["question_id"]) for r in output}) == 900
    publish_json(OUT / "gemma3_4b_e7_archive_order.jsonl", output)
    publish_json(OUT / "gemma3_4b_e7_archive_order_diagnostics.jsonl", differences)


if __name__ == "__main__":
    main(sys.argv[1])
