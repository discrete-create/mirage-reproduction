"""Collect shared-head outputs on all development and held-out questions."""
import os
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT.parent / "MIRAGE_latex_r2_full2000"))
import replay
from replay import load_frozen_manifest, load_model_stack, read_jsonl, write_json


def capture(model, shard):
    import torch
    from exp6b_gemma4_h4 import capture_wo_only
    from run_qwen35_n1000 import capture_fast, get_first_token_ids, patch_qwen_conv3d_to_linear

    m = load_frozen_manifest(model)
    cfg = m["cfg"]
    shared = sorted(m["shared_indices"])
    hpl = int(cfg["geometry"]["heads"])
    dev = sorted(cfg["protocol"]["candidate_qids"])
    hold = sorted(cfg["holdout_qids"])
    assert len(set(dev)) == 8000 and len(set(hold)) == 2000 and not set(dev) & set(hold)
    requests = {r["question_id"]: r for r in read_jsonl(replay.REQUESTS)}
    qwen = model == "qwen35_9b"
    dest = OUT / "captures"
    dest.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(replay.CAP / torch.cuda.get_device_properties(0).total_memory)
    _, _, adapter, _ = load_model_stack(model)
    engine = adapter.OneVisionAdapter.from_pretrained(cfg["model"], "cuda:0", torch.bfloat16,
                                                       cfg["decoder"]["attention_backend"])
    try:
        if qwen:
            patch_qwen_conv3d_to_linear(engine.model)
            none_ids = get_first_token_ids(engine.tokenizer, ["None", " None"])
        for split, ids, views in [("dev", dev, ("T",)), ("hold", hold, replay.VIEWS)]:
            ids = ids[shard::2]
            for view in views:
                for prompt, arm in replay.ARMS.items():
                    for start in range(0, len(ids), 384):
                        batch = ids[start:start + 384]
                        path = dest / f"{model}_{shard}_{split}_{view}_{prompt}_{start:04d}.npz"
                        if path.exists():
                            with np.load(path) as f:
                                assert f["qids"].tolist() == batch and np.isfinite(f["wo"]).all()
                            continue
                        rows = [{"question": requests[q]["question"], "image_path": requests[q]["paths"][view]} for q in batch]
                        if qwen:
                            lengths = [int(np.prod(requests[q]["image_grid_thw"])) for q in batch]
                            wo, _, _ = capture_fast(engine, rows, lengths, cfg["prompts"][arm],
                                                    "image", shared, hpl, none_ids, bs=48)
                        else:
                            wo = capture_wo_only(engine, rows, cfg["prompts"][arm], shared, hpl, 32)
                        assert wo.shape[:2] == (len(batch), len(shared)) and np.isfinite(wo).all()
                        tmp = path.with_suffix(".tmp.npz")
                        np.savez(tmp, qids=np.array(batch), wo=wo)
                        tmp.replace(path)
                        print(model, shard, split, view, prompt, start + len(batch), len(ids), flush=True)
        write_json(OUT / "status" / f"{model}_{shard}_peak.json",
                   {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()})
    finally:
        engine.close()


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "MIRAGE_ACL_v27_causal/scripts"))
    from run_exp4_6_gaps import device_peaks
    model, shard = sys.argv[1], int(sys.argv[2])
    with device_peaks([int(os.environ["CUDA_VISIBLE_DEVICES"])], OUT / "status" / f"{model}_{shard}_memory.json"):
        capture(model, shard)
