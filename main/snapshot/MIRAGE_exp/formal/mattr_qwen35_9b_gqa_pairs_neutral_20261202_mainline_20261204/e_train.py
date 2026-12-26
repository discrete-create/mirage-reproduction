"""Distributed full-answer MAttr, ported from the validated Qwen/Gemma E7 trainer."""

import json
import os
from datetime import timedelta
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path.cwd().resolve()
HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent
CORE = FORMAL / "mirage_circuits_v22_20261116"
sys.path.insert(0, str(CORE))

from adapter import DonorStore, OneVisionAdapter, InterventionSpec
from src.discovery.mattr.sigmoid_topk import sigmoid_topk
from src.discovery.training.common import (
    QuestionStream, read_jsonl, save_json, save_jsonl, save_torch, sha, tensor_tree_cpu,
)
from src.discovery.training.train import assert_frozen, load_target_pairs, parameter_versions

assert ROOT.name in ("T", "X")
OUT = ROOT


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    cap = int(os.environ["MIRAGE_MATTR_ALLOCATOR_BYTES"])
    torch.cuda.set_per_process_memory_fraction(min(1,cap/torch.cuda.get_device_properties(0).total_memory),0)
    dist.init_process_group(backend="gloo", init_method="file://" + os.environ["MATTR_RENDEZVOUS"],
                            rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]),
                            timeout=timedelta(minutes=15))
    rank, world = dist.get_rank(),dist.get_world_size()
    cfg_path = ROOT/"protocol/TRAIN_CONFIG.json"
    cfg = json.loads(cfg_path.read_text())
    target_path = ROOT/"data/TRAIN_TARGETS_J16.jsonl"
    groups, records = load_target_pairs(target_path)
    count = len(groups)
    assert count == cfg["data"]["verified_M_expected_groups"] and world == cfg["training_design"]["parallel_replicas"]
    assert sha(target_path)==cfg["data"]["targets_sha256"]
    bases = [records[q,"M"] for q in groups]
    donors = [records[q,"R"] for q in groups]
    m, optim = cfg["mattr"], cfg["optimization"]
    step_count, effective_batch, seed = m["steps_per_direction"],cfg["training_design"]["effective_batch_per_branch"],optim["primary_seed"]
    assert step_count==2000 and effective_batch==4
    preview = QuestionStream(count, 10000+seed)
    sampled = sorted(set(preview.take(step_count*effective_batch)))
    indices = sampled[rank::world]
    identity = {"method":"MAttr","task":"M","source":"R","seed":seed,"train_groups":count,
                "ranks":world,"effective_batch":effective_batch,
                "config_sha256":sha(cfg_path),"targets_sha256":sha(target_path),"worker_sha256":sha(__file__),
                "adapter_sha256":sha(HERE/"adapter.py")}
    torch.manual_seed(seed)
    a = OneVisionAdapter.from_pretrained(os.environ["MIRAGE_MATTR_MODEL_PATH"],device="cuda:0",
                                       dtype=torch.bfloat16,attention_backend=cfg["model"]["attention_backend"],
                                       cache_identity=identity)
    versions = parameter_versions(a.model)
    assert_frozen(a.model,versions)
    geometry = cfg["architecture"]
    assert (len(a.attention_layers), a.heads_per_layer, a.n_heads, a.head_dim, a.kv_heads) == tuple(
        geometry[k] for k in ("layers", "query_heads", "components", "head_dim", "kv_heads")
    )
    try:
        cache = DonorStore()
        check = indices[0]
        proof = a.validate_native(bases[check],donors[check],cache.get(donors[check]))
        save_json(ROOT/f"runs/preflight/rank{rank}.json",{"rank":rank,**proof})
        dist.barrier()
        if rank==0:
            proofs = [json.loads((ROOT/f"runs/preflight/rank{r}.json").read_text()) for r in range(world)]
            assert all(p["complete"] and p["teacher_forced_token_nll_exact"] for p in proofs)
            save_json(ROOT/"runs/preflight/E0_COMPLETE.json",{"complete":True,"identity":identity,"proofs":proofs})
        def mask_for(scores,k):
            return sigmoid_topk(scores,k,temperature=m["temperature"],iterations=m["bisection_iterations"])

        def score_loss(i,mask):
            row = bases[i]
            result = a.teacher_forced_loss([row],InterventionSpec(
                kind="soft_interchange",gates=mask,donor_heads=cache.get(donors[i]),
                donor_group_ids=[row["group_id"]]))
            audit = result["audit"]
            assert audit["hooks_removed"] and audit["head_hook_calls"] == [int(i in a.attention_slots) for i in range(a.n_layers)]
            return result["loss"]

        score = torch.nn.Parameter(torch.zeros(a.n_heads,device=a.device,dtype=torch.float32))
        opt = torch.optim.Adam([score],lr=m["learning_rate"],eps=m["adam_epsilon"],weight_decay=optim["weight_decay"])
        stream = QuestionStream(count,10000+seed)
        budget = np.random.default_rng(30000+seed)
        checkpoint = OUT/"CHECKPOINT.pt"
        start,elapsed,logs = 0,0.0,[]
        if checkpoint.is_file():
            state = torch.load(checkpoint,map_location="cpu",weights_only=False)
            assert state["identity"]==identity
            with torch.no_grad():
                score.copy_(state["parameter"])
            opt.load_state_dict(state["optimizer"])
            stream.load_state_dict(state["stream"])
            budget.bit_generator.state = state["budget_rng"]
            start,elapsed,logs = state["step"],state["active_seconds"],state["logs"]

        begun = time.monotonic()
        if rank==0:
            save_json(OUT/"PHASE.json",{"stage":"baseline","time":time.time()})
        initial = mask_for(torch.zeros_like(score),32)
        baseline = OUT/f"BASELINE_NLL_rank{rank}.json"
        initial_path = OUT/f"INITIAL_SOFT32_NLL_rank{rank}.json"
        if baseline.is_file() and initial_path.is_file():
            for path in (baseline,initial_path):
                previous = json.loads(path.read_text())
                assert [r["group_id"] for r in previous]==[groups[i] for i in indices]
                assert all(np.isfinite(r["mean_NLL"]) for r in previous)
        else:
            native_log,masked_log = [],[]
            with torch.no_grad():
                for i in indices:
                    native_log.append({"group_id":groups[i],"mean_NLL":float(a.teacher_forced_loss([bases[i]])["loss"])})
                    masked_log.append({"group_id":groups[i],"mean_NLL":float(score_loss(i,initial))})
            save_json(baseline,native_log)
            save_json(initial_path,masked_log)

        # Keep the hybrid decoder's BF16 gradient path reproducible under
        # the same training and serial-reference checks.
        torch.use_deterministic_algorithms(True)
        if rank==0:
            save_json(OUT/"PHASE.json",{"stage":"training","time":time.time()})
        for step in range(start,step_count):
            opt.zero_grad(set_to_none=True)
            k = int(budget.integers(1,a.n_heads))
            selected = stream.take(effective_batch)
            # Each rank takes its assigned questions individually, then ranks average all four gradients.
            first_slot = (rank-step*effective_batch)%world
            reduced = torch.zeros(a.n_heads+1,dtype=torch.float32)
            for slot in range(first_slot, effective_batch, world):
                opt.zero_grad(set_to_none=True)
                loss = score_loss(selected[slot],mask_for(score,k))
                loss.backward()
                assert score.grad is not None and torch.isfinite(score.grad).all()
                reduced[:-1].add_(score.grad.detach().cpu())
                reduced[-1].add_(loss.detach().cpu())
            if step==0:
                contributions = [torch.empty_like(reduced) for _ in range(world)]
                dist.all_gather(contributions,reduced)
                # Replay each shard with the same BF16 forward/backward and the
                # same loss scale, before combining rank-local FP32 gradients.
                # A rank-0-only replay changes the device and its execution history.
                reference = torch.nn.Parameter(score.detach().clone())
                replay = torch.zeros_like(reduced)
                for slot in range(first_slot, effective_batch, world):
                    loss = score_loss(selected[slot],mask_for(reference,k))
                    gradient, = torch.autograd.grad(loss,reference)
                    replay[:-1].add_(gradient.detach().cpu())
                    replay[-1].add_(loss.detach().cpu())
                torch.testing.assert_close(replay,reduced,rtol=1e-5,atol=1e-8)
                replays = [torch.empty_like(replay) for _ in range(world)]
                dist.all_gather(replays,replay)
            dist.all_reduce(reduced)
            reduced.div_(effective_batch)
            score.grad = reduced[:-1].to(a.device)
            assert torch.isfinite(score.grad).all()
            if step==0:
                if rank==0:
                    explicit = torch.stack(contributions).sum(dim=0)/effective_batch
                    torch.testing.assert_close(reduced,explicit,rtol=1e-6,atol=1e-8)
                    explicit_replay = torch.stack(replays).sum(dim=0)/effective_batch
                    torch.testing.assert_close(reduced,explicit_replay,rtol=1e-5,atol=1e-8)
                    reference = torch.nn.Parameter(score.detach().clone())
                    reference_losses = []
                    for i in selected:
                        loss = score_loss(i,mask_for(reference,k))
                        reference_losses.append(float(loss.detach()))
                        (loss/effective_batch).backward()
                    delta = reference.grad-score.grad
                    maximum = float(delta.abs().max())
                    relative = float(delta.norm()/reference.grad.norm().clamp_min(1e-12))
                    loss_error = abs(float(reduced[-1])-sum(reference_losses)/effective_batch)
                    relative_limit = torch.finfo(torch.bfloat16).eps/2
                    assert maximum<1e-6 or relative<relative_limit,(maximum,relative)
                    assert loss_error < relative_limit,loss_error
                    save_json(OUT/"GRADIENT_EQUIVALENCE.json",{"complete":True,"max_abs_error":maximum,
                              "relative_L2_error":relative,"reference_bf16_relative_limit":relative_limit,
                              "serial_reference_within_original_gradient_limit":maximum<1e-6 or relative<relative_limit,
                              "same_device_replay_max_abs_error":float((explicit_replay-reduced).abs().max()),
                              "checked_each_rank_against_same_device_replay":True,
                              "checked_collective_against_explicit_rank_sum":True,"mean_loss_error":loss_error,
                              "effective_batch":effective_batch,
                              "example_ids":[groups[i] for i in selected]})
                dist.barrier()
            norm = float(torch.nn.utils.clip_grad_norm_([score],optim["grad_clip_norm"]))
            opt.step()
            assert_frozen(a.model,versions)
            logs.append({"step":step+1,"k":k,"mean_NLL":float(reduced[-1]),"gradient_norm":norm,
                         "group_ids":[groups[i] for i in selected],"coverage":sum(n>0 for n in stream.counts),
                         "active_seconds":elapsed+time.monotonic()-begun})
            if (step+1)%10==0 or step==0 or step+1==1104:
                current = score.detach().cpu()
                replicas = [torch.empty_like(current) for _ in range(world)]
                dist.all_gather(replicas,current)
                assert all(torch.equal(current,value) for value in replicas)
                if rank==0:
                    if step+1 in (500,1104,2000):
                        order = sorted(range(a.n_heads),key=lambda i:(-float(current[i]),i))
                        save_json(OUT/f"TOP32_STEP{step+1}.json",order[:32])
                        save_jsonl(OUT/f"COMPONENT_SCORES_STEP{step+1}.jsonl",(
                            {**a.components[i],"score":float(current[i]),"rank":position}
                            for position,i in enumerate(order,1)))
                    save_torch(checkpoint,{"identity":identity,"step":step+1,"parameter":current,
                               "optimizer":tensor_tree_cpu(opt.state_dict()),"stream":stream.state_dict(),
                               "budget_rng":budget.bit_generator.state,"logs":logs,
                               "active_seconds":logs[-1]["active_seconds"]})
                    save_jsonl(OUT/"LOG.jsonl",logs)
                    save_json(OUT/"PROGRESS.json",logs[-1])
                    print(json.dumps(logs[-1]),flush=True)

        passes,remainder = divmod(step_count*effective_batch,count)
        assert stream.counts.count(passes)==count-remainder and stream.counts.count(passes+1)==remainder
        assert sampled == [i for i, count in enumerate(stream.counts) if count]
        if rank==0:
            save_json(OUT/"PHASE.json",{"stage":"final_nll","time":time.time()})
        final_mask = mask_for(score.detach(),32)
        with torch.no_grad():
            measured = [{"group_id":groups[i],"mean_NLL":float(score_loss(i,final_mask))} for i in indices]
        save_json(OUT/f"FINAL_SOFT32_NLL_rank{rank}.json",measured)
        dist.barrier()
        if rank==0:
            values = score.detach().cpu()
            order = sorted(range(a.n_heads),key=lambda i:(-float(values[i]),i))
            heads = [{**a.components[i],"score":float(values[i]),"rank":position}
                     for position,i in enumerate(order,1)]
            save_torch(OUT/"SCORES.pt",values)
            save_jsonl(OUT/"COMPONENT_SCORES.jsonl",heads)
            for size in (32,24,16,8):
                save_json(OUT/f"TOP{size}.json",heads[:size])
            save_json(OUT/"COMPLETE.json",{"complete":True,"identity":identity,"steps":step_count,
                      "processed_examples":step_count*effective_batch,"distinct_groups":len(sampled),
                      "eligible_groups":count,
                      "weights_frozen":True,"exposure_counts":dict(zip(groups,stream.counts)),
                      "rankings_sha256":sha(OUT/"COMPONENT_SCORES.jsonl")})
    finally:
        a.close()
        dist.destroy_process_group()


if __name__=="__main__":
    main()
