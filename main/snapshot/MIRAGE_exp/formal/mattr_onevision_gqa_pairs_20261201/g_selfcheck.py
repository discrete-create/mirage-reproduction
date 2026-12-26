"""Local CPU tests of OneVision GQA execution, gate fitting, and shard checking."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig

from adapter import OneVisionAdapter, load_processor
from g_analyses import (_all_thresholds, _g2_jobs, _g3_arm, _g4_jobs, _paired_aurc_bootstrap,
                        _query_family, operating_point, soft_calibrate)
from g_common import check_artifact
from g_native import PrefillHooks, bank, query_by_layer
from g_worker import Worker, save_np
from onevision_protocol import CONFIG, ROOT, atomic, digest, indexed, read


def cpu_model(model_path):
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    text = cfg.text_config
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 256, 256, 2
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 32, 8, 8
    text.layer_types = ["full_attention"] * 2
    vision = cfg.vision_config
    vision.hidden_size, vision.intermediate_size, vision.out_hidden_size = 128, 256, 256
    vision.num_hidden_layers, vision.num_attention_heads = 1, 4
    native = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True,
                attn_implementation="sdpa",dtype=torch.bfloat16).eval().requires_grad_(False)
    native.generation_config = GenerationConfig.from_pretrained(model_path,local_files_only=True)
    adapter = OneVisionAdapter(load_processor(model_path), native, "cpu")
    orig = adapter.generate
    adapter.generate = lambda e, **kw: orig(e, **{**kw,"cap":2})
    return adapter


def worker_test(cfg, path):
    model=cpu_model(cfg["model"])
    worker=Worker.__new__(Worker)
    worker.cfg,worker.model=cfg,model
    worker.data=indexed(cfg["requests"])
    worker.none_token=model.tokenizer.encode("None",add_special_tokens=False)[0]
    candidate=model.tokenizer.encode("brown",add_special_tokens=False)[0]
    worker.attr={k:[candidate] for k in ("color","material","shape")}
    worker.qread={}
    heads=[0,1,32,33]
    qids=cfg["calibration_qids"][:2]
    encodings={(c,p):worker.encode(qids,c,p) for c in "TSOX" for p in ("M","R","R1_neutral")}
    with torch.no_grad(), model.image_cache():
        proof=worker.prompt_proof(qids,encodings,{"conditions":list("TX")})
        proof_file=path/"PROMPT.jsonl"
        atomic(proof_file,proof,jsonl=True)
        assert check_artifact({"destination":str(proof_file),"qids":qids,"kind":"prompt_proof","conditions":list("TX")})
        rows=worker.g0(qids,encodings,{"condition":"T","rosters":{"top32":heads},"full":True,"native_reference_missing":False})
        assert len(rows)==len(qids)*3
        assert {r["arm"] for r in rows}=={"R1_neutral","neutral_top32","full_top32"}
        query=worker.capture(qids, {("T","M"):encodings["T","M"]}, {"encodings":[("T","M")],"roster":heads,
                  "retain_out":True,"rotated":True,"top":heads,"include_residual":True,"rin_layers":[0,1]})
        assert query["q"].shape==query["qread"].shape==(2,4,8)
        assert query["attention"].shape==(2,4,8) and query["residual"].shape==(2,2,256)
        b=np.ones((32,1),np.float32)/np.sqrt(32)
        choices={"native":{"condition":"S","operation":"native","generate":True},
                 "full":{"condition":"S","operation":"full","donor":"T","generate":True},
                 "projected":{"condition":"T","operation":"project","donor":"S","basis":"all","generate":True}}
        basis=path/"basis.npz"
        save_np(basis,all=b.astype(np.float32))
        outputs=worker.g2(qids,{k:v for k,v in encodings.items() if k in (("S","R1_neutral"),("T","R1_neutral"))},
                  {"prompt":"R1_neutral","basis_bank":str(basis),"union":heads,"top":heads,"choices":choices})
        assert len(outputs)==6 and all(len(x["attention_none"])==4 for x in outputs)
        fixed=path/"fixed.npz"
        save_np(fixed,fix=np.reshape(np.linspace(0,.5,32,dtype=np.float32),(4,8)))
        steered=worker.g3(qids,encodings,{"condition":"T","choices":{
                "cache":{"operation":"cache","donor":"R1_neutral"},
                "fixed":{"operation":"add","vector":"fix","roster":heads,"dose":1.}},
                "donors":["R1_neutral"],"direction_bank":str(fixed),"top":heads})
        assert len(steered)==4
        readout=path/"readout.npz"
        save_np(readout,**{k+"_w":np.ones(shape,np.float32)/shape
                     for k,shape in (("query",32),("query_beta0",32),("query_beta1",32),("early_0",16))},
                     **{k+"_b":np.asarray(0,np.float32) for k in ("query","query_beta0","query_beta1","early_0")})
        gate={"b":0.,"tau":1.,"thresholds":{"hard":0.},"forms":["soft","hard"]}
        signals=dict.fromkeys(("query","query_beta0","query_beta1"),{"kind":"query","heads":heads})
        settings={"condition":"T","readouts":str(readout),"directions":str(fixed),"vector":"fix",
                   "top":heads,"union":heads,"signal_prompt":"M","residual_layer":0,"alpha":1.,
                   "donor":"R1_neutral","signals":signals,"gates":dict.fromkeys(signals,gate)}
        gate_results=worker.g4(qids,encodings,{**settings,"primary_write":"fixed"})
        assert len(gate_results)==24
        for method in ("fixed","cache"):
            early=worker.g4(qids,encodings,{**settings,"primary_write":method,"early_only":True,
                            "gates":{"early_0":{**gate,"cutoff":0}}})
            assert len(early)==2 and all(0<=r["gate_strength"]<=1 for r in early)
    neutral_s=encodings["S","R1_neutral"]
    neutral_t=encodings["T","R1_neutral"]
    with torch.no_grad():
        zs,a=worker.prefill(neutral_s,observe=("q",),layers=[0,1])
        zt,b=worker.prefill(neutral_t,observe=("q",),layers=[0,1])
        expect, _=worker.prefill(neutral_s,query=query_by_layer(heads,bank(a.values,heads,"q")))
        torch.testing.assert_close(zs,expect,rtol=0,atol=0)
    u=torch.nn.Parameter(torch.linspace(0,1,32)[:,None])
    s,t=(bank(k.values,heads,"q").float() for k in (a,b))
    basis=torch.linalg.qr(u,mode="reduced")[0]
    projected=s+(((t-s).flatten(1)@basis) @ basis.T).view_as(s)
    z,_=worker.prefill(neutral_s,query=query_by_layer(heads,projected))
    z.float().log_softmax(-1)[:,worker.none_token].square().mean().backward()
    assert u.grad.abs().max()>0 and torch.isfinite(u.grad).all()
    assert all(x.grad is None for x in model.model.parameters())
    model.close()
    return {"model_full_weights":False, "g0_prompt_proof_rows":len(proof),"g1_capture_and_source_mass":True,
            "g2_native_full_and_projected_generation":len(outputs),"g2_subspace_grad":float(u.grad.abs().max()),
            "g3_cache_and_fixed_rows":len(steered),"g4_two_pass_native_rows":len(gate_results),
            "g4_single_pass_fixed_and_cached":True}


def stats_test(path):
    rng=np.random.default_rng(345)
    groups=np.repeat(np.arange(10),2)
    t,s,o=(rng.standard_normal((20,8),dtype=np.float32)+shift for shift in (1.25,.3,-.3))
    family,notes=_query_family(t,s,o,groups,np.eye(8,1,dtype=np.float32))
    assert set(family)=={0.,.5,1.,2.,4.} and np.isfinite(notes["cosine_A_C_standardized"])
    x=np.concatenate([t,s,o],axis=0)
    scores=x@family[1.][0]+family[1.][1]
    labels=np.repeat(list("TSO"),20)
    point=operating_point(scores,labels)
    assert point["recall_T"]>=.85
    soft=soft_calibrate(scores,labels=="T")
    assert soft["tau"] in (.25,.5,1.,2.)
    thresholds,c,e=_all_thresholds(np.array([1.,1.,.4]),np.array([1.,-1.,1.]),0.)
    np.testing.assert_allclose(e,[0.,0.,1/3])
    conf=np.array([.5,.9,.7,.4,.9,.7])
    covered=np.ones(6,dtype=bool)
    p=np.array([True,False,False,False,False,False])
    rr=_paired_aurc_bootstrap({"candidate":(conf,covered,p),"control":(conf,covered,~p)},{"control":["control"]},
                               np.array(["A","B"]),"candidate")["control"]
    assert rr["mean"]>0 and rr["valid_draws"]==9999
    c=SimpleNamespace(folder=path,top={"T":list(range(32))},union=list(range(32)),
                      cal=["q1","q2"],main=["q3"],no_sham=["q4"],holdout=["q3","q4"])
    g2=_g2_jobs(c,"cal",c.cal,{"full":{"condition":"S","operation":"full","donor":"T"}},path/"basis.npz")
    assert g2[0]["encodings"]==[["S","R1_neutral"],["T","R1_neutral"]]
    r="R1_neutral"
    dirs={r:{name:{"vector":name,"roster":c.top["T"]}
                     for name in ("v_raw","v_ev","v_ev_O","v_text","mean_replace",
                                  *[f"v_rand_{i}" for i in range(10)],*[f"v_randheads_{i}" for i in range(10)])}}
    g3=_g3_arm(c,"calibration",path/"directions.npz",dirs)
    assert len(g3)==3 and len(g3[0]["choices"])==122
    names=("query","query_beta0","query_beta1","residual","cast","logits","entropy","maxprob",
           *[f"random_{i+1:02d}" for i in range(20)])
    gate=dict.fromkeys(names,{"forms":["soft","hard"]})
    g4=_g4_jobs(c,"heldout",{"prompt":"M","readouts":{"path":"mock"},"residual_layer":16},
       {"bank":{"path":"mock"},"vector":"v","alpha":1.,"primary_write":"fixed","donor":r},
       {},dict.fromkeys(names,{}),{"T":c.main},gates=gate)
    assert len(g4[0]["gates"])*2+7==63
    return {"g2_plan_encodings":g2[0]["encodings"],"g3_calibration_arms_with_cache_per_donor":122,
            "g4_logical_arms_with_early":63,"g4_tie_aware_hard_sweep":[float(x) for x in e],
            "g4_rule_paired_AURC_cluster_draws":rr["valid_draws"]}


def main():
    torch.set_num_threads(1)
    torch.manual_seed(627)
    with TemporaryDirectory(prefix="g_selfcheck_",dir=ROOT/"runtime") as tmp:
        path=Path(tmp)
        with patch("g_native.WIDTH",8), patch("g_worker.WIDTH",8):
            runtime=worker_test(read(CONFIG),path)
        stats=stats_test(path)
    report={**runtime,**stats,"complete":True,"config_sha256":digest(CONFIG),
            "code_sha256":{p.name:digest(p) for p in sorted(ROOT.glob("g_*.py"))}}
    atomic(ROOT/"runtime"/"G_STAGE_PREFLIGHT.json",report)
    print(report)


if __name__=="__main__":
    main()
