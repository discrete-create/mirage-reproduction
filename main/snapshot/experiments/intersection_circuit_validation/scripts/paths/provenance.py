"""Record source and model provenance independently of mutable run status."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT.parents[1]
sys.path.insert(0,str(BASE/'experiments/p0_background_replacement_mediation'))
import worker
worker.imports()
from common import load_frozen_manifest
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[
'MIRAGE_ACL_v29_full2000/scripts/s7_path_blocking_2000.py',
'MIRAGE_ACL_v29_full2000/scripts/s5_bg_semantic_2000.py',
'MIRAGE_ACL_v27_causal/scripts/run_exp2_mediation.py',
'MIRAGE_ACL_v27_causal/scripts/run_exp3_h5_path.py',
'MIRAGE_ACL_v27_causal/scripts/run_exp1_necessity.py',
'MIRAGE_ACL_v27_causal/scripts/run_h5_scene_counterfactual.py',
'MIRAGE_ACL_v28_revisions/expD_hx_necessity/run_d.py',
'MIRAGE_ACL_supp_v25/scripts/run_e2_build_heads.py',
'MIRAGE_ACL_rebuttal_W123/tc_judge_helper.py',
'experiments/p0_background_replacement_mediation/worker.py',
'experiments/p0_background_replacement_mediation/config/design_audit.json',
'experiments/p0_asserted_circuit_response/paired_stats.py',
'MIRAGE_C3_20261218/torchcast_local.py',
'torchcast_decision_deploy/batch_config.json',
'MIRAGE_v8_full_beautified_src.zip']
record={'implementation_sha256':{str(p):sha(p) for p in (ROOT/'scripts/paths').glob('*.py')},'source_sha256':{str(BASE/p):sha(BASE/p) for p in files if (BASE/p).exists()},'models':{},'decode_caps':{'E3':16,'E4':12,'E5':16,'E5_clean':16,'E6':16,'E8':16},'judge':{'model':'torchcast-decision-4b-v1.3','revision':'004acea2e23056bc79415cfa69b9f3ea4254e6d0'}}
for m in ('qwen3vl','gemma3_4b'):
    man=load_frozen_manifest(m)
    x={r['index'] for r in man['x_top32_rows']};t={r['index'] for r in man['t_top32_rows']}
    assert len(x)==len(t)==32 and x&t==set(man['shared_indices'])
    record['models'][m]={'HX_ranked':[r['index'] for r in man['x_top32_rows']],'HT_ranked':[r['index'] for r in man['t_top32_rows']],'shared':man['shared_indices'],'revision':man['revision'],'model_path':str(man['model_path']),'manifest_sha256':man['sha256']}
worker.atomic(ROOT/'config/paths/source_provenance.json',record)
