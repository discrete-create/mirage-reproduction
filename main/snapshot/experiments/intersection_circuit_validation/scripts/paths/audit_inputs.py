"""Verify the frozen image pairs and disjoint ranking attestations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image,ImageFilter
from safetensors.numpy import load_file

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT.parents[1]
S5=BASE/'MIRAGE_ACL_v29_full2000/s5_bg_semantic'
P0=BASE/'experiments/p0_background_replacement_mediation'
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def rgb(path):
    with Image.open(path) as im:return np.array(im.convert('RGB'))
def main():
    d=read(S5/'design_2000.json')
    previous={x['question_id']:x for x in read(P0/'config/design_audit.json')['pairs']}
    release_hashes=read(BASE/'frozen/scene_rgb_sha256.json') if (BASE/'frozen/scene_rgb_sha256.json').is_file() else {}
    assert len(d['qids'])==2000 and len({r['source_image_id'] for r in d['rows'].values()})==1768
    def check(q):
        r=d['rows'][q];paths=r['images']
        a,b,clear,blur,clean=[rgb(paths[k]) for k in ('A_orig_bg_meanfill','B_unrelated_real_bg','T_bg0','T_blur64','E_clean_blur64_blackbox')]
        assert a.shape==b.shape==clear.shape==blur.shape==clean.shape
        h,w=a.shape[:2];x1,y1,x2,y2=r['target_box_xyxy'];x1=max(0,x1);y1=max(0,y1);x2=min(w,x2);y2=min(h,y2)
        box=np.s_[y1:y2,x1:x2]
        assert np.all(a[box]==r['mean_rgb']) and np.array_equal(a[box],b[box])
        assert all(np.all(x[box]==0) for x in (clear,blur,clean))
        expected=np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(64)));expected[box]=0
        assert np.array_equal(expected,clean)
        assert r['donors']['B']['image_id']!=r['source_image_id']
        hashes={k:sha(paths[k]) for k in ('A_orig_bg_meanfill','B_unrelated_real_bg','T_bg0','T_blur64','E_clean_blur64_blackbox')}
        if q in release_hashes:
            for arm in ('A_orig_bg_meanfill','B_unrelated_real_bg','T_blur64','E_clean_blur64_blackbox'):
                assert hashlib.sha256(rgb(paths[arm]).tobytes()).hexdigest()==release_hashes[q][arm]
        else:
            assert hashes['A_orig_bg_meanfill']==previous[q]['A_sha256'] and hashes['B_unrelated_real_bg']==previous[q]['B_sha256']
        return dict(question_id=q,source_image_id=r['source_image_id'],hashes=hashes,legacy_blur_diff_pixels=int(np.any(blur!=clean,axis=2).sum()),target_pixels_exact=True,zero_leakage_reconstruction_exact=True)
    with ThreadPoolExecutor(max_workers=6) as pool:checks=list(pool.map(check,d['qids']))
    ranking={}
    for mk,name in [('qwen3vl','Qwen3-VL-8B'),('gemma3_4b','Gemma-3-4B')]:
        folder=BASE/'MIRAGE_exp/formal/已完成模型结果_20261206'/name/'Disjoint';summary=read(folder/'SUMMARY.json')
        cfg=read(ROOT/'config/paths'/f'{mk}.json')
        frozen=load_file(cfg['compact_basis']);available=set(frozen['head_indices'].tolist())
        ranking[mk]={}
        for seed in range(1701,1704):
            meta=summary[f'seed{seed}'];assert meta['attestation']['question_ids_overlap']==meta['attestation']['normalized_stems_overlap']==0
            tops=[]
            for view in ('X','T'):
                path=folder/f'seed{seed}'/view;top=read(path/'TOP32.json')
                scores=[json.loads(l) for l in (path/'COMPONENT_SCORES.jsonl').open()]
                assert sorted(scores,key=lambda r:r['rank'])[:32]==top
                assert all(top[i]['score']>=top[i+1]['score'] for i in range(31))
                branch=meta['branches'][view]
                assert sha(path/'TOP32.json')==branch['top32_sha256'] and sha(path/'COMPONENT_SCORES.jsonl')==branch['ranking_sha256']
                tops.append({r['index'] for r in top})
            c=sorted(tops[0]&tops[1]);assert c==cfg['seed_rankings'][str(seed)]
            ranking[mk][str(seed)]=dict(heads=c,missing_compact=sorted(set(c)-available),attestation=meta['attestation'])
    out=ROOT/'config/paths/input_audit.json';tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(n=2000,n_images=1768,images=checks,rankings=ranking),indent=2));tmp.replace(out)
    print('Verified 2000 original image pairs, zero leakage reconstructions and split rankings',flush=True)
if __name__=='__main__': main()
