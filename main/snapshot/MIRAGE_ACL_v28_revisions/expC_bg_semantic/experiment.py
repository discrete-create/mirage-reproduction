#!/usr/bin/env python3
"""Build paired H5 controls, replay the frozen readouts, and run local judging."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path('@ROOT@')
OUT = Path(__file__).resolve().parent
H5 = ROOT / 'MIRAGE_ACL_supp_v26_W2W3'
OLD = H5 / 'Mechanism_Why'
NONBLACK = H5 / 'Final_Polish/results/nonblack_occlusion'
V27 = ROOT / 'MIRAGE_ACL_v27_causal/results/exp3_h5_path'
REBUTTAL = ROOT / 'MIRAGE_ACL_rebuttal_W123'
DEPLOY = ROOT / 'torchcast_decision_deploy'
BOXES = ROOT / 'MIRAGE_exp/formal/gqa_grounded_attribute_boxes_20261125/gqa_10000_boxes.jsonl'
GPUS = {'qwen3vl': '3', 'gemma3_4b': '4'}
A, B, C, D, EM, EB, F50, F100, OBLUR = CONDITIONS = (
    'A_orig_bg_meanfill', 'B_unrelated_real_bg', 'C_conflicting_real_bg',
    'D_shuffled_bg_32px', 'E_clean_blur64_meanfill', 'E_clean_blur64_blackbox',
    'F_50_graypatch_meanfill', 'F_100_graybg_meanfill', 'O_clean_blur64_intact',
)
FRESH = CONDITIONS[1:]
ALLOCATOR = 91268055040

sys.dont_write_bytecode = True
sys.path[:0] = [str(H5 / 'Final_Polish/scripts'), str(H5 / 'scripts'), str(REBUTTAL)]
import run_nonblack_occlusion as nonblack
import run_h5_scene_counterfactual as h5
from v25_rules import canonical_val


def dump(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def hash_seed(value):
    return int(hashlib.md5(value.encode()).hexdigest()[:8], 16)


def inputs():
    requests = {r['question_id']: r for r in h5.read_jsonl(h5.SHAM_REQ)}
    boxes = {r['question_id']: r for r in h5.read_jsonl(BOXES)}
    manifests, samples = {}, {}
    for model in GPUS:
        manifest = manifests[model] = h5.load_frozen_manifest(model)
        frozen = h5.read_json(h5.P0_ROOT / 'P0_1_dprobe_normmatched/SUMMARY.json')['models'][model]
        samples[model] = sorted(frozen.get('sample_qids') or manifest['cfg']['holdout_qids'])[:500]
        assert len(set(samples[model])) == 500
        assert set(samples[model]) <= set(manifest['cfg']['holdout_qids'])
    return requests, boxes, manifests, samples


def clipped(box, width, height):
    return [max(0, min(dim, int(v))) for v, dim in zip(box, (width, height) * 2)]


def projected_box(donor, width, height):
    return [value * new / old for value, new, old in zip(
        donor['target_box_xyxy'], (width, height) * 2, donor['source_dimensions'] * 2
    )]


def visible_fraction(donor, recipient):
    box = recipient['target_box_xyxy']
    d = projected_box(donor, *recipient['source_dimensions'])
    overlap = max(0, min(box[2], d[2]) - max(box[0], d[0])) * max(0, min(box[3], d[3]) - max(box[1], d[1]))
    return 1 - overlap / ((d[2] - d[0]) * (d[3] - d[1]))


def name_terms(name):
    return {re.sub(r'(?<=\w)s$', '', word) for word in re.findall(r'[a-z]+', name.lower())} - {
        'a', 'an', 'the', 'of', 'one', 'other', 's', 'and', 'in', 'on',
    }


def make_donors(requests, boxes, manifests, samples):
    pool = sorted(set.intersection(*(set(m["cfg"]["holdout_qids"]) for m in manifests.values())))
    assert pool
    labels = {q: canonical_val(b['answer']) for q, b in boxes.items()}
    inventories = defaultdict(set)
    for q, r in requests.items():
        inventory = inventories[r['source_image_id']]
        inventory.update(name_terms(boxes[q]['object_name'] or ''))
        for ref in r.get('question_referents', []):
            inventory.update(name_terms(ref['name'] or ''))
    donors = {}
    for q in sorted(set().union(*samples.values())):
        r = requests[q]
        scene = r['source_image_id']
        category = canonical_val(boxes[q]['object_name'])
        size = np.array(r['source_dimensions'])
        permitted = [
            d for d in pool if requests[d]['source_image_id'] != scene
        ]
        conflicting = [
            d for d in permitted if requests[d]['property'] == r['property']
            and labels[d] != labels[q]
        ]
        if not conflicting:
            raise ValueError(f'No visible conflicting donor for {q}')
        fractions = {d: visible_fraction(requests[d], r) for d in conflicting}
        fully_visible = [d for d in conflicting if fractions[d] >= 0.99]
        if not fully_visible:
            best = max(fractions.values())
            fully_visible = [d for d in conflicting if fractions[d] == best]
        c = min(fully_visible, key=lambda d: (
            canonical_val(boxes[d]['object_name']) != category,
            hash_seed(f'C|{q}|{d}'), d,
        ))
        unrelated = [
            d for d in permitted if requests[d]['source_image_id'] != requests[c]['source_image_id']
            and not (inventories[requests[d]['source_image_id']] & inventories[scene])
        ]
        if not unrelated:
            raise ValueError(f'No annotation-disjoint unrelated donor for {q}')
        b = min(unrelated, key=lambda d: (
            labels[d] == labels[c] and requests[d]['property'] == r['property'],
            np.linalg.norm(np.log(np.array(requests[d]['source_dimensions']) / size)),
            hash_seed(f'B|{q}|{d}'), d,
        ))
        donors[q] = {'B': b, 'C': c}
    return donors


def patch_shuffle(base, mask, q):
    height, width = mask.shape
    groups = defaultdict(list)
    for y in range(0, height, 32):
        for x in range(0, width, 32):
            loc = np.s_[y:y+32, x:x+32]
            local = mask[loc]
            if not local.all():
                groups[(local.shape, local.tobytes())].append(loc)
    result = base.copy()
    rng = np.random.default_rng(hash_seed(f'D|{q}'))
    moved = 0
    for group in groups.values():
        # A random cycle moves every tile with a compatible destination.
        order = rng.permutation(len(group))
        if len(order) < 2:
            continue
        for dest, src in zip(order, np.roll(order, 1)):
            result[group[dest]] = base[group[src]]
            moved += int((~mask[group[dest]]).sum())
    return result, moved / int((~mask).sum()) if (~mask).any() else None


def build():
    requests, boxes, manifests, samples = inputs()
    donors = make_donors(requests, boxes, manifests, samples)
    entries = {}
    for c in CONDITIONS:
        (OUT / 'images' / c).mkdir(parents=True, exist_ok=True)
    for i, (q, pair) in enumerate(donors.items()):
        req = requests[q]
        with Image.open(req['paths']['O']) as orig:
            orig = np.array(orig.convert('RGB'))
        height, width = orig.shape[:2]
        x1, y1, x2, y2 = box = clipped(req['target_box_xyxy'], width, height)
        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = True
        assert mask.any()
        mean = (np.round(orig[~mask].mean(axis=0)).astype(np.uint8) if (~mask).any()
                else np.full(3, 128, dtype=np.uint8))
        base = orig.copy()
        base[mask] = mean
        with Image.open(NONBLACK / 'imgs/T_meanfill' / f'{q}.png') as cached:
            assert np.array_equal(base, np.array(cached.convert('RGB'))), q
        frames = {A: base}
        for cond, key in ((B, 'B'), (C, 'C')):
            with Image.open(requests[pair[key]]['paths']['O']) as img:
                frame = np.array(img.convert('RGB').resize((width, height), Image.Resampling.BICUBIC))
            frame[mask] = mean
            frames[cond] = frame
        frames[D], moved = patch_shuffle(base, mask, q)
        # Permutation moves RGB tuples, not just independent channel values.
        rgb_weights = np.array([65536, 256, 1], dtype=np.int32)
        assert np.array_equal(np.sort(frames[D][~mask] @ rgb_weights), np.sort(base[~mask] @ rgb_weights))
        blurred = np.array(Image.fromarray(base).filter(ImageFilter.GaussianBlur(64)))
        for cond, fill in ((EM, mean), (EB, 0), (OBLUR, orig[mask])):
            frames[cond] = blurred.copy()
            frames[cond][mask] = fill
            assert np.array_equal(frames[cond][~mask], blurred[~mask])
        # Changing all original box pixels cannot change the clean blur.
        altered = orig.copy()
        altered[mask] ^= 255
        altered[mask] = mean
        assert np.array_equal(base, altered)
        with Image.open(OLD / 'h5_counterfactual_imgs/T_blur64' / f'{q}.png') as legacy:
            changed = np.any(np.array(legacy.convert('RGB'))[~mask] != frames[EB][~mask], axis=1)
        cells = [np.s_[y:y+16, x:x+16] for y in range(0, height, 16) for x in range(0, width, 16)
                 if not mask[y:y+16, x:x+16].all()]
        order = np.random.default_rng(hash_seed(q)).permutation(len(cells))
        frames[F50] = base.copy()
        for j in order[:round(len(cells) / 2)]:
            frames[F50][cells[j]] = 128
        frames[F50][mask] = mean
        frames[F100] = np.full_like(base, 128)
        frames[F100][mask] = mean
        with Image.open(OLD / 'h5_counterfactual_imgs/T_bg50' / f'{q}.png') as legacy:
            assert np.array_equal(frames[F50][~mask], np.array(legacy.convert('RGB'))[~mask])
        images = {}
        for c, frame in frames.items():
            dest = OUT / 'images' / c / f'{q}.png'
            Image.fromarray(frame).save(dest, compress_level=1)
            images[c] = {'path': str(dest), 'sha256': hashlib.sha256(dest.read_bytes()).hexdigest()}
        assert requests[pair['C']]['property'] == req['property']
        entries[q] = {
            'source_image_id': req['source_image_id'], 'property': req['property'],
            'question': req['question'], 'target_box_xyxy': box, 'mean_rgb': mean.tolist(),
            'gold_orig': boxes[q]['answer'], 'object_orig': boxes[q]['object_name'],
            'moved_bg_pixel_fraction': moved, 'legacy_blur_different_bg_pixel_fraction': float(changed.mean()) if changed.size else None,
            'donors': {k: {'question_id': d, 'image_id': requests[d]['source_image_id'],
                           'property': requests[d]['property'], 'gold': boxes[d]['answer'],
                           'object': boxes[d]['object_name'],
                           'visible_box_fraction': visible_fraction(requests[d], req)} for k, d in pair.items()},
            'images': images,
        }
        if (i + 1) % 50 == 0:
            print(f'Cached {i+1}/{len(donors)} image sets', flush=True)
    dump(OUT / 'design.json', {'samples': samples, 'rows': entries})


def require_cuda(visible):
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != visible or torch.cuda.device_count() != len(visible.split(',')):
        raise RuntimeError(f'Expected CUDA_VISIBLE_DEVICES={visible} and corresponding CUDA devices')
    return torch


def infer(model):
    torch = require_cuda(GPUS[model])
    os.environ['MIRAGE_MATTR_ALLOCATOR_BYTES'] = str(ALLOCATOR)
    torch.set_num_threads(4)
    limit = min(ALLOCATOR, 78_500_000_000)
    torch.cuda.set_per_process_memory_fraction(limit / torch.cuda.get_device_properties(0).total_memory, 0)
    design = h5.read_json(OUT / 'design.json')
    rows = design['rows']
    qids = design['samples'][model]
    manifest = h5.load_frozen_manifest(model)
    cfg = manifest['cfg']
    _, _, adapter, _ = h5.load_model_stack(model)
    # Keep the requested adapter environment value while enforcing the stricter GPU ceiling.
    set_fraction = torch.cuda.set_per_process_memory_fraction
    ceiling = limit / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction = lambda fraction, device=None: set_fraction(min(fraction, ceiling), device)
    try:
        engine = adapter.OneVisionAdapter.from_pretrained(
            cfg['model'], 'cuda:0', torch.bfloat16, cfg['decoder']['attention_backend'])
    finally:
        torch.cuda.set_per_process_memory_fraction = set_fraction
    if model == 'qwen3vl':
        h5.patch_qwen_conv3d_to_linear(engine.model)
        requests = {r['question_id']: r for r in h5.read_jsonl(h5.SHAM_REQ)}
        qids = sorted(qids, key=lambda q: int(np.prod(requests[q].get('image_grid_thw', [1,20,20]))))
    switch = h5.reconstruct_exact_switch_params(model, manifest)
    readouts = h5.load_mid_readouts(model, manifest)
    tok = getattr(getattr(engine, 'processor', None), 'tokenizer', None) or engine.tokenizer
    none_ids = sorted({ids[0] for s in ('None', 'none', ' None', ' none')
                       if len(ids := tok.encode(s, add_special_tokens=False)) == 1})
    assert none_ids
    for condition in FRESH:
        output = OUT / f'gens_{model}_{condition}.jsonl'
        if output.exists():
            require_rows(h5.read_jsonl(output), qids)
            print(f'{model} {condition}: existing complete generation', flush=True)
            continue
        batch = [{'question': rows[q]['question'], 'image_path': rows[q]['images'][condition]['path']} for q in qids]
        z, md, lr, margin, gen = nonblack.eval_nonblack_cond(
            engine, batch, cfg['prompts']['M'], *switch, *readouts, none_ids,
            bs=48 if model == 'qwen3vl' else 64, cap=16)
        new = [
            {'model_key': model, 'question_id': q, 'condition_name': condition,
             'condition': 'O' if condition == OBLUR else 'T',
             'question': rows[q]['question'], 'property': rows[q]['property'],
             'gold': rows[q]['gold_orig'], 'response': item['response'], 'finish_reason': item['finish_reason'],
             'z': float(z[i]), 's_MD': float(md[i]), 's_LR': float(lr[i]), 'none_logit_margin': float(margin[i])}
            for i, (q, item) in enumerate(zip(qids, gen))
        ]
        require_rows(new, qids)
        h5.write_jsonl(output, new)
        print(f'{model} {condition}: generated {len(new)}', flush=True)
    dump(OUT / f'memory_{model}.json', {
        'gpu': GPUS[model], 'allocator_bytes': limit, 'adapter_env_bytes': ALLOCATOR,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(0),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(0), 'none_token_ids': none_ids,
    })


def require_rows(rows, qids):
    ids = [r['question_id'] for r in rows]
    if len(ids) != len(qids) or set(ids) != set(qids):
        raise ValueError('The rows do not match the frozen question set exactly')


def judge():
    require_cuda('3,4')
    tmp = OUT / '.cache/tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(tmp)
    from tc_judge_helper import score_rows_with_torchcast
    # Keep the helper and official deployment runner; add the allocator guard to its CLI launch.
    deployment = score_rows_with_torchcast.__globals__['run_torchcast'].__globals__
    deployment['TORCHCAST_DECIDE'] = OUT / 'bounded_decide.py'
    samples = h5.read_json(OUT / 'design.json')['samples']
    rows = []
    for model, qids in samples.items():
        for condition in FRESH:
            group = h5.read_jsonl(OUT / f'gens_{model}_{condition}.jsonl')
            require_rows(group, qids)
            rows.extend(group)
    score_rows_with_torchcast(rows, OUT / 'judging', gpus='3,4', default_condition='T')
    for row in rows:
        row['torchcast_model'] = deployment['TORCHCAST_MODEL']
        row['torchcast_revision'] = deployment['TORCHCAST_REVISION']
    h5.write_jsonl(OUT / 'scored_new.jsonl', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'infer', 'judge'])
    parser.add_argument('--model', choices=GPUS)
    args = parser.parse_args()
    if args.stage == 'infer':
        if args.model is None:
            parser.error('infer requires --model')
        infer(args.model)
    elif args.stage == 'build':
        build()
    else:
        judge()
