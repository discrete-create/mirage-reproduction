from pathlib import Path

S = Path("@ROOT@/MIRAGE_ACL_v29_full2000/scripts")

# (a) s2b_interventions_z_2000.py: restore patch_qwen_conv3d_to_linear + add image_cache for O and T!
p = S / "s2b_interventions_z_2000.py"
txt = p.read_text()
if "from collections import defaultdict" not in txt:
    txt = txt.replace("import argparse\n", "import argparse\nfrom collections import defaultdict\n", 1)
if "patch_qwen_conv3d_to_linear" not in txt:
    txt = txt.replace(
        "from run_h5_scene_counterfactual import reconstruct_exact_switch_params",
        "from run_h5_scene_counterfactual import patch_qwen_conv3d_to_linear, reconstruct_exact_switch_params",
        1,
    )
    target_eng = (
        '    engine = adapter_mod.OneVisionAdapter.from_pretrained(\n'
        '        cfg["model"], "cuda:0", torch.bfloat16, cfg["decoder"]["attention_backend"]\n'
        '    )\n'
    )
    assert target_eng in txt, "engine init not found"
    txt = txt.replace(
        target_eng,
        target_eng + '    if mk == "qwen3vl":\n        patch_qwen_conv3d_to_linear(engine.model)\n',
        1,
    )

old_block = '''    arrays = {"qids": np.asarray(my_qids)}
    try:
        arrays["O_ORIG"] = capture(rows_O, p_orig, "image")
        arrays["T_ORIG"] = capture(rows_T, p_orig, "image")
        arrays["X_ORIG"] = capture(rows_X, p_orig, "text")
        arrays["X_AUDIT"] = capture(rows_X, p_audit, "text")
        arrays["O_AUDIT"] = capture(rows_O, p_audit, "image")
        arrays["T_AUDIT"] = capture(rows_T, p_audit, "image")
        for vname, svec in vecs.items():
            arrays[f"O_steer_{vname}"] = capture(rows_O, p_orig, "image", steer_layer=paper_l, steer_vec=svec)
            arrays[f"T_steer_{vname}"] = capture(rows_T, p_orig, "image", steer_layer=paper_l, steer_vec=svec)
    finally:'''

new_block = '''    arrays = {"qids": np.asarray(my_qids)}
    try:
        arrays["X_ORIG"] = capture(rows_X, p_orig, "text")
        arrays["X_AUDIT"] = capture(rows_X, p_audit, "text")
        for view_tag, rows_view in (("O", rows_O), ("T", rows_T)):
            acc = defaultdict(list)
            offset = 0
            for bi, batch in enumerate(my_batches):
                part = rows_view[offset:offset + len(batch)]
                offset += len(batch)
                with engine.image_cache(max_entries=1):
                    acc[f"{view_tag}_ORIG"].append(capture_z(engine, part, p_orig, "image", shared, hpl, V, M, sd, bs=bs))
                    acc[f"{view_tag}_AUDIT"].append(capture_z(engine, part, p_audit, "image", shared, hpl, V, M, sd, bs=bs))
                    for vname, svec in vecs.items():
                        acc[f"{view_tag}_steer_{vname}"].append(
                            capture_z(engine, part, p_orig, "image", shared, hpl, V, M, sd, bs=bs, steer_layer=paper_l, steer_vec=svec)
                        )
                if bi == 0 or (bi + 1) % 4 == 0 or bi + 1 == len(my_batches):
                    print(f"[S2b IntZ {mk} s{shard_idx}/{num_shards}] {view_tag} batch {bi+1}/{len(my_batches)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            for k, parts in acc.items():
                arrays[k] = np.concatenate(parts)
    finally:'''

if old_block in txt:
    txt = txt.replace(old_block, new_block, 1)
    print("Updated s2b_interventions_z_2000.py (Conv3d + 6x image_cache + progress logs)")
elif 'engine.image_cache(max_entries=1)' in txt:
    print("s2b_interventions_z_2000.py already updated")
else:
    raise RuntimeError("old_block not found in s2b_interventions_z_2000.py")
p.write_text(txt)

# (b) Safe batch size bumps on 98GB VRAM GPUs (strictly <=80GB cap):
edits = [
    ("s2a_steering_2000.py", 'bs = 48 if mk == "qwen3vl" else 80', 'bs = 80 if mk == "qwen3vl" else 128'),
    ("s5_bg_semantic_2000.py", 'bs = 48 if mk == "qwen3vl" else 64', 'bs = 80 if mk == "qwen3vl" else 128'),
    ("s6_hx_necessity_full.py", 'batch = 24 if mk == "qwen3vl" else 36', 'batch = 48 if mk == "qwen3vl" else 96'),
    ("s7_path_blocking_2000.py", 'bs = batch_size or (40 if mk == "qwen3vl" else 64)', 'bs = batch_size or (64 if mk == "qwen3vl" else 112)'),
    ("s7_path_blocking_2000.py", 'bs = batch_size or (24 if mk == "qwen3vl" else 40)', 'bs = batch_size or (48 if mk == "qwen3vl" else 80)'),
]
for fname, old, new in edits:
    fp = S / fname
    t = fp.read_text()
    if new in t:
        print(f"Already bumped {fname}")
        continue
    assert old in t, f"missing in {fname}: {old}"
    t = t.replace(old, new)
    fp.write_text(t)
    print(f"Bumped batch size in {fname}: {old} -> {new}")
