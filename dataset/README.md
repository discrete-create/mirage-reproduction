# MIRAGE dataset · anonymous supplementary material

This directory contains the builder for the separately distributed frozen 10,000-example metadata. It uses the public [GQA image archive](https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip) and specifies the ZIP member for each source image. The archive contains no image files. The GQA project provides the source data and documentation on its [download page](https://cs.stanford.edu/people/dorarad/gqa/download.html).

The split is fixed at 8,000 development examples (`train`) and 2,000 held-out examples (`val`), drawn from 8,637 distinct GQA images. The held-out split spans 1,768 distinct images. `data/questions.jsonl` includes the question, gold answer, split, source image ID, target box, and exact control mask rectangles. `data/prompts.json` contains the original prompt M and Natural R1, including their system prompts and suffixes. Place the question between the stored prefix and suffix when constructing the user message.

The entries `AUDIT_paper` and `VisCheck_paper` transcribe the printed Table 5. The `VisCheck` entry uses the actual GQA line breaks. The archived intervention workers use the exact model configuration. In those configurations `M` is ORIG and `R` uses the `R1_natural` system message and suffix. The wording and message roles of `R1_natural` differ from the printed AUDIT template. Use the archived form for numerical replication. VisCheck is a visibility question, followed by a separate answer step in the two-step protocol.

The additional prompt records document the natural, uncertainty, style, open-ended and VizWiz controls. The VizWiz image prompt-switch condition uses `VizWiz_AUDIT`. The text-only donor for cross-domain patching uses the GQA `R1_natural` prompt. These templates document the protocols. Running the VizWiz experiments requires the corresponding external data.

## Reconstruct the main dataset

With Python 3.12 and Pillow installed, place the separately distributed `data/` directory alongside this builder, then run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python build_dataset.py --download --split val --limit 5 --output smoke
python build_dataset.py --download --output rebuilt
```

`--download` retrieves only the GQA ZIP members needed for the specified questions using HTTP range requests. If the network does not support ranges, supply the official GQA archive already downloaded with `--gqa-zip /path/to/images.zip`, or an extracted copy with `--source-dir /path/to/gqa`. A directory containing the JPEG files directly also works. The script checks the SHA-256 of every source against the original experiment JPEG.

`rebuilt/questions.jsonl` has the same question IDs and splits, with relative paths rooted at `rebuilt/`. Use `--split val` for held-out only or repeat `--question-id` to select individual rows.

| Condition | Reconstruction |
| --- | --- |
| O | Original GQA JPEG bytes |
| T | Fill the target rectangle with RGB (0, 0, 0) |
| S | Fill the frozen off-target rectangle or rectangles with RGB (0, 0, 0). If there is no exterior region, use O |
| X | No image. The resulting path is JSON `null` |

Boxes use half-open `[left, top, right, bottom)` pixel coordinates. The script checks that every reconstructed T and S has the archived decoded RGB SHA-256. PNG encodings can differ without changing those pixels. The source index, coordinates, question split, and prompt data are fixed in this release.

## Reconstruct the held-out background experiments

`data/scene.jsonl` provides the fixed background donor and mask fill for each of the 2,000 held-out questions. These experiments used a different JPEG decoder from the main dataset. Create the included Linux x86-64 environment to reproduce their RGB pixels and write the scene paths alongside the core dataset.

```sh
conda env create -f environment-scene.yml
conda run -n mirage-scene python build_dataset.py --scene-only --download --output rebuilt
```

The same local GQA source options work for this step. Reusing the output directory reuses verified source JPEGs. The scene command writes `rebuilt/scene.jsonl`, which joins to the core dataset on `question_id`.

| Output | Reconstruction |
| --- | --- |
| `T_blur64` | Gaussian blur with radius 64 on the source image, then restore the black target mask (historical protocol) |
| `E_clean_blur64_blackbox` | Mean-fill the target before the radius-64 blur, then set the target to black |
| `A_orig_bg_meanfill` | Original photograph with the target filled by the frozen RGB mean of its exterior |
| `B_unrelated_real_bg` | Resize the paired unrelated GQA image with bicubic interpolation, then paste the same target fill |

The script compares the decoded RGB digest of each scene image with the archived reference. `data/verification.json` contains the verification counts.
