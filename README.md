# MIRAGE anonymous reproduction source

This is the source-only release for the revised manuscript. The archive contains
experiment code, dependency specifications, public checkpoint references, and
instructions. Datasets, images, checkpoints, frozen experiment tensors, scored
responses and run outputs are external inputs.

Start with [the current protocol](CURRENT_PROTOCOL.md). See also [expanded experiments](EXPANDED_EXPERIMENTS.md). The [main](main/README.md)
and [appendix](appendix/README.md) guides document the older replay bundles and
the remaining experiments. The current protocol takes precedence for split
sizes and for the revised analyses below.

## Install in an experiment workspace

Use a local workspace with the separately distributed reproduction inputs, then
install this source overlay. Installation updates the enumerated source files
and leaves the experiment inputs and existing results in place.

    python materialize.py /path/to/workspace

See the [dataset builder](dataset/README.md) for reconstructing images and prompts
from the separately distributed frozen metadata. Use the main launcher
to fetch the public checkpoints listed in main/checkpoints.json from Hugging Face.
Configure any access required by the upstream model repositories in your own environment.

    python main/reviewer.py --work /path/to/workspace fetch qwen3vl gemma3_4b qwen35_9b gemma4_12b judge

The full archive replay and upstream feature extraction require the files listed
in the guides. Installing the source overlay alone does not create those inputs.

The [figure reproduction guide](figures/README.md) covers the requested plots
and the qualitative case-study panel.
