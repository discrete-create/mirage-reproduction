"""Run a single stage from a versioned downstream model workspace."""

from argparse import ArgumentParser

from full_workers import physical_devices
from onevision_protocol import CONFIG, EXPERIMENT_CONFIG, NATIVE_CONFIG, read


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight"))
    parser.add_argument("--gpus")
    args = parser.parse_args()
    assert CONFIG == NATIVE_CONFIG and EXPERIMENT_CONFIG != NATIVE_CONFIG
    if args.action == "prepare":
        from full_cohort import prepare
        import json
        print(json.dumps(prepare(), ensure_ascii=False))
    else:
        from e_jobs import request_rows
        from full_workers import preflight
        from onevision_protocol import results
        cfg = read(CONFIG)
        preflight(cfg, request_rows(cfg), results("Preflight"), tuple(map(str, physical_devices(args.gpus))))
