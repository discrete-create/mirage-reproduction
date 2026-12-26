"""Stage byte-identical Qwen3.5-9B Safetensors shards for local GPU smoke tests."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from time import monotonic

from onevision_protocol import MODEL, REVISION, atomic, checkpoint, digest


def stage(destination):
    info = checkpoint()
    if destination.name != MODEL.name:
        raise ValueError("The staged model directory must keep the native checkpoint name")
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in info["weight_shards"].items():
        start = monotonic()
        copy = destination / name
        if copy.is_file() and copy.stat().st_size == expected["size"]:
            if digest(copy) == expected["hf_lfs_sha256"]:
                continue
        partial = copy.with_suffix(".partial")
        h = sha256()
        with (MODEL / name).open("rb") as source, partial.open("wb") as target:
            while block := source.read(16 << 20):
                target.write(block)
                h.update(block)
        if h.hexdigest() != expected["hf_lfs_sha256"] or partial.stat().st_size != expected["size"]:
            raise ValueError(f"Checkpoint data SHA-256 differs for {name}")
        partial.replace(copy)
        print(name, expected["size"], monotonic() - start, flush=True)
    for name in info["metadata_sha256"]:
        expected = info["metadata_sha256"][name]
        if digest(MODEL / name) != expected:
            raise ValueError(f"Source metadata SHA-256 differs for {name}")
        copyfile(MODEL / name, destination / name)
        if digest(destination / name) != expected:
            raise ValueError(f"Staged metadata SHA-256 differs for {name}")
    atomic(destination / "STAGING_RECEIPT.json", {"source": str(MODEL), "revision": REVISION, **info})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    stage(parser.parse_args().destination)
