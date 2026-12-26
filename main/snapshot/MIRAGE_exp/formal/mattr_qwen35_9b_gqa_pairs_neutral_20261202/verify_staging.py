"""Record the already content-verified Qwen3.5 cache and check its complete tensor index."""

import struct

from safetensors import safe_open

from onevision_protocol import MODEL, REVISION, STAGED_MODEL, atomic, checkpoint, read, results


def verify():
    staged = read(STAGED_MODEL / "STAGING_RECEIPT.json")
    expected = checkpoint()
    if staged != {"source": str(MODEL), "revision": REVISION, **expected}:
        raise ValueError("The shared Qwen3.5 cache does not match the pinned upstream receipt")
    index = read(STAGED_MODEL / "model.safetensors.index.json")
    tensor_shards = {}
    total_payload = 0
    for shard, info in expected["weight_shards"].items():
        path = STAGED_MODEL / shard
        with path.open("rb") as handle:
            header_size, = struct.unpack("<Q", handle.read(8))
        total_payload += info["size"] - 8 - header_size
        with safe_open(path, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key in tensor_shards:
                    raise ValueError(f"Duplicate Qwen3.5 tensor {key}")
                tensor_shards[key] = shard
    if tensor_shards != index["weight_map"] or total_payload != index["metadata"]["total_size"]:
        raise ValueError("The Qwen3.5 shard headers do not fully cover the frozen checkpoint index")
    return atomic(results("Adapter") / "CHECKPOINT.json", {
        **staged, "tensor_count": len(tensor_shards), "tensor_payload_bytes": total_payload,
        "staged_model": str(STAGED_MODEL),
    })


if __name__ == "__main__":
    print(verify(), flush=True)
