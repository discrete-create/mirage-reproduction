"""Permit using the existing immutable Qwen checkpoint storage replica after checksum receipt validation."""
import json
from pathlib import Path


def bind_qwen_checkpoint(adapter, cfg):
    source=Path(cfg['model']); replica=source.parent/'.verified_replica'/source.name
    receipt_path=replica/'STAGING_RECEIPT.json'
    if not receipt_path.is_file():return None
    receipt=json.loads(receipt_path.read_text())
    assert receipt['complete'] and receipt['source']==str(source) and receipt['model_revision']==cfg['revision']
    expected={name: item['hf_lfs_sha256'] for name,item in cfg['checkpoint']['weight_shards'].items()};expected.update(cfg['checkpoint']['metadata_sha256'])
    assert set(expected)==set(receipt['files'])
    for name,checksum in expected.items():
        p=replica/name; item=receipt['files'][name]
        assert p.is_file() and not p.is_symlink() and not p.stat().st_mode & 0o222 and p.stat().st_size==item['size'] and item['sha256']==checksum
        if name in cfg['checkpoint']['weight_shards']:assert item['size']==cfg['checkpoint']['weight_shards'][name]['size']
    original=adapter.checkpoint_load_path
    def select(path, revision):
        if str(path)==str(source):
            assert revision==cfg['revision'];return replica
        return original(path,revision)
    adapter.checkpoint_load_path=select
    return {'source':str(source),'validated_replica':str(replica),'model_revision':cfg['revision'],'files':expected,'receipt':str(receipt_path),'provenance':'same frozen checkpoint files, original immutable checksum receipt verified against current model configuration'}
