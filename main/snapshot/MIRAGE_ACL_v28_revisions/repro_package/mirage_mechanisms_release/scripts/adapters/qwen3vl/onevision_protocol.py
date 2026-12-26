"""Portable registry for the frozen checkpoint."""
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[3] / "configs/qwen3vl.json"
MODEL = Path('Qwen3-VL-8B-Instruct')
EXPERIMENTS = {'qwen3vl_8b': ('Qwen3-VL-8B-Instruct', 'qwen3_vl', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b', (36, 32, 8, 128, 4096))}


def registry():
    name, kind, revision, geometry = EXPERIMENTS['qwen3vl_8b']
    return 'qwen3vl_8b', MODEL, kind, revision, geometry


def load_path():
    return MODEL.resolve()
