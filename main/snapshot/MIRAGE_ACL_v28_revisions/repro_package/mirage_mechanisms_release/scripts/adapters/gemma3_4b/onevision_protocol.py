"""Portable registry for the frozen checkpoint."""
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[3] / "configs/gemma3_4b.json"
MODEL = Path('gemma-3-4b-it')
EXPERIMENTS = {'gemma3_4b': ('gemma-3-4b-it', 'gemma3', '093f9f388b31de276ce2de164bdc2081324b9767', (34, 8, 4, 256, 2560))}


def registry():
    name, kind, revision, geometry = EXPERIMENTS['gemma3_4b']
    return 'gemma3_4b', MODEL, kind, revision, geometry


def load_path():
    return MODEL.resolve()
