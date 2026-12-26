from pathlib import Path
"""Run the shared GQA e_pipeline with the local OneVision protocol."""

from onevision_protocol import load_source

_core = load_source("_onevision_neutral_e_pipeline", "e_pipeline_impl.py", Path(__file__).resolve().parent)

if __name__ == "__main__":
    from full_workers import bind_pipeline
    bind_pipeline(_core)
