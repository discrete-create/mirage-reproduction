"""Run the shared GQA e_pipeline with the local OneVision protocol."""

from onevision_protocol import load_source

_core = load_source("_onevision_neutral_e_pipeline", "e_pipeline.py")

if __name__ == "__main__":
    _core.main()
