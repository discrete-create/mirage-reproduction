"""Run the shared GQA g_pipeline with the local OneVision protocol."""

from onevision_protocol import load_source

_core = load_source("_onevision_neutral_g_pipeline", "g_pipeline.py")

if __name__ == "__main__":
    _core.main()
