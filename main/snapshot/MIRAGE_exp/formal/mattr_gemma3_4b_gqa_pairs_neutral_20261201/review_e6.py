"""Run the shared GQA review_e6 with the local OneVision protocol."""

from onevision_protocol import load_source

_core = load_source("_onevision_neutral_review_e6", "review_e6.py")

if __name__ == "__main__":
    _core.main()
