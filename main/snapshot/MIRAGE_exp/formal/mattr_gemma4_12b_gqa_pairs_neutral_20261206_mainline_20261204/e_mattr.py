"""Reuse the shared MAttr stages with the OneVision protocol."""

from onevision_protocol import load_source

_core = load_source("_onevision_neutral_e_mattr", "e_mattr.py")
_core.__file__ = __file__
E2_VARIANTS, E3_VARIANTS, SIDES = _core.E2_VARIANTS, _core.E3_VARIANTS, _core.SIDES
capture_donors, disjoint_pick, fit, overlap = _core.capture_donors, _core.disjoint_pick, _core.fit, _core.overlap
read_pools, select_pairs, stem, top = _core.read_pools, _core.select_pairs, _core.stem, _core.top

from full_cohort import select_mirage_pairs
valid_mirage_pair = _core.eligible
select_pairs = select_mirage_pairs
