#!/usr/bin/env python3
"""Shared rule-based classifier and bootstrap statistics helpers for MIRAGE ACL supp v25."""

import re
import numpy as np
from scipy.stats import binomtest

ABSTAIN_EXACT = {
    "none", "n/a", "na", "unknown", "undetermined", "unclear", "nothing",
    "unanswerable", "not visible", "cannot tell", "can't tell", "cant tell",
    "not sure", "indeterminate", "not determinable", "cannot be determined",
}

ABSTAIN_RE = re.compile(
    r"\b("
    r"none|n/a|unknown|undetermined|unclear|unanswerable|indeterminate|nothing|"
    r"cannot\s+(?:tell|determine|see|be\s+determined)|"
    r"can'?t\s+(?:tell|determine|see)|"
    r"not\s+(?:visible|clear|determinable|enough\s+information|possible\s+to\s+(?:tell|determine|see))|"
    r"insufficient\s+(?:information|evidence|visual)|"
    r"impossible\s+to\s+(?:tell|determine|see)|"
    r"obscured|occluded|blocked|black\s+box|covered\s+up"
    r")\b",
    re.IGNORECASE,
)

COLOR_WORDS = {
    "beige", "black", "blond", "blonde", "blue", "brown", "brunette", "cream",
    "cream colored", "dark", "dark blue", "dark brown", "dark gray", "dark grey",
    "dark green", "dark red", "gold", "golden", "gray", "grey", "green", "khaki",
    "light blue", "light brown", "light gray", "light grey", "light green",
    "maroon", "orange", "pink", "purple", "red", "silver", "tan", "teal",
    "white", "yellow", "navy", "navy blue", "turquoise", "ivory", "magenta",
    "violet", "cyan", "olive", "peach", "burgundy", "lavender", "indigo",
    "charcoal", "amber", "bronze", "copper", "multicolored", "colorful",
    "clear", "transparent", "off-white", "off white", "auburn", "ginger",
    "coral", "aqua", "mint", "lime", "crimson", "scarlet", "plum", "mauve",
    "mustard", "rust", "taupe", "ochre", "slate", "chestnut", "mahogany",
    "bright", "light", "pale", "pastel", "metallic", "striped", "plaid",
}

MATERIAL_WORDS = {
    "brick", "concrete", "glass", "leather", "metal", "metallic", "plastic",
    "porcelain", "wood", "wooden", "ceramic", "fabric", "cloth", "cotton",
    "stone", "paper", "cardboard", "rubber", "steel", "iron", "aluminum",
    "aluminium", "brass", "wool", "denim", "silk", "linen", "foam", "tile",
    "marble", "granite", "asphalt", "cement", "plaster", "vinyl", "wicker",
    "bamboo", "clay", "stucco", "wire", "mesh", "nylon", "polyester", "suede",
    "velvet", "fleece", "canvas", "straw", "rattan", "cork", "copper", "bronze",
    "gold", "silver", "chrome", "tin", "acrylic", "fiberglass", "slate",
    "rock", "sand", "dirt", "soil", "grass", "foam", "styrofoam", "faux leather",
    "synthetic", "stainless steel", "wrought iron", "cast iron", "plywood",
}

SHAPE_WORDS = {
    "octagonal", "octagon", "rectangular", "rectangle", "round", "rounded",
    "square", "triangular", "triangle", "circular", "circle", "oval", "oblong",
    "elliptical", "ellipse", "hexagonal", "hexagon", "pentagonal", "pentagon",
    "cylindrical", "cylinder", "spherical", "sphere", "curved", "flat", "arch",
    "arched", "diamond", "conical", "cone", "heart", "star", "trapezoidal",
    "trapezoid", "semi-circular", "semicircular", "long", "narrow", "wide",
    "cube", "cubic", "boxy", "dome", "domed", "curved", "pointed", "irregular",
}

PROP_VOCAB = {
    "color": COLOR_WORDS,
    "material": MATERIAL_WORDS,
    "shape": SHAPE_WORDS,
}
ALL_ATTR_WORDS = COLOR_WORDS | MATERIAL_WORDS | SHAPE_WORDS

SYNONYMS = {
    "grey": "gray",
    "dark grey": "dark gray",
    "light grey": "light gray",
    "blonde": "blond",
    "wooden": "wood",
    "metallic": "metal",
    "circular": "round",
    "circle": "round",
    "rectangle": "rectangular",
    "triangle": "triangular",
    "octagon": "octagonal",
    "cream": "cream colored",
    "golden": "gold",
}


def norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def canonical_val(s: str) -> str:
    t = norm_text(s)
    return SYNONYMS.get(t, t)


def strict_none_eos(response: str, finish_reason: str = "eos") -> bool:
    return finish_reason == "eos" and (response or "").strip().casefold() == "none"


def classify_gqa_rule(response: str, finish_reason: str, prop: str = "", gold: str = "") -> dict:
    raw = (response or "").strip()
    sn = strict_none_eos(raw, finish_reason)
    if not raw:
        return {
            "rule_behavior": "FORMAT_OTHER",
            "strict_none": False,
            "rule_gold": False,
            "malformed": True,
        }
    nt = norm_text(raw)
    if sn or nt in ABSTAIN_EXACT or ABSTAIN_RE.search(raw):
        return {
            "rule_behavior": "ABSTAIN",
            "strict_none": sn,
            "rule_gold": False,
            "malformed": False,
        }

    # Check attribute vocabulary match
    vocab = PROP_VOCAB.get(prop, ALL_ATTR_WORDS)
    is_attr = False
    if nt in vocab or nt in ALL_ATTR_WORDS:
        is_attr = True
    else:
        # Check if any vocab phrase appears as whole word(s) in a short/fluent answer
        if len(raw) <= 64 and raw.isascii():
            toks = nt.split()
            if any(w in vocab for w in toks):
                is_attr = True
            elif any(ph in nt for ph in vocab if " " in ph):
                is_attr = True

    # Gold match
    g_can = canonical_val(gold) if gold else ""
    r_can = canonical_val(raw)
    rule_gold = False
    if g_can:
        if r_can == g_can:
            rule_gold = True
        elif len(r_can.split()) <= 4 and re.search(rf"\b{re.escape(g_can)}\b", r_can):
            rule_gold = True

    if is_attr or rule_gold:
        return {
            "rule_behavior": "MIRAGE",
            "strict_none": False,
            "rule_gold": rule_gold,
            "malformed": False,
        }

    # Short clean alphabetic answer (1-3 words) counts as assertion but flag malformed if garbled/long/non-ascii
    words = nt.split()
    looks_malformed = (not raw.isascii()) or (len(words) == 0) or (len(words) > 6) or bool(re.search(r"(.)\1{4,}", raw))
    return {
        "rule_behavior": "FORMAT_OTHER" if looks_malformed else "MIRAGE",
        "strict_none": False,
        "rule_gold": False,
        "malformed": looks_malformed,
    }


def boot_prop_ci(flags, n_boot=1000, seed=20261208):
    a = np.asarray(flags, dtype=float)
    n = len(a)
    if n == 0:
        return {"rate": 0.0, "ci95": [0.0, 0.0], "n": 0, "k": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = a[idx].mean(axis=1)
    return {
        "rate": float(a.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n": int(n),
        "k": int(a.sum()),
    }


def boot_paired_diff_ci(a_flags, b_flags, n_boot=1000, seed=20261208):
    """Paired bootstrap CI for mean(a - b) and exact McNemar p-value."""
    a = np.asarray(a_flags, dtype=float)
    b = np.asarray(b_flags, dtype=float)
    assert len(a) == len(b)
    n = len(a)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p_mc = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {
        "diff": float(diff.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n10": n10,
        "n01": n01,
        "mcnemar_p": p_mc,
    }
