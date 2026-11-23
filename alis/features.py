"""Lexical features shared by the segmenter's training and evaluation.

These live in the package, not in a script, so that importing them cannot
re-run a training pipeline as a side effect.

Position features were tested and removed: adding sentence index and
relative position *degraded* exact-boundary accuracy by four to five of 77
documents (29 → 25 under scikit-learn 1.7.2, 31 → 26 under 1.9.1) and mean
error from 1.8 to 2.4 sentences. The model does better reading how a
sentence is written than where it sits. scripts/ablate_position.py re-runs
the measurement; the loss is not a feature-scaling artefact.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

#: (regex, case_sensitive). Chosen to separate recital of allegations from
#: the court's own reasoning voice.
LEXICAL_PATTERNS: list[tuple[str, bool]] = [
    (r"\bI \b|\bI am\b|\bI have\b|\bI find\b", True),
    (r"this Court|In my view|of the opinion|of the view", False),
    (r"learned counsel|submits|submitted|contend|argued", False),
    (r"^\s*(?:\d+\.\s*)?Heard", False),
    (r"Having (?:considered|perused|regard|heard)|perusal of", False),
    (r"quash|allowed|dismissed|disposed|In the result", False),
    (r"prosecution case|complaint was|FIR|registered|alleg", False),
]


def lexical_features(sentences) -> np.ndarray:
    """Binary pattern-hit matrix, one row per sentence."""
    s = pd.Series(list(sentences))
    return np.c_[tuple(s.str.contains(p, case=cs).astype(int).values
                       for p, cs in LEXICAL_PATTERNS)]
