"""Recital detection.

Most quashing orders dispose of a case on settlement or a procedural
ground and never set out what the accused is alleged to have done. In
the annotated sample only 20% recite the allegations at all, so any
element-level analysis applied to an unscreened corpus is operating on
documents that contain no facts to analyse.

This classifier scores that property from the opening of the order.
A lexical heuristic over allegation verbs, amounts and party mentions
reaches ROC-AUC 0.683 (95% CI 0.573-0.783); the supervised model reaches
0.901 (0.844-0.951) on the same labels (n=150, 30 positive, 5-fold
out-of-fold). Both now come from scripts/evaluate.py, which is the source
of truth: this docstring read 0.858 for the model and 0.616 for the
heuristic, and neither could be regenerated. See docs/ARCHITECTURE.md §3
for what happened to 0.616.
"""
from __future__ import annotations
import pathlib, joblib


class RecitalClassifier:
    PREVIEW_CHARS = 900

    def __init__(self, model_path: str | pathlib.Path):
        from .artifacts import load_bundle, probe_classifier
        bundle = load_bundle(model_path, verify_with=probe_classifier)
        self._vec = bundle["vectorizer"]
        self._clf = bundle["classifier"]

    def score(self, text: str) -> float:
        """P(order recites the allegations). Threshold 0.45 maximises F1."""
        preview = " ".join(str(text).split())[: self.PREVIEW_CHARS]
        return float(self._clf.predict_proba(self._vec.transform([preview]))[0, 1])

    def recites(self, text: str, threshold: float = 0.45) -> bool:
        return self.score(text) >= threshold
