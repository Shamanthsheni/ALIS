"""Reasoning-boundary detection.

Locates the first sentence at which a court stops reciting the case and
begins stating its own view. Everything before that point is the factual
recital; everything after is the court's reasoning and must be withheld
from any downstream analysis, or the analysis is reading the answer.

Two stages:
  1. a sentence classifier scores P(reasoning) independently per sentence
  2. a changepoint decoder picks the single split maximising the joint
     likelihood of facts-before and reasoning-after

Stage 2 matters: the task guarantees exactly one boundary per document,
and a per-sentence threshold discards that constraint. On held-out data
it is worth roughly 6 exact matches in 39 documents.
"""
from __future__ import annotations
from dataclasses import dataclass
import pathlib, joblib
import numpy as np, pandas as pd
from scipy.sparse import hstack, csr_matrix


@dataclass
class Segmentation:
    sentences: list[str]
    boundary: int                 # index of first reasoning sentence
    probabilities: list[float]

    @property
    def facts(self) -> list[str]:
        return self.sentences[:self.boundary]

    @property
    def reasoning(self) -> list[str]:
        return self.sentences[self.boundary:]

    @property
    def confidence(self) -> float:
        """Margin between the chosen split and the runner-up, squashed to 0-1."""
        return self._margin

    _margin: float = 0.0


class ReasoningSegmenter:
    def __init__(self, model_path: str | pathlib.Path):
        # Checked at load: a pickle fitted under a different scikit-learn
        # unpickles happily and then fails inside predict_proba. See
        # alis/artifacts.py.
        from .artifacts import load_bundle, probe_classifier
        bundle = load_bundle(model_path, verify_with=probe_classifier)
        self._vec = bundle["vectorizer"]
        self._clf = bundle["classifier"]
        self._patterns = bundle["patterns"]

    def _features(self, sentences: list[str]):
        s = pd.Series(sentences)
        lex = np.c_[tuple(s.str.contains(p, case=cs).astype(int).values
                          for p, cs in self._patterns)]
        return hstack([self._vec.transform(sentences), csr_matrix(lex)])

    @staticmethod
    def _changepoint(p: np.ndarray) -> tuple[int, float]:
        eps = 1e-9
        log_p, log_1p = np.log(p + eps), np.log(1 - p + eps)
        scores = np.array([log_1p[:k].sum() + log_p[k:].sum()
                           for k in range(len(p) + 1)])
        best = int(np.argmax(scores))
        ordered = np.sort(scores)[::-1]
        margin = float(1 - np.exp(-(ordered[0] - ordered[1]))) if len(ordered) > 1 else 1.0
        return best, margin

    def segment(self, sentences: list[str]) -> Segmentation:
        if len(sentences) < 2:
            return Segmentation(sentences, len(sentences), [0.0] * len(sentences), 0.0)
        probs = self._clf.predict_proba(self._features(sentences))[:, 1]
        boundary, margin = self._changepoint(probs)
        return Segmentation(sentences, boundary, probs.tolist(), margin)
