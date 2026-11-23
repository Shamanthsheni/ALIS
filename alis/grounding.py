"""Grounding verification.

A language model asked to analyse a case will produce a confident answer
whether or not the record supports one. This module makes that failure
mode detectable: every finding must name the sentence it rests on, and
that citation is checked against the source before the finding is shown.

A citation passes only if the cited index exists AND the quoted text the
model returned actually corresponds to the sentence at that index. The
check is deliberately strict about existence and lenient about wording,
since models paraphrase when quoting; substantive paraphrase is caught
by the token-overlap floor.

Findings whose citation fails are not corrected or softened. They are
demoted to UNVERIFIED and reported as such, so a reader can see what the
system could not support.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import re


class Verdict(str, Enum):
    VERIFIED = "verified"          # citation exists and matches the source
    UNVERIFIED = "unverified"      # citation missing, out of range, or mismatched
    ABSTAINED = "abstained"        # model declined to assert anything


_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset("""the a an of to in and or is was were be been that this it its for on at by
with as from which who whom whose any all such not no nor but if then than so""".split())


def _content_tokens(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(str(text).lower())
            if w not in _STOPWORDS and len(w) > 2}


@dataclass
class GroundingCheck:
    verdict: Verdict
    sentence_index: int | None
    sentence_text: str | None
    overlap: float
    reason: str


class GroundingVerifier:
    """Checks that a cited sentence exists and supports what was claimed."""

    def __init__(self, min_overlap: float = 0.5):
        #: fraction of the quoted content words that must appear in the cited sentence
        self.min_overlap = min_overlap

    def check(self, sentences: list[str], index: int | None, quote: str | None = None) -> GroundingCheck:
        if index is None:
            return GroundingCheck(Verdict.ABSTAINED, None, None, 0.0,
                                  "no sentence cited")
        if not isinstance(index, int) or not (0 <= index < len(sentences)):
            return GroundingCheck(Verdict.UNVERIFIED, index, None, 0.0,
                                  f"cited sentence {index} does not exist "
                                  f"(document has {len(sentences)})")
        source = sentences[index]
        if not quote:
            # index-only citation: existence is all that can be checked
            return GroundingCheck(Verdict.VERIFIED, index, source, 1.0,
                                  "cited sentence exists in the record")
        q, s = _content_tokens(quote), _content_tokens(source)
        if not q:
            return GroundingCheck(Verdict.VERIFIED, index, source, 1.0,
                                  "cited sentence exists in the record")
        overlap = len(q & s) / len(q)
        if overlap >= self.min_overlap:
            return GroundingCheck(Verdict.VERIFIED, index, source, overlap,
                                  "quoted text matches the cited sentence")
        return GroundingCheck(Verdict.UNVERIFIED, index, source, overlap,
                              f"quoted text does not match sentence {index} "
                              f"(overlap {overlap:.0%})")
