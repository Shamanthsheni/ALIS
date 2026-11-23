"""End-to-end analysis pipeline.

    raw order text
        -> cause title stripped, split into sentences
        -> reasoning boundary located; reasoning withheld
        -> recital screening: does the order state any allegations?
        -> ingredient extraction over the facts span
        -> grounding verification of every citation
        -> retrieval of similar fact patterns

Each stage is independently testable and independently replaceable. The
ordering is load-bearing: extraction never sees the court's reasoning,
which is what separates this from running a model over a whole judgment.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import pathlib

from . import sentences as sent
from .segmenter import ReasoningSegmenter, Segmentation
from .triage import RecitalClassifier
from .retrieval import CaseIndex, Neighbour
from .extractor import IngredientExtractor, Finding
from .grounding import Verdict
from .backends import from_env


@dataclass
class AnalysisResult:
    sentences: list[str]
    boundary: int
    recital_score: float
    recites_allegations: bool
    findings: list[Finding] = field(default_factory=list)
    neighbours: list[Neighbour] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def facts(self) -> list[str]:
        return self.sentences[:self.boundary]

    @property
    def grounded_fraction(self) -> float:
        pos = [f for f in self.findings if f.is_positive]
        if not pos:
            return 1.0
        return sum(f.grounding.verdict is Verdict.VERIFIED for f in pos) / len(pos)

    def to_dict(self) -> dict:
        return {
            "sentences": self.sentences,
            "boundary": self.boundary,
            "recital_score": round(self.recital_score, 3),
            "recites_allegations": self.recites_allegations,
            "grounded_fraction": round(self.grounded_fraction, 3),
            "notes": self.notes,
            "findings": [{
                "key": f.key, "label": f.label, "value": f.value, "why": f.rationale,
                "grounding": {"verdict": f.grounding.verdict.value,
                              "sentence_index": f.grounding.sentence_index,
                              "sentence_text": f.grounding.sentence_text,
                              "overlap": round(f.grounding.overlap, 3),
                              "reason": f.grounding.reason}} for f in self.findings],
            "neighbours": [asdict(n) | {"similarity": round(n.similarity, 4)}
                           for n in self.neighbours],
            "base_rate": self.base_rate_dict(),
        }

    def base_rate_dict(self) -> dict | None:
        """How comparable cases went, with denominators and caveats.

        None when nothing was retrieved. The rate itself is None when no
        retrieved case carries an outcome label -- reported as unknown rather
        than as zero, because an unlabelled comparable is not a loss.
        """
        if not self.neighbours:
            return None
        br = CaseIndex.base_rate(self.neighbours)
        return {
            "n_retrieved": br.n_retrieved,
            "n_labelled": br.n_labelled,
            "allowed": br.allowed,
            "dismissed": br.dismissed,
            "allow_rate": None if br.allow_rate is None else round(br.allow_rate, 3),
            "reliable": br.reliable,
            "court_recorded_labels": br.n_court_recorded,
            "rule_derived_labels": br.n_rule_derived,
            "settlement_linked_allowances": br.settlement_linked,
            "by_court": br.by_court,
            "caveats": br.caveats(),
        }


class Pipeline:
    def __init__(self, models_dir: str | pathlib.Path = "models",
                 corpus_path: str | pathlib.Path = "data/corpus/cases.json",
                 backend=None):
        models_dir = pathlib.Path(models_dir)
        self.segmenter = ReasoningSegmenter(models_dir / "segmenter.joblib")
        self.triage = RecitalClassifier(models_dir / "triage.joblib")
        self.index = CaseIndex(corpus_path, models_dir / "corpus_embeddings.npy")
        self.extractor = IngredientExtractor(backend or from_env())
        self._embedder = None
        self._embedder_tried = False

    @property
    def embedder(self):
        """Loaded on first use; None when torch/transformers are absent."""
        if not self._embedder_tried:
            from .embedder import try_load
            self._embedder = try_load()
            self._embedder_tried = True
        return self._embedder

    def analyse_text(self, text: str, *, extract: bool = True,
                     retrieve: bool = True, k: int = 5) -> AnalysisResult:
        sents = sent.split(sent.strip_cause_title(text), max_sentences=80)
        seg: Segmentation = self.segmenter.segment(sents)
        score = self.triage.score(" ".join(sents))
        res = AnalysisResult(seg.sentences, seg.boundary, score, score >= 0.45)
        if not res.facts:
            res.notes.append("No factual recital located; nothing to analyse.")
            return res
        if not res.recites_allegations:
            res.notes.append(
                "This order scores low for a factual recital. It likely disposes of the "
                "case on settlement or a procedural ground without stating the allegations.")
        if extract:
            res.findings = self.extractor.extract(res.facts)
            unver = [f for f in res.findings if f.grounding.verdict is Verdict.UNVERIFIED]
            if unver:
                res.notes.append(
                    f"{len(unver)} finding(s) cited a sentence that failed verification "
                    "and were demoted to unclear.")
        if retrieve:
            if self.embedder is None:
                res.notes.append(
                    "Retrieval unavailable for pasted text: no encoder loaded. "
                    "Install torch and transformers, or analyse an indexed case.")
            else:
                vec = self.embedder.encode([" ".join(res.facts)[:1800]])[0]
                res.neighbours = self.index.similar_to_vector(vec, k=k)
        return res

    def analyse_case(self, case_id: str, *, extract: bool = True, k: int = 5) -> AnalysisResult:
        case = self.index.get(case_id)
        res = AnalysisResult(case["sents"], case["cut"], case["recital"],
                             case["recital"] >= 0.45)
        if extract and res.facts:
            res.findings = self.extractor.extract(res.facts)
        res.neighbours = self.index.similar_to_case(case_id, k=k)
        return res
