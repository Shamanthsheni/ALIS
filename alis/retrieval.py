"""Fact-pattern retrieval over the indexed corpus.

Cases are embedded from their FACTS span only — never the full order —
so similarity reflects what was alleged rather than how it was decided.
Embeddings come from InLegalBERT, mean-pooled, L2-normalised; similarity
is cosine, computed exactly. At corpus scale (hundreds of cases) an exact
search costs under a millisecond, so no approximate index is used.
"""
from __future__ import annotations
from dataclasses import dataclass
import json, pathlib
import numpy as np


@dataclass
class Neighbour:
    case_id: str
    title: str
    court: str
    disposal: str
    similarity: float
    facts: list[str]
    similarity_percentile: float = 0.0   # vs corpus background; report THIS
    outcome: str = ""            # allowed / dismissed / unclear
    outcome_source: str = ""     # court_recorded / rule_derived / unlabelled
    year: int = 0
    settlement_linked: bool = False
    s3_pdf_key: str = ""


@dataclass
class BaseRate:
    """Outcome distribution over retrieved neighbours.

    Reported with its denominators, because the honest answer to "how do
    cases like mine go?" depends on how many comparable cases exist and
    where their labels came from. Delhi publishes no disposition field, so
    its labels are rule-derived; mixing the two silently would overstate
    how firmly the rate is known.
    """
    n_retrieved: int
    n_labelled: int
    allowed: int
    dismissed: int
    n_court_recorded: int
    n_rule_derived: int
    settlement_linked: int
    by_court: dict[str, dict[str, int]]

    @property
    def allow_rate(self) -> float | None:
        return self.allowed / self.n_labelled if self.n_labelled else None

    @property
    def reliable(self) -> bool:
        """At least 20 labelled comparables -- below that it is noise."""
        return self.n_labelled >= 20

    def caveats(self) -> list[str]:
        out: list[str] = []
        if not self.n_labelled:
            out.append("No retrieved case carries an outcome label; no rate can be given.")
            return out
        if not self.reliable:
            out.append(f"Only {self.n_labelled} labelled comparables -- too few for a "
                       f"stable rate (20 or more needed). Treat as indicative only.")
        if self.n_rule_derived and not self.n_court_recorded:
            out.append("Every label here is rule-derived from judgment text, not a "
                       "court-recorded disposition (98.2% precision when the rule "
                       "commits, abstaining on 10.1%).")
        elif self.n_rule_derived:
            out.append(f"{self.n_court_recorded} of {self.n_labelled} labels are "
                       f"court-recorded; the rest are rule-derived from text.")
        if self.allowed and self.settlement_linked / max(self.allowed, 1) > 0.6:
            out.append(f"{self.settlement_linked} of these mention settlement or "
                       f"compromise, so the rate reflects settlement practice more "
                       f"than a ruling on the ingredients.")
        if len(self.by_court) > 1:
            out.append("Comparables span more than one High Court; another court's "
                       "view is persuasive, not binding.")
        return out


class CaseIndex:
    """Exact cosine search over facts-span embeddings, with calibrated scores.

    Raw cosine is not reportable to a user. Measured over 600 random cases in
    this corpus, pairwise similarity is mean 0.942, sd 0.023 -- judgments in one
    narrow area of law, embedded by a legal-domain model, are all alike. A
    neighbour at 0.986 reads as "98.6% similar" but is only ~2 sd above an
    arbitrary pair. So every score is also reported as a percentile against the
    corpus's own similarity distribution, and the UI shows the percentile.
    """

    #: Random pairs sampled to calibrate the similarity distribution.
    CALIBRATION_SAMPLE = 600

    def __init__(self, corpus_path: str | pathlib.Path, embeddings_path: str | pathlib.Path):
        self.cases: list[dict] = json.load(open(corpus_path))
        self.embeddings: np.ndarray = np.load(embeddings_path)
        if len(self.cases) != len(self.embeddings):
            raise ValueError(
                f"corpus/embedding mismatch: {len(self.cases)} cases, {len(self.embeddings)} vectors"
            )
        self._by_id = {c["id"]: i for i, c in enumerate(self.cases)}
        self._bg = self._calibrate()

    def _calibrate(self) -> np.ndarray:
        """Sorted sample of background pairwise similarities, for percentiles."""
        n = len(self.embeddings)
        if n < 3:
            return np.array([0.0])
        rng = np.random.default_rng(0)
        k = min(self.CALIBRATION_SAMPLE, n)
        idx = rng.choice(n, k, replace=False)
        S = self.embeddings[idx] @ self.embeddings[idx].T
        iu = np.triu_indices(k, 1)
        return np.sort(S[iu])

    def percentile(self, similarity: float) -> float:
        """Where this similarity falls in the corpus's own distribution (0-100)."""
        return float(np.searchsorted(self._bg, similarity) / len(self._bg) * 100.0)

    # ------------------------------------------------------ text retrieval

    def attach_tfidf(self, path) -> bool:
        """Load the TF-IDF index used when no neural encoder is available.

        InLegalBERT and TF-IDF were compared on the segmentation task and
        the neural model gave no significant gain (p = 0.54-0.64), so
        falling back to TF-IDF is a measured trade-off rather than a
        degradation of last resort. It also removes a ~2 GB torch install
        from the requirements for anyone who only wants to run the tool.
        """
        try:
            import joblib
            b = joblib.load(path)
            self._tfidf_vec = b["vectorizer"]
            self._tfidf_mat = b["matrix"]
            self._tfidf_bg = b["background"]
            return True
        except Exception:
            self._tfidf_vec = None
            return False

    @property
    def has_tfidf(self) -> bool:
        return getattr(self, "_tfidf_vec", None) is not None

    def similar_to_text(self, text: str, k: int = 5) -> list[Neighbour]:
        """Retrieve by TF-IDF cosine over the same facts spans."""
        if not self.has_tfidf:
            raise RuntimeError("no TF-IDF index attached")
        from sklearn.preprocessing import normalize
        q = normalize(self._tfidf_vec.transform([text]))
        sims = np.asarray((self._tfidf_mat @ q.T).todense()).ravel()
        order = np.argsort(-sims)[:k]
        out: list[Neighbour] = []
        for i in order:
            c = self.cases[int(i)]
            s = float(sims[int(i)])
            pct = float(np.searchsorted(self._tfidf_bg, s)
                        / max(len(self._tfidf_bg), 1) * 100.0)
            out.append(Neighbour(
                c["id"], c["title"], c["court"], c.get("disposal", ""), s,
                c["sents"][: c["cut"]], similarity_percentile=round(pct, 2),
                outcome=c.get("outcome", ""),
                outcome_source=c.get("outcome_source", ""),
                year=int(c.get("year", 0)),
                settlement_linked=bool(c.get("settlement_linked", False)),
                s3_pdf_key=c.get("s3_pdf_key", "")))
        return out

    def __len__(self) -> int:
        return len(self.cases)

    def get(self, case_id: str) -> dict:
        return self.cases[self._by_id[case_id]]

    def similar_to_case(self, case_id: str, k: int = 5) -> list[Neighbour]:
        return self._search(self.embeddings[self._by_id[case_id]], k, exclude=case_id)

    def similar_to_vector(self, vector: np.ndarray, k: int = 5) -> list[Neighbour]:
        v = vector / (np.linalg.norm(vector) + 1e-9)
        return self._search(v, k)

    def _search(self, vector: np.ndarray, k: int, exclude: str | None = None) -> list[Neighbour]:
        sims = self.embeddings @ vector
        order = np.argsort(-sims)
        out: list[Neighbour] = []
        for i in order:
            c = self.cases[i]
            if c["id"] == exclude:
                continue
            out.append(Neighbour(
                c["id"], c["title"], c["court"], c.get("disposal", ""),
                float(sims[i]), c["sents"][: c["cut"]],
                similarity_percentile=round(self.percentile(float(sims[i])), 2),
                outcome=c.get("outcome", ""),
                outcome_source=c.get("outcome_source", ""),
                year=int(c.get("year", 0)),
                settlement_linked=bool(c.get("settlement_linked", False)),
                s3_pdf_key=c.get("s3_pdf_key", "")))
            if len(out) == k:
                break
        return out

    @staticmethod
    def base_rate(neighbours: list[Neighbour]) -> BaseRate:
        """Outcome distribution over neighbours, with its denominators."""
        lab = [n for n in neighbours if n.outcome in ("allowed", "dismissed")]
        by_court: dict[str, dict[str, int]] = {}
        for n in lab:
            d = by_court.setdefault(n.court, {"allowed": 0, "dismissed": 0})
            d[n.outcome] += 1
        return BaseRate(
            n_retrieved=len(neighbours), n_labelled=len(lab),
            allowed=sum(1 for n in lab if n.outcome == "allowed"),
            dismissed=sum(1 for n in lab if n.outcome == "dismissed"),
            n_court_recorded=sum(1 for n in lab if n.outcome_source == "court_recorded"),
            n_rule_derived=sum(1 for n in lab if n.outcome_source == "rule_derived"),
            settlement_linked=sum(1 for n in lab
                                  if n.settlement_linked and n.outcome == "allowed"),
            by_court=by_court)
