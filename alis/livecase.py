"""Analysis of a live case: a lawyer's own file, not a decided judgment.

This is the stage ALIS exists for. A lawyer holds an FIR, a complaint, a
chargesheet. They want to know where the case is weak, how comparable cases
went, what is missing from the record, and what each side will argue.

Three rules shape everything here.

**Nothing is asserted without a citation.** Every marker points at the
sentence in the lawyer's own file that triggered it, by document and page.
Every argument cites either such a sentence or a real retrieved case. A
proposition that cannot be tied to one of those is not shown.

**Arguments are derived from measured associations by default, not written
by a language model.** The marker statistics in
``data/corpus/marker_stats.json`` were measured over the corpus; an
argument built from them carries its own evidence and cannot hallucinate.
A language model may add further arguments, but each must pass the same
grounding verification, and the system runs fully without one -- which is
also what makes it demonstrable offline.

**Rates are reported in the right stratum.** 76% of the corpus mentions
settlement and those petitions succeed 88.1% of the time; the contested
remainder succeeds 47.8% of the time. Quoting the pooled 78.5% to a lawyer
with a contested case would be misleading, so the stratum is detected and
named.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from enum import Enum

from .grounding import GroundingVerifier, Verdict
from .ingest import Anchor, CaseFile, DocKind
from .markers import MARKERS, Marker, Side
from .retrieval import BaseRate, CaseIndex, Neighbour

STATS_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus" / "marker_stats.json"

#: Minimum labelled comparables before a base rate is called reliable.
MIN_COMPARABLES = 20


class Stratum(str, Enum):
    SETTLEMENT = "settlement"
    MERITS = "merits"


@dataclass
class MarkerFinding:
    """A marker detected in the lawyer's own file, with its measured effect."""
    key: str
    label: str
    side: Side
    note: str
    quote: str
    anchor: Anchor
    # measured in the relevant stratum; None when not measurable there
    delta: float | None = None
    n_present: int | None = None
    allow_rate_present: float | None = None
    ci: tuple[float, float] | None = None
    p_value: float | None = None
    circular: bool = False
    scoreable: bool = False

    def cite(self) -> str:
        return self.anchor.cite()

    def to_dict(self) -> dict:
        return {
            "key": self.key, "label": self.label, "side": self.side.value,
            "note": self.note, "quote": self.quote, "citation": self.cite(),
            "anchor": {"doc_id": self.anchor.doc_id, "page": self.anchor.page,
                       "doc_kind": self.anchor.doc_kind.value,
                       "extraction": self.anchor.extraction.value},
            "delta": self.delta, "n_present": self.n_present,
            "allow_rate_present": self.allow_rate_present,
            "ci": list(self.ci) if self.ci else None,
            "p_value": self.p_value, "circular": self.circular,
            "scoreable": self.scoreable,
        }


@dataclass
class Argument:
    """A point one side can make, with the thing it rests on."""
    side: Side
    proposition: str
    basis: str                      # "record" | "corpus" | "model"
    citation: str
    quote: str = ""
    strength: float = 0.0           # for ranking only, not a probability
    verified: bool = True
    detail: str = ""

    def to_dict(self) -> dict:
        return {"side": self.side.value, "proposition": self.proposition,
                "basis": self.basis, "citation": self.citation,
                "quote": self.quote, "strength": round(self.strength, 3),
                "verified": self.verified, "detail": self.detail}


@dataclass
class RecordGap:
    """Something comparable cases commonly contain that this file does not."""
    key: str
    label: str
    why: str
    seen_in_pct: float
    n_comparables: int

    def to_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "why": self.why,
                "seen_in_pct": round(self.seen_in_pct, 3),
                "n_comparables": self.n_comparables}


@dataclass
class LiveCaseAnalysis:
    stratum: Stratum
    markers: list[MarkerFinding] = field(default_factory=list)
    neighbours: list[Neighbour] = field(default_factory=list)
    base_rate: BaseRate | None = None
    arguments: list[Argument] = field(default_factory=list)
    gaps: list[RecordGap] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    file_summary: dict = field(default_factory=dict)

    def for_side(self, side: Side, k: int = 5) -> list[Argument]:
        return [a for a in self.arguments if a.side is side][:k]

    def to_dict(self) -> dict:
        return {
            "stratum": self.stratum.value,
            "file": self.file_summary,
            "markers": [m.to_dict() for m in self.markers],
            "base_rate": None if not self.base_rate else {
                "n_retrieved": self.base_rate.n_retrieved,
                "n_labelled": self.base_rate.n_labelled,
                "allowed": self.base_rate.allowed,
                "dismissed": self.base_rate.dismissed,
                "allow_rate": None if self.base_rate.allow_rate is None
                else round(self.base_rate.allow_rate, 3),
                "reliable": self.base_rate.reliable,
                "by_court": self.base_rate.by_court,
                "caveats": self.base_rate.caveats(),
            },
            "prosecution_arguments": [a.to_dict()
                                      for a in self.for_side(Side.PROSECUTION)],
            "defence_arguments": [a.to_dict() for a in self.for_side(Side.ACCUSED)],
            "record_gaps": [g.to_dict() for g in self.gaps],
            "comparables": [{
                "case_id": n.case_id, "title": n.title, "court": n.court,
                "year": n.year, "outcome": n.outcome,
                "outcome_source": n.outcome_source,
                "similarity_percentile": n.similarity_percentile,
                "source_pdf": n.s3_pdf_key,
            } for n in self.neighbours],
            "notes": self.notes,
        }


def _load_stats() -> dict:
    if not STATS_PATH.exists():
        return {}
    return json.load(open(STATS_PATH))


class LiveCaseAnalyser:
    """Analyse an ingested case file against the measured corpus."""

    def __init__(self, index: CaseIndex, embedder=None,
                 verifier: GroundingVerifier | None = None,
                 stats: dict | None = None):
        self.index = index
        self.embedder = embedder
        self.verifier = verifier or GroundingVerifier()
        self.stats = stats if stats is not None else _load_stats()

    # ------------------------------------------------------------- markers

    def _detect_markers(self, case: CaseFile) -> list[MarkerFinding]:
        """Find markers in the record, each anchored to the sentence found."""
        out: list[MarkerFinding] = []
        for key, m in MARKERS.items():
            best: tuple[str, Anchor] | None = None
            for s in case.sentences:
                hits = m.hits(s.text)
                if hits:
                    best = (s.text, s.anchor)
                    break
            if best is None:
                continue
            out.append(MarkerFinding(key=key, label=m.label, side=m.side,
                                     note=m.note, quote=best[0], anchor=best[1]))
        return out

    def _stratum(self, markers: list[MarkerFinding]) -> Stratum:
        keys = {m.key for m in markers}
        if keys & {"settlement", "no_objection", "amount_repaid"}:
            return Stratum.SETTLEMENT
        return Stratum.MERITS

    def _attach_statistics(self, markers: list[MarkerFinding],
                           stratum: Stratum) -> None:
        """Attach the measured effect from the stratum the case belongs to."""
        bucket = ("merits_stratum" if stratum is Stratum.MERITS else "all_cases")
        rows = {r["key"]: r for r in self.stats.get(bucket, [])}
        scoreable = set(self.stats.get("scoreable_in_merits", []))
        for m in markers:
            r = rows.get(m.key)
            if not r:
                continue
            m.delta = r["delta"]
            m.n_present = r["n_present"]
            m.allow_rate_present = r["allow_rate_present"]
            m.ci = (r["ci_low"], r["ci_high"])
            m.p_value = r["p_value"]
            m.circular = r["circular"]
            m.scoreable = (m.key in scoreable and stratum is Stratum.MERITS)

    # ----------------------------------------------------------- retrieval

    def _allegation_text(self, case: CaseFile) -> str:
        """Prefer the FIR or complaint narrative: the allegations as pleaded."""
        for kind in (DocKind.FIR, DocKind.COMPLAINT, DocKind.CHARGESHEET):
            docs = case.by_kind(kind)
            if docs:
                return " ".join(s.text for s in docs[0].sentences)
        return " ".join(case.texts())

    def _retrieve(self, case: CaseFile, k: int) -> tuple[list[Neighbour], list[str]]:
        text = self._allegation_text(case)[:1800]
        if not text.strip():
            return [], ["No allegation text found to retrieve against."]
        if self.embedder is not None:
            return self.index.similar_to_vector(self.embedder.encode([text])[0],
                                                k=k), []
        if self.index.has_tfidf:
            return self.index.similar_to_text(text, k=k), [
                "Comparable cases were retrieved with the TF-IDF index, because "
                "InLegalBERT is not installed. Measured over 120 queries, the "
                "two retrievers share only 41% of their top-40 neighbours, but "
                "reach a base rate within 2.5 points of each other for half of "
                "queries and within 13.8 points for nine in ten. For one query "
                "in ten they differ by more than 15 points. Install the "
                "'encoder' extra for the neural index if that matters here."]
        return [], ["Retrieval unavailable: neither InLegalBERT nor the TF-IDF "
                    "index is loaded, so no comparable cases and no base rate "
                    "are reported."]

    # ----------------------------------------------------------- arguments

    def _marker_arguments(self, markers: list[MarkerFinding],
                          stratum: Stratum) -> list[Argument]:
        """Deterministic arguments: each rests on a marker and its statistics.

        A circular marker still yields an argument -- a settlement really is
        the strongest point available to an accused -- but its measured rate
        is not offered as predictive, and the detail says so.
        """
        args: list[Argument] = []
        for m in markers:
            side = m.side
            contradiction = ""
            if m.delta is None:
                detail = ("Present in the record. Its association with outcome "
                          "has not been measured in this stratum, so this point "
                          "rests on doctrine rather than on corpus evidence.")
                strength = 0.05
            else:
                # The measured direction governs which side a point helps.
                # Where it opposes the doctrinal prior, the point is moved to
                # the side the data supports and the conflict is stated, rather
                # than printing a proposition that contradicts its own figures.
                measured_side = (Side.ACCUSED if m.delta > 0 else Side.PROSECUTION)
                trustworthy = (not m.circular
                               and m.p_value is not None and m.p_value < 0.05)
                if trustworthy and measured_side is not m.side:
                    side = measured_side
                    contradiction = (
                        f" Note: on doctrine this feature is usually argued by the "
                        f"{m.side.value}, but in this corpus it runs the other way. "
                        f"Treat the direction as an observed association in these "
                        f"{m.n_present} cases, not as a rule of law.")
                rate = m.allow_rate_present
                where = ("contested cases decided on merits"
                         if stratum is Stratum.MERITS else "cases of this kind")
                detail = (f"In {m.n_present} comparable {where}, "
                          f"{rate:.0%} were quashed "
                          f"(95% CI {m.ci[0]:.0%}-{m.ci[1]:.0%}), against "
                          f"{rate - m.delta:.0%} where this feature is absent.")
                if m.circular:
                    detail += (" This association partly reflects how such orders "
                               "are written and is not offered as predictive.")
                elif m.p_value is not None and m.p_value >= 0.05:
                    detail += (" Not statistically significant in this stratum, so "
                               "the direction is not established.")
                strength = abs(m.delta) if trustworthy else abs(m.delta) * 0.25
            # When the side flipped, the doctrinal note is written from the
            # other side's point of view and would read oddly here, so the
            # neutral label leads and the note moves into the detail.
            if contradiction:
                proposition = (f"{m.label} — present in this record, and in this "
                               f"corpus associated with quashing.") \
                    if side is Side.ACCUSED else \
                    (f"{m.label} — present in this record, and in this corpus "
                     f"associated with the case continuing.")
                if m.note:
                    detail = f"{detail} The usual doctrinal reading: {m.note}"
            else:
                proposition = m.note or m.label
            args.append(Argument(
                side=side,
                proposition=proposition,
                basis="record",
                citation=m.cite(),
                quote=m.quote[:300],
                strength=strength,
                detail=detail + contradiction))
        return args

    def _corpus_arguments(self, neighbours: list[Neighbour],
                          base: BaseRate | None) -> list[Argument]:
        """Arguments resting on named comparable cases, cited for real."""
        if not base or not base.n_labelled:
            return []
        out: list[Argument] = []
        allowed = [n for n in neighbours if n.outcome == "allowed"]
        refused = [n for n in neighbours if n.outcome == "dismissed"]
        if allowed:
            n0 = allowed[0]
            out.append(Argument(
                side=Side.ACCUSED,
                proposition=("Comparable fact patterns in this corpus were quashed, "
                             "including the case cited."),
                basis="corpus",
                citation=f"{n0.title} ({n0.court} {n0.year})",
                strength=min(0.5, base.allowed / max(base.n_labelled, 1) * 0.5),
                detail=(f"{base.allowed} of {base.n_labelled} labelled comparables "
                        f"were quashed. "
                        + (" ".join(base.caveats()) if base.caveats() else ""))))
        if refused:
            n0 = refused[0]
            out.append(Argument(
                side=Side.PROSECUTION,
                proposition=("Comparable fact patterns were held to require trial "
                             "rather than quashing."),
                basis="corpus",
                citation=f"{n0.title} ({n0.court} {n0.year})",
                strength=min(0.5, base.dismissed / max(base.n_labelled, 1) * 0.5),
                detail=(f"{base.dismissed} of {base.n_labelled} labelled comparables "
                        f"were refused. "
                        + (" ".join(base.caveats()) if base.caveats() else ""))))
        return out

    def _verified_model_arguments(self, case: CaseFile, model,
                                  limit: int = 6) -> list[Argument]:
        """Optional: model-drafted points, each verified against the record.

        A point whose citation does not check out is discarded, not softened.
        """
        if model is None:
            return []
        texts = case.texts()
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts[:120]))
        prompt = (
            "These are the numbered sentences of a case record (FIR, complaint, "
            "chargesheet) in an Indian cheating matter under BNS 318 / IPC 420.\n\n"
            f"{numbered}\n\n"
            "Give the strongest points each side can make AT A QUASHING HEARING. "
            "For every point cite the ONE sentence index that supports it and quote "
            "that sentence. Never cite a sentence that does not say what you claim.\n"
            'Return ONLY JSON: {"prosecution":[{"point":"","sentence":0,"quote":""}],'
            '"defence":[{"point":"","sentence":0,"quote":""}]}\n'
            "At most 4 points per side, each at most 25 words.")
        try:
            raw = model.complete(prompt)
            import re as _re
            m = _re.search(r"\{.*\}", raw, _re.S)
            if not m:
                return []
            data = json.loads(m.group(0))
        except Exception:
            return []

        out: list[Argument] = []
        for field_name, side in (("prosecution", Side.PROSECUTION),
                                 ("defence", Side.ACCUSED)):
            for item in (data.get(field_name) or [])[:limit]:
                idx = item.get("sentence")
                idx = idx if isinstance(idx, int) else None
                check = self.verifier.check(texts, idx, item.get("quote"))
                if check.verdict is not Verdict.VERIFIED:
                    continue                      # discarded, never shown
                anchor = case.anchor_for(idx)
                out.append(Argument(
                    side=side, proposition=str(item.get("point", ""))[:200],
                    basis="model", citation=anchor.cite(),
                    quote=check.sentence_text or "", strength=0.04,
                    detail="Drafted by a language model; citation verified "
                           "against the record before display."))
        return out

    # ------------------------------------------------------------ the gaps

    def _gaps(self, markers: list[MarkerFinding],
              neighbours: list[Neighbour]) -> list[RecordGap]:
        """Prosecution-side features common in comparables but absent here.

        Measured against the retrieved comparables, not the whole corpus, so
        the comparison is with cases that actually resemble this one.
        """
        if len(neighbours) < MIN_COMPARABLES:
            return []
        present = {m.key for m in markers}
        texts = [" ".join(n.facts) for n in neighbours]
        out: list[RecordGap] = []
        for key, m in MARKERS.items():
            if key in present or m.side is not Side.PROSECUTION or m.circular:
                continue
            seen = sum(1 for t in texts if m.present(t))
            frac = seen / len(texts)
            if frac >= 0.25:
                out.append(RecordGap(
                    key=key, label=m.label,
                    why=(m.note or f"{m.label} is not evident in this record."),
                    seen_in_pct=frac, n_comparables=len(texts)))
        return sorted(out, key=lambda g: -g.seen_in_pct)

    # --------------------------------------------------------------- entry

    def analyse(self, case: CaseFile, *, k: int = 40, model=None) -> LiveCaseAnalysis:
        markers = self._detect_markers(case)
        stratum = self._stratum(markers)
        self._attach_statistics(markers, stratum)

        neighbours, notes = self._retrieve(case, k)
        base = CaseIndex.base_rate(neighbours) if neighbours else None

        args = self._marker_arguments(markers, stratum)
        args += self._corpus_arguments(neighbours, base)
        args += self._verified_model_arguments(case, model)
        args.sort(key=lambda a: -a.strength)

        res = LiveCaseAnalysis(
            stratum=stratum, markers=markers, neighbours=neighbours,
            base_rate=base, arguments=args,
            gaps=self._gaps(markers, neighbours),
            notes=notes + case.warnings(), file_summary=case.to_dict())

        if stratum is Stratum.SETTLEMENT:
            res.notes.append(
                "This record mentions settlement, compromise or repayment. "
                "Petitions of that kind were quashed in 88.1% of 1,766 labelled "
                "corpus cases, against 47.8% of the 548 contested on merits. The "
                "settlement route is usually the stronger one.")
        else:
            res.notes.append(
                "No settlement is evident, so this is a contested matter. In the "
                "548 labelled corpus cases decided on merits, 47.8% were quashed "
                "— close to even, and far below the 78.5% pooled figure that "
                "includes settlement cases.")
        if model is None:
            res.notes.append(
                "No language model is configured. All points shown are derived "
                "from measured corpus associations and cited to the record; none "
                "was drafted by a model.")
        return res


__all__ = ["Argument", "LiveCaseAnalyser", "LiveCaseAnalysis", "MarkerFinding",
           "RecordGap", "Stratum"]
