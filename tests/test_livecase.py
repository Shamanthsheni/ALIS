"""Live-case analysis: stratum, anchoring, argument coherence, abstention."""
import pathlib

import pytest

from alis.ingest import CaseFile, Document, DocKind, ingest_case_file, ingest_file
from alis.livecase import LiveCaseAnalyser, Stratum
from alis.markers import Side
from alis.retrieval import CaseIndex

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
FIR, CS = FIX / "specimen_fir.pdf", FIX / "specimen_chargesheet.pdf"

pytestmark = pytest.mark.skipif(not FIR.exists(),
                                reason="run scripts/make_specimen_case.py first")


@pytest.fixture(scope="module")
def index():
    return CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                     ROOT / "models" / "corpus_embeddings.npy")


@pytest.fixture(scope="module")
def case():
    return ingest_case_file([FIR, CS])


@pytest.fixture(scope="module")
def analysis_no_retrieval(index, case):
    """No embedder: the offline path a demonstration must survive."""
    return LiveCaseAnalyser(index, embedder=None).analyse(case, k=40)


# ------------------------------------------------------------------- stratum

def test_contested_specimen_is_in_the_merits_stratum(analysis_no_retrieval):
    assert analysis_no_retrieval.stratum is Stratum.MERITS


def test_merits_stratum_rate_is_reported_not_the_pooled_rate(analysis_no_retrieval):
    notes = " ".join(analysis_no_retrieval.notes)
    assert "47.8%" in notes
    assert "contested" in notes.lower()


def test_settlement_language_moves_the_case_to_the_settlement_stratum(index, tmp_path):
    p = tmp_path / "petition.txt"
    p.write_text(
        "FIRST INFORMATION REPORT. The complainant alleges that the accused "
        "induced him to part with Rs. 5,00,000 on a false representation. "
        "The parties have since amicably settled the matter and the complainant "
        "has no objection to the proceedings being quashed.")
    res = LiveCaseAnalyser(index, embedder=None).analyse(CaseFile([ingest_file(p)]))
    assert res.stratum is Stratum.SETTLEMENT
    assert any("88.1%" in n for n in res.notes)


# ------------------------------------------------------------------- markers

def test_every_marker_is_anchored_to_a_page_of_the_record(analysis_no_retrieval):
    assert analysis_no_retrieval.markers
    for m in analysis_no_retrieval.markers:
        assert m.quote
        assert m.anchor.page >= 1
        assert m.anchor.doc_kind in (DocKind.FIR, DocKind.CHARGESHEET,
                                     DocKind.COMPLAINT, DocKind.OTHER)
        assert m.cite()


def test_marker_quote_really_occurs_in_the_record(analysis_no_retrieval, case):
    texts = set(case.texts())
    for m in analysis_no_retrieval.markers:
        assert m.quote in texts, f"{m.key} quoted text absent from the record"


def test_circular_markers_are_never_marked_scoreable(analysis_no_retrieval):
    for m in analysis_no_retrieval.markers:
        if m.circular:
            assert not m.scoreable


# ----------------------------------------------------------------- arguments

def test_both_sides_receive_arguments(analysis_no_retrieval):
    assert analysis_no_retrieval.for_side(Side.ACCUSED)
    assert analysis_no_retrieval.for_side(Side.PROSECUTION)


def test_at_most_five_arguments_are_returned_per_side(analysis_no_retrieval):
    assert len(analysis_no_retrieval.for_side(Side.ACCUSED, k=5)) <= 5
    assert len(analysis_no_retrieval.for_side(Side.PROSECUTION, k=5)) <= 5


def test_every_argument_carries_a_citation(analysis_no_retrieval):
    for a in analysis_no_retrieval.arguments:
        assert a.citation, a.proposition
        assert a.basis in ("record", "corpus", "model")


def test_no_argument_is_drafted_by_a_model_when_none_is_configured(
        analysis_no_retrieval):
    assert all(a.basis != "model" for a in analysis_no_retrieval.arguments)
    assert any("No language model is configured" in n
               for n in analysis_no_retrieval.notes)


def test_an_arguments_direction_agrees_with_its_own_statistics(
        analysis_no_retrieval):
    """The bug this guards: a prosecution point whose figures favour quashing.

    Where a marker's measured direction is trustworthy, the point must sit on
    the side the data supports, and any conflict with doctrine must be stated.
    """
    by_quote = {m.quote: m for m in analysis_no_retrieval.markers}
    for a in analysis_no_retrieval.arguments:
        m = by_quote.get(a.quote)
        if m is None or m.delta is None or m.circular:
            continue
        if m.p_value is None or m.p_value >= 0.05:
            continue
        expected = Side.ACCUSED if m.delta > 0 else Side.PROSECUTION
        assert a.side is expected, (
            f"{m.key}: delta {m.delta:+.3f} but argued by {a.side.value}")
        if expected is not m.side:
            assert "runs the other way" in a.detail, (
                f"{m.key} flipped sides without disclosing the contradiction")


def test_unmeasured_markers_say_so_rather_than_implying_evidence(
        analysis_no_retrieval):
    for a in analysis_no_retrieval.arguments:
        if a.basis == "record" and "comparable" not in a.detail:
            assert "not been measured" in a.detail or "doctrine" in a.detail


# ----------------------------------------------------------- base rate, gaps

def test_no_base_rate_is_invented_without_retrieval(analysis_no_retrieval):
    assert analysis_no_retrieval.base_rate is None
    assert any("Retrieval unavailable" in n for n in analysis_no_retrieval.notes)


def test_gaps_need_enough_comparables(analysis_no_retrieval):
    """With no retrieval there are no comparables, so no gaps may be claimed."""
    assert analysis_no_retrieval.gaps == []


def test_serialisation_is_complete_and_json_safe(analysis_no_retrieval):
    import json
    d = analysis_no_retrieval.to_dict()
    json.dumps(d)
    for key in ("stratum", "file", "markers", "prosecution_arguments",
                "defence_arguments", "record_gaps", "comparables", "notes"):
        assert key in d


def test_empty_case_file_is_handled_without_raising(index):
    res = LiveCaseAnalyser(index, embedder=None).analyse(CaseFile([]))
    assert res.markers == []
    assert res.arguments == []
    assert any("No readable document" in n for n in res.notes)


def test_document_with_no_markers_yields_no_invented_findings(index, tmp_path):
    p = tmp_path / "unrelated.txt"
    p.write_text("This is an invoice for the supply of office stationery "
                 "during the month of March. Payment was received in full "
                 "and the account stands closed.")
    res = LiveCaseAnalyser(index, embedder=None).analyse(CaseFile([ingest_file(p)]))
    assert all(a.basis != "model" for a in res.arguments)
    for a in res.arguments:
        assert a.citation


# ----------------------------------------------- the default (no-torch) run

TFIDF = ROOT / "models" / "tfidf_retrieval.joblib"


@pytest.mark.skipif(not TFIDF.exists(),
                    reason="run scripts/build_corpus_index.py first")
def test_analysis_is_complete_without_torch(case):
    """The default install has no neural encoder; the tool must still work."""
    idx = CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                    ROOT / "models" / "corpus_embeddings.npy")
    idx.attach_tfidf(TFIDF)
    res = LiveCaseAnalyser(idx, embedder=None).analyse(case, k=40)
    assert res.neighbours, "TF-IDF retrieval should supply comparables"
    assert res.base_rate is not None
    assert res.for_side(Side.ACCUSED) and res.for_side(Side.PROSECUTION)


@pytest.mark.skipif(not TFIDF.exists(), reason="index not built")
def test_tfidf_retrieval_is_disclosed_with_its_measured_disagreement(case):
    idx = CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                    ROOT / "models" / "corpus_embeddings.npy")
    idx.attach_tfidf(TFIDF)
    notes = " ".join(LiveCaseAnalyser(idx, embedder=None).analyse(case, k=40).notes)
    assert "TF-IDF" in notes
    assert "41%" in notes, "the measured neighbour overlap must be stated"
