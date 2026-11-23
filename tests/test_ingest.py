"""Ingestion of a lawyer's own case file: anchoring, classification, OCR."""
import difflib
import pathlib
import re

import pytest

from alis.ingest import (
    DocKind, Extraction, detect_kind, ingest_case_file, ingest_file,
)

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
FIR = FIX / "specimen_fir.pdf"
CHARGESHEET = FIX / "specimen_chargesheet.pdf"
COMPLAINT = FIX / "specimen_complaint.txt"
SCANNED = FIX / "specimen_fir_scanned.pdf"

pytestmark = pytest.mark.skipif(not FIR.exists(),
                                reason="run scripts/make_specimen_case.py first")


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


# ---------------------------------------------------------------- classification

@pytest.mark.parametrize("path,kind", [
    (FIR, DocKind.FIR),
    (CHARGESHEET, DocKind.CHARGESHEET),
    (COMPLAINT, DocKind.COMPLAINT),
])
def test_document_kind_is_detected(path, kind):
    assert ingest_file(path).kind is kind


def test_chargesheet_wins_over_the_fir_number_it_quotes():
    """A chargesheet cites the FIR on page 1; it must not be read as an FIR."""
    text = ("FINAL REPORT UNDER SECTION 193 BNSS arising out of Crime No. 0417/2024 "
            "and FIR No. 0417/2024 of Vidyanagar Police Station")
    assert detect_kind(text) is DocKind.CHARGESHEET


def test_unknown_documents_are_not_guessed():
    assert detect_kind("An invoice for stationery supplied to the office.") is DocKind.OTHER


# -------------------------------------------------------------------- anchoring

def test_every_sentence_carries_a_citable_anchor():
    doc = ingest_file(FIR)
    assert doc.sentences
    for s in doc.sentences:
        a = s.anchor
        assert a.doc_id and a.filename
        assert a.page >= 1
        assert a.doc_kind is DocKind.FIR
        assert re.match(r"^[a-z]+, p\.\d+( \(OCR\))?$", a.cite())


def test_anchors_span_every_page_and_never_exceed_the_page_count():
    doc = ingest_file(CHARGESHEET)
    pages = {s.anchor.page for s in doc.sentences}
    assert pages == set(range(1, len(doc.pages) + 1)), (
        f"pages {sorted(pages)} vs {len(doc.pages)} pages in the document")


def test_anchor_pages_are_non_decreasing_through_the_document():
    doc = ingest_file(CHARGESHEET)
    seen = [s.anchor.page for s in doc.sentences]
    assert seen == sorted(seen)


def test_sentence_straddling_a_page_break_is_not_split_into_fragments():
    """The FIR fixture breaks mid-list, so this is a real page-crossing case."""
    doc = ingest_file(FIR)
    # no sentence should be a bare fragment of punctuation or a stub
    stubs = [s.text for s in doc.sentences if len(s.text) < 12]
    assert not stubs, f"fragmented sentences at the page join: {stubs}"
    # the text either side of the break must both be present
    body = norm(" ".join(s.text for s in doc.sentences))
    assert "no development agreement had at any time been executed" in body


def test_indexes_are_unique_within_a_document():
    doc = ingest_file(CHARGESHEET)
    idx = [s.anchor.index for s in doc.sentences]
    assert len(idx) == len(set(idx))


# ------------------------------------------------------------------------- OCR

@pytest.mark.skipif(not SCANNED.exists(), reason="scanned fixture not built")
def test_scanned_pages_are_read_by_ocr_and_declared_as_such():
    doc = ingest_file(SCANNED)
    assert doc.pages
    assert all(p.extraction is Extraction.OCR for p in doc.pages)
    assert doc.ocr_pages == [p.number for p in doc.pages]
    # the provenance string must warn the reader
    assert all("(OCR)" in s.anchor.cite() for s in doc.sentences)


@pytest.mark.skipif(not SCANNED.exists(), reason="scanned fixture not built")
def test_ocr_preserves_the_facts_an_analysis_would_rely_on():
    """Amounts, sections and dates must survive OCR; they carry the case."""
    doc = ingest_file(SCANNED)
    body = norm(" ".join(p.text for p in doc.pages))
    for token in ("27,50,000", "18,50,000", "9,00,000", "318(4)",
                  "0417/2024", "14.07.2023", "118/2"):
        assert token.lower() in body, f"OCR lost {token!r}"


@pytest.mark.skipif(not SCANNED.exists(), reason="scanned fixture not built")
def test_ocr_agrees_closely_with_the_text_layer_of_the_same_document():
    """Measured on a clean synthetic scan; real scans will be worse."""
    a = norm(" ".join(p.text for p in ingest_file(FIR).pages))
    b = norm(" ".join(p.text for p in ingest_file(SCANNED).pages))
    ratio = difflib.SequenceMatcher(None, a.split(), b.split()).ratio()
    assert ratio > 0.97, f"word-level OCR agreement only {ratio:.1%}"


# ------------------------------------------------------------------- case files

def test_case_file_aggregates_documents_and_keeps_anchors_distinct():
    cf = ingest_case_file([FIR, CHARGESHEET, COMPLAINT])
    assert len(cf.documents) == 3
    assert {d.doc_id for d in cf.documents} == {"D1", "D2", "D3"}
    assert len(cf.sentences) == sum(len(d.sentences) for d in cf.documents)
    # an index into the case file resolves to the right document
    for i, s in enumerate(cf.sentences):
        assert cf.anchor_for(i) is s.anchor


def test_case_file_reports_what_it_is_missing():
    """A file with no FIR or complaint must say so, not analyse silently."""
    cf = ingest_case_file([CHARGESHEET])
    warn = " ".join(cf.warnings())
    assert "No FIR or complaint" in warn

    full = ingest_case_file([FIR, CHARGESHEET])
    assert not any("No FIR or complaint" in w for w in full.warnings())
    assert not any("No chargesheet" in w for w in full.warnings())


@pytest.mark.skipif(not SCANNED.exists(), reason="scanned fixture not built")
def test_case_file_warns_when_any_page_came_from_ocr():
    cf = ingest_case_file([SCANNED])
    assert cf.to_dict()["ocr_used"] is True
    assert any("OCR" in w for w in cf.warnings())


def test_unsupported_and_missing_input_is_reported_not_raised(tmp_path):
    odd = tmp_path / "notes.docx"
    odd.write_bytes(b"not really a docx")
    doc = ingest_file(odd)
    assert doc.sentences == []
    assert any("Unsupported" in n for n in doc.notes)


def test_empty_input_is_reported_not_raised(tmp_path):
    thin = tmp_path / "blank.txt"
    thin.write_text("   \n  ")
    doc = ingest_file(thin)
    assert doc.sentences == []
    assert any("Too little text" in n for n in doc.notes)


def test_boilerplate_is_stripped_from_ingested_pages():
    """Page furniture must not become a citable sentence of the record."""
    doc = ingest_file(FIR)
    for s in doc.sentences:
        assert "Page 1 of" not in s.text
        assert "Signature Not Verified" not in s.text
