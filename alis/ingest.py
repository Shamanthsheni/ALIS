"""Ingest a lawyer's own case file into anchored, citable text.

ALIS analyses judgments, but a lawyer preparing for court holds something
else: an FIR, a private complaint, a chargesheet, statements, annexures --
often scanned, often photographed on a phone. This module turns that pile
into sentences that each know where they came from.

The anchor is the point. Every later stage (ingredient extraction, argument
generation) must cite a sentence, and the grounding verifier rejects any
claim whose citation does not check out. A citation is only useful to a
lawyer standing in court if it names the document and the page, so the
anchor carries ``doc_id``, ``page`` and ``index`` rather than a bare offset
into a concatenated blob.

Sentences that straddle a page break are attributed to the page where they
start, resolved through an offset map rather than by splitting each page
independently -- splitting per page would cut such sentences in half and
produce two fragments that cite neither page correctly.

Extraction is text-first and OCR-second: ``pdftotext`` for born-digital
pages, and for pages that yield too little text, rasterise with
``pdftoppm`` and read with ``tesseract``. Which path was used is recorded
per page and surfaced, because a lawyer should know that page 7 was read by
OCR before relying on a quotation from it.
"""
from __future__ import annotations

import dataclasses
import pathlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum

from . import sentences as sent

#: A page yielding fewer than this many characters is treated as scanned.
OCR_TRIGGER_CHARS = 120
#: Rasterisation resolution for OCR. 300dpi is the usual floor for reliable
#: OCR of Indian court documents, which are often faxed or photocopied.
OCR_DPI = 300
#: Minimum characters for an ingested document to be considered readable.
MIN_DOC_CHARS = 60


class Extraction(str, Enum):
    TEXT = "text"           # born-digital text layer
    OCR = "ocr"             # rasterised and OCR'd
    EMPTY = "empty"         # nothing recoverable
    PLAIN = "plain"         # a .txt input, no extraction needed


class DocKind(str, Enum):
    FIR = "fir"
    COMPLAINT = "complaint"
    CHARGESHEET = "chargesheet"
    STATEMENT = "statement"
    ORDER = "order"
    AGREEMENT = "agreement"
    OTHER = "other"


#: Ordered: the first pattern to match decides. Chargesheet before FIR
#: because a chargesheet quotes the FIR number on its own first page.
KIND_PATTERNS: list[tuple[DocKind, str]] = [
    (DocKind.CHARGESHEET, r"charge[\s-]?sheet|final\s+report|report\s+under\s+section\s+173"
                          r"|\b173\s*(?:\(2\))?\s*Cr\.?P\.?C|\b193\s*BNSS"),
    (DocKind.FIR, r"first\s+information\s+report|\bF\.?I\.?R\.?\b"
                  r"|section\s+154\s*Cr\.?P\.?C|\b173\s*BNSS\b"),
    (DocKind.COMPLAINT, r"private\s+complaint|complaint\s+under\s+section\s+200"
                        r"|\b200\s*Cr\.?P\.?C|\b223\s*BNSS|before\s+the\s+court\s+of\s+the"
                        r"\s+(?:learned\s+)?(?:chief\s+)?(?:judicial|metropolitan)\s+magistrate"),
    (DocKind.STATEMENT, r"statement\s+(?:of|under)\s+(?:the\s+)?(?:witness|section\s+161|161)"
                        r"|\b161\s*Cr\.?P\.?C|\b180\s*BNSS|\b164\s*Cr\.?P\.?C"),
    (DocKind.ORDER, r"\bO\s?R\s?D\s?E\s?R\b|\bJ\s?U\s?D\s?G\s?M\s?E\s?N\s?T\b"
                    r"|in\s+the\s+high\s+court\s+of|hon'?ble\s+(?:mr|ms|mrs)\.?\s+justice"),
    (DocKind.AGREEMENT, r"agreement\s+to\s+sell|memorandum\s+of\s+understanding"
                        r"|sale\s+deed|promissory\s+note|this\s+agreement\s+is\s+made"),
]

TEXT_SUFFIXES = {".txt", ".text", ".md"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class Page:
    number: int                      # 1-based, as a lawyer would cite it
    text: str
    extraction: Extraction
    chars: int = 0
    garbled: bool = False

    def __post_init__(self) -> None:
        self.chars = len(self.text)


@dataclass
class Anchor:
    """Where a sentence physically sits in the lawyer's own file."""
    doc_id: str
    doc_kind: DocKind
    filename: str
    page: int
    index: int                       # index within the document
    extraction: Extraction

    def cite(self) -> str:
        """Human-readable citation, e.g. 'chargesheet, p.4 (OCR)'."""
        base = f"{self.doc_kind.value}, p.{self.page}"
        return f"{base} (OCR)" if self.extraction is Extraction.OCR else base


@dataclass
class AnchoredSentence:
    text: str
    anchor: Anchor


@dataclass
class Document:
    doc_id: str
    filename: str
    kind: DocKind
    pages: list[Page] = field(default_factory=list)
    sentences: list[AnchoredSentence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(p.chars for p in self.pages)

    @property
    def ocr_pages(self) -> list[int]:
        return [p.number for p in self.pages if p.extraction is Extraction.OCR]

    @property
    def unreadable_pages(self) -> list[int]:
        return [p.number for p in self.pages
                if p.extraction is Extraction.EMPTY or p.garbled]

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id, "filename": self.filename,
            "kind": self.kind.value, "pages": len(self.pages),
            "chars": self.chars, "sentences": len(self.sentences),
            "ocr_pages": self.ocr_pages,
            "unreadable_pages": self.unreadable_pages,
            "notes": self.notes,
        }


@dataclass
class CaseFile:
    """Everything the lawyer handed over, ingested and anchored."""
    documents: list[Document] = field(default_factory=list)

    @property
    def sentences(self) -> list[AnchoredSentence]:
        return [s for d in self.documents for s in d.sentences]

    def texts(self) -> list[str]:
        return [s.text for s in self.sentences]

    def anchor_for(self, i: int) -> Anchor:
        return self.sentences[i].anchor

    def by_kind(self, kind: DocKind) -> list[Document]:
        return [d for d in self.documents if d.kind is kind]

    def to_dict(self) -> dict:
        return {
            "documents": [d.to_dict() for d in self.documents],
            "total_sentences": len(self.sentences),
            "kinds": sorted({d.kind.value for d in self.documents}),
            "ocr_used": any(d.ocr_pages for d in self.documents),
            "warnings": self.warnings(),
        }

    def warnings(self) -> list[str]:
        """What a lawyer must know before relying on this ingestion."""
        out: list[str] = []
        if not self.documents:
            out.append("No readable document was ingested.")
            return out
        ocr = {d.filename: d.ocr_pages for d in self.documents if d.ocr_pages}
        if ocr:
            n = sum(len(v) for v in ocr.values())
            out.append(f"{n} page(s) were read by OCR and may contain transcription "
                       f"errors: " + "; ".join(f"{k} p.{v}" for k, v in ocr.items()))
        bad = {d.filename: d.unreadable_pages for d in self.documents
               if d.unreadable_pages}
        if bad:
            out.append("Unreadable page(s), excluded from analysis: "
                       + "; ".join(f"{k} p.{v}" for k, v in bad.items()))
        kinds = {d.kind for d in self.documents}
        if DocKind.FIR not in kinds and DocKind.COMPLAINT not in kinds:
            out.append("No FIR or complaint was identified in this file. The "
                       "allegations may be incomplete.")
        if DocKind.CHARGESHEET not in kinds:
            out.append("No chargesheet identified. Analysis rests on the "
                       "allegations as first reported, not as finally investigated.")
        return out


# ----------------------------------------------------------------- extraction

def _garbled(text: str) -> bool:
    """Same 8% non-printable threshold used to screen the judgment corpus."""
    if not text:
        return True
    bad = sum(1 for ch in text if not (ch.isascii() and (ch.isprintable() or ch.isspace())))
    return bad / max(len(text), 1) > 0.08


def _pdf_page_count(path: pathlib.Path) -> int:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        r = subprocess.run(["pdfinfo", str(path)], capture_output=True, timeout=60)
        m = re.search(rb"Pages:\s+(\d+)", r.stdout)
        return int(m.group(1)) if m else 0


def _text_layer(path: pathlib.Path, page: int) -> str:
    """Page text. Uses pdftotext when present, else pure-Python pypdf.

    pdftotext (poppler) gives better layout handling, but it is a Unix
    binary that a Windows user will not have. pypdf is a dependency and
    needs nothing installed, so it is the fallback rather than a failure.
    """
    if shutil.which("pdftotext"):
        try:
            r = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page),
                                str(path), "-"], capture_output=True, timeout=120)
            if r.returncode == 0:
                return r.stdout.decode("utf-8", "ignore")
        except Exception:
            pass
    try:
        from pypdf import PdfReader
        return PdfReader(str(path)).pages[page - 1].extract_text() or ""
    except Exception:
        return ""


def ocr_available() -> tuple[bool, str]:
    """Whether scanned pages can be read, and why not when they cannot."""
    try:
        import pytesseract  # noqa: F401
    except Exception:
        if not shutil.which("tesseract"):
            return False, ("Tesseract is not installed, so scanned pages cannot "
                           "be read. Install it and re-run: Windows "
                           "'winget install UB-Mannheim.TesseractOCR', "
                           "macOS 'brew install tesseract', "
                           "Debian/Ubuntu 'apt install tesseract-ocr'.")
    if shutil.which("tesseract"):
        return True, ""
    return False, ("The Tesseract binary is not on PATH, so scanned pages "
                   "cannot be read. Install it and reopen the terminal.")


def _rasterise(path: pathlib.Path, page: int, out_dir: pathlib.Path):
    """Render one PDF page to an image, by whichever route is available."""
    if shutil.which("pdftoppm"):
        stem = out_dir / "pg"
        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page),
                        "-r", str(OCR_DPI), "-gray", "-png",
                        str(path), str(stem)], capture_output=True, timeout=300)
        imgs = sorted(out_dir.glob("pg*.png"))
        if imgs:
            return imgs[0]
    try:                                    # pure-Python, no poppler
        import pypdfium2
        pdf = pypdfium2.PdfDocument(str(path))
        img = pdf[page - 1].render(scale=OCR_DPI / 72).to_pil()
        dest = out_dir / "pg.png"
        img.convert("L").save(dest)
        return dest
    except Exception:
        pass
    try:                                    # needs poppler too, but try it
        from pdf2image import convert_from_path
        pages = convert_from_path(str(path), dpi=OCR_DPI,
                                  first_page=page, last_page=page)
        if pages:
            dest = out_dir / "pg.png"
            pages[0].convert("L").save(dest)
            return dest
    except Exception:
        pass
    return None


def _ocr_pdf_page(path: pathlib.Path, page: int) -> str:
    if not ocr_available()[0]:
        return ""
    with tempfile.TemporaryDirectory() as td:
        img = _rasterise(path, page, pathlib.Path(td))
        return _ocr_image(img) if img else ""


def _ocr_image(path: pathlib.Path) -> str:
    """OCR one image, via the tesseract binary or the pytesseract wrapper."""
    if shutil.which("tesseract"):
        try:
            r = subprocess.run(["tesseract", str(path), "stdout", "--psm", "6"],
                               capture_output=True, timeout=300)
            if r.returncode == 0:
                return r.stdout.decode("utf-8", "ignore")
        except Exception:
            pass
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path), config="--psm 6")
    except Exception:
        return ""


def _extract_pdf(path: pathlib.Path) -> tuple[list[Page], list[str]]:
    pages: list[Page] = []
    notes: list[str] = []
    n = _pdf_page_count(path)
    if not n:
        return pages, ["Could not determine the page count; file may not be a PDF."]
    for i in range(1, n + 1):
        txt = _text_layer(path, i)
        how = Extraction.TEXT
        if len(txt.strip()) < OCR_TRIGGER_CHARS:
            ocr = _ocr_pdf_page(path, i)
            if len(ocr.strip()) > len(txt.strip()):
                txt, how = ocr, Extraction.OCR
        if not txt.strip():
            how = Extraction.EMPTY
        pages.append(Page(i, txt, how, garbled=_garbled(txt) if txt.strip() else True))
    ok, why = ocr_available()
    if not ok and any(p.extraction is Extraction.EMPTY for p in pages):
        notes.append(why)
    return pages, notes


def detect_kind(text: str) -> DocKind:
    """Classify the document from its own wording. First match wins."""
    head = text[:6000]
    for kind, pat in KIND_PATTERNS:
        if re.search(pat, head, re.I):
            return kind
    return DocKind.OTHER


def _anchor_sentences(doc_id: str, kind: DocKind, filename: str,
                      pages: list[Page]) -> list[AnchoredSentence]:
    """Split across the whole document, then map each sentence to its page.

    Page-by-page splitting would cut sentences at page breaks. Instead the
    pages are concatenated with their start offsets recorded, sentences are
    split over the join, and each sentence is attributed to the page
    containing its first character.
    """
    usable = [p for p in pages
              if p.extraction is not Extraction.EMPTY and not p.garbled]
    if not usable:
        return []
    starts: list[tuple[int, Page]] = []
    buf: list[str] = []
    pos = 0
    for p in usable:
        cleaned = sent.strip_boilerplate(p.text)
        starts.append((pos, p))
        buf.append(cleaned)
        pos += len(cleaned) + 1              # +1 for the joining space
    blob = " ".join(buf)

    def page_of(offset: int) -> Page:
        chosen = starts[0][1]
        for s, p in starts:
            if s <= offset:
                chosen = p
            else:
                break
        return chosen

    out: list[AnchoredSentence] = []
    cursor = 0
    for i, s in enumerate(sent.split(blob)):
        # locate this sentence to recover its offset; whitespace was collapsed
        # by split(), so search on a distinctive prefix rather than the whole
        probe = s[:40]
        found = blob.find(probe, cursor)
        if found < 0:
            found = cursor
        cursor = found + max(len(probe), 1)
        p = page_of(found)
        out.append(AnchoredSentence(
            s, Anchor(doc_id, kind, filename, p.number, i, p.extraction)))
    return out


def ingest_file(path: str | pathlib.Path, doc_id: str | None = None) -> Document:
    """Ingest one PDF, image or text file into an anchored Document."""
    path = pathlib.Path(path)
    doc_id = doc_id or path.stem
    suffix = path.suffix.lower()
    notes: list[str] = []

    if suffix in TEXT_SUFFIXES:
        body = path.read_text(encoding="utf-8", errors="ignore")
        pages = [Page(1, body, Extraction.PLAIN, garbled=False)]
    elif suffix in IMAGE_SUFFIXES:
        body = _ocr_image(path)
        pages = [Page(1, body, Extraction.OCR if body.strip() else Extraction.EMPTY,
                      garbled=_garbled(body) if body.strip() else True)]
        if not body.strip():
            notes.append("No text could be read from this image.")
    elif suffix == ".pdf":
        pages, notes = _extract_pdf(path)
    else:
        return Document(doc_id, path.name, DocKind.OTHER, [], [],
                        [f"Unsupported file type '{suffix}'."])

    full = " ".join(p.text for p in pages)
    kind = detect_kind(full)
    doc = Document(doc_id, path.name, kind, pages, [], notes)
    if len(full.strip()) < MIN_DOC_CHARS:
        doc.notes.append("Too little text recovered to analyse.")
        return doc
    doc.sentences = _anchor_sentences(doc_id, kind, path.name, pages)
    return doc


def ingest_case_file(paths: list[str | pathlib.Path]) -> CaseFile:
    """Ingest everything the lawyer supplied, in the order given."""
    docs: list[Document] = []
    for i, p in enumerate(paths, 1):
        docs.append(ingest_file(p, doc_id=f"D{i}"))
    return CaseFile(docs)


__all__ = ["Anchor", "AnchoredSentence", "CaseFile", "DocKind", "Document",
           "Extraction", "Page", "detect_kind", "ingest_case_file", "ingest_file"]
