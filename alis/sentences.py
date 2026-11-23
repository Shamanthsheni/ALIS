"""Sentence segmentation for Indian judgment text.

Naive splitting on full stops fragments Indian citation formats
(Crl.P. No.123/2020, Sri.X, Sec.482 Cr.P.C.), so abbreviations are
masked before splitting and restored afterwards.

Court PDFs also interleave per-page furniture into the extracted text --
digital-signature blocks, "Page 2 of 7", "TRUE COPY" stamps. Measured over
this corpus it is 2.3% of all non-empty lines, but court-specific and
heavily concentrated: 60.3% of Delhi orders carry a page stamp and 37.6% a
signature block, and 93.8% of Kerala orders carry a copy stamp. Left in, it
lands inside the facts span, pollutes retrieval embeddings and shows up in
the brief, so it is stripped before splitting.
"""
import re

ABBREVIATIONS = (
    "No|Nos|Crl|P|Rs|Sri|Smt|Mr|Mrs|Ms|Dr|Hon|Sec|S|Art|Cr|P\\.C|IPC|BNS|CC|FIR|"
    "SCC|AIR|Vs|v|w|r|o|i\\.e|etc|Ltd|Pvt|Co|Jr|St|Govt|Addl|Asst|JMFC|CMM|HCGP|PCR|Anr|Ors"
)
_ABBR_RE = re.compile(rf"\b(?:{ABBREVIATIONS})\.")
_SPLIT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9])")
_BODY_RE = re.compile(r"(\bO R D E R\b|\bORDER\b|\bJ U D G M E N T\b|\bJUDGMENT\b)", re.I)
_SENTINEL = "․"
MIN_SENTENCE_CHARS = 25


#: Per-page furniture inserted by the courts' own PDF pipelines.
BOILERPLATE_PATTERNS = (
    r"Signature\s+Not\s+Verified",
    r"Digitally\s+Signed\s+(?:By|by)[^\n]*",
    r"Signing\s+Date[^\n]*",
    r"Page\s+\d+\s+of\s+\d+",
    r"(?:TRUE|CERTIFIED)\s+COPY",
    r"Neutral\s+Citation[^\n]*",
    r"(?:Downloaded|Uploaded)\s+on[^\n]*",
    r"www\.[^\s]+|https?://[^\s]+",
)
_BOILER_RE = re.compile("|".join(BOILERPLATE_PATTERNS), re.I)


def strip_boilerplate(text: str) -> str:
    """Remove per-page PDF furniture that is not part of the judgment."""
    return _BOILER_RE.sub(" ", str(text))


def strip_cause_title(text: str) -> str:
    """Drop the cause-title block preceding the ORDER/JUDGMENT marker."""
    m = _BODY_RE.search(text)
    return text[m.end():] if m else text


def split(text: str, max_sentences: int | None = None) -> list[str]:
    """Split judgment text into sentences, abbreviation-aware.

    Boilerplate is stripped first; see the module docstring.
    """
    text = re.sub(r"\s+", " ", strip_boilerplate(text)).strip()
    masked = _ABBR_RE.sub(lambda m: m.group(0).replace(".", _SENTINEL), text)
    out: list[str] = []
    for part in _SPLIT_RE.split(masked):
        part = part.replace(_SENTINEL, ".").strip()
        if not part:
            continue
        # fragments shorter than a clause are citation debris; reattach
        if out and len(part) < MIN_SENTENCE_CHARS:
            out[-1] += " " + part
        else:
            out.append(part)
    return out[:max_sentences] if max_sentences else out
