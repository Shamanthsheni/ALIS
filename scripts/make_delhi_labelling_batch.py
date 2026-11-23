"""Build a blind hand-labelling workbook for 40 random Delhi orders.

    python scripts/make_delhi_labelling_batch.py [N] [SEED]

Writes data/labelled/delhi_cutpoints_batch.xlsx and a provenance manifest
alongside it. Score the returned workbook with scripts/score_delhi_labels.py.

Why this exists
---------------
CLAUDE.md, honest gap 1: the segmenter and the recital model are untested on
Delhi, which is half the corpus. The annotated set is 77 documents of Kerala
(51) and Karnataka (26) for the cut point and 150 of the same two courts for
recital. 53.9% of the corpus passes the recital screen against 20% measured
on annotated data, and nobody knows how much of that gap is Delhi.

Deliberately blind
------------------
This script never imports alis.segmenter, alis.triage or alis.pipeline, and
never reads data/corpus/cases.json. Nothing model-derived can reach the
workbook, because nothing model-derived is computed here. The label cells
ship empty. If you change this file, keep it that way: a label elicited
next to a prediction measures agreement with the prediction, not accuracy.

cases.json is avoided for a second reason. It holds only the 1,452 cases
that *pass* the recital screen, and it carries a boundary per case. Drawing
the sample from it would both leak the answer and make the recital base rate
unmeasurable, since every candidate would be one the model already accepted.

Sampling frame
--------------
All Delhi orders in data/corpus/corpus.parquet whose text yields at least
MIN_SENTS sentences under the canonical pipeline -- 1,316 of 1,326 (99.2%),
so a rate measured on this sample is a rate for Delhi and not for some
length-selected subset. The floor matches the shortest document in the
existing cut-point set (7 sentences); below it there is no boundary to find.

Sentences are written out in full, with no max_sentences cap. The deployed
pipeline caps at 120 and 10.4% of Delhi orders are longer than that, so a
capped workbook would have asked for a cut point inside a truncated document.
The cap is a property of the pipeline to be measured, not imposed on the
annotator; score_delhi_labels.py reports how many true cut points fall
outside the 120-sentence window.

Documents are listed in draw order rather than sorted by length, so that
annotator fatigue cannot correlate with document size.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.sentences import split, strip_cause_title          # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "corpus.parquet"
OUT_DIR = ROOT / "data" / "labelled"
OUT_XLSX = OUT_DIR / "delhi_cutpoints_batch.xlsx"
OUT_MANIFEST = OUT_DIR / "delhi_batch_manifest.json"

COURT = "Delhi"
MIN_SENTS = 7          # shortest document in the existing cut-point set
DEFAULT_N = 40
DEFAULT_SEED = 0

#: Excel's hard per-cell limit. Nothing in this corpus comes close, but a
#: silently truncated sentence would corrupt a label, so it is checked.
CELL_LIMIT = 32_767

FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")     # cells to fill in
HEAD_FILL = PatternFill("solid", fgColor="D9D9D9")
THIN = Side(style="thin", color="BFBFBF")


def _clean(s: str) -> str:
    """Strip control characters openpyxl refuses, and collapse whitespace."""
    return ILLEGAL_CHARACTERS_RE.sub(" ", re.sub(r"\s+", " ", str(s))).strip()


def _sheet_name(i: int, cnr: str) -> str:
    """Excel allows 31 characters and forbids []:*?/\\ ."""
    return re.sub(r"[\[\]:*?/\\]", "-", f"{i:02d}_{cnr}")[:31]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------- the sample

def draw(n: int, seed: int) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(CORPUS)
    court = df[df["court_name"] == COURT].copy()
    court["sentences"] = [split(strip_cause_title(t)) for t in court["full_text"]]
    court["n_sentences"] = court["sentences"].str.len()

    frame = court[court["n_sentences"] >= MIN_SENTS].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(frame), size=n, replace=False)        # draw order kept
    sample = frame.iloc[picks].reset_index(drop=True)

    prov = {
        "generated": date.today().isoformat(),
        "git_commit": _git_commit(),
        "court": COURT,
        "seed": seed,
        "n_drawn": int(n),
        "frame": {
            "description": f"{COURT} orders with >= {MIN_SENTS} sentences, "
                           f"uncapped canonical split",
            "court_total": int(len(court)),
            "frame_size": int(len(frame)),
            "coverage_of_court": round(len(frame) / len(court), 4),
            "min_sentences": MIN_SENTS,
        },
        "sentence_pipeline": "alis.sentences.split(strip_cause_title(full_text))"
                             " -- no max_sentences cap",
        "numbering": "0-based, matching data/labelled/cuts.json and "
                     "Segmentation.boundary",
        "contains_model_output": False,
        "documents": [
            {"doc_id": r.cnr, "case_id": r.case_id, "year": int(r.year),
             "n_sentences": int(r.n_sentences), "sheet": _sheet_name(i + 1, r.cnr)}
            for i, r in enumerate(sample.itertuples())
        ],
    }
    return sample, prov


# ---------------------------------------------------------------- the sheets

def _readme(ws, n: int, prov: dict) -> None:
    ws.sheet_view.showGridLines = False
    rows = [
        ("ALIS — Delhi cut-point and recital labelling", "h1"),
        ("", None),
        (f"{n} Delhi orders drawn at random from "
         f"{prov['frame']['frame_size']} eligible "
         f"({prov['frame']['coverage_of_court']:.1%} of all "
         f"{prov['frame']['court_total']} Delhi orders in the corpus), "
         f"seed {prov['seed']}.", None),
        ("", None),
        ("These are deliberately unlabelled. No model prediction or score appears "
         "anywhere in this workbook.", "b"),
        ("", None),
        ("What to do", "h2"),
        ("One sheet per order, tabs 01..%02d. On each sheet fill the two yellow "
         "cells at the top, then move on." % n, None),
        ("The Index sheet shows which are done.", None),
        ("", None),
        ("1. CUT POINT", "h2"),
        ("The number of the FIRST sentence in which the court stops reciting the "
         "case and starts stating its own view.", None),
        ("Everything before it is the factual recital; everything from it onward "
         "is the court's reasoning.", None),
        ("Sentence numbers are 0-BASED — the first sentence of the order is 0. "
         "This matches the existing labels.", "b"),
        ("If the whole order is reasoning, enter 0. If the order never reaches "
         "reasoning, enter the sentence count (shown on the sheet).", None),
        ("If the text is too garbled to judge, enter  skip", None),
        ("", None),
        ("2. RECITES ALLEGATIONS", "h2"),
        ("yes if the order sets out what the accused is alleged to have DONE — "
         "the transaction, the inducement, the amount, the role.", None),
        ("no if it disposes of the matter without ever saying what the "
         "allegation was (settlement, limitation, a procedural ground).", None),
        ("Judge the whole order, not just the opening. skip if unreadable.", None),
        ("", None),
        ("3. Optional columns", "h2"),
        ("'allegations first appear at' — the sentence number where the "
         "allegations first appear. The model only reads the first 900 "
         "characters, so this is what shows whether that window is the problem.", None),
        ("'notes' — anything that made the call difficult.", None),
        ("", None),
        ("Definitions", "h2"),
        ("Taken from alis/segmenter.py, alis/triage.py and "
         "docs/ARCHITECTURE.md §2–3, so these labels mean the same thing as "
         "the Kerala/Karnataka ones. No written annotation protocol survives "
         "from that round; if you read a definition differently here, say so "
         "rather than splitting the difference silently.", None),
        ("", None),
        ("Worked example — NOT one of the %d orders" % n, "h2"),
    ]
    r = 1
    for text, style in rows:
        c = ws.cell(row=r, column=1, value=text)
        if style == "h1":
            c.font = Font(name=FONT, size=15, bold=True)
        elif style == "h2":
            c.font = Font(name=FONT, size=11, bold=True)
        elif style == "b":
            c.font = Font(name=FONT, size=10, bold=True)
        else:
            c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1

    # A toy order, so the expected format is visible without any real
    # document being pre-answered. The skill guidance asks for one example
    # row; the user asked for nothing pre-filled. A fabricated five-sentence
    # order satisfies both.
    r += 1
    example = [
        ("0", "The petitioner seeks quashing of FIR No. 123/2021 under Section 420 IPC."),
        ("1", "The complainant alleges that the petitioner took Rs. 4,00,000 as "
              "advance for a flat that was never allotted."),
        ("2", "It is further alleged that the allotment letter produced was forged."),
        ("3", "Heard learned counsel for the parties."),
        ("4", "In my view the dispute is purely contractual and no case of "
              "cheating is made out."),
    ]
    ws.cell(row=r, column=1, value="no.").font = Font(name=FONT, size=10, bold=True)
    ws.cell(row=r, column=2, value="sentence").font = Font(name=FONT, size=10, bold=True)
    r += 1
    for no, txt in example:
        ws.cell(row=r, column=1, value=no).font = Font(name=FONT, size=10)
        c = ws.cell(row=r, column=2, value=txt)
        c.font = Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    r += 1
    for label, val, why in [
        ("cut point", 3, "sentence 3 is the first where the court speaks in its "
                         "own voice ('Heard learned counsel'), not 4"),
        ("recites allegations", "yes", "sentences 1-2 say what was allegedly done, "
                                      "and for how much"),
        ("allegations first appear at", 1, "optional"),
    ]:
        ws.cell(row=r, column=1, value=label).font = Font(name=FONT, size=10, bold=True)
        ws.cell(row=r, column=2, value=val).font = Font(name=FONT, size=10)
        c = ws.cell(row=r, column=3, value="— " + why)
        c.font = Font(name=FONT, size=10, italic=True)
        r += 1

    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 95
    ws.column_dimensions["C"].width = 60


def _index(ws, prov: dict) -> None:
    heads = ["#", "doc_id", "year", "sentences", "cut point", "recites", "sheet"]
    for j, h in enumerate(heads, start=1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, size=10, bold=True)
        c.fill = HEAD_FILL
        c.border = Border(bottom=THIN)
    for i, d in enumerate(prov["documents"], start=1):
        q = f"'{d['sheet']}'"          # sheet names contain no spaces, but quote anyway
        row = [i, d["doc_id"], d["year"], d["n_sentences"],
               f"={q}!B4", f"={q}!B5", d["sheet"]]
        for j, v in enumerate(row, start=1):
            c = ws.cell(row=i + 1, column=j, value=v)
            c.font = Font(name=FONT, size=10)
    ws.freeze_panes = "A2"
    for col, w in zip("ABCDEFG", (5, 22, 8, 11, 11, 10, 22)):
        ws.column_dimensions[col].width = w
    note = ws.cell(row=len(prov["documents"]) + 3, column=1,
                   value="'cut point' and 'recites' mirror each order's sheet. "
                         "They stay blank until Excel opens this file and "
                         "recalculates; enter labels on the order sheets, not here.")
    note.font = Font(name=FONT, size=9, italic=True)


def _order_sheet(ws, doc: dict, sentences: list[str]) -> None:
    bold = Font(name=FONT, size=10, bold=True)
    plain = Font(name=FONT, size=10)

    # One DataValidation per sheet: openpyxl binds an instance to the sheet
    # it is added to, so a shared object lands on whichever sheet took it
    # last and the other dropdowns silently vanish.
    yes_no = DataValidation(type="list", formula1='"yes,no,skip"', allow_blank=True)
    yes_no.errorTitle, yes_no.error = "Recites allegations?", "Enter yes, no or skip."
    yes_no.promptTitle = "Recites allegations?"
    yes_no.prompt = "Does the order say what the accused allegedly did?"
    ws.add_data_validation(yes_no)

    meta = [("doc_id", doc["doc_id"]), ("year", doc["year"]),
            ("sentences", doc["n_sentences"])]
    for i, (k, v) in enumerate(meta, start=1):
        ws.cell(row=i, column=1, value=k).font = plain
        ws.cell(row=i, column=2, value=v).font = bold

    inputs = [
        ("CUT POINT  (first reasoning sentence no., 0-based)", None),
        ("RECITES ALLEGATIONS  (yes / no / skip)", None),
        ("allegations first appear at  (optional)", None),
        ("notes  (optional)", None),
    ]
    for i, (k, v) in enumerate(inputs, start=4):
        kc = ws.cell(row=i, column=1, value=k)
        kc.font = bold
        vc = ws.cell(row=i, column=2, value=v)
        vc.font = plain
        vc.fill = INPUT_FILL
        vc.border = Border(*(THIN,) * 4)
    yes_no.add(ws["B5"])

    hint = ws.cell(row=8, column=1,
                   value="Whole order is reasoning -> 0.  Never reaches reasoning "
                         f"-> {doc['n_sentences']}.  Unreadable -> skip")
    hint.font = Font(name=FONT, size=9, italic=True)

    for j, h in enumerate(("no.", "sentence"), start=1):
        c = ws.cell(row=10, column=j, value=h)
        c.font = bold
        c.fill = HEAD_FILL
        c.border = Border(bottom=THIN)
    for i, s in enumerate(sentences):
        ws.cell(row=11 + i, column=1, value=i).font = plain
        c = ws.cell(row=11 + i, column=2, value=s)
        c.font = plain
        c.alignment = Alignment(wrap_text=True, vertical="top")

    ws.freeze_panes = "A11"
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 120


# ----------------------------------------------------------------- assembly

def main(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample, prov = draw(n, seed)

    wb = Workbook()
    _readme(wb.active, n, prov)
    wb.active.title = "README"
    _index(wb.create_sheet("Index"), prov)

    oversize = []
    for doc, sents in zip(prov["documents"], sample["sentences"]):
        ws = wb.create_sheet(doc["sheet"])
        cleaned = []
        for s in sents:
            s = _clean(s)
            if len(s) > CELL_LIMIT:
                oversize.append((doc["doc_id"], len(s)))
                s = s[:CELL_LIMIT]
            cleaned.append(s)
        _order_sheet(ws, doc, cleaned)

    wb.save(OUT_XLSX)
    OUT_MANIFEST.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    ns = [d["n_sentences"] for d in prov["documents"]]
    print(f"{OUT_XLSX.relative_to(ROOT)}")
    print(f"  {n} {COURT} orders, seed {seed}, drawn from "
          f"{prov['frame']['frame_size']} eligible "
          f"({prov['frame']['coverage_of_court']:.1%} of {COURT})")
    print(f"  sentences per order: min {min(ns)}  median {int(np.median(ns))}  "
          f"max {max(ns)}  total {sum(ns)}")
    print(f"  years: {dict(sorted(pd.Series([d['year'] for d in prov['documents']]).value_counts().items()))}")
    print(f"  over the pipeline's 120-sentence cap: "
          f"{sum(1 for v in ns if v > 120)} of {n}")
    print(f"  label cells: empty. model output: none.")
    print(f"{OUT_MANIFEST.relative_to(ROOT)}")
    if oversize:
        print(f"  WARNING truncated to Excel's cell limit: {oversize}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N,
         int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SEED)
