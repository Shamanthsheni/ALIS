"""Measure the sentence caps on the live-case paths. Measures only.

    python scripts/ablate_livecase_cap.py [--caps 80,120]

Reads only; changes no default. Run it before touching any of the three
constants below, and record what it says rather than re-deriving it.

THREE DIFFERENT CAPS, ON THREE DIFFERENT PATHS

This started as "alis/pipeline.py splits at 80 sentences, and that is what a
lawyer's own case file hits". It is not, and the distinction matters because
only one of the three caps is on the path a lawyer actually uses:

  alis/pipeline.py:117   max_sentences=80   Pipeline.analyse_text, serving
                         POST /api/analyse/text -- the PASTE-TEXT path. Text
                         pasted into the box is cut at 80 sentences before
                         the segmenter ever sees it.

  alis/ingest.py:389     no cap             ingest_case_file -> sent.split(blob)
                         with no max_sentences. An uploaded FIR, complaint or
                         chargesheet is ingested WHOLE. POST
                         /api/analyse/casefile goes here.

  alis/livecase.py:369   texts[:120]        LiveCaseAnalyser._model_points.
                         The case record is ingested whole, then only its
                         first 120 sentences are numbered into the prompt
                         that asks the model for each side's strongest
                         points. This is the real cap on the case-file path,
                         and it is silent: nothing tells the user that the
                         model drafted its points from a prefix.

Marker matching and retrieval read case.sentences, which is uncapped, so a
long chargesheet is fully searched and fully marker-matched. It is the
model-drafted points, and only those, that see a prefix.

WHAT IS MEASURED, AND THE PROXY IT RESTS ON

There is no corpus of lawyers' case files, so document length is measured on
the 2,692 corpus judgments as a proxy, exactly as the request framed it.
Treat the numbers as indicative of order of magnitude, not as a measurement
of FIRs: this is the same substitution CLAUDE.md honest gap 2 warns about,
since a live FIR is a different document at a different stage, and a
chargesheet with annexures is longer again. The specimen case file is
measured directly, for one real data point on the actual path.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.sentences import split, strip_cause_title              # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "corpus.parquet"
FIXTURES = ROOT / "tests" / "fixtures"

PASTE_CAP = 80           # alis/pipeline.py:117
PROMPT_CAP = 120         # alis/livecase.py:369


def main(caps: list[int]) -> None:
    df = pd.read_parquet(CORPUS)
    n = np.array([len(split(strip_cause_title(t))) for t in df["full_text"]])

    print("=" * 72)
    print(f"DOCUMENT LENGTH, PROXIED BY {len(n)} CORPUS JUDGMENTS")
    print("=" * 72)
    print(f"sentences per document: median {np.median(n):.0f}  "
          f"p75 {np.percentile(n, 75):.0f}  p90 {np.percentile(n, 90):.0f}  "
          f"p95 {np.percentile(n, 95):.0f}  max {n.max()}")
    print(f"\n{'court':<12}{'n':>6}{'median':>8}{'p90':>7}{'max':>7}" +
          "".join(f"{'>'+str(c):>9}" for c in caps))
    for court in sorted(df["court_name"].unique()):
        m = n[(df["court_name"] == court).to_numpy()]
        print(f"{court:<12}{len(m):>6}{np.median(m):>8.0f}"
              f"{np.percentile(m, 90):>7.0f}{m.max():>7}" +
              "".join(f"{(m > c).mean():>8.0%} " for c in caps))
    print(f"{'all':<12}{len(n):>6}{np.median(n):>8.0f}"
          f"{np.percentile(n, 90):>7.0f}{n.max():>7}" +
          "".join(f"{(n > c).mean():>8.0%} " for c in caps))

    print("\n" + "=" * 72)
    print("WHAT EACH CAP WOULD DISCARD")
    print("=" * 72)
    for c in caps:
        over = n[n > c]
        if not len(over):
            print(f"cap {c:>4}: nothing exceeds it")
            continue
        lost = 1 - c / over
        which = ("alis/pipeline.py, the paste-text path" if c == PASTE_CAP
                 else "alis/livecase.py, the model-points prompt"
                 if c == PROMPT_CAP else "")
        print(f"cap {c:>4}: {len(over):>5} of {len(n)} documents "
              f"({len(over)/len(n):.0%}) exceed it   {which}")
        print(f"          of those, the median loses {np.median(lost):.0%} of "
              f"its sentences, the worst {lost.max():.0%}")

    print("\n" + "=" * 72)
    print("THE SPECIMEN CASE FILE, MEASURED ON THE REAL PATH")
    print("=" * 72)
    paths = [FIXTURES / "specimen_fir.pdf",
             FIXTURES / "specimen_chargesheet.pdf"]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"not built ({', '.join(missing)}); "
              f"run scripts/make_specimen_case.py")
    else:
        from alis.ingest import ingest_case_file
        case = ingest_case_file(paths)
        total = len(case.sentences)
        print(f"{len(paths)} documents -> {total} sentences, ingested uncapped")
        for d in case.documents:
            print(f"  {d.filename:<34}{len(d.sentences):>4} sentences")
        for c in caps:
            verdict = ("fits" if total <= c
                       else f"TRUNCATED, loses {total-c} sentences "
                            f"({1-c/total:.0%})")
            print(f"  against cap {c:>4}: {verdict}")
        print("\nThe specimen is deliberately short: it is a demonstration "
              "file, not\nevidence about real chargesheet length. It cannot "
              "tell you whether the\ncaps bind in practice -- only that they "
              "do not bind on the demo.")

    print("\n" + "=" * 72)
    print("READING THIS")
    print("=" * 72)
    print("The paste-text cap of 80 is the one a user hits by pasting a long")
    print("order into the box, and it silently drops the tail before")
    print("segmentation, so a boundary past sentence 80 cannot be found at all.")
    print("The case-file path ingests everything; its 120-sentence cap applies")
    print("only to the model-points prompt, so markers and retrieval are")
    print("unaffected and the drafted points are built from a prefix.")
    print("Neither cap is announced to the user. If one is kept, the honest")
    print("minimum is a note on the result saying the document was truncated,")
    print("which is what this project does everywhere else it cannot see")
    print("something.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--caps", default=f"{PASTE_CAP},{PROMPT_CAP}")
    a = p.parse_args()
    main([int(c) for c in a.caps.split(",")])
