"""Score hand-labelled Delhi orders against the shipped models, per court.

    python scripts/score_delhi_labels.py [WORKBOOK]

Reads data/labelled/delhi_cutpoints_batch.xlsx (as returned by
scripts/make_delhi_labelling_batch.py, with the yellow cells filled in) and
reports the segmenter and the recital model on Delhi beside the existing
Kerala and Karnataka figures. Partial workbooks are fine: unlabelled sheets
are counted and skipped.

The comparison is not symmetric, and the output says so on every line
--------------------------------------------------------------------------
The shipped models were trained on the whole of data/labelled/, which is
Kerala and Karnataka only. So:

  * Delhi is genuinely held out. The shipped estimators have never seen
    these 40 orders, and scoring them here is an out-of-sample measurement.
  * Kerala and Karnataka are the training set. Running the shipped model
    over them measures how well it memorised them, which is not a number
    to compare Delhi against. The honest comparator is the grouped
    cross-validation in scripts/evaluate.py, so this script re-runs that
    protocol and splits its result by court.

Both are printed, each labelled with how it was obtained. The in-sample row
exists to show the size of that gap, not to be quoted.

Document length is a confound
-----------------------------
Delhi orders are much longer than the annotated Kerala/Karnataka ones
(median 41 sentences against 23). Absolute boundary error grows with
document length whatever the model does, so error as a fraction of document
length is reported next to it. Exact-match is unaffected and remains the
headline.

Sentences are read out of the workbook, never re-split
------------------------------------------------------
The annotator's cut point refers to the numbering they were shown. If this
script re-derived sentences from corpus.parquet and alis.sentences ever
changed, every label would shift silently against its document. The
workbook is therefore the authority for both the text and the numbering,
and the model is run on exactly the sentences the annotator read.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.sparse import csr_matrix, hstack
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.features import lexical_features                   # noqa: E402
from alis.segmenter import ReasoningSegmenter                # noqa: E402
from alis.triage import RecitalClassifier                    # noqa: E402

MODELS = ROOT / "models"
LABELLED = ROOT / "data" / "labelled"
DEFAULT_WB = LABELLED / "delhi_cutpoints_batch.xlsx"

#: CLAUDE.md: no rate under 20 labelled items without the unreliable flag.
MIN_FOR_RATE = 20
#: alis/triage.py threshold, and the window the recital model can see.
RECITAL_THRESHOLD = 0.45
PREVIEW_CHARS = RecitalClassifier.PREVIEW_CHARS
#: scripts/build_corpus_index.py caps the deployed pipeline here.
DEPLOYED_SENT_CAP = 120


def section(t: str) -> None:
    print(f"\n{'='*72}\n{t}\n{'='*72}")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI for a proportion. House style: every rate carries one."""
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(k: int, n: int) -> str:
    if n == 0:
        return "    n/a"
    lo, hi = wilson(k, n)
    return f"{k/n:6.1%} [{lo:.0%}-{hi:.0%}]"


# --------------------------------------------------------------- the labels

def read_workbook(path: pathlib.Path) -> tuple[list[dict], list[str], dict]:
    """Return (labelled docs, problems, progress). Sentences come from here."""
    wb = load_workbook(path, data_only=True)
    man_path = path.with_name("delhi_batch_manifest.json")
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else None
    sheets = ([d["sheet"] for d in manifest["documents"]] if manifest
              else [s for s in wb.sheetnames if s not in ("README", "Index")])

    docs, problems = [], []
    for name in sheets:
        ws = wb[name]
        # doc_id is B1. It was read from B2 for a while, which is the year:
        # nothing validated it, so the mistake only surfaced when a returned
        # workbook was checked against the manifest.
        doc_id = ws["B1"].value
        n_claimed = ws["B3"].value
        sents, i = [], 11
        while True:
            no, txt = ws.cell(row=i, column=1).value, ws.cell(row=i, column=2).value
            if no is None or txt is None:
                break
            sents.append(str(txt))
            i += 1
        if n_claimed is not None and len(sents) != n_claimed:
            problems.append(f"{name}: sheet says {n_claimed} sentences, found {len(sents)}")

        cut_raw, rec_raw = ws["B4"].value, ws["B5"].value
        first_raw, note = ws["B6"].value, ws["B7"].value

        # The two labels are scored independently. They are two different
        # judgements over the same document and the batch is labelled in
        # sittings, so a sheet carrying one of them is usable for that one.
        # Requiring both discarded a completed recital pass outright.
        def _blank(v):
            return v is None or str(v).strip() == ""

        def _skip(v):
            return str(v).strip().lower() == "skip"

        cut = None
        if not _blank(cut_raw) and not _skip(cut_raw):
            try:
                c = int(str(cut_raw).strip())
            except (TypeError, ValueError):
                problems.append(f"{name}: cut point {cut_raw!r} is not a whole number")
            else:
                if 0 <= c <= len(sents):
                    cut = c
                else:
                    problems.append(f"{name}: cut point {c} outside 0..{len(sents)}")

        recites = None
        if not _blank(rec_raw) and not _skip(rec_raw):
            r = str(rec_raw).strip().lower()
            if r in ("yes", "no"):
                recites = r == "yes"
            else:
                problems.append(f"{name}: recites {rec_raw!r} is not yes/no/skip")

        first = None
        if not _blank(first_raw):
            try:
                first = int(str(first_raw).strip())
            except (TypeError, ValueError):
                problems.append(f"{name}: 'allegations first appear at' "
                                f"{first_raw!r} is not a whole number")

        docs.append({"sheet": name, "doc_id": doc_id, "sentences": sents,
                     "n": len(sents), "cut": cut, "recites": recites,
                     "first_alleg": first, "note": note,
                     "cut_skipped": _skip(cut_raw),
                     "recites_skipped": _skip(rec_raw)})

    return docs, problems, {
        "total": len(sheets),
        "cut_labelled": sum(1 for d in docs if d["cut"] is not None),
        "cut_skipped": sum(1 for d in docs if d["cut_skipped"]),
        "recites_labelled": sum(1 for d in docs if d["recites"] is not None),
        "recites_skipped": sum(1 for d in docs if d["recites_skipped"]),
    }


# ------------------------------------------------- the existing two courts

def crossval_cutpoints() -> pd.DataFrame:
    """evaluate.py section 1, kept per document so it can be split by court.

    Same protocol deliberately: GroupKFold(5) on doc_id, same vectoriser,
    same estimator settings, same changepoint decoder. If this drifts from
    evaluate.py the comparison stops meaning anything.
    """
    lab = pd.read_parquet(LABELLED / "labelled_sentences.parquet")
    cuts = {k: int(v) for k, v in json.load(open(LABELLED / "cuts.json")).items()}

    def decode(p):
        eps = 1e-9
        lp, l1p = np.log(p + eps), np.log(1 - p + eps)
        return int(np.argmax([l1p[:k].sum() + lp[k:].sum() for k in range(len(p) + 1)]))

    rows = []
    for tr, te in GroupKFold(n_splits=5).split(lab, lab["y"], groups=lab["doc_id"]):
        trd, ted = lab.iloc[tr], lab.iloc[te]
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                            sublinear_tf=True)
        Xtr = hstack([v.fit_transform(trd["sentence"].astype(str)),
                      csr_matrix(lexical_features(trd["sentence"].astype(str)))])
        Xte = hstack([v.transform(ted["sentence"].astype(str)),
                      csr_matrix(lexical_features(ted["sentence"].astype(str)))])
        m = LogisticRegression(max_iter=4000, C=2.0,
                               class_weight="balanced").fit(Xtr, trd["y"])
        ted = ted.assign(p=m.predict_proba(Xte)[:, 1])
        for d, g in ted.groupby("doc_id"):
            g = g.sort_values("sentence_no")
            rows.append({"doc_id": d, "court": g["court"].iloc[0],
                         "pred": decode(g["p"].values), "true": cuts[d],
                         "n": len(g)})
    r = pd.DataFrame(rows)
    r["err"] = (r.pred - r.true).abs()
    r["rel"] = r.err / r.n
    r["mid"] = ((r.n // 2) - r.true).abs()
    return r


def insample_cutpoints() -> pd.DataFrame:
    """The shipped segmenter over its own training documents."""
    seg = ReasoningSegmenter(MODELS / "segmenter.joblib")
    lab = pd.read_parquet(LABELLED / "labelled_sentences.parquet")
    cuts = {k: int(v) for k, v in json.load(open(LABELLED / "cuts.json")).items()}
    rows = []
    for d, g in lab.groupby("doc_id"):
        g = g.sort_values("sentence_no")
        sents = g["sentence"].astype(str).tolist()
        rows.append({"doc_id": d, "court": g["court"].iloc[0],
                     "pred": seg.segment(sents).boundary,
                     "true": cuts[d], "n": len(sents)})
    r = pd.DataFrame(rows)
    r["err"] = (r.pred - r.true).abs()
    r["rel"] = r.err / r.n
    return r


def crossval_recital() -> pd.DataFrame:
    """evaluate.py section 3, kept per row so it can be split by court."""
    tri = pd.read_csv(LABELLED / "triage_labels.csv")
    y = tri["label"].values
    oof = np.zeros(len(tri))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000,
                            sublinear_tf=True)
        m = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(
            v.fit_transform(tri["preview"].iloc[tr]), y[tr])
        oof[te] = m.predict_proba(v.transform(tri["preview"].iloc[te]))[:, 1]
    return tri.assign(score=oof)


# ------------------------------------------------------------------ report

CUT_HEAD = (f"{'court':<11}{'n':>4}{'exact':>7}{'w2':>5}{'w4':>5}"
            f"{'mean':>7}{'rel':>7}{'>10':>5}   evaluation")


def cut_row(name: str, err: pd.Series, rel: pd.Series, how: str) -> str:
    n = len(err)
    return (f"{name:<11}{n:>4}{(err==0).sum():>7}{(err<=2).sum():>5}"
            f"{(err<=4).sum():>5}{err.mean():>7.1f}{rel.mean():>7.2f}"
            f"{(err>10).sum():>5}   {how}")


def main(path: pathlib.Path) -> None:
    docs, problems, prog = read_workbook(path)

    section("0. WORKBOOK")
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path          # a copy scored from outside the repo
    print(f"{shown}")
    print(f"  sheets {prog['total']}")
    print(f"  cut point : {prog['cut_labelled']:>3} labelled, "
          f"{prog['cut_skipped']} skipped, "
          f"{prog['total']-prog['cut_labelled']-prog['cut_skipped']} blank")
    print(f"  recital   : {prog['recites_labelled']:>3} labelled, "
          f"{prog['recites_skipped']} skipped, "
          f"{prog['total']-prog['recites_labelled']-prog['recites_skipped']} blank")
    if problems:
        print("\n  problems (these sheets are excluded):")
        for p in problems:
            print(f"    - {p}")
    cut_docs = [d for d in docs if d["cut"] is not None]
    rec_docs = [d for d in docs if d["recites"] is not None]
    if not cut_docs and not rec_docs:
        print("")
        print("Nothing labelled yet. Fill the yellow cells and re-run.")
        return
    for what, n in (("cut point", len(cut_docs)), ("recital", len(rec_docs))):
        if 0 < n < MIN_FOR_RATE:
            print("")
            print(f"  *** UNRELIABLE: {n} {what} labels is below the "
                  f"{MIN_FOR_RATE}-item floor this project applies to any "
                  f"rate. Printed for progress only. ***")

    # -------------------------------------------------- segmentation
    section("1. REASONING-BOUNDARY DETECTION, BY COURT")
    if not cut_docs:
        print("No cut points labelled yet; nothing to score here. The")
        print("recital pass below is scored independently.")
    seg = ReasoningSegmenter(MODELS / "segmenter.joblib") if cut_docs else None
    rows = []
    for d in cut_docs:
        pred = seg.segment(d["sentences"]).boundary
        rows.append({"doc_id": d["doc_id"], "pred": pred, "true": d["cut"],
                     "n": d["n"]})
    if cut_docs:
        dl = pd.DataFrame(rows)
        dl["err"] = (dl.pred - dl.true).abs()
        dl["rel"] = dl.err / dl.n
        dl["mid"] = ((dl.n // 2) - dl.true).abs()

        cv = crossval_cutpoints()
        ins = insample_cutpoints()

        print(CUT_HEAD)
        print(cut_row("Delhi", dl.err, dl.rel, "HELD OUT, shipped model"))
        for court in sorted(cv.court.unique()):
            g = cv[cv.court == court]
            print(cut_row(court, g.err, g.rel, "grouped CV (as evaluate.py)"))
        print(cut_row("KL+KA all", cv.err, cv.rel, "grouped CV (as evaluate.py)"))
        print()
        for court in sorted(ins.court.unique()):
            g = ins[ins.court == court]
            print(cut_row(court, g.err, g.rel, "in-sample, do not quote"))
        print(f"\n{'Delhi midpoint':<11}{len(dl):>4}{(dl['mid']==0).sum():>7}"
              f"{(dl['mid']<=2).sum():>5}{(dl['mid']<=4).sum():>5}"
              f"{dl['mid'].mean():>7.1f}{(dl['mid']/dl.n).mean():>7.2f}"
              f"{(dl['mid']>10).sum():>5}   baseline on the same documents")

        print("\n  'rel' is mean |pred-true| / document length. Delhi documents are "
              "longer\n  (median %d sentences against %d for the annotated set), so "
              "absolute\n  error is not comparable across courts and 'rel' is."
              % (int(dl.n.median()), int(cv.n.median())))
        if len(dl) >= 10:
            try:
                p = wilcoxon(dl["mid"], dl["err"]).pvalue
                print(f"\n  Delhi, model vs midpoint baseline: Wilcoxon p = {p:.4f}")
            except ValueError as e:
                print(f"\n  Delhi, model vs midpoint: Wilcoxon not computable ({e})")

        beyond = dl[dl.true > DEPLOYED_SENT_CAP]
        print(f"\n  true cut beyond the deployed {DEPLOYED_SENT_CAP}-sentence cap: "
              f"{len(beyond)} of {len(dl)}"
              + ("  <- unreachable in production" if len(beyond) else ""))
    else:
        cv = crossval_cutpoints()
        print(CUT_HEAD)
        for court in sorted(cv.court.unique()):
            g = cv[cv.court == court]
            print(cut_row(court, g.err, g.rel, "grouped CV (as evaluate.py)"))
        print(cut_row("KL+KA all", cv.err, cv.rel, "grouped CV (as evaluate.py)"))
        print("")
        print("  Kerala and Karnataka shown for the comparison Delhi will")
        print("  be read against once its cut points are labelled.")

    # -------------------------------------------------- recital
    section("2. RECITAL DETECTION, BY COURT")
    tri = RecitalClassifier(MODELS / "triage.joblib")
    y = np.array([d["recites"] for d in rec_docs], dtype=int)
    s = np.array([tri.score(" ".join(d["sentences"])) for d in rec_docs])
    yhat = (s >= RECITAL_THRESHOLD).astype(int)

    cvr = crossval_recital()
    print(f"{'court':<11}{'n':>4}   {'recites (human, 95% CI)':<24}"
          f"{'AUC':>6}{'acc':>7}{'prec':>7}{'rec':>7}   evaluation")

    def rec_row(name, n, k, auc, acc, prec, rec, how):
        f = lambda v: f"{v:>6.3f}" if v == v else "   n/a"      # noqa: E731
        print(f"{name:<11}{n:>4}   {pct(k, n):<24}{f(auc)}{f(acc):>7}"
              f"{f(prec):>7}{f(rec):>7}   {how}")

    tp = int(((yhat == 1) & (y == 1)).sum())
    auc = (roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan"))
    rec_row("Delhi", len(y), int(y.sum()), auc, (yhat == y).mean(),
            tp / yhat.sum() if yhat.sum() else float("nan"),
            tp / y.sum() if y.sum() else float("nan"),
            "HELD OUT, shipped model")
    for court in sorted(cvr.court.unique()):
        g = cvr[cvr.court == court]
        gy, gs = g.label.values, g.score.values
        gh = (gs >= RECITAL_THRESHOLD).astype(int)
        gtp = int(((gh == 1) & (gy == 1)).sum())
        rec_row(court, len(g), int(gy.sum()),
                roc_auc_score(gy, gs) if 0 < gy.sum() < len(gy) else float("nan"),
                (gh == gy).mean(),
                gtp / gh.sum() if gh.sum() else float("nan"),
                gtp / gy.sum() if gy.sum() else float("nan"),
                "CV (as evaluate.py)")
    gy, gs = cvr.label.values, cvr.score.values
    gh = (gs >= RECITAL_THRESHOLD).astype(int)
    gtp = int(((gh == 1) & (gy == 1)).sum())
    rec_row("KL+KA all", len(cvr), int(gy.sum()), roc_auc_score(gy, gs),
            (gh == gy).mean(), gtp / gh.sum() if gh.sum() else float("nan"),
            gtp / gy.sum() if gy.sum() else float("nan"), "CV (as evaluate.py)")

    if not (0 < y.sum() < len(y)):
        print("\n  AUC undefined for Delhi: the labels are all one class so far.")

    # The screen the corpus is actually filtered with, which is what the
    # 53.9% in CLAUDE.md refers to. Human rate vs model rate on the same
    # documents is the number that gap needs.
    print(f"\n  model's own screen on these Delhi orders: "
          f"{pct(int(yhat.sum()), len(yhat))} pass at threshold "
          f"{RECITAL_THRESHOLD}")
    print(f"  annotator says recites:                 {pct(int(y.sum()), len(y))}")
    print(f"  corpus-wide screen (CLAUDE.md):          53.9% of all 2,692")

    # Does the 900-character window explain the disagreements?
    fn = [d for d, yy, hh in zip(docs, y, yhat) if yy == 1 and hh == 0]
    if fn:
        print(f"\n  missed recitals (annotator yes, model no): {len(fn)}")
        known = [d for d in fn if d["first_alleg"] is not None]
        if known:
            late = 0
            for d in known:
                head = " ".join(d["sentences"])[:PREVIEW_CHARS]
                upto = " ".join(d["sentences"][:d["first_alleg"] + 1])
                if len(upto) > len(head):
                    late += 1
            print(f"    of the {len(known)} with 'allegations first appear at' "
                  f"filled in, {late} have their first allegation beyond the "
                  f"model's {PREVIEW_CHARS}-character window")
        else:
            print("    fill 'allegations first appear at' on those sheets to "
                  "test whether the 900-character window is the cause")

    section("3. WHAT THIS DOES AND DOES NOT SHOW")
    print("The Delhi rows are out-of-sample; the Kerala and Karnataka CV rows")
    print("are the comparable figures. The in-sample rows are diagnostic only.")
    print(f"Delhi n={max(len(cut_docs), len(rec_docs))} gives wide intervals: "
          f"read the CIs, not the")
    print("point estimates, and do not restate a Delhi rate without its")
    print("denominator.")
    print("The recital labels here were made from the whole order; the model")
    print(f"sees only the first {PREVIEW_CHARS} characters, so a disagreement may be")
    print("a window problem rather than a modelling one.")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_WB)
