"""Train and persist the ALIS component models.

    python scripts/train_models.py [LABELLED_DATA_DIR]

Writes models/segmenter.joblib and models/triage.joblib.

This script trains models only. The retrieval corpus and its embeddings are
built by scripts/build_corpus_index.py -- deliberately separated, because an
earlier version built both here at module level, and evaluate.py's import of
the shared feature helpers silently re-ran it and overwrote the corpus.
All code below is inside main(); importing this module has no side effects.
"""
from __future__ import annotations
import pathlib, sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.features import LEXICAL_PATTERNS, lexical_features  # noqa: E402

MODELS = ROOT / "models"


def main(raw_dir: str | pathlib.Path) -> None:
    raw = pathlib.Path(raw_dir)
    MODELS.mkdir(exist_ok=True)

    # ---------------- reasoning-boundary segmenter ----------------
    lab = pd.read_parquet(raw / "labelled_sentences.parquet")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                          sublinear_tf=True)
    X = hstack([vec.fit_transform(lab["sentence"].astype(str)),
                csr_matrix(lexical_features(lab["sentence"].astype(str)))])
    seg = LogisticRegression(max_iter=4000, C=2.0,
                             class_weight="balanced").fit(X, lab["y"])
    joblib.dump({"vectorizer": vec, "classifier": seg,
                 "patterns": LEXICAL_PATTERNS}, MODELS / "segmenter.joblib")
    print(f"segmenter   trained on {lab['doc_id'].nunique()} documents / "
          f"{len(lab)} sentences")

    # ---------------- recital triage ----------------
    tri_path = raw / "triage_labels.csv"
    if tri_path.exists():
        tri = pd.read_csv(tri_path)
    else:
        tri = pd.read_excel(raw / "triage_ans.xlsx", sheet_name="orders")

    # label column: in-repo CSV uses `label`; the annotation workbook used Y/N
    if "label" in tri.columns:
        tri["y"] = pd.to_numeric(tri["label"], errors="coerce").fillna(0).astype(int)
    elif "ANSWER_Y_or_N" in tri.columns:
        tri["y"] = (tri["ANSWER_Y_or_N"].astype(str).str.strip().str.upper()
                    == "Y").astype(int)
    elif "y" not in tri.columns:
        raise KeyError(f"no label column in {tri_path}: {list(tri.columns)}")

    textcol = next((c for c in ("preview", "preview_of_order", "text")
                    if c in tri.columns), None)
    if textcol is None:
        raise KeyError(f"no text column in {tri_path}: {list(tri.columns)}")
    tvec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000,
                           sublinear_tf=True)
    Xt = tvec.fit_transform(tri[textcol].astype(str))
    tclf = LogisticRegression(max_iter=3000, C=1.0,
                              class_weight="balanced").fit(Xt, tri["y"])
    joblib.dump({"vectorizer": tvec, "classifier": tclf},
                MODELS / "triage.joblib")
    print(f"triage      trained on {len(tri)} orders ({int(tri['y'].sum())} positive)")

    print(f"\nartefacts written to {MODELS}")
    print("next: python scripts/build_corpus_index.py <corpus.parquet>")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "labelled")
