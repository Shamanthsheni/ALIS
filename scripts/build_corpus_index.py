"""Build the repo's corpus artefacts from the ALIS corpus v2 parquet.

Produces, under data/corpus/:
  corpus.parquet    all cases + outcome labels, for base-rate statistics
  index.csv         Excel-safe index (no judgment text, no truncation)
  judgments/*.txt   one full judgment per case, nothing truncated
  cases.json        retrieval index: cases whose order recites the allegations
and under models/:
  corpus_embeddings.npy   InLegalBERT facts-span vectors, aligned to cases.json

Run:  python scripts/build_corpus_index.py /path/to/alis_corpus_v2.parquet
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.sentences import split, strip_cause_title          # noqa: E402
from alis.segmenter import ReasoningSegmenter                # noqa: E402
from alis.triage import RecitalClassifier                    # noqa: E402

CORPUS = ROOT / "data" / "corpus"
JUDG = CORPUS / "judgments"
MODELS = ROOT / "models"

RECITAL_MIN = 0.45
CUT_MIN, CUT_MAX = 3, 45
MIN_SENTS = 8
MAX_SENTS = 50
MAX_SENT_CHARS = 600


def _build_tfidf_index(facts: list[str]) -> None:
    """A torch-free retrieval index over the same facts spans.

    Lets the tool run, and be demonstrated, without a ~2 GB torch install.
    Justified by measurement: InLegalBERT gave no significant gain over
    TF-IDF on the segmentation task (p = 0.54-0.64).
    """
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000,
                          sublinear_tf=True, stop_words="english")
    M = normalize(vec.fit_transform(facts))
    rng = np.random.default_rng(0)
    idx = rng.choice(M.shape[0], min(600, M.shape[0]), replace=False)
    S = (M[idx] @ M[idx].T).toarray()
    iu = np.triu_indices(len(idx), 1)
    joblib.dump({"vectorizer": vec, "matrix": M, "background": np.sort(S[iu])},
                MODELS / "tfidf_retrieval.joblib")
    print(f"tfidf index {M.shape} -> models/tfidf_retrieval.joblib")


def main(src: str) -> None:
    df = pd.read_parquet(src)
    print(f"source corpus: {len(df)} cases")
    CORPUS.mkdir(parents=True, exist_ok=True)
    JUDG.mkdir(parents=True, exist_ok=True)

    seg = ReasoningSegmenter(MODELS / "segmenter.joblib")
    tri = RecitalClassifier(MODELS / "triage.joblib")

    # ---- full judgments as text files, nothing truncated ----
    for r in df.itertuples():
        (JUDG / f"{r.case_id}.txt").write_text(r.full_text, encoding="utf-8")
    print(f"wrote {len(df)} judgments to data/corpus/judgments/")

    # ---- Excel-safe index + base-rate parquet ----
    meta_cols = [c for c in df.columns if c != "full_text"]
    df[meta_cols].to_csv(CORPUS / "index.csv", index=False)
    df.to_parquet(CORPUS / "corpus.parquet", index=False)

    # ---- retrieval index ----
    rows, kept = [], []
    for r in df.itertuples():
        sents = split(strip_cause_title(r.full_text), max_sentences=120)
        if len(sents) < MIN_SENTS:
            continue
        s = seg.segment(sents)
        recital = tri.score(" ".join(sents[: s.boundary] if s.boundary else sents[:12]))
        if recital <= RECITAL_MIN or not (CUT_MIN <= s.boundary <= CUT_MAX):
            continue
        trimmed = [x[:MAX_SENT_CHARS] for x in sents][:MAX_SENTS]
        cut = min(s.boundary, len(trimmed))
        if cut < CUT_MIN:
            continue
        rows.append(dict(id=r.cnr, case_id=r.case_id, title=r.title,
                         court=r.court_name, year=int(r.year),
                         disposal=r.disposal_nature or "",
                         outcome=r.outcome_label, outcome_source=r.outcome_source,
                         settlement_linked=bool(r.settlement_linked),
                         s3_pdf_key=r.s3_pdf_key,
                         sents=trimmed, cut=int(cut),
                         recital=round(float(recital), 3),
                         cut_confidence=round(float(s.confidence), 3)))
        kept.append(" ".join(trimmed[:cut]))

    print(f"retrieval-eligible: {len(rows)} of {len(df)} "
          f"({len(rows)/len(df):.1%} recite the allegations)")

    # ---- embed facts spans ----
    from alis.embedder import try_load
    emb = try_load()
    if emb is None:
        raise SystemExit("InLegalBERT unavailable; cannot build retrieval index")
    vecs = []
    B = 16
    for i in range(0, len(kept), B):
        vecs.append(emb.encode(kept[i:i + B]))
        if (i // B) % 10 == 0:
            print(f"  embedded {min(i+B, len(kept))}/{len(kept)}", flush=True)
    E = np.vstack(vecs).astype(np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    json.dump(rows, open(CORPUS / "cases.json", "w"))
    np.save(MODELS / "corpus_embeddings.npy", E)
    print(f"cases.json {len(rows)} cases, embeddings {E.shape}")

    _build_tfidf_index(kept)

    # ---- base rates, for the vulnerability engine ----
    lab = df[df.outcome_label != "unclear"]
    stats = {
        "corpus_total": int(len(df)),
        "labelled": int(len(lab)),
        "retrieval_indexed": int(len(rows)),
        "by_court": {k: int(v) for k, v in df.court_name.value_counts().items()},
        "allow_rate_court_recorded": {
            k: round(float((g.outcome_label == "allowed").mean()), 4)
            for k, g in df[df.outcome_source == "court_recorded"].groupby("court_name")},
        "allow_rate_all_labelled": {
            k: round(float((g.outcome_label == "allowed").mean()), 4)
            for k, g in lab.groupby("court_name")},
    }
    json.dump(stats, open(CORPUS / "base_rates.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    # defaults to the corpus shipped in the repo, so a fresh clone rebuilds
    default = CORPUS / "corpus.parquet"
    main(sys.argv[1] if len(sys.argv) > 1 else default)
