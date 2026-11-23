"""Re-run the position-feature ablation for the reasoning segmenter.

Replicates scripts/evaluate.py section 1 exactly (GroupKFold(5) by doc_id,
TF-IDF 1-2 grams + lexical pattern hits, LogisticRegression C=2.0
class_weight=balanced, maximum-likelihood changepoint decoder per document)
and then re-runs it with position features appended.

The ablation was first run under scikit-learn 1.9.1 (31 -> 26 exact, mean
1.8 -> 2.4) and its result was recorded in prose, but the feature
definition was not, so three readings of "sentence index and relative
position" are measured here rather than one. Scaling is tested separately
because an unscaled index of 0..59 against TF-IDF values in 0..1 is a
conditioning problem, which would be a different finding from position
being uninformative.

Reads only; writes nothing -- it does not touch models/.

    python scripts/ablate_position.py [REPO_ROOT]
"""
import json, pathlib, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon
import sklearn

ROOT = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1
        else pathlib.Path(__file__).resolve().parents[1]).resolve()
sys.path.insert(0, str(ROOT))
from alis.features import lexical_features  # noqa: E402

DATA = ROOT / "data" / "labelled"
lab = pd.read_parquet(DATA / "labelled_sentences.parquet")
cuts = {k: int(v) for k, v in json.load(open(DATA / "cuts.json")).items()}

n_doc = lab.groupby("doc_id")["sentence_no"].transform("max") + 1
idx = lab["sentence_no"].to_numpy(float)
rel = idx / (n_doc.to_numpy(float) - 1)

VARIANTS = {
    "none (shipped model)":            None,
    "raw index + relative":            np.c_[idx, rel],
    "relative position only":          np.c_[rel],
    "index/50 + relative (scaled)":    np.c_[idx / 50.0, rel],
}


def rule(p):
    eps = 1e-9
    lp, l1p = np.log(p + eps), np.log(1 - p + eps)
    return int(np.argmax([l1p[:k].sum() + lp[k:].sum() for k in range(len(p) + 1)]))


def run(pos):
    rows = []
    for tr, te in GroupKFold(n_splits=5).split(lab, lab["y"], groups=lab["doc_id"]):
        trd, ted = lab.iloc[tr], lab.iloc[te]
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000,
                            sublinear_tf=True)
        Xtr = [v.fit_transform(trd["sentence"].astype(str)),
               csr_matrix(lexical_features(trd["sentence"].astype(str)))]
        Xte = [v.transform(ted["sentence"].astype(str)),
               csr_matrix(lexical_features(ted["sentence"].astype(str)))]
        if pos is not None:
            Xtr.append(csr_matrix(pos[tr]))
            Xte.append(csr_matrix(pos[te]))
        m = LogisticRegression(max_iter=4000, C=2.0,
                               class_weight="balanced").fit(hstack(Xtr), trd["y"])
        ted = ted.assign(p=m.predict_proba(hstack(Xte))[:, 1])
        for d, g in ted.groupby("doc_id"):
            g = g.sort_values("sentence_no")
            rows.append({"doc_id": d, "pred": rule(g["p"].values),
                         "true": cuts[d], "n": len(g)})
    r = pd.DataFrame(rows)
    r["err"] = (r.pred - r.true).abs()
    return r


print(f"scikit-learn {sklearn.__version__}   documents {lab.doc_id.nunique()}"
      f"   sentences {len(lab)}\n")
print(f"{'position features':30}{'exact':>7}{'w2':>5}{'w4':>5}{'mean':>7}{'>10':>5}"
      f"{'  p vs shipped':>16}")

base = None
for name, pos in VARIANTS.items():
    r = run(pos)
    if base is None:
        base, pv = r, ""
    else:
        try:
            pv = f"{wilcoxon(base['err'], r['err']).pvalue:.3f}"
        except ValueError:
            pv = "identical"
    print(f"{name:30}{(r.err==0).sum():>7}{(r.err<=2).sum():>5}{(r.err<=4).sum():>5}"
          f"{r.err.mean():>7.1f}{(r.err>10).sum():>5}{pv:>16}")

# midpoint baseline, for the floor the ablation has to clear
mid = ((base.n // 2) - base.true).abs()
print(f"\n{'midpoint baseline':30}{(mid==0).sum():>7}{(mid<=2).sum():>5}"
      f"{(mid<=4).sum():>5}{mid.mean():>7.1f}{(mid>10).sum():>5}")
