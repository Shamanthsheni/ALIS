"""Regenerate every reported number from the labelled data.

    python scripts/evaluate.py [DATA_DIR]

Reproduces the segmentation comparison, the recital-detection comparison
and the inter-annotator agreement. Nothing in the write-up should be
quoted from anywhere but this script's output.
"""
import json, pathlib, re, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, cohen_kappa_score
from scipy.sparse import hstack, csr_matrix
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "labelled"
sys.path.insert(0, str(ROOT))
from alis.features import LEXICAL_PATTERNS, lexical_features  # noqa: E402

def rule(p):          # changepoint decoder
    eps = 1e-9
    lp, l1p = np.log(p + eps), np.log(1 - p + eps)
    return int(np.argmax([l1p[:k].sum() + lp[k:].sum() for k in range(len(p) + 1)]))

def section(t): print(f"\n{'='*64}\n{t}\n{'='*64}")


# ------------------------------------------- recital heuristic baseline
#
# docs/ARCHITECTURE.md described this baseline as "a lexical heuristic over
# allegation verbs, monetary amounts and party mentions" scoring ROC-AUC
# 0.616, but no script computed it and the definition was never recorded,
# so the figure could not be regenerated like every other number here.
#
# The definition below is a reconstruction from that sentence: count the
# matches of the three families named, and sum them. It does NOT reproduce
# 0.616 (see the measured value in section 3). Eight readings of the same
# sentence were tried and they span 0.500 to 0.688, with 0.616 inside that
# range but matched by none, so 0.616 is best treated as lost rather than
# confirmed or refuted. Do not tune these patterns to recover it -- a
# baseline fitted to a remembered number measures nothing.
#
# What the baseline is for survives the uncertainty: it shows that the
# recital property is not reducible to a marker list, and the gap to the
# supervised model is large under every reading tried.
HEURISTIC_PATTERNS = {
    "allegation verbs": r"cheat|induc|dishonest|misrepresent|defraud|fraudulent"
                        r"|siphon|misappropriat|forg|allege",
    "monetary amounts": r"(?:Rs\.?|INR|₹)\s*[\d,]+|\b\d+(?:,\d+)+\b|\blakh|\bcrore",
    "party mentions":   r"complainant|accused|petitioner|respondent|de\s*facto",
}


def heuristic_recital_score(previews) -> np.ndarray:
    """Total lexical hits across the three families, one score per preview."""
    s = pd.Series(list(previews)).astype(str)
    return sum(s.str.count(p, flags=re.I).values.astype(float)
               for p in HEURISTIC_PATTERNS.values())


def auc_ci(y, s, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Stratified bootstrap CI for ROC-AUC. House style: figures carry one.

    n=150 with 30 positives is small enough that the point estimate alone
    invites over-reading, which is the whole reason this interval is here.
    """
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        out.append(roc_auc_score(y[idx], s[idx]))
    return tuple(np.percentile(out, [2.5, 97.5]))

# ---------------------------------------------------------------- segmentation
section("1. REASONING-BOUNDARY DETECTION")
lab = pd.read_parquet(DATA / "labelled_sentences.parquet")
cuts = {k: int(v) for k, v in json.load(open(DATA / "cuts.json")).items()}
rows = []
for tr, te in GroupKFold(n_splits=5).split(lab, lab["y"], groups=lab["doc_id"]):
    trd, ted = lab.iloc[tr], lab.iloc[te]
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    Xtr = hstack([v.fit_transform(trd["sentence"].astype(str)),
                  csr_matrix(lexical_features(trd["sentence"].astype(str)))])
    Xte = hstack([v.transform(ted["sentence"].astype(str)),
                  csr_matrix(lexical_features(ted["sentence"].astype(str)))])
    m = LogisticRegression(max_iter=4000, C=2.0, class_weight="balanced").fit(Xtr, trd["y"])
    ted = ted.assign(p=m.predict_proba(Xte)[:, 1])
    for d, g in ted.groupby("doc_id"):
        g = g.sort_values("sentence_no")
        rows.append({"doc_id": d, "batch": int(g["batch"].iloc[0]),
                     "pred": rule(g["p"].values), "true": cuts[d], "n": len(g)})
r = pd.DataFrame(rows)
r["err"] = (r.pred - r.true).abs()
r["mid"] = ((r.n // 2) - r.true).abs()
print(f"documents {len(r)}, sentences {len(lab)}\n")
print(f"{'method':22}{'exact':>7}{'w2':>5}{'w4':>5}{'mean':>7}{'>10':>5}")
for name, col in [("midpoint baseline", "mid"), ("model + changepoint", "err")]:
    print(f"{name:22}{(r[col]==0).sum():>7}{(r[col]<=2).sum():>5}"
          f"{(r[col]<=4).sum():>5}{r[col].mean():>7.1f}{(r[col]>10).sum():>5}")
p = wilcoxon(r["mid"], r["err"]).pvalue
print(f"\nmodel vs midpoint: Wilcoxon p = {p:.4f}")
for b in sorted(r.batch.unique()):
    s = r[r.batch == b]
    print(f"  batch {b} (n={len(s)}): exact {(s.err==0).sum()}, mean {s.err.mean():.2f}")

# ------------------------------------------------------------------- agreement
section("2. INTER-ANNOTATOR AGREEMENT")
a2 = json.load(open(DATA / "agreement_second_annotator.json"))
common = [d for d in a2 if d in cuts]
diff = np.array([a2[d] - cuts[d] for d in common])
pairs = []
nmap = lab.groupby("doc_id")["sentence_no"].max().to_dict()
for d in common:
    for s in range(nmap[d] + 1):
        pairs.append((int(s >= cuts[d]), int(s >= a2[d])))
y1, y2 = zip(*pairs)
print(f"documents double-annotated : {len(common)}")
print(f"sentence-level Cohen's kappa: {cohen_kappa_score(y1, y2):.3f}  (n={len(pairs)} sentences)")
print(f"raw sentence agreement      : {np.mean(np.array(y1)==np.array(y2)):.3f}")
print(f"exact boundary agreement    : {(diff==0).sum()}/{len(common)}")
print(f"within one sentence         : {(abs(diff)<=1).sum()}/{len(common)}")
print(f"mean absolute difference    : {abs(diff).mean():.2f} sentences")
print(f"mean signed difference      : {diff.mean():+.2f} (positive = annotator 2 later)")

# -------------------------------------------------------------------- recital
section("3. RECITAL DETECTION")
tri = pd.read_csv(DATA / "triage_labels.csv")
y = tri["label"].values
oof = np.zeros(len(tri))
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(tri, y):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)
    m = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(
        v.fit_transform(tri["preview"].iloc[tr]), y[tr])
    oof[te] = m.predict_proba(v.transform(tri["preview"].iloc[te]))[:, 1]
print(f"orders {len(tri)}, positive {y.sum()} ({y.mean():.0%})\n")
hs = heuristic_recital_score(tri["preview"])
hlo, hhi = auc_ci(y, hs)
mlo, mhi = auc_ci(y, oof)
print(f"{'method':<20}{'ROC-AUC':>9}{'95% CI':>16}{'avg precision':>15}")
print(f"{'lexical heuristic':<20}{roc_auc_score(y, hs):>9.3f}"
      f"{f'{hlo:.3f}-{hhi:.3f}':>16}{average_precision_score(y, hs):>15.3f}")
print(f"{'model':<20}{roc_auc_score(y, oof):>9.3f}"
      f"{f'{mlo:.3f}-{mhi:.3f}':>16}{average_precision_score(y, oof):>15.3f}")
print(f"\nheuristic families: {', '.join(HEURISTIC_PATTERNS)}")
print("The heuristic definition is a reconstruction; docs/ARCHITECTURE.md")
print("once recorded 0.616 for it from a definition that was not preserved.")
print(f"\nby court:")
for c, g in tri.assign(score=oof).groupby("court"):
    print(f"  {c:<10} n={len(g):>3}  recites {g.label.mean():.0%}")
print("\nDone. Figures above supersede any value quoted elsewhere.")
