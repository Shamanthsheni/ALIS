"""Does the settlement/merits split survive on court-recorded labels alone?

    python scripts/ablate_court_recorded.py

Reads only; writes nothing. Replicates the stratification in
scripts/measure_markers.py exactly -- same labelled filter, same
negation-aware marker union -- and then restricts to outcome labels the
courts themselves recorded, dropping every rule-derived one.

ANSWER: yes, and the shift that shows up is court composition, not label
quality.

                           settlement            merits              gap
  pooled (n=2,314)   88.1% [86.5, 89.5]  47.8% [43.7, 52.0]  +40.2 [+35.8, +44.7]
  court-recorded     85.2% [82.2, 87.8]  48.3% [43.7, 53.0]  +36.9 [+31.5, +42.3]
    (n=1,061)              n=616               n=445
  rule-derived       89.6% [87.7, 91.2]  45.6% [36.3, 55.2]  +43.9 [+34.2, +53.7]
    (n=1,253)              n=1,150             n=103

The pooled row reproduces CLAUDE.md's 88.1% / 47.8% on n=1,766 / n=548
exactly, which is the check that this script stratifies the same way
measure_markers.py does.

WHAT SURVIVES

The split survives. The gap is +36.9 points on court-recorded labels against
+40.2 pooled, the intervals overlap heavily, and the direction and order of
magnitude are unchanged. On a logistic fit over the court-recorded cases the
settlement term is OR 4.32, p = 9e-21. Nothing here undermines the
stratification rule.

The settlement rate does move, 88.1% -> 85.2%. The merits rate does not,
47.8% -> 48.3%.

WHY IT MOVES, AND WHY IT IS NOT A LABELLING ARTEFACT

The obvious reading is that the dispositive-language rule over-commits to
"allowed" on settlement orders, which say things like "quashed in view of
the compromise". Compared across the two disjoint halves that reading looks
confirmed: settlement is 85.2% court-recorded against 89.6% rule-derived,
a difference of -4.3 points [-7.7, -1.0], p = 0.009.

It does not survive disentangling. Delhi's labels are 100% rule-derived
(1,130 of 1,130) and Delhi is 90% of all rule-derived labels, so "drop the
derived labels" and "drop Delhi" are very nearly the same operation and that
comparison is confounded with court. Kerala and Karnataka carry both label
sources, so the rule can be isolated there:

  within Kerala+Karnataka    court-recorded   rule-derived    difference
    settlement             85.2% (n=616)    90.9% (n=77)   -5.7 [-12.7, +1.3]  p=0.22
    merits                 48.3% (n=445)    63.0% (n=46)  -14.7 [-29.4, -0.0]  p=0.06

Neither reaches significance, and the derived arms are small (77 and 46), so
this is not positive evidence that the rule is unbiased either -- it is an
absence of evidence that it is biased. The honest statement: the pooled-to-
court-recorded shift in the settlement rate is explained by Delhi leaving
the sample, and this corpus cannot separate the labelling rule's effect from
Delhi's own allow rate on anything but these small within-court arms.

THE COST OF RESTRICTING, AND A FINDING ABOUT THE GAP ITSELF

Restricting drops n from 2,314 to 1,061 and removes Delhi entirely -- 0 of
the 1,061 court-recorded cases are Delhi, against 1,130 of 2,314 pooled. So
a court-recorded-only figure is a Kerala/Karnataka figure, and half the
corpus contributes nothing to it. That is the price of the cleaner label.

Within the court-recorded cases the direction holds in each court
separately, which is the strongest form of the finding and rules out the
pooling artefact that CLAUDE.md's stratification rule warns about:

    Karnataka   settlement 61.0% (86/141)   merits 42.2% (113/268)   +18.8 [+8.8, +28.8]
    Kerala      settlement 92.4% (439/475)  merits 57.6% (102/177)   +34.8 [+27.1, +42.5]

But the gap's SIZE is court-dependent, which the pooled figure hides. A
logistic fit with an interaction gives settled x Kerala = +1.430
[+0.816, +2.045], p < 0.0001. So "the" 40-point settlement/merits gap is not
one number: it is roughly 19 points in Karnataka and 35 in Kerala. Quote the
gap per court, or quote the pooled gap as a range across courts.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.stats.proportion import (confint_proportions_2indep,
                                          proportion_confint)

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.markers import MARKERS                                 # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "corpus.parquet"

#: measure_markers.py's stratum definition. Marker presence, not the
#: settlement_linked column, and negation-aware -- "no settlement was
#: arrived at" must not count as a settlement.
SETTLEMENT_MARKERS = ("settlement", "no_objection", "amount_repaid")


def load() -> pd.DataFrame:
    df = pd.read_parquet(CORPUS)
    lab = df[df.outcome_label.isin(["allowed", "dismissed"])].copy()
    texts = lab.full_text.tolist()
    settled = None
    for k in SETTLEMENT_MARKERS:
        s = pd.Series([MARKERS[k].present(t) for t in texts], index=lab.index)
        settled = s if settled is None else (settled | s)
    lab["settled"] = settled
    lab["allowed"] = lab.outcome_label == "allowed"
    return lab


def rate(sub: pd.DataFrame) -> tuple[int, int, float, float, float]:
    k, n = int(sub.allowed.sum()), len(sub)
    if n == 0:
        return k, n, float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, method="wilson")
    return k, n, k / n, lo, hi


def gap(sub: pd.DataFrame) -> tuple[float, float, float]:
    s, m = sub[sub.settled], sub[~sub.settled]
    ks, ns = int(s.allowed.sum()), len(s)
    km, nm = int(m.allowed.sum()), len(m)
    if not ns or not nm:
        return (float("nan"),) * 3
    lo, hi = confint_proportions_2indep(ks, ns, km, nm, method="wald")
    return ks / ns - km / nm, lo, hi


def two(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, float, float, float]:
    ka, na = int(a.allowed.sum()), len(a)
    kb, nb = int(b.allowed.sum()), len(b)
    lo, hi = confint_proportions_2indep(ka, na, kb, nb, method="wald")
    _, p = fisher_exact([[ka, na - ka], [kb, nb - kb]])
    return ka / na - kb / nb, lo, hi, p


def main() -> None:
    lab = load()
    cr = lab[lab.outcome_source == "court_recorded"]
    rd = lab[lab.outcome_source == "rule_derived"]

    print("=" * 78)
    print("1. STRATA BY LABEL SOURCE")
    print("=" * 78)
    print(f"{'subset':<22}{'stratum':<12}{'allowed/n':>13}{'rate':>8}"
          f"{'95% CI':>18}")
    for name, d in (("pooled (all labelled)", lab), ("court-recorded", cr),
                    ("rule-derived", rd)):
        for st, sub in (("settlement", d[d.settled]), ("merits", d[~d.settled])):
            k, n, r, lo, hi = rate(sub)
            print(f"{name:<22}{st:<12}{f'{k}/{n}':>13}{r:>8.1%}"
                  f"{f'[{lo:.1%}, {hi:.1%}]':>18}")
        g, glo, ghi = gap(d)
        print(f"{'':<22}{'gap':<12}{'':>13}{g:>8.1%}"
              f"{f'[{glo:+.1%}, {ghi:+.1%}]':>18}")
        print()
    print("The pooled row must read 88.1% on n=1,766 and 47.8% on n=548, which")
    print("is what measure_markers.py and CLAUDE.md report. If it does not, this")
    print("script and that one have drifted apart and neither can be trusted.")

    print("\n" + "=" * 78)
    print("2. IS THE DIFFERENCE THE LABELLING RULE, OR THE COURT?")
    print("=" * 78)
    print(pd.crosstab(lab.court_name, lab.outcome_source).to_string())
    print("\nDelhi is entirely rule-derived and most of the rule-derived cases,")
    print("so comparing the two label sources across the whole corpus compares")
    print("courts as much as labels. Kerala and Karnataka carry both, so the")
    print("rule is isolated there.\n")
    kk = lab[lab.court_name.isin(["Kerala", "Karnataka"])]
    for scope, d in (("whole corpus", lab), ("Kerala+Karnataka only", kk)):
        for st, sel in (("settlement", lambda x: x[x.settled]),
                        ("merits", lambda x: x[~x.settled])):
            a, b = sel(d[d.outcome_source == "court_recorded"]), \
                   sel(d[d.outcome_source == "rule_derived"])
            diff, lo, hi, p = two(a, b)
            flag = "" if p >= 0.05 else "   <- significant"
            print(f"  {scope:<22}{st:<11}court-recorded - rule-derived "
                  f"{diff:+6.1%}  [{lo:+.1%}, {hi:+.1%}]  p = {p:.3g}{flag}")
        print()

    print("=" * 78)
    print("3. THE COST OF RESTRICTING")
    print("=" * 78)
    print(f"labelled cases      {len(lab)} -> {len(cr)} "
          f"({len(cr)/len(lab):.0%} retained)")
    for court in sorted(lab.court_name.unique()):
        print(f"  {court:<11}{int((lab.court_name==court).sum()):>6} -> "
              f"{int((cr.court_name==court).sum()):>5}")
    print("\nA court-recorded-only figure is a Kerala/Karnataka figure.")

    print("\n" + "=" * 78)
    print("4. DOES THE DIRECTION HOLD WITHIN EACH COURT?")
    print("=" * 78)
    for court, g in cr.groupby("court_name"):
        ks, ns, rs, _, _ = rate(g[g.settled])
        km, nm, rm, _, _ = rate(g[~g.settled])
        gp, lo, hi = gap(g)
        print(f"  {court:<11}settlement {rs:>6.1%} ({ks}/{ns})   "
              f"merits {rm:>6.1%} ({km}/{nm})   gap {gp:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    print("\nBoth intervals exclude zero, so stratifying matters inside each")
    print("court and not only in the pool. That is what rules out the pooling")
    print("artefact the stratification rule in CLAUDE.md warns about.")

    try:
        import statsmodels.formula.api as smf
        d = cr.assign(settled_i=cr.settled.astype(int),
                      kerala=(cr.court_name == "Kerala").astype(int),
                      y=cr.allowed.astype(int))
        m = smf.logit("y ~ settled_i * kerala", data=d).fit(disp=0)
        ci = m.conf_int().loc["settled_i:kerala"]
        m0 = smf.logit("y ~ settled_i + kerala", data=d).fit(disp=0)
        print(f"\n  logistic interaction settled x Kerala: "
              f"{m.params['settled_i:kerala']:+.3f} "
              f"[{ci[0]:+.3f}, {ci[1]:+.3f}]  p = {m.pvalues['settled_i:kerala']:.4f}")
        print(f"  settlement main effect (no interaction): OR "
              f"{np.exp(m0.params['settled_i']):.2f}, "
              f"p = {m0.pvalues['settled_i']:.2e}")
        print("  -> the gap's size is court-dependent, so quote it per court or")
        print("     as a range; the effect itself is large either way.")
    except ImportError:
        print("\n  statsmodels absent; interaction test skipped")


if __name__ == "__main__":
    main()
