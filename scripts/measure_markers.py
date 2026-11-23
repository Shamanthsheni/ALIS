"""Do interpretable case markers predict how a quashing petition goes?

For a quashing petition under s.482 CrPC / s.528 BNSS:
  allowed   = proceedings quashed      -> the accused succeeds
  dismissed = quashing refused         -> the prosecution survives

If a marker's presence shifts the outcome distribution, a lawyer holding a
live case can be told how comparable cases went -- from the corpus, with
counts, rather than from a model's opinion.

Two corrections make this measurement trustworthy, and both were forced by
results that contradicted doctrine:

1. NEGATION. Judgments state the absence of a feature in the same words
   used to state its presence ("the petitioner has no criminal
   antecedents"). Counted naively, antecedents appeared to *favour*
   quashing by 17.9 points. 89 of 117 mentions were negated. Matching is
   now negation-aware (see alis/markers.py).

2. THE SETTLEMENT STRATUM. 75% of the corpus mentions settlement, and a
   settlement quashing is a short order that discusses no doctrine at all.
   So any doctrinal marker appears mostly in the minority of cases decided
   on merits -- where refusal is far more common -- which pushes every
   doctrinal marker spuriously negative. Markers are therefore measured
   separately in the merits stratum (no settlement mentioned), which is
   the population a contested case actually belongs to.

Association, not causation: a judgment refusing to quash commonly says the
dispute needs evidence, so such markers track the refusal itself. Those are
flagged ``circular`` and excluded from anything offered as predictive.

    python scripts/measure_markers.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.markers import MARKERS  # noqa: E402

CORPUS = ROOT / "data" / "corpus" / "corpus.parquet"
OUT = ROOT / "data" / "corpus" / "marker_stats.json"
MIN_CELL = 25


def measure(lab: pd.DataFrame, hits: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for key, m in MARKERS.items():
        hit = hits[key].loc[lab.index]
        n_hit, n_no = int(hit.sum()), int((~hit).sum())
        if n_hit < MIN_CELL or n_no < MIN_CELL:
            continue
        allowed = lab.outcome_label == "allowed"
        a_hit, a_no = int((hit & allowed).sum()), int((~hit & allowed).sum())
        p_hit, p_no = a_hit / n_hit, a_no / n_no
        lo, hi = proportion_confint(a_hit, n_hit, method="wilson")
        chi2, p, _, _ = chi2_contingency([[a_hit, n_hit - a_hit],
                                          [a_no, n_no - a_no]])
        rows.append(dict(key=key, label=m.label, side=m.side.value,
                         circular=m.circular, n_present=n_hit, n_absent=n_no,
                         allow_rate_present=round(p_hit, 4),
                         allow_rate_absent=round(p_no, 4),
                         ci_low=round(lo, 4), ci_high=round(hi, 4),
                         delta=round(p_hit - p_no, 4),
                         chi2=round(float(chi2), 2), p_value=float(p)))
    df = pd.DataFrame(rows)
    return df.reindex(df.delta.abs().sort_values(ascending=False).index) \
        if len(df) else df


def show(name: str, lab: pd.DataFrame, res: pd.DataFrame) -> None:
    base = (lab.outcome_label == "allowed").mean()
    print(f"\n{'=' * 78}\n{name}  (n={len(lab)}, allow rate {base:.1%})\n{'=' * 78}")
    if not len(res):
        print("  no marker had enough cases in both cells")
        return
    print(f"{'marker':26s} {'n':>5s} {'allow|pres':>11s} {'allow|abs':>10s} "
          f"{'delta':>7s} {'95% CI':>15s} {'p':>9s}  flags")
    for r in res.itertuples():
        flags = ",".join(f for f, c in
                         (("CIRCULAR", r.circular), ("ns", r.p_value >= 0.05)) if c)
        print(f"{r.key:26s} {r.n_present:5d} {r.allow_rate_present:10.1%} "
              f"{r.allow_rate_absent:9.1%} {r.delta:+7.1%} "
              f"{f'[{r.ci_low:.2f},{r.ci_high:.2f}]':>15s} {r.p_value:9.2g}  {flags}")


def main() -> None:
    df = pd.read_parquet(CORPUS)
    lab = df[df.outcome_label.isin(["allowed", "dismissed"])].copy()

    # negation-aware presence for every marker, computed once
    texts = lab.full_text.tolist()
    hits = {k: pd.Series([m.present(t) for t in texts], index=lab.index)
            for k, m in MARKERS.items()}

    settled = hits["settlement"] | hits["no_objection"] | hits["amount_repaid"]
    merits = lab[~settled]
    settle_stratum = lab[settled]

    all_res = measure(lab, hits)
    merits_res = measure(merits, hits)

    show("ALL LABELLED CASES", lab, all_res)
    show("MERITS STRATUM -- no settlement, compromise or repayment mentioned",
         merits, merits_res)
    print(f"\nsettlement stratum: n={len(settle_stratum)} "
          f"({len(settle_stratum)/len(lab):.0%} of labelled cases), "
          f"allow rate {(settle_stratum.outcome_label=='allowed').mean():.1%}")
    print(f"merits stratum:     n={len(merits)} "
          f"({len(merits)/len(lab):.0%}), "
          f"allow rate {(merits.outcome_label=='allowed').mean():.1%}")

    usable = merits_res[(merits_res.p_value < 0.05) & (~merits_res.circular)] \
        if len(merits_res) else merits_res
    print(f"\n{len(usable)} marker(s) significant and non-circular in the merits "
          f"stratum -- only these may score a contested live case:")
    for r in usable.itertuples():
        d = "favours quashing" if r.delta > 0 else "favours prosecution"
        agrees = ((r.delta > 0 and r.side == "accused")
                  or (r.delta < 0 and r.side == "prosecution"))
        print(f"  {r.key:24s} {r.delta:+6.1%}  {d:20s} "
              f"{'(matches doctrine)' if agrees else '(CONTRADICTS the prior)'}")

    json.dump({
        "n_labelled": int(len(lab)),
        "overall_allow_rate": round(float((lab.outcome_label == "allowed").mean()), 4),
        "strata": {
            "settlement": {"n": int(len(settle_stratum)),
                           "allow_rate": round(float((settle_stratum.outcome_label
                                                      == "allowed").mean()), 4)},
            "merits": {"n": int(len(merits)),
                       "allow_rate": round(float((merits.outcome_label
                                                  == "allowed").mean()), 4)}},
        "all_cases": all_res.to_dict(orient="records"),
        "merits_stratum": merits_res.to_dict(orient="records"),
        "scoreable_in_merits": usable.key.tolist() if len(usable) else [],
    }, open(OUT, "w"), indent=2)
    print(f"\nwritten to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
