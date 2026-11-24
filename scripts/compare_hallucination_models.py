"""Does a smaller model fabricate citations more often? Measured: no.

    python scripts/compare_hallucination_models.py [A.json] [B.json]

Reads two outputs of scripts/measure_hallucination.py and compares them.
Defaults to the two runs recorded below. Reads only.

To regenerate (about an hour on an 8-core laptop, ollama serving locally):

    python scripts/measure_hallucination.py --n 100 --backend ollama \\
        --model llama3.1:8b --out data/corpus/hallucination_llama3.1-8b.json
    python scripts/measure_hallucination.py --n 100 --backend ollama \\
        --model llama3.2:3b --out data/corpus/hallucination_llama3.2-3b.json

Both runs use the default seed 11, so load_cases hands both models the SAME
100 cases. Keep it that way: the comparison is only worth making on identical
input, and the prompt was deliberately left untouched between runs for the
same reason.

WHAT WAS MEASURED

                        findings  asserted  withheld    rate   per finding
    llama3.1:8b              500       244        66   27.0%        13.2%
    llama3.2:3b              500       134        33   24.6%         6.6%

    8b  27.0%  95% CI [21.9%, 32.9%]
    3b  24.6%  95% CI [18.1%, 32.6%]
    difference +2.4 points, 95% CI [-6.8%, +11.6%], Fisher exact p = 0.627

THE ANSWER, IN THREE PARTS

1. Per assertion, no. The withholding rates are 27.0% and 24.6% and the
   interval on the difference spans zero comfortably. On 100 cases this
   design cannot distinguish them, and the honest statement is "no detectable
   difference", not "the same".

2. But the 3b commits far less often: 134 positive assertions against the
   8b's 244, from the same 500 findings over the same 100 cases. It answers
   "unclear" 41% of the time against the 8b's 22%. So the drop in bad
   assertions per finding -- 13.2% to 6.6% -- is reticence, not better
   citation. Quoting that per-finding figure as though the small model were
   more trustworthy would invert the finding.

3. Where it is worse is structure, not rate. The 3b produced two failure
   modes the 8b never produced once in 244 assertions: one assertion with no
   citation at all, and one citing a sentence that does not exist. It also
   broke the output contract 25 times, emitting a bare string where the
   schema wants an object ("deception": "present" instead of {"value": ...,
   "sentence": n, "quote": "..."}). That is well-formed JSON with the right
   keys and the wrong shape, so it is not a parse failure and the old scorer
   crashed on it instead of counting it.

   Of those 25, only 1 was a positive assertion; 91 of the uncited rows were
   "unclear". So for this measurement the contract violation is nearly
   harmless. It is recorded because it is a property of the smaller model
   that would not be harmless anywhere a value is read without a type check.

   The 8b's count is not in its output file -- that run predates the
   counter -- but it was necessarily zero: a bare string crashed the scorer,
   and the 8b run completed.

WHAT THIS DOES NOT SAY

Nothing here is about legal correctness, which has no gold standard in this
project (honest gap 3). A withheld finding is one whose citation does not
hold up, not one whose law is wrong, and a verified finding is traceable, not
right.

Nor does it say either model is fit to use. Roughly a quarter of what both
models assert is withheld by the grounding verifier. The verifier's value is
the finding, and it does not depend on model size.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.extractor import INGREDIENTS                          # noqa: E402

DEFAULTS = [ROOT / "data" / "corpus" / "hallucination_llama3.1-8b.json",
            ROOT / "data" / "corpus" / "hallucination_llama3.2-3b.json"]


def label(d: dict) -> str:
    return d.get("model_name") or d.get("model", "?")


def main(paths: list[pathlib.Path]) -> None:
    runs = []
    for p in paths:
        if not p.exists():
            raise SystemExit(f"{p} is missing. See this module's docstring "
                             f"for the commands that produce it.")
        runs.append(json.loads(p.read_text(encoding="utf-8")))

    print("=" * 74)
    print("WITHHOLDING, BY MODEL")
    print("=" * 74)
    print(f"{'model':<14}{'cases':>6}{'findings':>9}{'asserted':>9}"
          f"{'withheld':>9}{'rate':>8}{'95% CI':>18}{'per finding':>12}")
    for d in runs:
        a, w = d["n_asserted"], d["n_withheld"]
        # Recomputed from the counts, not read from withheld_rate_ci: that
        # field is stored rounded to 4 dp, which printed the 8b's upper
        # bound as 33.0% here against 32.9% in the run that produced it.
        # Two figures for one interval is how an unreproducible number
        # starts, so the counts are the single source.
        try:
            from statsmodels.stats.proportion import proportion_confint
            lo_, hi_ = proportion_confint(w, a, method="wilson")
            cis = f"[{lo_:.1%}, {hi_:.1%}]"
        except ImportError:
            ci = d.get("withheld_rate_ci")
            cis = f"[{ci[0]:.1%}, {ci[1]:.1%}]*" if ci else "n/a"
        print(f"{label(d):<14}{d['n_cases']:>6}{d['n_findings']:>9}{a:>9}"
              f"{w:>9}{w/a:>8.1%}{cis:>18}{w/d['n_findings']:>12.1%}")

    if len(runs) == 2:
        a0, w0 = runs[0]["n_asserted"], runs[0]["n_withheld"]
        a1, w1 = runs[1]["n_asserted"], runs[1]["n_withheld"]
        print()
        try:
            from scipy.stats import fisher_exact
            from statsmodels.stats.proportion import confint_proportions_2indep
            lo, hi = confint_proportions_2indep(w0, a0, w1, a1, method="wald")
            _, p = fisher_exact([[w0, a0 - w0], [w1, a1 - w1]])
            print(f"difference {w0/a0 - w1/a1:+.1%}  "
                  f"95% CI [{lo:+.1%}, {hi:+.1%}]  Fisher exact p = {p:.3f}")
            print("  -> " + ("no detectable difference in the rate at which "
                             "their citations fail" if p > 0.05 else
                             "the rates differ"))
        except ImportError:
            print("scipy/statsmodels absent; rate comparison skipped")
        print("\nThe two models assert on different (overlapping) subsets of the")
        print("same cases, so this compares conditional rates between samples;")
        print("it is not a paired test despite the shared case list.")

    print("\n" + "=" * 74)
    print("HOW READILY EACH MODEL COMMITS")
    print("=" * 74)
    print("A lower 'per finding' rate above can mean better citation or just")
    print("more abstention. Which it is shows here.\n")
    vals = sorted({r["value"] for d in runs for r in d["rows"]})
    print(f"{'model':<14}" + "".join(f"{v:>12}" for v in vals))
    for d in runs:
        c = collections.Counter(r["value"] for r in d["rows"])
        tot = sum(c.values())
        print(f"{label(d):<14}" +
              "".join(f"{c[v]:>5} {c[v]/tot:>5.0%}" for v in vals))

    print("\n" + "=" * 74)
    print("FAILURE MODES  (a missing or invented citation is worse than a")
    print("                misquoted one: it cannot even be checked)")
    print("=" * 74)
    modes = sorted({m for d in runs for m in d["failure_modes"]})
    print(f"{'model':<14}" + "".join(f"{m[:26]:>28}" for m in modes))
    for d in runs:
        print(f"{label(d):<14}" +
              "".join(f"{d['failure_modes'].get(m, 0):>28}" for m in modes))
    print()
    for d in runs:
        sd = d.get("schema_deviations")
        print(f"{label(d):<14} non-object ingredient entries: "
              + ("not counted in this run" if sd is None else str(sd)))

    print("\n" + "=" * 74)
    print("BY INGREDIENT")
    print("=" * 74)
    print(f"{'ingredient':<12}" +
          "".join(f"{label(d)[:13]:>20}" for d in runs))
    for key in INGREDIENTS:
        cells = []
        for d in runs:
            a = [r for r in d["rows"] if r["asserted"] and r["ingredient"] == key]
            b = [r for r in a if r["verdict"] != "verified"]
            cells.append(f"{len(b):>3}/{len(a):<3} {len(b)/len(a):>6.1%}"
                         if a else f"{'-':>14}")
        print(f"{key:<12}" + "".join(f"{c:>20}" for c in cells))
    print("\nDeception is the weakest ingredient for both, which is coherent:")
    print("it is the one that depends most on characterising what a sentence")
    print("means rather than reading a fact off it.")


if __name__ == "__main__":
    args = [pathlib.Path(a) for a in sys.argv[1:]] or DEFAULTS
    main(args)
