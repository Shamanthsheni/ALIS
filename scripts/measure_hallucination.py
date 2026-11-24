"""How often does the model cite a sentence that does not support its claim?

This measures the thing ALIS is built around. The grounding verifier exists
to catch a language model asserting a statutory ingredient and citing a
sentence that does not say what it claims. Until now the verifier was
tested but its catch rate was never measured.

DESIGN -- paired, not two samples.

Each case is sent to the model ONCE. The single raw response is then scored
under two display policies:

  ungrounded  every positive finding the model asserts is displayed,
              which is what a system without verification shows;
  grounded    a positive finding is displayed only if its citation checks
              out, which is what ALIS shows.

Because both conditions read the same model output, the difference between
them is attributable to the verification policy alone, with no sampling
noise. The comparison is per finding and paired, so McNemar's exact test is
the right significance test.

What counts as a failure is deliberately narrow: the model asserted an
ingredient is PRESENT (or intention SUPPORTED) and the citation it gave for
that assertion does not hold up. An honest "unclear" is not a failure, and
neither is a wrong legal judgement -- this measures ungrounded assertion,
not legal correctness, which has no gold standard here.

    python scripts/measure_hallucination.py --n 100
    python scripts/measure_hallucination.py --n 100 --backend ollama --model llama3.1
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alis.extractor import INGREDIENTS, POSITIVE_VALUES, IngredientExtractor  # noqa: E402
from alis.grounding import GroundingVerifier, Verdict  # noqa: E402

OUT = ROOT / "data" / "corpus" / "hallucination.json"


def load_cases(n: int, seed: int) -> list[dict]:
    cases = json.load(open(ROOT / "data" / "corpus" / "cases.json"))
    usable = [c for c in cases if c["cut"] >= 4]
    random.Random(seed).shuffle(usable)
    return usable[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--backend", default=None,
                    help="overrides ALIS_BACKEND for this run")
    ap.add_argument("--model", default=None, help="overrides ALIS_MODEL")
    ap.add_argument("--out", default=None,
                    help="where to write the result; default is "
                         "data/corpus/hallucination.json. Pass it when "
                         "comparing models, so the second run does not "
                         "overwrite the first.")
    args = ap.parse_args()

    import os
    if args.backend:
        os.environ["ALIS_BACKEND"] = args.backend
    if args.model:
        os.environ["ALIS_MODEL"] = args.model

    from alis.backends import from_env
    model = from_env()
    name = type(model).__name__
    if name == "EchoBackend":
        raise SystemExit(
            "No language model configured, so there is nothing to measure.\n"
            "  $env:ALIS_BACKEND=\"ollama\"; $env:ALIS_MODEL=\"llama3.1\"\n"
            "or pass --backend ollama --model llama3.1")

    extractor = IngredientExtractor(model)
    verifier = GroundingVerifier()
    cases = load_cases(args.n, args.seed)
    out_path = pathlib.Path(args.out) if args.out else OUT
    print(f"model: {name} / {os.environ.get('ALIS_MODEL', 'default')}")
    print(f"cases: {len(cases)}\n")

    rows: list[dict] = []
    parse_failures = 0
    #: Ingredient entries that came back as something other than an object.
    #: llama3.2:3b intermittently emits  "deception": "present"  instead of
    #: {"value": "present", "sentence": n, "quote": "..."} -- well-formed
    #: JSON with the right keys and the wrong shape, so _parse succeeds and
    #: this is not a parse failure. It used to crash the scorer on
    #: item.get("value"). Coerced below rather than dropped, because a bare
    #: string IS an assertion, just one with no citation attached, and
    #: silently discarding it would flatter the model that produced it.
    schema_deviations = 0
    t0 = time.time()

    for i, c in enumerate(cases, 1):
        facts = c["sents"][: c["cut"]]
        try:
            raw = model.complete(extractor.build_prompt(facts))
            data = IngredientExtractor._parse(raw)
        except Exception as e:
            parse_failures += 1
            print(f"  [{i}/{len(cases)}] parse failure: {type(e).__name__}",
                  flush=True)
            continue

        for key, spec in INGREDIENTS.items():
            item = data.get(key) or {}
            if not isinstance(item, dict):
                # A bare value, e.g. "deception": "present". Keep the
                # assertion, record that no citation came with it.
                item = {"value": item}
                schema_deviations += 1
            value = str(item.get("value", "unclear")).strip().lower()
            if value not in spec["values"]:
                value = "unclear"
            asserted = value in POSITIVE_VALUES
            idx = item.get("sentence")
            idx = idx if isinstance(idx, int) else None
            chk = verifier.check(facts, idx, item.get("quote"))
            rows.append(dict(
                case_id=c.get("case_id", c["id"]), ingredient=key,
                value=value, asserted=asserted,
                verdict=chk.verdict.value,
                overlap=round(float(chk.overlap), 3),
                reason=chk.reason or "",
                cited_index=idx, n_facts=len(facts),
                index_out_of_range=(idx is not None and not (0 <= idx < len(facts))),
                index_missing=(idx is None)))
        if i % 10 == 0:
            print(f"  [{i}/{len(cases)}] {time.time()-t0:.0f}s", flush=True)

    if not rows:
        raise SystemExit("no usable responses; nothing to report")

    # ---------------- the comparison ----------------
    asserted = [r for r in rows if r["asserted"]]
    bad = [r for r in asserted if r["verdict"] != Verdict.VERIFIED.value]
    n_a, n_bad = len(asserted), len(bad)

    print("\n" + "=" * 72)
    print("UNGROUNDED vs GROUNDED  (same model output, two display policies)")
    print("=" * 72)
    print(f"findings produced            {len(rows)}  "
          f"over {len(set(r['case_id'] for r in rows))} cases")
    print(f"parse failures               {parse_failures}")
    print(f"non-object ingredient entries{schema_deviations:>6}"
          f"  (valid JSON, wrong shape; counted as uncited assertions)")
    print(f"positive assertions          {n_a}")
    print()
    print(f"  ungrounded would display   {n_a}  (every assertion)")
    print(f"  grounded displays          {n_a - n_bad}")
    print(f"  CAUGHT AND WITHHELD        {n_bad}"
          f"  = {n_bad / max(n_a,1):.1%} of assertions")
    print()
    print("ALIS displays 0 unverified assertions by construction; a system "
          "without verification would display all "
          f"{n_bad} of them as findings.")

    # failure modes
    print("\nwhy the citations failed:")
    modes = collections.Counter()
    for r in bad:
        if r["index_missing"]:
            modes["no sentence cited"] += 1
        elif r["index_out_of_range"]:
            modes["cited a sentence that does not exist"] += 1
        elif r["verdict"] == Verdict.UNVERIFIED.value:
            modes["quote does not match the cited sentence"] += 1
        else:
            modes[r["verdict"]] += 1
    for k, v in modes.most_common():
        print(f"  {k:46s} {v:4d}  ({v/max(n_bad,1):.0%})")

    print("\nby ingredient:")
    print(f"  {'ingredient':12s} {'asserted':>9s} {'withheld':>9s} {'rate':>7s}")
    for key in INGREDIENTS:
        a = [r for r in asserted if r["ingredient"] == key]
        b = [r for r in a if r["verdict"] != Verdict.VERIFIED.value]
        if a:
            print(f"  {key:12s} {len(a):9d} {len(b):9d} "
                  f"{len(b)/len(a):7.1%}")

    # No significance test is reported here, deliberately. Verification can
    # only ever withhold a finding, never add one, so every discordant pair
    # falls the same way by construction and any paired test returns a
    # vanishing p-value that was guaranteed before the data was collected.
    # The informative quantity is the rate and its uncertainty.
    lo = hi = None
    try:
        from statsmodels.stats.proportion import proportion_confint
        lo, hi = proportion_confint(n_bad, max(n_a, 1), method="wilson")
        print(f"\nwithholding rate {n_bad/max(n_a,1):.1%}  "
              f"95% CI [{lo:.1%}, {hi:.1%}]  (Wilson, n={n_a})")
    except Exception:
        pass
    print("\nNo significance test is quoted: verification can only remove a "
          "finding, so a paired test is guaranteed to be significant and "
          "says nothing. The rate and its interval are the result.")

    json.dump({
        "model": name, "model_name": os.environ.get("ALIS_MODEL", ""),
        "n_cases": len(set(r["case_id"] for r in rows)),
        "n_findings": len(rows), "parse_failures": parse_failures,
        "schema_deviations": schema_deviations,
        "n_asserted": n_a, "n_withheld": n_bad,
        "withheld_rate": round(n_bad / max(n_a, 1), 4),
        "withheld_rate_ci": [round(lo, 4), round(hi, 4)] if lo is not None else None,
        "failure_modes": dict(modes),
        "by_ingredient": {
            k: {"asserted": sum(1 for r in asserted if r["ingredient"] == k),
                "withheld": sum(1 for r in bad if r["ingredient"] == k)}
            for k in INGREDIENTS},
        "rows": rows,
    }, open(out_path, "w"), indent=2)
    print(f"\nwritten to {out_path}")
    print("\nNote: this measures ungrounded assertion, not legal correctness. "
          "A verified citation means the finding is traceable to the record, "
          "not that the legal judgement is right.")


if __name__ == "__main__":
    main()
