# ALIS — working notes for Claude Code

Read this before changing anything. It records decisions that were made for
measured reasons, and several that were made *after* a wrong result exposed a
bug. Re-deriving them from scratch tends to reintroduce the bugs.

Project: M.Tech dissertation, exhibition demo, then a Q2 journal paper.
Author: Shamanth S.

## What this is

Court preparation for cheating cases (BNS 318 / IPC 420) in Indian High Court
quashing petitions. A lawyer loads the file they hold — FIR, complaint,
chargesheet, often scanned — and ALIS reports which stratum the case is in, how
comparable cases went, what each side will argue, and what the record lacks.

The project's claim to novelty is **not** the product; comparable commercial
tools exist (CaseBreak, AI.Law, CaseMine, Lexis). The contributions are the
labelled corpus, the measurements, and the refusal discipline. Keep that
framing in the paper.

## Run it

```powershell
python -m pip install -e ".[dev]"
python -m uvicorn api.main:app --port 8000
pytest                                  # 120 tests, all must pass
```

Default install needs no external binaries and no torch. See `INSTALL.md`.

## Rebuild order (matters)

```
scripts/train_models.py        # segmenter + recital model, from data/labelled/
scripts/build_corpus_index.py  # cases.json, embeddings, TF-IDF index
scripts/measure_markers.py     # marker/outcome stats -> marker_stats.json
scripts/make_specimen_case.py  # demo fixtures (needs .[train])
scripts/evaluate.py            # regenerates every number quoted in docs
```

`evaluate.py` is the source of truth for reported figures. If a number in the
README and a number from `evaluate.py` disagree, the script is right.

## The numbers, as measured

| Thing | Value |
|---|---|
| Corpus | 2,692 judgments; Delhi 1,326, Kerala 832, Karnataka 534; 2020–2024 |
| Outcome labels | 2,314 (1,061 court-recorded, 1,253 rule-derived), 378 unlabelled |
| Outcome rule | 88.3% accuracy; **98.2% precision when it commits**, abstains 10.1% |
| Segmenter | 29-31/77 exact (version-dependent, see below), mean error 1.8, p < 0.0001 |
| Human ceiling | Cohen's κ = 0.924, 13/20 exact |
| Recital model | ROC-AUC 0.901 |
| Settlement stratum | n=1,766 (76%), **88.1%** quashed |
| Merits stratum | n=548 (24%), **47.8%** quashed |
| Retrieval index | 1,452 cases = 53.9% of the corpus **pass the recital screen**; that is not the recital rate, see below |

Always quote precision together with its abstention rate. Quoting 98.2% alone
is the exact mistake that was caught and corrected once already.

## Reported figures are environment-dependent

`scripts/evaluate.py` retrains in-process, and scikit-learn's
`LogisticRegression` does not fit identically across versions. Measured:
**31/77 exact under scikit-learn 1.9.1, 29/77 under 1.7.2.** Everything else
reproduces exactly (mean error 1.8, Wilcoxon p < 0.0001, kappa 0.924,
recital ROC-AUC 0.901), and no conclusion changes -- both are far above the
midpoint baseline of 8/77.

**Quote the number that reproduces on the machine you will defend, and state
the scikit-learn version next to it.** Do not copy a figure between machines.

Pickled estimators are not portable either. `multi_class` was removed from
`LogisticRegression` between these versions while the older `predict_proba`
still reads it, so a model fitted on 1.9.1 unpickles cleanly under 1.7.2 and
then raises. That shipped once and made `POST /api/analyse/text` return 500
while all 110 tests passed, because every other path reads precomputed
values out of `cases.json` and never calls an estimator. `run.ps1` and
`run.sh` now regenerate `models/` on install, `alis/artifacts.py` checks the
stamp at load and probes `predict_proba` before use, and
`tests/test_models_live.py` calls every estimator through every live entry
point. Do not remove that test file; it is the only thing that exercises the
models.

## Decisions that must not be silently reversed

**Stratify before reporting any rate.** The pooled 78.5% is 76% settlement
cases. Doctrinal markers *invert* when you pool: civil-dispute reads −8.1%
pooled and **+14.4%** in the merits stratum. Any analysis that does not split
on settlement will produce backwards conclusions.

**Negation-aware marker matching** (`alis/markers.py`). Indian judgments state
absence in the words used for presence — "has no criminal antecedents". 89 of
117 antecedent mentions were negated; counting naively made antecedents appear
to favour quashing by +17.9 points. Do not replace `Marker.hits()` with a plain
`str.contains`.

**Circular markers are measured but never scored.** Settlement, no-objection,
amount-repaid, disputed-questions all track how the order is *written* rather
than the case's merits. They are reported with that caveat and excluded from
`scoreable_in_merits`.

**Argument side follows the measured direction, not doctrine.** Where a
significant non-circular marker contradicts its doctrinal prior, the point moves
to the side the data supports and the contradiction is printed. An earlier
version assigned by doctrine and attached the measured figure, producing
prosecution arguments whose own statistics favoured the defence.
`test_an_arguments_direction_agrees_with_its_own_statistics` guards this.

**Never display raw cosine as a similarity percentage.** Pairwise similarity in
this corpus averages 0.942 (sd 0.023), so 0.986 is ~2 sd above a random pair,
not "98.6% similar". Report `similarity_percentile`.

**Abstain rather than guess.** No base rate under 20 labelled comparables
without the unreliable flag; unknown is reported as unknown, never as zero; a
model-drafted point whose citation fails verification is discarded, not
softened. This is the project's central claim — do not add a code path that
emits an uncited assertion.

**`train_models.py` must stay side-effect free on import.** It once built the
corpus at module level, and `evaluate.py` importing its helpers silently
overwrote `cases.json` with an old 129-case file. Shared helpers live in
`alis/features.py`.

**Position features were tested and removed** — they cost four to five exact
matches of 77 (29 → 25 under scikit-learn 1.7.2, 31 → 26 under 1.9.1) and
worsen mean error 1.8 → 2.4. Do not re-add them without re-running the
ablation: `python scripts/ablate_position.py`. The loss holds for raw sentence
index, relative position alone and a rescaled index, so it is not a
feature-scaling artefact; the per-document Wilcoxon over 77 documents is
p = 0.185, so quote the direction and the mean error, not significance.

**The retrieval encoder's 256-token window was tested against 512 and kept.**
`alis/embedder.py` sets `MAX_TOKENS = 256`; InLegalBERT allows 512, and 88% of
the 1,452 facts spans are longer than 256 tokens (median span 514), so the
encoder reads about half of the median case's facts. Raising it is not an
improvement. Measured: the nearest neighbour changes for **70%** of cases and
14% share no neighbour with their old list, and the background similarity
distribution gets *less*
discriminating — mean 0.942 → 0.951 with sd unchanged at 0.023 → 0.024, so
0.986 falls from 1.9 sd above a random pair to 1.5 sd and the rule above about
never displaying raw cosine gets harder to defend, not easier. The hypothesis
was that a short window sees mostly shared preamble; more text instead brings
more shared legal vocabulary. Re-run with
`python scripts/ablate_maxtokens.py`, whose docstring holds the full figures.
Those figures reproduced exactly on a second run, except the embedding-time
multiplier, which moved from 1.45x to 2.62x under different system load:
quote the cost as roughly 1.5-2.5x and load-dependent, never as a number.
Nothing here says which window retrieves *better* — there is no retrieval
ground truth (gap 3). Settling that needs a relevance-labelled sample, and
that is the measurement to run before touching this constant.

**There are three sentence caps on the live paths, not one, and they are
silent.** Measured by `python scripts/ablate_livecase_cap.py`; no default has
been changed.

- `alis/pipeline.py:117` cuts at **80** in `analyse_text`, which serves
  `POST /api/analyse/text` — the paste-text path. The cut happens *before*
  segmentation, so a boundary past sentence 80 cannot be found at all.
- `alis/ingest.py:389` has **no cap**. An uploaded FIR, complaint or
  chargesheet is ingested whole, so markers and retrieval see all of it.
- `alis/livecase.py:369` numbers only `texts[:120]` into the model-points
  prompt. This is the only cap on the case-file path, and it affects the
  drafted points alone.

So the 80 is *not* "what a lawyer's own case file hits" — that was the
assumption going in, and it is wrong. Proxying document length by the 2,692
corpus judgments: median 29 sentences, p90 98, max 1,504; **14% exceed 80**
(Delhi 19%, Karnataka 13%, Kerala 5%) and **8% exceed 120** (Delhi 10%). Of
the documents that exceed 80, the median loses 38% of its sentences and the
worst 95%. The specimen case file is 39 sentences and fits both, so the demo
never shows this.

Neither cap tells the user it fired. That sits badly with the abstention rule
above: a prefix analysis presented as a whole-document analysis is a silent
guess. Raising the caps is a separate question from announcing them, and the
proxy is weak — a live FIR is not a judgment (gap 2), and a chargesheet with
annexures is longer again.

**A smaller model does not fabricate citations more often — it abstains
more.** Measured on the same 100 cases (seed 11) with the same prompt, via
`scripts/measure_hallucination.py`; compared by
`python scripts/compare_hallucination_models.py`.

| | findings | asserted | withheld | rate | 95% CI |
|---|---|---|---|---|---|
| llama3.1:8b | 500 | 244 | 66 | **27.0%** | [21.9%, 32.9%] |
| llama3.2:3b | 500 | 134 | 33 | **24.6%** | [18.1%, 32.6%] |

Difference +2.4 points, 95% CI [−6.8%, +11.6%], Fisher exact p = 0.627 — **no
detectable difference** on this n. Say that, not "the same".

The trap is the per-finding rate: bad assertions fall from 13.2% to 6.6% of
all findings, which looks like the small model being safer. It is not. The 3b
asserts 134 times where the 8b asserts 244, and answers `unclear` 41% of the
time against 22%. The drop is reticence, not better citation.

Where the 3b is worse is structure. It produced two failure modes the 8b
never produced once in 244 assertions — one assertion with no citation, one
citing a sentence that does not exist — and it broke the output contract 25
times, emitting a bare string where the schema wants an object. That is
well-formed JSON with the right keys and the wrong shape, so it is not a
parse failure; it used to crash the scorer, which now coerces and counts it.
Only 1 of those 25 was a positive assertion, so it barely moves this
measurement, but it will matter anywhere a value is read without a type
check.

Roughly a quarter of what *both* models assert is withheld. **The verifier's
value does not depend on model size**, which is the result worth putting in
the paper. It says nothing about legal correctness (gap 3): a withheld
finding is one whose citation does not hold up, not one whose law is wrong.

**The recital screen over-passes badly on Delhi.** First hand-labelled Delhi
measurement, 40 orders, recital pass only — cut points are still outstanding,
so the segmenter remains unmeasured on Delhi. Score with
`python scripts/score_delhi_labels.py <workbook>`.

| | n | human recites | model AUC | precision | recall | pass rate |
|---|---|---|---|---|---|---|
| **Delhi** (held out) | 40 | 25.0% [14.2, 40.2] | **0.587** [0.320, 0.833] | 22.9% [12.1, 39.0] | 80.0% | **87.5%** [73.9, 94.5] |
| Karnataka (CV) | 37 | 29.7% | 0.762 | 41.7% | 90.9% | — |
| Kerala (CV) | 113 | 16.8% | 0.926 | 55.2% | 84.2% | — |

Two things are solid at n=40 and one is not:

- **The screen over-passes.** It passes 87.5% [73.9, 94.5] of these Delhi
  orders when 25.0% [14.2, 40.2] actually recite. Those intervals are
  disjoint, so this is not a sampling artefact. Confusion matrix: TP 8,
  FP 27, FN 2, TN 3.
- **It performs worse on Delhi than on the courts it was fitted on.** The
  AUC interval [0.320, 0.833] excludes Kerala's 0.926 and the pooled CV
  0.901.
- **It is not established that the screen is useless on Delhi.** That same
  interval also includes chance (0.5), so "no better than chance" is
  consistent with the data but not demonstrated. 10 positives is thin. Do
  not quote 0.587 without the interval.

Delhi's *base rate* is unremarkable — 25% sits between Kerala's 16.8% and
Karnataka's 29.7%. What differs is the screen's behaviour on it, which
explains the 53.9%-vs-20% gap that honest gap 1 recorded without
explaining: the corpus-wide 53.9% is inflated by Delhi, where the screen
passes almost everything.

**Consequence for the retrieval index.** 941 of its 1,452 cases are Delhi.
Extrapolating this precision, roughly 215 of them genuinely recite the
allegations [114, 367] — an extrapolation from n=40, so wide, but it means a
large share of indexed Delhi cases may offer a facts span with no
allegations in it. Retrieval quality for Delhi comparables is the thing to
re-examine, and `similarity_percentile` will not reveal this: a neighbour
with no allegations can still be textually near.

Two of the ten true recitals were missed by the model. The annotator left
'allegations first appear at' blank, so whether the 900-character preview
window caused those two is untested.

## Honest gaps (do not paper over these)

1. **Segmenter and recital model are untested on Delhi**, which is half the
   corpus. 53.9% passes the recital screen vs 20% measured on annotated
   Karnataka/Kerala data. **Hand-labelling ~40 Delhi orders is the highest-value
   next task.** The batch is drawn and waiting to be labelled — see below.
2. **Marker stats were measured on judgments, applied to case files.** A live
   FIR is a different document at a different stage. Transfer is assumed, not
   validated. Weakest link in the live-case path.
3. **Extraction quality is unevaluated** — no gold standard for the five
   ingredients. Grounding proves traceability, not correctness.
4. **No lawyer has validated anything.** Schema, markers, doctrinal priors are
   the author's reading. An earlier "advocate review" in the project history was
   actually Claude-generated and was retracted; do not cite it.
5. **`documentary_evidence` contradicts doctrine** (+13.0%, favours quashing)
   and is not explained. Stated on the argument's face rather than suppressed.
6. Delhi outcome labels are entirely rule-derived; 1 Karnataka bench of 3;
   Kerala/Karnataka 2021–24 are 900/year samples, not censuses.

## House style

- Every reported figure carries its denominator and, where relevant, its CI.
- Negative results are reported, not buried: InLegalBERT gave no significant
  gain over TF-IDF (p = 0.54–0.64); a TF-IDF classifier did not beat the
  dispositive-language rule (87.4% vs 88.3%, p = 0.602).
- Comments explain *why*, especially where a choice was forced by a wrong
  result. Those comments are the paper's methods section in draft.
- Tests encode invariants, not implementation. When a test fails, decide which
  is wrong before changing either.

## Next tasks, in order

1. Label ~40 Delhi orders for cut point and recital; re-measure per court.
   **In progress.** `data/labelled/delhi_cutpoints_batch.xlsx` holds 40 Delhi
   orders drawn with seed 0 from the 1,316 with >= 7 sentences (99.2% of
   Delhi), one sheet each, 0-based numbering matching `cuts.json`.
   `scripts/make_delhi_labelling_batch.py` regenerates it and
   `scripts/score_delhi_labels.py` scores the filled-in copy per court.

   The workbook is **blind on purpose**: no prediction, score or cut point
   appears in it, and the generator never imports the models. Do not add a
   prediction column, do not pre-fill a cell, and do not quote the model's
   pass rate on this sample to the annotator before the labels are in — a
   label elicited next to a prediction measures agreement with the
   prediction. The scorer prints Delhi as held-out and Kerala/Karnataka
   under `evaluate.py`'s grouped CV, because the shipped models were trained
   on those two courts and their in-sample figures are not a comparator.
2. Validate marker transfer from judgments to case-file documents.
3. Draft the Q2 paper: corpus + stratification finding + segmenter.
4. Expert review of the ingredient schema and marker set, when an advocate is
   available.
