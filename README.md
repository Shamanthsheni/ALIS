# ALIS — Automated Legal Ingredient Scrutiny

Court preparation for cheating cases (BNS 318 / IPC 420) in Indian High Court
quashing petitions.

A lawyer loads the case file they actually hold — FIR, complaint, chargesheet,
scanned or photographed — and ALIS reports where the case is weak, how
comparable cases went, what each side will argue, and what the record is
missing. **Every point names the page of the record it came from, and every
rate is a count of comparable cases shown with its denominator.** Nothing is
asserted that cannot be traced.

It also analyses decided orders, which is where the models were trained and
measured.

> **Licence is split.** The code is MIT. The corpus in `data/` and the
> artefacts in `models/` are **CC-BY-4.0 and must keep their attribution** —
> they derive from the
> [Indian High Court Judgments dataset](https://registry.opendata.aws/indian-high-court-judgments/)
> (Dattam Labs, AWS Open Data Registry). See [LICENSE](LICENSE) for the code
> and [LICENSE-DATA](LICENSE-DATA) for the corpus, which also records what was
> changed and what personal data the public record carries.

---

## The problem

A model given a whole judgment and asked whether cheating is made out is not
reasoning about the case. It is reading the judge's conclusion, which appears
in the same document. Reported accuracies on Indian judgment-prediction tasks
are inflated by exactly this leakage.

A second problem sits underneath it. In an annotated sample of 150 Karnataka
and Kerala quashing orders, **only 20% recite the allegations at all** — the
rest dispose of the case on settlement or a procedural ground without stating
what the accused is said to have done. Any element-level analysis applied to an
unscreened corpus is operating largely on documents that contain no facts to
analyse.

A third problem is that a corpus small enough to hand-build is too small to
answer the question a lawyer actually asks. "How do cases like mine go?" needs
twenty or more comparable cases before the answer is a base rate rather than
noise. That is why the corpus is 2,692 cases across three High Courts and five
years, and why every rate this system reports carries its denominator.

## The approach

**A live case file**

```
FIR · complaint · chargesheet (PDF, scan, photograph)
   │
   ├─ 1  ingestion            text layer, falling back to OCR per page
   │        └─ every sentence anchored to document + page, for citation
   ├─ 2  marker detection     interpretable, negation-aware case features
   ├─ 3  stratum detection    settlement route, or contested on merits
   ├─ 4  fact-pattern retrieval   comparable cases from the corpus
   ├─ 5  base rate            how those comparables went, with denominators
   ├─ 6  dual-stance arguments    top points each side, each one cited
   └─ 7  record gaps          common in comparables, absent here
```

**A decided order**

```
raw order text
   │
   ├─ 1  sentence splitting        abbreviation-aware; Indian citation formats
   ├─ 2  reasoning-boundary model  locate where the court begins to decide
   │        └─ everything after the boundary is WITHHELD from all later stages
   ├─ 3  recital classifier        does this order state any allegations?
   ├─ 4  ingredient extraction     five statutory elements, facts span only
   ├─ 5  grounding verification    every citation checked against the source
   └─ 6  fact-pattern retrieval    similar cases, embedded from facts only
```

Everything but ingredient extraction is this project's own code. Extraction
uses a language model behind a one-method interface and is swappable; its
output is never trusted, only verified, and **the live-case path runs fully
without one** — its arguments are derived from measured corpus associations,
so they cannot hallucinate and the system is demonstrable offline.

## What is actually built here

| Component | What it is | Measured |
|---|---|---|
| Reasoning segmenter | TF-IDF + lexical features → logistic regression → maximum-likelihood changepoint decoder | 29–31/77 exact (scikit-learn version dependent), mean error 1.8 sentences |
| Recital classifier | TF-IDF → logistic regression | ROC-AUC 0.901 |
| Grounding verifier | citation existence + content-word overlap against the cited sentence | 20 unit tests |
| Retrieval index | InLegalBERT embeddings of the **facts span**, exact cosine search, percentile-calibrated scores | 1,452 indexed cases |
| Outcome labelling | dispositive-language rule, abstains when unsure | 98.2% precision when it commits, abstains on 10.1% |
| Base-rate reporting | outcome distribution over comparables, with denominators and caveats | 2,314 labelled cases |
| Document ingestion | per-page text layer with OCR fallback, offset-mapped page anchoring | 99.8% word agreement OCR vs text layer on a clean scan |
| Case markers | 15 interpretable, negation-aware features | 3 significant and non-circular in the merits stratum |
| Dual-stance arguments | derived from measured associations, each cited to a page or a named case | 0 uncited points by construction |
| Pipeline + API | FastAPI service, static web client, no external services | 101 tests |

Human ceiling for the segmentation task, from a double-annotated subset:
**Cohen's κ = 0.924**, 13/20 exact. The model recovers roughly 60% of
attainable exact-match performance.

**Reproducibility note.** `scripts/evaluate.py` refits in-process, and
`LogisticRegression` does not fit identically across scikit-learn releases:
exact-match is 31/77 under 1.9.1 and 29/77 under 1.7.2. Mean error, the
Wilcoxon test, κ and the recital AUC are unchanged, and both figures are far
above the 8/77 midpoint baseline, so no conclusion depends on it. Figures
should be quoted with the environment that produced them. Pickled models are
likewise not portable between those versions, so `run.sh` and `run.ps1`
regenerate `models/` for the local environment before serving.

## Quick start

```bash
pip install -e ".[dev]"
python scripts/train_models.py        # builds models/ from data/labelled/
./run.sh                              # http://localhost:8000
python scripts/build_corpus_index.py  # builds the retrieval index from the corpus
python scripts/measure_markers.py     # measures marker/outcome associations
python scripts/make_specimen_case.py  # builds the demo case file
pytest                                # 120 tests
python scripts/evaluate.py            # regenerates every reported number
```

Without a language model configured the system runs and abstains on every
ingredient — which is the correct output for a component that cannot read the
document. To enable extraction:

```bash
export ALIS_BACKEND=ollama   ALIS_MODEL=llama3.1      # local, no key, no network
export ALIS_BACKEND=anthropic ANTHROPIC_API_KEY=...   # hosted
export ALIS_BACKEND=openai    OPENAI_API_KEY=...      # hosted
```

## Layout

```
alis/          sentences · segmenter · triage · retrieval · extractor
               grounding · backends · embedder · pipeline
api/           FastAPI service
web/           single-page client, served from the API
alis/ingest.py     case-file ingestion, OCR, page anchoring
alis/markers.py    interpretable case features
alis/livecase.py   live-case analysis: stratum, base rate, arguments, gaps
scripts/       train_models · build_corpus_index · measure_markers
               make_specimen_case · evaluate
models/        trained artefacts (built, not committed)
data/labelled/ annotations: boundaries, agreement set, recital labels
data/corpus/   corpus.parquet · index.csv · judgments/*.txt · cases.json · base_rates.json
tests/         unit and integration tests
docs/          architecture and dataset notes
```

## Data

Orders come from the
[Indian High Court Judgments dataset](https://registry.opendata.aws/indian-high-court-judgments/)
(CC-BY-4.0, Dattam Labs). Court judgments are separately reproducible under
s.52(1)(q) of the Copyright Act, 1957.

**2,692 quashing judgments** in cheating/fraud matters, Delhi (1,326), Kerala
(832) and Karnataka (534), 2020–2024. Every row carries `s3_pdf_key`, the exact
upstream object path, so any case traces back to its source PDF and the whole
corpus can be rebuilt with `scripts/` — nothing here is unverifiable.

**2,314 cases carry an outcome label**: 1,061 from the courts' own disposition
field, 1,253 read from the judgment text by a rule that abstains when the
language is not dispositive. 378 are deliberately left unlabelled.

A measured jurisdictional difference, on court-recorded labels only: Kerala
allows **83.0%** of these petitions against Karnataka's **48.7%**, and sits
higher in every one of the five years. Roughly half the gap is settlement
practice — 81.1% of Kerala's allowances mention settlement against Karnataka's
42.7% — and excluding those the gap narrows to 57.6% against 40.9% but does not
vanish. This is the empirical basis for showing a lawyer how another High Court
treats the same fact pattern.

Corpus construction, the docket-purity measurements that drove court selection,
and every exclusion are documented in `docs/DATASET.md`, with counts retained at
each stage.

## Limitations

Stated at length in `docs/LIMITATIONS.md`. In short: 77 double-checked boundary
annotations and 150 recital labels, both drawn from Karnataka and Kerala only;
quashing petitions in cheating matters only; primary annotation by a single
person with a 20-document overlap.

The annotated training data has not caught up with the corpus. The segmenter and
the recital classifier were trained and validated on Karnataka and Kerala and are
**applied to Delhi untested** — 53.9% of the corpus passes the recital screen
against the 20% measured on the annotated sample, and that difference has not
been verified by hand. Delhi's 1,326 outcome labels are entirely rule-derived,
with no court-recorded field to check them against.

Two things were tried and did not work, and are reported rather than buried:
InLegalBERT gave no significant gain over TF-IDF for segmentation (p = 0.54–0.64),
and a TF-IDF classifier did not beat the dispositive-language rule for outcome
labelling (87.4% vs 88.3%, p = 0.602), transferring especially poorly across
courts. Sentence-position features actively degraded the segmenter, from 31
exact to 26, and were removed.

## The stratum finding

The single most consequential number in this corpus is one that pooling hides.

| Stratum | n | Quashed |
|---|---|---|
| Settlement, compromise or repayment mentioned | 1,766 (76%) | **88.1%** |
| Contested on merits | 548 (24%) | **47.8%** |
| Pooled | 2,314 | 78.5% |

Telling a lawyer with a contested case that 78.5% of such petitions succeed
would be misleading by nearly thirty points. ALIS detects which stratum a case
file belongs to and quotes the matching rate.

Stratification also changes what the case features mean. Measured over all
cases, every doctrinal marker appears to favour the prosecution — because
settlement quashings are short orders that discuss no doctrine, so doctrinal
language appears mostly in the contested minority where refusal is common.
Within the merits stratum the markers invert and line up with doctrine:

| Marker | All cases | Merits stratum |
|---|---|---|
| Characterised as a civil dispute | −8.1% | **+14.4%** |
| Alleged abuse of process | +6.3% | **+24.2%** |

A second correction was needed before any of this could be trusted. Indian
judgments state the absence of a feature in the same words used to state its
presence — "the petitioner has no criminal antecedents" — and 89 of 117
mentions of antecedents were negated. Counted naively, criminal antecedents
appeared to *favour* quashing by 17.9 points. Matching is now negation-aware.

Markers whose correlation with the outcome is an artefact of how judgments are
written (settlement, no-objection, "disputed questions of fact") are measured,
reported, and **excluded from anything offered as predictive**.

## What it will not do

It will not tell you whether cheating is made out, and it will not predict your
case. It reports counts of comparable cases, each with how many cases it rests
on, and refuses in several specific ways:

- a base rate over fewer than 20 labelled comparables is flagged unreliable;
- where no comparable has an established outcome, the rate is **unknown**, not zero;
- a marker not measured in the relevant stratum says so rather than implying evidence;
- a model-drafted point whose citation fails verification is discarded, not softened;
- where a marker's measured direction contradicts doctrine, the point moves to the
  side the data supports and the contradiction is stated on its face.

## Licence and attribution

Two licences, because the corpus and the code have different origins.

| Covers | Licence | Obligation |
|---|---|---|
| `alis/` `scripts/` `api/` `web/` `tests/`, top-level config and docs | **MIT** — [LICENSE](LICENSE) | keep the copyright notice |
| `data/` and `models/` | **CC-BY-4.0** — [LICENSE-DATA](LICENSE-DATA) | **keep the attribution below**, and say what you changed |

`models/` sits with the data, not the code: the embeddings and the TF-IDF
matrix are computed from judgment facts spans and the two estimators are
fitted on sentences drawn from the judgments, so every file in it is a
derivative of CC-BY-4.0 material.

The corpus derives from the
[**Indian High Court Judgments** dataset](https://registry.opendata.aws/indian-high-court-judgments/)
on the AWS Open Data Registry, maintained by **Dattam Labs**, licensed
CC-BY-4.0. If you redistribute the corpus or anything built from it, retain
that attribution. A sufficient notice:

> Derived from the Indian High Court Judgments dataset (Dattam Labs, AWS Open
> Data Registry), licensed CC-BY-4.0, via ALIS (Shamanth S, 2026).

Every corpus row carries `s3_pdf_key`, the upstream object path, so any case
traces back to its source PDF. The judgments are also public records of the
High Courts of Delhi, Kerala and Karnataka, separately reproducible under
s.52(1)(q) of the Copyright Act, 1957.

These are real orders in real proceedings and they name real people.
[LICENSE-DATA](LICENSE-DATA) records what the public record carries, including
the handful of orders in which the courts printed contact or account details,
and notes that a copyright licence is not a data-protection clearance.

The specimen case used by the demo and the test fixtures is **fictional** and
was generated by `scripts/make_specimen_case.py`. It is not anyone's file.
