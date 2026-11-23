# ALIS Quashing Corpus v2

A corpus of **2,692 Indian High Court judgments** on petitions to quash criminal
proceedings in cheating / fraud cases, with outcome labels. Built for the ALIS
(Automated Legal Ingredient Scrutiny) project.

| | |
|---|---|
| Cases | 2,692 |
| Courts | Delhi, Kerala, Karnataka (3 High Courts) |
| Years | 2020–2024 |
| Text volume | 27.0 MB extracted text |
| Labelled outcomes | 2,314 (1,061 court-recorded, 1,253 rule-derived) |
| Abstained / unlabelled | 378 (14.0%) |

## Composition

| Court | 2020 | 2021 | 2022 | 2023 | 2024 | Total | Case type |
|---|---|---|---|---|---|---|---|
| Delhi | 393 | 74 | 116 | 348 | 395 | 1,326 | `CRL.M.C.` |
| Kerala | 321 | 150 | 103 | 141 | 117 | 832 | `Crl.MC` |
| Karnataka | 132 | 94 | 93 | 94 | 121 | 534 | `CRL.P` |

## Source and licence

Derived from the **`indian-high-court-judgments`** dataset on the AWS Open Data
Registry (maintained by Dattam Labs), licensed **CC-BY-4.0**. Judgment PDFs are
public records of the Indian judiciary, retrieved from the eCourts services.

Any use of this corpus must retain attribution to the upstream dataset. This
derived corpus is released under the same CC-BY-4.0 terms.

Every row carries `s3_pdf_key`, the exact upstream object path, so any case can
be traced back to its source PDF and the corpus can be rebuilt from scratch.

## How it was built

1. **Metadata pull.** `metadata/parquet/year=YYYY/court=CODE/bench=NAME/metadata.parquet`
   for each court-year.
2. **Docket filter.** Each High Court files s.482 CrPC quashing petitions under a
   different case type, so the filter is court-specific, matched on `title`:
   Delhi `CRL.M.C.`, Kerala `Crl.MC`, Karnataka `CRL.P`.
3. **PDF retrieval and text extraction.** Individual PDFs fetched from
   `data/pdf/year=.../court=.../bench=.../`, text extracted with `pdftotext`.
4. **Content filters** applied to the full extracted text, not metadata:
   - fraud/cheating markers (ss. 420, 318, 406, 409, 467, 468, 471 BNS/IPC, or
     cheating / fraud / forgery / misappropriation / dishonesty language)
   - quashing markers (quash, s.482 CrPC, s.528 BNSS)
   - bail exclusion (anticipatory bail, ss. 438/439, bail application) unless
     quashing language is also present
   - garbling detector: rejected if >8% of characters are non-printable or
     non-ASCII (catches scanned/OCR-failed documents)
   - minimum 500 characters of extracted text
5. **Deduplication** on CNR, then on an MD5 hash of the first 4,000 whitespace-
   stripped characters. 103 duplicates removed from 2,795.

### Why metadata-only filtering does not work

An earlier attempt filtered on the metadata `description` field and yielded only
30 candidates across five courts. The `description` column averages 288
characters and contains only the judgment header (court name, case number,
coram) — statutory section numbers appear in the judgment body, never in the
snippet. `raw_html` (mean 1,308 chars) adds only the PDF link. **Section-level
filtering of this dataset requires retrieving the PDFs.**

### Docket purity varies sharply by court

Sampling 200 random orders per court from each court's quashing docket:

| Court | Case type | Docket size (2020) | Bail contamination | Usable rate |
|---|---|---|---|---|
| Delhi | `CRL.M.C.` | 1,404 | 2.5% | 31.0% |
| Madras | `CRL OP` | 18,447 | 56.1% | 5.6% |
| P&H | `CRM-M` | 32,300 | 16.8% | 1.9% |
| Gujarat | `CR.MA` | 16,893 | 41.0% | 1.0% |

Kerala separates bail into a distinct `Bail Appl.` docket, so `Crl.MC` is clean.
Karnataka, Gujarat, Madras and P&H file bail and quashing under the same case
type. Madras, P&H and Gujarat were measured but **excluded** from v2: their
yield per PDF retrieved did not justify the transfer cost, and P&H additionally
showed ~20% unreadable PDFs.

Delhi PDFs are born-digital: **zero garbled documents** across all 1,326 cases.
Karnataka shows 23.6% garbling, Kerala 1.2%.

## Outcome labels

Two independent label sources, kept in separate columns:

- **`outcome_court_recorded`** — from the court's own `disposal_nature` field.
  Populated for 100% of Karnataka and Kerala cases (n=1,061). **Empty for all
  1,326 Delhi cases** — Delhi does not publish this field in the upstream data.
- **`outcome_text_derived`** — a rule over the final 3,000 characters of the
  judgment, matching **dispositive** language, and **abstaining** (`unclear`)
  when it finds no dispositive phrase.

`outcome_label` takes the court-recorded value where available and falls back to
the rule; `outcome_source` records which was used (`court_recorded`,
`rule_derived`, or `unlabelled` where the rule abstained).

### Label validation, measured against court records (n=1,061)

The rule is evaluated against the court's own disposition on the 1,061 cases
where both exist. **Abstentions are counted as errors**, not excluded:

| | rule: allowed | rule: dismissed | rule: abstained |
|---|---|---|---|
| **court: allowed** (740) | 664 | 10 | 66 |
| **court: dismissed** (321) | 7 | 273 | 41 |

| Metric | Value |
|---|---|
| Accuracy, abstentions counted as errors | **88.3%** |
| **Precision when the rule commits** (n=954) | **98.2%** |
| — predicted `allowed` | 99.0% (n=671) |
| — predicted `dismissed` | 96.5% (n=283) |
| Abstention rate | 10.1% |
| Recall on dismissals | 85.0% |

> **Correction.** An earlier version of this datasheet reported 98.1% agreement
> on n=884. That figure excluded cases where the text label was ambiguous, which
> silently dropped the hard cases and inflated the result; the true accuracy of
> that earlier rule was **81.7%**, with only 53% recall on dismissals. The cause
> was a pattern matching `quash the FIR` — the **relief prayed for**, which
> appears in the header of dismissed judgments too, rather than the relief
> granted. The repaired rule above matches only dispositive constructions.
> Any figure quoted as "precision when committed" must be reported together with
> its abstention rate.

### A classifier does not beat the rule

A TF-IDF (1–3 gram) + logistic regression model was trained on the same 1,061
labels and evaluated with **cross-court** grouped CV (train on one court, test on
the held-out other):

| | Accuracy | Karnataka held out | Kerala held out |
|---|---|---|---|
| Repaired rule | **88.3%** | **92.4%** | 85.7% |
| TF-IDF + LogReg | 87.4% | 82.6% | **90.3%** |

Macro-F1 for the model is 0.851. Wilcoxon signed-rank on per-case correctness:
**p = 0.602** — no significant difference (model better on 90 cases, worse on
100). The model also transfers poorly across jurisdictions, losing ~10 points on
held-out Karnataka, because dispositive phrasing is court-specific.

The rule is therefore used for labelling: it is no worse, it is interpretable,
and it abstains rather than guessing — which matters for a legal tool, where a
declared "unclear" is safer than a confident wrong label.

## Known finding: jurisdictional divergence

Allow rate for fraud quashing petitions, court-recorded labels only:

| Court | Allow rate | n |
|---|---|---|
| Kerala | 83.0% | 652 |
| Karnataka | 48.7% | 409 |

Kerala exceeds Karnataka in **every one of the five years**. Decomposing by
whether the judgment mentions settlement/compromise:

- Kerala's allowed cases are 81.1% settlement-linked; Karnataka's 42.7%.
- Excluding settlement-linked cases: Karnataka 40.9%, Kerala 57.6% (n=279, 177).

So roughly half the raw 34-point gap is explained by settlement practice, and
~17 points remain. The `settlement_linked` flag is regex-derived and should be
treated as approximate; the outcome labels are the validated quantity.

## Columns

| Column | Description |
|---|---|
| `case_id` | Stable corpus ID, e.g. `DEL-2023-0101` |
| `cnr` | Court's CNR number (national case identifier) |
| `court_name`, `court_code`, `bench` | Court and upstream partition keys |
| `year` | Year partition of the upstream dataset |
| `title` | Case title: case type, number, parties |
| `judge`, `decision_date` | As published upstream (may be empty) |
| `disposal_nature` | Raw court disposition string (empty for Delhi) |
| `outcome_label` | `allowed` / `dismissed` / `unclear` |
| `outcome_source` | `court_recorded` / `text_derived` / `unlabelled` |
| `outcome_court_recorded` | Normalised court disposition, or empty |
| `outcome_text_derived` | Label from judgment text |
| `settlement_linked` | Judgment mentions settlement/compromise (approximate) |
| `n_chars` | Length of extracted text |
| `s3_pdf_key` | Upstream object path, for traceability |
| `full_text` | Extracted judgment text |

## Limitations

- **Three courts, not all of India.** Delhi, Kerala and Karnataka only. Findings
  do not generalise to High Courts not sampled.
- **Not a census.** Karnataka and Kerala years 2021–2024 are random samples of
  900 orders per court-year, not complete dockets. Delhi is the complete
  `CRL.M.C.` docket for each year except 2024 (capped at 1,000). Counts are
  therefore **not** comparable as case volumes between courts.
- **Karnataka covers one bench only** (`karnataka_bng_old`); Dharwad and
  Kalaburagi are not included.
- **Case populations are not perfectly comparable.** Karnataka's `CRL.P` docket
  mixes bail petitions that the bail filter removes imperfectly; Kerala's is
  natively clean. Residual composition differences may contribute to the
  divergence finding.
- **Text extraction is lossy.** `pdftotext` output retains no layout; tables and
  marginal annotations may be garbled or reordered. The garbling filter removes
  the worst cases but does not guarantee clean text.
- **378 cases (14.0%) carry no outcome label** — no court-recorded disposition
  and the rule abstained. 196 of these are Delhi.
- **Label coverage is 86.0%**, and the two label sources are not equally
  trustworthy. Report court-recorded (n=1,061) and rule-derived (n=1,253)
  results separately; do not pool them into a single accuracy claim.
- **Delhi's labels are entirely rule-derived** and its 86.5% derived allow rate
  has no court-recorded figure to check it against. Treat Delhi allow rates as
  provisional.
- **`settlement_linked` is a keyword flag**, not an adjudicated ground of
  decision. It will fire on judgments that merely discuss settlement.
- **Year coverage is uneven** (2021 and 2022 are thinner), reflecting upstream
  data availability.

## Reproducing

```
pilot_scripts/build_corpus.py   COURT CODE BENCH YEAR TITLE_REGEX [LIMIT]
pilot_scripts/package_dataset.py
```

Requires `aws` CLI (anonymous access, `--no-sign-request`) and `pdftotext`.
