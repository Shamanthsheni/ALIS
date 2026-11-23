# Limitations

Stated plainly. Each of these is something a reader is entitled to raise.

## Annotation

**Primary labels come from one annotator.** All 77 boundaries were placed by a
single person, with a second annotator covering a 20-document overlap
(κ = 0.924). The overlap shows the task is well defined and gives a ceiling,
but it does not correct systematic bias in the 57 singly-annotated documents.
The +0.80 sentence offset observed between annotators suggests such a bias is
plausible and of roughly that magnitude.

**Annotator independence is asserted, not verified.** The second annotator
worked from written instructions requiring independence. The process was not
instrumented, and κ would be inflated if those instructions were not followed.

**Annotator legal background is not recorded.** Whether annotators hold legal
training materially affects how the labels should be read, and should be
stated in any write-up.

**Recital labels are single-pass and noisy.** At least one confirmed error in
30 positives, with three further candidates surfaced by model disagreement.

## Scale and scope

**n = 77 boundary annotations, 150 recital labels.** Small. Two or three
documents move the headline segmentation figures.

**One year, two High Courts.** All orders are 2020 filings from Karnataka and
Kerala. Drafting convention varies by court and by individual judge, and the
two courts here already differ noticeably in order length and structure.
Generalisation beyond them is untested.

**Quashing petitions mentioning cheating only.** Whether the reasoning
boundary behaves similarly in civil appeals or writ petitions is unknown.

## Task formulation

**The boundary is sometimes not a point.** In longer orders counsel's
submissions sit between the facts and the reasoning, and in some the
allegations are recited *after* the submissions. A single cut index cannot
represent that structure; three orders were marked undecidable for related
reasons. A four-way segmentation — header, facts, submissions, reasoning —
would be more faithful.

**Sentence splitting is rule-based** and introduces its own errors, especially
around citations and running page headers embedded in these PDFs. Boundary
error is measured in sentences, so splitter errors propagate into the metric.

## Evaluation

**The lexical baseline is ours.** Built by the same author and possibly weaker
than one built by someone invested in defending it. Its three revisions, and
that it beats the positional baseline on exact match, are offered as evidence
of good faith rather than proof.

**Extraction quality is not measured.** The grounding verifier establishes that
a finding is *traceable*, not that it is *correct*. No gold standard exists for
the five ingredients, so the system's legal judgement is unevaluated. This is
the single largest gap, and closing it requires expert annotation that was not
available.

**The grounds-of-quashing classification is heuristic.** Regex over the tail of
each judgment, assigning one ground per case where courts often give several.
Triage for human review, not a result.

## Scope of claims

This system does not determine whether cheating is made out. It isolates the
allegations, screens whether any were stated, proposes which statutory
ingredients the allegations address, and declines to assert anything it cannot
trace to a sentence. The legal judgement remains the reader's.

---

# Added with corpus v2 (2,692 cases, three courts)

**The annotated data has not caught up with the corpus.** The segmenter (77
documents) and the recital classifier (150 orders) were annotated on Karnataka
and Kerala orders only. They are now applied to 1,326 Delhi judgments that no
annotator has seen. The clearest symptom: 53.9% of the corpus passes the recital
screen, against the 20% measured on the annotated sample. Delhi orders may
genuinely recite allegations more often — they are longer and more formulaic —
but that has not been verified by hand, and the alternative explanation, that
the classifier mis-fires on an unseen drafting convention, has not been excluded.
**Annotating a Delhi sample is the single highest-value next step.**

**Delhi has no court-recorded outcomes.** The upstream `disposal_nature` field is
empty for all 1,326 Delhi cases. Every Delhi label is rule-derived, and there is
no court-recorded figure to validate it against. Delhi's 86.5% derived allow rate
should be treated as provisional, and results should be reported split by label
source rather than pooled.

**An earlier reported figure was wrong.** Label agreement was first reported as
98.1% on n=884. That measurement excluded cases where the text label was
ambiguous, which removed the hard cases; the true accuracy of that rule was
81.7%, with 53% recall on dismissals. The cause was a pattern matching
`quash the FIR` — the relief *prayed for*, which appears in the headers of
dismissed judgments — rather than the relief granted. The repaired rule matches
only dispositive constructions and is reported as 88.3% accuracy / 98.2%
precision-when-committed / 10.1% abstention. **Precision figures here are
meaningless without their abstention rate.**

**Abstention is not randomly distributed.** It clusters by fact pattern: for a
query that is itself unlabelled, 38.6% of its ten nearest neighbours are also
unlabelled, against a 10.1% corpus baseline. Short formulaic settlement orders
are systematically both similar to each other and hard to label. So for some
fact patterns the system can retrieve comparables but cannot give a base rate at
all. It reports this as unknown rather than guessing, but the gap is not uniform
across case types.

**Raw similarity is not interpretable and is never displayed.** Pairwise cosine
over 600 random cases averages 0.942 (sd 0.023): judgments in one narrow area of
law, embedded by a legal-domain model, are all alike. A neighbour at 0.986 is
only about 2 sd above an arbitrary pair, so presenting it as "98.6% similar"
would materially mislead. Scores are reported as percentiles against the
corpus's own distribution. The percentile is honest about *rank* and still says
nothing about whether two cases are legally analogous.

**Counts are not comparable between courts.** Delhi is the complete `CRL.M.C.`
docket per year; Karnataka and Kerala 2021–2024 are random samples of 900 orders
per court-year. Karnataka covers one bench (`karnataka_bng_old`) of three.
Nothing here supports a claim about relative case volumes.

**The divergence finding is observational.** Kerala allows 83.0% against
Karnataka's 48.7% on court-recorded labels, consistently across five years.
Roughly half is attributable to settlement practice, measured by a keyword flag
that is itself approximate. The residual gap (57.6% vs 40.9%) is not adjusted
for case mix, and the two courts' dockets differ in how cleanly they separate
bail from quashing. This is a difference in observed outcomes, not an
established difference in legal doctrine.

**Madras, Punjab & Haryana and Gujarat were measured and excluded.** Usable
yields of 5.6%, 1.9% and 1.0% respectively, against Delhi's 31.0%, driven by
case types that mix anticipatory bail with quashing (56%, 17% and 41% bail
contamination). The exclusion is an efficiency decision, not evidence that those
courts differ; including them would change the corpus's composition.

---

# Added with the live-case path

**Markers are surface patterns, and they measure association only.** Each is a
regex over judgment text. A judgment that quashes on settlement recites the
settlement; a judgment refusing to quash says the dispute needs evidence. Those
are flagged `circular` and excluded from anything predictive, but the boundary
between circular and substantive is a judgement call, not a measurement.

**Only three markers survive in the merits stratum**: abuse of process
(+24.2%), civil dispute (+14.4%) and documentary evidence (+13.0%), over
n=548. Several markers with large apparent effects over all cases — delay,
multiple victims, forgery — lose significance or fall below the minimum cell
size once settlement cases are removed. The tool reports those as unmeasured
rather than carrying the pooled figure across.

**One measured direction contradicts doctrine and is not explained.**
Documentary evidence on record is associated with *quashing* (+13.0%), where
doctrine would expect it to help the prosecution. A plausible reading is that
the pattern detects a documented commercial transaction, which supports the
civil-dispute characterisation — but that is post-hoc, and it has not been
tested. The tool states the contradiction on the face of the argument instead
of suppressing it.

**Marker associations were measured on judgments, and are applied to case
files.** The statistics come from how a feature appears in a decided order; a
live FIR or chargesheet is a different kind of document written at a different
stage. Transfer between the two is assumed, not validated. This is the
weakest link in the live-case path.

**Stratum detection is keyword-based.** A case file that does not yet mention
settlement may still settle, and an FIR will almost never mention it. A live
case will therefore usually be classified as contested, which is the
conservative direction but not always the right one.

**Retrieval matches allegation text, not ingredient profile.** Comparables are
found by embedding the FIR or complaint narrative. Computing an ingredient
profile for all 1,452 indexed cases would need a language-model pass over the
corpus, which has not been run, so profile-based matching is not implemented.

**OCR fidelity is measured on a clean synthetic scan.** 99.97% character and
99.80% word agreement against the same document's text layer, with one error —
a party's surname, `Iyer` read as `lyer`. Real court documents are
photocopied, faxed, skewed and sometimes in regional scripts; treat the
measured figure as a ceiling. A name corrupted by OCR will propagate into any
quotation drawn from that page, which is why every OCR-derived citation is
labelled as such.

**No lawyer has validated any of this.** The ingredient schema, the marker set,
the doctrinal priors and the argument framing are the author's reading of the
statute and the case law. Expert validation remains the largest outstanding
gap, as it was before the live-case path existed.
