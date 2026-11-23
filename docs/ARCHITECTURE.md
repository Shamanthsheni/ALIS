# Architecture

## Design premise

The ordering of stages is the contribution, not any individual model.

A language model handed a complete judgment and asked whether the ingredients
of cheating are made out will answer correctly far more often than its
reasoning warrants, because the judge's conclusion is in the document it was
given. Removing that conclusion before analysis is what makes the remaining
judgement meaningful — and locating it reliably is a learned task, not a
pattern match.

Everything downstream follows from that: the boundary model exists so the
extractor can be trusted; the grounding verifier exists because the extractor
cannot be.

## Stages

### 1. Sentence splitting — `alis/sentences.py`

Indian judgments break naive sentence splitters. `Crl.P. No.371/2020`,
`Sec.482 Cr.P.C.`, `Sri.Venugopal` each contain full stops that do not end a
sentence. Abbreviations are masked before splitting and restored afterwards,
and fragments below a clause-length floor are reattached, since a bare `4.`
from a numbered paragraph is citation debris rather than a sentence.

The cause-title block preceding `ORDER` or `JUDGMENT` is stripped: it carries
party names and addresses but no allegations, and in Kerala orders it can run
to ten sentences.

### 2. Reasoning-boundary detection — `alis/segmenter.py`

Two stages, because the task has structure a classifier alone ignores.

A sentence classifier scores P(reasoning) independently per sentence from
TF-IDF bigrams plus seven lexical indicators. A changepoint decoder then picks
the single split `k` maximising

    Σ_{i<k} log(1 − p_i) + Σ_{i≥k} log p_i

the maximum-likelihood boundary under an independence assumption. The
constraint that a document has exactly one boundary is information the task
supplies for free; thresholding discards it, and on held-out data that costs
roughly eight exact matches in 77 documents.

**Relative position is deliberately excluded.** The boundary sits at a median
0.57 of the way through an order, and a classifier given that feature leans on
it instead of reading the sentence. Adding it degrades every metric — exact
match 29 → 25 and mean error 1.8 → 2.4 under scikit-learn 1.7.2; 31 → 26 at
the same mean errors under 1.9.1. The prior is real but weaker than it looks
in aggregate, and the variance it ignores is exactly where documents are hard.

Re-run with `python scripts/ablate_position.py`. The loss holds for all three
ways of encoding position — raw sentence index plus relative position, relative
position alone, and a rescaled index — so it is not an artefact of feeding an
unscaled 0–59 index to a model whose other features lie in 0–1. On 77
documents the per-document Wilcoxon does not reach significance (p = 0.185),
so the exclusion rests on the consistent direction and the worse mean error,
not on that test.

### 3. Recital detection — `alis/triage.py`

A document-level screen over the opening 900 characters. Most quashing orders
contain no allegations; applying ingredient analysis to them produces
confident output about nothing.

A lexical heuristic over allegation verbs, monetary amounts and party mentions
reaches ROC-AUC 0.616 — barely above chance. The supervised model reaches
0.901 on the same labels. The distinguishing evidence is lexical but not
reducible to a marker list, which is the same finding as in stage 2.

### 4. Ingredient extraction — `alis/extractor.py`

Five elements derived from the statute as applied in quashing jurisprudence:
deception, dishonest intention at inception, first limb (delivery of property
or valuable security), second limb (induced act or omission causing harm), and
specific role of the accused.

Two schema decisions worth noting. The civil/criminal characterisation is
**not** an ingredient — it states the conclusion a court reaches, and
including it in the list causes it to absorb the other labels. Delivery is
**split into its two statutory limbs**, because 318(4) requires delivery of
property or a valuable security while 318(1)'s second limb requires no
delivery at all; a complaint pleading only second-limb facts may be charged
under the wrong provision, and a single delivery label cannot represent that.

Dishonest intention carries a four-way scale — bare assertion, facts that
could support, facts that cut against, absent — rather than present/absent,
because the threshold between an assertion and pleaded facts is precisely
where annotators diverge, and a binary label hides that divergence instead of
recording it.

### 5. Grounding verification — `alis/grounding.py`

The component that distinguishes this system from prompting a model directly.

Every finding must cite a sentence index and quote its wording. The verifier
checks that the index exists and that the quoted content words overlap the
cited sentence above a threshold. Existence is checked strictly; wording
leniently, since models paraphrase when quoting — substantive invention is
caught by the overlap floor.

A positive finding whose citation fails is **demoted to unclear**, not
corrected, not softened, and the demotion is reported. The system's output
therefore distinguishes three states a prompted model conflates: established,
absent, and *asserted but unsupportable*.

### 6. Retrieval — `alis/retrieval.py`

InLegalBERT mean-pooled embeddings, L2-normalised, exact cosine search.
Embeddings are computed over the **facts span only**, so neighbours share what
was alleged rather than how it was decided — the obvious implementation, which
embeds whole judgments, retrieves cases that were disposed of similarly, which
is not the same thing and is less useful.

At corpus scale an exact search costs under a millisecond, so no approximate
index is used.

## Substitutability

Each stage sits behind a narrow interface. The language model is the most
visibly replaceable — four backends ship, including a local one and an
offline stub — but the same holds for the encoder (the index stores vectors,
not a model) and the classifiers (joblib bundles loaded by path).

The grounding verifier is the one component that cannot be swapped out
without changing what the system claims to do.

## A note on what the language model contributes

An examiner is entitled to ask which part is the model's work. The answer is
stage 4 alone, and only its proposals: the boundary that defines its input,
the screen that decides whether it should run, the verification that decides
whether its output survives, and the retrieval shown alongside are all
components built and measured here. Replacing the model with the offline stub
leaves a system that abstains on every ingredient — correct behaviour, and a
demonstration that the surrounding machinery is doing the work it claims.

---

## Live-case path

`alis/ingest.py` — turns a lawyer's own documents into anchored sentences.
Text layer per page via `pdftotext`; any page yielding under 120 characters is
rasterised at 300dpi and read by `tesseract`. Which path was used is recorded
per page and surfaced in every citation, because a lawyer relying on a quote
should know whether a machine read it.

Page attribution is resolved through an offset map rather than by splitting
each page separately: pages are concatenated with their start offsets
recorded, sentences are split across the join, and each is attributed to the
page containing its first character. Splitting per page would cut a sentence
that straddles a page break into two fragments citing neither page correctly.

`alis/markers.py` — 15 interpretable case features, each a regex a lawyer can
read and judge. Matching is negation-aware: Indian judgments state the absence
of a feature in the words used to state its presence, and without this the
measured associations invert. Each marker declares the side it is expected to
help, so that a measured direction contradicting doctrine is visible rather
than silently absorbed.

`alis/livecase.py` — detects the stratum (settlement or contested), attaches
the association measured in *that* stratum, retrieves comparables, computes a
base rate with its denominators, and builds arguments for both sides.

Arguments are derived from measured associations by default rather than
written by a language model. Each carries the record sentence that triggered
it, its page, and the count of comparable cases behind it, so the path from
evidence to claim is visible end to end and no point can be invented. A
language model may add further points, but each must pass the same grounding
verification used on decided orders, and one whose citation fails is discarded
rather than softened. The system runs complete without any model configured,
which is also what makes it demonstrable offline.

Where a marker's measured direction is significant, non-circular, and opposed
to its doctrinal prior, the argument is moved to the side the data supports and
the conflict is stated in the argument itself. An earlier version assigned the
side from doctrine while attaching the measured figure, which produced
prosecution arguments whose own statistics favoured the defence.
