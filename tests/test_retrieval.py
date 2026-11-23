"""Retrieval, score calibration and base-rate honesty."""
import json
import re
import pathlib

import numpy as np
import pytest

from alis.retrieval import CaseIndex, Neighbour

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def index():
    return CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                     ROOT / "models" / "corpus_embeddings.npy")


def test_index_and_embeddings_are_aligned(index):
    assert len(index) == len(index.embeddings)
    assert index.embeddings.shape[1] == 768


def test_embeddings_are_l2_normalised(index):
    norms = np.linalg.norm(index.embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_neighbours_are_ranked_and_exclude_the_query(index):
    cid = index.cases[0]["id"]
    nb = index.similar_to_case(cid, k=6)
    assert len(nb) == 6
    assert all(n.case_id != cid for n in nb)
    sims = [n.similarity for n in nb]
    assert sims == sorted(sims, reverse=True)


def test_percentile_is_calibrated_against_the_corpus(index):
    """Raw cosine is compressed, so the reported score must be a percentile."""
    median_background = float(np.median(index._bg))
    assert 45 <= index.percentile(median_background) <= 55
    # a top neighbour must land far above the median pair
    top = index.similar_to_case(index.cases[0]["id"], k=1)[0]
    assert top.similarity_percentile > 95
    # and the raw cosine must be much less impressive than it looks
    assert top.similarity - median_background < 0.1


def test_base_rate_counts_only_labelled_cases():
    nb = [
        Neighbour("a", "t", "Delhi", "", 0.9, [], outcome="allowed",
                  outcome_source="rule_derived"),
        Neighbour("b", "t", "Delhi", "", 0.9, [], outcome="dismissed",
                  outcome_source="court_recorded"),
        Neighbour("c", "t", "Delhi", "", 0.9, [], outcome="unclear",
                  outcome_source="unlabelled"),
    ]
    br = CaseIndex.base_rate(nb)
    assert br.n_retrieved == 3
    assert br.n_labelled == 2          # the unclear case must not count
    assert br.allowed == 1 and br.dismissed == 1
    assert br.allow_rate == 0.5


def test_base_rate_is_none_rather_than_zero_when_nothing_is_labelled():
    nb = [Neighbour("a", "t", "Delhi", "", 0.9, [], outcome="unclear",
                    outcome_source="unlabelled")]
    br = CaseIndex.base_rate(nb)
    assert br.allow_rate is None
    assert not br.reliable
    assert any("no rate" in c.lower() for c in br.caveats())


def test_small_samples_are_flagged_unreliable():
    nb = [Neighbour(str(i), "t", "Delhi", "", 0.9, [], outcome="allowed",
                    outcome_source="court_recorded") for i in range(19)]
    br = CaseIndex.base_rate(nb)
    assert br.allow_rate == 1.0
    assert not br.reliable                      # 19 < 20
    assert any("too few" in c for c in br.caveats())
    nb.append(Neighbour("x", "t", "Delhi", "", 0.9, [], outcome="allowed",
                        outcome_source="court_recorded"))
    assert CaseIndex.base_rate(nb).reliable     # 20 is enough


def test_rule_derived_labels_are_disclosed():
    nb = [Neighbour(str(i), "t", "Delhi", "", 0.9, [], outcome="allowed",
                    outcome_source="rule_derived") for i in range(25)]
    br = CaseIndex.base_rate(nb)
    assert any("rule-derived" in c for c in br.caveats())


def test_cross_court_comparables_are_marked_persuasive_only():
    nb = [Neighbour("a", "t", "Kerala", "", 0.9, [], outcome="allowed",
                    outcome_source="court_recorded"),
          Neighbour("b", "t", "Karnataka", "", 0.9, [], outcome="dismissed",
                    outcome_source="court_recorded")]
    br = CaseIndex.base_rate(nb)
    assert set(br.by_court) == {"Kerala", "Karnataka"}
    assert any("persuasive" in c for c in br.caveats())


def test_settlement_heavy_rates_are_qualified():
    nb = [Neighbour(str(i), "t", "Kerala", "", 0.9, [], outcome="allowed",
                    outcome_source="court_recorded", settlement_linked=True)
          for i in range(25)]
    br = CaseIndex.base_rate(nb)
    assert any("settlement" in c for c in br.caveats())


def test_indexed_cases_carry_provenance(index):
    """Every indexed case must be traceable to its source PDF."""
    missing = [c["case_id"] for c in index.cases if not c.get("s3_pdf_key")]
    assert not missing, f"{len(missing)} indexed cases have no source key"


#: A disposition reported by a party or stated conditionally is legitimately
#: part of the facts ("the complainant has no objection if this petition is
#: allowed"). Only the court's own unconditional ruling must be excluded.
CONDITIONAL = re.compile(
    r"\b(?:if|in case|in the event|should|prayer|prays?|seeks?|sought|"
    r"no objection|submits?|submitted|contends?|would be|may be|cannot be|"
    r"not be|liable to be|deserves? to be)\b", re.I)
DISPOSITION = re.compile(r"petitions?\s+(?:is|are)\s+(?:hereby\s+)?"
                         r"(?:allowed|dismissed)", re.I)


def test_facts_span_excludes_the_courts_own_disposition(index):
    """The cut must leave the court's unconditional ruling out of the facts."""
    leaks = []
    for c in index.cases:
        facts = " ".join(c["sents"][: c["cut"]])
        for m in DISPOSITION.finditer(facts):
            window = facts[max(0, m.start() - 90):m.start()]
            if not CONDITIONAL.search(window):
                leaks.append((c["case_id"], facts[max(0, m.start() - 70):m.end() + 10]))
                break
    # a handful of segmentation misses are expected (the segmenter is 29-31/77
    # exact depending on the scikit-learn version it was fitted under); the
    # invariant is that leakage stays rare, not that it is zero.
    rate = len(leaks) / len(index.cases)
    assert rate < 0.02, (
        f"{len(leaks)}/{len(index.cases)} ({rate:.1%}) facts spans contain an "
        f"unconditional disposition; e.g. {leaks[:3]}")


# ------------------------------------------- torch-free retrieval fallback

TFIDF = ROOT / "models" / "tfidf_retrieval.joblib"


@pytest.mark.skipif(not TFIDF.exists(),
                    reason="run scripts/build_corpus_index.py first")
class TestTfidfFallback:
    """The path taken when torch is absent, which is the default install."""

    @pytest.fixture(scope="class")
    @classmethod
    def idx(cls):
        i = CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                      ROOT / "models" / "corpus_embeddings.npy")
        assert i.attach_tfidf(TFIDF)
        return i

    def test_index_reports_that_it_is_available(self, idx):
        assert idx.has_tfidf

    def test_text_retrieval_returns_ranked_neighbours(self, idx):
        nb = idx.similar_to_text(
            "The accused represented that he was the authorised developer and "
            "induced the complainant to pay Rs. 18,50,000 by cheque.", k=10)
        assert len(nb) == 10
        sims = [n.similarity for n in nb]
        assert sims == sorted(sims, reverse=True)

    def test_neighbours_carry_the_same_fields_as_the_neural_path(self, idx):
        n = idx.similar_to_text("cheating and criminal breach of trust", k=1)[0]
        assert n.case_id and n.title and n.court
        assert n.s3_pdf_key
        assert n.outcome in ("allowed", "dismissed", "unclear")
        assert 0 <= n.similarity_percentile <= 100

    def test_scores_are_percentile_calibrated_in_their_own_space(self, idx):
        """TF-IDF cosines are not comparable to InLegalBERT cosines."""
        nb = idx.similar_to_text("agreement to sell flat advance payment", k=5)
        assert nb[0].similarity_percentile >= nb[-1].similarity_percentile

    def test_base_rate_works_identically_on_the_fallback_path(self, idx):
        nb = idx.similar_to_text("false representation inducing payment", k=40)
        br = CaseIndex.base_rate(nb)
        assert br.n_retrieved == 40
        assert br.n_labelled <= 40
        if br.n_labelled:
            assert 0.0 <= br.allow_rate <= 1.0

    def test_missing_index_raises_rather_than_returning_nothing(self):
        bare = CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                         ROOT / "models" / "corpus_embeddings.npy")
        assert not bare.has_tfidf
        with pytest.raises(RuntimeError):
            bare.similar_to_text("anything", k=5)

    def test_attach_reports_failure_instead_of_raising(self, tmp_path):
        bare = CaseIndex(ROOT / "data" / "corpus" / "cases.json",
                         ROOT / "models" / "corpus_embeddings.npy")
        assert bare.attach_tfidf(tmp_path / "nope.joblib") is False
        assert not bare.has_tfidf
