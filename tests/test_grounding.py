"""The grounding verifier is the component that distinguishes ALIS from
prompting a model directly, so it carries the heaviest tests."""
import pytest
from alis.grounding import GroundingVerifier, Verdict

SENTENCES = [
    "The accused represented that the land was free of encumbrance.",
    "The complainant paid Rs.12,00,000 on the strength of that assurance.",
    "The sale deed was never executed.",
]

@pytest.fixture
def v():
    return GroundingVerifier()

def test_accurate_quote_verifies(v):
    c = v.check(SENTENCES, 0, "accused represented the land was free of encumbrance")
    assert c.verdict is Verdict.VERIFIED and c.overlap >= 0.5

def test_paraphrase_within_tolerance_verifies(v):
    c = v.check(SENTENCES, 1, "complainant paid 12,00,000 on that assurance")
    assert c.verdict is Verdict.VERIFIED

def test_fabricated_quote_is_rejected(v):
    c = v.check(SENTENCES, 2, "the accused forged the signature of the registrar")
    assert c.verdict is Verdict.UNVERIFIED

def test_citation_out_of_range_is_rejected(v):
    assert v.check(SENTENCES, 99, "anything").verdict is Verdict.UNVERIFIED

def test_negative_index_is_rejected(v):
    assert v.check(SENTENCES, -1, "anything").verdict is Verdict.UNVERIFIED

def test_absent_citation_abstains(v):
    assert v.check(SENTENCES, None).verdict is Verdict.ABSTAINED

def test_index_only_citation_verifies_on_existence(v):
    assert v.check(SENTENCES, 1, None).verdict is Verdict.VERIFIED

def test_stopwords_do_not_manufacture_overlap(v):
    c = v.check(SENTENCES, 0, "the of to in and that this it was were")
    assert c.verdict is Verdict.VERIFIED  # no content words -> existence check only

def test_threshold_is_configurable():
    strict = GroundingVerifier(min_overlap=0.95)
    assert strict.check(SENTENCES, 1, "complainant paid money").verdict is Verdict.UNVERIFIED
