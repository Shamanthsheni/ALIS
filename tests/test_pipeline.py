import json, pathlib, pytest
from alis import Pipeline
from alis.backends import EchoBackend

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "segmenter.joblib").exists(),
    reason="models not built; run scripts/train_models.py")

@pytest.fixture(scope="module")
def pipe():
    return Pipeline(ROOT / "models", ROOT / "data/corpus/cases.json", backend=EchoBackend())

def test_corpus_loads(pipe):
    assert len(pipe.index) > 0

def test_boundary_within_document(pipe):
    for c in pipe.index.cases[:20]:
        assert 0 <= c["cut"] <= len(c["sents"])

def test_reasoning_never_reaches_the_extractor(pipe):
    """The core invariant: analysis sees facts only."""
    case = pipe.index.cases[0]
    r = pipe.analyse_case(case["id"], extract=False)
    assert r.facts == case["sents"][:case["cut"]]
    assert all(s not in r.facts for s in case["sents"][case["cut"]:])

def test_echo_backend_abstains_rather_than_inventing(pipe):
    r = pipe.analyse_case(pipe.index.cases[0]["id"], extract=True)
    assert all(f.value == "unclear" for f in r.findings)
    assert all(f.is_usable for f in r.findings)

def test_retrieval_excludes_the_query_case(pipe):
    cid = pipe.index.cases[0]["id"]
    assert cid not in [n.case_id for n in pipe.index.similar_to_case(cid)]

def test_similarity_is_ordered(pipe):
    sims = [n.similarity for n in pipe.index.similar_to_case(pipe.index.cases[0]["id"], k=5)]
    assert sims == sorted(sims, reverse=True)
