"""The trained models must actually run in THIS environment.

These tests exist because of a real failure. The repository shipped
`models/*.joblib` fitted under scikit-learn 1.9.1. On a machine with 1.7.2
they unpickled without complaint and then raised inside `predict_proba`
("LogisticRegression object has no attribute 'multi_class'"), so
`POST /api/analyse/text` returned 500.

The whole suite — 110 tests — passed anyway, because every other path
reads precomputed values from `cases.json` and never calls an estimator.
A test suite that never invokes the model cannot tell you the model works.

So: call every estimator, through every live entry point.
"""
import json
import pathlib
import warnings

import pytest

from alis.artifacts import ArtefactUnusable, load_bundle, probe_classifier
from alis.segmenter import ReasoningSegmenter
from alis.triage import RecitalClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

SAMPLE = [
    "The complainant alleges that the accused represented himself as the "
    "authorised developer of a residential project.",
    "Induced by that representation the complainant paid Rs. 18,50,000 by "
    "cheque on 14.07.2023.",
    "The complainant later learnt that no development agreement had been "
    "executed in favour of the accused.",
    "Heard the learned counsel appearing for the parties.",
    "In my considered view the allegations disclose an offence and the "
    "petition is liable to be dismissed.",
]


# ------------------------------------------------- the estimators must run

def test_segmenter_predicts_rather_than_merely_loading():
    seg = ReasoningSegmenter(MODELS / "segmenter.joblib")
    res = seg.segment(SAMPLE)
    assert 0 <= res.boundary <= len(SAMPLE)
    assert len(res.probabilities) == len(SAMPLE)
    assert all(0.0 <= p <= 1.0 for p in res.probabilities)
    assert 0.0 <= res.confidence <= 1.0


def test_recital_classifier_returns_a_probability():
    tri = RecitalClassifier(MODELS / "triage.joblib")
    s = tri.score(" ".join(SAMPLE))
    assert isinstance(s, float)
    assert 0.0 <= s <= 1.0
    assert isinstance(tri.recites(" ".join(SAMPLE)), bool)


@pytest.mark.parametrize("name", ["segmenter.joblib", "triage.joblib"])
def test_every_shipped_classifier_survives_predict_proba(name):
    """predict_proba is the call that breaks across scikit-learn versions."""
    probe_classifier(load_bundle(MODELS / name))


def test_tfidf_retrieval_bundle_is_usable():
    import numpy as np
    from sklearn.preprocessing import normalize
    b = load_bundle(MODELS / "tfidf_retrieval.joblib")
    q = normalize(b["vectorizer"].transform(["cheating false representation"]))
    sims = np.asarray((b["matrix"] @ q.T).todense()).ravel()
    assert sims.shape[0] == b["matrix"].shape[0]
    assert np.isfinite(sims).all()


# ------------------------------------------------- the live endpoint path

def test_analyse_text_endpoint_runs_the_models():
    """The only endpoint that calls the estimators live. It returned 500."""
    from fastapi.testclient import TestClient
    from api.main import app

    cases = json.load(open(ROOT / "data" / "corpus" / "cases.json"))
    text = " ".join(cases[0]["sents"])
    r = TestClient(app).post("/api/analyse/text",
                             json={"text": text, "extract": False,
                                   "retrieve": False})
    assert r.status_code == 200, r.text
    d = r.json()
    assert isinstance(d["boundary"], int)
    assert 0.0 <= d["recital_score"] <= 1.0
    assert d["sentences"]


def test_pipeline_analyse_text_is_exercised_directly():
    from alis.pipeline import Pipeline
    p = Pipeline(models_dir=MODELS,
                 corpus_path=ROOT / "data" / "corpus" / "cases.json")
    res = p.analyse_text(" ".join(SAMPLE), extract=False, retrieve=False)
    assert res.sentences
    assert 0 <= res.boundary <= len(res.sentences)


# ------------------------------------------- the guard rails themselves
#
# Defined at module level, not inside the tests: a class declared in a
# function body cannot be pickled, and a real sklearn estimator re-stamps
# its own _sklearn_version when dumped, so neither stub works inline.

class StaleStub:
    """Carries a version stamp that will never match the environment."""
    _sklearn_version = "0.0.1-not-a-real-release"

    def predict_proba(self, X):
        import numpy as np
        return np.array([[0.4, 0.6]])


class BrokenStub:
    """Reproduces the cross-version failure this module exists for."""
    _sklearn_version = "0.0.1-not-a-real-release"

    def predict_proba(self, X):
        raise AttributeError("'LogisticRegression' object has no "
                             "attribute 'multi_class'")


def _bundle_with(classifier, tmp_path, name):
    import joblib
    b = joblib.load(MODELS / "triage.joblib")
    b["classifier"] = classifier
    p = tmp_path / name
    joblib.dump(b, p)
    return p


def test_version_mismatch_is_warned_about_not_swallowed(tmp_path):
    p = _bundle_with(StaleStub(), tmp_path, "stale.joblib")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        load_bundle(p)
    assert any("scikit-learn" in str(x.message) for x in w)
    assert any("train_models.py" in str(x.message) for x in w)


def test_an_unusable_estimator_fails_at_load_with_instructions(tmp_path):
    """Better a clear error at startup than a 500 from an endpoint."""
    p = _bundle_with(BrokenStub(), tmp_path, "broken.joblib")
    with pytest.raises(ArtefactUnusable) as e:
        load_bundle(p, verify_with=probe_classifier)
    assert "train_models.py" in str(e.value)
    assert "multi_class" in str(e.value)


def test_missing_artefact_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        load_bundle(tmp_path / "absent.joblib")
    assert "train_models.py" in str(e.value)
