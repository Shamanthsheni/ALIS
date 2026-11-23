"""Loading trained artefacts, with the environment checked.

A pickled scikit-learn estimator is not portable across library versions.
The models shipped with this repository were fitted under scikit-learn
1.9.1; loaded under 1.7.2 they unpickle without complaint and then raise
deep inside ``predict_proba``:

    AttributeError: 'LogisticRegression' object has no attribute 'multi_class'

because ``multi_class`` was removed from the estimator in the newer version
while the older version's ``predict_proba`` still reads it. The failure
surfaces only when a model is actually called, which is why it hid: the
retrieval and live-case paths read precomputed values out of cases.json and
never touch an estimator.

So the check happens at load, not at first use, and it says what to do.
A mismatch is a warning rather than an error, because a patch-level
difference is usually harmless and refusing to start would be worse than
a loud warning. An estimator that genuinely cannot run raises on the first
call, and ``probe_classifier`` forces that call at load time so the error
arrives with context attached.
"""
from __future__ import annotations

import pathlib
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import InconsistentVersionWarning


class ArtefactVersionWarning(UserWarning):
    """The artefact was fitted under a different scikit-learn."""


class ArtefactUnusable(RuntimeError):
    """The artefact loaded but cannot be called in this environment."""


def _stamp(obj) -> str | None:
    """Version stamp carried on the object itself, if any.

    Only a fallback. It does *not* work for real sklearn estimators -- see
    _load_with_stamp -- and exists for the test stubs and for any
    non-sklearn object that records its own provenance.
    """
    v = getattr(obj, "_sklearn_version", None)
    return str(v) if v else None


def _load_with_stamp(path: pathlib.Path) -> tuple[dict, str | None]:
    """joblib.load, plus the scikit-learn version the artefact was fitted under.

    The stamp cannot be read off the loaded estimator. ``BaseEstimator``
    writes ``_sklearn_version`` into the pickle in ``__getstate__`` and then
    *pops it out of the state* again in ``__setstate__`` (sklearn/base.py),
    so ``getattr(clf, "_sklearn_version")`` is always None on a loaded
    object and a check written that way is dead code -- it was, once, and
    reported every artefact as "an unknown version".

    What sklearn does leave behind is InconsistentVersionWarning, raised
    during unpickling and carrying ``original_sklearn_version``. So the
    stamp is read from the warning. No warning means the versions agree.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(path)

    built = None
    for w in caught:
        if isinstance(w.message, InconsistentVersionWarning):
            built = str(w.message.original_sklearn_version)
        else:
            # Captured only incidentally; not ours to swallow.
            warnings.warn(w.message, stacklevel=3)

    if built is None:
        built = next((s for s in (_stamp(v) for v in bundle.values()) if s), None)
    return bundle, built


def load_bundle(path: str | pathlib.Path, *, verify_with=None) -> dict:
    """Load a joblib bundle, checking it can actually run here.

    ``verify_with`` is a one-argument callable given the loaded bundle; it
    should exercise the estimator the way the application will. If it
    raises, the error is re-raised as ArtefactUnusable with instructions,
    rather than surfacing later as a 500 from an endpoint.
    """
    path = pathlib.Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Build it with:\n"
            f"    python scripts/train_models.py")
    bundle, built = _load_with_stamp(path)

    if built and built != sklearn.__version__:
        warnings.warn(
            f"{path.name} was fitted under scikit-learn {built}; this "
            f"environment has {sklearn.__version__}. Pickled estimators are "
            f"not portable across versions. Regenerate with "
            f"'python scripts/train_models.py' so the artefacts match this "
            f"environment, and re-run 'python scripts/evaluate.py' because "
            f"reported figures can move between versions.",
            ArtefactVersionWarning, stacklevel=2)

    if verify_with is not None:
        try:
            verify_with(bundle)
        except Exception as e:
            raise ArtefactUnusable(
                f"{path.name} loaded but cannot be used in this environment "
                f"({type(e).__name__}: {e}).\n"
                f"It was fitted under scikit-learn {built or 'an unknown version'} "
                f"and this environment has {sklearn.__version__}.\n"
                f"Fix: python scripts/train_models.py") from e
    return bundle


#: One sentence is enough: the probe is about whether the call executes,
#: not about what it returns.
_PROBE_SENTENCE = "the complainant alleges that the accused cheated him"


def probe_classifier(bundle: dict) -> None:
    """Call the estimator the way the application does.

    predict_proba is the method that breaks across versions, so a load-time
    check that only touches attributes would not catch it.
    """
    vec, clf = bundle["vectorizer"], bundle["classifier"]
    X = vec.transform([_PROBE_SENTENCE])

    patterns = bundle.get("patterns")
    if patterns:
        # The segmenter's feature matrix is TF-IDF hstacked with hits of the
        # pattern list carried *in the bundle*. Build it from those patterns,
        # not from alis.features.LEXICAL_PATTERNS: an artefact trained before
        # that list last changed has a different column count, and the probe
        # would then condemn a model that works perfectly well.
        import pandas as pd
        from scipy.sparse import csr_matrix, hstack
        s = pd.Series([_PROBE_SENTENCE])
        lex = np.c_[tuple(s.str.contains(p, case=cs).astype(int).values
                          for p, cs in patterns)]
        X = hstack([X, csr_matrix(lex)])

    p = clf.predict_proba(X)
    if not isinstance(p, np.ndarray) or p.shape[0] != 1:
        raise ValueError(
            f"predict_proba returned {type(p).__name__} "
            f"{getattr(p, 'shape', None)}")


__all__ = ["ArtefactUnusable", "ArtefactVersionWarning", "load_bundle",
           "probe_classifier"]
