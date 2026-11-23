#!/usr/bin/env bash
set -e
# Pickled scikit-learn estimators are not portable across library versions,
# so the models are rebuilt for this environment before serving. See
# alis/artifacts.py for what goes wrong otherwise.
if [ "${ALIS_SKIP_REBUILD:-0}" != "1" ]; then
  python scripts/train_models.py
  python scripts/build_corpus_index.py
fi
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 "$@"
