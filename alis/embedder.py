"""Optional InLegalBERT encoder for free-text retrieval.

Indexed cases carry precomputed embeddings, so the corpus is searchable
without this module. It is needed only to retrieve neighbours for text a
user pastes in. Torch and transformers are heavy, so the import is lazy
and failure is non-fatal: retrieval is skipped and the caller is told.
"""
from __future__ import annotations
import numpy as np

MODEL_NAME = "law-ai/InLegalBERT"
MAX_TOKENS = 256


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from transformers import AutoTokenizer, AutoModel   # lazy
        import torch
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        with self._torch.no_grad():
            b = self._tok(texts, padding=True, truncation=True,
                          max_length=MAX_TOKENS, return_tensors="pt")
            out = self._model(**b).last_hidden_state
            mask = b["attention_mask"].unsqueeze(-1).float()
            v = ((out * mask).sum(1) / mask.sum(1)).numpy()
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def try_load() -> "Embedder | None":
    try:
        return Embedder()
    except Exception:
        return None
