"""Re-run the retrieval encoder's context-window ablation: 256 vs 512 tokens.

    python scripts/ablate_maxtokens.py [--windows 256,512] [--topk 5]

Re-embeds the shipped index's facts spans at each window in one process, with
one loaded copy of InLegalBERT, so the only thing that differs is max_length.
Reads only; writes nothing, and does not touch models/corpus_embeddings.npy.

Needs the encoder extra:  python -m pip install -e ".[encoder]"

Why this script exists
----------------------
alis/embedder.py sets MAX_TOKENS = 256. InLegalBERT's own maximum is 512, and
88% of the 1,452 facts spans in the shipped index are longer than 256 tokens
-- the median span is 514 tokens, so the encoder reads roughly half of the
median case's facts. That looks like an obvious thing to raise.

It was raised, and measured, and it is not an improvement. Recorded here
rather than in prose because the measurement costs ~600s of embedding and
the question comes back every time someone notices the 256.

Measured, on the 1,452-case shipped index. Every figure below except the
cost reproduced exactly across two runs of this script.

    cost                 512 is slower, but the multiplier is not stable on
                         one machine: two runs gave 247.5s -> 358.8s (1.45x)
                         and 180.3s -> 473.4s (2.62x), the second with a test
                         suite and a push competing for CPU. Quote it as
                         roughly 1.5-2.5x and load-dependent, not as a
                         number. The decision does not rest on it.
    cosine(256, 512)     median 0.9859; for the 1,274 truncated spans
                         median 0.9850, min 0.9608. The 178 spans that fit
                         inside 256 tokens return exactly 1.0000, which is
                         the check that only max_length differed.
    top-5 neighbours     mean overlap 1.96 of 5
                         nearest neighbour changes for 1,010 of 1,452 (70%)
                         200 cases (14%) share no neighbour with their old list
                         only 66 (5%) keep an identical top-5
    background           mean 0.942 -> 0.951, sd 0.023 -> 0.024

The last line is the reason not to do it. The hypothesis was that a 256-token
window sees mostly shared preamble -- cause title, section recitals, "the
present petition has been filed under Section 482" -- so a longer window
reading case-specific facts should push the background mean DOWN and the
spread UP, making cases easier to tell apart. The opposite happened: more
text makes judgments look more alike, presumably because it brings more
shared legal vocabulary rather than more distinguishing facts. Concretely, a
cosine of 0.986 sits 1.9 sd above a random pair at 256 but only 1.5 sd at
512, so the calibration note in CLAUDE.md gets worse, not better.

And it is not a tuning knob: changing it rewires 70% of neighbour lists, so
every neighbour-derived figure and the specimen demo would change with it.

What this cannot show
---------------------
There is no retrieval ground truth in this project (CLAUDE.md honest gap 3).
Nothing here says whether 256 or 512 surfaces better comparables -- only that
they surface substantially different ones, at 1.45x the cost, and that the
longer window is slightly less discriminating by the one measure available.
Settling it needs a relevance-labelled set: a human judging whether the top-5
are genuinely comparable for a sample of query cases. That is the measurement
to run before changing MAX_TOKENS, not this one again.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from alis.embedder import MAX_TOKENS, MODEL_NAME                 # noqa: E402

CASES = ROOT / "data" / "corpus" / "cases.json"


def background(X: np.ndarray, k: int = 600) -> np.ndarray:
    """Sorted sample of pairwise similarities, as Retrieval._calibrate does."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), min(k, len(X)), replace=False)
    S = X[idx] @ X[idx].T
    return np.sort(S[np.triu_indices(len(idx), 1)])


def main(windows: list[int], topk: int) -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    spans = [" ".join(c["sents"][: c["cut"]]) for c in cases]
    print(f"{len(spans)} facts spans from the shipped index; "
          f"alis/embedder.py has MAX_TOKENS={MAX_TOKENS}")

    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise SystemExit('needs the encoder extra: '
                         'python -m pip install -e ".[encoder]"')

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).eval()

    def encode(texts, max_length, batch=16):
        """alis.embedder.Embedder.encode with max_length as a parameter."""
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch):
                b = tok(texts[i:i + batch], padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
                h = model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                v = ((h * m).sum(1) / m.sum(1)).numpy()
                out.append(v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9))
        return np.vstack(out).astype(np.float32)

    E, secs = {}, {}
    for w in windows:
        t0 = time.perf_counter()
        E[w] = encode(spans, w)
        secs[w] = time.perf_counter() - t0
        print(f"  MAX_TOKENS={w}: {secs[w]:.1f}s", flush=True)

    ntok = np.array([len(tok(s, add_special_tokens=True)["input_ids"])
                     for s in spans])

    print(f"\n{'='*70}\nTOKEN BUDGET\n{'='*70}")
    print(f"facts span tokens: median {np.median(ntok):.0f}  "
          f"p95 {np.percentile(ntok, 95):.0f}  max {ntok.max()}")
    for w in windows:
        print(f"  over {w:>4} tokens: {(ntok > w).sum():>5} of {len(ntok)} "
              f"({(ntok > w).mean():.0%}) are truncated")

    print(f"\n{'='*70}\nCOST\n{'='*70}")
    for w in windows:
        print(f"MAX_TOKENS={w:<5}{secs[w]:>8.1f}s  "
              f"({secs[w]/len(spans)*1000:.0f} ms per span)")
    if len(windows) > 1:
        a, b = windows[0], windows[-1]
        print(f"{b} costs {secs[b]/secs[a]:.2f}x {a} ({secs[b]-secs[a]:+.1f}s)")

    if len(windows) > 1:
        a, b = windows[0], windows[-1]
        cos = np.einsum("ij,ij->i", E[a], E[b])
        fits = ntok <= a
        print(f"\n{'='*70}\nHOW FAR THE VECTORS MOVE\n{'='*70}")
        print(f"cosine({a}, {b}): median {np.median(cos):.4f}  min {cos.min():.4f}")
        print(f"  spans within {a} tokens (n={fits.sum()}): "
              f"min {cos[fits].min():.4f}   <- must be 1.0000")
        print(f"  spans over {a} tokens   (n={(~fits).sum()}): "
              f"median {np.median(cos[~fits]):.4f}  min {cos[~fits].min():.4f}")

        def top(X):
            S = X @ X.T
            np.fill_diagonal(S, -np.inf)
            return np.argsort(-S, axis=1)[:, :topk]

        A, B = top(E[a]), top(E[b])
        ov = np.array([len(set(x) & set(y)) for x, y in zip(A, B)])
        print(f"\n{'='*70}\nDOES THE LAWYER SEE DIFFERENT CASES?\n{'='*70}")
        print(f"top-{topk} overlap: mean {ov.mean():.2f}/{topk}   "
              f"identical set {(ov == topk).sum()} of {len(A)} "
              f"({(ov == topk).mean():.0%})")
        print(f"nearest neighbour changed: {(A[:, 0] != B[:, 0]).sum()} of "
              f"{len(A)} ({(A[:, 0] != B[:, 0]).mean():.0%})")
        print(f"no neighbour in common:    {(ov == 0).sum()} of {len(A)} "
              f"({(ov == 0).mean():.0%})")

    print(f"\n{'='*70}\nDISCRIMINATION (representation, not relevance)\n{'='*70}")
    print(f"{'':<16}{'mean':>8}{'sd':>8}   0.986 sits at")
    for w in windows:
        bg = background(E[w])
        print(f"MAX_TOKENS={w:<5}{bg.mean():>8.3f}{bg.std():>8.3f}"
              f"   {(0.986-bg.mean())/bg.std():.1f} sd, "
              f"percentile {np.searchsorted(bg, 0.986)/len(bg)*100:.2f}")
    print("\nA higher mean with unchanged sd means cases look MORE alike, not")
    print("less. See this module's docstring for why that settles the question")
    print("against raising MAX_TOKENS, and what would actually settle it.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--windows", default="256,512")
    p.add_argument("--topk", type=int, default=5)
    a = p.parse_args()
    main([int(w) for w in a.windows.split(",")], a.topk)
