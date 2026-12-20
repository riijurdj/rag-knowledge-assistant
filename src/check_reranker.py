# ============================================================
# PURPOSE
# ============================================================
# Day 7 Block 2 verification for src/reranker.py. Mocks the model
# (injected directly as reranker._model) so these run instantly and
# never download/initialize the real cross-encoder - that is
# EXACTLY what "lazy loading" is for: a process that never calls
# rerank() never pays the model-load cost, and these tests don't want
# to pay it either, since they're testing rerank()'s own logic
# (sorting, top-N, metadata preservation, error handling), not the
# real model's output quality (that's eval_retrieval.py's job, with
# the real model, measured for real).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import reranker

results = []


def check(description, condition):
    results.append(condition)
    print(f"{'PASS' if condition else 'FAIL'}: {description}")


class FakeModel:
    """Mimics sentence_transformers.CrossEncoder's .predict() interface:
    takes a list of (question, text) pairs, returns a list of scores."""

    def __init__(self, score_by_text):
        self.score_by_text = score_by_text
        self.predict_call_count = 0

    def predict(self, pairs):
        self.predict_call_count += 1
        return [self.score_by_text[text] for _, text in pairs]


class RaisingModel:
    def predict(self, pairs):
        raise RuntimeError("simulated inference failure")


def make_hit(hit_id, text, **extra):
    hit = {
        "id": hit_id,
        "source": f"{hit_id}.txt",
        "chunk_index": 0,
        "text": text,
        "metadata": {"source": f"{hit_id}.txt", "department": "HR"},
        "rank": 1,
    }
    hit.update(extra)
    return hit


# --- Lazy loading: importing the module must not have touched the
# model singleton. ---
check("Lazy loading: _model is None immediately after import, before any rerank() call", reranker._model is None)


# --- Empty input: no model call, returns [] immediately. ---
reranker._model = RaisingModel()  # would raise if rerank() ever called .predict() on it
check("Empty hit list returns [] without calling the model", reranker.rerank("any question", [], top_n=3) == [])
reranker._model = None  # reset


# --- Ranking order ---
hits = [make_hit("a", "low relevance text"), make_hit("b", "highly relevant text"), make_hit("c", "medium relevance text")]
fake_scores = {"low relevance text": 0.1, "highly relevant text": 0.9, "medium relevance text": 0.5}
reranker._model = FakeModel(fake_scores)

ranked = reranker.rerank("a question", hits, top_n=3)
check(
    "Ranking order: sorted descending by score (b > c > a)",
    [r["id"] for r in ranked] == ["b", "c", "a"],
)
check(
    "rerank_score field carries the actual predicted score",
    ranked[0]["rerank_score"] == 0.9 and ranked[-1]["rerank_score"] == 0.1,
)

# --- Top-N behavior ---
top_2 = reranker.rerank("a question", hits, top_n=2)
check("Top-N: top_n=2 returns exactly 2 results, the 2 highest-scored", [r["id"] for r in top_2] == ["b", "c"])

# --- Preservation of original content and metadata ---
check(
    "Original metadata/source/chunk_index are preserved unchanged on the reranked entries",
    ranked[0]["source"] == "b.txt" and ranked[0]["metadata"] == {"source": "b.txt", "department": "HR"},
)
check(
    "The 'rank' field is overwritten to reflect the NEW (reranked) position, not the old one",
    ranked[0]["rank"] == 1 and ranked[1]["rank"] == 2 and ranked[2]["rank"] == 3,
)

# --- Deterministic tie-breaking ---
tied_hits = [make_hit("z", "tied text"), make_hit("y", "tied text")]
reranker._model = FakeModel({"tied text": 0.5})
tie_orders = {tuple(r["id"] for r in reranker.rerank("q", tied_hits, top_n=2)) for _ in range(5)}
check("Tied scores break deterministically by id ('y' before 'z') across repeated calls", tie_orders == {("y", "z")})

# --- Model reuse: the SAME model instance serves multiple calls, not
# a fresh one per call (this is what makes reranker._get_model() a
# singleton, not a per-request constructor). ---
reranker._model = FakeModel({"x": 1.0})
model_before = reranker._get_model()
reranker.rerank("q1", [make_hit("i", "x")], top_n=1)
reranker.rerank("q2", [make_hit("j", "x")], top_n=1)
model_after = reranker._get_model()
check("The same model instance is reused across multiple rerank() calls (no reload per request)", model_before is model_after)

# --- Model-loading/inference errors propagate as RerankerError, not a
# silently fabricated result ---
reranker._model = RaisingModel()
try:
    reranker.rerank("q", [make_hit("k", "text")], top_n=1)
    check("Inference failure raises RerankerError (did NOT raise)", False)
except reranker.RerankerError:
    check("Inference failure raises RerankerError, not a fabricated ranked result", True)
except Exception as error:
    check(f"Inference failure raised the wrong exception type ({type(error).__name__})", False)

reranker._model = None  # leave the module in a clean state


print(f"\n{sum(results)}/{len(results)} checks passed.")
if not all(results):
    sys.exit(1)
