"""Measure retrieval with hit rate and mean reciprocal rank on labelled questions."""
from __future__ import annotations

import json
from pathlib import Path

from .config import ROOT, Settings
from .ingest import load_index


def suggest_threshold(wanted: list[tuple[float, bool]], unwanted: list[float]) -> float:
    """Pick the threshold that gets most cases right.

    wanted holds the top score of each question that has an answer, and whether the right document
    was on top. unwanted holds the top score of each question that should be refused. The middle of
    the best range is used, so the value is not tied to a single question.
    """
    scores = sorted({s for s, _ in wanted} | set(unwanted))
    edges = [scores[0] - 0.02, *scores, scores[-1] + 0.02]
    options = [(a + b) / 2 for a, b in zip(edges, edges[1:])]

    def correct(limit: float) -> int:
        return sum(ok and s >= limit for s, ok in wanted) + sum(s < limit for s in unwanted)

    top = max(map(correct, options))
    # The widest gap between scores leaves the most room for new questions.
    best = max((b - a, (a + b) / 2) for a, b in zip(edges, edges[1:]) if correct((a + b) / 2) == top)
    return round(best[1], 3)


def run_eval(settings: Settings | None = None, questions_path: Path | None = None, verbose: bool = True) -> dict:
    settings = settings or Settings.from_env()
    questions_path = questions_path or ROOT / "data" / "eval_questions.jsonl"
    rows = [json.loads(line) for line in questions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = load_index(settings)

    answerable = [r for r in rows if r["expected_source"]]
    unanswerable = [r for r in rows if not r["expected_source"]]

    hits = 0
    reciprocal_ranks = []
    misses = []
    for row in answerable:
        results = index.search(row["question"], k=settings.top_k)
        rank = next((i for i, (c, _) in enumerate(results, start=1) if c.metadata["source"] == row["expected_source"]), None)
        if rank:
            hits += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)
            misses.append({"question": row["question"], "expected": row["expected_source"],
                           "got": [c.metadata["source"] for c, _ in results]})

    abstained = 0
    below = above = 0
    wanted_scores, unwanted_scores = [], []
    for row in answerable:
        found, score = index.search(row["question"], k=1)[0]
        wanted_scores.append((score, found.metadata["source"] == row["expected_source"]))
        below += score < settings.min_similarity
    for row in unanswerable:
        score = index.search(row["question"], k=1)[0][1]
        unwanted_scores.append(score)
        if score < settings.min_similarity:
            abstained += 1
        else:
            above += 1
            misses.append({"question": row["question"], "expected": None, "score": round(score, 3)})

    report = {
        "embeddings": settings.embeddings_model or settings.embeddings_provider,
        "min_similarity": settings.min_similarity,
        "top_k": settings.top_k,
        "answerable_questions": len(answerable),
        f"hit_rate@{settings.top_k}": round(hits / len(answerable), 3),
        "mrr": round(sum(reciprocal_ranks) / len(answerable), 3),
        "out_of_scope_questions": len(unanswerable),
        "out_of_scope_refused": f"{abstained}/{len(unanswerable)}",
        "answerable_refused": f"{below}/{len(answerable)}",
        "misses": misses,
    }
    if questions_path.name != "blind_questions.jsonl":  # never tune on the blind set
        report["suggested_min_similarity"] = suggest_threshold(wanted_scores, unwanted_scores)
    if verbose:
        print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_eval()
