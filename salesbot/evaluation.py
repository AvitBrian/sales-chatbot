"""Metrics, TF-IDF baselines and the choice of how the app combines its two models.

Most replies are unique sentences, so exact match is strict; token F1 gives partial credit for a near-identical reply.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .models import RULE_BLEND, RULE_MATCHER, RULE_RERANK, combine_scores
from .preprocessing import TextPreprocessor


def rate(hits: int, n: int) -> dict:
    """The share of hits with its 95% Wilson interval, which stays sensible on small test sets."""
    ci = binomtest(hits, n).proportion_ci(method="wilson")
    return {"rate": round(hits / n, 4), "hits": hits, "n": n, "ci95": [round(ci.low, 4), round(ci.high, 4)]}


def topk_hits(rankings: Sequence[Sequence[int]], gold: Sequence[int], k: int) -> int:
    return sum(1 for ranking, g in zip(rankings, gold, strict=True) if g in list(ranking)[:k])


def token_f1(predicted: str, reference: str) -> float:
    pred = TextPreprocessor.clean_text(predicted).split()
    ref = TextPreprocessor.clean_text(reference).split()
    if not pred or not ref:
        return 0.0
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def mean_token_f1(predicted_ids: Sequence[int], gold: Sequence[int], responses: Sequence[str]) -> float:
    scores = [token_f1(responses[p], responses[g]) for p, g in zip(predicted_ids, gold, strict=True)]
    return round(float(np.mean(scores)), 4)


def ranking_metrics(rankings: Sequence[Sequence[int]], gold: Sequence[int], responses: Sequence[str], k: int) -> dict:
    n = len(gold)
    return {
        "top1": rate(topk_hits(rankings, gold, 1), n),
        f"top{k}": rate(topk_hits(rankings, gold, k), n),
        "token_f1": mean_token_f1([r[0] for r in rankings], gold, responses),
    }


def _tfidf_similarities(documents: Sequence[str], queries: Sequence[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    document_vectors = vectorizer.fit_transform([TextPreprocessor.prepare_query(d) for d in documents])
    query_vectors = vectorizer.transform([TextPreprocessor.prepare_query(q) for q in queries])
    # TF-IDF rows have unit length, so the dot product is the cosine similarity
    return linear_kernel(query_vectors, document_vectors)


def tfidf_response_rankings(queries: Sequence[str], responses: Sequence[str], k: int) -> list[list[int]]:
    scores = _tfidf_similarities(responses, queries)
    return [list(np.argsort(-row, kind="stable")[:k]) for row in scores]


def tfidf_question_rankings(
    train_questions: Sequence[str], train_answer_ids: Sequence[int], queries: Sequence[str], k: int
) -> list[list[int]]:
    scores = _tfidf_similarities(train_questions, queries)
    return [_answers_of_nearest(row, train_answer_ids, k) for row in scores]


def _answers_of_nearest(scores: np.ndarray, answer_ids: Sequence[int], k: int) -> list[int]:
    ranking: list[int] = []
    for idx in np.argsort(-scores, kind="stable"):
        if int(answer_ids[idx]) not in ranking:
            ranking.append(int(answer_ids[idx]))
        if len(ranking) == k:
            break
    return ranking


RULE_OPTIONS = (
    [{"name": RULE_MATCHER}, {"name": RULE_RERANK}]
    + [{"name": RULE_BLEND, "value": w} for w in (0.1, 0.25, 0.5, 1.0)]
)


def rule_label(rule: dict) -> str:
    if rule["name"] == RULE_MATCHER:
        return "Matcher alone"
    if rule["name"] == RULE_RERANK:
        return "BERT re-ranks the shortlist"
    return f"Blend, weight {rule['value']}"


def mean_reciprocal_rank(rankings: Sequence[Sequence[int]], gold: Sequence[int]) -> float:
    """1 for the right reply first, 1/2 for second, and so on; 0 when it is not in the ranking."""
    scores = [1 / (list(r).index(g) + 1) if g in r else 0.0 for r, g in zip(rankings, gold, strict=True)]
    return round(float(np.mean(scores)), 4)


def rule_rankings(scored: Sequence[tuple], rule: dict, k: int) -> list[list[int]]:
    """The k best reply IDs per message; `scored` holds (similarity, shortlist, rerank scores) per message."""
    rankings = []
    for similarity, shortlist, rerank_scores in scored:
        combined = combine_scores(similarity, shortlist, rerank_scores, rule)
        rankings.append(list(map(int, np.argsort(-combined, kind="stable")[:k])))
    return rankings


def compare_rules(scored: Sequence[tuple], gold: Sequence[int]) -> list[dict]:
    """Top-1 and MRR@10 of every way of combining the matcher and BERT."""
    results = []
    for rule in RULE_OPTIONS:
        rankings = rule_rankings(scored, rule, 10)
        hits = topk_hits(rankings, gold, 1)
        results.append({
            "rule": rule,
            "label": rule_label(rule),
            "hits": hits,
            "top1": round(hits / len(gold), 4),
            "mrr10": mean_reciprocal_rank(rankings, gold),
        })
    return results


def choose_rule(results: list[dict]) -> dict:
    """Best top-1, then best MRR@10; on a full tie, a rule that uses BERT over the matcher alone."""
    best = max(results, key=lambda r: (r["top1"], r["mrr10"], r["rule"]["name"] != RULE_MATCHER))
    return best["rule"]


def method_results(metrics: dict) -> list[tuple[str, dict]]:
    """The app, the matcher on its own and the two baselines, with the label every report gives them."""
    return [
        ("The app", metrics["app"]),
        ("Matcher alone", metrics["matcher"]),
        ("TF-IDF reply match (baseline)", metrics["baselines"]["tfidf_response"]),
        ("TF-IDF nearest question (baseline)", metrics["baselines"]["tfidf_question"]),
    ]
