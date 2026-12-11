"""Test-split metrics and TF-IDF baselines.

Most replies are unique sentences, so exact match is strict; token F1 gives partial credit for a near-identical reply.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import agreement_rule
from .preprocessing import TextPreprocessor


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (better than +-1.96*se on small samples)."""
    if n == 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(hits: int, n: int) -> dict:
    """A proportion with its count and 95% interval, rounded for the metrics file."""
    lo, hi = wilson_interval(hits, n)
    return {
        "rate": round(hits / n, 4) if n else 0.0,
        "hits": int(hits),
        "n": int(n),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def topk_hits(rankings: Sequence[Sequence[int]], gold: Sequence[int], k: int) -> int:
    return sum(1 for ranking, g in zip(rankings, gold) if g in list(ranking)[:k])


def token_f1(predicted: str, reference: str) -> float:
    """Word-overlap F1 between two replies, after the same cleaning the models use."""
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
    scores = [token_f1(responses[p], responses[g]) for p, g in zip(predicted_ids, gold)]
    return round(float(np.mean(scores)), 4) if scores else 0.0


def ranking_metrics(rankings: Sequence[Sequence[int]], gold: Sequence[int], responses: Sequence[str], k: int) -> dict:
    n = len(gold)
    return {
        "top1": rate(topk_hits(rankings, gold, 1), n),
        f"top{k}": rate(topk_hits(rankings, gold, k), n),
        "token_f1": mean_token_f1([r[0] for r in rankings], gold, responses),
    }


def tfidf_response_rankings(queries: Sequence[str], responses: Sequence[str], k: int) -> list[list[int]]:
    """Baseline 1: rank bank replies by TF-IDF cosine similarity to the customer message."""
    prep = TextPreprocessor.prepare_query
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    bank = vectorizer.fit_transform([prep(r) for r in responses])
    scores = (vectorizer.transform([prep(q) for q in queries]) @ bank.T).toarray()
    return [list(np.argsort(-row, kind="stable")[:k]) for row in scores]


def tfidf_question_rankings(
    train_questions: Sequence[str], train_answer_ids: Sequence[int], queries: Sequence[str], k: int
) -> list[list[int]]:
    """Baseline 2: the replies of the nearest training questions, without duplicates."""
    prep = TextPreprocessor.prepare_query
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    train = vectorizer.fit_transform([prep(q) for q in train_questions])
    scores = (vectorizer.transform([prep(q) for q in queries]) @ train.T).toarray()
    return [_answers_of_nearest(row, train_answer_ids, k) for row in scores]


def semantic_question_rankings(
    encode: Callable[[Sequence[str]], np.ndarray],
    train_questions: Sequence[str],
    train_answer_ids: Sequence[int],
    queries: Sequence[str],
    k: int,
) -> list[list[int]]:
    """Experiment: the replies of the training questions closest in meaning (sentence embeddings)."""
    scores = np.asarray(encode(queries)) @ np.asarray(encode(train_questions)).T
    return [_answers_of_nearest(row, train_answer_ids, k) for row in scores]


def _answers_of_nearest(scores: np.ndarray, answer_ids: Sequence[int], k: int) -> list[int]:
    ranking: list[int] = []
    for idx in np.argsort(-scores, kind="stable"):
        if int(answer_ids[idx]) not in ranking:
            ranking.append(int(answer_ids[idx]))
        if len(ranking) == k:
            break
    return ranking


def served_picks(predictions: Sequence, k: int) -> list[tuple[int, str]]:
    """What the app returns for each message when the rule checks the semantic top k."""
    return [agreement_rule(p.classifier_top[0][0], [i for i, _ in p.semantic_top[:k]]) for p in predictions]


def agreement_sweep(predictions: Sequence, gold: Sequence[int], ks: Sequence[int]) -> dict:
    """Exact-reply rate of the rule for each k, to choose how many semantic matches it checks."""
    return {str(k): rate(sum(c == g for (c, _), g in zip(served_picks(predictions, k), gold)), len(gold)) for k in ks}


def rate_by_group(hits: Sequence[bool], groups: Sequence[str]) -> dict:
    return {g: rate(sum(h for h, x in zip(hits, groups) if x == g), groups.count(g)) for g in sorted(set(groups))}


def combined_metrics(predictions: Sequence, gold: Sequence[int], responses: Sequence[str], k: int) -> dict:
    """Metrics of the agreement rule as served by the app (one reply per message)."""
    n = len(gold)
    picks = served_picks(predictions, k)
    chosen = [c for c, _ in picks]
    in_topk = sum(1 for p in predictions if p.classifier_top[0][0] in [i for i, _ in p.semantic_top[:k]])
    same_top1 = sum(1 for p in predictions if p.classifier_top[0][0] == p.semantic_top[0][0])
    methods = Counter(m for _, m in picks)
    return {
        "combined": {
            "top1": rate(sum(1 for c, g in zip(chosen, gold) if c == g), n),
            "token_f1": mean_token_f1(chosen, gold, responses),
            "answered_by": {m: rate(c, n) for m, c in sorted(methods.items())},
        },
        "agreement": {
            f"classifier_pick_in_semantic_top{k}": rate(in_topk, n),
            "same_top1": rate(same_top1, n),
        },
    }
