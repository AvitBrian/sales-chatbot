from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import ModelConfig
from .preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

METHOD_AGREEMENT = "agreement"
METHOD_RERANKED = "reranked"
METHOD_SEMANTIC = "semantic"
METHOD_LABELS = {
    METHOD_AGREEMENT: "BERT kept the closest reply",
    METHOD_RERANKED: "BERT chose another reply from the shortlist",
    METHOD_SEMANTIC: "Matcher alone",
}

RULE_MATCHER = "matcher"
RULE_RERANK = "rerank"
RULE_BLEND = "blend"


@dataclass
class Prediction:
    response: str
    method: str
    similarity: float  # cosine similarity between the message and the returned reply
    rerank_score: float  # BERT's score for the returned reply, 0 to 1
    ranked: list[tuple[int, float]]  # replies by the combined score
    semantic_top: list[tuple[int, float]]  # replies by similarity alone
    reranked: list[tuple[int, float]]  # the shortlist by BERT's score

    @property
    def response_id(self) -> int:
        return self.ranked[0][0]


def combine_scores(similarity: np.ndarray, shortlist: np.ndarray, rerank_scores: np.ndarray, rule: dict) -> np.ndarray:
    """One score per reply. The shortlist is ordered by the rule; every other reply follows by similarity."""
    if rule["name"] == RULE_MATCHER:
        return similarity
    # Similarity is between -1 and 1, so this puts every reply off the shortlist below it
    scores = similarity - 10.0
    if rule["name"] == RULE_RERANK:
        scores[shortlist] = 1.0 + rerank_scores
    else:
        scores[shortlist] = similarity[shortlist] + rule["value"] * rerank_scores
    return scores


def score_message(matcher, reranker, embeddings: np.ndarray, responses: list[str], message: str, depth: int) -> tuple:
    """Similarity to every reply, the matcher's shortlist, and BERT's score for each reply on it."""
    similarity = embeddings @ matcher.encode(message, normalize_embeddings=True)
    shortlist = np.argsort(-similarity, kind="stable")[:depth]
    pairs = [(message, responses[i]) for i in shortlist]
    return similarity, shortlist, reranker.predict(pairs, show_progress_bar=False)


class ModelManager:
    """The trained models and the reply bank, loaded once from the artifacts folder."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.responses: list[str] = self._load_json(config.replies_path)
        settings = self._load_json(config.settings_path)
        self.rule: dict = settings["rule"]
        self.depth: int = settings["depth"]
        self.reranker = self._load_reranker(settings["max_length"])
        self.semantic_model = self._load_semantic_model()
        self.response_embeddings: np.ndarray = np.load(config.embeddings_path)
        logger.info("Models loaded: %d replies, shortlist of %d", len(self.responses), self.depth)

    @staticmethod
    def _load_json(path: str) -> Any:
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    def _load_reranker(self, max_length: int) -> Any:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.config.reranker_path, max_length=max_length, device="cpu")

    def _load_semantic_model(self) -> Any:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.config.semantic_model_path, device="cpu")


class ResponsePredictor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    @property
    def top_k(self) -> int:
        return self.model_manager.config.top_k

    @staticmethod
    def _top(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k highest scores as (ID, score); ties keep the lower ID first."""
        indices = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in indices]

    def score(self, input_text: str) -> tuple:
        manager = self.model_manager
        message = TextPreprocessor.strip_speaker(input_text)
        return score_message(
            manager.semantic_model,
            manager.reranker,
            manager.response_embeddings,
            manager.responses,
            message,
            manager.depth,
        )

    def predict(self, input_text: str) -> Prediction:
        return self.prediction(*self.score(input_text))

    def prediction(self, similarity: np.ndarray, shortlist: np.ndarray, rerank_scores: np.ndarray) -> Prediction:
        """The reply the app returns for one message scored by `score`."""
        manager = self.model_manager
        ranked = self._top(combine_scores(similarity, shortlist, rerank_scores, manager.rule), self.top_k)
        chosen = ranked[0][0]
        bert_score = dict(zip(map(int, shortlist), map(float, rerank_scores), strict=True))

        if manager.rule["name"] == RULE_MATCHER:
            method = METHOD_SEMANTIC
        elif chosen == shortlist[0]:
            method = METHOD_AGREEMENT
        else:
            method = METHOD_RERANKED

        reranked = sorted(bert_score.items(), key=lambda item: -item[1])
        return Prediction(
            response=manager.responses[chosen],
            method=method,
            similarity=float(similarity[chosen]),
            rerank_score=bert_score[chosen],
            ranked=ranked,
            semantic_top=self._top(similarity, self.top_k),
            reranked=reranked[: self.top_k],
        )
