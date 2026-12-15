from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import ModelConfig
from .preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

METHOD_AGREEMENT = "agreement"  # BERT kept the matcher's closest reply first
METHOD_RERANKED = "reranked"  # BERT moved another reply from the shortlist to first
METHOD_SEMANTIC = "semantic"  # validation chose the matcher alone, so BERT was not used

RULE_MATCHER = "matcher"
RULE_RERANK = "rerank"
RULE_BLEND = "blend"

RETRY_HINT = "Run `python scripts/train.py`; the app loads the models on a later request, no restart needed."


class ModelNotReady(RuntimeError):
    """Raised when the trained artifacts are missing or could not be loaded."""


@dataclass
class Prediction:
    response: str
    method: str
    similarity: float  # cosine similarity between the message and the returned reply
    rerank_score: float  # BERT's score for the returned reply, 0 to 1
    ranked: list[tuple[int, float]] = field(default_factory=list)  # replies by the combined score
    semantic_top: list[tuple[int, float]] = field(default_factory=list)  # replies by similarity alone
    reranked: list[tuple[int, float]] = field(default_factory=list)  # the shortlist by BERT's score

    @property
    def response_id(self) -> int:
        return self.ranked[0][0]


def combine_scores(similarity: np.ndarray, shortlist: np.ndarray, rerank_scores: np.ndarray, rule: dict) -> np.ndarray:
    """One score per reply. The shortlist is ordered by the rule; every other reply follows by similarity."""
    name = rule["name"]
    if name == RULE_MATCHER:
        return similarity
    # Similarity is between -1 and 1, so this puts every reply off the shortlist below it
    scores = similarity - 10.0
    if name == RULE_RERANK:
        scores[shortlist] = 1.0 + rerank_scores
    elif name == RULE_BLEND:
        scores[shortlist] = similarity[shortlist] + rule["value"] * rerank_scores
    else:
        raise ValueError(f"unknown rule {name!r}")
    return scores


def responses_from_mapping(label_mapping: dict[str, int]) -> list[str]:
    """Order by ID, not JSON key order, so replies and embedding rows stay aligned."""
    ids = sorted(label_mapping.values())
    if ids != list(range(len(ids))):
        raise ModelNotReady("label mapping IDs must be the integers 0..n-1 without gaps or duplicates")
    responses = [""] * len(ids)
    for text, idx in label_mapping.items():
        responses[idx] = text
    return responses


class ModelManager:
    def __init__(self, config: ModelConfig):
        self.config = config
        self._lock = threading.Lock()
        self._loaded = False
        self.error: str | None = None
        self._failed_at = 0.0
        self.retry_seconds = 10.0
        self.label_mapping: dict[str, int] = {}
        self.responses: list[str] = []
        self.reranker: Any = None
        self.semantic_model: Any = None
        self.response_embeddings: np.ndarray | None = None
        self.rule: dict = {"name": RULE_MATCHER}
        self.depth = 10
        self.max_length = config.max_length

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """A failure is cached for retry_seconds, so a server started before training picks the models up later."""
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if self.error and time.monotonic() - self._failed_at < self.retry_seconds:
                raise ModelNotReady(self.error)
            try:
                self._load_all()
            except ModelNotReady as exc:
                self._fail(str(exc))
                raise
            except Exception as exc:  # corrupt or half-written files, version mismatches
                logger.exception("Models not loaded")
                self._fail("the trained models could not be loaded (details in the server log). " + RETRY_HINT)
                raise ModelNotReady(self.error) from exc
            self.error = None
            self._loaded = True
            logger.info("Models loaded: %d replies, shortlist of %d", len(self.responses), self.depth)

    def _fail(self, message: str) -> None:
        self.error = message
        self._failed_at = time.monotonic()
        logger.error("Models not loaded: %s", message)

    def _load_all(self) -> None:
        missing = self.config.missing_paths()
        if missing:
            logger.error("Missing artifacts: %s", ", ".join(missing))
            names = ", ".join(self.config.missing_names())
            raise ModelNotReady(f"the models are not trained yet (missing: {names}). {RETRY_HINT}")
        self.label_mapping = self._load_label_mapping()
        self.responses = responses_from_mapping(self.label_mapping)
        self._load_settings()
        self.reranker = self._load_reranker()
        self.semantic_model = self._load_semantic_model()
        self.response_embeddings = self._load_response_embeddings()
        self._check_sizes()

    def _load_label_mapping(self) -> dict[str, int]:
        with open(self.config.label_mapping_path, encoding="utf-8") as file:
            return {str(k): int(v) for k, v in json.load(file).items()}

    def _load_settings(self) -> None:
        with open(self.config.settings_path, encoding="utf-8") as file:
            settings = json.load(file)
        self.rule = dict(settings["rule"])
        self.depth = int(settings["depth"])
        self.max_length = int(settings.get("max_length", self.config.max_length))

    def _load_reranker(self) -> Any:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.config.reranker_path, max_length=self.max_length, device="cpu")

    def _load_semantic_model(self) -> Any:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.config.semantic_model_path, device="cpu")

    def _load_response_embeddings(self) -> np.ndarray:
        embeddings = np.load(self.config.embeddings_path).astype(np.float32)
        # Normalise once so cosine similarity is a dot product at query time
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.clip(norms, 1e-12, None)

    def _check_sizes(self) -> None:
        n = len(self.responses)
        rows = self.response_embeddings.shape[0]
        if rows != n:
            raise ModelNotReady(
                f"the trained files do not match: {n} replies in the label mapping and {rows} embeddings. {RETRY_HINT}"
            )


class ResponsePredictor:
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.preprocessor = TextPreprocessor()

    @property
    def top_k(self) -> int:
        return self.model_manager.config.top_k

    def _semantic_scores(self, query: str) -> np.ndarray:
        """Cosine similarity between the query and every reply (both sides are unit vectors)."""
        query_embedding = self.model_manager.semantic_model.encode([query], normalize_embeddings=True)
        query_embedding = np.asarray(query_embedding, dtype=np.float32)
        scores = query_embedding @ self.model_manager.response_embeddings.T
        return scores[0]

    def _rerank_scores(self, message: str, ids: np.ndarray) -> np.ndarray:
        responses = self.model_manager.responses
        pairs = [(message, responses[i]) for i in ids]
        return np.asarray(self.model_manager.reranker.predict(pairs, show_progress_bar=False), dtype=np.float32)

    @staticmethod
    def _top(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k highest scores as (ID, score); ties keep the lower ID first."""
        k = min(k, len(scores))
        indices = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in indices]

    def score(self, input_text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Similarity to every reply, the matcher's shortlist, and BERT's score for each reply on it."""
        self.model_manager.load()
        message = self.preprocessor.strip_speaker(input_text)
        similarity = self._semantic_scores(message)
        shortlist = np.argsort(-similarity, kind="stable")[: self.model_manager.depth]
        return similarity, shortlist, self._rerank_scores(message, shortlist)

    def predict(self, input_text: str) -> Prediction:
        similarity, shortlist, rerank_scores = self.score(input_text)
        manager = self.model_manager
        combined = combine_scores(similarity, shortlist, rerank_scores, manager.rule)
        ranked = self._top(combined, self.top_k)
        chosen = ranked[0][0]
        bert_score = dict(zip(map(int, shortlist), map(float, rerank_scores)))

        if manager.rule["name"] == RULE_MATCHER:
            method = METHOD_SEMANTIC
        elif chosen == int(shortlist[0]):
            method = METHOD_AGREEMENT
        else:
            method = METHOD_RERANKED

        reranked = sorted(bert_score.items(), key=lambda item: -item[1])
        return Prediction(
            response=manager.responses[chosen],
            method=method,
            similarity=float(similarity[chosen]),
            rerank_score=bert_score.get(chosen, 0.0),
            ranked=ranked,
            semantic_top=self._top(similarity, self.top_k),
            reranked=reranked[: self.top_k],
        )

    def semantic_search(self, query: str) -> list[tuple[str, float]]:
        self.model_manager.load()
        scores = self._semantic_scores(self.preprocessor.strip_speaker(query))
        return [(self.model_manager.responses[i], s) for i, s in self._top(scores, self.top_k)]

    def get_response(self, input_text: str) -> str:
        return self.predict(input_text).response
