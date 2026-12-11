"""Model loading and the agreement rule: the classifier's pick if it is in the semantic top-k, else the top match."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import ModelConfig
from .preprocessing import TextPreprocessor

logger = logging.getLogger(__name__)

# How the final answer was chosen (shown in the chat UI and returned by the API)
METHOD_AGREEMENT = "agreement"  # classifier and semantic search pick the same response
METHOD_CLASSIFIER = "classifier"  # classifier's pick is in the semantic top-k, but not first
METHOD_SEMANTIC = "semantic"  # classifier's pick is not in the semantic top-k


RETRY_HINT = "Run `python scripts/train.py`; the app loads the models on a later request, no restart needed."


class ModelNotReady(RuntimeError):
    """Raised when the trained artifacts are missing or could not be loaded."""


@dataclass
class Prediction:
    """The reply returned for one message, how it was chosen, and both methods' ranked candidates (ID, score)."""

    response: str
    method: str
    similarity: float  # cosine similarity between the message and the returned response
    classifier_confidence: float  # softmax probability of the classifier's top class
    classifier_top: list[tuple[int, float]] = field(default_factory=list)
    semantic_top: list[tuple[int, float]] = field(default_factory=list)

    @property
    def response_id(self) -> int:
        """Class ID of the returned reply."""
        if self.method == METHOD_SEMANTIC:
            return self.semantic_top[0][0]
        return self.classifier_top[0][0]


def agreement_rule(classifier_pick: int, semantic_ids: list[int]) -> tuple[int, str]:
    """Trust the classifier only when semantic search also ranks its pick in the top k."""
    if classifier_pick == semantic_ids[0]:
        return classifier_pick, METHOD_AGREEMENT
    if classifier_pick in semantic_ids:
        return classifier_pick, METHOD_CLASSIFIER
    return semantic_ids[0], METHOD_SEMANTIC


def responses_from_mapping(label_mapping: dict[str, int]) -> list[str]:
    """Order by ID, not JSON key order, so replies, embedding rows and classifier outputs stay aligned."""
    ids = sorted(label_mapping.values())
    if ids != list(range(len(ids))):
        raise ModelNotReady("label mapping IDs must be the integers 0..n-1 without gaps or duplicates")
    responses = [""] * len(ids)
    for text, idx in label_mapping.items():
        responses[idx] = text
    return responses


class ModelManager:
    """Loads the trained artifacts once, on first use, and holds them for the predictor."""

    def __init__(self, config: ModelConfig):
        self.config = config
        self._lock = threading.Lock()
        self._loaded = False
        self.error: str | None = None
        self._failed_at = 0.0
        self.retry_seconds = 10.0  # wait between load attempts after a failure
        self.label_mapping: dict[str, int] = {}
        self.responses: list[str] = []
        self.bert_model: Any = None
        self.tokenizer: Any = None
        self.semantic_model: Any = None
        self.response_embeddings: np.ndarray | None = None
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
            logger.info("Models loaded: %d responses in the bank", len(self.responses))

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
        self.max_length = self._load_max_length()
        self.bert_model = self._load_bert_model()
        self.tokenizer = self._load_tokenizer()
        self.semantic_model = self._load_semantic_model()
        self.response_embeddings = self._load_response_embeddings()
        self._check_sizes()

    def _load_label_mapping(self) -> dict[str, int]:
        with open(self.config.label_mapping_path, encoding="utf-8") as file:
            return {str(k): int(v) for k, v in json.load(file).items()}

    def _load_max_length(self) -> int:
        """Use the max_length the classifier was trained with, if train.py recorded it."""
        training_config = Path(self.config.model_path) / "training_config.json"
        if training_config.exists():
            with open(training_config, encoding="utf-8") as file:
                return int(json.load(file).get("max_length", self.config.max_length))
        return self.config.max_length

    def _load_bert_model(self) -> Any:
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(self.config.model_path)
        model.eval()
        return model

    def _load_tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(self.config.model_path)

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
        labels = int(self.bert_model.config.num_labels)
        if rows != n or labels != n:
            raise ModelNotReady(
                f"the trained files do not match: {n} replies in the label mapping, {rows} embeddings, "
                f"{labels} classifier outputs. {RETRY_HINT}"
            )


class ResponsePredictor:
    """Answers a customer message with the agreement rule."""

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

    def _classifier_probs(self, text: str) -> np.ndarray:
        """Softmax over all replies from the fine-tuned classifier."""
        import torch

        inputs = self.model_manager.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_manager.max_length,
        )
        with torch.no_grad():
            logits = self.model_manager.bert_model(**inputs).logits
        return torch.softmax(logits, dim=-1)[0].cpu().numpy()

    @staticmethod
    def _top(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
        """The k highest scores as (reply ID, score); ties keep the lower ID first."""
        k = min(k, len(scores))
        indices = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in indices]

    # semantic_search, predict_with_bert and get_response keep their older names for existing callers;
    # the app and evaluate.py use predict().

    def semantic_search(self, query: str) -> list[tuple[str, float]]:
        self.model_manager.load()
        scores = self._semantic_scores(self.preprocessor.strip_speaker(query))
        return [(self.model_manager.responses[i], s) for i, s in self._top(scores, self.top_k)]

    def predict_with_bert(self, text: str) -> str:
        self.model_manager.load()
        probs = self._classifier_probs(self.preprocessor.prepare_query(text))
        return self.model_manager.responses[int(np.argmax(probs))]

    def predict(self, input_text: str) -> Prediction:
        """The classifier gets the cleaned text it was trained on; the sentence model gets it as written."""
        self.model_manager.load()
        probs = self._classifier_probs(self.preprocessor.prepare_query(input_text))
        scores = self._semantic_scores(self.preprocessor.strip_speaker(input_text))

        classifier_top = self._top(probs, self.top_k)
        semantic_top = self._top(scores, self.top_k)
        chosen, method = agreement_rule(classifier_top[0][0], [idx for idx, _ in semantic_top])

        return Prediction(
            response=self.model_manager.responses[chosen],
            method=method,
            similarity=float(scores[chosen]),
            classifier_confidence=float(classifier_top[0][1]),
            classifier_top=classifier_top,
            semantic_top=semantic_top,
        )

    def get_response(self, input_text: str) -> str:
        return self.predict(input_text).response
