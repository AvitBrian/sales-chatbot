"""Settings for the models, the training script and the web app."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    number = int(value)
    if number <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return number


@dataclass
class ModelConfig:
    """All paths default to one artifacts folder, so SALESBOT_ARTIFACTS_DIR moves everything at once."""

    artifacts_dir: str = "artifacts"
    model_path: str = ""  # fine-tuned classifier and its tokenizer
    semantic_model_path: str = ""  # sentence-transformer used for semantic search
    label_mapping_path: str = ""  # response text -> class ID
    embeddings_path: str = ""  # one embedding per response, row i = class ID i
    max_length: int = 64  # tokens; customer messages are short, so 512 only wasted time
    top_k: int = 5
    max_input_chars: int = 1000
    max_request_bytes: int = 16 * 1024

    def __post_init__(self) -> None:
        root = Path(self.artifacts_dir)
        self.model_path = self.model_path or str(root / "classifier")
        self.semantic_model_path = self.semantic_model_path or str(root / "sentence_model")
        self.label_mapping_path = self.label_mapping_path or str(root / "label_mapping.json")
        self.embeddings_path = self.embeddings_path or str(root / "response_embeddings.npy")

    @classmethod
    def from_env(cls) -> ModelConfig:
        return cls(
            artifacts_dir=os.environ.get("SALESBOT_ARTIFACTS_DIR", "artifacts"),
            max_length=_env_int("SALESBOT_MAX_LENGTH", 64),
            top_k=_env_int("SALESBOT_TOP_K", 5),
            max_input_chars=_env_int("SALESBOT_MAX_INPUT_CHARS", 1000),
        )

    def required_paths(self) -> dict:
        return {
            "classifier": self.model_path,
            "sentence model": self.semantic_model_path,
            "label mapping": self.label_mapping_path,
            "response embeddings": self.embeddings_path,
        }

    def missing_names(self) -> list:
        """No paths, so safe to show to users."""
        return [name for name, path in self.required_paths().items() if not Path(path).exists()]

    def missing_paths(self) -> list:
        return [f"{name} ({path})" for name, path in self.required_paths().items() if not Path(path).exists()]
