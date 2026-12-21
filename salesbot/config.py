from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    artifacts_dir: str = "artifacts"
    top_k: int = 5
    max_input_chars: int = 1000
    max_request_bytes: int = 16 * 1024
    reranker_path: str = field(init=False)  # BERT fine-tuned to score how well a reply answers a message
    semantic_model_path: str = field(init=False)  # the fine-tuned matcher
    replies_path: str = field(init=False)  # the reply bank, index = reply ID
    embeddings_path: str = field(init=False)  # one matcher embedding per reply, row i = reply ID i
    settings_path: str = field(init=False)  # how the app combines the two models, chosen on validation

    def __post_init__(self) -> None:
        root = Path(self.artifacts_dir)
        self.reranker_path = str(root / "reranker")
        self.semantic_model_path = str(root / "sentence_model")
        self.replies_path = str(root / "replies.json")
        self.embeddings_path = str(root / "response_embeddings.npy")
        self.settings_path = str(root / "reranker.json")

    @classmethod
    def from_env(cls) -> ModelConfig:
        """Settings from the SALESBOT_* variables (see .env.example); unset ones keep the defaults above."""
        return cls(
            artifacts_dir=os.environ.get("SALESBOT_ARTIFACTS_DIR", cls.artifacts_dir),
            top_k=int(os.environ.get("SALESBOT_TOP_K", cls.top_k)),
            max_input_chars=int(os.environ.get("SALESBOT_MAX_INPUT_CHARS", cls.max_input_chars)),
        )
