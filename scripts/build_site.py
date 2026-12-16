"""Build the static website: the chat runs the fine-tuned matcher in the visitor's browser.

The app serves the matcher alone (chosen on validation), so the site gives the same replies.
Needs artifacts/ from scripts/train.py and scripts/evaluate.py, and the packages in requirements-site.txt.

    python scripts/build_site.py --out site
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from salesbot import create_app  # noqa: E402
from salesbot.config import ModelConfig  # noqa: E402
from salesbot.models import responses_from_mapping  # noqa: E402

PAGES = {"/": "index.html", "/performance": "performance.html", "/about": "about.html"}
TOKENIZER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]


def export_matcher(model_dir: Path, out: Path) -> None:
    """ONNX weights quantized to 8 bits, laid out the way transformers.js loads a model."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    (out / "onnx").mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (model_dir / name).exists():
            shutil.copy(model_dir / name, out / name)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = AutoModel.from_pretrained(model_dir).eval()

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).last_hidden_state

    sample = AutoTokenizer.from_pretrained(model_dir)(["a short example"], return_tensors="pt")
    inputs = ("input_ids", "attention_mask", "token_type_ids")
    full = out / "onnx" / "model.onnx"
    torch.onnx.export(
        Encoder(),
        tuple(sample[name] for name in inputs),
        full,
        input_names=list(inputs),
        output_names=["last_hidden_state"],
        dynamic_axes={name: {0: "batch", 1: "tokens"} for name in [*inputs, "last_hidden_state"]},
        opset_version=14,
        dynamo=False,
    )
    quantize_dynamic(full, out / "onnx" / "model_quantized.onnx", weight_type=QuantType.QUInt8, per_channel=True)
    full.unlink()


def write_replies(config: ModelConfig, out: Path) -> None:
    mapping = json.loads(Path(config.label_mapping_path).read_text(encoding="utf-8"))
    embeddings = np.load(config.embeddings_path).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replies.json").write_text(json.dumps(responses_from_mapping(mapping)), encoding="utf-8")
    embeddings.tofile(out / "embeddings.bin")


def relative_links(html: str) -> str:
    """The site lives under /sales-chatbot/ on GitHub Pages, so links must not start at the root."""
    for route, page in PAGES.items():
        html = html.replace(f'href="{route}"', f'href="{page}"')
    return re.sub(r'(href|src)="/static/', r'\1="static/', html)


def render_pages(config: ModelConfig, out: Path) -> None:
    app = create_app(config)
    app.config["STATIC_SITE"] = True
    client = app.test_client()
    for route, page in PAGES.items():
        response = client.get(route)
        if response.status_code != 200:
            raise SystemExit(f"{route} answered {response.status_code}")
        (out / page).write_text(relative_links(response.get_data(as_text=True)), encoding="utf-8")
    shutil.copytree(Path(app.root_path) / "static", out / "static", dirs_exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--out", default="site")
    parser.add_argument("--skip-model", action="store_true", help="Reuse the exported model in --out.")
    args = parser.parse_args()

    config = ModelConfig(artifacts_dir=args.artifacts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.skip_model:
        export_matcher(Path(config.semantic_model_path), out / "model" / "matcher")
    write_replies(config, out / "data")
    render_pages(config, out)
    print(f"Wrote the site to {out}/")


if __name__ == "__main__":
    main()
