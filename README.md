# Sales chatbot

A retrieval-based sales assistant. Type a customer message and it picks the best reply from several hundred salesperson replies. It never writes new text, so it can't invent products or prices.

![Chat interface](docs/screenshots/chat.png)

[Video demo](https://drive.google.com/file/d/1wlPwvtLfGfF-v8KR9NLjVRFK_EofYne2/view?usp=sharing)

## How it works

- A fine-tuned BERT classifier ranks the replies, and a sentence-embedding search finds the replies closest in meaning.
- If the classifier's top pick is among the 5 closest, the app uses it. Otherwise it uses the closest match.
- Each message is answered on its own; the bot has no memory of the conversation.

## Results

On 83 messages from conversations the models never saw, choosing from 496 replies:

| Method | Right reply first | Right reply in top 5 | Word overlap (F1) |
|---|---:|---:|---:|
| Semantic search (what the app answers with) | 37% | 59% | 0.57 |
| TF-IDF over the replies (baseline) | 24% | 36% | 0.43 |
| Fine-tuned BERT classifier | 0% | 1% | 0.17 |

The classifier doesn't help: 82 of the 83 test replies never appear in training, and a classifier can only pick replies it was trained on. Its pick was never in the semantic top 5, so every answer came from semantic search, which beats the TF-IDF baseline. The test set is small, so treat these as rough numbers (the 95% interval for 37% is 28–48%).

## Run it

Python 3.9 to 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/train.py        # downloads the data and models, then trains
python scripts/evaluate.py
python wsgi.py                 # http://127.0.0.1:5000
```

Or with Docker, which keeps the trained models in a volume:

```bash
docker compose run --rm train      # the faster settings below, about 30 minutes
docker compose run --rm evaluate
docker compose up app              # http://127.0.0.1:8000
```

On a laptop, `python scripts/train.py --model-name distilbert-base-uncased --epochs 3 --max-minutes 30` is a faster first run. Tests: `pip install -r requirements-dev.txt && pytest -q`. Every script lists its options with `--help`.

The API is `POST /api/v1/predict` with `{"message": "..."}`; it returns the reply and how it was chosen. `GET /healthz` reports whether the models are loaded. Details are in the [model card](docs/model-card.md).

## Credits

Data from [goendalf666/sales-conversations](https://huggingface.co/datasets/goendalf666/sales-conversations); models [bert-base-uncased](https://huggingface.co/bert-base-uncased) and [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Built by Avit Brian Mugisha.
