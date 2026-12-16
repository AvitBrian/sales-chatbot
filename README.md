# Sales chatbot

A retrieval-based sales assistant. Type a customer message and it picks the best reply from several hundred salesperson replies. It never writes new text, so it can't invent products or prices.

Try it at [avitbrian.github.io/sales-chatbot](https://avitbrian.github.io/sales-chatbot/). The site runs the fine-tuned matcher in your browser, so the first visit downloads about 25 MB.

![Chat interface](docs/screenshots/chat.png)

[Video demo](https://drive.google.com/file/d/1wlPwvtLfGfF-v8KR9NLjVRFK_EofYne2/view?usp=sharing)

## How it works

- A sentence-embedding model, fine-tuned on about 5,000 customer and salesperson turns, compares the meaning of the message with every reply and shortlists the 10 closest.
- A BERT re-ranker reads the message together with each reply on the shortlist and scores how well it answers.
- How much weight BERT's score gets is chosen on validation messages. In the current model the matcher alone did best, so the app answers with it; the How it works page shows BERT's ranking beside it.
- Each message is answered on its own; the bot has no memory of the conversation.

## Results

On 83 messages from conversations the models never saw, choosing from 496 replies:

| Method | Right reply first | Right reply in top 5 | Word overlap (F1) |
|---|---:|---:|---:|
| Fine-tuned matcher (what the app answers with) | 47% | 78% | 0.68 |
| BERT re-ranking the matcher's shortlist | 12% | – | – |
| TF-IDF over the replies (baseline) | 24% | 36% | 0.43 |

The right reply is on the shortlist 88% of the time, so a better re-ranker has room to help, but the BERT trained here (one epoch on a laptop CPU) did not beat the matcher, and no mix of the two did better on validation. An earlier version, where BERT named the kind of reply a message needs, got the kind right 71% of the time but did not improve the answers either. The test set is small, so treat these as rough numbers (the 95% interval for 47% is 37–58%).

## Run it

Python 3.10 to 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/train.py        # downloads the data and models, then trains (about 75 minutes on a laptop)
python scripts/evaluate.py
python wsgi.py                 # http://127.0.0.1:5000
```

Or with Docker, which keeps the trained models in a volume:

```bash
docker compose run --rm train      # the faster settings below, about 20 minutes
docker compose run --rm evaluate
docker compose up app              # http://127.0.0.1:8000
```

`python scripts/train.py --model-name distilbert-base-uncased --extra-pairs 2000` is a faster first run. After training, `pip install -r requirements-site.txt && python scripts/build_site.py` rebuilds the website in `site/`; pushing it to main publishes it. Tests: `pip install -r requirements-dev.txt && pytest -q`. Every script lists its options with `--help`.

The API is `POST /api/v1/predict` with `{"message": "..."}`; it returns the reply, how it was chosen and both models' top replies. `GET /healthz` reports whether the models are loaded. Details are in the [model card](docs/model-card.md).

## Credits

Data from [goendalf666/sales-conversations](https://huggingface.co/datasets/goendalf666/sales-conversations); models [bert-base-uncased](https://huggingface.co/bert-base-uncased) and [sentence-transformers/multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1). Built by Avit Brian Mugisha.
