# Model card: sales chatbot reply selector

## Purpose

Picks a salesperson reply for a customer message from a fixed bank of replies in a public dataset. It is a portfolio and learning project, not a production sales agent: it cannot write new text, does not know any real catalogue, prices or stock, and should not be used to answer real customers without a person checking the replies.

## Data

- Source: [goendalf666/sales-conversations](https://huggingface.co/datasets/goendalf666/sales-conversations) (Hugging Face), multi-turn customer and salesperson conversations. How they were produced (written by people or generated) has not been checked; read the dataset card before drawing conclusions from the results.
- Pairs: each customer turn is paired with the salesperson turn that follows it; speaker labels are removed. The first 500 pairs are used (`--n-pairs` changes this).
- Split: 70/15/15 train/validation/test **by conversation** with seed 42, so no conversation is shared between splits. The pairs of each split are saved in `artifacts/splits/`.
- Reply bank: every distinct reply in all three splits gets a class ID (`artifacts/label_mapping.json`). Almost all replies are unique sentences.

## Models

| Component | Setting |
|---|---|
| Classifier | `bert-base-uncased` fine-tuned with one class per reply; AdamW, learning rate 5e-5, batch 8, 6 epochs (the last one is kept), 10% linear warm-up, inputs truncated at 64 tokens. `--model-name distilbert-base-uncased` is supported for faster training. |
| Semantic search | `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity between the message and each reply |
| Agreement rule | Return the classifier's first choice if it is in the semantic top 5, otherwise the top semantic match |
| Baselines | TF-IDF (word 1-2 grams) message-to-reply similarity; TF-IDF nearest training question, returning its reply |

## Epoch choice

Training runs for a fixed number of epochs and keeps the last one, because almost every validation reply is missing from the training split and validation loss on those replies cannot rank epochs. The log records training accuracy and top-5 accuracy on the validation replies that do occur in training, in `classifier/training_config.json`.

## Performance

Test split: 83 messages, 496 replies to choose from (`artifacts/metrics.json`, figures in `docs/figures/`).

| Method | Top-1 | Top-5 | Token F1 |
|---|---:|---:|---:|
| Semantic search | 37% (28–48%) | 59% (48–69%) | 0.57 |
| Agreement rule, as served | 37% (28–48%) | – | 0.57 |
| TF-IDF over replies | 24% (16–34%) | 36% (27–47%) | 0.43 |
| TF-IDF over training questions | 1% | 1% | 0.33 |
| Classifier | 0% (0–4%) | 1% (0–7%) | 0.17 |

Brackets are 95% Wilson intervals. Only 1 of the 83 test replies occurs in the training split, so the classifier, which can only return replies it was trained on, almost never finds the right one. Its pick was never in the semantic top 5, so the agreement rule answered every message with semantic search; changing k from 1 to 10 makes no difference.

## Limitations

- Treating each reply as a class means the classifier can only return replies it saw in training. Most test replies are unique, so on the test split the classifier often has no correct class at all; `test_replies_seen_in_training` in `metrics.json` reports how often it does.
- The exact-match metrics are strict: a reply that says the same thing in other words counts as wrong. Token F1 gives partial credit, but it is a rough measure of meaning.
- The test split is small (83 messages), so every rate carries a wide interval; the metrics file includes 95% Wilson intervals.
- The bank comes from one dataset; replies may not fit other industries, languages or tones.
- No memory: each message is answered on its own, without the earlier turns.
