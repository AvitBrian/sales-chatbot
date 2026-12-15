# Model card: sales chatbot reply selector

## Purpose

Picks a salesperson reply for a customer message from a fixed bank of replies in a public dataset. It is a portfolio and learning project, not a production sales agent: it cannot write new text, does not know any real catalogue, prices or stock, and should not be used to answer real customers without a person checking the replies.

## Data

- Source: [goendalf666/sales-conversations](https://huggingface.co/datasets/goendalf666/sales-conversations) (Hugging Face), multi-turn customer and salesperson conversations. How they were produced (written by people or generated) has not been checked; read the dataset card before drawing conclusions from the results.
- Pairs: each customer turn is paired with the salesperson turn that follows it; speaker labels are removed.
- Split: the first 500 pairs are split 70/15/15 train/validation/test **by conversation** with seed 42, so no conversation is shared between splits. The pairs of each split are saved in `artifacts/splits/`.
- Extra training pairs: 5,000 more pairs from conversations with no turn in those 500 (`--extra-pairs`). They train both models; they are not in the reply bank.
- Reply bank: every distinct reply in the three splits, 496 in all, gets an ID (`artifacts/label_mapping.json`). The app answers only with these.

## Models

| Component | Setting |
|---|---|
| Matcher | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`, fine-tuned for up to 3 epochs with in-batch negatives (batch 32, learning rate 2e-5); the epoch with the best validation top-1 is kept. It shortlists the 10 replies closest in meaning. |
| Re-ranker | `bert-base-uncased` fine-tuned as a cross-encoder for 1 epoch (batch 16, learning rate 2e-5, inputs up to 128 tokens). Each training message has its right reply, 2 wrong replies the untuned matcher ranks high and 1 at random; near-copies of the right reply (cosine above 0.9) are skipped. |
| Combining them | The matcher alone, BERT alone on the shortlist, or the matcher's similarity plus a weight times BERT's score, chosen by validation top-1 (then MRR@10). The current model uses the matcher alone. |
| Baselines | TF-IDF (word 1-2 grams) message-to-reply similarity; TF-IDF nearest training question, returning its reply |

## Performance

Test split: 83 messages, 496 replies to choose from (`artifacts/metrics.json`, figures in `docs/figures/`).

| Method | Top-1 | Top-5 | Token F1 |
|---|---:|---:|---:|
| Fine-tuned matcher, as served | 47% (37–58%) | 78% (68–86%) | 0.68 |
| BERT re-ranking the shortlist | 12% (7–21%) | – | – |
| TF-IDF over replies | 24% (16–34%) | 36% (27–47%) | 0.43 |
| TF-IDF over training questions | 1% | 1% | 0.33 |

Brackets are 95% Wilson intervals. The right reply is on the matcher's shortlist of 10 for 88% of test messages, which is the most a re-ranker could reach. On validation, the matcher alone had 46% top-1, BERT alone 20%, and the best mix 43%, so the app uses the matcher alone.

## What was tried

- **A classifier over every reply** (the first version): almost every test reply is missing from training, and a classifier can only return replies it was trained on, so it found 0% of them.
- **Reply kinds:** the replies were grouped into 30 kinds and BERT learned which kind a message needs. It named the right kind for 71% of test messages (12% by always guessing the most common kind), but restricting or weighting the matcher by those kinds lowered its accuracy.
- **Re-ranking with the matcher's mistakes as wrong examples:** BERT learned that a reply close to the message is usually wrong and scored 2% on test. Choosing the wrong examples with the untuned matcher and adding random ones raised that to 12%, still below the matcher.

## Limitations

- The exact-match metrics are strict: a reply that says the same thing in other words counts as wrong. Token F1 gives partial credit, but it is a rough measure of meaning.
- The test set is small (83 messages), so every rate carries a wide interval.
- The bank comes from one dataset; replies may not fit other industries, languages or tones.
- No memory: each message is answered on its own, without the earlier turns.
