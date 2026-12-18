# fewshot-picker

Pick the best few-shot examples for an LLM prompt: **relevant to the new input, not repeats of each other, and inside a token budget**.

Static few-shot prompts waste tokens on examples that do not match the request. `fewshot-picker` scores every example against the query with TF-IDF cosine similarity, then uses **Maximal Marginal Relevance (MMR)** to trade relevance against diversity. It runs fully offline: pure Python standard library, no API keys, no embedding model.

## Features

- TF-IDF + cosine relevance (stdlib only)
- MMR selection with a `lambda` knob (1.0 = relevance only, lower = more diverse)
- Token budget (`--max-tokens`) using a ~4 chars/token estimate
- Per-label cap (`--per-label`) so one class does not fill every slot
- Minimum relevance filter (`--min-relevance`)
- Output as a table, JSON, or a ready-to-paste few-shot prompt

## Install

```bash
git clone https://github.com/Sriruthuhasa/fewshot-picker
cd fewshot-picker
pip install -e ".[dev]"
```

## Examples file

One JSON object per line with `input`, `output` and an optional `label` (see `examples/support.jsonl`):

```json
{"input": "I was charged twice for my monthly subscription", "output": "billing", "label": "billing"}
```

## CLI usage

```bash
fewshot-picker examples/support.jsonl "I got charged twice, can I get a refund?" -k 3
```

Real output:

```
  #     rel      mmr  label      input
  2   0.618    0.433  billing    My card was charged twice this month, please refund one
  0   0.549    0.282  billing    I was charged twice for my monthly subscription
  1   0.262    0.086  billing    Refund the duplicate charge on my card
picked 3 of 8 examples, ~42 tokens
```

Cover more classes with one example per label, printed as a prompt:

```bash
fewshot-picker examples/support.jsonl "I got charged twice, can I get a refund?" -k 3 --per-label 1 --format prompt
```

```
Input: My card was charged twice this month, please refund one
Output: billing

Input: The app crashes when I upload a photo
Output: bug

Input: How do I change my subscription plan?
Output: account

Input: I got charged twice, can I get a refund?
Output:
```

Options: `-k`, `--lambda`, `--max-tokens`, `--min-relevance`, `--per-label`, `--format table|json|prompt`.

## Python usage

```python
from fewshot_picker import load_jsonl, pick, render_prompt

examples = load_jsonl("examples/support.jsonl")
chosen = pick(examples, "app freezes on upload", k=2, lambda_=0.7, max_tokens=200)
print(render_prompt(chosen, "app freezes on upload"))
```

## How it works

1. Tokenize (lowercase, drop stopwords) and build TF-IDF vectors for every example input.
2. Relevance = cosine(query, example).
3. MMR: repeatedly pick the example with the highest `lambda * relevance - (1 - lambda) * max_similarity_to_already_chosen`.
4. Skip examples that break the token budget or the per-label cap.

## Tests

```bash
pytest -q
```

## License

MIT (c) 2026 Sri Ruthuhasa Komma
