"""Core logic: TF-IDF vectors, cosine similarity and MMR selection under a token budget."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from how i in is it of on or that the this to was what "
    "when where which who why with you your my me do does can".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens with common stopwords removed."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def estimate_tokens(text: str) -> int:
    """Rough LLM token estimate (about 4 characters per token, at least 1)."""
    return max(1, math.ceil(len(text) / 4))


@dataclass
class Example:
    input: str
    output: str
    label: Optional[str] = None
    meta: Dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.input}\n{self.output}"

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class Picked:
    example: Example
    index: int
    relevance: float
    mmr: float


def load_jsonl(path) -> List[Example]:
    """Load examples from a JSONL file with keys input, output and optional label."""
    examples = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "input" not in row or "output" not in row:
            raise ValueError(f"line {n}: needs 'input' and 'output' keys")
        extra = {k: v for k, v in row.items() if k not in ("input", "output", "label")}
        examples.append(Example(row["input"], row["output"], row.get("label"), extra))
    return examples


def _tfidf(docs: List[List[str]]) -> tuple:
    df = Counter()
    for d in docs:
        df.update(set(d))
    n = len(docs)
    idf = {w: math.log((1 + n) / (1 + c)) + 1.0 for w, c in df.items()}
    return [_vec(d, idf) for d in docs], idf


def _vec(tokens: Iterable[str], idf: Dict[str, float]) -> Dict[str, float]:
    tf = Counter(tokens)
    v = {w: c * idf.get(w, 0.0) for w, c in tf.items() if idf.get(w, 0.0) > 0}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def pick(
    examples: List[Example],
    query: str,
    k: int = 3,
    lambda_: float = 0.7,
    max_tokens: Optional[int] = None,
    min_relevance: float = 0.0,
    per_label: Optional[int] = None,
) -> List[Picked]:
    """Select up to k examples with Maximal Marginal Relevance.

    lambda_=1.0 is pure relevance; lower values push for diversity.
    max_tokens caps the total estimated tokens of the chosen examples.
    per_label caps how many examples share the same label.
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be between 0 and 1")
    if k <= 0 or not examples:
        return []
    vecs, idf = _tfidf([tokenize(e.input) for e in examples])
    q = _vec(tokenize(query), idf)
    rel = [_cos(q, v) for v in vecs]
    remaining = [i for i in range(len(examples)) if rel[i] >= min_relevance]
    chosen: List[Picked] = []
    used = 0
    labels: Counter = Counter()
    while remaining and len(chosen) < k:
        best, best_score = None, -math.inf
        for i in remaining:
            sim = max((_cos(vecs[i], vecs[p.index]) for p in chosen), default=0.0)
            score = lambda_ * rel[i] - (1 - lambda_) * sim
            if score > best_score + 1e-12:
                best, best_score = i, score
        remaining.remove(best)
        ex = examples[best]
        if max_tokens is not None and used + ex.tokens > max_tokens:
            continue
        if per_label is not None and ex.label is not None and labels[ex.label] >= per_label:
            continue
        chosen.append(Picked(ex, best, round(rel[best], 4), round(best_score, 4)))
        used += ex.tokens
        labels[ex.label] += 1
    return chosen


def render_prompt(picked: List[Picked], query: str, input_tag: str = "Input", output_tag: str = "Output") -> str:
    """Render chosen examples plus the query as a few-shot prompt block."""
    parts = [f"{input_tag}: {p.example.input}\n{output_tag}: {p.example.output}" for p in picked]
    parts.append(f"{input_tag}: {query}\n{output_tag}:")
    return "\n\n".join(parts)
