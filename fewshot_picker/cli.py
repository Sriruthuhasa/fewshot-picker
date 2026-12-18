"""Command line: fewshot-picker examples.jsonl "query" -k 3"""
from __future__ import annotations

import argparse
import json
import sys

from .core import load_jsonl, pick, render_prompt


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fewshot-picker", description=__doc__)
    p.add_argument("examples", help="JSONL file with input/output (and optional label) per line")
    p.add_argument("query", help="the new input you want examples for")
    p.add_argument("-k", type=int, default=3, help="number of examples (default 3)")
    p.add_argument("--lambda", dest="lambda_", type=float, default=0.7,
                   help="1.0 = relevance only, lower = more diverse (default 0.7)")
    p.add_argument("--max-tokens", type=int, default=None, help="token budget for the examples")
    p.add_argument("--min-relevance", type=float, default=0.0)
    p.add_argument("--per-label", type=int, default=None, help="max examples per label")
    p.add_argument("--format", choices=["table", "json", "prompt"], default="table")
    a = p.parse_args(argv)
    try:
        examples = load_jsonl(a.examples)
        picked = pick(examples, a.query, a.k, a.lambda_, a.max_tokens, a.min_relevance, a.per_label)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.format == "prompt":
        print(render_prompt(picked, a.query))
    elif a.format == "json":
        print(json.dumps([{"index": x.index, "relevance": x.relevance, "mmr": x.mmr,
                           "label": x.example.label, "input": x.example.input,
                           "output": x.example.output} for x in picked], indent=2))
    else:
        print(f"{'#':>3}  {'rel':>6}  {'mmr':>7}  {'label':<10} input")
        for x in picked:
            print(f"{x.index:>3}  {x.relevance:>6.3f}  {x.mmr:>7.3f}  {str(x.example.label or '-'):<10} {x.example.input[:60]}")
        total = sum(x.example.tokens for x in picked)
        print(f"picked {len(picked)} of {len(examples)} examples, ~{total} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
