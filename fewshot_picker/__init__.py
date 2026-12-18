"""Pick relevant and diverse few-shot examples for an LLM prompt (offline, stdlib only)."""
from .core import Example, Picked, load_jsonl, pick, render_prompt, tokenize

__all__ = ["Example", "Picked", "load_jsonl", "pick", "render_prompt", "tokenize"]
__version__ = "0.1.0"
