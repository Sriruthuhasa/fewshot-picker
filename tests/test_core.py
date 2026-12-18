import json

import pytest

from fewshot_picker import Example, load_jsonl, pick, render_prompt, tokenize
from fewshot_picker.cli import main

EX = [
    Example("I was charged twice for my subscription", "billing", "billing"),
    Example("Refund the duplicate charge on my card", "billing", "billing"),
    Example("My card was charged twice this month please refund", "billing", "billing"),
    Example("The app crashes when I upload a photo", "bug", "bug"),
    Example("How do I change my subscription plan", "account", "account"),
    Example("Please add dark mode", "feature_request", "feature_request"),
]


def test_tokenize_drops_stopwords_and_case():
    assert tokenize("The App CRASHES on upload!") == ["app", "crashes", "upload"]


def test_most_relevant_first():
    out = pick(EX, "app crashes on photo upload", k=1)
    assert out[0].index == 3


def test_k_limits_results():
    assert len(pick(EX, "charged twice refund", k=2)) == 2


def test_lambda_one_is_pure_relevance_order():
    out = pick(EX, "charged twice refund card", k=3, lambda_=1.0)
    rels = [p.relevance for p in out]
    assert rels == sorted(rels, reverse=True)


def test_low_lambda_adds_diversity():
    relevant = pick(EX, "charged twice card refund subscription", k=3, lambda_=1.0)
    diverse = pick(EX, "charged twice card refund subscription", k=3, lambda_=0.3)
    assert len({p.example.label for p in diverse}) > len({p.example.label for p in relevant})


def test_token_budget_respected():
    out = pick(EX, "charged twice refund", k=5, max_tokens=25)
    assert sum(p.example.tokens for p in out) <= 25
    assert out


def test_per_label_cap():
    out = pick(EX, "charged twice refund card", k=4, lambda_=1.0, per_label=1)
    labels = [p.example.label for p in out]
    assert labels.count("billing") == 1


def test_min_relevance_filters_unrelated():
    out = pick(EX, "dark mode", k=5, min_relevance=0.1)
    assert [p.index for p in out] == [5]


def test_invalid_lambda_raises():
    with pytest.raises(ValueError):
        pick(EX, "x", lambda_=1.5)


def test_empty_inputs():
    assert pick([], "anything") == []
    assert pick(EX, "anything", k=0) == []


def test_render_prompt_ends_with_query():
    out = pick(EX, "app crashes", k=1)
    text = render_prompt(out, "app freezes")
    assert text.startswith("Input: The app crashes")
    assert text.endswith("Input: app freezes\nOutput:")


def test_load_jsonl_and_missing_keys(tmp_path):
    f = tmp_path / "ex.jsonl"
    f.write_text('{"input": "a b", "output": "c", "label": "x", "id": 7}\n\n', encoding="utf-8")
    ex = load_jsonl(f)
    assert ex[0].label == "x" and ex[0].meta == {"id": 7}
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"input": "only"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl(bad)


def test_cli_json_output(tmp_path, capsys):
    f = tmp_path / "ex.jsonl"
    f.write_text("\n".join(json.dumps({"input": e.input, "output": e.output, "label": e.label}) for e in EX), encoding="utf-8")
    assert main([str(f), "app crashes on upload", "-k", "2", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 2 and data[0]["label"] == "bug"


def test_cli_missing_file_returns_2(capsys):
    assert main(["no-such-file.jsonl", "q"]) == 2
