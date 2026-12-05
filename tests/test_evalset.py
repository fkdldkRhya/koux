"""홀드아웃 평가셋: 프롬프트에 정답이 섞이지 않아야 판단력을 잴 수 있다."""

import json
from importlib.resources import files
from pathlib import Path

import pytest

from koux.glossary import load_glossary

ROOT = Path(__file__).resolve().parents[1]


def rows(name: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def prompt_corpus() -> str:
    """모델이 보게 되는 고정 텍스트 전부: 시스템 프롬프트 + 글로서리(톤·컴포넌트·예시)."""
    g = load_glossary(None)
    return files("koux").joinpath("prompts", "system.md").read_text(encoding="utf-8") + json.dumps(g.model_dump(), ensure_ascii=False)


def leaked(name: str) -> list[str]:
    corpus = prompt_corpus()
    return [r["id"] for r in rows(name) if r["text"] in corpus]


@pytest.mark.parametrize("name", ["holdout.jsonl", "final.jsonl", "final2.jsonl", "final3.jsonl", "naturalness.jsonl"])
def test_eval_sets_have_no_prompt_leak(name):
    assert leaked(name) == []


def test_dev_evalset_leak_is_detected():  # 검사 자체가 동작하는지: 기존 평가셋은 예시와 겹친다
    assert len(leaked("evalset.jsonl")) >= 20


@pytest.mark.parametrize("name", ["holdout.jsonl", "final.jsonl", "final2.jsonl", "final3.jsonl"])
@pytest.mark.parametrize("label", ["keep", "change"])
def test_eval_set_size(name, label):
    assert sum(r["label"] == label for r in rows(name)) >= 30


@pytest.mark.parametrize("name", ["holdout.jsonl", "final.jsonl", "final2.jsonl", "final3.jsonl", "naturalness.jsonl"])
def test_keep_rows_expect_original(name):
    assert all(r.get("expected") == r["text"] for r in rows(name) if r["label"] == "keep")
