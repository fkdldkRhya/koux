import asyncio
import json

import pytest
from typer.testing import CliRunner

import koux.cli as cli
from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.evalrun import run_eval
from koux.types import Tone


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def fake_engine(monkeypatch, settings, glossary):
    eng = Engine(FakeAdapter(replacer({"이 줄을 뺍니다": ("줄 삭제", "버튼은 명사형")})), glossary, settings)
    seen = {}

    def build(s, project=None, **kw):
        seen["project"] = project
        return eng

    monkeypatch.setattr(cli, "build_engine", build)
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    return eng


def test_check_json(runner, fake_engine):
    r = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button", "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["polished"] == "줄 삭제"


def test_check_tone_from_project(runner, fake_engine, tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".koux.yaml").write_text("tone: b2b\n")
    monkeypatch.chdir(tmp_path)
    r = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--json"])
    assert json.loads(r.stdout)["tone"] == "b2b"


def test_check_tone_flag_wins(runner, fake_engine, tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".koux.yaml").write_text("tone: b2b\n")
    monkeypatch.chdir(tmp_path)
    r = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--tone", "formal", "--json"])
    assert json.loads(r.stdout)["tone"] == "formal"


def test_eval_counts_overcorrection(tmp_path, settings, glossary):
    eng = Engine(FakeAdapter(replacer({"저장": ("저장하기", "x")})), glossary, settings)
    p = tmp_path / "e.jsonl"
    p.write_text(
        '{"id":"1","text":"저장","component_type":"button","tone":"friendly","expected":"저장"}\n'
        '{"id":"2","text":"{name}님","component_type":"label","tone":"friendly","expected":"{name}님"}\n',
        encoding="utf-8",
    )
    rep = asyncio.run(run_eval(eng, p, Tone.FRIENDLY))
    assert rep.overcorrections == 1 and rep.exact_match == 1 and rep.placeholder_failures == 0
    assert len(rep.rows) == 2 and rep.latency_p95 >= rep.latency_p50 >= 0


def test_eval_counts_placeholder_failures(tmp_path, settings, glossary):
    settings.max_repair = 0
    eng = Engine(FakeAdapter(replacer({"⟦0⟧님 환영합니다": ("환영해요", "x")})), glossary, settings)
    p = tmp_path / "e.jsonl"
    p.write_text('{"id":"1","text":"{name}님 환영합니다","component_type":"toast","tone":"friendly"}\n', encoding="utf-8")
    rep = asyncio.run(run_eval(eng, p, Tone.FRIENDLY))
    assert rep.placeholder_failures == 1


def test_naturalness_evalset_is_valid():
    from pathlib import Path

    rows = [json.loads(l) for l in Path("eval/naturalness.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) >= 40
    assert sum(1 for r in rows if r.get("label") == "keep") >= 20
    assert sum(1 for r in rows if r.get("label") == "change") >= 20


@pytest.mark.parametrize("cmd", [["check", "저장", "--json"], ["eval", "eval/naturalness.jsonl"]])
def test_model_flag_overrides_settings(cmd, runner, monkeypatch, settings, glossary):
    seen = {}

    def build(s, project=None, **kw):
        seen["model"] = s.model
        return Engine(FakeAdapter(replacer({})), glossary, s)

    monkeypatch.setattr(cli, "build_engine", build)
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    r = runner.invoke(cli.app, [*cmd, "--model", "gemma4:26b-a4b"])
    assert r.exit_code == 0, r.output
    assert seen["model"] == "gemma4:26b-a4b"


def test_eval_batch_options_reach_engine_and_report(runner, monkeypatch, settings, glossary, tmp_path):
    seen = {}

    def build(s, project=None, **kw):
        seen.update(batch=s.batch_size, temperature=s.temperature, seed=s.seed)
        return Engine(FakeAdapter(replacer({})), glossary, s)

    monkeypatch.setattr(cli, "build_engine", build)
    monkeypatch.setattr(cli, "Settings", lambda: settings)
    out = tmp_path / "r.json"
    r = runner.invoke(cli.app, ["eval", "eval/holdout.jsonl", "--batch", "8", "--temperature", "0", "--seed", "3", "--auto", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert seen == {"batch": 8, "temperature": 0.0, "seed": 3}
    rep = json.loads(out.read_text())
    assert rep["keep_total"] >= 30 and rep["change_total"] >= 30 and "call_p95" in rep and "flips" in rep
    assert {"id", "label", "text", "polished", "changed", "verify_rule"} <= set(rep["rows"][0])
