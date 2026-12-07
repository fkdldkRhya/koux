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


def test_check_displays_model_latency_and_tokens(runner, monkeypatch, settings, glossary):
    from koux.adapters.base import set_last_usage

    base_fn = replacer({"이 줄을 뺍니다": ("줄 삭제", "버튼은 명사형")})

    class UsageFakeAdapter(FakeAdapter):
        async def generate(self, messages, *, temperature, max_tokens, json_mode=False):
            out = await super().generate(messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode)
            usage = {"prompt_tokens": 1500, "cached_tokens": 1200, "completion_tokens": 45, "total_tokens": 1545}
            self.last_usage = usage
            set_last_usage(usage)
            return out

    eng = Engine(UsageFakeAdapter(base_fn), glossary, settings)
    monkeypatch.setattr(cli, "build_engine", lambda s, project=None, **kw: eng)
    monkeypatch.setattr(cli, "Settings", lambda: settings)

    r_panel = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button"])
    assert r_panel.exit_code == 0, r_panel.output
    assert "Model" in r_panel.output and "fake" in r_panel.output
    assert "Latency" in r_panel.output and "polish" in r_panel.output
    assert "Tokens" in r_panel.output and "1,500 in (1,200 cached)" in r_panel.output and "45 out" in r_panel.output

    # 2nd identical call hits Engine LRU cache (0 LLM calls)
    r_cached = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button"])
    assert r_cached.exit_code == 0, r_cached.output
    assert "Cache" in r_cached.output and "hit (0 LLM calls)" in r_cached.output

    eng.clear_cache()
    r_json = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button", "--json"])
    assert r_json.exit_code == 0, r_json.output
    data = json.loads(r_json.stdout)
    assert data["stats"]["llm_calls"] == 1
    assert data["stats"]["prompt_tokens"] == 1500
    assert data["stats"]["cached_tokens"] == 1200
    assert data["stats"]["completion_tokens"] == 45
    assert data["stats"]["total_tokens"] == 1545
    assert data["stats"]["steps"][0]["stage"] == "polish"


def test_check_routes_to_team_server_and_local_flag_bypasses(runner, monkeypatch, settings, glossary, respx_mock):
    remote_settings = settings.model_copy(update={"server_url": "http://team.local:8000", "client_key": "k-secret"})
    monkeypatch.setattr(cli, "Settings", lambda: remote_settings)
    eng = Engine(FakeAdapter(replacer({"이 줄을 뺍니다": ("로컬 삭제", "로컬")})), glossary, remote_settings)
    monkeypatch.setattr(cli, "build_engine", lambda s, project=None, **kw: eng)

    route = respx_mock.post("http://team.local:8000/v1/polish").respond(
        json={
            "original": "이 줄을 뺍니다",
            "polished": "줄 삭제",
            "changed": True,
            "reason": "버튼 명사형",
            "tone": "friendly",
            "adapter": "mlx:qwen3-4b",
            "request_id": "req-1",
            "stats": {
                "adapter": "mlx:qwen3-4b",
                "elapsed_ms": 820.0,
                "llm_calls": 1,
                "prompt_tokens": 2200,
                "cached_tokens": 2000,
                "completion_tokens": 40,
                "total_tokens": 2240,
                "tokens_per_sec": 48.8,
                "steps": [{"stage": "polish", "ms": 815.0}],
            },
        }
    )

    r_remote = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button"])
    assert r_remote.exit_code == 0, r_remote.output
    assert route.called
    assert route.calls[0].request.headers["authorization"] == "Bearer k-secret"
    assert "remote · mlx:qwen3-4b" in r_remote.output
    assert "2,200 in (2,000 cached)" in r_remote.output

    r_local = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button", "--local", "--no-reason", "--json"])
    assert r_local.exit_code == 0, r_local.output
    local_data = json.loads(r_local.stdout)
    assert local_data["polished"] == "로컬 삭제" and local_data["reason"] == ""

    r_remote_fast = runner.invoke(cli.app, ["check", "이 줄을 뺍니다", "--type", "button", "--no-reason"])
    assert r_remote_fast.exit_code == 0, r_remote_fast.output
    assert json.loads(route.calls[1].request.content)["include_reason"] is False


def test_check_displays_gate_skip_when_gate_skips_llm(runner, monkeypatch, settings, glossary):
    class LowScoreGate:
        def score_batch(self, pairs):
            return [0.05 for _ in pairs]

    eng = Engine(FakeAdapter(replacer({})), glossary, settings, gate=LowScoreGate())
    monkeypatch.setattr(cli, "build_engine", lambda s, project=None, **kw: eng)
    monkeypatch.setattr(cli, "Settings", lambda: settings)

    r = runner.invoke(cli.app, ["check", "변경 내용을 저장했어요.", "--type", "toast"])
    assert r.exit_code == 0, r.output
    assert "Gate" in r.output and "skipped LLM" in r.output and "0.05" in r.output
    assert "0 LLM calls" in r.output
