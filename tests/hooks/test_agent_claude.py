import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import koux.cli as cli
from koux.hooks.agents import AGENTS
from koux.hooks.agents.base import StopDecision
from koux.hooks.agents.claude import ClaudeAdapter

FIX = Path(__file__).parent / "fixtures"


def fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_parse_edit():
    ev = ClaudeAdapter().parse_edit(fixture("claude_edit.json"))
    assert ev.agent == "claude" and ev.session_id == "bf421b5c-ee6d-4c4b-9461-aa36f2f7590f"
    assert ev.files[0].path == Path("/repo/A.tsx") and ev.files[0].changed_text == "안녕하세요"
    assert ev.cwd == Path("/repo")


def test_parse_write():
    ev = ClaudeAdapter().parse_edit(fixture("claude_write.json"))
    assert ev.files[0].path.name == "B.tsx" and "저장" in ev.files[0].changed_text


def test_parse_multiedit():
    p = fixture("claude_edit.json")
    p["tool_name"] = "MultiEdit"
    p["tool_input"] = {"file_path": "/repo/A.tsx", "edits": [{"old_string": "a", "new_string": "가"}, {"old_string": "b", "new_string": "나"}]}
    assert ClaudeAdapter().parse_edit(p).files[0].changed_text == "가\n나"


def test_parse_other_tool_is_none():
    p = fixture("claude_edit.json")
    p["tool_name"] = "Bash"
    assert ClaudeAdapter().parse_edit(p) is None


def test_parse_stop():
    ev = ClaudeAdapter().parse_stop(fixture("claude_stop.json"))
    assert ev.session_id and ev.already_continued is False


def test_feedback_shape():
    out, code = ClaudeAdapter().feedback_output("고치세요")
    assert code == 0
    assert json.loads(out) == {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "고치세요"}}


def test_feedback_truncated():
    out, _ = ClaudeAdapter().feedback_output("가" * 20000)
    assert len(json.loads(out)["hookSpecificOutput"]["additionalContext"]) <= 10000


def test_stop_block_shape():
    out, code = ClaudeAdapter().stop_output(StopDecision(True, "남음"))
    assert json.loads(out) == {"decision": "block", "reason": "남음"} and code == 0


def test_stop_pass_with_warning_is_system_message():
    out, code = ClaudeAdapter().stop_output(StopDecision(False, "상한 도달"))
    assert json.loads(out) == {"systemMessage": "상한 도달"} and code == 0


def test_pass_output_empty():
    assert ClaudeAdapter().pass_output() == ("", 0)


def test_registry():
    assert isinstance(AGENTS["claude"], ClaudeAdapter)


@pytest.fixture
def runner():
    return CliRunner()


def test_hook_cli_never_fails(runner):
    r = runner.invoke(cli.app, ["hook", "claude", "post-edit"], input="not json")
    assert r.exit_code == 0 and r.stdout == ""


def test_hook_cli_unknown_agent_passes(runner):
    r = runner.invoke(cli.app, ["hook", "nope", "post-edit"], input="{}")
    assert r.exit_code == 0 and r.stdout == ""


def test_hook_cli_routes_edit(runner, monkeypatch):
    seen = {}
    monkeypatch.setattr("koux.hooks.core.handle_edit", lambda ev, s, deliver=True: seen.update(ev=ev, deliver=deliver) or "피드백")
    r = runner.invoke(cli.app, ["hook", "claude", "post-edit"], input=json.dumps(fixture("claude_edit.json")))
    assert r.exit_code == 0 and json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] == "피드백"
    assert seen["deliver"] is True


def test_hook_cli_after_edit_does_not_deliver(runner, monkeypatch):
    seen = {}
    monkeypatch.setattr("koux.hooks.core.handle_edit", lambda ev, s, deliver=True: seen.update(deliver=deliver) or "x")
    payload = {"conversation_id": "c1", "workspace_roots": ["/repo"], "file_path": "/repo/A.tsx", "edits": []}
    runner.invoke(cli.app, ["hook", "cursor", "after-edit"], input=json.dumps(payload))
    assert seen["deliver"] is False


def test_hook_cli_routes_stop(runner, monkeypatch):
    monkeypatch.setattr("koux.hooks.core.handle_stop", lambda ev, s: StopDecision(True, "남음"))
    r = runner.invoke(cli.app, ["hook", "claude", "stop"], input=json.dumps(fixture("claude_stop.json")))
    assert json.loads(r.stdout) == {"decision": "block", "reason": "남음"}
