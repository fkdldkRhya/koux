import json

from koux.hooks.agents import AGENTS
from koux.hooks.agents.base import StopDecision
from koux.hooks.agents.cursor import CursorAdapter
from koux.hooks.agents.gemini import GeminiAdapter

CURSOR_EDIT = {
    "conversation_id": "c1", "generation_id": "g1", "hook_event_name": "afterFileEdit",
    "workspace_roots": ["/repo"], "file_path": "/repo/A.tsx",
    "edits": [{"old_string": "a", "new_string": "<b>이 줄을 뺍니다</b>"}, {"old_string": "b", "new_string": "<i>저장</i>"}],
}


def test_cursor_after_edit_parses():
    ev = CursorAdapter().parse_edit(CURSOR_EDIT)
    assert ev.agent == "cursor" and ev.session_id == "c1" and str(ev.cwd) == "/repo"
    assert "이 줄을 뺍니다" in ev.files[0].changed_text and "저장" in ev.files[0].changed_text


def test_cursor_session_fallbacks():
    p = dict(CURSOR_EDIT)
    del p["conversation_id"]
    assert CursorAdapter().parse_edit(p).session_id == "g1"


def test_cursor_stop():
    a = CursorAdapter()
    ev = a.parse_stop({"conversation_id": "c1", "status": "completed", "loop_count": 1, "workspace_roots": ["/repo"]})
    assert ev.already_continued and ev.session_id == "c1"
    assert json.loads(a.stop_output(StopDecision(True, "고쳐"))[0]) == {"followup_message": "고쳐"}
    assert json.loads(a.stop_output(StopDecision(False))[0]) == {}


def test_cursor_stop_not_completed_never_blocks(monkeypatch, settings):
    a = CursorAdapter()
    assert a.parse_stop({"conversation_id": "c1", "status": "aborted"}).skip


def test_cursor_feedback_is_additional_context():
    assert json.loads(CursorAdapter().feedback_output("x")[0]) == {"additional_context": "x"}


def test_gemini_parse_and_outputs():
    g = GeminiAdapter()
    ev = g.parse_edit({"session_id": "s", "cwd": "/repo", "hook_event_name": "AfterTool", "tool_name": "replace",
                       "tool_input": {"file_path": "/repo/A.tsx", "old_string": "a", "new_string": "<b>저장</b>"}})
    assert ev.files[0].changed_text == "<b>저장</b>"
    ev = g.parse_edit({"session_id": "s", "cwd": "/repo", "tool_name": "write_file", "tool_input": {"file_path": "B.tsx", "content": "<b>가</b>"}})
    assert ev.files[0].changed_text == "<b>가</b>"
    assert g.parse_edit({"tool_name": "run_shell_command", "tool_input": {}}) is None
    assert json.loads(g.feedback_output("x")[0]) == {"hookSpecificOutput": {"hookEventName": "AfterTool", "additionalContext": "x"}}
    assert json.loads(g.stop_output(StopDecision(True, "y"))[0]) == {"decision": "deny", "reason": "y"}
    assert json.loads(g.stop_output(StopDecision(False))[0]) == {}
    assert g.parse_stop({"session_id": "s", "cwd": "/repo", "stop_hook_active": True}).already_continued


def test_registered():
    assert {"cursor", "gemini"} <= set(AGENTS)


def test_cursor_post_tool_delivers(monkeypatch, settings):
    from koux.hooks.state import PendingIssue, SessionState

    with SessionState.locked(settings.home, "cursor", "c1", "/repo") as st:
        st.pending["k"] = PendingIssue(key="k", file="/repo/A.tsx", line=1, original="가", suggested="나", reason="r")
    out, code = CursorAdapter().deliver({"conversation_id": "c1", "workspace_roots": ["/repo"], "tool_name": "Write"}, settings)
    assert "나" in json.loads(out)["additional_context"] and code == 0
    out, _ = CursorAdapter().deliver({"conversation_id": "c1", "workspace_roots": ["/repo"]}, settings)
    assert json.loads(out) == {}


def test_antigravity_adapter():
    from koux.hooks.agents.antigravity import AntigravityAdapter

    a = AntigravityAdapter()
    ev = a.parse_edit({"conversationId": "c9", "workspacePaths": ["/repo"], "hookEventName": "PostToolUse",
                       "toolCall": {"name": "write_file", "args": {"file_path": "/repo/A.tsx", "content": "<b>저장</b>"}}})
    assert ev.session_id == "c9" and ev.files[0].changed_text == "<b>저장</b>"
    assert a.parse_edit({"toolCall": {"name": "run_command", "args": {}}}) is None
    st = a.parse_stop({"conversationId": "c9", "workspacePaths": ["/repo"], "continuationActive": True})
    assert st.already_continued and str(st.cwd) == "/repo"
    assert json.loads(a.stop_output(StopDecision(True, "고쳐"))[0]) == {"decision": "continue", "reason": "고쳐"}
    assert json.loads(a.stop_output(StopDecision(False))[0]) == {}
    assert "antigravity" in AGENTS
