import json
from pathlib import Path

from koux.hooks.agents import AGENTS
from koux.hooks.agents.base import StopDecision
from koux.hooks.agents.codex import CodexAdapter, parse_apply_patch

PATCH = """*** Begin Patch
*** Add File: src/A.tsx
+export const A = () => <Button>이 줄을 뺍니다</Button>
*** Update File: src/B.tsx
@@
-  <p>old</p>
+  <p>삭제가 완료되었습니다</p>
*** Delete File: src/C.tsx
*** Update File: src/D.tsx
*** Move to: src/E.tsx
@@
+<b>이동</b>
*** End Patch"""


def test_parse_apply_patch(tmp_path):
    files = parse_apply_patch(PATCH, tmp_path)
    assert [f.path for f in files] == [tmp_path / "src/A.tsx", tmp_path / "src/B.tsx", tmp_path / "src/E.tsx"]
    assert "삭제가 완료되었습니다" in files[1].changed_text and "old" not in files[1].changed_text
    assert files[0].changed_text.startswith("export const A")


def test_parse_absolute_paths(tmp_path):
    files = parse_apply_patch("*** Begin Patch\n*** Add File: /abs/X.tsx\n+가\n*** End Patch", tmp_path)
    assert files[0].path == Path("/abs/X.tsx")


def test_parse_edit_payload():
    p = {"session_id": "s1", "cwd": "/repo", "hook_event_name": "PostToolUse", "tool_name": "apply_patch",
         "tool_input": {"command": PATCH}, "tool_use_id": "t1"}
    ev = CodexAdapter().parse_edit(p)
    assert ev.agent == "codex" and ev.session_id == "s1" and len(ev.files) == 3


def test_parse_edit_input_as_list_or_string():
    p = {"session_id": "s1", "cwd": "/repo", "tool_name": "apply_patch", "tool_input": {"input": PATCH}}
    assert len(CodexAdapter().parse_edit(p).files) == 3
    p = {"session_id": "s1", "cwd": "/repo", "tool_name": "apply_patch", "tool_input": PATCH}
    assert len(CodexAdapter().parse_edit(p).files) == 3


def test_non_edit_tool_none():
    assert CodexAdapter().parse_edit({"tool_name": "Bash", "tool_input": {"command": "ls"}}) is None


def test_feedback_is_block():
    out, code = CodexAdapter().feedback_output("x")
    assert json.loads(out) == {"decision": "block", "reason": "x"} and code == 0


def test_stop():
    a = CodexAdapter()
    ev = a.parse_stop({"session_id": "s1", "cwd": "/repo", "stop_hook_active": True})
    assert ev.already_continued
    assert json.loads(a.stop_output(StopDecision(True, "y"))[0]) == {"decision": "block", "reason": "y"}
    assert a.stop_output(StopDecision(False))[0] == ""


def test_registered():
    assert isinstance(AGENTS["codex"], CodexAdapter)
