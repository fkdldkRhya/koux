"""Codex CLI: PostToolUse(apply_patch|Edit|Write) + Stop.

feedback는 decision:block → Codex가 도구 결과를 피드백으로 바꾸고 모델이 이어서 작업한다(편집은 유지).
"""

import json
from pathlib import Path

from koux.hooks.agents.base import EditedFile, EditEvent, StopDecision, StopEvent

EDIT_TOOLS = {"apply_patch", "Edit", "Write"}


def parse_apply_patch(patch: str, cwd: Path) -> list[EditedFile]:
    files: list[EditedFile] = []
    current: Path | None = None
    added: list[str] = []

    def flush() -> None:
        if current is not None:
            files.append(EditedFile(current, "\n".join(added) if added else None))

    def resolve(p: str) -> Path:
        path = Path(p.strip())
        return path if path.is_absolute() else Path(cwd) / path

    for line in patch.splitlines():
        if line.startswith(("*** Add File: ", "*** Update File: ")):
            flush()
            current, added = resolve(line.split(": ", 1)[1]), []
        elif line.startswith("*** Delete File: "):
            flush()
            current, added = None, []
        elif line.startswith("*** Move to: ") and current is not None:
            current = resolve(line.split(": ", 1)[1])
        elif line.startswith("*** End Patch"):
            flush()
            current, added = None, []
        elif line.startswith("+") and current is not None:
            added.append(line[1:])
    flush()
    return [f for f in files if f.changed_text]


def _patch_text(tool_input) -> str | None:
    if isinstance(tool_input, str):
        return tool_input
    if isinstance(tool_input, dict):
        for k in ("command", "input", "patch"):
            v = tool_input.get(k)
            if isinstance(v, list):
                v = next((x for x in v if isinstance(x, str) and "*** Begin Patch" in x), None)
            if isinstance(v, str):
                return v
    return None


class CodexAdapter:
    name = "codex"

    def parse_edit(self, payload: dict) -> EditEvent | None:
        tool = payload.get("tool_name")
        if tool not in EDIT_TOOLS:
            return None
        cwd = Path(payload.get("cwd") or ".")
        sid = str(payload.get("session_id") or "default")
        ti = payload.get("tool_input")
        if tool == "apply_patch":
            text = _patch_text(ti)
            files = parse_apply_patch(text, cwd) if text else []
        else:
            ti = ti or {}
            path = ti.get("file_path") or ti.get("path")
            files = [EditedFile(Path(path), ti.get("new_string", ti.get("content")))] if path else []
        return EditEvent(self.name, sid, cwd, files) if files else None

    def parse_stop(self, payload: dict) -> StopEvent:
        return StopEvent(self.name, str(payload.get("session_id") or "default"), Path(payload.get("cwd") or "."), bool(payload.get("stop_hook_active")))

    def feedback_output(self, message: str) -> tuple[str, int]:
        return json.dumps({"decision": "block", "reason": message}, ensure_ascii=False), 0

    def session_output(self, message: str) -> tuple[str, int]:
        return json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": message}}, ensure_ascii=False), 0

    def stop_output(self, decision: StopDecision) -> tuple[str, int]:
        if decision.block:
            return json.dumps({"decision": "block", "reason": decision.message}, ensure_ascii=False), 0
        if decision.message:
            return json.dumps({"systemMessage": decision.message}, ensure_ascii=False), 0
        return "", 0

    def pass_output(self) -> tuple[str, int]:
        return "", 0
