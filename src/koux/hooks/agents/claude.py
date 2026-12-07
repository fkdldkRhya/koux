"""Claude Code: PostToolUse(Edit|Write|MultiEdit) + Stop."""

import json
from pathlib import Path

from koux.hooks.agents.base import EditedFile, EditEvent, StopDecision, StopEvent

MAX_CONTEXT = 10000
EDIT_TOOLS = {"Edit", "Write", "MultiEdit"}


def truncate(msg: str, limit: int) -> str:
    return msg if len(msg) <= limit else msg[: limit - 40] + "\n… (이하 생략, 종료 시 다시 안내합니다)"


class ClaudeAdapter:
    name = "claude"

    def parse_edit(self, payload: dict) -> EditEvent | None:
        if payload.get("tool_name") not in EDIT_TOOLS:
            return None
        ti = payload.get("tool_input") or {}
        path = ti.get("file_path")
        if not path:
            return None
        if "edits" in ti:
            changed = "\n".join(e.get("new_string", "") for e in ti["edits"])
        else:
            changed = ti.get("new_string", ti.get("content"))
        return EditEvent(self.name, str(payload.get("session_id") or "default"), Path(payload.get("cwd") or "."), [EditedFile(Path(path), changed)])

    def parse_stop(self, payload: dict) -> StopEvent:
        return StopEvent(self.name, str(payload.get("session_id") or "default"), Path(payload.get("cwd") or "."), bool(payload.get("stop_hook_active")))

    def feedback_output(self, message: str) -> tuple[str, int]:
        out = {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": truncate(message, MAX_CONTEXT)}}
        return json.dumps(out, ensure_ascii=False), 0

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
