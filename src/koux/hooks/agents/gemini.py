"""Gemini CLI (문서 기준, 미검증): AfterTool(write_file|replace) + AfterAgent."""

import json
from pathlib import Path

from koux.hooks.agents.base import EditedFile, EditEvent, StopDecision, StopEvent

EDIT_TOOLS = {"write_file", "replace"}


class GeminiAdapter:
    name = "gemini"

    def parse_edit(self, payload: dict) -> EditEvent | None:
        if payload.get("tool_name") not in EDIT_TOOLS:
            return None
        ti = payload.get("tool_input") or {}
        path = ti.get("file_path")
        if not path:
            return None
        return EditEvent(self.name, str(payload.get("session_id") or "default"), Path(payload.get("cwd") or "."),
                         [EditedFile(Path(path), ti.get("new_string", ti.get("content")))])

    def parse_stop(self, payload: dict) -> StopEvent:
        return StopEvent(self.name, str(payload.get("session_id") or "default"), Path(payload.get("cwd") or "."), bool(payload.get("stop_hook_active")))

    def feedback_output(self, message: str) -> tuple[str, int]:
        return json.dumps({"hookSpecificOutput": {"hookEventName": "AfterTool", "additionalContext": message}}, ensure_ascii=False), 0

    def stop_output(self, decision: StopDecision) -> tuple[str, int]:
        if decision.block:
            return json.dumps({"decision": "deny", "reason": decision.message}, ensure_ascii=False), 0
        if decision.message:
            return json.dumps({"systemMessage": decision.message}, ensure_ascii=False), 0
        return "{}", 0

    def pass_output(self) -> tuple[str, int]:
        return "{}", 0
