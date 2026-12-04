"""Cursor (현 Grok Build Agents Window 문서 기준, 미검증).

afterFileEdit: 출력 채널이 없어 검수 시작만 / postToolUse(Write): 끝난 결과를 additional_context로 전달
stop: followup_message가 다음 사용자 메시지로 자동 제출된다 (loop_count/loop_limit).
"""

import json
from pathlib import Path

from koux.hooks.agents.base import EditedFile, EditEvent, StopDecision, StopEvent


def _sid(p: dict) -> str:
    return str(p.get("conversation_id") or p.get("generation_id") or p.get("session_id") or "default")


def _cwd(p: dict) -> Path:
    roots = p.get("workspace_roots") or []
    return Path(roots[0] if roots else p.get("cwd") or ".")


class CursorAdapter:
    name = "cursor"

    def parse_edit(self, payload: dict) -> EditEvent | None:
        path = payload.get("file_path")
        if not path:
            ti = payload.get("tool_input") or {}
            path = ti.get("file_path") or ti.get("path") if isinstance(ti, dict) else None
        if not path:
            return None
        edits = payload.get("edits") or []
        changed = "\n".join(e.get("new_string", "") for e in edits) if edits else None
        return EditEvent(self.name, _sid(payload), _cwd(payload), [EditedFile(Path(path), changed)])

    def parse_stop(self, payload: dict) -> StopEvent:
        status = payload.get("status", "completed")
        return StopEvent(self.name, _sid(payload), _cwd(payload), int(payload.get("loop_count") or 0) > 0, skip=status != "completed")

    def deliver(self, payload: dict, settings) -> tuple[str, int]:
        from koux.hooks.core import deliver_ready
        from koux.hooks.state import SessionState

        sid = _sid(payload)
        if not SessionState.path(settings.home, self.name, sid).exists():
            return "{}", 0
        with SessionState.locked(settings.home, self.name, sid, str(_cwd(payload))) as st:
            msg = deliver_ready(st)
        return self.feedback_output(msg) if msg else ("{}", 0)

    def feedback_output(self, message: str) -> tuple[str, int]:
        return json.dumps({"additional_context": message}, ensure_ascii=False), 0

    def stop_output(self, decision: StopDecision) -> tuple[str, int]:
        if decision.block:
            return json.dumps({"followup_message": decision.message}, ensure_ascii=False), 0
        return "{}", 0

    def pass_output(self) -> tuple[str, int]:
        return "{}", 0
