"""Antigravity (App·CLI `agy`, 문서 기준, 미검증): PostToolUse(write_file|edit_file) + Stop.

PostToolUse 출력은 {}만 문서화돼 있어 편집 직후 피드백은 없고, 검수 시작만 한다.
Stop: decision "continue" + reason이 시스템 메시지로 주입된다. continuationActive로 루프 방지.
"""

import json
from pathlib import Path

from koux.hooks.agents.base import EditedFile, EditEvent, StopDecision, StopEvent

EDIT_TOOLS = {"write_file", "edit_file"}


def _sid(p: dict) -> str:
    return str(p.get("conversationId") or p.get("sessionId") or "default")


def _cwd(p: dict) -> Path:
    ws = p.get("workspacePaths") or []
    return Path(ws[0] if ws else p.get("cwd") or ".")


class AntigravityAdapter:
    name = "antigravity"

    def parse_edit(self, payload: dict) -> EditEvent | None:
        call = payload.get("toolCall") or {}
        if call.get("name") not in EDIT_TOOLS:
            return None
        args = call.get("args") or call.get("arguments") or call.get("input") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {}
        path = args.get("file_path") or args.get("path") or args.get("TargetFile") or args.get("absolute_path")
        if not path:
            return None
        changed = args.get("new_string", args.get("content", args.get("CodeContent")))
        return EditEvent(self.name, _sid(payload), _cwd(payload), [EditedFile(Path(path), changed)])

    def parse_stop(self, payload: dict) -> StopEvent:
        return StopEvent(self.name, _sid(payload), _cwd(payload), bool(payload.get("continuationActive")))

    def feedback_output(self, message: str) -> tuple[str, int]:
        return "{}", 0  # PostToolUse 피드백 채널 미문서화 → 종료 게이트에서 전달

    def stop_output(self, decision: StopDecision) -> tuple[str, int]:
        if decision.block:
            return json.dumps({"decision": "continue", "reason": decision.message}, ensure_ascii=False), 0
        return "{}", 0

    def pass_output(self) -> tuple[str, int]:
        return "{}", 0
