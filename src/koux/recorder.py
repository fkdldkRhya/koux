"""레벨별 터미널 로그(stderr)와 요청 단위 JSONL 기록."""

import json
import threading
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from koux.trace import Trace
from koux.types import ItemOutcome
from koux.ui.reqlog import format_summary

LEVELS = {"quiet": 0, "info": 1, "debug": 2, "trace": 3}


class Recorder:
    def __init__(self, level: str, console: Console, jsonl_path: Path | None) -> None:
        self.level = LEVELS[level]
        self.console = console
        self.jsonl_path = Path(jsonl_path).expanduser() if jsonl_path else None
        self._lock = threading.Lock()

    def emit(self, trace: Trace, outcomes: list[ItemOutcome]) -> None:
        if self.level >= 1:
            self.console.print(format_summary(trace, outcomes), soft_wrap=True)
        if self.level >= 2:
            for o in outcomes:
                if o.changed:
                    self.console.print(f"    [dim]#{escape(o.id)}[/] {escape(o.original)} [dim]→[/] [green]{escape(o.polished)}[/]  [dim]{escape(o.reason)}[/]", soft_wrap=True)
                elif o.fallback_reason:
                    self.console.print(f"    [dim]#{escape(o.id)}[/] {escape(o.original)} [yellow]원문 유지: {escape(o.fallback_reason)}[/]", soft_wrap=True)
            for s in trace.steps:
                if s.name in ("validate", "repair", "fallback") and (s.data.get("failed") or s.name != "validate"):
                    info = {k: v for k, v in s.data.items() if k not in ("messages", "raw")}
                    self.console.print(f"    [yellow]{s.name}[/] [dim]{escape(json.dumps(info, ensure_ascii=False))}[/]", soft_wrap=True)
        if self.level >= 3:
            for s in trace.steps:
                self.console.print(f"    [magenta]{s.name}[/] [dim]{s.ms:.0f}ms[/]", soft_wrap=True)
                if "messages" in s.data:
                    for m in s.data["messages"]:
                        self.console.print(f"[dim]── {m['role']} ──[/]\n{escape(m['content'])}", soft_wrap=True)
                if "raw" in s.data:
                    self.console.print(f"[dim]── raw ──[/]\n{escape(str(s.data['raw']))}", soft_wrap=True)
        if self.jsonl_path:
            self._write_jsonl(trace, outcomes)

    def _write_jsonl(self, trace: Trace, outcomes: list[ItemOutcome]) -> None:
        rec = {
            "ts": trace.ts, "request_id": trace.request_id, "client": trace.client, "tool": trace.tool,
            "total_ms": round(trace.total_ms, 1),
            "steps": [{"name": s.name, "ms": round(s.ms, 1), "data": s.data} for s in trace.steps],
            "outcomes": [o.model_dump() for o in outcomes],
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def warn(self, msg: str) -> None:
        self.console.print(f"[yellow]⚠ {escape(msg)}[/]")

    def error(self, msg: str) -> None:
        self.console.print(f"[red]✗ {escape(msg)}[/]")
