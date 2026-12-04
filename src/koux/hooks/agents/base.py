"""에이전트별 훅 입출력 변환기의 공통 형태."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class EditedFile:
    path: Path
    changed_text: str | None = None


@dataclass
class EditEvent:
    agent: str
    session_id: str
    cwd: Path
    files: list[EditedFile] = field(default_factory=list)


@dataclass
class StopEvent:
    agent: str
    session_id: str
    cwd: Path
    already_continued: bool = False
    skip: bool = False  # 예: Cursor stop status != completed → 게이트 건너뜀


@dataclass
class StopDecision:
    block: bool
    message: str = ""


class AgentAdapter(Protocol):
    name: str

    def parse_edit(self, payload: dict) -> EditEvent | None: ...

    def parse_stop(self, payload: dict) -> StopEvent: ...

    def feedback_output(self, message: str) -> tuple[str, int]: ...

    def stop_output(self, decision: StopDecision) -> tuple[str, int]: ...

    def pass_output(self) -> tuple[str, int]: ...
