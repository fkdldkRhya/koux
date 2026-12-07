"""훅 세션 상태: 미해결 이슈, 통과/제안 캐시, 백그라운드 작업, 종료 라운드."""

import fcntl
import hashlib
import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

STATE_TTL = 7 * 86400


def text_hash(s: str) -> str:
    return hashlib.sha1(s.strip().encode()).hexdigest()[:16]


class PendingIssue(BaseModel):
    key: str
    file: str
    line: int
    original: str
    suggested: str
    reason: str
    refs: list[str] = []
    baseline_count: int = 1
    delivered: bool = False
    advice: str | None = None
    exact: bool = True  # False: 정확한 수정안 없음 — 에이전트가 팀 기준에 맞게 고친다
    soft: bool = False  # 점수로 짚은 것: 한 번 알려 주고, 에이전트가 그대로 두면 통과
    origin: str | None = None  # 에이전트가 고친 문구를 다시 짚었을 때, 처음 문구(뜻 비교 기준)

    @staticmethod
    def make_key(file: str, original: str) -> str:
        return hashlib.sha1(f"{file}\0{original}".encode()).hexdigest()[:16]


class Job(BaseModel):
    id: str
    started_at: float
    items: list[dict]
    status: Literal["running", "done", "failed"] = "running"
    error: str | None = None
    error_retried: bool = False
    verify_cutoff: bool = False  # 종료 게이트가 결과를 보여 줬다: 이후 검증은 상태를 바꾸지 않는다


class SessionState(BaseModel):
    agent: str
    session_id: str
    cwd: str
    pending: dict[str, PendingIssue] = {}
    passed: set[str] = set()
    suggested: set[str] = set()
    jobs: dict[str, Job] = {}
    stop_rounds: int = 0

    @staticmethod
    def path(home: Path, agent: str, session_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", session_id) or "default"
        return Path(home) / "state" / f"{agent}-{safe[:80]}.json"

    @classmethod
    @contextmanager
    def locked(cls, home: Path, agent: str, session_id: str, cwd: str) -> Iterator["SessionState"]:
        p = cls.path(home, agent, session_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        _cleanup(p.parent, keep=p)
        lock = p.with_suffix(".lock")
        with lock.open("a") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                if p.exists() and p.stat().st_size:
                    st = cls.model_validate_json(p.read_text(encoding="utf-8"))
                else:
                    st = cls(agent=agent, session_id=session_id, cwd=str(cwd))
                yield st
                tmp = p.with_suffix(".tmp")
                tmp.write_text(st.model_dump_json(), encoding="utf-8")
                tmp.replace(p)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)


def _cleanup(d: Path, keep: Path) -> None:
    cutoff = time.time() - STATE_TTL
    for f in d.glob("*"):
        if f.with_suffix("") == keep.with_suffix(""):
            continue
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
