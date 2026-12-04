"""종료 게이트를 통과한 뒤, 도는 검수 작업이 없을 때만 프로필을 백그라운드로 갱신한다."""

import subprocess
import time
from datetime import date
from pathlib import Path

import pytest

import koux.hooks.core as core
from koux.hooks.agents.base import StopEvent
from koux.hooks.state import Job, SessionState
from koux.profile import needs_refresh
from koux.projectcfg import ProjectConfig, write_auto_block


def cfg_with(generated="2026-12-01", strings=100):
    return ProjectConfig(root=Path("."), auto={"generated": generated, "strings": strings})


def test_needs_refresh_boundaries():
    today = date(2026, 12, 8)
    assert not needs_refresh(cfg_with("2026-12-02"), 100, today)  # 6일
    assert needs_refresh(cfg_with("2026-12-01"), 100, today)  # 7일
    assert not needs_refresh(cfg_with("2026-12-05"), 119, today)  # 19%
    assert needs_refresh(cfg_with("2026-12-05"), 120, today) and needs_refresh(cfg_with("2026-12-05"), 80, today)
    assert needs_refresh(ProjectConfig(root=Path("."), auto={"generated": "x", "strings": 3}), 3, today)  # 날짜를 못 읽으면 갱신


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=r, check=True, capture_output=True)
    write_auto_block(r / ".koux.yaml", {"generated": "2026-12-01", "strings": 40})
    subprocess.run(["git", "add", "."], cwd=r, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "i"], cwd=r, check=True, capture_output=True)
    return r


def stop(repo, settings, monkeypatch, jobs=()):
    spawned = []
    monkeypatch.setattr(core, "spawn_profile", lambda root: spawned.append(root))
    with SessionState.locked(settings.home, "claude", "s1", str(repo)) as st:
        for j in jobs:
            st.jobs[j.id] = j
    d = core.handle_stop(StopEvent("claude", "s1", repo, False), settings)
    return d, spawned


def test_refresh_spawned_once_per_day_after_gate(repo, settings, monkeypatch):
    d, spawned = stop(repo, settings, monkeypatch)
    assert not d.block and spawned == [repo.resolve()]
    _, spawned = stop(repo, settings, monkeypatch)
    assert spawned == []


def test_no_refresh_while_audit_running(repo, settings, monkeypatch):
    settings.stop_wait = 0
    running = Job(id="j1", started_at=time.time(), items=[])
    _, spawned = stop(repo, settings, monkeypatch, [running])
    assert spawned == []


def test_no_refresh_without_auto_block(repo, settings, monkeypatch):
    (repo / ".koux.yaml").write_text("tone: b2b\n", encoding="utf-8")  # 사람이 init을 돌린 적 없음 → 파일을 만들거나 바꾸지 않는다
    _, spawned = stop(repo, settings, monkeypatch)
    assert spawned == []


def test_spawned_processes_ignore_repo_cwd_on_sys_path(monkeypatch):
    """python -m은 cwd(사용자 저장소)를 sys.path에 넣는다: 저장소의 httpx.py 등이 훅 프로세스 코드를 가로채지 못하게 -P."""
    seen = []
    monkeypatch.setattr(core.subprocess, "Popen", lambda args, **kw: seen.append(args))
    core.spawn_worker(Path("/tmp/j.json"))
    core.spawn_profile(Path("/tmp/repo"))
    assert all(a[1] == "-P" for a in seen) and len(seen) == 2
