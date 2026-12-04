import subprocess

import koux.hooks.core as core
from koux.hooks.agents.base import StopEvent
from koux.hooks.gitscan import scan_git_changes


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def make_repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "t@t")
    git(r, "config", "user.name", "t")
    (r / "A.tsx").write_text("line1\n<p>hello</p>\nline3\n")
    git(r, "add", ".")
    git(r, "commit", "-qm", "init")
    return r


def test_scan_modified_hunks_and_untracked(tmp_path):
    r = make_repo(tmp_path)
    (r / "A.tsx").write_text("line1\n<p>안녕하세요</p>\nline3\n")
    (r / "B.tsx").write_text("<button>저장</button>\n")
    got = {f.path.name: f.changed_text for f in scan_git_changes(r)}
    assert got["A.tsx"] == "<p>안녕하세요</p>"
    assert got["B.tsx"] is None


def test_scan_non_git_is_empty(tmp_path):
    assert scan_git_changes(tmp_path) == []


def test_stop_catches_shell_edits(tmp_path, settings, fake_worker_factory):
    r = make_repo(tmp_path)
    fw = fake_worker_factory({"이 줄을 뺍니다": ("줄 삭제", "버튼은 명사형")})
    (r / "A.tsx").write_text("line1\n<Button>이 줄을 뺍니다</Button>\nline3\n")  # 훅 없이 셸로 수정된 상황
    d = core.handle_stop(StopEvent("codex", "s9", r, False), settings)
    assert d.block and "줄 삭제" in d.message and len(fw.calls) == 1


def test_untrusted_git_config_not_executed(tmp_path):
    r = make_repo(tmp_path)
    marker = tmp_path / "pwned"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\ntouch {marker}\n")
    script.chmod(0o755)
    git(r, "config", "core.fsmonitor", str(script))
    git(r, "config", "diff.external", str(script))
    (r / "A.tsx").write_text("line1\n<p>안녕</p>\nline3\n")
    scan_git_changes(r)
    from koux.hooks.refs import find_references

    find_references(r, "안녕", exclude=None)
    assert not marker.exists()
