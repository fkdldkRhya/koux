import os
import subprocess
import time

from koux.hooks.refs import find_references
from koux.hooks.state import Job, PendingIssue, SessionState, text_hash


def test_state_roundtrip(tmp_path):
    with SessionState.locked(tmp_path, "claude", "s1", "/repo") as st:
        st.passed.add(text_hash("저장"))
        st.stop_rounds = 1
        st.pending["k"] = PendingIssue(key="k", file="/repo/A.tsx", line=3, original="가", suggested="나", reason="r", refs=[], baseline_count=1)
        st.jobs["j"] = Job(id="j", started_at=1.0, items=[{"id": "1"}], status="running")
    with SessionState.locked(tmp_path, "claude", "s1", "/repo") as st:
        assert text_hash("저장") in st.passed and st.stop_rounds == 1
        assert st.pending["k"].suggested == "나" and st.jobs["j"].status == "running"


def test_state_path_sanitizes_session_id(tmp_path):
    p = SessionState.path(tmp_path, "claude", "../../etc/x")
    assert p.parent == tmp_path / "state" and ".." not in p.name


def test_old_states_cleaned(tmp_path):
    old = SessionState.path(tmp_path, "codex", "old")
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    t = time.time() - 8 * 86400
    os.utime(old, (t, t))
    with SessionState.locked(tmp_path, "claude", "new", "/repo"):
        pass
    assert not old.exists()


def test_issue_key_stable():
    assert PendingIssue.make_key("/a/B.tsx", "가") == PendingIssue.make_key("/a/B.tsx", "가")
    assert PendingIssue.make_key("/a/B.tsx", "가") != PendingIssue.make_key("/a/C.tsx", "가")


def test_refs_finds_tests(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path)
    (tmp_path / "A.tsx").write_text("<b>이 줄을 뺍니다</b>")
    (tmp_path / "A.test.tsx").write_text('getByText("이 줄을 뺍니다")')
    subprocess.run(["git", "add", "."], cwd=tmp_path)
    assert find_references(tmp_path, "이 줄을 뺍니다", exclude=tmp_path / "A.tsx") == ["A.test.tsx:1"]


def test_refs_untracked_and_non_git(tmp_path):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("이 줄을 뺍니다")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "B.spec.ts").write_text('\nexpect("이 줄을 뺍니다")')
    assert find_references(tmp_path, "이 줄을 뺍니다", exclude=None) == ["src/B.spec.ts:2"]
