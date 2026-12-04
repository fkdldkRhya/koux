"""배치 단위 저장: 시간 초과나 오류가 나도 끝난 배치의 결과는 남고, 재시도는 남은 문구만 보낸다."""

import asyncio
import subprocess

import pytest

import koux.hooks.core as core
from fakes import FakeAdapter, replacer, request_items
from koux.adapters.base import AdapterError
from koux.engine import Engine
from koux.hooks import worker
from koux.hooks.agents.base import EditedFile, EditEvent, StopEvent
from koux.hooks.state import SessionState, text_hash

TEXTS = ["문구 가입니다", "문구 나입니다", "문구 다입니다", "문구 라입니다"]


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=r, check=True, capture_output=True)
    (r / "A.tsx").write_text("".join(f"<p>{t}</p>\n" for t in TEXTS))
    subprocess.run(["git", "add", "."], cwd=r, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "i"], cwd=r, check=True, capture_output=True)
    (r / "A.tsx").write_text("".join(f"<p>{t}</p>\n" for t in TEXTS) + "\n")
    return r


def make_job(repo, settings, monkeypatch):
    monkeypatch.setattr(core, "spawn_worker", lambda jp: None)
    core.handle_edit(EditEvent("claude", "s1", repo, [EditedFile(repo / "A.tsx", None)]), settings)
    with SessionState.locked(settings.home, "claude", "s1", str(repo)) as st:
        (jid,) = st.jobs
    return jid, worker.job_path(settings.home, jid)


def state(settings, repo):
    with SessionState.locked(settings.home, "claude", "s1", str(repo)) as st:
        return st.model_copy(deep=True)


def failing_on(text, base):
    def fn(messages):
        if any(i["text"] == text for i in request_items(messages)):
            raise AdapterError("timeout")
        return base(messages)

    return fn


def test_worker_keeps_finished_batches_when_one_fails(repo, settings, glossary, monkeypatch):
    settings.batch_size = 2
    jid, jp = make_job(repo, settings, monkeypatch)
    eng = Engine(FakeAdapter(failing_on("문구 다입니다", replacer({"문구 가입니다": ("가", "r")}))), glossary, settings)
    assert not worker.process(jp, settings, engine=eng)
    st = state(settings, repo)
    assert [p.original for p in st.pending.values()] == ["문구 가입니다"]
    assert text_hash("문구 나입니다") in st.passed
    assert st.jobs[jid].status == "failed" and "2건" in st.jobs[jid].error


def test_retry_sends_only_unfinished_items(repo, settings, glossary, monkeypatch):
    settings.batch_size = 2
    _, jp = make_job(repo, settings, monkeypatch)
    worker.process(jp, settings, engine=Engine(FakeAdapter(failing_on("문구 다입니다", replacer({}))), glossary, settings))
    adapter = FakeAdapter(replacer({}))
    assert worker.process(jp, settings, engine=Engine(adapter, glossary, settings))
    assert [i["text"] for m in adapter.calls for i in request_items(m)] == ["문구 다입니다", "문구 라입니다"]
    assert state(settings, repo).jobs[jp.stem].status == "done"


def test_worker_stops_at_deadline_and_keeps_earlier_batches(repo, settings, glossary, monkeypatch):
    settings.batch_size = 1
    monkeypatch.setattr(worker, "MIN_CHUNK", 0.05)
    jid, jp = make_job(repo, settings, monkeypatch)

    class Slow(FakeAdapter):
        async def generate(self, messages, **kw):
            await asyncio.sleep(0.3)
            return await super().generate(messages, **kw)

    assert not worker.process(jp, settings, engine=Engine(Slow(replacer({})), glossary, settings), timeout=0.5)
    st = state(settings, repo)
    assert text_hash("문구 가입니다") in st.passed
    assert st.jobs[jid].status == "failed" and "3건" in st.jobs[jid].error


def test_stop_warns_about_items_still_running(repo, settings, monkeypatch):
    make_job(repo, settings, monkeypatch)  # 작업이 끝나지 않은 채로 종료
    monkeypatch.setattr(core, "STOP_BUDGET", 0.3)
    d = core.handle_stop(StopEvent("claude", "s1", repo, False), settings)
    assert not d.block and "4건" in d.message and "검수하지 못" in d.message


def test_same_file_via_symlink_is_not_audited_twice(repo, settings, monkeypatch, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(repo)  # macOS의 /var → /private/var 처럼 같은 파일이 두 경로로 들어온다
    monkeypatch.setattr(core, "spawn_worker", lambda jp: None)
    core.handle_edit(EditEvent("claude", "s1", link, [EditedFile(link / "A.tsx", None)]), settings)
    core.handle_edit(EditEvent("claude", "s1", link, [EditedFile(repo / "A.tsx", None)]), settings)
    assert len(state(settings, link).jobs) == 1


def test_worker_verifies_after_all_batches_and_reverts_pending(repo, settings, glossary, monkeypatch):
    import json as _j

    settings.batch_size, settings.verify, settings.verify_min_similarity = 2, True, 0.0
    jid, jp = make_job(repo, settings, monkeypatch)
    base = replacer({"문구 가입니다": ("문구 가예요", "r"), "문구 라입니다": ("문구 라예요", "r")})
    kinds = []

    def fn(messages):
        if "<review>" in messages[-1]["content"]:
            kinds.append("verify")
            return _j.dumps({"rules": {"1": 0, "4": 1}})
        kinds.append("audit")
        return base(messages)

    assert worker.process(jp, settings, engine=Engine(FakeAdapter(fn), glossary, settings))
    assert kinds == ["audit", "audit", "verify"]  # 검증은 모든 문구를 검수한 뒤에 한 번
    st = state(settings, repo)
    assert [p.original for p in st.pending.values()] == ["문구 라입니다"]
    assert text_hash("문구 가입니다") in st.passed and text_hash("문구 가예요") not in st.suggested


def test_verify_phase_stops_once_stop_gate_has_shown_edits(repo, settings, glossary, monkeypatch):
    """종료 게이트가 이미 보여 준 수정안은 뒤늦은 검증이 바꾸지 않는다."""
    import json as _j

    settings.batch_size, settings.verify, settings.verify_min_similarity = 2, True, 0.0
    jid, jp = make_job(repo, settings, monkeypatch)
    base = replacer({"문구 가입니다": ("문구 가예요", "r")})

    def fn(messages):
        if "<review>" in messages[-1]["content"]:
            with SessionState.locked(settings.home, "claude", "s1", str(repo)) as st:
                st.jobs[jid].verify_cutoff = True  # 검증 호출 도중 게이트가 기한에 닿음
            return _j.dumps({"rules": {"1": 0}})
        return base(messages)

    assert worker.process(jp, settings, engine=Engine(FakeAdapter(fn), glossary, settings))
    st = state(settings, repo)
    assert [p.original for p in st.pending.values()] == ["문구 가입니다"]
    assert text_hash("문구 가예요") in st.suggested


def test_stop_gate_cuts_off_verification_of_running_jobs(repo, settings, monkeypatch):
    settings.stop_wait = 0
    jid, _ = make_job(repo, settings, monkeypatch)
    monkeypatch.setattr(core, "MIN_RETRY", 10**6)
    core.handle_stop(StopEvent("claude", "s1", repo, False), settings)
    assert state(settings, repo).jobs[jid].verify_cutoff
