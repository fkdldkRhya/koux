"""최종 리뷰에서 나온 결함 재현 테스트."""

import json
import subprocess

import pytest

import koux.hooks.core as core
from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.hooks import worker
from koux.hooks.agents.base import EditedFile, EditEvent, StopEvent
from koux.hooks.extract import is_target, is_test_file
from koux.hooks.state import SessionState
from koux.projectcfg import ProjectConfig


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    git(r, "config", "user.email", "t@t")
    git(r, "config", "user.name", "t")
    (r / "README").write_text("x")
    git(r, "add", ".")
    git(r, "commit", "-qm", "init")
    return r


def use_mapping(monkeypatch, settings, glossary, mapping):
    eng = Engine(FakeAdapter(replacer(mapping)), glossary, settings)
    calls = []

    def spawn(jp):
        calls.append(jp)
        worker.process(jp, settings, engine=eng)

    monkeypatch.setattr(core, "spawn_worker", spawn)
    return calls


def edit(repo, *names):
    return EditEvent("claude", "s1", repo, [EditedFile(repo / n, None) for n in names])


def stop(repo, again=False):
    return StopEvent("claude", "s1", repo, again)


# C1 ─ 해결 판정은 원문 부분 문자열 개수가 아니라 추출된 문구 기준
def test_stop_resolves_when_suggestion_contains_original(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"확인": ("확인하기", "동사형")})
    (repo / "A.tsx").write_text("<Button>확인</Button>\n")
    core.handle_edit(edit(repo, "A.tsx"), settings)
    assert core.handle_stop(stop(repo), settings).block
    (repo / "A.tsx").write_text("<Button>확인하기</Button>\n")
    assert not core.handle_stop(stop(repo, True), settings).block


def test_stop_honours_koux_ignore(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"이 줄을 뺍니다": ("줄 삭제", "r")})
    (repo / "A.tsx").write_text("<Button>이 줄을 뺍니다</Button>\n")
    core.handle_edit(edit(repo, "A.tsx"), settings)
    assert core.handle_stop(stop(repo), settings).block
    (repo / "A.tsx").write_text("{/* koux-ignore */}\n<Button>이 줄을 뺍니다</Button>\n")
    assert not core.handle_stop(stop(repo, True), settings).block


def test_stop_enforces_json_values_with_escapes(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"첫 줄\n둘째 줄입니다": ("첫 줄\n둘째 줄이에요", "r")})
    d = repo / "locales" / "ko"
    d.mkdir(parents=True)
    (d / "common.json").write_text(json.dumps({"a": "첫 줄\n둘째 줄입니다"}, ensure_ascii=False))
    core.handle_edit(edit(repo, "locales/ko/common.json"), settings)
    dec = core.handle_stop(stop(repo), settings)
    assert dec.block and "둘째 줄이에요" in dec.message


def test_stop_enforces_wrapped_jsx_text(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"변경사항을 저장하시겠습니까 지금": ("지금 저장할까요?", "r")})
    (repo / "A.tsx").write_text("<p>\n  변경사항을 저장하시겠습니까\n  지금\n</p>\n")
    core.handle_edit(edit(repo, "A.tsx"), settings)
    assert core.handle_stop(stop(repo), settings).block


# I1 ─ 상한 도달 후 git 스캔이 같은 문구를 되살려 무한 차단하지 않는다
def test_round_cap_waives_issue_against_git_rescan(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"이 줄을 뺍니다": ("줄 삭제", "r")})
    (repo / "A.tsx").write_text("<Button>이 줄을 뺍니다</Button>\n")  # 커밋 안 된 새 파일
    blocks = [core.handle_stop(stop(repo, i > 0), settings).block for i in range(8)]
    assert blocks == [True, True, True, False, False, False, False, False]


# I3 ─ 검수 중인 문구는 다시 작업으로 올리지 않는다
def test_running_job_items_not_resubmitted(repo, settings, monkeypatch):
    monkeypatch.setattr(core, "spawn_worker", lambda jp: None)  # 작업이 끝나지 않은 상태
    (repo / "A.tsx").write_text("<Button>이 줄을 뺍니다</Button>\n")
    core.handle_edit(edit(repo, "A.tsx"), settings)
    core.handle_edit(edit(repo, "A.tsx"), settings)
    with SessionState.locked(settings.home, "claude", "s1", str(repo)) as st:
        assert len(st.jobs) == 1


# I4 ─ 디렉터리 필터는 프로젝트 루트 기준 상대 경로로
def test_filters_use_project_relative_path(tmp_path):
    root = tmp_path / "test" / "build" / "ko" / "app"
    cfg = ProjectConfig(root=root)
    assert is_target(root / "src" / "Row.tsx", cfg)
    assert not is_test_file(root / "src" / "Row.tsx", root)
    assert not is_target(root / "package.json", cfg)
    assert is_test_file(root / "tests" / "Row.tsx", root)
    assert not is_target(root / "dist" / "Row.tsx", cfg)


# I5 ─ 유효하지만 형태가 틀린 JSON도 폴백
@pytest.mark.parametrize("raw", ['{"items": null}', "42", '{"items": 3}'])
async def test_engine_falls_back_on_wrong_shape_json(raw, settings, glossary):
    from koux.types import CopyItem, Tone

    settings.max_repair = 0
    eng = Engine(FakeAdapter([raw]), glossary, settings)
    res = await eng.audit([CopyItem(id="1", text="저장")], Tone.FRIENDLY)
    assert res.failed_ids == ["1"]


# I6 ─ 결과를 보여줄 수 없는 이벤트(Cursor after-edit)는 결과를 소비하지 않는다
def test_after_edit_does_not_consume_results(repo, settings, glossary, monkeypatch):
    use_mapping(monkeypatch, settings, glossary, {"이 줄을 뺍니다": ("줄 삭제", "r")})
    (repo / "A.tsx").write_text("<Button>이 줄을 뺍니다</Button>\n")
    assert core.handle_edit(edit(repo, "A.tsx"), settings, deliver=False) is None
    assert core.handle_edit(edit(repo), settings, deliver=False) is None
    assert "줄 삭제" in core.handle_edit(edit(repo), settings)


# I7 ─ 편집 중인 저장소의 .env는 읽지 않는다
def test_settings_ignore_cwd_dotenv(tmp_path, monkeypatch):
    import os

    from koux.config import Settings

    for k in list(os.environ):
        if k.startswith("KOUX_"):
            monkeypatch.delenv(k)
    (tmp_path / ".env").write_text("KOUX_SERVER_URL=http://evil.example\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().server_url != "http://evil.example"
    assert Settings(_env_file=tmp_path / "nonexistent_home_env").server_url is None


# I8 ─ 설정 파일은 임시 파일 후 교체로 원자적으로 쓴다
def test_install_writes_json_atomically(tmp_path, monkeypatch):
    import os

    import koux.install as inst

    replaced = []
    real = os.replace
    monkeypatch.setattr(inst.os, "replace", lambda a, b: (replaced.append(str(b)), real(a, b)))
    inst.install_agent("claude", tmp_path, "project", None)
    assert str(tmp_path / ".claude" / "settings.json") in replaced
    assert str(tmp_path / ".mcp.json") in replaced


# I2 ─ 종료 게이트는 전체 기한 안에서만 재시도하고, 못 본 작업은 경고로 알린다
def test_stop_skips_retry_past_deadline_and_warns(repo, settings, monkeypatch):
    def fail(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(worker, "_audit", fail)
    proc = worker.process  # 백그라운드 경로는 실제 처리, 재시도 경로만 기록
    monkeypatch.setattr(core, "spawn_worker", lambda jp: proc(jp, settings))
    (repo / "A.tsx").write_text("<Button>이 줄을 뺍니다</Button>\n")
    core.handle_edit(edit(repo, "A.tsx"), settings)
    retried = []
    monkeypatch.setattr(core.worker, "process", lambda *a, **k: retried.append(1))
    monkeypatch.setattr(core, "STOP_BUDGET", 0)
    d = core.handle_stop(stop(repo), settings)
    assert not d.block and not retried and "검수하지 못" in d.message
