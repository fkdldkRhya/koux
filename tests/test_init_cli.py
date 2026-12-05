"""koux init/profile: .koux.yaml의 auto: 블록만 다시 쓰고, 사람이 쓴 위쪽은 건드리지 않는다."""

from typer.testing import CliRunner

from koux import cli
from koux.projectcfg import AUTO_MARKER, load_project_config, write_auto_block

UPPER = "# 우리 서비스 설정\ntone: b2b  # 직접 정함\nterms: [레이저 커팅]\n"
PROF = {"generated": "2026-12-05", "strings": 40, "quality": 0.9,
        "tone": {"value": "friendly", "consistency": 0.9, "follow": 0.81},
        "endings": {"question": {"value": "soft", "share": 0.89, "n": 27}}, "term_candidates": [{"term": "크레딧", "count": 9, "files": 4}]}


def test_write_auto_block_preserves_upper(tmp_path):
    p = tmp_path / ".koux.yaml"
    p.write_text(UPPER, encoding="utf-8")
    write_auto_block(p, {**PROF, "strings": 1})
    write_auto_block(p, PROF)
    s = p.read_text(encoding="utf-8")
    assert s.startswith(UPPER) and s.count(AUTO_MARKER) == 1
    cfg = load_project_config(tmp_path)
    assert cfg.tone.value == "b2b" and cfg.terms == ["레이저 커팅"] and cfg.auto["strings"] == 40


def test_write_auto_block_new_file_and_no_marker(tmp_path):
    p = tmp_path / ".koux.yaml"
    write_auto_block(p, PROF)
    assert p.read_text(encoding="utf-8").startswith(AUTO_MARKER)
    assert load_project_config(tmp_path).auto["quality"] == 0.9
    q = tmp_path / "b" / ".koux.yaml"
    q.parent.mkdir()
    q.write_text("tone: b2b", encoding="utf-8")  # 끝 줄바꿈 없음
    write_auto_block(q, PROF)
    assert q.read_text(encoding="utf-8").startswith("tone: b2b\n") and load_project_config(q.parent).auto


def fake_profile(monkeypatch, prof=PROF):
    async def fake(root, cfg, engine, settings):
        return prof

    monkeypatch.setattr(cli, "build_profile", fake)


def test_init_writes_and_profile_does_not(tmp_path, monkeypatch, settings):
    fake_profile(monkeypatch)
    r = CliRunner().invoke(cli.app, ["profile", str(tmp_path)])
    assert r.exit_code == 0 and "크레딧" in r.output and "~할까요?" in r.output and not (tmp_path / ".koux.yaml").exists()
    r = CliRunner().invoke(cli.app, ["init", str(tmp_path)])
    assert r.exit_code == 0 and load_project_config(tmp_path).auto["tone"]["follow"] == 0.81


def test_init_with_few_strings_outside_git(tmp_path, settings):
    (tmp_path / "A.tsx").write_text("<p>저장했어요</p>\n", encoding="utf-8")
    r = CliRunner().invoke(cli.app, ["init", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert load_project_config(tmp_path).auto["insufficient"] is True


def test_init_fails_cleanly_when_model_unreachable(tmp_path, monkeypatch, settings):
    async def boom(root, cfg, engine, settings):
        raise cli.ProfileError("모델에 연결하지 못했어요")

    monkeypatch.setattr(cli, "build_profile", boom)
    r = CliRunner().invoke(cli.app, ["init", str(tmp_path)])
    assert r.exit_code == 1 and "모델에 연결하지 못했어요" in r.output and not (tmp_path / ".koux.yaml").exists()


def test_install_profiles_unless_opted_out(tmp_path, monkeypatch, settings):
    import koux.install as inst

    monkeypatch.setattr(inst, "install_agent", lambda name, project, scope, server: [".claude/settings.json"])
    calls = []

    async def fake(root, cfg, engine, settings):
        calls.append(root)
        return PROF

    monkeypatch.setattr(cli, "build_profile", fake)
    r = CliRunner().invoke(cli.app, ["install", "claude", "--project", str(tmp_path), "--no-profile"])
    assert r.exit_code == 0 and calls == []
    r = CliRunner().invoke(cli.app, ["install", "claude", "--project", str(tmp_path)])
    assert r.exit_code == 0 and len(calls) == 1 and load_project_config(tmp_path).auto["quality"] == 0.9

    async def boom(root, cfg, engine, settings):
        raise cli.ProfileError("모델에 연결하지 못했어요")

    monkeypatch.setattr(cli, "build_profile", boom)
    r = CliRunner().invoke(cli.app, ["install", "claude", "--project", str(tmp_path)])
    assert r.exit_code == 0 and "koux init" in r.output  # 모델이 없어도 설치는 성공
