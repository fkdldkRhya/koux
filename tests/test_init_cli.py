"""koux init/profile: .koux.yaml의 auto: 블록만 다시 쓰고, 사람이 쓴 위쪽은 건드리지 않는다."""

from typer.testing import CliRunner

from koux import cli
from koux.projectcfg import AUTO_MARKER, load_project_config, write_auto_block

UPPER = "# 우리 서비스 설정\ntone: b2b  # 직접 정함\nterms: [레이저 커팅]\n"
PROF = {"generated": "2026-12-05", "strings": 40, "quality": 0.9,
        "tone": {"value": "friendly", "consistency": 0.9, "follow": 0.81},
        "endings": {"question": {"value": "soft", "share": 0.89, "n": 27}}, "replacements": {"넣으세요": "입력하세요"}, "term_candidates": [{"term": "크레딧", "count": 9, "files": 4}]}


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
    assert r.exit_code == 0 and "크레딧" in r.output and "~할까요?" in r.output and "넣으세요 → 입력하세요" in r.output and not (tmp_path / ".koux.yaml").exists()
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


def test_profile_files_prunes_ignored_dirs_outside_git(tmp_path):
    from koux.profile import _files

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "App.tsx").write_text("<p>저장했어요</p>\n", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.tsx").write_text("<p>무시</p>\n", encoding="utf-8")
    (tmp_path / ".venv" / "lib").mkdir(parents=True)
    (tmp_path / ".venv" / "lib" / "a.tsx").write_text("<p>무시</p>\n", encoding="utf-8")

    found = {p.relative_to(tmp_path).as_posix() for p in _files(tmp_path)}
    assert "src/App.tsx" in found
    assert "node_modules/pkg/index.tsx" not in found
    assert ".venv/lib/a.tsx" not in found


def test_init_routes_to_remote_server(tmp_path, monkeypatch, respx_mock):
    import json
    import httpx

    lines = "\n".join(f"<p>변경 사항을 저장할까요 {i}</p>" for i in range(16))
    (tmp_path / "App.tsx").write_text(lines + "\n", encoding="utf-8")
    monkeypatch.setenv("KOUX_SERVER_URL", "http://team.local:8000")
    monkeypatch.setenv("KOUX_CLIENT_KEY", "test-key")

    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        assert request.headers.get("authorization") == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "issues": [],
                "advisories": [],
                "checked_count": len(seen_payloads[-1]["items"]),
                "issue_count": 0,
                "failed_ids": [],
                "request_id": "req-test-1",
            },
        )

    respx_mock.post("http://team.local:8000/v1/audit").mock(side_effect=handler)

    r = CliRunner().invoke(cli.app, ["init", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert len(seen_payloads) == 1
    assert seen_payloads[0]["include_reason"] is False
    cfg = load_project_config(tmp_path)
    assert cfg.auto["strings"] == 16
    assert cfg.auto["quality"] == 1.0

