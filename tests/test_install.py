import json
import shutil

import tomlkit

from koux.install import detect_agents, install_agent


def test_install_claude_merges(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude/settings.json").write_text(
        '{"hooks": {"PostToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "x"}]}]}, "model": "opus"}'
    )
    changed = install_agent("claude", tmp_path, "project", None)
    s = json.loads((tmp_path / ".claude/settings.json").read_text())
    assert s["model"] == "opus"
    cmds = [h["command"] for g in s["hooks"]["PostToolUse"] for h in g["hooks"]]
    assert "x" in cmds and "koux hook claude post-edit" in cmds
    assert [h["command"] for g in s["hooks"]["Stop"] for h in g["hooks"]] == ["koux hook claude stop"]
    assert (tmp_path / ".claude/settings.json.koux.bak").exists()
    mcp = json.loads((tmp_path / ".mcp.json").read_text())
    assert mcp["mcpServers"]["koux"]["args"] == ["serve", "--transport", "stdio"]
    assert "koux:start" in (tmp_path / "CLAUDE.md").read_text()
    assert set(changed) >= {".claude/settings.json", ".mcp.json", "CLAUDE.md"}


def test_install_idempotent(tmp_path):
    install_agent("claude", tmp_path, "project", None)
    install_agent("claude", tmp_path, "project", None)
    s = json.loads((tmp_path / ".claude/settings.json").read_text())
    assert sum("koux" in h["command"] for g in s["hooks"]["PostToolUse"] for h in g["hooks"]) == 1
    assert (tmp_path / "CLAUDE.md").read_text().count("koux:start") == 1


def test_rules_block_preserves_existing(tmp_path):
    (tmp_path / "CLAUDE.md").write_text("# 기존 규칙\n내용\n")
    install_agent("claude", tmp_path, "project", None)
    t = (tmp_path / "CLAUDE.md").read_text()
    assert t.startswith("# 기존 규칙\n내용\n") and "koux:end" in t


def test_install_server_mode_uses_http(tmp_path):
    install_agent("claude", tmp_path, "project", "http://mini.local:8000")
    mcp = json.loads((tmp_path / ".mcp.json").read_text())["mcpServers"]["koux"]
    assert mcp["type"] == "http" and mcp["url"] == "http://mini.local:8000/mcp"
    assert mcp["headers"]["Authorization"] == "Bearer ${KOUX_CLIENT_KEY}"


def test_install_codex_toml_preserves(tmp_path):
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex/config.toml").write_text('model = "gpt-5"  # keep\n')
    install_agent("codex", tmp_path, "project", None)
    t = (tmp_path / ".codex/config.toml").read_text()
    assert "# keep" in t and "[mcp_servers.koux]" in t
    doc = tomlkit.parse(t)
    assert doc["mcp_servers"]["koux"]["command"] == "koux"
    hooks = json.loads((tmp_path / ".codex/hooks.json").read_text())["hooks"]
    assert hooks["PostToolUse"][0]["matcher"] == "apply_patch|Edit|Write"
    assert "koux:start" in (tmp_path / "AGENTS.md").read_text()


def test_install_cursor(tmp_path):
    install_agent("cursor", tmp_path, "project", None)
    h = json.loads((tmp_path / ".cursor/hooks.json").read_text())
    assert h["version"] == 1
    assert h["hooks"]["afterFileEdit"][0]["command"] == "koux hook cursor after-edit"
    assert h["hooks"]["postToolUse"][0]["matcher"] == "Write"
    assert h["hooks"]["stop"][0]["loop_limit"] == 3
    assert "koux" in json.loads((tmp_path / ".cursor/mcp.json").read_text())["mcpServers"]
    assert (tmp_path / ".cursor/rules/koux.mdc").exists()


def test_install_gemini(tmp_path):
    install_agent("gemini", tmp_path, "project", None)
    s = json.loads((tmp_path / ".gemini/settings.json").read_text())
    assert s["hooks"]["AfterTool"][0]["matcher"] == "write_file|replace"
    assert s["hooks"]["AfterTool"][0]["hooks"][0]["timeout"] == 10000
    assert s["hooks"]["AfterAgent"][0]["hooks"][0]["command"] == "koux hook gemini stop"
    assert "koux" in s["mcpServers"]
    assert "koux:start" in (tmp_path / "GEMINI.md").read_text()


def test_detect(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: "/x/" + n if n == "claude" else None)
    found = {a.name for a in detect_agents(tmp_path, apps_dir=tmp_path / "Applications") if a.found}
    assert found == {"claude"}


def test_detect_antigravity_app(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda n: None)
    (tmp_path / "Applications" / "Antigravity.app").mkdir(parents=True)
    found = {a.name for a in detect_agents(tmp_path, apps_dir=tmp_path / "Applications") if a.found}
    assert found == {"antigravity"}


def test_install_antigravity(tmp_path):
    install_agent("antigravity", tmp_path, "project", None)
    h = json.loads((tmp_path / ".agents/hooks.json").read_text())
    assert h["koux"]["PostToolUse"][0]["matcher"] == "write_file|edit_file"
    assert h["koux"]["Stop"][0]["hooks"][0]["command"] == "koux hook antigravity stop"
    assert "koux" in json.loads((tmp_path / ".agents/mcp_config.json").read_text())["mcpServers"]
    assert "koux:start" in (tmp_path / "AGENTS.md").read_text()


def test_install_antigravity_server_url(tmp_path):
    install_agent("antigravity", tmp_path, "project", "http://mini:8000")
    m = json.loads((tmp_path / ".agents/mcp_config.json").read_text())["mcpServers"]["koux"]
    assert m["serverUrl"] == "http://mini:8000/mcp"


def test_install_registers_session_start_for_verified_agents(tmp_path):
    """세션 시작(압축·재개 포함) 때 팀 기준을 주는 훅: 규격을 확인한 Claude와 Codex만."""
    install_agent("claude", tmp_path, "project", None)
    install_agent("claude", tmp_path, "project", None)
    install_agent("codex", tmp_path, "project", None)
    for path, agent in ((".claude/settings.json", "claude"), (".codex/hooks.json", "codex")):
        groups = json.loads((tmp_path / path).read_text())["hooks"]["SessionStart"]
        assert [h["command"] for g in groups for h in g["hooks"]] == [f"koux hook {agent} session-start"]
        assert "compact" in groups[0]["matcher"]


def test_rules_do_not_contradict_team_conventions():
    """고정 규칙이 팀이 일부러 쓰는 표기(「화면 이름」, 가운뎃점)를 금지하면 세션 시작 때 주는 팀 기준과 충돌한다."""
    from koux.install import _rules_text

    rules = _rules_text()
    ban = next(line for line in rules.splitlines() if "직역투" in line)
    assert "「」" not in ban and "·" not in ban
    assert "저장소 기준" in rules
