"""koux install: 설치된 에이전트 감지 + MCP 등록 + 훅 + 규칙 블록 (기존 설정 병합, 백업)."""

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Literal

import tomlkit

AgentName = Literal["claude", "codex", "cursor", "gemini", "antigravity"]
ALL_AGENTS: list[str] = ["claude", "codex", "cursor", "gemini", "antigravity"]
VERIFIED = {"claude", "codex"}
SESSION_SOURCES = "startup|resume|clear|compact"  # 압축 뒤에도 다시 준다: 긴 세션에서 팀 기준이 사라지지 않게
START, END = "<!-- koux:start -->", "<!-- koux:end -->"


@dataclass
class AgentInfo:
    name: str
    found: bool
    how: str


def detect_agents(home: Path = Path.home(), apps_dir: Path = Path("/Applications")) -> list[AgentInfo]:
    def which(n: str) -> str | None:
        return shutil.which(n)

    out = []
    for name, cli, extra in [
        ("claude", "claude", []),
        ("codex", "codex", []),
        ("cursor", "cursor-agent", [apps_dir / "Cursor.app", home / ".cursor"]),
        ("gemini", "gemini", []),
        ("antigravity", "agy", [apps_dir / "Antigravity.app", home / ".gemini" / "antigravity", home / ".gemini" / "antigravity-cli"]),
    ]:
        if which(cli):
            out.append(AgentInfo(name, True, f"PATH: {cli}"))
            continue
        hit = next((p for p in extra if p.exists()), None)
        out.append(AgentInfo(name, bool(hit), str(hit) if hit else "-"))
    return out


# ── 파일 쓰기 도우미 ───────────────────────────────────────────────


def _backup(p: Path) -> None:
    if p.exists():
        shutil.copy2(p, p.with_name(p.name + ".koux.bak"))


def _read_json(p: Path) -> dict:
    if p.exists() and p.read_text(encoding="utf-8").strip():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _atomic_write(p: Path, text: str) -> None:
    """임시 파일에 쓴 뒤 교체: 실행 중인 에이전트가 반쯤 쓴 파일을 읽지 않게."""
    _backup(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        if p.exists():
            os.chmod(tmp, p.stat().st_mode & 0o777)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _write_json(p: Path, data: dict) -> None:
    _atomic_write(p, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _rules_text() -> str:
    return files("koux.install").joinpath("templates", "rules.md").read_text(encoding="utf-8")


def _write_rules(p: Path) -> None:
    block = f"{START}\n{_rules_text().rstrip()}\n{END}\n"
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    if START in text and END in text:
        head, rest = text.split(START, 1)
        tail = rest.split(END, 1)[1].lstrip("\n")
        new = head + block + tail
    else:
        new = text + ("\n" if text and not text.endswith("\n") else "") + ("\n" if text else "") + block
    _backup(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(new, encoding="utf-8")


def _is_koux(h: dict) -> bool:
    return "koux hook" in str(h.get("command", ""))


def _merge_hook_groups(groups: list, new_group: dict) -> list:
    """기존 그룹에서 koux 훅을 빼고 새 koux 그룹을 붙인다 (재실행해도 하나만)."""
    out = []
    for g in groups or []:
        hooks = [h for h in g.get("hooks", []) if not _is_koux(h)]
        if hooks:
            out.append({**g, "hooks": hooks})
    return out + [new_group]


def _mcp_entry(server: str | None, style: str = "claude") -> dict:
    if not server:
        return {"command": "koux", "args": ["serve", "--transport", "stdio"]}
    url = server.rstrip("/") + "/mcp"
    if style == "cursor":
        return {"url": url, "headers": {"Authorization": "Bearer ${env:KOUX_CLIENT_KEY}"}}
    if style == "gemini":
        return {"httpUrl": url, "headers": {"Authorization": "Bearer $KOUX_CLIENT_KEY"}}
    return {"type": "http", "url": url, "headers": {"Authorization": "Bearer ${KOUX_CLIENT_KEY}"}}


def _cmd(agent: str, event: str) -> dict:
    return {"type": "command", "command": f"koux hook {agent} {event}"}


# ── 에이전트별 ─────────────────────────────────────────────────────


def _claude(base: Path, user: bool, server: str | None) -> list[str]:
    settings = (Path.home() / ".claude" if user else base / ".claude") / "settings.json"
    s = _read_json(settings)
    hooks = s.setdefault("hooks", {})
    hooks["PostToolUse"] = _merge_hook_groups(hooks.get("PostToolUse"), {"matcher": "Edit|Write|MultiEdit", "hooks": [{**_cmd("claude", "post-edit"), "timeout": 10}]})
    hooks["Stop"] = _merge_hook_groups(hooks.get("Stop"), {"hooks": [{**_cmd("claude", "stop"), "timeout": 90}]})
    hooks["SessionStart"] = _merge_hook_groups(hooks.get("SessionStart"), {"matcher": SESSION_SOURCES, "hooks": [{**_cmd("claude", "session-start"), "timeout": 10}]})
    _write_json(settings, s)
    mcp_path = Path.home() / ".claude.json" if user else base / ".mcp.json"
    m = _read_json(mcp_path)
    m.setdefault("mcpServers", {})["koux"] = _mcp_entry(server)
    _write_json(mcp_path, m)
    rules = Path.home() / ".claude" / "CLAUDE.md" if user else base / "CLAUDE.md"
    _write_rules(rules)
    return [_show(settings, base), _show(mcp_path, base), _show(rules, base)]


def _codex(base: Path, user: bool, server: str | None) -> list[str]:
    d = Path.home() / ".codex" if user else base / ".codex"
    cfg = d / "config.toml"
    doc = tomlkit.parse(cfg.read_text(encoding="utf-8")) if cfg.exists() else tomlkit.document()
    servers = doc.get("mcp_servers")
    if servers is None:
        servers = tomlkit.table(is_super_table=True)
        doc["mcp_servers"] = servers
    entry = tomlkit.table()
    if server:
        entry["url"] = server.rstrip("/") + "/mcp"
        entry["bearer_token_env_var"] = "KOUX_CLIENT_KEY"
    else:
        entry["command"] = "koux"
        entry["args"] = ["serve", "--transport", "stdio"]
    servers["koux"] = entry
    _atomic_write(cfg, tomlkit.dumps(doc))
    hp = d / "hooks.json"
    h = _read_json(hp)
    hooks = h.setdefault("hooks", {})
    hooks["PostToolUse"] = _merge_hook_groups(hooks.get("PostToolUse"), {"matcher": "apply_patch|Edit|Write", "hooks": [{**_cmd("codex", "post-edit"), "timeout": 10}]})
    hooks["Stop"] = _merge_hook_groups(hooks.get("Stop"), {"hooks": [{**_cmd("codex", "stop"), "timeout": 90}]})
    hooks["SessionStart"] = _merge_hook_groups(hooks.get("SessionStart"), {"matcher": SESSION_SOURCES, "hooks": [{**_cmd("codex", "session-start"), "timeout": 10, "additionalContextLimit": 5000}]})  # 기본 한도(약 2,500토큰)는 한글 4,000자에 모자랄 수 있다
    _write_json(hp, h)
    rules = Path.home() / ".codex" / "AGENTS.md" if user else base / "AGENTS.md"
    _write_rules(rules)
    return [_show(cfg, base), _show(hp, base), _show(rules, base)]


def _cursor(base: Path, user: bool, server: str | None) -> list[str]:
    d = Path.home() / ".cursor" if user else base / ".cursor"
    hp = d / "hooks.json"
    h = _read_json(hp)
    h["version"] = 1
    hooks = h.setdefault("hooks", {})

    def put(event: str, entry: dict) -> None:
        hooks[event] = [x for x in hooks.get(event, []) if not _is_koux(x)] + [entry]

    put("afterFileEdit", {"command": "koux hook cursor after-edit", "timeout": 10})
    put("postToolUse", {"command": "koux hook cursor post-tool", "matcher": "Write", "timeout": 10})
    put("stop", {"command": "koux hook cursor stop", "timeout": 90, "loop_limit": 3})
    _write_json(hp, h)
    mp = d / "mcp.json"
    m = _read_json(mp)
    m.setdefault("mcpServers", {})["koux"] = _mcp_entry(server, "cursor")
    _write_json(mp, m)
    rules = d / "rules" / "koux.mdc"
    rules.parent.mkdir(parents=True, exist_ok=True)
    rules.write_text("---\ndescription: 한국어 UI 카피 작성 규칙 (koux)\nalwaysApply: true\n---\n\n" + _rules_text(), encoding="utf-8")
    return [_show(hp, base), _show(mp, base), _show(rules, base)]


def _gemini(base: Path, user: bool, server: str | None) -> list[str]:
    d = Path.home() / ".gemini" if user else base / ".gemini"
    sp = d / "settings.json"
    s = _read_json(sp)
    s.setdefault("mcpServers", {})["koux"] = _mcp_entry(server, "gemini")
    hooks = s.setdefault("hooks", {})
    hooks["AfterTool"] = _merge_hook_groups(hooks.get("AfterTool"), {"matcher": "write_file|replace", "hooks": [{**_cmd("gemini", "post-edit"), "name": "koux-post-edit", "timeout": 10000}]})
    hooks["AfterAgent"] = _merge_hook_groups(hooks.get("AfterAgent"), {"hooks": [{**_cmd("gemini", "stop"), "name": "koux-stop", "timeout": 90000}]})
    _write_json(sp, s)
    rules = Path.home() / ".gemini" / "GEMINI.md" if user else base / "GEMINI.md"
    _write_rules(rules)
    return [_show(sp, base), _show(rules, base)]


def _antigravity(base: Path, user: bool, server: str | None) -> list[str]:
    d = Path.home() / ".gemini" / "config" if user else base / ".agents"
    hp = d / "hooks.json"
    h = _read_json(hp)
    h["koux"] = {
        "PostToolUse": [{"matcher": "write_file|edit_file", "hooks": [{**_cmd("antigravity", "post-edit"), "timeout": 10}]}],
        "Stop": [{"hooks": [{**_cmd("antigravity", "stop"), "timeout": 90}]}],
    }
    _write_json(hp, h)
    mp = d / "mcp_config.json"
    m = _read_json(mp)
    entry = {"command": "koux", "args": ["serve", "--transport", "stdio"]}
    if server:
        entry = {"serverUrl": server.rstrip("/") + "/mcp", "headers": {"Authorization": "Bearer ${KOUX_CLIENT_KEY}"}}
    m.setdefault("mcpServers", {})["koux"] = entry
    _write_json(mp, m)
    rules = Path.home() / ".gemini" / "config" / "AGENTS.md" if user else base / "AGENTS.md"
    _write_rules(rules)
    return [_show(hp, base), _show(mp, base), _show(rules, base)]


def _show(p: Path, base: Path) -> str:
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return str(p)


_WRITERS = {"claude": _claude, "codex": _codex, "cursor": _cursor, "gemini": _gemini, "antigravity": _antigravity}


def install_agent(name: str, project: Path, scope: Literal["project", "user"], server: str | None) -> list[str]:
    from koux.config import normalize_server_url

    clean_server = normalize_server_url(server) if server else None
    return _WRITERS[name](Path(project), scope == "user", clean_server)
