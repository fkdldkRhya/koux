"""P1 CI/PR gate-only 린트, git --base diff, 출력 포맷(markdown/github/json), koux doctor 테스트."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from koux.cli import app
from koux.gate import gate_lint_items
from koux.hooks.gitscan import scan_git_changes
from koux.types import ComponentType, CopyItem, Tone

runner = CliRunner()


class _FakeGate:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def score_batch(self, items):
        return [self._scores.get(text, 0.05) for text, _ in items]


def _init_git_repo(repo: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    git("init", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test User")
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "App.tsx").write_text(
        'export const App = () => <button>저장</button>;\n',
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "initial")


def test_scan_git_changes_with_base_ref(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True)

    git("checkout", "-b", "feat/ux")
    (tmp_path / "src" / "App.tsx").write_text(
        'export const App = () => (\n'
        '  <div>\n'
        '    <button>저장</button>\n'
        '    <p>엑세스 권한이 없어요</p>\n'
        '  </div>\n'
        ');\n',
        encoding="utf-8",
    )
    git("add", "src/App.tsx")
    git("commit", "-m", "add copy")

    # Untracked file should be ignored when base is specified
    (tmp_path / "src" / "Untracked.tsx").write_text(
        'export const U = () => <p>유저 정보</p>;\n',
        encoding="utf-8",
    )

    edited = scan_git_changes(tmp_path, base="main")
    assert len(edited) == 1
    assert edited[0].path.name == "App.tsx"
    assert "엑세스 권한이 없어요" in (edited[0].changed_text or "")


def test_scan_git_changes_rejects_flag_injection(tmp_path: Path) -> None:
    _init_git_repo(tmp_path)
    with pytest.raises(ValueError):
        scan_git_changes(tmp_path, base="--exec=evil")


def test_gate_lint_items_layers_and_mock_gate() -> None:
    items = [
        CopyItem(id="1", text="저장", component_type=ComponentType.BUTTON, file="a.tsx", line=1),
        CopyItem(id="2", text="엑세스 권한이 없어요", component_type=ComponentType.ERROR, file="a.tsx", line=2),
        CopyItem(id="3", text="유저 프로필을 확인하세요", component_type=ComponentType.GENERAL, file="a.tsx", line=3),
        CopyItem(id="4", text="이메일을 입력하세요...", component_type=ComponentType.PLACEHOLDER, file="a.tsx", line=4),
        CopyItem(id="5", text="번역투가 의심되는 문장입니다", component_type=ComponentType.GENERAL, file="a.tsx", line=5),
    ]
    fake_gate = _FakeGate({"번역투가 의심되는 문장입니다": 0.91})
    res = gate_lint_items(
        items,
        Tone.FRIENDLY,
        avoid={"유저": "사용자"},
        gate=fake_gate,
        threshold=0.70,
    )
    assert res.checked_count == 5
    # id 1 is clean; 2 (L3 ortho_typo), 3 (avoid), 4 (placeholder ellipsis bypass), 5 (friendly formal bypass)
    by_id = {iss.id: iss for iss in res.issues}
    assert "1" not in by_id
    assert "2" in by_id and "ortho_typo" in by_id["2"].reason
    assert "3" in by_id and by_id["3"].suggested == "사용자 프로필을 확인하세요"
    assert "4" in by_id and "placeholder_ellipsis" in by_id["4"].reason
    assert "5" in by_id


def test_gate_lint_items_uses_gate_when_l3_and_bypass_pass() -> None:
    items = [
        CopyItem(id="1", text="설정을 저장했어요", component_type=ComponentType.TOAST, file="a.tsx", line=1),
        CopyItem(id="2", text="이 기능은 아직 제공되지 않아요", component_type=ComponentType.GENERAL, file="a.tsx", line=2),
    ]
    fake_gate = _FakeGate({"이 기능은 아직 제공되지 않아요": 0.88})
    res = gate_lint_items(items, Tone.FRIENDLY, gate=fake_gate, threshold=0.70)
    assert res.issue_count == 1
    assert res.issues[0].id == "2"
    assert "[gate]" in res.issues[0].reason
    assert "0.88" in res.issues[0].reason


def test_cli_audit_gate_only_formats_and_fail_on_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KOUX_GATE_ENABLED", "false")
    (tmp_path / ".koux.yaml").write_text("tone: friendly\navoid:\n  유저: 사용자\n", encoding="utf-8")
    src = tmp_path / "Page.tsx"
    src.write_text(
        'export function Page() {\n'
        '  return (\n'
        '    <div>\n'
        '      <p>엑세스 권한이 없어요</p>\n'
        '      <p>유저 목록을 확인해요</p>\n'
        '    </div>\n'
        '  );\n'
        '}\n',
        encoding="utf-8",
    )

    # JSON format + --fail-on-issue -> exit 1
    r_json = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "json", "--fail-on-issue"])
    assert r_json.exit_code == 1
    data = json.loads(r_json.stdout)
    assert data["issue_count"] >= 2
    assert any(iss["suggested"] == "사용자 목록을 확인해요" for iss in data["issues"])

    # Markdown format
    r_md = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "markdown"])
    assert r_md.exit_code == 0
    assert "### koux 한국어 UX 검수 결과" in r_md.stdout
    assert "엑세스 권한이 없어요" in r_md.stdout
    assert "사용자 목록을 확인해요" in r_md.stdout

    # GitHub annotations format
    r_gh = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "github"])
    assert r_gh.exit_code == 0
    assert "::warning file=Page.tsx" in r_gh.stdout
    assert "title=koux UX lint::" in r_gh.stdout

    # Table format (Rich console outputs to stderr)
    r_tbl = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "table"])
    assert r_tbl.exit_code == 0
    assert "koux audit · 2/2 issues (friendly · gate-only)" in r_tbl.output
    assert "엑세스" in r_tbl.output


def test_cli_audit_gate_only_clean_passes_fail_on_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KOUX_GATE_ENABLED", "false")
    src = tmp_path / "Clean.tsx"
    src.write_text('export const Clean = () => <button>저장</button>;\n', encoding="utf-8")

    r_gh = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "github", "--fail-on-issue"])
    assert r_gh.exit_code == 0
    assert "::notice title=koux::" in r_gh.stdout

    r_md = runner.invoke(app, ["audit", str(src), "--gate-only", "--format", "markdown", "--fail-on-issue"])
    assert r_md.exit_code == 0
    assert "✅ **koux**" in r_md.stdout


def test_cli_audit_base_diff_gate_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KOUX_GATE_ENABLED", "false")
    _init_git_repo(tmp_path)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, text=True)

    git("checkout", "-b", "feat/ci")
    (tmp_path / "src" / "App.tsx").write_text(
        'export const App = () => (\n'
        '  <div>\n'
        '    <button>저장</button>\n'
        '    <p>저장이 안되요</p>\n'
        '  </div>\n'
        ');\n',
        encoding="utf-8",
    )
    git("add", "src/App.tsx")
    git("commit", "-m", "typo")

    monkeypatch.chdir(tmp_path)
    res = runner.invoke(app, ["audit", "--base", "main", "--gate-only", "--format", "json", "--fail-on-issue"])
    assert res.exit_code == 1
    payload = json.loads(res.stdout)
    assert payload["issue_count"] == 1
    assert payload["issues"][0]["original"] == "저장이 안되요"


def test_cli_doctor_json_and_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KOUX_GATE_ENABLED", "false")
    monkeypatch.setenv("KOUX_SERVER_URL", "")
    monkeypatch.setenv("KOUX_BASE_URL", "http://127.0.0.1:9/v1")  # unreachable port, should warn (not crash)
    (tmp_path / ".koux.yaml").write_text("tone: friendly\nterms:\n  - 워크스페이스\n", encoding="utf-8")

    r_json = runner.invoke(app, ["doctor", "--project", str(tmp_path), "--json"])
    assert r_json.exit_code == 0
    data = json.loads(r_json.stdout)
    assert data["healthy"] is True
    assert data["mode"] == "local"
    assert data["ready_for_gate_only"] is True
    by_name = {c["name"]: c for c in data["checks"]}
    assert by_name["runtime"]["status"] == "ok"
    assert by_name["project_config"]["status"] == "ok"
    assert "terms=1" in by_name["project_config"]["summary"]
    assert by_name["backend"]["status"] == "warn"

    r_tbl = runner.invoke(app, ["doctor", "--project", str(tmp_path)])
    assert r_tbl.exit_code == 0
    assert "koux doctor" in r_tbl.output


def test_cli_doctor_flags_corrupt_gate_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_dir = tmp_path / "bad_gate"
    bad_dir.mkdir()
    monkeypatch.setenv("KOUX_GATE_ENABLED", "true")
    monkeypatch.setenv("KOUX_GATE_MODEL", str(bad_dir))
    monkeypatch.setenv("KOUX_SERVER_URL", "")
    monkeypatch.setenv("KOUX_BASE_URL", "http://127.0.0.1:9/v1")

    res = runner.invoke(app, ["doctor", "--project", str(tmp_path), "--json"])
    assert res.exit_code == 1
    data = json.loads(res.stdout)
    assert data["healthy"] is False
    gate_check = next(c for c in data["checks"] if c["name"] == "gate_model")
    assert gate_check["status"] == "error"


async def test_openai_compat_disables_thinking_for_qwen3_only() -> None:
    import httpx

    from koux.adapters.openai_compat import OpenAICompatAdapter
    from koux.config import Settings

    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>plan</think>{\"ok\": true}"}}]})

    qwen = OpenAICompatAdapter(Settings(model="qwen3:4b"))
    qwen._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    out = await qwen.generate([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64, json_mode=True)
    await qwen.close()
    assert seen_bodies[-1].get("reasoning_effort") == "none"
    assert out == '{"ok": true}'

    gemma = OpenAICompatAdapter(Settings(model="gemma3:12b"))
    gemma._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await gemma.generate([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=64)
    await gemma.close()
    assert "reasoning_effort" not in seen_bodies[-1]


def test_server_url_normalization_and_doctor_team_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from koux.config import Settings, normalize_server_url

    assert normalize_server_url("http://172.16.1.23:8000/health") == "http://172.16.1.23:8000"
    assert normalize_server_url("http://172.16.1.23:8000/mcp/") == "http://172.16.1.23:8000"
    assert normalize_server_url("http://172.16.1.23:8000/v1/audit") == "http://172.16.1.23:8000"
    assert Settings(server_url="http://172.16.1.23:8000/health").server_url == "http://172.16.1.23:8000"

    seen: list[tuple[str, str | None]] = []

    def fake_get(url: str, *, headers=None, timeout=3.0):
        seen.append((url, (headers or {}).get("Authorization")))
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "backend": "openai_compat",
                "model": "qwen3:4b",
                "connected": True,
                "message": "connected",
                "gate": {
                    "active": True,
                    "source": "installed",
                    "name": "koux-gate-encoder-v6",
                    "format": "onnx",
                    "size_mb": 187.3,
                    "threshold": 0.7,
                },
            },
        )

    monkeypatch.setenv("KOUX_HOME", str(tmp_path / "empty_koux_home"))
    monkeypatch.setenv("KOUX_GATE_ENABLED", "true")
    monkeypatch.setenv("KOUX_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("KOUX_SERVER_URL", "http://172.16.1.23:8000/health")
    monkeypatch.setenv("KOUX_CLIENT_KEY", "secret-key")
    monkeypatch.setattr(httpx, "get", fake_get)

    res = runner.invoke(app, ["doctor", "--project", str(tmp_path), "--json"])
    assert res.exit_code == 0
    assert seen == [("http://172.16.1.23:8000/health", "Bearer secret-key")]
    data = json.loads(res.stdout)
    assert data["mode"] == "team_server"
    assert data["gate_model_active"] is True
    assert data["ready_for_llm"] is True
    by_name = {c["name"]: c for c in data["checks"]}
    assert by_name["team_server"]["status"] == "ok"
    assert "qwen3:4b · ready" in by_name["team_server"]["summary"]
    assert by_name["gate_model"]["status"] == "ok"
    assert "remote · koux-gate-encoder-v6 · onnx (187.3 MB, thr=0.70)" == by_name["gate_model"]["summary"]
    assert by_name["backend"]["status"] == "ok"
    assert "remote · qwen3:4b" in by_name["backend"]["summary"]
