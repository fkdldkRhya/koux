"""외부 모델은 명시적으로 허용했을 때만: 기본값에서는 문구가 이 기기·사내망 밖으로 나가지 않는다."""

import pytest

from koux.adapters.base import AdapterError
from koux.adapters.openai_compat import OpenAICompatAdapter, is_external_url
from koux.config import Settings


@pytest.mark.parametrize("url,external", [
    ("http://localhost:11434/v1", False), ("http://127.0.0.1:8000/v1", False), ("http://[::1]:8000/v1", False),
    ("http://172.16.1.23:8000/v1", False), ("http://10.0.0.5/v1", False), ("http://192.168.0.7:1234/v1", False),
    ("http://gpu-box.local:8000/v1", False), ("http://host.docker.internal:11434/v1", False), ("http://ollama:11434/v1", False),
    ("https://generativelanguage.googleapis.com/v1beta/openai", True), ("https://api.openai.com/v1", True), ("http://8.8.8.8/v1", True),
    ("http://172.32.0.1/v1", True),
])
def test_is_external_url(url, external):
    assert is_external_url(url) is external


async def test_external_endpoint_refused_unless_allowed(monkeypatch):
    s = Settings(_env_file=None, base_url="https://api.example.com/v1", model="big")
    sent = []

    async def post(self, url, **kw):
        sent.append(url)
        raise RuntimeError("network")

    monkeypatch.setattr("httpx.AsyncClient.post", post)
    with pytest.raises(AdapterError, match="KOUX_ALLOW_EXTERNAL"):
        await OpenAICompatAdapter(s).generate([{"role": "user", "content": "x"}], temperature=0, max_tokens=8)
    assert sent == []  # 요청 자체를 보내지 않는다
    s2 = Settings(_env_file=None, base_url="https://api.example.com/v1", model="big", allow_external=True)
    with pytest.raises(Exception):
        await OpenAICompatAdapter(s2).generate([{"role": "user", "content": "x"}], temperature=0, max_tokens=8)
    assert sent  # 허용하면 보낸다


def test_doctor_reports_external_endpoint(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from koux import cli

    monkeypatch.setenv("KOUX_HOME", str(tmp_path))
    monkeypatch.setenv("KOUX_BASE_URL", "https://api.example.com/v1")
    monkeypatch.delenv("KOUX_SERVER_URL", raising=False)
    monkeypatch.setattr(cli, "load_settings", lambda *a, **k: Settings(_env_file=None, base_url="https://api.example.com/v1", home=tmp_path))
    r = CliRunner().invoke(cli.app, ["doctor"])
    assert "External Model" in r.output and "blocked" in r.output
