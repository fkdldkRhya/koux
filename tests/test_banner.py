import io

import pytest
from rich.console import Console

from koux.types import Tone
from koux.ui.banner import BannerInfo, render_banner


@pytest.fixture
def info():
    return BannerInfo(
        transport="streamable-http", url="http://127.0.0.1:8000/mcp", adapter="openai_compat", model="gemma3:12b",
        connected=True, connect_msg="연결됨", tone=Tone.FRIENDLY, key_count=2, rate_limit=120,
        log_level="info", log_file=None, version="0.1.0",
    )


def _render(info, **kw):
    out = io.StringIO()
    render_banner(info, Console(file=out, width=100), **kw)
    return out.getvalue()


def test_banner_connected(info):
    s = _render(info)
    assert "서버 상태" in s and "gemma3:12b" in s and "✓" in s and "██" in s
    assert "http://127.0.0.1:8000/mcp" in s and "키 2개" in s and "해요체" in s


def test_banner_disconnected(info):
    info.connected, info.connect_msg = False, "ollama serve 로 모델 서버를 켜세요"
    s = _render(info)
    assert "연결 안 됨" in s and "ollama serve" in s


def test_auth_off_warning(info):
    info.key_count = 0
    assert "인증 꺼짐" in _render(info)


def test_compact_has_no_logo(info):
    s = _render(info, compact=True)
    assert "██" not in s and s.count("\n") == 1 and "gemma3:12b" in s
