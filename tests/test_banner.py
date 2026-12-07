import io

import pytest
from rich.console import Console

from koux.types import Tone
from koux.ui.banner import BannerInfo, render_banner


@pytest.fixture
def info():
    return BannerInfo(
        transport="streamable-http", url="http://127.0.0.1:8000/mcp", adapter="openai_compat", model="gemma3:12b",
        connected=True, connect_msg="connected", tone=Tone.FRIENDLY, key_count=2, rate_limit=120,
        log_level="info", log_file=None, version="0.1.0",
        gate_summary="koux-gate-encoder-v6 · onnx · 187.3 MB · thr=0.70",
    )


def _render(info, **kw):
    out = io.StringIO()
    render_banner(info, Console(file=out, width=100), **kw)
    return out.getvalue()


def test_banner_connected(info):
    s = _render(info)
    assert "Server Status" in s and "gemma3:12b" in s and "● ready" in s and "██" in s
    assert "http://127.0.0.1:8000/mcp" in s and "2 keys" in s and "friendly" in s
    assert "Gate (L4)" in s and "koux-gate-encoder-v6" in s


def test_banner_disconnected(info):
    info.connected, info.connect_msg = False, "unreachable — run: ollama serve"
    s = _render(info)
    assert "● offline" in s and "ollama serve" in s


def test_auth_off_warning(info):
    info.key_count = 0
    assert "open" in _render(info)


def test_compact_has_no_logo(info):
    s = _render(info, compact=True)
    assert "██" not in s and s.count("\n") == 1 and "gemma3:12b" in s
