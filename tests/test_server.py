import httpx
import pytest
from fastmcp import Client

from fakes import FakeAdapter, replacer
from koux.engine import Engine
from koux.server.app import build_server


@pytest.fixture
def make_server(settings, glossary):
    def make(**over):
        for k, v in over.items():
            setattr(settings, k, v)
        eng = Engine(FakeAdapter(replacer({"이 줄을 뺍니다": ("줄 삭제", "버튼은 명사형")})), glossary, settings)
        return build_server(settings, eng)

    return make


@pytest.fixture
def http(make_server):
    clients = []

    def make(**over):
        app = make_server(**over).http_app()
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        clients.append(c)
        return c

    yield make


async def test_tools_listed(make_server):
    async with Client(make_server()) as c:
        assert {t.name for t in await c.list_tools()} == {"polish_ui_copy", "audit_ui_copies", "get_ux_guidelines"}


async def test_audit_tool_via_mcp(make_server):
    async with Client(make_server()) as c:
        r = await c.call_tool("audit_ui_copies", {"items": [{"id": "1", "text": "이 줄을 뺍니다", "component_type": "button"}]})
        assert r.structured_content["issue_count"] == 1
        assert r.structured_content["issues"][0]["suggested"] == "줄 삭제"


async def test_polish_tool_via_mcp(make_server):
    async with Client(make_server()) as c:
        r = await c.call_tool("polish_ui_copy", {"text": "이 줄을 뺍니다", "component_type": "button"})
        assert r.structured_content["polished"] == "줄 삭제" and r.structured_content["tone"] == "friendly"


async def test_guidelines(make_server):
    async with Client(make_server()) as c:
        r = await c.call_tool("get_ux_guidelines", {})
        d = r.structured_content
        assert set(d["tones"]) == {"friendly", "b2b", "formal"} and d["adapter"] == "fake:test" and "button" in d["components"]


async def test_instructions_mention_audit(make_server):
    async with Client(make_server()) as c:
        assert "audit_ui_copies" in (c.instructions or "")


async def test_mcp_too_many_items(make_server, settings):
    async with Client(make_server(max_items=2)) as c:
        with pytest.raises(Exception):
            await c.call_tool("audit_ui_copies", {"items": [{"id": str(i), "text": "가"} for i in range(3)]})


async def test_http_audit_requires_key(http):
    c = http(api_keys=["abcd1234"])
    async with c:
        assert (await c.post("/v1/audit", json={"items": []})).status_code == 401


async def test_http_audit_ok(http):
    c = http(api_keys=["abcd1234"])
    async with c:
        r = await c.post("/v1/audit", json={"items": [{"id": "1", "text": "이 줄을 뺍니다"}]}, headers={"Authorization": "Bearer abcd1234"})
        assert r.status_code == 200 and r.json()["issue_count"] == 1


async def test_http_polish_ok(http):
    c = http(api_keys=["abcd1234"])
    async with c:
        assert (await c.post("/v1/polish", json={"text": "이 줄을 뺍니다"})).status_code == 401
        r = await c.post(
            "/v1/polish",
            json={"text": "이 줄을 뺍니다", "component_type": "button"},
            headers={"Authorization": "Bearer abcd1234"},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["polished"] == "줄 삭제" and body["reason"] == "버튼은 명사형" and body["stats"]["llm_calls"] == 1

        r2 = await c.post(
            "/v1/polish",
            json={"text": "이 줄을 뺍니다", "component_type": "button", "include_reason": False},
            headers={"Authorization": "Bearer abcd1234"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["polished"] == "줄 삭제" and body2["reason"] == ""


async def test_http_rate_limited(http):
    c = http(api_keys=["abcd1234"], rate_limit_per_min=1)
    h = {"Authorization": "Bearer abcd1234"}
    async with c:
        await c.post("/v1/audit", json={"items": []}, headers=h)
        r = await c.post("/v1/audit", json={"items": []}, headers=h)
        assert r.status_code == 429 and "retry-after" in r.headers


async def test_too_many_items_400(http, settings):
    c = http(max_items=2)
    async with c:
        r = await c.post("/v1/audit", json={"items": [{"id": str(i), "text": "가"} for i in range(3)]})
        assert r.status_code == 400


async def test_too_long_text_400(http):
    c = http(max_chars=5)
    async with c:
        assert (await c.post("/v1/audit", json={"items": [{"id": "1", "text": "가" * 6}]})).status_code == 400


async def test_bad_body_400(http):
    c = http()
    async with c:
        assert (await c.post("/v1/audit", content=b"nope")).status_code == 400


async def test_health_detailed_when_auth_off(http):
    c = http()
    async with c:
        r = await c.get("/health")
        assert r.status_code == 200 and r.json()["model"]


async def test_mcp_endpoint_requires_key(http):
    c = http(api_keys=["abcd1234"])
    async with c:
        r = await c.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers={"Accept": "application/json, text/event-stream"})
        assert r.status_code == 401


async def test_health_minimal_without_key(http):
    c = http(api_keys=["abcd1234"])
    async with c:
        assert (await c.get("/health")).json() == {"status": "ok"}
        r = await c.get("/health", headers={"Authorization": "Bearer abcd1234"})
        assert r.json()["model"] and "connected" in r.json()


async def test_overrides_too_large_400(http):
    c = http()
    async with c:
        big = {"examples": [{"bad": "가" * 100, "good": "나", "reason": "x"}] * 300}
        r = await c.post("/v1/audit", json={"items": [{"id": "1", "text": "가"}], "glossary_overrides": big})
        assert r.status_code == 400


async def test_body_too_large_413(http):
    c = http()
    async with c:
        r = await c.post("/v1/audit", content=b"{" + b" " * (2 * 1024 * 1024) + b"}")
        assert r.status_code == 413


async def test_mcp_overrides_too_large(make_server):
    async with Client(make_server()) as c:
        big = {"examples": [{"bad": "가" * 100, "good": "나", "reason": "x"}] * 300}
        with pytest.raises(Exception):
            await c.call_tool("audit_ui_copies", {"items": [{"id": "1", "text": "가"}], "glossary_overrides": big})
