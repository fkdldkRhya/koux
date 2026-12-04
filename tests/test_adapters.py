import json

import httpx
import pytest

from koux.adapters import AdapterError, registry
from koux.adapters.openai_compat import OpenAICompatAdapter

URL = "http://localhost:11434/v1/chat/completions"


async def test_generate_returns_content(respx_mock, settings):
    respx_mock.post(URL).respond(json={"choices": [{"message": {"content": "안녕"}}]})
    a = OpenAICompatAdapter(settings)
    assert await a.generate([{"role": "user", "content": "x"}], temperature=0.2, max_tokens=10) == "안녕"


async def test_sends_model_and_auth(respx_mock, settings):
    settings.api_base_key = "sk-up"
    route = respx_mock.post(URL).respond(json={"choices": [{"message": {"content": "x"}}]})
    await OpenAICompatAdapter(settings).generate([], temperature=0.1, max_tokens=5)
    req = route.calls[0].request
    assert req.headers["authorization"] == "Bearer sk-up"
    assert json.loads(req.content)["model"] == "gemma3:12b"


async def test_json_mode_fallback_on_400(respx_mock, settings):
    route = respx_mock.post(URL)
    route.side_effect = [httpx.Response(400), httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})]
    assert await OpenAICompatAdapter(settings).generate([], temperature=0, max_tokens=1, json_mode=True) == "{}"
    assert "response_format" in json.loads(route.calls[0].request.content)
    assert "response_format" not in json.loads(route.calls[1].request.content)


async def test_connection_error_raises(respx_mock, settings):
    respx_mock.post(URL).mock(side_effect=httpx.ConnectError("x"))
    with pytest.raises(AdapterError):
        await OpenAICompatAdapter(settings).generate([], temperature=0, max_tokens=1)


async def test_5xx_raises(respx_mock, settings):
    respx_mock.post(URL).respond(500)
    with pytest.raises(AdapterError):
        await OpenAICompatAdapter(settings).generate([], temperature=0, max_tokens=1)


async def test_health_missing_model(respx_mock, settings):
    respx_mock.get("http://localhost:11434/v1/models").respond(json={"data": [{"id": "qwen3:8b"}]})
    ok, msg = await OpenAICompatAdapter(settings).health()
    assert not ok and "gemma3:12b" in msg


async def test_health_down(respx_mock, settings):
    respx_mock.get("http://localhost:11434/v1/models").mock(side_effect=httpx.ConnectError("x"))
    ok, msg = await OpenAICompatAdapter(settings).health()
    assert not ok and msg


async def test_health_ok(respx_mock, settings):
    respx_mock.get("http://localhost:11434/v1/models").respond(json={"data": [{"id": "gemma3:12b"}]})
    assert (await OpenAICompatAdapter(settings).health())[0]


def test_registry_create(settings):
    a = registry.create("openai_compat", settings)
    assert isinstance(a, OpenAICompatAdapter) and a.name == "openai_compat:gemma3:12b"
    assert "openai_compat" in registry.names()


async def test_health_null_model_list(respx_mock, settings):
    respx_mock.get("http://localhost:11434/v1/models").respond(json={"object": "list", "data": None})
    ok, msg = await OpenAICompatAdapter(settings).health()
    assert not ok and "gemma3:12b" in msg


async def test_seed_sent_only_when_set(respx_mock, settings):
    route = respx_mock.post(URL).respond(json={"choices": [{"message": {"content": "x"}}]})
    await OpenAICompatAdapter(settings).generate([], temperature=0, max_tokens=1)
    settings.seed = 7
    await OpenAICompatAdapter(settings).generate([], temperature=0, max_tokens=1)
    assert "seed" not in json.loads(route.calls[0].request.content)
    assert json.loads(route.calls[1].request.content)["seed"] == 7
