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


def test_mlx_registered_in_registry(settings):
    from koux.adapters import DEFAULT_MLX_MODEL, MlxAdapter

    s = settings.model_copy(update={"backend": "mlx", "model": DEFAULT_MLX_MODEL})
    a = registry.create("mlx", s)
    assert isinstance(a, MlxAdapter)
    assert a.name == f"mlx:{DEFAULT_MLX_MODEL}"
    assert "mlx" in registry.names()


async def test_mlx_health_when_package_missing(monkeypatch, settings):
    import importlib.util

    from koux.adapters.mlx import MlxAdapter

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    ok, msg = await MlxAdapter(settings.model_copy(update={"backend": "mlx"})).health()
    assert not ok
    assert "mlx-lm" in msg


async def test_mlx_health_checks_paths_and_ok(monkeypatch, settings, tmp_path):
    import importlib.util

    from koux.adapters.mlx import MlxAdapter

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    missing = tmp_path / "no_adapter"
    ok, msg = await MlxAdapter(settings.model_copy(update={"backend": "mlx", "mlx_adapter_path": missing})).health()
    assert not ok and "adapter not found" in msg

    adp = tmp_path / "lora_v2"
    adp.mkdir()
    ok, msg = await MlxAdapter(
        settings.model_copy(update={"backend": "mlx", "model": "org/repo-4bit", "mlx_adapter_path": adp})
    ).health()
    assert ok and "lora_v2" in msg

    ok_local, msg_local = await MlxAdapter(
        settings.model_copy(update={"backend": "mlx", "model": str(tmp_path / "missing_model")})
    ).health()
    assert not ok_local and "local MLX model not found" in msg_local


async def test_mlx_generate_with_mocked_mlx_lm(monkeypatch, settings, tmp_path):
    import sys
    import types

    from koux.adapters.mlx import MlxAdapter

    adp = tmp_path / "kanana_v2"
    adp.mkdir()
    calls: dict[str, object] = {}

    class DummyTokenizer:
        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
            # Intentionally omits enable_thinking to exercise TypeError fallback
            calls["messages"] = messages
            return "<prompt>"

    def fake_load(model_id, adapter_path=None):
        calls["load"] = (model_id, adapter_path)
        return "FAKE_MODEL", DummyTokenizer()

    def fake_generate(model, tokenizer, *, prompt, max_tokens, sampler, verbose=False):
        calls["generate"] = (model, prompt, max_tokens, sampler, verbose)
        return '{"items":[{"id":"1","polished":"저장했어요","reason":"간결화"}]}'

    fake_mlx = types.ModuleType("mlx_lm")
    fake_mlx.load = fake_load
    fake_mlx.generate = fake_generate
    fake_su = types.ModuleType("mlx_lm.sample_utils")
    fake_su.make_sampler = lambda temp=0.0: f"sampler:{temp}"

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_su)

    s = settings.model_copy(update={"backend": "mlx", "model": "org/kanana-4bit", "mlx_adapter_path": adp})
    adapter = MlxAdapter(s)
    out = await adapter.generate([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=256)
    assert "저장했어요" in out
    assert calls["load"] == ("org/kanana-4bit", str(adp))
    assert calls["generate"] == ("FAKE_MODEL", "<prompt>", 256, "sampler:0.0", False)
    await adapter.close()
    assert adapter._loaded_model is None


def test_load_settings_mlx_defaults_model(monkeypatch, tmp_path):
    from koux.adapters import DEFAULT_MLX_MODEL
    from koux.cli import load_settings

    monkeypatch.delenv("KOUX_MODEL", raising=False)
    monkeypatch.delenv("KOUX_BACKEND", raising=False)
    adp = tmp_path / "adp"
    s = load_settings(None, backend="mlx", mlx_adapter=adp)
    assert s.backend == "mlx"
    assert s.model == DEFAULT_MLX_MODEL
    assert s.mlx_adapter_path == adp

    s_custom = load_settings("mlx-community/Qwen3-4B-Instruct-2507-4bit", backend="mlx")
    assert s_custom.model == "mlx-community/Qwen3-4B-Instruct-2507-4bit"


async def test_openai_compat_captures_token_usage(respx_mock, settings):
    from koux.adapters.base import get_last_usage

    respx_mock.post(URL).respond(
        json={
            "choices": [{"message": {"content": "저장했어요"}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 48, "total_tokens": 1248},
        }
    )
    a = OpenAICompatAdapter(settings)
    out = await a.generate([{"role": "user", "content": "x"}], temperature=0.0, max_tokens=64)
    assert out == "저장했어요"
    assert a.last_usage == {"prompt_tokens": 1200, "completion_tokens": 48, "total_tokens": 1248}
    assert get_last_usage() == a.last_usage


async def test_mlx_captures_token_usage_when_tokenizer_encodes(monkeypatch, settings):
    import sys
    import types

    from koux.adapters.mlx import MlxAdapter

    class EncodingTokenizer:
        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
            return "hello world prompt"

        def encode(self, text):
            return text.split()

    fake_mlx = types.ModuleType("mlx_lm")
    fake_mlx.load = lambda model_id, adapter_path=None: ("M", EncodingTokenizer())
    fake_mlx.generate = lambda model, tokenizer, *, prompt, max_tokens, sampler, verbose=False: "a b c d"
    fake_su = types.ModuleType("mlx_lm.sample_utils")
    fake_su.make_sampler = lambda temp=0.0: None
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_su)

    adapter = MlxAdapter(settings.model_copy(update={"backend": "mlx", "model": "org/m"}))
    out = await adapter.generate([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=32)
    assert out == "a b c d"
    assert adapter.last_usage == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}


async def test_openai_compat_cached_tokens_and_warmup(respx_mock, settings):
    route = respx_mock.post(URL).respond(
        json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {
                "prompt_tokens": 2200,
                "completion_tokens": 12,
                "total_tokens": 2212,
                "prompt_tokens_details": {"cached_tokens": 1950},
            },
        }
    )
    a = OpenAICompatAdapter(settings)
    await a.generate([{"role": "user", "content": "x"}], temperature=0.0, max_tokens=16)
    assert a.last_usage["cached_tokens"] == 1950

    ok, sec = await a.warmup([{"role": "system", "content": "sys"}, {"role": "user", "content": "ok"}])
    assert ok and sec >= 0.0
    assert json.loads(route.calls[-1].request.content)["max_tokens"] == 1


async def test_mlx_prefix_kv_cache_reuses_common_prefix(monkeypatch, settings):
    import sys
    import types

    from koux.adapters.mlx import MlxAdapter

    class FakeKVCache:
        def __init__(self):
            self.offset = 0

    class FakeLRU:
        def __init__(self, max_size=8):
            self.entries = []

        def fetch_nearest_cache(self, model, tokens):
            for saved_tokens, saved_cache in reversed(self.entries):
                common = 0
                for a, b in zip(saved_tokens, tokens):
                    if a != b:
                        break
                    common += 1
                if common > 0:
                    c = FakeKVCache()
                    c.offset = common
                    return [c], tokens[common:]
            return None, tokens

        def insert_cache(self, model, tokens, cache):
            self.entries.append((list(tokens), cache))

    seen_prompts = []

    class IntTokenizer:
        bos_token = None

        def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
            return " ".join(m["content"] for m in messages)

        def encode(self, text, add_special_tokens=True):
            return [ord(ch) for ch in text]

    def fake_stream_generate(model, tokenizer, *, prompt, max_tokens, sampler, prompt_cache):
        seen_prompts.append(list(prompt))
        prompt_cache[0].offset += len(prompt) + 1
        yield types.SimpleNamespace(text="ok", token=999, generation_tokens=1)

    fake_mlx = types.ModuleType("mlx_lm")
    fake_mlx.load = lambda model_id, adapter_path=None: ("M", IntTokenizer())
    fake_mlx.generate = lambda *a, **kw: "fallback"
    fake_mlx.stream_generate = fake_stream_generate
    fake_su = types.ModuleType("mlx_lm.sample_utils")
    fake_su.make_sampler = lambda temp=0.0: None
    fake_models = types.ModuleType("mlx_lm.models")
    fake_cache_mod = types.ModuleType("mlx_lm.models.cache")
    fake_cache_mod.LRUPromptCache = FakeLRU
    fake_cache_mod.make_prompt_cache = lambda model: [FakeKVCache()]
    fake_cache_mod.can_trim_prompt_cache = lambda cache: True
    fake_cache_mod.trim_prompt_cache = lambda cache, n: cache

    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_su)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", fake_models)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", fake_cache_mod)

    adapter = MlxAdapter(settings.model_copy(update={"backend": "mlx", "model": "org/m"}))
    ok, _ = await adapter.warmup([{"role": "system", "content": "SYS_PROMPT"}, {"role": "user", "content": "ok"}])
    assert ok

    out = await adapter.generate(
        [{"role": "system", "content": "SYS_PROMPT"}, {"role": "user", "content": "hello"}],
        temperature=0.0,
        max_tokens=16,
    )
    assert out == "ok"
    # Second call reused "SYS_PROMPT " prefix (11 chars) and only prefilled "hello" (5 chars)
    assert adapter.last_usage["cached_tokens"] == len("SYS_PROMPT ")
    assert len(seen_prompts[-1]) == len("hello")

