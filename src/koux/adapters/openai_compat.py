"""OpenAI 호환 /chat/completions 백엔드 (Ollama, mlx_lm.server, vLLM, 클라우드 API)."""

import re
import time

import httpx

from koux.adapters.base import AdapterError, ModelAdapter, normalize_usage, set_last_usage
from koux.config import Settings

_THINKING_MODEL_HINTS = ("qwen3", "qwen-3", "qwq")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _is_thinking_model(model: str) -> bool:
    low = model.lower()
    return any(h in low for h in _THINKING_MODEL_HINTS)


def is_external_url(url: str) -> bool:
    """이 기기·사내망(사설 IP, .local, 점 없는 호스트 이름) 밖의 주소인가."""
    import ipaddress
    from urllib.parse import urlsplit

    host = (urlsplit(url).hostname or "").lower()
    if not host or host == "localhost" or "." not in host and ":" not in host:
        return False
    if host.endswith((".local", ".internal", ".lan", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (ip.is_private or ip.is_loopback or ip.is_link_local)


EXTERNAL_REFUSED = ("외부 모델 주소({url})로는 문구를 보내지 않아요. 보내려면 ~/.koux/.env에 KOUX_ALLOW_EXTERNAL=true를 적으세요 "
                    "(게이트를 통과한 화면 문구와 프로젝트 규칙이 전송돼요. 코드는 전송되지 않아요).")


class OpenAICompatAdapter(ModelAdapter):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.base_url.rstrip("/")
        self.model = settings.model
        self.name = f"openai_compat:{self.model}"
        self._json_mode_ok = True
        self._reasoning_effort_ok = _is_thinking_model(self.model)
        self.last_usage: dict[str, int] | None = None
        headers = {"Authorization": f"Bearer {settings.api_base_key}"} if settings.api_base_key else {}
        self._client = httpx.AsyncClient(headers=headers, timeout=settings.request_timeout)

    async def generate(
        self, messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str:
        self.last_usage = None
        set_last_usage(None)
        if not self.settings.allow_external and is_external_url(self.base_url):
            raise AdapterError(EXTERNAL_REFUSED.format(url=self.base_url))
        body: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.settings.seed is not None:
            body["seed"] = self.settings.seed
        use_reasoning_off = self._reasoning_effort_ok
        if use_reasoning_off:
            body["reasoning_effort"] = "none"
        use_json = json_mode and self._json_mode_ok
        if use_json:
            body["response_format"] = {"type": "json_object"}
        try:
            r = await self._client.post(f"{self.base_url}/chat/completions", json=body)
            if use_reasoning_off and 400 <= r.status_code < 500:
                self._reasoning_effort_ok = False
                body.pop("reasoning_effort", None)
                r = await self._client.post(f"{self.base_url}/chat/completions", json=body)
            if use_json and 400 <= r.status_code < 500:
                self._json_mode_ok = False
                body.pop("response_format", None)
                r = await self._client.post(f"{self.base_url}/chat/completions", json=body)
        except httpx.HTTPError as e:
            raise AdapterError(f"{type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            raise AdapterError(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            payload = r.json()
            usage = normalize_usage(payload.get("usage"))
            self.last_usage = usage
            set_last_usage(usage)
            content = payload["choices"][0]["message"]["content"] or ""
            return _THINK_TAG_RE.sub("", content).strip()
        except (ValueError, KeyError, IndexError) as e:
            raise AdapterError(f"응답 형식 오류: {r.text[:200]}") from e

    async def warmup(self, messages: list[dict] | None = None) -> tuple[bool, float]:
        """Preload weights and prefill the static system prompt KV cache on Ollama/vLLM."""
        t0 = time.perf_counter()
        body: dict[str, object] = {
            "model": self.model,
            "messages": messages or [{"role": "user", "content": "ok"}],
            "temperature": 0.0,
            "max_tokens": 1,
        }
        if self._reasoning_effort_ok:
            body["reasoning_effort"] = "none"
        try:
            async with httpx.AsyncClient(headers=self._client.headers, timeout=self.settings.request_timeout) as c:
                r = await c.post(f"{self.base_url}/chat/completions", json=body)
                if self._reasoning_effort_ok and 400 <= r.status_code < 500:
                    self._reasoning_effort_ok = False
                    body.pop("reasoning_effort", None)
                    r = await c.post(f"{self.base_url}/chat/completions", json=body)
            return r.status_code < 400, time.perf_counter() - t0
        except httpx.HTTPError:
            return False, time.perf_counter() - t0

    async def health(self) -> tuple[bool, str]:
        try:
            # 별도 클라이언트: 기동 전 asyncio.run()에서 불려도 본 클라이언트를 다른 이벤트 루프에 묶지 않도록
            async with httpx.AsyncClient(headers=self._client.headers, timeout=5) as c:
                r = await c.get(f"{self.base_url}/models")
            r.raise_for_status()
            ids = [m.get("id") for m in (r.json().get("data") or [])]
        except (httpx.HTTPError, ValueError):
            return False, f"unreachable ({self.base_url}) — run: ollama serve"
        if self.model not in ids:
            return False, f"model not found: {self.model} — run: ollama pull {self.model}"
        return True, "connected"

    async def close(self) -> None:
        await self._client.aclose()
