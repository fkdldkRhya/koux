"""추론 백엔드 격리: ModelAdapter 인터페이스와 레지스트리."""

from abc import ABC, abstractmethod
from contextvars import ContextVar

from koux.config import Settings

_CALL_USAGE: ContextVar[dict[str, int] | None] = ContextVar("koux_call_usage", default=None)


def normalize_usage(raw: object) -> dict[str, int] | None:
    """Extract standard integer token counts (including cached prompt tokens) from a usage dict."""
    if not isinstance(raw, dict):
        return None
    out: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = raw.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
            out[k] = int(v)
    cached = raw.get("cached_tokens")
    if cached is None and isinstance(raw.get("prompt_tokens_details"), dict):
        cached = raw["prompt_tokens_details"].get("cached_tokens")
    if cached is None:
        cached = raw.get("cache_read_input_tokens")
    if isinstance(cached, (int, float)) and not isinstance(cached, bool) and cached >= 0:
        out["cached_tokens"] = int(cached)
    if "total_tokens" not in out and "prompt_tokens" in out and "completion_tokens" in out:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out or None


def reset_last_usage() -> None:
    _CALL_USAGE.set(None)


def set_last_usage(usage: dict[str, int] | None) -> None:
    _CALL_USAGE.set(dict(usage) if usage else None)


def get_last_usage() -> dict[str, int] | None:
    u = _CALL_USAGE.get()
    return dict(u) if u else None


class AdapterError(Exception):
    """모델 서버 연결 실패·타임아웃·5xx 등."""


class ModelAdapter(ABC):
    name: str
    last_usage: dict[str, int] | None = None

    @abstractmethod
    async def generate(
        self, messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str: ...

    @abstractmethod
    async def health(self) -> tuple[bool, str]: ...

    async def warmup(self, messages: list[dict] | None = None) -> tuple[bool, float]:
        """Optional startup warmup (load weights & prefill static system prompt KV cache)."""
        return False, 0.0

    async def close(self) -> None:
        return None


class AdapterRegistry:
    def __init__(self) -> None:
        self._classes: dict[str, type[ModelAdapter]] = {}

    def register(self, name: str, cls: type[ModelAdapter]) -> None:
        self._classes[name] = cls

    def create(self, name: str, settings: Settings) -> ModelAdapter:
        if name not in self._classes:
            raise KeyError(f"알 수 없는 백엔드: {name} (가능: {', '.join(self.names())})")
        return self._classes[name](settings)

    def names(self) -> list[str]:
        return sorted(self._classes)
