"""추론 백엔드 격리: ModelAdapter 인터페이스와 레지스트리."""

from abc import ABC, abstractmethod

from koux.config import Settings


class AdapterError(Exception):
    """모델 서버 연결 실패·타임아웃·5xx 등."""


class ModelAdapter(ABC):
    name: str

    @abstractmethod
    async def generate(
        self, messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str: ...

    @abstractmethod
    async def health(self) -> tuple[bool, str]: ...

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
