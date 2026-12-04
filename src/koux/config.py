"""환경변수(KOUX_*)와 ~/.koux/.env 기반 설정.

현재 디렉터리의 .env는 읽지 않는다: 훅은 편집 중인(신뢰할 수 없을 수도 있는) 저장소에서 실행되므로
그 저장소가 KOUX_SERVER_URL 등을 바꿔 코드 조각을 다른 곳으로 보내게 해서는 안 된다."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from koux.types import Tone

LogLevel = Literal["quiet", "info", "debug", "trace"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KOUX_", env_file=Path.home() / ".koux" / ".env", extra="ignore")

    # 추론 백엔드
    backend: str = "openai_compat"
    base_url: str = "http://localhost:11434/v1"
    model: str = "gemma3:12b"
    api_base_key: str | None = None
    temperature: float = 0.2
    seed: int | None = None  # 재현 측정용. 지원하는 서버(Ollama 등)에만 전달
    max_tokens: int = 2048
    request_timeout: float = 120.0

    # 파이프라인
    default_tone: Tone = Tone.FRIENDLY
    batch_size: int = 20
    max_repair: int = 2
    max_concurrency: int = 2
    glossary_path: Path | None = None

    # 서버 · 인증 · 제한
    host: str = "127.0.0.1"
    port: int = 8000
    api_keys: Annotated[list[str], NoDecode] = []
    rate_limit_per_min: int = 120
    max_items: int = 200
    max_chars: int = 500

    # 로그
    log_level: LogLevel = "info"
    log_file: Path | None = None

    # 훅
    server_url: str | None = None
    client_key: str | None = None
    hook_timeout: float = 60
    stop_wait: float = 60
    home: Path = Path.home() / ".koux"

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, v):
        if isinstance(v, str):
            return [k.strip() for k in v.split(",") if k.strip()]
        return v
