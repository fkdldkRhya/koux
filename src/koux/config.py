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
    mlx_adapter_path: Path | None = None  # backend="mlx"일 때 적용할 로컬 LoRA 어댑터 디렉터리
    api_base_key: str | None = None
    allow_external: bool = False  # base_url이 이 기기·사내망 밖이면 이 값이 true일 때만 문구를 보낸다
    temperature: float = 0.0  # 같은 문구는 같은 판정: 종료 게이트 재검수 때 판정이 뒤집히지 않게
    seed: int | None = None  # 재현 측정용. 지원하는 서버(Ollama 등)에만 전달
    max_tokens: int = 2048
    request_timeout: float = 60.0  # LLM 호출 1번. 배치(5개 × 약 4초)의 두 배 이상 여유

    # 파이프라인
    default_tone: Tone = Tone.FRIENDLY
    batch_size: int = 5  # 출력 디코딩이 지연을 좌우: 작게 나눠 배치마다 결과를 저장
    max_repair: int = 2
    verify: bool = True  # 바뀐 문구만 한 번 더 확인해 취향 수정(과교정)을 되돌린다
    verify_min_similarity: float = 0.8  # 원문과 이만큼 이상 비슷한(작은) 수정만 되돌린다. 1 초과면 기록만
    profile_fp: float = 0.12  # 판정 모델의 기본 과교정률 추정치. 프로필 품질 점수 보정에 쓴다
    profile_sample: int = 40  # 프로필 품질 판정에 쓸 표본 수
    max_concurrency: int = 2
    glossary_path: Path | None = None
    gate_enabled: bool = True  # False(KOUX_GATE_ENABLED=false)면 내장·설치된 게이트를 건너뛰고 LLM 직접 호출
    gate_model: Path | None = None  # 설정 시 Layer 4 인코더 게이트로 LLM 호출 전 사전 필터링
    gate_threshold: float = 0.70  # 게이트 확률 임계값 (Layer 3·금지어 미적중 시 이 값 이상만 LLM 호출)
    team_gate_threshold: float = 0.7  # 팀 탐지기 점수가 이 값 이상이면 일반 게이트를 건너뛴다 (실측: 양성 39% · 음성 3%)
    result_cache_size: int = 512  # 동일 문구·설정 조합 결과의 인메모리 LRU 캐시 크기 (0이면 비활성)
    include_reason: bool = True  # False(KOUX_INCLUDE_REASON=false)면 수정 이유(reason) 출력을 생략해 디코딩을 단축
    coalesce_wait_ms: int = 15  # 동시 요청 자동 마이크로배칭 대기창(ms, 0이면 비활성)
    coalesce_max_batch: int = 8  # 동시 요청 코얼레싱 시 한 번의 LLM 배치로 묶을 최대 항목 수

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
    hook_rewriter: Literal["agent", "local"] = "agent"  # agent: koux는 고칠 곳·팀 기준만 알려 주고 에이전트가 고친다(모델 호출 없음). local: 로컬/서버 모델이 수정안을 쓴다
    server_url: str | None = None
    client_key: str | None = None
    hook_timeout: float = 150  # 백그라운드 검수 작업 전체 기한(초). 종료 게이트(80초)보다 길게
    stop_wait: float = 80  # 종료 시 작업을 기다리는 최대 시간. 실제로는 종료 게이트 기한 안에서 끊긴다
    home: Path = Path.home() / ".koux"

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_keys(cls, v):
        if isinstance(v, str):
            return [k.strip() for k in v.split(",") if k.strip()]
        return v

    @field_validator("server_url", mode="before")
    @classmethod
    def _clean_server_url(cls, v):
        if isinstance(v, str):
            cleaned = normalize_server_url(v)
            return cleaned or None
        return v


_SERVER_SUFFIXES = ("/v1/audit", "/v1/polish", "/health", "/mcp")


def normalize_server_url(url: str) -> str:
    """Strip trailing slashes and known koux endpoint paths so base URL is always clean."""
    s = url.strip().rstrip("/")
    for suffix in _SERVER_SUFFIXES:
        if s.endswith(suffix):
            s = s[: -len(suffix)].rstrip("/")
            break
    return s
