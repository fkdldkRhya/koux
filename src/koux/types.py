"""koux 공용 타입."""

from enum import StrEnum

from pydantic import BaseModel


class ComponentType(StrEnum):
    BUTTON = "button"
    MODAL_TITLE = "modal_title"
    MODAL_BODY = "modal_body"
    TOAST = "toast"
    PLACEHOLDER = "placeholder"
    ERROR = "error"
    EMPTY_STATE = "empty_state"
    LABEL = "label"
    TOOLTIP = "tooltip"
    GENERAL = "general"
    API_DOC = "api_doc"  # OpenAPI/Swagger 요약·파라미터·필드 설명
    AUTO = "auto"  # 훅 경로: 모델이 문맥으로 추론


class Tone(StrEnum):
    FRIENDLY = "friendly"
    B2B = "b2b"
    FORMAL = "formal"


class CopyItem(BaseModel):
    id: str
    text: str
    component_type: ComponentType = ComponentType.GENERAL
    context: str | None = None
    identifier: str | None = None  # 키·파라미터·필드·태그 등 구조화 식별자
    file: str | None = None
    line: int | None = None


class ItemOutcome(BaseModel):
    id: str
    original: str
    polished: str
    changed: bool
    reason: str = ""
    component_type: str | None = None
    fallback_reason: str | None = None
    verify_rule: str | None = None  # 검증 패스가 매긴 원문 위반 기준(0 = 문제 없음)
    proposed: str | None = None  # 검증 패스가 되돌린 수정안
    advice: str | None = None  # 비즈니스 로직·도메인 맥락 기반 UX 개선 추천


class UxAdvice(BaseModel):
    id: str
    original: str
    term: str
    suggestion: str
    reason: str
    file: str | None = None
    line: int | None = None


class AuditIssue(BaseModel):
    id: str
    original: str
    suggested: str
    reason: str
    file: str | None = None
    line: int | None = None
    advice: str | None = None


class StepStat(BaseModel):
    stage: str
    ms: float
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class RunStats(BaseModel):
    adapter: str = ""
    elapsed_ms: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    tokens_per_sec: float | None = None
    cache_hits: int = 0
    gate_checked: int = 0
    gate_skipped: int = 0
    gate_threshold: float | None = None
    gate_score: float | None = None
    gate_route: str | None = None
    steps: list[StepStat] = []


class AuditResult(BaseModel):
    checked_count: int
    issue_count: int
    issues: list[AuditIssue]
    request_id: str
    failed_ids: list[str] = []  # 모델 장애·검증 실패로 검수하지 못한 항목 (원문 유지)
    advisories: list[UxAdvice] = []  # 자동 치환 외 비즈니스·도메인 맥락 UX 추천
    stats: RunStats | None = None


class PolishResult(BaseModel):
    original: str
    polished: str
    changed: bool
    reason: str
    tone: Tone
    adapter: str
    request_id: str
    advice: str | None = None
    stats: RunStats | None = None
