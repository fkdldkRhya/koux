"""FastMCP 서버: 툴 3개 + 인증 + 요청 제한 미들웨어."""

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth import StaticTokenVerifier
from fastmcp.server.dependencies import get_access_token, get_http_request
from fastmcp.server.middleware import Middleware, MiddlewareContext

from koux import __version__
from koux.config import Settings
from koux.engine import Engine
from koux.server.auth import RateLimiter, client_id
from koux.types import AuditResult, ComponentType, CopyItem, PolishResult, Tone

INSTRUCTIONS = (
    "koux는 한국어 UI 카피(UX 라이팅) 검수기입니다. 화면에 들어가는 한국어 문자열(버튼, 모달, 토스트, 에러, 플레이스홀더, "
    "빈 상태, 라벨, 툴팁 등)을 작성하거나 수정했다면, 작업을 끝내기 전에 해당 문자열을 모아 audit_ui_copies를 호출하세요. "
    "각 항목에 component_type과 화면 문맥(context)을 함께 주면 더 정확합니다. 반환된 issues만 최소 diff로 코드에 반영하고, "
    "같은 문구를 참조하는 테스트·스냅샷·다른 로케일 파일도 함께 고치세요. 문구 하나만 다듬을 때는 polish_ui_copy를 씁니다."
)


MAX_OVERRIDES_BYTES = 16 * 1024


def _client() -> str:
    try:
        tok = get_access_token()
    except Exception:
        tok = None
    if tok and tok.client_id:
        return tok.client_id
    try:  # 인증 꺼짐: 원격 주소별로 제한 버킷을 나눈다
        req = get_http_request()
        return f"ip:{req.client.host}" if req.client else "anon"
    except Exception:
        return "stdio"


class RateLimitMiddleware(Middleware):
    def __init__(self, limiter: RateLimiter) -> None:
        self.limiter = limiter

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        wait = self.limiter.hit(_client())
        if wait is not None:
            raise ToolError(f"rate_limited: {wait:.0f}초 뒤 다시 시도하세요")
        return await call_next(context)


def check_limits(items: list[CopyItem], settings: Settings, overrides: dict | None = None) -> str | None:
    if overrides is not None:
        import json

        size = len(json.dumps(overrides, ensure_ascii=False).encode())
        if size > MAX_OVERRIDES_BYTES:
            return f"glossary_overrides가 너무 큽니다 ({size}B > {MAX_OVERRIDES_BYTES}B)"
    if len(items) > settings.max_items:
        return f"항목이 너무 많습니다 ({len(items)} > {settings.max_items})"
    for i in items:
        if len(i.text) > settings.max_chars:
            return f"문구가 너무 깁니다 (id {i.id}: {len(i.text)}자 > {settings.max_chars})"
    return None


def build_server(settings: Settings, engine: Engine) -> FastMCP:
    auth = None
    if settings.api_keys:
        auth = StaticTokenVerifier(tokens={k: {"client_id": client_id(k), "scopes": []} for k in settings.api_keys})
    limiter = RateLimiter(settings.rate_limit_per_min)
    mcp = FastMCP("koux", instructions=INSTRUCTIONS, version=__version__, auth=auth, middleware=[RateLimitMiddleware(limiter)])

    @mcp.tool
    async def polish_ui_copy(
        text: str,
        component_type: ComponentType = ComponentType.GENERAL,
        tone: Tone | None = None,
        context: str | None = None,
        glossary_overrides: dict | None = None,
        advise: bool = False,
        include_reason: bool | None = None,
    ) -> PolishResult:
        """한국어 UI 문구 하나를 컴포넌트 역할과 톤에 맞게 윤문한다. 이미 자연스러우면 changed=false."""
        err = check_limits([CopyItem(id="1", text=text)], settings, glossary_overrides)
        if err:
            raise ToolError(err)
        return await engine.polish(
            text,
            component_type,
            tone or settings.default_tone,
            context,
            overrides=glossary_overrides,
            client=_client(),
            advise=advise,
            include_reason=include_reason,
        )

    @mcp.tool
    async def audit_ui_copies(
        items: list[CopyItem],
        tone: Tone | None = None,
        glossary_overrides: dict | None = None,
        advise: bool = False,
        include_reason: bool | None = None,
    ) -> AuditResult:
        """여러 한국어 UI 문구를 한 번에 검수하고, 수정이 필요한 항목만 issues로 돌려준다."""
        err = check_limits(items, settings, glossary_overrides)
        if err:
            raise ToolError(err)
        return await engine.audit(
            items,
            tone or settings.default_tone,
            overrides=glossary_overrides,
            client=_client(),
            advise=advise,
            include_reason=include_reason,
        )

    @mcp.tool
    async def get_ux_guidelines() -> dict:
        """현재 적용 중인 톤·컴포넌트 규칙·예시 수와 활성 백엔드 정보를 돌려준다."""
        g = engine.glossary
        return {
            "version": __version__,
            "default_tone": settings.default_tone.value,
            "tones": {k: {"label": v.label, "description": v.description} for k, v in g.tones.items()},
            "components": {k: v.description for k, v in g.components.items()},
            "example_count": len(g.examples),
            "adapter": engine.adapter.name,
            "model": settings.model,
        }

    from koux.server.http_api import register_http_routes

    register_http_routes(mcp, engine, settings, limiter)
    return mcp
