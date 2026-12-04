"""훅 전용 일반 HTTP API. custom_route에는 FastMCP 인증이 안 걸리므로 직접 검사한다."""

from fastmcp import FastMCP
from pydantic import BaseModel, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from koux.config import Settings
from koux.engine import Engine
from koux.server.auth import AuthError, KeyChecker, RateLimiter
from koux.types import CopyItem, Tone


class AuditRequest(BaseModel):
    items: list[CopyItem]
    tone: Tone | None = None
    glossary_overrides: dict | None = None


def register_http_routes(mcp: FastMCP, engine: Engine, settings: Settings, limiter: RateLimiter) -> None:
    from koux.server.app import check_limits

    checker = KeyChecker(settings.api_keys)

    @mcp.custom_route("/v1/audit", methods=["POST"])
    async def audit(request: Request) -> JSONResponse:
        try:
            client = checker.check(request.headers.get("authorization"))
        except AuthError as e:
            return JSONResponse({"error": str(e)}, status_code=401)
        if client == "anon" and request.client:
            client = f"ip:{request.client.host}"
        wait = limiter.hit(client)
        if wait is not None:
            return JSONResponse({"error": "rate_limited"}, status_code=429, headers={"Retry-After": str(max(1, round(wait)))})
        try:
            body = AuditRequest.model_validate_json(await request.body())
        except ValidationError as e:
            return JSONResponse({"error": "invalid_body", "detail": e.errors(include_url=False, include_input=False, include_context=False)[:5]}, status_code=400)
        err = check_limits(body.items, settings)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        result = await engine.audit(body.items, body.tone or settings.default_tone, overrides=body.glossary_overrides, client=client)
        return JSONResponse(result.model_dump())

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        ok, msg = await engine.adapter.health()
        return JSONResponse({"status": "ok", "model": settings.model, "connected": ok, "message": msg})
