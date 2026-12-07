"""훅 전용 일반 HTTP API. custom_route에는 FastMCP 인증이 안 걸리므로 직접 검사한다."""

import time

from fastmcp import FastMCP
from pydantic import BaseModel, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse

from koux.config import Settings
from koux.engine import Engine
from koux.server.auth import AuthError, KeyChecker, RateLimiter
from koux.types import ComponentType, CopyItem, Tone


MAX_BODY_BYTES = 1024 * 1024
HEALTH_TTL = 10.0


class AuditRequest(BaseModel):
    items: list[CopyItem]
    tone: Tone | None = None
    glossary_overrides: dict | None = None
    advise: bool = False
    include_reason: bool | None = None


class PolishRequest(BaseModel):
    text: str
    component_type: ComponentType = ComponentType.GENERAL
    tone: Tone | None = None
    context: str | None = None
    glossary_overrides: dict | None = None
    advise: bool = False
    include_reason: bool | None = None


def register_http_routes(mcp: FastMCP, engine: Engine, settings: Settings, limiter: RateLimiter) -> None:
    from koux.server.app import check_limits

    checker = KeyChecker(settings.api_keys)

    def _auth_and_limit(request: Request) -> tuple[str | None, JSONResponse | None]:
        try:
            client = checker.check(request.headers.get("authorization"))
        except AuthError as e:
            return None, JSONResponse({"error": str(e)}, status_code=401)
        if client == "anon" and request.client:
            client = f"ip:{request.client.host}"
        wait = limiter.hit(client)
        if wait is not None:
            return None, JSONResponse(
                {"error": "rate_limited"},
                status_code=429,
                headers={"Retry-After": str(max(1, round(wait)))},
            )
        return client, None

    @mcp.custom_route("/v1/audit", methods=["POST"])
    async def audit(request: Request) -> JSONResponse:
        client, err_resp = _auth_and_limit(request)
        if err_resp is not None:
            return err_resp
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse({"error": "body_too_large"}, status_code=413)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return JSONResponse({"error": "body_too_large"}, status_code=413)
        try:
            body = AuditRequest.model_validate_json(raw)
        except ValidationError as e:
            return JSONResponse({"error": "invalid_body", "detail": e.errors(include_url=False, include_input=False, include_context=False)[:5]}, status_code=400)
        err = check_limits(body.items, settings, body.glossary_overrides)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        result = await engine.audit(
            body.items,
            body.tone or settings.default_tone,
            overrides=body.glossary_overrides,
            client=client,
            advise=body.advise,
            include_reason=body.include_reason,
        )
        return JSONResponse(result.model_dump())

    @mcp.custom_route("/v1/polish", methods=["POST"])
    async def polish(request: Request) -> JSONResponse:
        client, err_resp = _auth_and_limit(request)
        if err_resp is not None:
            return err_resp
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return JSONResponse({"error": "body_too_large"}, status_code=413)
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return JSONResponse({"error": "body_too_large"}, status_code=413)
        try:
            body = PolishRequest.model_validate_json(raw)
        except ValidationError as e:
            return JSONResponse({"error": "invalid_body", "detail": e.errors(include_url=False, include_input=False, include_context=False)[:5]}, status_code=400)
        item = CopyItem(id="1", text=body.text, component_type=body.component_type, context=body.context)
        err = check_limits([item], settings, body.glossary_overrides)
        if err:
            return JSONResponse({"error": err}, status_code=400)
        result = await engine.polish(
            body.text,
            body.component_type,
            body.tone or settings.default_tone,
            body.context,
            overrides=body.glossary_overrides,
            client=client,
            advise=body.advise,
            include_reason=body.include_reason,
        )
        return JSONResponse(result.model_dump())

    def _gate_health_info() -> dict:
        from koux.gate_store import inspect_gate_bundle, resolve_gate_model

        gate_path, gate_source = resolve_gate_model(settings)
        if engine.gate is None:
            return {"active": False, "source": gate_source, "threshold": settings.gate_threshold}
        if gate_path is not None:
            info = inspect_gate_bundle(gate_path)
            if info["valid"]:
                name = gate_path.resolve().name if gate_path.exists() else gate_path.name
                return {
                    "active": True,
                    "source": gate_source,
                    "name": name,
                    "format": info["format"],
                    "size_mb": round(float(info["size_mb"]), 1),
                    "threshold": settings.gate_threshold,
                }
        return {"active": True, "source": gate_source, "name": "custom", "format": "onnx", "size_mb": None, "threshold": settings.gate_threshold}

    cache: dict = {"at": -1e9, "value": (False, "")}

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        if checker.enabled:
            try:
                checker.check(request.headers.get("authorization"))
            except AuthError:
                return JSONResponse({"status": "ok"})  # 인증 없으면 생존 여부만
        now = time.monotonic()
        if now - cache["at"] > HEALTH_TTL:  # 모델 서버 확인은 10초 캐시
            cache["value"], cache["at"] = await engine.adapter.health(), now
        ok, msg = cache["value"]
        return JSONResponse({
            "status": "ok",
            "backend": settings.backend,
            "model": settings.model,
            "connected": ok,
            "message": msg,
            "gate": _gate_health_info(),
        })
