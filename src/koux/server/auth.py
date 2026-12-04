"""단순 API 키 검사(KOUX_API_KEYS)와 키별 토큰 버킷 제한."""

import hashlib
import hmac
import threading
import time
from collections.abc import Callable


class AuthError(Exception):
    pass


def client_id(key: str) -> str:
    """로그·제한용 ID: 앞 4자리 + 전체 키 해시 6자리 (같은 접두사 키끼리 충돌 방지)."""
    return f"{key[:4]}·{hashlib.sha256(key.encode()).hexdigest()[:6]}"


class KeyChecker:
    def __init__(self, keys: list[str]) -> None:
        self.keys = [k for k in keys if k]

    @property
    def enabled(self) -> bool:
        return bool(self.keys)

    def check(self, authorization: str | None) -> str:
        if not self.enabled:
            return "anon"
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthError("Authorization: Bearer <키> 헤더가 필요합니다")
        token = authorization[len("Bearer ") :].strip()
        ok = None
        for k in self.keys:  # 모든 키와 상수 시간 비교
            if hmac.compare_digest(token.encode(), k.encode()):
                ok = k
        if not ok:
            raise AuthError("유효하지 않은 키입니다")
        return client_id(ok)


class RateLimiter:
    def __init__(self, per_min: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.capacity = float(per_min)
        self.rate = per_min / 60.0
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def hit(self, client: str) -> float | None:
        """허용이면 None, 초과면 재시도까지 남은 초."""
        if self.capacity <= 0:
            return None
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[client] = (tokens - 1, now)
                return None
            self._buckets[client] = (tokens, now)
            return (1 - tokens) / self.rate
