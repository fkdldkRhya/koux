"""요청 단위 단계 기록."""

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StepRecord:
    name: str
    ms: float
    data: dict = field(default_factory=dict)


class Trace:
    def __init__(self, request_id: str | None = None, client: str = "local", tool: str = "audit") -> None:
        self.request_id = request_id or uuid.uuid4().hex[:12]
        self.client = client
        self.tool = tool
        self.steps: list[StepRecord] = []
        self._t0 = time.perf_counter()
        self.ts = time.time()

    @contextmanager
    def step(self, name: str, **data):
        rec = StepRecord(name, 0.0, dict(data))
        t = time.perf_counter()
        try:
            yield rec.data
        finally:
            rec.ms = (time.perf_counter() - t) * 1000
            self.steps.append(rec)

    def add(self, name: str, **data) -> None:
        self.steps.append(StepRecord(name, 0.0, dict(data)))

    @property
    def total_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000
