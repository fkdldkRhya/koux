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


def summarize_trace(trace: Trace, adapter: str = "") -> "RunStats":
    from koux.types import RunStats, StepStat

    steps: list[StepStat] = []
    llm_calls = 0
    llm_ms = 0.0
    p_sum = cached_sum = c_sum = t_sum = 0
    has_p = has_cached = has_c = has_t = False
    cache_hits = 0
    gate_checked = 0
    gate_skipped = 0
    gate_threshold: float | None = None
    gate_score: float | None = None
    gate_route: str | None = None

    for s in trace.steps:
        if s.name == "cache":
            hits = int(s.data.get("hits", 0) or 0)
            cache_hits += hits
            if hits > 0:
                steps.append(StepStat(stage="cache", ms=round(s.ms, 1)))
        elif s.name == "gate":
            gate_checked += int(s.data.get("checked", 0) or 0)
            gate_skipped += int(s.data.get("skipped", 0) or 0)
            if s.data.get("threshold") is not None:
                gate_threshold = float(s.data["threshold"])
            scores = s.data.get("scores")
            if isinstance(scores, dict) and len(scores) == 1:
                gate_score = float(next(iter(scores.values())))
            to_model = int(s.data.get("to_model", 0) or 0)
            if gate_skipped > 0 and to_model == 0:
                gate_route = "skipped"
            elif s.data.get("l3_hits"):
                gate_route = "layer3"
            elif s.data.get("avoid_hits"):
                gate_route = "avoid"
            elif s.data.get("contract_hits"):
                gate_route = "contract"
            elif s.data.get("gate_hits"):
                gate_route = "encoder"
            steps.append(StepStat(stage="gate", ms=round(s.ms, 1)))
        elif s.name == "call":
            attempt = s.data.get("attempt", 0)
            if attempt == 0:
                stage = "polish"
            elif isinstance(attempt, int) and attempt > 0:
                stage = f"repair#{attempt}"
            else:
                stage = str(attempt)
            llm_calls += 1
            llm_ms += s.ms
            usage = s.data.get("usage") if isinstance(s.data.get("usage"), dict) else None
            pt = usage.get("prompt_tokens") if usage else None
            kt = usage.get("cached_tokens") if usage else None
            ct = usage.get("completion_tokens") if usage else None
            tt = usage.get("total_tokens") if usage else None
            if isinstance(pt, int):
                p_sum += pt
                has_p = True
            if isinstance(kt, int):
                cached_sum += kt
                has_cached = True
            if isinstance(ct, int):
                c_sum += ct
                has_c = True
            if isinstance(tt, int):
                t_sum += tt
                has_t = True
            steps.append(
                StepStat(
                    stage=stage,
                    ms=round(s.ms, 1),
                    prompt_tokens=pt if isinstance(pt, int) else None,
                    cached_tokens=kt if isinstance(kt, int) else None,
                    completion_tokens=ct if isinstance(ct, int) else None,
                    total_tokens=tt if isinstance(tt, int) else None,
                )
            )

    prompt_tokens = p_sum if has_p else None
    cached_tokens = cached_sum if (has_cached and cached_sum > 0) else None
    completion_tokens = c_sum if has_c else None
    total_tokens = t_sum if has_t else ((p_sum + c_sum) if (has_p and has_c) else None)
    tokens_per_sec = (
        round(completion_tokens / (llm_ms / 1000.0), 1)
        if completion_tokens is not None and completion_tokens > 0 and llm_ms > 0
        else None
    )
    return RunStats(
        adapter=adapter,
        elapsed_ms=round(trace.total_ms, 1),
        llm_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        tokens_per_sec=tokens_per_sec,
        cache_hits=cache_hits,
        gate_checked=gate_checked,
        gate_skipped=gate_skipped,
        gate_threshold=gate_threshold,
        gate_score=gate_score,
        gate_route=gate_route,
        steps=steps,
    )
