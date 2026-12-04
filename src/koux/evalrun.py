"""평가셋 실행: 과교정·변수 보존·지연·정답 일치."""

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from koux.engine import Engine
from koux.types import ComponentType, CopyItem, ItemOutcome, Tone

# 스펙 §13 1단계 합격선
THRESHOLDS = {"placeholder_failures": 0, "parse_failure_rate": 0.02, "overcorrection_rate": 0.10, "latency_p95": 3.0}


@dataclass
class EvalRow:
    id: str
    text: str
    component_type: str
    tone: str
    expected: str | None
    polished: str
    changed: bool
    reason: str
    fallback_reason: str | None
    seconds: float


@dataclass
class EvalReport:
    rows: list[EvalRow] = field(default_factory=list)
    placeholder_failures: int = 0
    overcorrections: int = 0
    keep_total: int = 0
    parse_failures: int = 0
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    exact_match: int = 0
    expected_total: int = 0

    @property
    def overcorrection_rate(self) -> float:
        return self.overcorrections / self.keep_total if self.keep_total else 0.0

    @property
    def parse_failure_rate(self) -> float:
        return self.parse_failures / len(self.rows) if self.rows else 0.0


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


async def run_eval(engine: Engine, path: Path, tone_default: Tone) -> EvalReport:
    rep = EvalReport()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tone = Tone(r.get("tone") or tone_default)
        item = CopyItem(id=str(r["id"]), text=r["text"], component_type=ComponentType(r.get("component_type", "general")), context=r.get("context"))
        t = time.perf_counter()
        outcomes, _ = await engine.run([item], tone, tool="eval")
        o: ItemOutcome = outcomes[0]
        secs = time.perf_counter() - t
        exp = r.get("expected")
        rep.rows.append(EvalRow(item.id, item.text, item.component_type.value, tone.value, exp, o.polished, o.changed, o.reason, o.fallback_reason, secs))
        fb = o.fallback_reason or ""
        if fb.startswith("placeholder_mismatch"):
            rep.placeholder_failures += 1
        if fb.startswith(("bad_json", "missing_id")):
            rep.parse_failures += 1
        if exp is not None:
            rep.expected_total += 1
            if o.polished == exp:
                rep.exact_match += 1
            if exp == item.text:
                rep.keep_total += 1
                if o.changed:
                    rep.overcorrections += 1
    secs = [row.seconds for row in rep.rows]
    rep.latency_p50 = _pct(secs, 50)
    rep.latency_p95 = _pct(secs, 95)
    return rep
