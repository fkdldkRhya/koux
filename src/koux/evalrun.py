"""평가셋 실행: 과교정·변수 보존·지연·정답 일치."""

import json
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from koux.engine import Engine
from koux.types import ComponentType, CopyItem, ItemOutcome, Tone

# 합격선: docs/superpowers/specs/2026-12-04-batch-reliability-goals.md (G2~G6)
THRESHOLDS = {
    "placeholder_failures": 0, "parse_failure_rate": 0.02, "overcorrection_rate": 0.10, "recall": 0.85,
    "unreviewed": 0, "call_p95": 30.0, "seconds_per_item": 4.0,
}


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
    label: str | None = None  # keep | change | None(정답 없음)
    run: int = 0
    verify_rule: str | None = None


@dataclass
class EvalReport:
    rows: list[EvalRow] = field(default_factory=list)
    placeholder_failures: int = 0
    overcorrections: int = 0
    keep_total: int = 0
    recalled: int = 0
    change_total: int = 0
    parse_failures: int = 0
    unreviewed: int = 0
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    exact_match: int = 0
    expected_total: int = 0
    call_seconds: list[float] = field(default_factory=list)
    seconds_per_item: float = 0.0
    flips: list[str] = field(default_factory=list)

    @property
    def overcorrection_rate(self) -> float:
        return self.overcorrections / self.keep_total if self.keep_total else 0.0

    @property
    def recall(self) -> float:
        return self.recalled / self.change_total if self.change_total else 1.0

    @property
    def parse_failure_rate(self) -> float:
        return self.parse_failures / len(self.rows) if self.rows else 0.0

    @property
    def call_p50(self) -> float:
        return _pct(self.call_seconds, 50)

    @property
    def call_p95(self) -> float:
        return _pct(self.call_seconds, 95)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(p) - 1]


def _label(r: dict) -> str | None:
    if r.get("label"):
        return r["label"]
    if r.get("expected") is None:
        return None
    return "keep" if r["expected"] == r["text"] else "change"


async def run_eval(
    engine: Engine, path: Path, tone_default: Tone, *, batch: int = 1, repeat: int = 1, auto_component: bool = False,
    shuffle: int | None = None,
) -> EvalReport:
    """평가셋을 톤별로 묶어 batch개씩 한 번에 보낸다. 엔진의 batch_size는 batch 이상이어야 한 호출로 나간다."""
    data = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    groups: dict[Tone, list[dict]] = {}
    for r in data:
        groups.setdefault(Tone(r.get("tone") or tone_default), []).append(r)
    if shuffle is not None:  # 파일 순서(유지 → 고칠)대로 자르면 배치 구성이 한쪽으로 쏠린다
        rng = random.Random(shuffle)
        for rs in groups.values():
            rng.shuffle(rs)
    rep = EvalReport()
    t_all = 0.0
    seen: dict[str, set[bool]] = {}
    for run in range(repeat):
        for tone, rs in groups.items():
            for k in range(0, len(rs), max(1, batch)):
                chunk = rs[k : k + max(1, batch)]
                items = [
                    CopyItem(id=str(r["id"]), text=r["text"], context=r.get("context"), identifier=r.get("identifier"),
                             component_type=ComponentType.AUTO if auto_component else ComponentType(r.get("component_type", "general")))
                    for r in chunk
                ]
                t = time.perf_counter()
                outcomes, trace = await engine.run(items, tone, tool="eval")
                secs = time.perf_counter() - t
                t_all += secs
                rep.call_seconds += [s.ms / 1000 for s in trace.steps if s.name == "call"]
                for r, item, o in zip(chunk, items, outcomes):
                    _score(rep, r, item, o, tone, secs / len(chunk), run)
                    seen.setdefault(item.id, set()).add(o.changed)
    per_item = [row.seconds for row in rep.rows]
    rep.latency_p50 = _pct(per_item, 50)
    rep.latency_p95 = _pct(per_item, 95)
    rep.seconds_per_item = t_all / len(rep.rows) if rep.rows else 0.0
    rep.flips = [i for i, v in seen.items() if len(v) > 1]
    return rep


def _score(rep: EvalReport, r: dict, item: CopyItem, o: ItemOutcome, tone: Tone, secs: float, run: int) -> None:
    exp, label = r.get("expected"), _label(r)
    rep.rows.append(EvalRow(item.id, item.text, r.get("component_type", "general"), tone.value, exp, o.polished, o.changed,
                            o.reason, o.fallback_reason, secs, label, run, o.verify_rule))
    fb = o.fallback_reason or ""
    if fb:
        rep.unreviewed += 1
    if fb.startswith("placeholder_mismatch"):
        rep.placeholder_failures += 1
    if fb.startswith(("bad_json", "missing_id")):
        rep.parse_failures += 1
    if exp is not None:
        rep.expected_total += 1
        rep.exact_match += o.polished == exp
    if label == "keep":
        rep.keep_total += 1
        rep.overcorrections += o.changed
    elif label == "change":
        rep.change_total += 1
        rep.recalled += o.changed
