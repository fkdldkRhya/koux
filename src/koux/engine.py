"""하네스 파이프라인: 정리 → 조립 → 호출 → 파싱 → 검증 → 자가수정 → 폴백 → 기록."""

import asyncio
import re
from difflib import SequenceMatcher
from typing import Protocol

from koux.adapters.base import AdapterError, ModelAdapter
from koux.config import Settings
from koux.glossary import Glossary, merge_glossary
from koux.jsonparse import extract_json
from koux.placeholders import placeholder_multiset, protect, restore
from koux.prompt import MaskedItem, build_messages, build_verify_messages
from koux.trace import Trace
from koux.types import AuditIssue, AuditResult, ComponentType, CopyItem, ItemOutcome, PolishResult, Tone

_HANGUL = re.compile(r"[가-힣]")
_SPACE = re.compile(r"\s+")
VERIFY_MAX_TOKENS = 96  # {"rules": {id: 번호}}만 받는다. 형식을 어기고 길게 쓰면 잘려서 실패 → 수정안 유지


def _squash(s: str) -> str:
    return _SPACE.sub("", s)


_PAREN = re.compile(r"\([^()]*[가-힣A-Za-z0-9][^()]*\)")
_QUOTED = re.compile(r"「([^」]+)」")
_NEGATION = re.compile(r"않|없|못하|못 |아니|불가|금지|말고|(?:^|\s)안\s")


def _info_dropped(original: str, polished: str) -> str | None:
    """수정안이 원문 정보를 지웠으면 그 조각: 괄호 설명 수가 줄거나, 「화면 이름」이 사라지거나, 부정이 통째로 빠짐."""
    if len(_PAREN.findall(polished)) < len(_PAREN.findall(original)):
        return _PAREN.findall(original)[-1]
    for name in _QUOTED.findall(original):
        if _squash(name) not in _squash(polished):
            return f"「{name}」"
    if _NEGATION.search(original) and not _NEGATION.search(polished):
        return _NEGATION.search(original).group().strip()
    return None


class RecorderLike(Protocol):
    def emit(self, trace: Trace, outcomes: list[ItemOutcome]) -> None: ...


class _Work:
    """항목 하나의 처리 상태."""

    def __init__(self, item: CopyItem) -> None:
        self.item = item
        lead = len(item.text) - len(item.text.lstrip())
        trail = len(item.text) - len(item.text.rstrip())
        self.prefix, self.suffix = item.text[:lead], item.text[len(item.text) - trail :] if trail else ""
        core = item.text.strip()
        self.masked, self.tokens = protect(core)
        self.outcome: ItemOutcome | None = None
        self.error: str | None = None

    def finish(self, polished_masked: str, changed: bool, reason: str, component: str | None) -> None:
        text = self.prefix + restore(polished_masked, self.tokens) + self.suffix
        self.outcome = ItemOutcome(
            id=self.item.id, original=self.item.text, polished=text if changed else self.item.text,
            changed=changed, reason=reason if changed else "", component_type=component,
        )

    def fallback(self, why: str) -> None:
        self.outcome = ItemOutcome(
            id=self.item.id, original=self.item.text, polished=self.item.text, changed=False,
            reason="", component_type=None, fallback_reason=why,
        )


class Engine:
    def __init__(self, adapter: ModelAdapter, glossary: Glossary, settings: Settings, recorder: RecorderLike | None = None) -> None:
        self.adapter = adapter
        self.glossary = glossary
        self.settings = settings
        self.recorder = recorder
        self._sem = asyncio.Semaphore(settings.max_concurrency)

    async def run(
        self, items: list[CopyItem], tone: Tone, *, overrides: dict | None = None, client: str = "local", tool: str = "audit",
        verify: bool | None = None,
    ) -> tuple[list[ItemOutcome], Trace]:
        trace = Trace(client=client, tool=tool)
        glossary = merge_glossary(self.glossary, overrides or {})
        with trace.step("normalize") as d:
            works = [_Work(i) for i in items]
            todo = []
            for w in works:
                if _HANGUL.search(w.item.text):
                    todo.append(w)
                else:
                    w.finish(w.masked, False, "", None)
            d.update(total=len(works), to_model=len(todo))
        bs = max(1, self.settings.batch_size)
        batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
        verify = self.settings.verify if verify is None else verify
        await asyncio.gather(*(self._run_batch(b, tone, glossary, trace, verify) for b in batches))
        outcomes = [w.outcome for w in works]
        with trace.step("record", changed=sum(o.changed for o in outcomes)):
            if self.recorder:
                self.recorder.emit(trace, outcomes)
        return outcomes, trace

    async def _run_batch(self, batch: list["_Work"], tone: Tone, glossary: Glossary, trace: Trace, verify: bool) -> None:
        await self._audit_batch(batch, tone, glossary, trace)
        if verify:
            await self._verify(batch, tone, glossary, trace)

    async def verify_edits(
        self, edits: list[tuple[CopyItem, str, str]], tone: Tone, *, overrides: dict | None = None, client: str = "local"
    ) -> list[str]:
        """이미 나온 수정안 (문구, 수정문, 이유)를 검증해 원문으로 되돌릴 id를 돌려준다. 훅이 검수를 다 끝낸 뒤 남는 시간에 쓴다."""
        trace = Trace(client=client, tool="verify")
        works = []
        for item, polished, reason in edits:
            w = _Work(item)
            w.outcome = ItemOutcome(id=item.id, original=item.text, polished=polished, changed=True, reason=reason)
            works.append(w)
        await self._verify(works, tone, merge_glossary(self.glossary, overrides or {}), trace)
        return [w.item.id for w in works if not w.outcome.changed]

    async def _verify(self, batch: list["_Work"], tone: Tone, glossary: Glossary, trace: Trace) -> None:
        """바뀐 문구만 다시 물어 취향 수정을 원문으로 되돌린다. 실패하면 수정안을 그대로 둔다(놓침 쪽으로 무너지지 않게)."""
        changed = [w for w in batch if w.outcome and w.outcome.changed]
        if not changed:
            return
        edits = [(MaskedItem(w.item.id, w.masked, w.item.component_type, w.item.context), protect(w.outcome.polished.strip())[0], w.outcome.reason or "") for w in changed]
        messages = build_verify_messages(edits, tone, glossary)
        try:
            async with self._sem:
                with trace.step("call", attempt="verify") as d:
                    raw = await self.adapter.generate(messages, temperature=self.settings.temperature, max_tokens=VERIFY_MAX_TOKENS, json_mode=True)
                    d["raw"] = raw
            data = extract_json(raw)
            rules = data.get("rules") if isinstance(data, dict) else None
            rules = {str(k): str(v).strip() for k, v in rules.items()} if isinstance(rules, dict) else {}
        except (AdapterError, ValueError):
            rules = {}
        reverted = []
        with trace.step("verify", rules=rules) as d:
            for w in changed:
                rule = rules.get(w.item.id)
                w.outcome.verify_rule = rule
                small = SequenceMatcher(None, w.item.text, w.outcome.polished).ratio() >= self.settings.verify_min_similarity
                avoid = glossary.project.avoid if glossary.project else {}
                fixes_avoid = any(bad in w.item.text and bad not in w.outcome.polished for bad in avoid)  # 금지어 교체는 고칠 이유
                if rule == "0" and small and not fixes_avoid:
                    proposed, component = w.outcome.polished, w.outcome.component_type
                    w.finish(w.masked, False, "", component)
                    w.outcome.verify_rule, w.outcome.proposed = rule, proposed
                    reverted.append(w.item.id)
            d["reverted"] = reverted

    async def _audit_batch(self, batch: list["_Work"], tone: Tone, glossary: Glossary, trace: Trace) -> None:
        pending = batch
        notes: dict[str, str] = {}
        for attempt in range(self.settings.max_repair + 1):
            if attempt > 0:
                trace.add("repair", attempt=attempt, ids=[w.item.id for w in pending], notes=dict(notes))
            masked = [MaskedItem(w.item.id, w.masked, w.item.component_type, w.item.context) for w in pending]
            with trace.step("assemble") as d:
                messages = build_messages(masked, tone, glossary, notes or None)
                d["messages"] = messages
            try:
                async with self._sem:
                    with trace.step("call", attempt=attempt) as d:
                        raw = await self.adapter.generate(
                            messages, temperature=self.settings.temperature,
                            max_tokens=self.settings.max_tokens, json_mode=True,
                        )
                        d["raw"] = raw
            except AdapterError as e:
                with trace.step("fallback", reason="model_unavailable", ids=[w.item.id for w in pending]):
                    for w in pending:
                        w.fallback(f"model_unavailable: {e}")
                return
            with trace.step("parse") as d:
                try:
                    data = extract_json(raw)
                    rows = data.get("items", []) if isinstance(data, dict) else data
                    if not isinstance(rows, list):
                        raise ValueError("items is not a list")
                    by_id = {str(r.get("id")): r for r in rows if isinstance(r, dict)}
                except ValueError:
                    by_id = None
                d["ok"] = by_id is not None
            with trace.step("validate") as d:
                notes, failed = {}, []
                terms = glossary.project.terms if glossary.project else []
                for w in pending:
                    err = self._validate(w, by_id, terms)
                    if err:
                        w.error = err
                        kind, _, detail = err.partition(": ")
                        notes[w.item.id] = (f"용어 '{detail}'를 바꾸지 말고 그대로 쓰세요." if kind == "term_dropped"
                                            else f"원문의 '{detail}' 정보를 빼지 말고 살려서 고치세요." if kind == "info_dropped" else _NOTE[kind])
                        failed.append(w)
                d["failed"] = {w.item.id: w.error for w in failed}
            pending = failed
            if not pending:
                return
        with trace.step("fallback", ids=[w.item.id for w in pending]):
            for w in pending:
                if (w.error or "").startswith(("term_dropped", "info_dropped")):  # 용어·정보를 지킬 수정안이 없으면 원문 유지: 검수한 결과다(미검수 아님)
                    w.finish(w.masked, False, "", None)
                else:
                    w.fallback(w.error or "unknown")

    @staticmethod
    def _validate(w: "_Work", by_id: dict | None, terms: list[str] = ()) -> str | None:
        if by_id is None:
            return "bad_json"
        row = by_id.get(w.item.id)
        if row is None:
            return "missing_id"
        polished = str(row.get("polished") or "").strip()
        component = row.get("component_type")
        # changed는 출력에서 빠졌다: 있으면 존중하고(false = 그대로), 없으면 polished가 원문과 다른지로 판단
        # 띄어쓰기만 다른 수정은 고칠 이유(번역투·컴포넌트·톤·모호함)가 아니다 → 그대로
        if row.get("changed") is False or _squash(polished) == _squash(w.masked):
            w.finish(w.masked, False, "", component)
            return None
        if not polished:
            return "empty"
        if placeholder_multiset(polished) != placeholder_multiset(w.masked):
            return f"placeholder_mismatch: {polished}"
        for t in terms:  # 원문에 있던 보호 용어가 빠지면 다시 요청 (띄어쓰기·조사 차이는 허용)
            if _squash(t) in _squash(w.masked) and _squash(t) not in _squash(polished):
                return f"term_dropped: {t}"
        if lost := _info_dropped(w.masked, polished):
            return f"info_dropped: {lost}"
        w.finish(polished, True, str(row.get("reason") or ""), component)
        return None

    async def audit(
        self, items: list[CopyItem], tone: Tone, *, overrides: dict | None = None, client: str = "local", verify: bool | None = None
    ) -> AuditResult:
        outcomes, trace = await self.run(items, tone, overrides=overrides, client=client, tool="audit", verify=verify)
        src = {i.id: i for i in items}
        issues = [
            AuditIssue(id=o.id, original=o.original, suggested=o.polished, reason=o.reason, file=src[o.id].file, line=src[o.id].line)
            for o in outcomes if o.changed
        ]
        failed = [o.id for o in outcomes if o.fallback_reason]
        return AuditResult(checked_count=len(items), issue_count=len(issues), issues=issues, request_id=trace.request_id, failed_ids=failed)

    async def polish(
        self, text: str, component_type: ComponentType, tone: Tone, context: str | None = None,
        *, overrides: dict | None = None, client: str = "local",
    ) -> PolishResult:
        item = CopyItem(id="1", text=text, component_type=component_type, context=context)
        outcomes, trace = await self.run([item], tone, overrides=overrides, client=client, tool="polish")
        o = outcomes[0]
        return PolishResult(
            original=text, polished=o.polished, changed=o.changed, reason=o.reason or (o.fallback_reason or ""),
            tone=tone, adapter=self.adapter.name, request_id=trace.request_id,
        )


_NOTE = {
    "bad_json": "JSON 형식이 아니었습니다. 지정한 JSON 객체 하나만 출력하세요.",
    "missing_id": "이 id가 답에 없었습니다. 모든 id를 포함하세요.",
    "empty": "polished가 비어 있었습니다.",
    "placeholder_mismatch": "자리표시자(⟦n⟧)가 누락되거나 바뀌었습니다. 원문의 자리표시자를 모두 그대로 남기세요.",
}
