"""하네스 파이프라인: 정리 → 조립 → 호출 → 파싱 → 검증 → 자가수정 → 폴백 → 기록."""

import asyncio
import hashlib
import json
import re
from collections import OrderedDict
from difflib import SequenceMatcher
from typing import Protocol

from koux.adapters.base import AdapterError, ModelAdapter, get_last_usage, reset_last_usage
from koux.config import Settings
from koux.gate import CopyGate, detect_gate_bypass
from koux.glossary import Glossary, merge_glossary
from koux.jsonparse import extract_json
from koux.naturalness import detect_awkward, detect_ux_advisories, format_hint
from koux.placeholders import placeholder_multiset, protect, restore
from koux.prompt import MaskedItem, _prefers_sentence, _system, build_advise_messages, build_messages, build_verify_messages
from koux.trace import StepRecord, Trace, summarize_trace
from koux.types import AuditIssue, AuditResult, ComponentType, CopyItem, ItemOutcome, PolishResult, Tone, UxAdvice

_HANGUL = re.compile(r"[가-힣]")
_SPACE = re.compile(r"\s+")
VERIFY_MAX_TOKENS = 96  # {"rules": {id: 번호}}만 받는다. 형식을 어기고 길게 쓰면 잘려서 실패 → 수정안 유지


def _squash(s: str) -> str:
    return _SPACE.sub("", s)


_JOSA_BATCHIM = {"이": True, "을": True, "은": True, "가": False, "를": False, "는": False}
_TOPIC_SUBJ = frozenset({"이", "가", "은", "는"})


def _strip_valid_josa(word: str) -> tuple[str, str | None, bool]:
    """끝 조사(이/가/은/는/을/를)를 떼고 (어간, 조사, 원문 받침 호응 여부)를 돌려준다."""
    if len(word) >= 3 and word[-1] in _JOSA_BATCHIM and "가" <= word[-2] <= "힣":
        has_batchim = (ord(word[-2]) - 0xAC00) % 28 != 0
        return word[:-1], word[-1], (has_batchim == _JOSA_BATCHIM[word[-1]])
    return word, None, True


def _particle_only_edit(original: str, polished: str) -> bool:
    """받침이 이미 맞는 조사(이/가↔은/는 취향 교체 또는 조사 생략·추가)만 바꾼 수정인지.

    이/가↔을/를 같은 격 변경은 문법 교정이므로 억제하지 않는다.
    """
    a, b = original.split(), polished.split()
    if len(a) != len(b) or not a:
        return False
    diff = 0
    for wa, wb in zip(a, b):
        if wa == wb:
            continue
        diff += 1
        sa, ja, ok_a = _strip_valid_josa(wa)
        sb, jb, _ = _strip_valid_josa(wb)
        if not ok_a:  # 원문 받침 호응이 틀렸으면 정당한 교정이다
            return False
        if sa == wb or wa == sb:  # 조사 생략·추가
            continue
        if sa == sb and ja in _TOPIC_SUBJ and jb in _TOPIC_SUBJ:  # 이/가 ↔ 은/는 취향 교체만 억제
            continue
        return False
    return diff > 0


_PAREN = re.compile(r"\(([^()]*[가-힣A-Za-z0-9][^()]*)\)")
_QUOTED = re.compile(r"「([^」]+)」|『([^』]+)』|〈([^〉]+)〉|《([^》]+)》|«([^»]+)»|‹([^›]+)›")
_NEGATION_ORIG = re.compile(r"않|없|못하|못해|못 |아니|불가|금지|말고|(?:^|\s)안\s")
_NEGATION_POL = re.compile(r"않|없|못하|못해|못 |아니|불가|금지|말고|(?:^|\s)안\s|미등록|미입력|미포함|제외")
_CODE_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z]{1,4}\d[A-Z0-9_-]*|\d+[A-Za-z]+|[A-Z]{2,}[A-Z0-9_-]*)(?![A-Za-z0-9])")
_TECH_CODE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z]{2,}/[A-Z]{2,}|[A-Z]{2,}_[A-Z0-9_]+)(?![A-Za-z0-9])")
_PROPER_EN = re.compile(r"(?<![A-Za-z0-9_])([A-Z][a-z]{2,}(?:[A-Z][a-z0-9]+)*)(?![A-Za-z0-9_])")
_GENERIC_EN = frozenset({
    "Error", "Success", "Cancel", "Save", "File", "User", "Admin", "Server", "System",
    "Email", "Password", "Button", "Page", "List", "Item", "Data", "Status", "Result",
    "Message", "Warning", "Notice", "Alert", "Modal", "Toast", "Label", "Setting", "Settings",
    "Profile", "Account", "Login", "Logout", "Search", "Filter", "Update", "Create", "Delete",
    "Input", "Output", "Check", "Confirm", "Close", "Open", "Next", "Back", "Start", "Stop",
    "Loading", "Required", "Optional", "True", "False", "Null", "None", "String", "Number",
    "Boolean", "Array", "Object", "Date", "Time", "Type", "Name", "Value", "Title", "Description",
})
_KO_WORD = re.compile(r"[가-힣]{2,}")
_KO_PARTICLE = re.compile(r"(?:으로|에서|에게|까지|부터|이나|이랑|으면|면|을|를|이|가|은|는|에|의|로|와|과|도|만)$")
_SCOPE_PAREN = re.compile(r"^(?:통째로|한꺼번에|전체|일괄|모두)$")
_SCOPE_MARKER = re.compile(r"전체|일괄|통째|모두|교체|덮어|갱신|한\s*번에")
_COND_ORIG = re.compile(r"비우면|비워\s*두면|코드가\s*없으면|값이\s*없으면|없으면|생략\s*시|미등록\s*시")
_COND_POL = re.compile(r"없|비우|비워|빈\s|생략|미등록|미입력|기본|아니면|않으면|경우")
_LIMITER_ONLY = re.compile(r"([가-힣]{2,}만)(?=\s|$|[,.!?])")
_LIMITER_POL = re.compile(r"만(?=\s|$|[,.!?])|전용|한정|국한|뿐")
_LIMITER_STOP = frozenset({"하지만", "그러나", "다만", "그만", "얼마만", "조금만", "잠시만", "천만", "백만", "십만"})
_PAREN_STOP = frozenset({"있음", "없음", "없으면", "있으면", "글자", "칸", "경우", "사용", "그대로", "표시"})
_SPACED_MIDDOT = re.compile(r"\s+·\s+")
_SENTENCE_END = re.compile(r"(?:습니다|니다|해요|세요|어요|아요)[.!?]?$")
_NOMINAL_END = re.compile(r"(?:없음|불가|가능|됨|함)[.!?]?$")
_TRUE_TRANSLATIONESE = re.compile(r"당신의|귀하의|에 의해|에 대한|하는 데 사용|제공되었|수행되었|처리되었|완료되었|될 수 없|될 수 있|존재하지")
_ID_TYPE_TAG = re.compile(r"\(\s*(?:boolean|number|integer|string|array|object|null|enum)\s*\)", re.IGNORECASE)
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "이름": ("이름", "명", "라벨", "명칭"),
    "시각": ("시각", "시간", "일시"),
    "쉼표": ("쉼표", "콤마", ","),
    "비우": ("비우", "비워", "생략", "빈"),
    "통합검색": ("통합검색", "전체필드", "전체검색"),
}


def _ko_stems(text: str) -> set[str]:
    out: set[str] = set()
    for w in _KO_WORD.findall(text):
        stem = _KO_PARTICLE.sub("", w)
        out.add(stem if len(stem) >= 2 else w)
    return out


def _stem_present(stem: str, squashed_polished: str) -> bool:
    for cand in _SYNONYMS.get(stem, (stem,)):
        if cand in squashed_polished:
            return True
    return False


def _stem_count(stem: str, squashed_text: str) -> int:
    return sum(squashed_text.count(cand) for cand in _SYNONYMS.get(stem, (stem,)))


def _quoted_inners(text: str) -> list[str]:
    out: list[str] = []
    for m in _QUOTED.finditer(text):
        inner = next((g for g in m.groups() if g is not None), "").strip()
        if inner:
            out.append(inner)
    return out


def _info_dropped(original: str, polished: str) -> str | None:
    """수정안이 원문 핵심 정보를 지웠으면 그 조각을 돌려준다.

    괄호 안 코드 토큰·범위 표지·내용어·짧은 수치/단위 괄호, 꺾쇠/낫표 안 이름,
    영문 고유명사, 부정, 대체 조건, 범위 한정어('~만'), 열거 항목 보존을 함께 확인한다.
    """
    orig_sq = _squash(original)
    pol_sq = _squash(polished)
    pol_sq_lower = pol_sq.lower()
    main_text = _PAREN.sub(" ", original)
    main_stems = _ko_stems(main_text)
    main_codes = {c.upper() for c in _CODE_TOKEN.findall(main_text)}
    orig_parens = _PAREN.findall(original)
    pol_parens = _PAREN.findall(polished)
    pol_parens_sq = _squash(" ".join(pol_parens))

    for m in _PAREN.finditer(original):
        inner = m.group(1).strip()
        paren = m.group(0)
        # 1) 괄호 안 식별 코드((B03), (CSV) 등) 보존
        codes = _CODE_TOKEN.findall(inner)
        for code in codes:
            if code.upper() not in main_codes and code.upper() not in pol_sq.upper():
                return paren
        # 2) 범위/일괄 부사 괄호((통째로), (전체) 등)는 본문에 전체·일괄·교체 표지로 녹이면 통과
        if _SCOPE_PAREN.match(inner):
            if not _SCOPE_MARKER.search(polished):
                return paren
            continue
        # 3) 설명 괄호: 본문에 없던 고유 내용어 절반 이상이 살아 있어야 한다
        inner_stems = _ko_stems(inner)
        extra = {s for s in (inner_stems - main_stems) if s not in _PAREN_STOP}
        if extra:
            kept = sum(1 for s in extra if _stem_present(s, pol_sq))
            if kept < max(1, (len(extra) + 1) // 2):
                return paren
        elif not codes:
            non_stop = {s for s in inner_stems if s not in _PAREN_STOP}
            if non_stop:
                # 본문에도 나온 도메인 단어((금액 칸)의 '금액')가 괄호 해제·치환 과정에서 빠지는 것을 방지
                if (not pol_parens or not any(_stem_present(s, pol_parens_sq) for s in non_stop)) and all(_stem_count(s, pol_sq) < _stem_count(s, orig_sq) for s in non_stop):
                    return paren
            else:
                # 숫자·단위·약어·짧은 예시((3개), (10분), (원), (v2), (예: abc))처럼 어간이 안 뽑히는 괄호 보호
                inner_sq = _squash(inner).lower()
                if (not inner_stems or len(pol_parens) < len(orig_parens)) and inner_sq not in pol_sq_lower:
                    return paren

    pol_quoted = {_squash(q) for q in _quoted_inners(polished)}
    for name in _quoted_inners(original):
        sq = _squash(name)
        if (pol_quoted and sq not in pol_quoted) or (not pol_quoted and sq not in pol_sq):
            return name
    for m in _PROPER_EN.finditer(original):
        word = m.group(1)
        if word not in _GENERIC_EN and word.lower() not in pol_sq_lower:
            return word
    for m in _TECH_CODE.finditer(original):
        code = m.group(0)
        if code.upper() not in pol_sq.upper():
            return code
    if _NEGATION_ORIG.search(original) and not _NEGATION_POL.search(polished):
        return _NEGATION_ORIG.search(original).group().strip()
    if m := _COND_ORIG.search(original):
        if not _COND_POL.search(polished):
            return m.group().strip()
    for m in _LIMITER_ONLY.finditer(original):
        tok = m.group(1)
        if tok not in _LIMITER_STOP and not _LIMITER_POL.search(polished):
            return tok
    if "통째로" in main_text and not _SCOPE_MARKER.search(polished):
        return "통째로"
    middot_parts = [p.strip() for p in _SPACED_MIDDOT.split(original) if p.strip()]
    if len(middot_parts) >= 3 and sum(1 for p in middot_parts if len(p.split()) >= 2) >= 2:
        # AI체 ' · '를 쉼표·문장 분리로 푸는 것은 허용하되, 열거 항목 자체가 통째로 사라지는 것은 차단
        part_stem_sets = [{s for s in _ko_stems(p) if s not in _PAREN_STOP} for p in middot_parts]
        for idx, (part, stems) in enumerate(zip(middot_parts, part_stem_sets)):
            others = set().union(*(s for j, s in enumerate(part_stem_sets) if j != idx))
            check = (stems - others) or stems
            if check and not any(_stem_present(s, pol_sq) for s in check):
                return part
    return None


def _concept_conflated(original: str, polished: str, pairs: list[list[str]]) -> tuple[str, str] | None:
    """혼동 금지 개념 쌍(예: 적용↔저장)을 서로 바꿔치기했는지 검사한다."""
    orig_sq, pol_sq = _squash(original), _squash(polished)
    for pair in pairs:
        if len(pair) != 2:
            continue
        a, b = pair[0], pair[1]
        a_sq, b_sq = _squash(a), _squash(b)
        if a_sq in orig_sq and b_sq not in orig_sq and a_sq not in pol_sq and b_sq in pol_sq:
            return a, b
        if b_sq in orig_sq and a_sq not in orig_sq and b_sq not in pol_sq and a_sq in pol_sq:
            return b, a
    return None


def _hallucinated_code(original: str, polished: str) -> str | None:
    """원문에 없던 괄호 코드 토큰((B03) 등)을 수정안이 임의로 덧붙였는지 검사한다."""
    orig_upper = _squash(original).upper()
    for m in _PAREN.finditer(polished):
        for code in _CODE_TOKEN.findall(m.group(1)):
            if code.upper() not in orig_upper:
                return m.group(0)
    return None


def _leaked_identifier(original: str, polished: str, identifier: str | None) -> str | None:
    """참고용 identifier 이름이나 타입 표기((number)/(boolean) 등)가 수정문에 직접 누출됐는지 검사한다."""
    if not identifier:
        return None
    orig_lower = original.lower()
    if m := _ID_TYPE_TAG.search(polished):
        tag = m.group(0)
        if tag.lower() not in orig_lower:
            return tag
    raw_name = _ID_TYPE_TAG.sub("", identifier).strip().split(".")[-1]
    if len(raw_name) >= 3 and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", raw_name):
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(raw_name)}(?![A-Za-z0-9_])")
        if pat.search(polished) and not pat.search(original):
            return raw_name
    return None


_CHOPPY_FRAGMENT = re.compile(r"^((?:[가-힣A-Za-z0-9]+\s+){0,2}[가-힣]+(?:됨|함|완료|없음|있음|불가|가능|중)\.)\s+\S")


def _choppy_fragment(original: str, polished: str) -> str | None:
    """줄표(—) 등을 마침표로 바꿔 '모두 준비됨. ...' 같은 뚝 끊긴 단문 조각을 만들었는지 검사한다."""
    m = _CHOPPY_FRAGMENT.match(polished.strip())
    if m and not _CHOPPY_FRAGMENT.match(original.strip()):
        return m.group(1)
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


class _CoalesceTicket:
    __slots__ = ("work", "trace", "future")

    def __init__(self, work: _Work, trace: Trace, future: asyncio.Future) -> None:
        self.work = work
        self.trace = trace
        self.future = future


class Engine:
    def __init__(
        self,
        adapter: ModelAdapter,
        glossary: Glossary,
        settings: Settings,
        recorder: RecorderLike | None = None,
        gate: CopyGate | None = None,
        team_gate=None,
    ) -> None:
        self.adapter = adapter
        self.glossary = glossary
        self.settings = settings
        self.recorder = recorder
        self.gate = gate
        self.team_gate = team_gate  # 이 저장소 기록으로 학습한 탐지기(없을 수 있음)
        eff_conc = 1 if getattr(adapter, "serial", False) else max(1, settings.max_concurrency)
        self._sem = asyncio.Semaphore(eff_conc)
        self._cache_max = max(0, int(getattr(settings, "result_cache_size", 0) or 0))
        self._cache: OrderedDict[tuple, tuple[str, bool, str, str | None, str | None]] = OrderedDict()
        self._coalesce_wait_ms = max(0, int(getattr(settings, "coalesce_wait_ms", 0) or 0))
        self._coalesce_max_batch = max(1, int(getattr(settings, "coalesce_max_batch", 8) or 8), settings.batch_size)
        self._coalesce_loop: asyncio.AbstractEventLoop | None = None
        self._coalesce_queues: dict[tuple, list[_CoalesceTicket]] = {}
        self._coalesce_events: dict[tuple, asyncio.Event] = {}
        self._coalesce_flushers: dict[tuple, asyncio.Task] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def warmup_messages(self) -> list[dict]:
        """Minimal message payload sharing the exact static system prompt for KV cache warmup."""
        return [
            {"role": "system", "content": _system(self.glossary)},
            {"role": "user", "content": "ok"},
        ]

    @staticmethod
    def _glossary_fp(glossary: Glossary) -> str:
        p = glossary.project
        if p is None:
            return ""
        raw = json.dumps(
            {
                "product": p.product,
                "terms": list(p.terms),
                "avoid": sorted(p.avoid.items()),
                "concepts": sorted(p.concepts.items()),
                "guidance": list(p.guidance),
                "samples": list(p.samples),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=8).hexdigest()

    def _cache_key(
        self,
        item: CopyItem,
        tone: Tone,
        verify: bool,
        advise: bool,
        include_reason: bool,
        gate_thr: float | None,
        glossary_fp: str,
    ) -> tuple:
        return (
            item.text,
            item.component_type.value,
            item.context or "",
            item.identifier or "",
            tone.value,
            verify,
            advise,
            include_reason,
            gate_thr,
            glossary_fp,
        )

    def _ensure_coalesce_state(self) -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        if self._coalesce_loop is not loop:
            self._coalesce_loop = loop
            self._coalesce_queues = {}
            self._coalesce_events = {}
            self._coalesce_flushers = {}
        return loop

    async def _submit_coalesced(
        self,
        todo: list[_Work],
        tone: Tone,
        glossary: Glossary,
        glossary_fp: str,
        trace: Trace,
        verify: bool,
        include_reason: bool,
    ) -> None:
        loop = self._ensure_coalesce_state()
        bucket_key = (tone.value, verify, include_reason, glossary_fp)
        queue = self._coalesce_queues.setdefault(bucket_key, [])
        event = self._coalesce_events.setdefault(bucket_key, asyncio.Event())
        tickets = [_CoalesceTicket(w, trace, loop.create_future()) for w in todo]
        queue.extend(tickets)
        if len(queue) >= self._coalesce_max_batch:
            event.set()
        flusher = self._coalesce_flushers.get(bucket_key)
        if flusher is None or flusher.done():
            self._coalesce_flushers[bucket_key] = loop.create_task(
                self._flush_bucket(bucket_key, tone, glossary, verify, include_reason)
            )
        await asyncio.gather(*(t.future for t in tickets))

    async def _flush_bucket(
        self,
        bucket_key: tuple,
        tone: Tone,
        glossary: Glossary,
        verify: bool,
        include_reason: bool,
    ) -> None:
        queue = self._coalesce_queues.get(bucket_key)
        event = self._coalesce_events.get(bucket_key)
        if queue is None or event is None:
            return
        max_batch = self._coalesce_max_batch
        wait_s = self._coalesce_wait_ms / 1000.0
        try:
            while queue:
                # Idle server: short burst window so simultaneous requests coalesce.
                # Busy server: skip sleep and let requests pile up while waiting on self._sem.
                if wait_s > 0 and len(queue) < max_batch and not self._sem.locked():
                    event.clear()
                    try:
                        await asyncio.wait_for(event.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        pass
                async with self._sem:
                    if not queue:
                        break
                    batch_tickets = queue[:max_batch]
                    del queue[:max_batch]
                    try:
                        await self._execute_coalesced_batch(
                            batch_tickets, tone, glossary, verify, include_reason
                        )
                    except Exception as exc:  # pragma: no cover - defensive guard against hanging futures
                        for t in batch_tickets:
                            if t.work.outcome is None:
                                t.work.fallback(f"coalesce_error: {exc}")
                    finally:
                        for t in batch_tickets:
                            if not t.future.done():
                                t.future.set_result(None)
        finally:
            if self._coalesce_flushers.get(bucket_key) is asyncio.current_task():
                self._coalesce_flushers.pop(bucket_key, None)
            if queue:
                loop = asyncio.get_running_loop()
                self._coalesce_flushers[bucket_key] = loop.create_task(
                    self._flush_bucket(bucket_key, tone, glossary, verify, include_reason)
                )

    async def _execute_coalesced_batch(
        self,
        tickets: list[_CoalesceTicket],
        tone: Tone,
        glossary: Glossary,
        verify: bool,
        include_reason: bool,
    ) -> None:
        # Single-caller batch with no duplicate work: run directly on the caller's Trace with zero copying.
        caller_traces: list[Trace] = []
        seen_trace_ids: set[int] = set()
        for t in tickets:
            tid = id(t.trace)
            if tid not in seen_trace_ids:
                seen_trace_ids.add(tid)
                caller_traces.append(t.trace)

        if len(caller_traces) == 1:
            works = [t.work for t in tickets]
            await self._run_batch(
                works, tone, glossary, caller_traces[0], verify, include_reason=include_reason, acquire_sem=False
            )
            return

        # Deduplicate identical items across concurrent callers and avoid ID collisions.
        groups: OrderedDict[tuple, list[_CoalesceTicket]] = OrderedDict()
        for t in tickets:
            it = t.work.item
            dedup_key = (it.text, it.component_type.value, it.context or "", it.identifier or "")
            groups.setdefault(dedup_key, []).append(t)

        rep_works: list[_Work] = []
        rep_groups: list[list[_CoalesceTicket]] = []
        used_ids: set[str] = set()
        for idx, grp in enumerate(groups.values()):
            src_item = grp[0].work.item
            rep_id = src_item.id if src_item.id not in used_ids else f"c{idx}"
            while rep_id in used_ids:
                rep_id = f"c{idx}_{len(used_ids)}"
            used_ids.add(rep_id)
            rep_item = src_item if rep_id == src_item.id else src_item.model_copy(update={"id": rep_id})
            rep_works.append(_Work(rep_item))
            rep_groups.append(grp)

        batch_trace = Trace(client="coalesced", tool="batch")
        await self._run_batch(
            rep_works, tone, glossary, batch_trace, verify, include_reason=include_reason, acquire_sem=False
        )

        for rep, grp in zip(rep_works, rep_groups):
            out = rep.outcome
            for t in grp:
                if out is not None:
                    t.work.outcome = out.model_copy(update={"id": t.work.item.id})
                else:
                    t.work.fallback("missing_outcome")

        batch_size = len(tickets)
        for tr in caller_traces:
            for s in batch_trace.steps:
                data = dict(s.data)
                if s.name == "call":
                    data["coalesced"] = batch_size
                tr.steps.append(StepRecord(s.name, s.ms, data))

    @staticmethod
    def _apply_team_replacements(todo: list["_Work"], rules: dict[str, str], trace: Trace) -> list["_Work"]:
        """팀이 기록에서 반복해 바꿔 온 낱말은 모델 없이 바로 바꾼다."""
        from koux.history import apply_replacements

        rest: list[_Work] = []
        with trace.step("team_rules") as d:
            for w in todo:
                fixed = apply_replacements(w.masked, rules)
                if fixed != w.masked:
                    w.finish(fixed, True, "팀이 이전 커밋에서 반복해 바꿔 온 표현이에요.", None)
                else:
                    rest.append(w)
            d.update(applied=len(todo) - len(rest))
        return rest

    def _apply_gate(
        self, todo: list["_Work"], tone: Tone, glossary: Glossary, trace: Trace, threshold: float
    ) -> list["_Work"]:
        """Layer 3 결정적 신호·금지어·톤/컴포넌트 계약 위반을 우선 통과시키고, 나머지는 Layer 4 게이트로 가른다."""
        if self.gate is None or not todo:
            return todo
        avoid = glossary.project.avoid if glossary.project else {}
        team_style = glossary.project.speech_style if glossary.project else None
        from koux.profile import speech_style

        routed: list[_Work] = []
        to_score: list[_Work] = []
        l3_hits = 0
        avoid_hits = 0
        contract_hits = 0
        with trace.step("gate") as d:
            for w in todo:
                if detect_awkward(w.item.text, w.item.component_type, keep_punct=glossary.project.keep_punct if glossary.project else ()):
                    routed.append(w)
                    l3_hits += 1
                elif avoid and any(bad in w.item.text for bad in avoid):
                    routed.append(w)
                    avoid_hits += 1
                elif detect_gate_bypass(w.item.text, w.item.component_type, tone):
                    routed.append(w)
                    contract_hits += 1
                elif team_style and speech_style(w.item.text) not in (None, team_style):
                    routed.append(w)  # 저장소 말투와 어긋난 문구: 게이트는 팀 관례를 모른다
                    contract_hits += 1
                else:
                    to_score.append(w)
            team_hits = 0
            if self.team_gate is not None and to_score:  # 팀이 과거에 고쳐 온 종류의 문구: 일반 게이트 점수와 무관하게 통과
                keep: list[_Work] = []
                for w, sc in zip(to_score, self.team_gate.score([w.item.text for w in to_score])):
                    if sc >= self.settings.team_gate_threshold:
                        routed.append(w)
                        team_hits += 1
                    else:
                        keep.append(w)
                to_score = keep
            gate_hits = 0
            skipped = 0
            scores_by_id: dict[str, float] = {}
            if to_score:
                raw_scores = self.gate.score_batch(
                    [(w.item.text, w.item.component_type.value) for w in to_score]
                )
                for w, score in zip(to_score, raw_scores):
                    scores_by_id[w.item.id] = round(float(score), 4)
                    if score >= threshold:
                        routed.append(w)
                        gate_hits += 1
                    else:
                        w.finish(w.masked, False, "", None)
                        skipped += 1
            d.update(
                checked=len(todo),
                l3_hits=l3_hits,
                avoid_hits=avoid_hits,
                contract_hits=contract_hits,
                gate_hits=gate_hits,
                team_hits=team_hits,
                skipped=skipped,
                to_model=len(routed),
                threshold=threshold,
                scores=scores_by_id,
            )
        return routed

    async def run(
        self, items: list[CopyItem], tone: Tone, *, overrides: dict | None = None, client: str = "local", tool: str = "audit",
        verify: bool | None = None, advise: bool = False, gate_threshold: float | None = None,
        include_reason: bool | None = None, use_cache: bool = True, coalesce: bool = True,
    ) -> tuple[list[ItemOutcome], Trace]:
        trace = Trace(client=client, tool=tool)
        glossary = merge_glossary(self.glossary, overrides or {})
        verify = self.settings.verify if verify is None else verify
        eff_reason = self.settings.include_reason if include_reason is None else include_reason
        eff_thr = (self.settings.gate_threshold if gate_threshold is None else gate_threshold) if self.gate is not None else None
        cache_active = use_cache and self._cache_max > 0
        g_fp = self._glossary_fp(glossary)

        with trace.step("normalize") as d:
            works = [_Work(i) for i in items]
            todo = []
            for w in works:
                if _HANGUL.search(w.item.text):
                    todo.append(w)
                else:
                    w.finish(w.masked, False, "", None)
            d.update(total=len(works), to_model=len(todo))

        cached_ids: set[str] = set()
        miss_keys: dict[str, tuple] = {}
        if cache_active and todo:
            misses: list[_Work] = []
            with trace.step("cache") as d:
                for w in todo:
                    key = self._cache_key(w.item, tone, verify, advise, eff_reason, eff_thr, g_fp)
                    hit = self._cache.get(key)
                    if hit is not None:
                        self._cache.move_to_end(key)
                        polished, changed, reason, comp, advice = hit
                        w.outcome = ItemOutcome(
                            id=w.item.id,
                            original=w.item.text,
                            polished=polished,
                            changed=changed,
                            reason=reason,
                            component_type=comp,
                            advice=advice,
                        )
                        cached_ids.add(w.item.id)
                    else:
                        miss_keys[w.item.id] = key
                        misses.append(w)
                d.update(hits=len(cached_ids), misses=len(misses))
            todo = misses

        if todo and glossary.project and glossary.project.replacements:
            todo = self._apply_team_replacements(todo, glossary.project.replacements, trace)
        if self.gate is not None and todo:
            todo = self._apply_gate(todo, tone, glossary, trace, eff_thr)
        bs = max(1, self.settings.batch_size)
        if todo:
            if coalesce and self._coalesce_wait_ms > 0 and len(todo) < bs:
                await self._submit_coalesced(todo, tone, glossary, g_fp, trace, verify, eff_reason)
            else:
                batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
                await asyncio.gather(
                    *(self._run_batch(b, tone, glossary, trace, verify, include_reason=eff_reason) for b in batches)
                )
        concepts = glossary.project.concepts if glossary.project else None
        flagged_for_llm: list[tuple[_Work, list]] = []
        for w in works:
            if w.item.id in cached_ids or not w.outcome or not _HANGUL.search(w.item.text):
                continue
            advs = detect_ux_advisories(w.item.text, context=w.item.context, concepts=concepts)
            if advs:
                w.outcome.advice = " / ".join(f"[{a.term}] {a.suggestion}" for a in advs[:2])
                flagged_for_llm.append((w, advs))
        if advise and flagged_for_llm:
            await self._advise_items(flagged_for_llm, glossary, trace)
        if cache_active and miss_keys:
            for w in works:
                key = miss_keys.get(w.item.id)
                if key is not None and w.outcome and not w.outcome.fallback_reason:
                    self._cache[key] = (
                        w.outcome.polished,
                        w.outcome.changed,
                        w.outcome.reason,
                        w.outcome.component_type,
                        w.outcome.advice,
                    )
                    self._cache.move_to_end(key)
                    while len(self._cache) > self._cache_max:
                        self._cache.popitem(last=False)
        outcomes = [w.outcome for w in works]
        with trace.step("record", changed=sum(o.changed for o in outcomes)):
            if self.recorder:
                self.recorder.emit(trace, outcomes)
        return outcomes, trace

    async def _call_model(
        self, messages: list[dict], *, temperature: float, max_tokens: int, json_mode: bool = True
    ) -> tuple[str, dict[str, int] | None]:
        reset_last_usage()
        raw = await self.adapter.generate(
            messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        usage = get_last_usage() or getattr(self.adapter, "last_usage", None)
        return raw, (dict(usage) if isinstance(usage, dict) else None)

    async def _advise_items(self, flagged: list[tuple["_Work", list]], glossary: Glossary, trace: Trace) -> None:
        """도메인 모호성이 감지된 항목에 대해 비즈니스 로직 기반 UX 대안 문구를 별도 패스로 추천한다."""
        bs = max(1, self.settings.batch_size)
        for k in range(0, len(flagged), bs):
            chunk = flagged[k : k + bs]
            payload = [
                {
                    "id": w.item.id,
                    "original": w.masked,
                    "current_polished": protect(w.outcome.polished.strip())[0] if w.outcome else w.masked,
                    "signals": [{"term": a.term, "note": a.suggestion} for a in advs[:3]],
                    **({"context": w.item.context} if w.item.context else {}),
                }
                for w, advs in chunk
            ]
            messages = build_advise_messages(payload, glossary)
            try:
                async with self._sem:
                    with trace.step("call", attempt="advise") as d:
                        raw, usage = await self._call_model(
                            messages, temperature=self.settings.temperature, max_tokens=self.settings.max_tokens, json_mode=True
                        )
                        d["raw"] = raw
                        if usage:
                            d["usage"] = usage
                data = extract_json(raw)
                rows = data.get("advice", []) if isinstance(data, dict) else []
                by_id = {str(r.get("id")): r for r in rows if isinstance(r, dict)}
            except (AdapterError, ValueError):
                continue
            for w, advs in chunk:
                row = by_id.get(w.item.id)
                if not row or not w.outcome:
                    continue
                rec = str(row.get("recommended") or "").strip()
                why = str(row.get("why") or "").strip()
                if not rec or placeholder_multiset(rec) != placeholder_multiset(w.masked):
                    continue
                restored = restore(rec, w.tokens)
                # 모델 추천이 현재 교정문과 사실상 같거나, 뚝 끊긴 조각을 만들거나, 지적된 모호 용어를 해소하지 못하면 결정적 추천을 유지
                if _squash(restored) == _squash(w.outcome.polished) or _choppy_fragment(w.item.text, restored):
                    continue
                after_terms = {a.term for a in detect_ux_advisories(restored, context=w.item.context)}
                before_terms = {a.term for a in advs if a.term in ("카드", "주행 세션", "세션", "BIM 차이", "지점")}
                if before_terms and before_terms <= after_terms:
                    continue
                w.outcome.advice = f"{restored}" + (f" ({why})" if why else "")

    async def _run_batch(
        self,
        batch: list["_Work"],
        tone: Tone,
        glossary: Glossary,
        trace: Trace,
        verify: bool,
        *,
        include_reason: bool = True,
        acquire_sem: bool = True,
    ) -> None:
        await self._audit_batch(
            batch, tone, glossary, trace, include_reason=include_reason, acquire_sem=acquire_sem
        )
        if verify:
            await self._verify(batch, tone, glossary, trace, acquire_sem=acquire_sem)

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

    async def _verify(
        self, batch: list["_Work"], tone: Tone, glossary: Glossary, trace: Trace, *, acquire_sem: bool = True
    ) -> None:
        """바뀐 문구만 다시 물어 취향 수정을 원문으로 되돌린다. 실패하면 수정안을 그대로 둔다(놓침 쪽으로 무너지지 않게)."""
        changed = [w for w in batch if w.outcome and w.outcome.changed]
        if not changed:
            return
        edits = [
            (
                MaskedItem(w.item.id, w.masked, w.item.component_type, w.item.context, w.item.identifier),
                protect(w.outcome.polished.strip())[0],
                w.outcome.reason or "",
            )
            for w in changed
        ]
        messages = build_verify_messages(edits, tone, glossary)
        try:
            if acquire_sem:
                async with self._sem:
                    with trace.step("call", attempt="verify") as d:
                        raw, usage = await self._call_model(
                            messages, temperature=self.settings.temperature, max_tokens=VERIFY_MAX_TOKENS, json_mode=True
                        )
                        d["raw"] = raw
                        if usage:
                            d["usage"] = usage
            else:
                with trace.step("call", attempt="verify") as d:
                    raw, usage = await self._call_model(
                        messages, temperature=self.settings.temperature, max_tokens=VERIFY_MAX_TOKENS, json_mode=True
                    )
                    d["raw"] = raw
                    if usage:
                        d["usage"] = usage
            data = extract_json(raw)
            rules = data.get("rules") if isinstance(data, dict) else None
            rules = {str(k): str(v).strip() for k, v in rules.items()} if isinstance(rules, dict) else {}
        except (AdapterError, ValueError):
            rules = {}
        reverted = []
        keep_sentence = _prefers_sentence(glossary)
        with trace.step("verify", rules=rules) as d:
            for w in changed:
                rule = rules.get(w.item.id)
                w.outcome.verify_rule = rule
                # 원문과 유사도가 높은 작은 취향 수정(rule==0)만 안전하게 되돌린다(큰 재작성 오복구 방지).
                similar_enough = SequenceMatcher(None, w.item.text, w.outcome.polished).ratio() >= self.settings.verify_min_similarity
                avoid = glossary.project.avoid if glossary.project else {}
                fixes_avoid = any(bad in w.item.text and bad not in w.outcome.polished for bad in avoid)  # 금지어 교체는 고칠 이유
                orig_awk = detect_awkward(w.item.text, w.item.component_type)
                fixes_awkward = bool(orig_awk) and len(detect_awkward(w.outcome.polished, w.item.component_type)) < len(orig_awk)
                shrunk_sentence = (
                    keep_sentence
                    and bool(_SENTENCE_END.search(w.item.text.strip()))
                    and bool(_NOMINAL_END.search(w.outcome.polished.strip()))
                )
                unjustified_shrink = (
                    shrunk_sentence
                    and rule in {"0", "1", "2", None}
                    and not _TRUE_TRANSLATIONESE.search(w.item.text)
                    and not fixes_avoid
                    and not fixes_awkward
                )
                should_revert = (
                    rule == "5"
                    or unjustified_shrink
                    or (rule == "0" and similar_enough and not fixes_avoid and not fixes_awkward)
                )
                if should_revert:
                    proposed, component = w.outcome.polished, w.outcome.component_type
                    w.finish(w.masked, False, "", component)
                    w.outcome.verify_rule, w.outcome.proposed = rule, proposed
                    reverted.append(w.item.id)
            d["reverted"] = reverted

    async def _audit_batch(
        self,
        batch: list["_Work"],
        tone: Tone,
        glossary: Glossary,
        trace: Trace,
        *,
        include_reason: bool = True,
        acquire_sem: bool = True,
    ) -> None:
        pending = batch
        notes: dict[str, str] = {}
        for attempt in range(self.settings.max_repair + 1):
            if attempt > 0:
                trace.add("repair", attempt=attempt, ids=[w.item.id for w in pending], notes=dict(notes))
            masked = [
                MaskedItem(
                    w.item.id, w.masked, w.item.component_type, w.item.context,
                    w.item.identifier, format_hint(w.masked, w.item.component_type),
                )
                for w in pending
            ]
            with trace.step("assemble") as d:
                messages = build_messages(masked, tone, glossary, notes or None, include_reason=include_reason)
                d["messages"] = messages
            try:
                if acquire_sem:
                    async with self._sem:
                        with trace.step("call", attempt=attempt) as d:
                            raw, usage = await self._call_model(
                                messages, temperature=self.settings.temperature,
                                max_tokens=self.settings.max_tokens, json_mode=True,
                            )
                            d["raw"] = raw
                            if usage:
                                d["usage"] = usage
                else:
                    with trace.step("call", attempt=attempt) as d:
                        raw, usage = await self._call_model(
                            messages, temperature=self.settings.temperature,
                            max_tokens=self.settings.max_tokens, json_mode=True,
                        )
                        d["raw"] = raw
                        if usage:
                            d["usage"] = usage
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
                conflate = glossary.do_not_conflate
                for w in pending:
                    err = self._validate(w, by_id, terms, conflate, include_reason=include_reason,
                                         team_style=glossary.project.speech_style if glossary.project else None)
                    if err:
                        w.error = err
                        kind, _, detail = err.partition(": ")
                        if kind == "style_kept":
                            notes[w.item.id] = _STYLE_NOTE[detail]
                        elif kind == "term_dropped":
                            notes[w.item.id] = f"용어 '{detail}'를 바꾸지 말고 그대로 쓰세요."
                        elif kind == "info_dropped":
                            notes[w.item.id] = f"원문의 '{detail}' 정보를 빼지 말고 살려서 고치세요."
                        elif kind == "concept_conflated":
                            src_term, _, dst_term = detail.partition("->")
                            notes[w.item.id] = f"원문의 '{src_term}'을(를) 다른 동작인 '{dst_term}'(으)로 바꾸지 마세요."
                        elif kind == "code_added":
                            notes[w.item.id] = f"원문에 없는 코드 '{detail}'를 덧붙이지 마세요."
                        elif kind == "id_leaked":
                            notes[w.item.id] = f"identifier 이름이나 타입 표기('{detail}')는 참고용이므로 수정문에 직접 쓰지 마세요."
                        elif kind == "choppy_fragment":
                            notes[w.item.id] = f"짧은 명사형 조각('{detail}')으로 문장을 끊지 말고, 자연스러운 서술어('완료되었습니다. ...' 등)나 한 문장으로 매끄럽게 이어 쓰세요."
                        else:
                            notes[w.item.id] = _NOTE[kind]
                        failed.append(w)
                d["failed"] = {w.item.id: w.error for w in failed}
            pending = failed
            if not pending:
                return
        with trace.step("fallback", ids=[w.item.id for w in pending]):
            for w in pending:
                if (w.error or "").startswith(("style_kept", "dot_to_comma", "term_dropped", "info_dropped", "concept_conflated", "code_added", "id_leaked", "choppy_fragment")):  # 용어·정보·동작을 지킬 수정안이 없으면 원문 유지: 검수한 결과다(미검수 아님)
                    w.finish(w.masked, False, "", None)
                else:
                    w.fallback(w.error or "unknown")

    @staticmethod
    def _validate(
        w: "_Work",
        by_id: dict | None,
        terms: list[str] = (),
        do_not_conflate: list[list[str]] = (),
        *,
        include_reason: bool = True,
        team_style: str | None = None,
    ) -> str | None:
        if by_id is None:
            return "bad_json"
        row = by_id.get(w.item.id)
        if row is None:
            return "missing_id"
        polished = str(row.get("polished") or "").strip()
        component = row.get("component_type")
        # changed는 출력에서 빠졌다: 있으면 존중하고(false = 그대로), 없으면 polished가 원문과 다른지로 판단
        # 띄어쓰기·받침이 맞는 조사만 바꾼 수정은 고칠 이유(번역투·컴포넌트·톤·모호함)가 아니다 → 그대로
        if team_style:  # 저장소 말투와 어긋난 문구인데 수정안도 여전히 어긋나면(그대로 둔 것 포함) 말투를 짚어 다시 요청
            from koux.profile import speech_style

            if speech_style(w.masked) not in (None, team_style) and speech_style(polished or w.masked) != team_style:
                return f"style_kept: {team_style}"
        if row.get("changed") is False or _squash(polished) == _squash(w.masked) or _particle_only_edit(w.masked, polished):
            w.finish(w.masked, False, "", component)
            return None
        if not polished:
            return "empty"
        if placeholder_multiset(polished) != placeholder_multiset(w.masked):
            return f"placeholder_mismatch: {polished}"
        if polished.count("·") < w.masked.count("·") and polished.count(",") > w.masked.count(","):
            return "dot_to_comma"
        for t in terms:  # 원문에 있던 보호 용어가 빠지면 다시 요청 (띄어쓰기·조사 차이는 허용)
            if _squash(t) in _squash(w.masked) and _squash(t) not in _squash(polished):
                return f"term_dropped: {t}"
        if pair := _concept_conflated(w.masked, polished, do_not_conflate):
            return f"concept_conflated: {pair[0]}->{pair[1]}"
        if added := _hallucinated_code(w.masked, polished):
            return f"code_added: {added}"
        if leaked := _leaked_identifier(w.masked, polished, w.item.identifier):
            return f"id_leaked: {leaked}"
        if frag := _choppy_fragment(w.masked, polished):
            return f"choppy_fragment: {frag}"
        if lost := _info_dropped(w.masked, polished):
            return f"info_dropped: {lost}"
        reason = str(row.get("reason") or "") if include_reason else ""
        w.finish(polished, True, reason, component)
        return None

    async def audit(
        self, items: list[CopyItem], tone: Tone, *, overrides: dict | None = None, client: str = "local",
        verify: bool | None = None, advise: bool = False, gate_threshold: float | None = None,
        include_reason: bool | None = None,
    ) -> AuditResult:
        outcomes, trace = await self.run(
            items, tone, overrides=overrides, client=client, tool="audit",
            verify=verify, advise=advise, gate_threshold=gate_threshold, include_reason=include_reason,
        )
        src = {i.id: i for i in items}
        issues = [
            AuditIssue(
                id=o.id, original=o.original, suggested=o.polished, reason=o.reason,
                file=src[o.id].file, line=src[o.id].line, advice=o.advice,
            )
            for o in outcomes if o.changed
        ]
        glossary = merge_glossary(self.glossary, overrides or {})
        concepts = glossary.project.concepts if glossary.project else None
        advisories: list[UxAdvice] = []
        for o in outcomes:
            it = src[o.id]
            advs = detect_ux_advisories(o.original, context=it.context, concepts=concepts)
            if not advs:
                continue
            if advise and o.advice:
                advisories.append(UxAdvice(
                    id=o.id, original=o.original, term=", ".join(a.term for a in advs[:2]),
                    suggestion=o.advice, reason=advs[0].reason, file=it.file, line=it.line,
                ))
            else:
                for a in advs[:2]:
                    advisories.append(UxAdvice(
                        id=o.id, original=o.original, term=a.term, suggestion=a.suggestion,
                        reason=a.reason, file=it.file, line=it.line,
                    ))
        failed = [o.id for o in outcomes if o.fallback_reason]
        return AuditResult(
            checked_count=len(items), issue_count=len(issues), issues=issues,
            request_id=trace.request_id, failed_ids=failed, advisories=advisories,
            stats=summarize_trace(trace, adapter=self.adapter.name),
        )

    async def polish(
        self, text: str, component_type: ComponentType, tone: Tone, context: str | None = None,
        *, overrides: dict | None = None, client: str = "local", advise: bool = False,
        gate_threshold: float | None = None, include_reason: bool | None = None,
    ) -> PolishResult:
        item = CopyItem(id="1", text=text, component_type=component_type, context=context)
        outcomes, trace = await self.run(
            [item], tone, overrides=overrides, client=client, tool="polish",
            advise=advise, gate_threshold=gate_threshold, include_reason=include_reason,
        )
        o = outcomes[0]
        return PolishResult(
            original=text, polished=o.polished, changed=o.changed, reason=o.reason or (o.fallback_reason or ""),
            tone=tone, adapter=self.adapter.name, request_id=trace.request_id, advice=o.advice,
            stats=summarize_trace(trace, adapter=self.adapter.name),
        )


_STYLE_NOTE = {
    "hapsho": "이 프로젝트의 문구는 합쇼체(~합니다)입니다. 이 문구는 해요체로 끝나니, 뜻과 낱말은 그대로 두고 끝맺음만 합쇼체로 고치세요(예: 없어요 → 없습니다).",
    "haeyo": "이 프로젝트의 문구는 해요체(~해요)입니다. 이 문구는 합쇼체로 끝나니, 뜻과 낱말은 그대로 두고 끝맺음만 해요체로 고치세요(예: 없습니다 → 없어요).",
}
_NOTE = {
    "bad_json": "JSON 형식이 아니었습니다. 지정한 JSON 객체 하나만 출력하세요.",
    "missing_id": "이 id가 답에 없었습니다. 모든 id를 포함하세요.",
    "empty": "polished가 비어 있었습니다.",
    "dot_to_comma": "가운뎃점(·) 나열을 쉼표로 바꾸지 마세요. 가운뎃점은 원문 그대로 두세요.",
    "placeholder_mismatch": "자리표시자(⟦n⟧)가 누락되거나 바뀌었습니다. 원문의 자리표시자를 모두 그대로 남기세요.",
}
