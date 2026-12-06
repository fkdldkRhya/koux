"""어색한 한국어 조어·비관용적 풀이의 결정적 탐지기.

번역투가 아니라 정착된 UI·기술 용어를 피해 일상어로 어설프게 풀어 쓴 표현
(예: '보일 단위', '찾는 칸', '단위 글자', '(통째로)')만 좁고 정확하게 짚어
모델에게 검토 힌트를 준다. 컴포넌트 유형과 문장 형태를 함께 확인해
자연스러운 UI 문장(예: '찾는 항목이 없습니다', '원본 글자 크기')에는 오탐하지 않는다.
"""

from collections import Counter
from dataclasses import dataclass
import re

from koux.types import ComponentType


@dataclass(frozen=True)
class AwkwardMatch:
    token: str
    kind: str
    guidance: str


# (scope, kind, pattern, guidance)
# scope:
#   "always" : 어느 컴포넌트에서든 어색한 조어/괄호 구어 (높은 정밀도)
#   "label"  : api_doc 이거나 서술어 없는 짧은 라벨(≤32자)일 때만 적용
#   "api_doc": API 문서(필드·파라미터 설명)에서만 적용
_RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "always",
        "colloquial_adverb",
        re.compile(r"\(\s*(?:통째로|한꺼번에|뭉뚱그려)\s*\)"),
        "괄호 안 구어체 부사라 동작 범위가 모호함 → 괄호 부사를 빼고 문맥에 맞게 '전체 교체' 또는 '일괄 저장'으로 대체 검토",
    ),
    (
        "always",
        "missing_predicate",
        re.compile(r"(?<=\()\s*(?:쉼표로|콤마로|공백으로)\s*(?=[,·/)])"),
        "서술어 누락 → '쉼표로 구분' 등 서술어 보완 검토",
    ),
    (
        "always",
        "everyday_for_term",
        re.compile(r"십진\s*글자(?![가-힣])"),
        "어색한 풀이 → '십진수 문자열' 검토",
    ),
    (
        "always",
        "everyday_for_term",
        re.compile(r"(?:원|달러|엔|유로|퍼센트|%|mm|cm|m|kg|g|개|장|건|줄|일|월|년|시|분|초)\s+단위\s*글자(?![가-힣])"),
        "낱자가 아닌 문자열 → '~ 단위 문자열' 검토",
    ),
    (
        "always",
        "everyday_for_term",
        re.compile(r"단위\s*글자(?![가-힣])"),
        "낱자가 아닌 단위 원문 → '원본 단위' 검토",
    ),
    (
        "always",
        "everyday_for_term",
        re.compile(r"(?:값|날짜|시간|숫자|문자|문서|파일)\s*꼴(?![가-힣])"),
        "'꼴'은 어색한 풀이 → '형식' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"보일\s+(?:단위|이름|값|항목|글자|내용|목록|제목|라벨|텍스트|숫자|날짜|문구|표기)(?![가-힣])"),
        "피동/사동 주체가 모호한 관형어 → '표시 ~' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"찾는\s+(?:칸|필드|열)(?![가-힣])"),
        "검색 대상인지 입력란인지 모호함 → '검색 대상 필드' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"찾는\s+(?:값|항목|대상)(?![가-힣])"),
        "검색어인지 대상인지 모호함 → 식별자·문맥에 맞게 '검색값/검색어' 또는 '검색 대상 항목' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"고를\s+(?:값|칸|항목|목록|필드)(?![가-힣])"),
        "어색한 관형어 풀이 → '선택값' 또는 '선택 항목' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"넣을\s+(?:값|칸|글자|항목|필드)(?![가-힣])"),
        "어색한 관형어 풀이 → '입력값' 또는 '입력 항목' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"(?:적는\s+(?:칸|곳)|쓰는\s+칸)(?![가-힣])"),
        "구어체 풀이 → '입력란' 또는 '입력 항목' 검토",
    ),
    (
        "label",
        "ambiguous_adnominal",
        re.compile(r"쓰는\s+곳(?![가-힣])"),
        "의미가 모호한 구어체 풀이 → 문맥에 맞게 '사용처·적용 위치' 또는 '입력란' 검토",
    ),
    (
        "label",
        "everyday_for_term",
        re.compile(r"코드\s*글자(?![가-힣])(?!\s*(?:크기|수|색|간격|체|모양))"),
        "낱자가 아닌 코드 원문 → '코드 값' 또는 '원본 코드' 검토",
    ),
    (
        "label",
        "everyday_for_term",
        re.compile(r"(?:숫자|원문|원본|빈|영문)\s*글자(?![가-힣])(?!\s*(?:크기|수|색|간격|체|모양))"),
        "낱자가 아닌 값·문자열 → 앞 단어를 살려 '~ 문자열' 또는 '원본 값' 검토",
    ),
    (
        "api_doc",
        "everyday_for_term",
        re.compile(r"(?:통합\s*검색|검색|금액|수량|단가|날짜|코드)\s*칸(?![가-힣])"),
        "'칸'은 필드·항목·입력란 중 모호함 → 앞 단어를 살려 '~ 필드/항목' 검토",
    ),
]

_SENTENCE_ENDING = re.compile(
    r"(?:합니다|해요|세요|시오|습니다|니다|어요|아요|돼요|네요|까요|군요|됩니다|입니다|없습니다|있습니다|다|요|까)[.!?]?$"
)
_LABEL_COMPONENTS = frozenset({ComponentType.LABEL.value, ComponentType.PLACEHOLDER.value, ComponentType.AUTO.value})
_PH_TOKEN = re.compile(r"__PH_\d+__|\$\{[^}]+\}|\{[A-Za-z_][A-Za-z0-9_.]*\}|%[sdif]")
_AI_DASH = re.compile(r"(?<=\S)(?:\s*—\s*|\s+–\s+)(?=\S)")
_AI_QUOTE = re.compile(r"「([^」]{1,40})」|『([^』]{1,40})』|〈([^〉]{1,40})〉|《([^》]{1,40})》|«([^»]{1,40})»|‹([^›]{1,40})›")
_LAW_NAME = re.compile(r"(?:법|법률|시행령|시행규칙|조례|규정)$")
_SPACED_MIDDOT = re.compile(r"\s+·\s+")
_CLAUSE_END = re.compile(r"(?:합니다|해요|세요|습니다|니다|어요|아요|돼요|됩니다|입니다|없습니다|있습니다|다|요|됨|함|가능|없음)[.!?]?$")


def _is_short_label(text: str, comp: str) -> bool:
    s = text.strip()
    if comp not in _LABEL_COMPONENTS or len(s) > 32:
        return False
    return not _SENTENCE_ENDING.search(s)


def _detect_ai_punctuation(text: str) -> list[AwkwardMatch]:
    """AI 생성 문구에서 흔한 줄표(—/–)·꺾쇠/낫표(「」 등)·남발된 가운뎃점(·)을 탐지한다.

    법령명(「개인정보 보호법」), 숫자·변수 범위(1–5, {from}–{to}), 단독 빈값(—),
    짧은 2명사 병렬(승인자·시각), 플레이스홀더 기반 UI 상태·지표 배지는 제외한다.
    """
    out: list[AwkwardMatch] = []
    if _AI_DASH.search(text):
        out.append(AwkwardMatch(
            token="—",
            kind="ai_punctuation",
            guidance="AI체 줄표(—/–) → 괄호·쉼표·콜론(:) 또는 문장 분리로 자연스럽게 풀기",
        ))
    seen_q: set[str] = set()
    for m in _AI_QUOTE.finditer(text):
        inner = next(g for g in m.groups() if g is not None).strip()
        if not inner or _LAW_NAME.search(inner):
            continue
        tok = m.group(0)
        if tok not in seen_q:
            seen_q.add(tok)
            out.append(AwkwardMatch(
                token=tok,
                kind="ai_punctuation",
                guidance="AI체 꺾쇠/낫표 → 안쪽 이름은 유지하고 작은따옴표('...')나 일반 표기로 바꾸기",
            ))
    parts = [p.strip() for p in _SPACED_MIDDOT.split(text) if p.strip()]
    if len(parts) >= 2:
        all_ph_chips = all(_PH_TOKEN.search(p) and len(p.split()) <= 3 and not _CLAUSE_END.search(p) for p in parts)
        short_pair = len(parts) == 2 and all(len(p.split()) == 1 and len(p) <= 8 for p in parts) and not _SENTENCE_ENDING.search(text.strip())
        if not all_ph_chips and not short_pair:
            out.append(AwkwardMatch(
                token=" · ",
                kind="ai_punctuation",
                guidance="AI체 가운뎃점(·) 나열 → 항목·내용을 빠짐없이 살려 쉼표(,)·슬래시(/)·문장 분리로 자연스럽게 풀기",
            ))
    elif text.count("·") >= 3:
        out.append(AwkwardMatch(
            token="·",
            kind="ai_punctuation",
            guidance="과도한 가운뎃점(·) 연속 나열 → 항목을 유지하면서 쉼표(,) 등으로 자연스럽게 정리",
        ))
    return out


def detect_awkward(text: str, component_type: ComponentType | str = ComponentType.GENERAL) -> list[AwkwardMatch]:
    """원문에서 어색한 한국어 조어·비관용적 풀이·AI체 문장부호를 찾는다."""
    comp = component_type.value if isinstance(component_type, ComponentType) else str(component_type)
    is_api_doc = comp == ComponentType.API_DOC.value
    allow_label = is_api_doc or _is_short_label(text, comp)

    matches: list[AwkwardMatch] = []
    seen_tokens: set[str] = set()
    occupied: list[tuple[int, int]] = []
    for scope, kind, pattern, guidance in _RULES:
        if scope == "api_doc" and not is_api_doc:
            continue
        if scope == "label" and not allow_label:
            continue
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(s < oe and e > os for os, oe in occupied):
                continue
            tok = m.group(0).strip()
            if tok in seen_tokens:
                continue
            seen_tokens.add(tok)
            occupied.append((s, e))
            matches.append(AwkwardMatch(token=tok, kind=kind, guidance=guidance))
    for m in _detect_ai_punctuation(text):
        if m.token not in seen_tokens:
            seen_tokens.add(m.token)
            matches.append(m)
    return matches


def format_hint(text: str, component_type: ComponentType | str = ComponentType.GENERAL) -> str | None:
    """탐지된 의심 표현이 있을 때만 모델에 넘길 짧은 검토 힌트를 만든다."""
    matches = detect_awkward(text, component_type)
    if not matches:
        return None
    parts = [f"'{m.token}'({m.guidance})" for m in matches[:4]]
    return "의심 표현 검토: " + "; ".join(parts)


def count_awkward(texts: list[str], component_type: ComponentType | str = ComponentType.AUTO) -> dict[str, int]:
    """저장소 문자열 집합에서 어색한 조어 유형별 출현 수를 센다."""
    c: Counter[str] = Counter()
    for t in texts:
        for m in detect_awkward(t, component_type):
            c[m.kind] += 1
    return dict(c)
