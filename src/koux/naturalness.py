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
    (
        "always",
        "dev_predicate",
        re.compile(r"(?<!뒤로\s)(?<!이전으로\s)(?<!홈으로\s)(?<!처음으로\s)(?<!목록으로\s)(?<!원래대로\s)(?:있어야|없으면|잘|정상(?:적으로)?)\s*돌아갑니다(?![가-힣])|(?:있어야|잘|정상(?:적으로)?)\s*돌아가요(?![가-힣])"),
        "구어체 개발자 표현('돌아가다') → '실행할 수 있습니다' 또는 '작동합니다'로 자연스럽게 고치기",
    ),
    (
        "always",
        "dev_predicate",
        re.compile(r"(?<!숫자)(?<!값)(?<!점수)(?<!합계)(?<!금액)(?<!수량)(?:을|를)\s*더함(?![가-힣])"),
        "어색한 순화 동사('더함') → '추가함 / 추가했습니다 / 등록했습니다'로 자연스럽게 고치기",
    ),
    (
        "always",
        "dev_predicate",
        re.compile(r"(?:승인|확인|응답)을\s*기다(?:립니다|려요)(?![가-힣])"),
        "직역투('~을 기다립니다') → 문맥에 맞게 '실행 전 승인을 받습니다' 또는 '승인 대기 중' 등으로 자연스럽게 풀기",
    ),
    (
        "always",
        "dev_predicate",
        re.compile(r"지점을\s*만드(?:세요|십시오)|지점을\s*만들(?=[어고면\s]|$)"),
        "어색한 동사 결합('지점을 만들다') → 문맥에 맞게 '측정 지점을 생성/설정하세요' 등으로 자연스럽게 고치기",
    ),
    # ── 기계적 한국어 맞춤법·띄어쓰기·동적 조사·명백한 번역투 (Layer 3 결정적 탐지) ──
    (
        "always",
        "ortho_typo",
        re.compile(
            r"[가-힣]*됬[가-힣]*"
            r"|(?<![가-힣])(?:빨강색|파랑색|노랑색|하양색|까망색|엑세스|갯수|몇일|할께요?|되서|안되요)"
            r"|거에요(?![가-힣])"
            r"|[가-힣]\s+이에요(?![가-힣])"
            r"|[가-힣]{2,}[a-z](?=\s|$|[,.!?])"
        ),
        "표준 맞춤법·외래어·조사·오탈자 → '됐/빨간색/파란색/액세스/개수/며칠/할게요/돼서/안 돼요/거예요/~이에요' 등 표준 표기로 교정",
    ),
    (
        "always",
        "spacing_typo",
        re.compile(
            r"(?<![가-힣])(?:문의|삭제|저장|변경|추가|제거|생성|수정|확인|취소|로그인|로그아웃|연결|해제|복사|등록|검색|제출)"
            r"\s+하(?:시겠[가-힣]*|세요|였[가-힣]*|(?:기|여|면|고|는|지)(?![가-힣]))"
        ),
        "파생 동사('-하기/-하세요') 띄어쓰기 오류 → 붙여 쓰기 (예: '문의하기', '삭제하시겠습니까')",
    ),
    (
        "always",
        "spacing_typo",
        re.compile(
            r"(?<![가-힣])(?:청소|충전|로딩|처리|진행|동기화|업로드|다운로드|연결|대기|검색|저장|전송|설치|업데이트)중(?![가-힣])"
            r"|(?<![가-힣])(?:클릭|선택|입력|삭제|저장|완료|실행|사용|변경|생성|수정|업로드|다운로드|로그인|로그아웃|연결|해제|초기화|복사|제출|닫기|열기)시(?=\s|$|[,.])"
            r"|(?:(?<![가-힣])|[가-힣])(?:할|될|볼|올|갈|줄|쓸|있을|없을)수(?=\s+(?:있|없))"
        ),
        "의존명사('중'/'시'/'수') 붙여쓰기 오류 → 앞 말과 띄어 쓰기 (예: '청소 중', '클릭 시', '할 수 있습니다')",
    ),
    (
        "always",
        "dynamic_particle",
        re.compile(
            r"(?:\{\{[^}]+\}\}|\$\{[^}]+\}|\{[A-Za-z0-9_.-]+\}|⟦\d+⟧|__PH_\d+__)"
            r"(?:(?:은|는|이|가|을|를|과|와|으로|로)(?=\s|$|[,.!?])|\s+(?:\(으\)로|[은이을과]\([는가를와]\)))"
        ),
        "동적 변수 뒤 받침 미대응 고정 조사 또는 조사 앞 공백 → '{{x}}(으)로', '{{x}}을(를)'처럼 붙여 쓰기",
    ),
    (
        "always",
        "translationese",
        re.compile(
            r"(?<![가-힣])(?:당신의|우리는)\s+[가-힣]"
            r"|성공적으로\s+[가-힣]+(?:했|되었|됐|됨|완료)"
            r"|(?:복구|취소|삭제|변경|수정|복원|실행)될\s*수\s*없"
            r"|에\s+대한\s+[가-힣]{2,6}(?:을|를)\s*진행"
        ),
        "명백한 영어 직역투('당신의/우리는/성공적으로/~될 수 없/~에 대한 ~을 진행') → 주어를 생략하고 자연스러운 한국어 능동형으로 풀기",
    ),
]

_SENTENCE_ENDING = re.compile(
    r"(?:합니다|해요|세요|시오|습니다|니다|어요|아요|돼요|네요|까요|군요|됩니다|입니다|없습니다|있습니다|다|요|까)[.!?]?$"
)
_LABEL_COMPONENTS = frozenset({ComponentType.LABEL.value, ComponentType.PLACEHOLDER.value, ComponentType.AUTO.value})
_PH_TOKEN = re.compile(r"__PH_\d+__|⟦\d+⟧|\$\{[^}]+\}|\{[A-Za-z_][A-Za-z0-9_.]*\}|%[sdif]")
_AI_DASH = re.compile(r"(?<=\S)(?:\s*—\s*|\s+–\s+)(?=\S)")
_AI_QUOTE = re.compile(r"「([^」]{1,40})」|『([^』]{1,40})』|〈([^〉]{1,40})〉|《([^》]{1,40})》|«([^»]{1,40})»|‹([^›]{1,40})›")
_LAW_NAME = re.compile(r"(?:법|법률|시행령|시행규칙|조례|규정)$")
_SPACED_MIDDOT = re.compile(r"\s+·\s+")
_CHAINED_MIDDOT = re.compile(r"[가-힣A-Za-z0-9]+·[가-힣A-Za-z0-9\s]{1,12}·[가-힣A-Za-z0-9]+")
_CLAUSE_END = re.compile(r"(?:합니다|해요|세요|습니다|니다|어요|아요|돼요|됩니다|입니다|없습니다|있습니다|다|요|됨|함|가능|없음)[.!?]?$")
_HANGUL = re.compile(r"[가-힣]")
_DOUBLE_SPACE = re.compile(r"(?<=\S)  +(?=\S)")
_DOUBLE_PERIOD = re.compile(r"[가-힣]\.\.(?!\.)")
_BROKEN_PERIOD_COLON = re.compile(r"[가-힣]\.:")
_TRAILING_COMMA = re.compile(r"[가-힣],\s*$")
_LIST_MARKER = re.compile(r"(?:^|\s)\d+\)")


def _is_short_label(text: str, comp: str) -> bool:
    s = text.strip()
    if comp not in _LABEL_COMPONENTS or len(s) > 32:
        return False
    return not _SENTENCE_ENDING.search(s)


def _has_unbalanced_parens(text: str) -> bool:
    if "(" not in text and ")" not in text:
        return False
    cleaned = _LIST_MARKER.sub(" ", text)
    depth = 0
    for ch in cleaned:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def _detect_mechanical_punctuation(text: str) -> list[AwkwardMatch]:
    """한국어 문구 내 명백한 기계적 구두점·공백 결함(이중 공백, '..', '.:', 끝 쉼표, 괄호 불일치)을 탐지한다."""
    if not _HANGUL.search(text):
        return []
    out: list[AwkwardMatch] = []
    if _DOUBLE_SPACE.search(text):
        out.append(AwkwardMatch(token="  ", kind="punctuation_typo", guidance="문장 내 중복 공백 제거"))
    if _DOUBLE_PERIOD.search(text):
        out.append(AwkwardMatch(token="..", kind="punctuation_typo", guidance="이중 마침표('..') → 마침표('.') 또는 말줄임표('...')로 교정"))
    if _BROKEN_PERIOD_COLON.search(text):
        out.append(AwkwardMatch(token=".:", kind="punctuation_typo", guidance="불필요한 구두점 중첩('.:') 정리"))
    if _TRAILING_COMMA.search(text):
        out.append(AwkwardMatch(token=",", kind="punctuation_typo", guidance="문장 끝 불필요한 쉼표(',') 제거 또는 마침표 교정"))
    if _has_unbalanced_parens(text):
        out.append(AwkwardMatch(token="()", kind="punctuation_typo", guidance="여는/닫는 괄호 짝 불일치 수정"))
    return out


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
            guidance="AI체 줄표(—/–) → '모두 준비됨.' 같은 짧은 단절 조각으로 끊지 말고 자연스러운 서술어·연결어미(또는 콜론/괄호)로 잇고 문장 전체의 어색한 표현도 함께 다듬기",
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
                guidance="AI체 꺾쇠/낫표 → 안쪽 이름은 유지하고 작은따옴표('...')나 일반 표기로 바꾸고 주변 어색한 동사도 함께 다듬기",
            ))
    parts = [p.strip() for p in _SPACED_MIDDOT.split(text) if p.strip()]
    if len(parts) >= 2:
        all_ph_chips = all(_PH_TOKEN.search(p) and len(p.split()) <= 3 and not _CLAUSE_END.search(p) for p in parts)
        short_pair = len(parts) == 2 and all(len(p.split()) == 1 and len(p) <= 8 for p in parts) and not _SENTENCE_ENDING.search(text.strip())
        if not all_ph_chips and not short_pair:
            out.append(AwkwardMatch(
                token=" · ",
                kind="ai_punctuation",
                guidance="AI체 가운뎃점(·) 나열 → 항목·내용을 빠짐없이 살려 쉼표(,)·슬래시(/)·자연스러운 문장으로 풀기",
            ))
    elif text.count("·") >= 3 or _CHAINED_MIDDOT.search(text):
        out.append(AwkwardMatch(
            token="·",
            kind="ai_punctuation",
            guidance="과도한 가운뎃점(·) 연속 나열 → 항목을 유지하면서 쉼표(,) 등으로 자연스럽게 정리",
        ))
    return out


_PUNCT_CLASS = {"—": "—", "–": "—", "·": "·", " · ": "·"}


def _punct_class(token: str) -> str:
    return _PUNCT_CLASS.get(token, "「」")  # 나머지 ai_punctuation 토큰은 꺾쇠/낫표 인용


def detect_awkward(text: str, component_type: ComponentType | str = ComponentType.GENERAL, *, keep_punct: list[str] | tuple = ()) -> list[AwkwardMatch]:
    """원문에서 어색한 한국어 조어·비관용적 풀이·기계적 오탈자/조사/구두점·AI체 문장부호·개발자투 서술어를 찾는다."""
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
    for m in _detect_mechanical_punctuation(text):
        if m.token not in seen_tokens:
            seen_tokens.add(m.token)
            matches.append(m)
    for m in _detect_ai_punctuation(text):
        if _punct_class(m.token) in keep_punct:  # 이 팀이 일부러 쓰는 부호: AI체가 아니다
            continue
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


# ── 비즈니스 로직·도메인 맥락 기반 UX 추천 (자동 치환과 분리) ────────────────

@dataclass(frozen=True)
class UxAdvisory:
    term: str
    suggestion: str
    reason: str


_DYN_PARTICLE = re.compile(
    r"(?:['\"「『]?(?:\$\{[^}]+\}|\{[A-Za-z_][A-Za-z0-9_.]*\}|__PH_\d+__)['\"」』]?)\s*(을|를|이|가|은|는|과|와)(?=\s|$|[,.!?])"
)
_PAYMENT_CARD_CTX = re.compile(r"신용|체크|결제|교통|기프트|선불|법인|명함|카드사|카드번호|유효기간|승인번호|할부|사양카드|생산카드|작업카드|공정카드")
_CARD_WORD = re.compile(r"(?<![가-힣])카드(?![가-힣]*(?:사|번호|결제))")
_AUTH_SESSION_CTX = re.compile(r"로그인|로그아웃|인증|만료|재로그인|토큰|비밀번호|계정")
_SESSION_WORD = re.compile(r"(?:[가-힣]{1,4}\s+)?세션(?![가-힣]*만료)")
_QUALIFIED_POINT = re.compile(r"(?:측정|점검|시작|끝|종료|도착|출발|방문|매장|영업|지정|경유|마지막|이전|다음|정면|재측정|경로|갈\s*수\s*없는)\s*지점")
_POINT_WORD = re.compile(r"(?<![가-힣])지점(?![가-힣]*(?:장|명|코드))")
_BIM_DIFF_SHORT = re.compile(r"BIM\s*차이(?!\s*(?:탐지|비교|분석))")
_WORKER_WORD = re.compile(r"(?<![가-힣])워커(?![가-힣])")
_JOB_KO_PAIR = re.compile(r"""["']?([a-z_]+)["']?\s*:\s*["']([^"']{2,30})["']""")


def detect_ux_advisories(
    text: str,
    *,
    context: str | None = None,
    concepts: dict[str, str] | None = None,
) -> list[UxAdvisory]:
    """자동 덮어쓰기 대신 비즈니스 로직·도메인 관점의 UX 개선 추천을 만든다."""
    out: list[UxAdvisory] = []
    seen: set[str] = set()
    ctx = context or ""
    is_internal = "내부 도구·이관 로그" in ctx

    # 1) 프로젝트 .koux.yaml concepts 사전에 등록된 도메인 개념 매칭
    for term, meaning in (concepts or {}).items():
        if term and term in text and term not in seen:
            seen.add(term)
            out.append(UxAdvisory(
                term=term,
                suggestion=meaning,
                reason=f"프로젝트 도메인 정의상 '{term}'의 실제 의미가 사용자에게 불명확할 수 있습니다",
            ))

    # 2) 런타임 변수 뒤 고정 조사 붙임(받침 유무에 따라 조사 깨짐)
    if m := _DYN_PARTICLE.search(text):
        tok = m.group(0).strip()
        if "조사" not in seen:
            seen.add("조사")
            out.append(UxAdvisory(
                term=tok,
                suggestion="변수 값의 받침 유무에 따라 조사가 어색해질 수 있으니 '을(를)' 표기 또는 고정 명사 뒤로 조사를 옮기는 것을 추천합니다 (예: '${name}' 공정을)",
                reason="동적 값에 고정 조사가 붙어 받침 없는 값이 들어오면 문법이 깨집니다",
            ))

    # 3) 일반 사용자에게 불투명한 도메인·내부 용어 (주변 코드 맥락을 근거로 추천)
    if _CARD_WORD.search(text) and "카드" not in seen and not _PAYMENT_CARD_CTX.search(text):
        seen.add("카드")
        if any(k in ctx for k in ("workMethod", "제조사양", "구 ERP", "공정")):
            out.append(UxAdvisory(
                term="카드",
                suggestion="코드 맥락상 구 ERP의 사양카드(작업지시서)를 가리킵니다 → '구 ERP 사양카드' 또는 '작업지시서'로 풀어 쓰는 것을 추천합니다",
                reason="'카드'만 쓰면 일반 사용자는 UI 카드나 결제 카드로 오해하기 쉽습니다",
            ))
        else:
            out.append(UxAdvisory(
                term="카드",
                suggestion="무엇을 가리키는 카드인지(예: 작업지시 카드·사양카드·결제 카드) 도메인 명칭으로 구체화하는 것을 추천합니다",
                reason="'카드' 단독 표기는 UX 문구에서 의미가 불투명합니다",
            ))

    if m := _SESSION_WORD.search(text):
        tok = m.group(0).strip()
        if tok not in seen and "세션" not in seen and not _AUTH_SESSION_CTX.search(text):
            seen.add("세션")
            if "주행" in tok or "주행" in text:
                out.append(UxAdvisory(
                    term=tok,
                    suggestion="'실제 주행 데이터' 또는 '주행 기록'으로 바꾸는 것을 추천합니다",
                    reason="'세션'은 개발자 내부 용어라 일반 사용자에게 부자연스럽습니다",
                ))
            else:
                out.append(UxAdvisory(
                    term=tok,
                    suggestion="개발자 용어 '세션' 대신 실제 사용자 활동명(예: 작업 기록·진행 내역)으로 풀어 쓰는 것을 추천합니다",
                    reason="'세션'은 인증 만료 외 맥락에서 일반 사용자에게 낯선 기술 용어입니다",
                ))

    if _POINT_WORD.search(text) and "지점" not in seen and not _QUALIFIED_POINT.search(text):
        seen.add("지점")
        if any(k in text or k in ctx for k in ("점검", "측정", "로봇", "LiDAR", "BIM")):
            out.append(UxAdvisory(
                term="지점",
                suggestion="로봇이 멈춰 스캔하는 위치라면 '측정 지점' 또는 '점검 지점'으로 구체화하는 것을 추천합니다",
                reason="'지점'만 쓰면 매장 지점인지 위치 좌표인지 모호합니다",
            ))

    if _BIM_DIFF_SHORT.search(text) and "BIM 차이" not in seen:
        seen.add("BIM 차이")
        matched_btn = None
        for _, label in _JOB_KO_PAIR.findall(ctx):
            if "BIM" in label and label != "BIM 차이":
                matched_btn = label
                break
        if matched_btn:
            out.append(UxAdvisory(
                term="BIM 차이",
                suggestion=f"인접 버튼 라벨('{matched_btn}')과 맞춰 '{matched_btn}' 또는 'BIM 비교 분석'으로 통일하는 것을 추천합니다",
                reason="비교 대상·동작이 생략되어 있고 화면 내 버튼 라벨과도 어긋납니다",
            ))
        else:
            out.append(UxAdvisory(
                term="BIM 차이",
                suggestion="'BIM 비교 분석' 또는 'BIM과의 차이 탐지'처럼 비교 의미를 드러내는 표현을 추천합니다",
                reason="'BIM 차이'만 쓰면 무엇과의 차이인지 모호합니다",
            ))

    if not is_internal and _WORKER_WORD.search(text) and "워커" not in seen:
        seen.add("워커")
        out.append(UxAdvisory(
            term="워커",
            suggestion="현장 사용자 대상 화면이라면 '워커' 대신 '분석 서버' 또는 '처리 장치'처럼 역할을 드러내는 명칭을 검토해 보세요",
            reason="'워커(worker)'는 백엔드 개발자 용어입니다",
        ))

    return out
