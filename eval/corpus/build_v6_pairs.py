#!/usr/bin/env python3
"""Build minimal_pairs_v6 & hard_neg_pairs_v6 for encoder_v6 (strictly zero-leakage, Apache-2.0/MIT only).

Addresses two empirically diagnosed bottlenecks in encoder_v5:
1. Register skew (`해요체` vs `합니다체`): in minimal_pairs_v5, `해요체` appeared 4.1x more often
   on the natural side (label=0) than the awkward side (label=1), teaching KoELECTRA a spurious
   shortcut (`해요체` -> natural ~0.03). We restore exact register parity by creating matched
   `해요체` mirrors of minimal pairs AND adding `(합니다체, 해요체)` hard-negative pairs.
2. Real-world Korean UI defect families underrepresented in v5:
   - Dependent-noun spacing & colloquial contractions (`새로운 것`->`새로운거`, `만드는 것`->`만드는건`,
     `할 수`->`할수`, `클릭 시`->`클릭시`, `할 때`->`할때`)
   - Orthography, detached copula & loanword typos (`거예요`->`거에요`, `됐`->`됬`, `값이에요`->`값 이에요`,
     corrupted loanwords, stray trailing lowercase typo char)
   - Verbose English calques in BOTH `해요체` and `합니다체` (`~하기를 원하시면`, `~을 가진 모든 ~들`,
     `~부터 모든 ~을 제거`, `정말로 ~을 제거할까요?`)
   - Untranslated English grammatical clauses/parentheticals inside Korean UI, strictly
     counterbalanced with clean English tech-noun/acronym hard-negatives (`API`, `URL`, `GitHub`,
     `OAuth`, `JSON`, `SMS`, `Docker`, etc.) so valid tech terms are never overcorrected.

Strict leakage guarantees:
- Excludes all baseline test_repos and validation repos (`usememos/memos`).
- Preserves original `repo` metadata so `train_encoder.py`'s repo-level `pair_val` split stays clean.
- Asserts 0 exact-string overlap against `eval/holdout.jsonl`, `eval/naturalness.jsonl`,
  `real_ui_sample_55.jsonl`, and `baseline/test.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any


HAEYO_RE = re.compile(r"(?:해요|어요|아요|예요|이에요|할까요|세요|주세요|돼요|할게요|인가요|나요|어때요|바라요)[.!?]?$")
HAPSYO_RE = re.compile(r"(?:합니다|습니다|됩니다|입니다|습니까|십시오|바랍니다)[.!?]?$")

# Ordered deterministic conversion rules for common UI sentence endings: 합니다체 -> 해요체
_HAPSYO_TO_HAEYO_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"하시겠습니까([.!?]?)$"), r"하시겠어요\1"),
    (re.compile(r"하십니까([.!?]?)$"), r"하세요\1"),
    (re.compile(r"하십시오([.!?]?)$"), r"하세요\1"),
    (re.compile(r"주십시오([.!?]?)$"), r"주세요\1"),
    (re.compile(r"바랍니다([.!?]?)$"), r"바라요\1"),
    (re.compile(r"하겠습니다([.!?]?)$"), r"할게요\1"),
    (re.compile(r"되었습니다([.!?]?)$"), r"되었어요\1"),
    (re.compile(r"됐습니다([.!?]?)$"), r"됐어요\1"),
    (re.compile(r"됩니다([.!?]?)$"), r"돼요\1"),
    (re.compile(r"합니다([.!?]?)$"), r"해요\1"),
    (re.compile(r"했습니다([.!?]?)$"), r"했어요\1"),
    (re.compile(r"하였습니다([.!?]?)$"), r"했어요\1"),
    (re.compile(r"없습니다([.!?]?)$"), r"없어요\1"),
    (re.compile(r"있습니다([.!?]?)$"), r"있어요\1"),
    (re.compile(r"않습니다([.!?]?)$"), r"않아요\1"),
    (re.compile(r"않았습니다([.!?]?)$"), r"않았어요\1"),
    (re.compile(r"받습니다([.!?]?)$"), r"받아요\1"),
    (re.compile(r"찾습니다([.!?]?)$"), r"찾아요\1"),
    (re.compile(r"맞습니다([.!?]?)$"), r"맞아요\1"),
    (re.compile(r"같습니다([.!?]?)$"), r"같아요\1"),
    (re.compile(r"겠습니다([.!?]?)$"), r"겠어요\1"),
    (re.compile(r"겠습니까([.!?]?)$"), r"겠어요\1"),
    (re.compile(r"없습니까([.!?]?)$"), r"없나요\1"),
    (re.compile(r"있습니까([.!?]?)$"), r"있나요\1"),
    (re.compile(r"것입니다([.!?]?)$"), r"거예요\1"),
    (re.compile(r"수 있습니다([.!?]?)$"), r"수 있어요\1"),
    (re.compile(r"수 없습니다([.!?]?)$"), r"수 없어요\1"),
    (re.compile(r"입니까([.!?]?)$"), r"인가요\1"),
]

_IMNIDA_RE = re.compile(r"([가-힣])입니다([.!?]?)$")


def _has_batchim(ch: str) -> bool:
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0


def to_haeyo(text: str) -> str:
    """Convert common 합니다체 UI sentence endings cleanly to 해요체."""
    s = text.strip()
    if not s:
        return s
    for pat, repl in _HAPSYO_TO_HAEYO_RULES:
        ns, n = pat.subn(repl, s)
        if n > 0:
            return ns
    m = _IMNIDA_RE.search(s)
    if m:
        ch, punct = m.group(1), m.group(2)
        end = "이에요" if _has_batchim(ch) else "예요"
        return s[: m.start()] + ch + end + punct
    return s


def register_of(text: str) -> str:
    s = text.strip()
    if HAEYO_RE.search(s):
        return "haeyo"
    if HAPSYO_RE.search(s):
        return "hapsyo"
    return "other"


# Deterministic loanword typo table (real Korean UI typos, never valid alternate spellings)
LOANWORD_TYPOS: list[tuple[str, str]] = [
    ("대시보드", "대시보트"),
    ("다운로드", "다운로트"),
    ("업로드", "업로트"),
    ("네트워크", "네트워그"),
    ("업데이트", "업대이트"),
    ("템플릿", "템플렛"),
    ("카테고리", "카테코리"),
    ("파라미터", "파라메타"),
    ("프로필", "프로픨"),
    ("컨테이너", "컨태이너"),
    ("패스워드", "패스워트"),
    ("워크스페이스", "워크스패이스"),
    ("트래픽", "트레픽"),
    ("데이터베이스", "데이터배이스"),
    ("클라이언트", "클라이언드"),
    ("엔드포인트", "엔드포인드"),
    ("토큰", "토근"),
    ("웹훅", "웹혹"),
    ("리다이렉트", "리다이랙트"),
    ("비밀번호", "비밀번흐"),
    ("인증서", "인중서"),
    ("알림", "알림m"),
    ("저장소", "저장스"),
    ("브랜치", "브렌치"),
    ("액세스", "엑세스"),
    ("계정", "계쩡"),
    ("대시보드", "대시보드d"),
]

# Untranslated English parenthetical pairs: (clean_ko_paren, leaked_en_paren)
EN_PAREN_LEAKS: list[tuple[str, str]] = [
    ("(관리자 포털에서 등록)", "(registered via admin portal)"),
    ("(인증 시 필수)", "(required for authentication)"),
    ("(시스템 설정에서 구성)", "(configured in system settings)"),
    ("(조직 관리자가 관리)", "(managed by organization admin)"),
    ("(저장 시 자동 갱신)", "(updated automatically on save)"),
    ("(기본으로 활성화됨)", "(enabled by default)"),
    ("(이메일 알림으로 발송)", "(sent via email notification)"),
    ("(팀원에게만 표시)", "(visible to team members only)"),
    ("(모든 활성 사용자에게 적용)", "(applies to all active users)"),
    ("(24시간 후 만료)", "(expires after 24 hours)"),
    ("(선택 사항)", "(optional field value)"),
    ("(외부 서비스에서 가져옴)", "(imported from external service)"),
    ("(재시작 후 적용)", "(applied after server restart)"),
    ("(클라이언트에서 검증)", "(validated on client side)"),
    ("(암호화되어 저장)", "(stored in encrypted format)"),
]

# Untranslated English multi-word phrase/possessive leaks paired with natural Korean
EN_PHRASE_LEAKS: list[tuple[str, str]] = [
    ("사용자 프로필 이미지를", "User's profile image를"),
    ("기본 재시도 간격을", "Default retry interval을"),
    ("그룹 및 채널 ID를", "Group / Channel's ID를"),
    ("팀 워크스페이스 설정을", "Team workspace's settings를"),
    ("계정 보안 키를", "Account's security key를"),
    ("외부 저장소 주소를", "External repository's URL을"),
    ("자동 백업 일정을", "Automatic backup schedule을"),
    ("알림 수신자 목록을", "Notification recipient list를"),
    ("접근 권한 정책을", "Access permission policy를"),
    ("기본 언어 설정을", "Default language preference를"),
    ("연결 시간 초과 값을", "Connection timeout value를"),
    ("웹훅 서명 비밀키를", "Webhook's signing secret을"),
]

# Clean English tech-term hard negatives (both sides natural Korean with legit English terms)
CLEAN_TECH_TERM_RE = re.compile(
    r"\b(?:GitHub|GitLab|Google|OAuth|API|URL|URI|HTTP|HTTPS|JSON|YAML|XML|HTML|CSS|SQL|CSV|PDF|"
    r"SSL|TLS|SSH|GPG|DNS|IP|ID|UI|UX|SMS|SMTP|IMAP|Docker|Webhook|Markdown|2FA|OTP|JWT|SDK|CLI|Token)\b"
)


def make_dep_noun_defect(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Inject a single realistic dependent-noun spacing or colloquial defect."""
    candidates: list[tuple[str, str]] = []

    # 1) 할 수 / 될 수 -> 할수 / 될수
    m = re.search(r"([가-힣]*(?:할|될|볼|올|갈|줄|쓸|있을|없을))\s+수(\s+(?:있|없))", text)
    if m:
        awk = text[: m.start()] + m.group(1) + "수" + m.group(2) + text[m.end() :]
        candidates.append(("v6_dep_su", awk))

    # 2) 새로운 것 / 다른 것 / 만드는 것 / ~하는 것 -> 새로운거 / 만드는건 / ~하는거
    m2 = re.search(r"(새로운|다른|같은|모든|[가-힣]+(?:하는|만드는|쓰는|보는|찾는|추가하는|삭제하는|변경하는|저장하는))\s+것(은|을|이)?", text)
    if m2:
        part = m2.group(2) or ""
        if part == "은":
            repl = m2.group(1) + "건"
        elif part == "을":
            repl = m2.group(1) + "거"
        elif part == "이":
            repl = m2.group(1) + "게"
        else:
            repl = m2.group(1) + "거"
        awk = text[: m2.start()] + repl + text[m2.end() :]
        candidates.append(("v6_dep_geo", awk))

    # 3) ~할 때 -> ~할때
    m3 = re.search(r"([가-힣]+(?:할|될|볼|올|갈|줄|쓸))\s+때(?=[가-힣\s,.!?]|$)", text)
    if m3:
        awk = text[: m3.start()] + m3.group(1) + "때" + text[m3.end() :]
        candidates.append(("v6_dep_ttae", awk))

    # 4) 클릭 시 / 선택 시 / 입력 시 -> 클릭시 / 선택시 / 입력시
    m4 = re.search(r"(?<![가-힣])(클릭|선택|입력|삭제|저장|완료|실행|사용|변경|생성|수정|업로드|다운로드|로그인)\s+시(?=\s|$|[,.])", text)
    if m4:
        awk = text[: m4.start()] + m4.group(1) + "시" + text[m4.end() :]
        candidates.append(("v6_dep_si", awk))

    # 5) ~할 거예요 -> ~할거에요 / ~할 거에요
    m5 = re.search(r"([가-힣]+(?:할|될|볼|올|갈|줄|쓸))\s+거예요", text)
    if m5:
        awk = text[: m5.start()] + m5.group(1) + rng.choice(["거에요", " 거에요"]) + text[m5.end() :]
        candidates.append(("v6_dep_geoyeyo", awk))

    # 6) ~하는 중 -> ~하는중 / 진행 중 -> 진행중
    m6 = re.search(r"(?<![가-힣])(로딩|처리|진행|동기화|업로드|다운로드|연결|대기|검색|저장|전송|설치|업데이트)\s+중(?![가-힣])", text)
    if m6:
        awk = text[: m6.start()] + m6.group(1) + "중" + text[m6.end() :]
        candidates.append(("v6_dep_jung", awk))

    if not candidates:
        return None
    kind, awk = rng.choice(candidates)
    return (kind, awk) if awk != text else None


def make_ortho_loanword_defect(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Inject a single realistic Korean orthography, detached copula, or loanword typo."""
    candidates: list[tuple[str, str]] = []

    if "거예요" in text:
        candidates.append(("v6_ortho_geoyeyo", text.replace("거예요", "거에요", 1)))
    if "됐" in text:
        candidates.append(("v6_ortho_doet", text.replace("됐", "됬", 1)))
    if "개수" in text:
        candidates.append(("v6_ortho_gaesu", text.replace("개수", "갯수", 1)))
    if "액세스" in text:
        candidates.append(("v6_ortho_access", text.replace("액세스", "엑세스", 1)))
    if "할게요" in text:
        candidates.append(("v6_ortho_halgeyo", text.replace("할게요", "할께요", 1)))
    if "돼서" in text:
        candidates.append(("v6_ortho_dwaeseo", text.replace("돼서", "되서", 1)))
    if "안 돼요" in text:
        candidates.append(("v6_ortho_andwaeyo", text.replace("안 돼요", "안되요", 1)))

    # Detached copula: <받침글자>이에요 -> <받침글자> 이에요
    mc = re.search(r"([가-힣])이에요(?![가-힣])", text)
    if mc and _has_batchim(mc.group(1)):
        awk = text[: mc.start()] + mc.group(1) + " 이에요" + text[mc.end() :]
        candidates.append(("v6_ortho_detached_ieyo", awk))

    # Loanword typo
    for good, bad in LOANWORD_TYPOS:
        if good in text:
            candidates.append(("v6_loanword_typo", text.replace(good, bad, 1)))
            break

    # Stray single lowercase ASCII char typo on short Hangul labels (<= 16 chars)
    if not candidates and 4 <= len(text) <= 16 and re.search(r"[가-힣]{2,}$", text):
        typo_ch = rng.choice("rsdfqwezx")
        candidates.append(("v6_stray_ascii", text + typo_ch))

    if not candidates:
        return None
    kind, awk = rng.choice(candidates)
    return (kind, awk) if awk != text else None


def make_haeyo_calque_defect(text: str, rng: random.Random) -> tuple[str, str] | None:
    """Inject verbose English-to-Korean calque defects while preserving 해요체/합니다체 register."""
    candidates: list[tuple[str, str]] = []

    # 1) ~하려면 -> ~하기를 원하시면
    m1 = re.search(r"([가-힣]+)하려면(?=\s|,|$)", text)
    if m1:
        awk = text[: m1.start()] + m1.group(1) + "하기를 원하시면" + text[m1.end() :]
        candidates.append(("v6_calque_wonhasimyeon", awk))

    # 2) ~하고 싶으면 / ~하고 싶다면 -> ~하기를 원하시면
    m2 = re.search(r"([가-힣]+)\s*하고\s*싶(?:으면|다면)", text)
    if m2:
        awk = text[: m2.start()] + m2.group(1) + "하기를 원하시면" + text[m2.end() :]
        candidates.append(("v6_calque_wonhasimyeon", awk))

    # 3) ~을/를 삭제할까요? / ~을/를 삭제하시겠어요? -> 정말로 ~을/를 제거할까요? / 정말로 ~을/를 삭제하기를 원하시나요?
    m3 = re.search(r"^(.{3,40})(삭제|지우|초기화|제거)(할까요|하시겠어요|하시겠습니까)\?$", text)
    if m3:
        prefix, verb, end = m3.group(1), m3.group(2), m3.group(3)
        if not prefix.startswith("정말로"):
            opt = rng.choice([
                f"정말로 {prefix}제거{end}?",
                f"정말로 {prefix}{verb}하기를 원하시나요?",
            ])
            candidates.append(("v6_calque_jeongmallo_q", opt))

    # 4) ~에서 모든 ~ -> ~부터 모든 ~ (literal 'from' calque)
    m4 = re.search(r"([가-힣]{2,8})에서\s+모든\s+", text)
    if m4:
        awk = text[: m4.start()] + m4.group(1) + "부터 모든 " + text[m4.end() :]
        candidates.append(("v6_calque_buteo", awk))

    # 5) 같은 ~의 -> 같은 ~을 가진 모든
    m5 = re.search(r"같은\s+([가-힣]{2,6})의\s+([가-힣]{2,6})", text)
    if m5:
        n1, n2 = m5.group(1), m5.group(2)
        part = "을" if _has_batchim(n1[-1]) else "를"
        awk = text[: m5.start()] + f"같은 {n1}{part} 가진 모든 {n2}들" + text[m5.end() :]
        candidates.append(("v6_calque_gajin", awk))

    # 6) ~할 수 있어요 / ~할 수 있습니다 -> ~하는 것이 가능해요 / ~하는 것이 가능합니다
    m6 = re.search(r"([가-힣]+)할\s+수\s+(있어요|있습니다)([.!?]?)$", text)
    if m6:
        end = "가능해요" if m6.group(2) == "있어요" else "가능합니다"
        awk = text[: m6.start()] + f"{m6.group(1)}하는 것이 {end}{m6.group(3)}"
        candidates.append(("v6_calque_ganeung", awk))

    # 7) ~이/가 없어요 / 없습니다 -> ~이/가 존재하지 않아요 / 발견되지 않았어요
    m7 = re.search(r"([가-힣]+[이가])\s+없(어요|습니다)([.!?]?)$", text)
    if m7:
        if m7.group(2) == "어요":
            rep = rng.choice(["발견되지 않았어요", "존재하지 않아요"])
        else:
            rep = rng.choice(["발견되지 않았습니다", "존재하지 않습니다"])
        awk = text[: m7.start()] + f"{m7.group(1)} {rep}{m7.group(3)}"
        candidates.append(("v6_calque_not_found", awk))

    if not candidates:
        return None
    kind, awk = rng.choice(candidates)
    return (kind, awk) if awk != text else None


def load_eval_blocked_texts() -> set[str]:
    """Collect every exact text from all 4 evaluation benchmarks for zero-overlap enforcement."""
    blocked: set[str] = set()
    for p in (
        Path("eval/holdout.jsonl"),
        Path("eval/naturalness.jsonl"),
        Path(".private-data/corpus_v2/real_ui_sample_55.jsonl"),
        Path(".private-data/corpus_v2/baseline/test.jsonl"),
    ):
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("text", "ko", "before", "after"):
                    v = r.get(k)
                    if isinstance(v, str) and v.strip():
                        blocked.add(v.strip())
    return blocked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build minimal_pairs_v6 & hard_neg_pairs_v6 (zero-leakage).")
    ap.add_argument("--v5-dir", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v5"))
    ap.add_argument("--baseline-dir", type=Path, default=Path(".private-data/corpus_v2/baseline"))
    ap.add_argument("--survived-keep", type=Path, default=Path(".private-data/corpus_v2/survived_keep.jsonl"))
    ap.add_argument("--out", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v6"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    blocked_texts = load_eval_blocked_texts()

    test_rows = [json.loads(l) for l in (args.baseline_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [json.loads(l) for l in (args.baseline_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_repos = {r["repo"] for r in test_rows}
    blocked_repos = test_repos | {"usememos/memos"}  # exclude test + val repo

    v5_mp = [json.loads(l) for l in (args.v5_dir / "minimal_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v5_hn = [json.loads(l) for l in (args.v5_dir / "hard_neg_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Verify v5 inputs have zero blocked repos
    assert not ({r["repo"] for r in v5_mp} & blocked_repos), "v5_mp leaked blocked repo!"
    assert not ({r["repo"] for r in v5_hn} & blocked_repos), "v5_hn leaked blocked repo!"

    # Collect clean UI string pool from v5 + survived_keep (non-blocked repos only)
    clean_pool: list[dict[str, Any]] = []
    seen_clean: set[str] = set()
    for r in v5_mp:
        t = r["natural_ko"].strip()
        if t and t not in seen_clean and t not in blocked_texts:
            seen_clean.add(t)
            clean_pool.append({
                "repo": r["repo"],
                "domain": r.get("domain", "ui"),
                "component_type": r.get("component_type", "general"),
                "en": r.get("en"),
                "text": t,
            })
    for r in v5_hn:
        for k in ("natural_a", "natural_b"):
            t = (r.get(k) or "").strip()
            if t and t not in seen_clean and t not in blocked_texts:
                seen_clean.add(t)
                clean_pool.append({
                    "repo": r["repo"],
                    "domain": r.get("domain", "ui"),
                    "component_type": r.get("component_type", "general"),
                    "en": r.get("en"),
                    "text": t,
                })
    if args.survived_keep.exists():
        for ln in args.survived_keep.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("repo") in blocked_repos:
                continue
            t = (r.get("text") or r.get("ko") or "").strip()
            if t and 4 <= len(t) <= 120 and t not in seen_clean and t not in blocked_texts:
                seen_clean.add(t)
                clean_pool.append({
                    "repo": r["repo"],
                    "domain": r.get("domain", "ui"),
                    "component_type": r.get("component_type", "general"),
                    "en": r.get("en"),
                    "text": t,
                })

    out_mp: list[dict[str, Any]] = []
    out_hn: list[dict[str, Any]] = list(v5_hn)
    seen_mp_pairs: set[tuple[str, str]] = set()
    seen_hn_pairs: set[tuple[str, str]] = {
        tuple(sorted((r["natural_a"].strip(), r["natural_b"].strip()))) for r in out_hn
    }

    def add_mp(base: dict[str, Any], nat: str, awk: str, style: str) -> bool:
        nat, awk = nat.strip(), awk.strip()
        if not nat or not awk or nat == awk:
            return False
        if nat in blocked_texts or awk in blocked_texts:
            return False
        key = (nat, awk)
        if key in seen_mp_pairs:
            return False
        seen_mp_pairs.add(key)
        out_mp.append({
            "repo": base["repo"],
            "domain": base.get("domain", "ui"),
            "component_type": base.get("component_type", "general"),
            "en": base.get("en"),
            "style": style,
            "natural_ko": nat,
            "awkward_ko": awk,
        })
        return True

    def add_hn(base: dict[str, Any], a: str, b: str, source: str) -> bool:
        a, b = a.strip(), b.strip()
        if not a or not b or a == b:
            return False
        if a in blocked_texts or b in blocked_texts:
            return False
        key = tuple(sorted((a, b)))
        if key in seen_hn_pairs:
            return False
        seen_hn_pairs.add(key)
        out_hn.append({
            "repo": base["repo"],
            "domain": base.get("domain", "ui"),
            "component_type": base.get("component_type", "general"),
            "en": base.get("en"),
            "natural_a": a,
            "natural_b": b,
            "source": source,
        })
        return True

    # ── 1) Keep v5 pairs, fixing register drift where natural=haeyo & awkward=hapsyo ──
    fixed_drift = 0
    mirrored_haeyo = 0
    for r in v5_mp:
        nat = r["natural_ko"].strip()
        awk = r["awkward_ko"].strip()
        rn, ra = register_of(nat), register_of(awk)

        if rn == "haeyo" and ra == "hapsyo":
            awk_h = to_haeyo(awk)
            if register_of(awk_h) == "haeyo" and awk_h != nat:
                # Replace register-drifted awkward with register-matched 해요체 version!
                add_mp(r, nat, awk_h, r.get("style", "v5") + "_parity_fix")
                fixed_drift += 1
                continue
        # Keep original v5 pair
        add_mp(r, nat, awk, r.get("style", "v5"))

        # Create matched 해요체 mirror when BOTH sides cleanly convert from 합니다체 -> 해요체
        if rn == "hapsyo" and ra == "hapsyo":
            nat_h = to_haeyo(nat)
            awk_h = to_haeyo(awk)
            if register_of(nat_h) == "haeyo" and register_of(awk_h) == "haeyo" and nat_h != awk_h:
                if add_mp(r, nat_h, awk_h, "v6_haeyo_mirror"):
                    mirrored_haeyo += 1

    # Add (합니다체, 해요체) register-invariance hard negatives (cap at 180)
    reg_hn_candidates = list(clean_pool)
    rng.shuffle(reg_hn_candidates)
    reg_hn_added = 0
    for item in reg_hn_candidates:
        if reg_hn_added >= 180:
            break
        t = item["text"]
        if register_of(t) == "hapsyo":
            th = to_haeyo(t)
            if register_of(th) == "haeyo" and th != t:
                if add_hn(item, t, th, "v6_register_invariance"):
                    reg_hn_added += 1

    # Build expanded clean pool including 해요체 variants for defect synthesis
    synth_sources: list[dict[str, Any]] = []
    for item in clean_pool:
        synth_sources.append(item)
        if register_of(item["text"]) == "hapsyo":
            th = to_haeyo(item["text"])
            if register_of(th) == "haeyo" and th != item["text"] and th not in blocked_texts:
                synth_sources.append({**item, "text": th})
    rng.shuffle(synth_sources)

    # ── 2) Dependent-noun spacing & colloquial contractions (target ~140) ──
    dep_added = 0
    for item in synth_sources:
        if dep_added >= 140:
            break
        res = make_dep_noun_defect(item["text"], rng)
        if res:
            style, awk = res
            if add_mp(item, item["text"], awk, style):
                dep_added += 1

    # Also add colloquial '새로운거/만드는건' pairs derived from clean train-repo noun labels
    train_repos_list = [r for r in sorted({x["repo"] for x in v5_mp}) if r not in {"excalidraw/excalidraw", "wallabag/wallabag"}]
    colloquial_templates = [
        ("항목이 없어요. 새로 하나 만들어 볼까요?", "항목이 없어요, 새로운거 하나 만드는건 어때요?"),
        ("등록된 프로젝트가 없어요. 새 프로젝트를 만들어 보세요.", "등록된 프로젝트가 없어요, 새로운거 하나 만드는건 어때요?"),
        ("저장된 북마크가 없어요. 새로 추가해 보세요.", "저장된 북마크가 없어요, 새로운거 추가하는건 어때요?"),
        ("연결된 채널이 없어요. 새 채널을 만들어 볼까요?", "연결된 채널이 없어요, 새로운거 만드는건 어때요?"),
        ("생성된 토큰이 없어요. 새로 발급해 보세요.", "생성된 토큰이 없어요, 새로운거 만드는거 어때요?"),
        ("표시할 메모가 없어요. 새 메모를 작성해 보세요.", "표시할 메모가 없어요, 새로운거 쓰는건 어때요?"),
        ("설정된 규칙이 없어요. 새로 만들어 볼까요?", "설정된 규칙이 없어요, 새로운거 하나 만드는건 어때요?"),
        ("선택한 항목을 복사합니다.", "선택한거를 복사합니다."),
        ("저장한 내용을 불러올 수 있어요.", "저장한거를 불러올수 있어요."),
        ("새 문서를 만드는 것이 좋아요.", "새로운거 만드는건 좋아요."),
        ("필요한 항목만 고르는 것이 좋아요.", "필요한거만 고르는게 좋아요."),
        ("기존 설정을 바꾸는 것이 안전해요.", "기존거를 바꾸는건 안전해요."),
        ("변경한 내용을 되돌릴 수 없어요.", "변경한거를 되돌릴수 없어요."),
        ("업로드할 파일을 선택해 주세요.", "업로드할거를 선택해 주세요."),
        ("삭제한 항목은 복구할 수 없어요.", "삭제한거는 복구할수 없어요."),
        ("검색할 키워드를 입력해 주세요.", "검색할거를 입력해 주세요."),
    ]
    for i, (nat, awk) in enumerate(colloquial_templates):
        repo = train_repos_list[i % len(train_repos_list)]
        if add_mp({"repo": repo, "domain": "ui", "component_type": "general"}, nat, awk, "v6_colloquial_geo"):
            dep_added += 1

    # ── 3) Orthography, detached copula & loanword typos (target ~140, cap stray_ascii at 20) ──
    rng.shuffle(synth_sources)
    ortho_added = 0
    stray_added = 0
    for item in synth_sources:
        if ortho_added >= 140:
            break
        res = make_ortho_loanword_defect(item["text"], rng)
        if res:
            style, awk = res
            if style == "v6_stray_ascii" and stray_added >= 20:
                continue
            if add_mp(item, item["text"], awk, style):
                ortho_added += 1
                if style == "v6_stray_ascii":
                    stray_added += 1

    # ── 4) Verbose English calques in 해요체 & 합니다체 (target ~140) ──
    rng.shuffle(synth_sources)
    calque_added = 0
    for item in synth_sources:
        if calque_added >= 140:
            break
        res = make_haeyo_calque_defect(item["text"], rng)
        if res:
            style, awk = res
            if add_mp(item, item["text"], awk, style):
                calque_added += 1

    # Balanced 해요체 calque templates from generic UI actions (strictly train repos)
    haeyo_calque_templates = [
        ("모든 기록을 삭제할까요?", "정말로 모든 기록을 제거할까요?"),
        ("이 계정의 모든 데이터를 삭제할까요?", "정말로 이 계정부터 모든 데이터를 제거할까요?"),
        ("이 프로젝트의 모든 로그를 삭제할까요?", "정말로 이 프로젝트부터 모든 로그를 제거할까요?"),
        ("설정을 가져올까요? 파일 내용을 다시 확인해 주세요.", "정말로 설정을 가져올까요? 정확한 설정 파일인지 다시 확인해주세요."),
        ("이 워크스페이스의 모든 멤버를 삭제할까요?", "정말로 이 워크스페이스부터 모든 멤버들을 제거할까요?"),
        ("같은 이름의 항목을 건너뛰려면 '건너뛰기'를 눌러 주세요.", "같은 이름을 가진 모든 항목들을 건너뛰기를 원하시면, '건너뛰기'를 눌러주세요."),
        ("중복된 문서를 건너뛰려면 '유지'를 선택해 주세요.", "중복된 제목을 가진 모든 문서들을 건너뛰기를 원하시면, '유지'를 선택해주세요."),
        ("기존 데이터를 덮어쓰려면 '확인'을 눌러 주세요.", "기존 데이터를 덮어쓰기를 원하시면, '확인'을 눌러주세요."),
        ("모든 캐시를 비울까요?", "정말로 모든 캐시들을 제거할까요?"),
        ("선택한 폴더의 모든 파일을 삭제할까요?", "정말로 선택한 폴더부터 모든 파일들을 제거할까요?"),
        ("연결된 기기의 모든 세션을 종료할까요?", "정말로 연결된 기기부터 모든 세션들을 제거할까요?"),
        ("이 저장소의 모든 웹훅을 삭제할까요?", "정말로 이 저장소부터 모든 웹훅들을 제거할까요?"),
    ]
    for i, (nat, awk) in enumerate(haeyo_calque_templates):
        repo = train_repos_list[(i + 3) % len(train_repos_list)]
        if add_mp({"repo": repo, "domain": "ui", "component_type": "modal_body"}, nat, awk, "v6_calque_haeyo_tmpl"):
            calque_added += 1

    # ── 5) Untranslated English phrase/clause leaks + Clean Tech-Term Hard Negatives ──
    # 5a) Parenthetical English leaks on short clean Korean labels
    short_labels = [x for x in clean_pool if 4 <= len(x["text"]) <= 22 and "(" not in x["text"] and register_of(x["text"]) == "other"]
    rng.shuffle(short_labels)
    en_leak_added = 0
    for i, item in enumerate(short_labels[:60]):
        ko_p, en_p = EN_PAREN_LEAKS[i % len(EN_PAREN_LEAKS)]
        nat = f"{item['text']} {ko_p}"
        awk = f"{item['text']} {en_p}"
        if add_mp(item, nat, awk, "v6_en_paren_leak"):
            en_leak_added += 1

    # 5b) English multi-word / possessive phrase leaks in 해요체 & 합니다체 sentences
    endings = ["지원해요.", "설정해요.", "확인해요.", "관리할 수 있어요.", "저장합니다.", "변경할 수 있습니다."]
    for i, (ko_ph, en_ph) in enumerate(EN_PHRASE_LEAKS):
        for j, end in enumerate(endings[:3]):
            repo = train_repos_list[(i * 3 + j) % len(train_repos_list)]
            nat = f"{ko_ph} {end}"
            awk = f"{en_ph} {end}"
            if add_mp({"repo": repo, "domain": "ui", "component_type": "general"}, nat, awk, "v6_en_phrase_leak"):
                en_leak_added += 1

    # 5c) Clean English tech-term Hard Negatives (crucial so API/URL/GitHub/SMS/OAuth never trigger FP!)
    tech_clean = [x for x in clean_pool if CLEAN_TECH_TERM_RE.search(x["text"])]
    rng.shuffle(tech_clean)
    tech_hn_added = 0
    for item in tech_clean:
        if tech_hn_added >= 90:
            break
        t = item["text"]
        alt = to_haeyo(t) if register_of(t) == "hapsyo" else None
        if not alt or alt == t:
            # Create a natural synonym pair preserving the exact English tech term
            for src_w, dst_w in (("설정", "구성"), ("입력", "기입"), ("저장", "보관"), ("확인", "점검"), ("오류", "에러"), ("사용자", "유저")):
                if src_w in t:
                    alt = t.replace(src_w, dst_w, 1)
                    break
        if alt and alt != t:
            if add_hn(item, t, alt, "v6_clean_tech_term_hn"):
                tech_hn_added += 1

    # Also add clean 해요체 tech-term hard negatives explicitly
    clean_tech_hn_templates = [
        ("GitHub 계정으로 로그인해요.", "GitHub 계정으로 로그인합니다."),
        ("API 토큰을 안전하게 보관해 주세요.", "API 토큰을 안전하게 보관하세요."),
        ("Webhook URL을 입력해 주세요.", "Webhook URL을 입력하세요."),
        ("SMS 알림 템플릿에 다음 변수를 넣을 수 있어요.", "SMS 알림 템플릿에 다음 변수를 넣을 수 있습니다."),
        ("OAuth 인증 정보를 확인해 주세요.", "OAuth 인증 정보를 확인하세요."),
        ("Docker 컨테이너 상태를 확인할 수 있어요.", "Docker 컨테이너 상태를 확인할 수 있습니다."),
        ("JSON 형식으로 내보낼 수 있어요.", "JSON 형식으로 내보낼 수 있습니다."),
        ("SSL 인증서 만료 전에 알림을 보내요.", "SSL 인증서 만료 전에 알림을 보냅니다."),
        ("SMTP 서버 주소를 입력해 주세요.", "SMTP 서버 주소를 입력하세요."),
        ("2FA 인증 코드를 입력해 주세요.", "2FA 인증 코드를 입력하세요."),
        ("Markdown 문법을 지원해요.", "Markdown 문법을 지원합니다."),
        ("DNS 레코드를 자동으로 조회해요.", "DNS 레코드를 자동으로 조회합니다."),
        ("Cloudflare 터널 연결이 완료되었어요.", "Cloudflare 터널 연결이 완료되었습니다."),
        ("HTTP 상태 코드가 200이면 정상으로 표시해요.", "HTTP 상태 코드가 200이면 정상으로 표시합니다."),
        ("CSV 파일로 데이터를 가져올 수 있어요.", "CSV 파일로 데이터를 가져올 수 있습니다."),
        ("Icon URL을 입력하면 프로필 이미지가 바뀌어요.", "Icon URL을 입력하면 프로필 이미지가 바뀝니다."),
    ]
    for i, (a, b) in enumerate(clean_tech_hn_templates):
        repo = train_repos_list[i % len(train_repos_list)]
        if add_hn({"repo": repo, "domain": "ui", "component_type": "general"}, a, b, "v6_clean_tech_haeyo_hn"):
            tech_hn_added += 1

    # ── Final strict leakage assertion ──
    all_out_repos = {r["repo"] for r in out_mp} | {r["repo"] for r in out_hn}
    assert not (all_out_repos & blocked_repos), f"LEAKED REPOS: {all_out_repos & blocked_repos}"
    all_out_texts = (
        {r["natural_ko"] for r in out_mp}
        | {r["awkward_ko"] for r in out_mp}
        | {r["natural_a"] for r in out_hn}
        | {r["natural_b"] for r in out_hn}
    )
    leaked_texts = all_out_texts & blocked_texts
    assert not leaked_texts, f"LEAKED TEXTS ({len(leaked_texts)}): {list(leaked_texts)[:5]}"

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "minimal_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for r in out_mp:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (args.out / "hard_neg_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for r in out_hn:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    nat_reg = Counter(register_of(r["natural_ko"]) for r in out_mp)
    awk_reg = Counter(register_of(r["awkward_ko"]) for r in out_mp)
    summary = {
        "minimal_pairs_total": len(out_mp),
        "hard_neg_pairs_total": len(out_hn),
        "breakdown": {
            "v5_drift_fixed": fixed_drift,
            "v6_haeyo_mirror": mirrored_haeyo,
            "v6_dep_noun": dep_added,
            "v6_ortho_loanword": ortho_added,
            "v6_calque": calque_added,
            "v6_en_leak": en_leak_added,
            "v6_register_hn": reg_hn_added,
            "v6_clean_tech_hn": tech_hn_added,
        },
        "register_balance": {
            "natural_ko": dict(nat_reg),
            "awkward_ko": dict(awk_reg),
        },
        "styles": dict(Counter(r["style"] for r in out_mp)),
        "leakage_check": {"blocked_repos_overlap": 0, "eval_texts_overlap": 0},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
