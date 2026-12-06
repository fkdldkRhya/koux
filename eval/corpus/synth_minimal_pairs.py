#!/usr/bin/env python3
"""Synthesize train-only Korean UX Minimal Pairs & Style Hard-Negatives from Pre-2023 MIT/Apache-2.0 repos.

Two modes:
- `--mode awkward` (default): single-direction controlled degradation producing
  `(natural_ko [label=0], awkward_ko [label=1])` pairs preserving exact placeholders,
  numbers, meaning, politeness register, and trailing-period parity.
- `--mode hard-neg`: produces `(natural_ko [label=0], natural_alt_ko [label=0])`
  stylistic/honorific/synonym paraphrases where BOTH strings are natural Korean,
  teaching KoELECTRA NOT to overcorrect valid stylistic variations.

Strict leakage & license hygiene:
- Automatically excludes every repository in `--baseline-report`'s `test_repos` plus
  any `--exclude-repo` (e.g. validation repos).
- Verifies commit-time SPDX (`MIT` or `Apache-2.0`) at `--cutoff` (default 2023-06-30).
- Content-hashed resume cache (`sha1(repo|ko)`) allows expanding `--target-seeds` and
  `--max-per-repo` seamlessly while reusing 100% of previously generated outputs.
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mine_pre_ai as m  # noqa: E402

from koux.adapters.openai_compat import OpenAICompatAdapter  # noqa: E402
from koux.config import Settings  # noqa: E402
from koux.jsonparse import extract_json  # noqa: E402
from koux.naturalness import detect_awkward  # noqa: E402
from koux.types import ComponentType  # noqa: E402

STYLES = (
    "awkward_passive",
    "literal_calque",
    "nominalized_verbose",
    "clumsy_ui_phrasing",
)

STYLE_SHORT = {
    "awkward_passive": "영어 수동태·피동 직역(~이 선택되었습니다, ~가 제공되었습니다, ~에 의해 ~됨, ~될 것입니다)",
    "literal_calque": "영어 문장 구조 직역(정말로 ~하기를 원하시나요, ~로부터 ~를 제거, ~하는 것이 가능합니다, ~을 갖는)",
    "nominalized_verbose": "과도한 명사화·장황한 문어체(~의 수행에 실패하였습니다, ~의 변경을 요청, ~에 대한 ~를 수행)",
    "clumsy_ui_phrasing": "부자연스러운 어순·어색한 동사/구어·직역 어휘(정상 값 이에요, 새로운 것을 생성하시겠습니까, ~가 발견되지 않았습니다)",
    # Targeted v5 short UI label defect styles (4-13 chars)
    "short_truncated_verb": "목적어+조사 뒤에 서술어가 잘린 어색한 라벨 (예: '비밀번호 입력'→'암호를 입력', '파일 선택'→'파일을 선택', '댓글 작성'→'댓글을 작성')",
    "short_redundant_plural": "영어 복수형 직역의 불필요한 '~들'·'~개의 ~들' (예: '반응 {{count}}개'→'{{count}}개의 반응들', '새 파일'→'새로운 파일들')",
    "short_literal_ui": "영어 단어를 그대로 직역한 부자연스러운 UI 라벨 (예: '더 불러오기'→'더 많은 로드', '미리보기 로딩 중'→'미리보기를 로드하는 중')",
    "short_clumsy_passive": "짧은 문구에 불필요한 이중피동·번역투 삽입 (예: '삭제된 항목'→'삭제되어진 항목', '선택 항목'→'선택되어진 항목')",
    # Targeted v5 grammar/plural defect styles (10-55 chars)
    "dependent_noun_spacing": "의존명사(거/건/것/수/데) 띄어쓰기 오류·구어체 혼용 (예: '새 항목을 만드는 일'→'새로운거 만드는건', '할 수 없어요'→'할수 없어요', '저장한 것을'→'저장한것을')",
    "redundant_plural_calque": "영어 복수형 직역의 불필요한 '~들' / '~개의 ~들' 중첩 (예: '선택한 항목 {n}개'→'선택된 {n}개의 항목들', '변경 사항 저장'→'변경사항들을 저장')",
}

TARGETED_SHORT_STYLES = (
    "short_truncated_verb",
    "short_redundant_plural",
    "short_literal_ui",
    "short_clumsy_passive",
)

TARGETED_GRAMMAR_STYLES = (
    "dependent_noun_spacing",
    "redundant_plural_calque",
    "awkward_passive",
    "clumsy_ui_phrasing",
)

HARD_NEG_STYLES = (
    "honorific_shift",
    "synonym_brand",
    "concise_ui",
    "polite_ui",
)

HARD_NEG_SHORT_STYLES = (
    "short_noun_alt",
    "short_synonym_alt",
    "short_polite_alt",
)

HARD_NEG_DESC = {
    "honorific_shift": "해요체 ↔ 합니다체 자연스러운 종결어미 전환 (의미·자연스러움 유지)",
    "synonym_brand": "자연스러운 UI 유의어/외래어 교체 (예: 사용자↔유저, 에러↔오류, 삭제↔지우기, 항목↔기록)",
    "concise_ui": "간결하지만 완전히 자연스러운 한국어 UI 문구로 다듬기",
    "polite_ui": "부드럽고 친절하지만 번역투가 전혀 없는 자연스러운 UI 문구로 바꾸기",
    "short_noun_alt": "짧은 명사형 UI 라벨의 자연스러운 다른 표기 (예: '비밀번호 입력'↔'비밀번호 입력하기', '연결 중지'↔'연결 끊기')",
    "short_synonym_alt": "짧은 UI 라벨의 자연스러운 유의어 교체 (예: '마지막 업데이트'↔'최근 업데이트', '새 파일'↔'신규 파일')",
    "short_polite_alt": "짧은 UI 라벨을 자연스럽고 완전한 한국어 안내로 바꾸기 (예: '댓글 작성하기'↔'댓글 쓰기', '더 불러오기'↔'더 보기')",
}

META_PREFIX_RE = re.compile(r"^(?:원문|수정|자연스러운|어색한|번역|결과)\s*[:：]|```")
HONORIFIC_TAIL_RE = re.compile(r"(?:하시겠습니까|하시겠어요|하십시오|하세요|해\s*주세요|해주세요|합니다|해요|습니다|어요|아요|됩니다|돼요)[.!?]?$")

SYSTEM_PROMPT_AWKWARD = """\
너는 한국어 UI/UX 번역투 탐지 모델 학습용 '어색한 번역투 대조쌍(Minimal Pair)' 생성기다.
입력으로 실제 오픈소스 UI의 영어 원문(en), 한국어 문구(ko), 목표 결함 유형(style)이 주어진다.
각 항목에 대해 `ko`와 **의미·플레이스홀더·숫자는 100% 같지만, 한국인 UX 라이터가 보면 분명히 고치고 싶은 어색한 번역투/기계번역 문장** `awkward_ko`를 1개 생성하라.

절대 금지 사항:
1) 단순 존댓말/말투 변경 금지 (예: '삭제하시겠어요?' → '삭제하시겠습니까?' 금지. 둘 다 자연스러움!)
2) 단순 유의어 교체 금지 (예: '일치하는 항목이 없습니다' → '일치하는 기록이 없습니다' 금지. 둘 다 자연스러움!)
3) 플레이스홀더({{x}}, {0}, %s, <tag> 등)와 숫자는 한 글자도 바꾸지 말고 그대로 유지할 것.
4) '당신의', '성공적으로', '복구될 수 없' 같은 단순 키워드만 기계적으로 붙이지 말고, 지정된 `style`에 맞게 문장 구조 자체를 어색한 번역투로 바꿀 것.
5) 길이는 `ko`의 0.75~1.55배 범위로 비슷하게 유지할 것.
6) `ko`의 말투(해요체/합니다체)와 끝 마침표(.) 유무를 그대로 유지하고, 억지로 '~하십시오'체로 바꾸거나 마침표를 추가하지 말 것.

4가지 style 예시:
입력:
{"items": [
  {"idx": 0, "en": "3 files selected.", "ko": "파일 3개를 선택했어요.", "style": "awkward_passive"},
  {"idx": 1, "en": "Are you sure you want to delete all events?", "ko": "모든 이벤트를 삭제할까요?", "style": "literal_calque"},
  {"idx": 2, "en": "Failed to upload the file.", "ko": "파일을 업로드하지 못했습니다.", "style": "nominalized_verbose"},
  {"idx": 3, "en": "No matching items found.", "ko": "일치하는 항목이 없습니다.", "style": "clumsy_ui_phrasing"}
]}
출력:
{"items": [
  {"idx": 0, "awkward_ko": "3개의 파일이 선택되었습니다."},
  {"idx": 1, "awkward_ko": "정말로 모든 이벤트를 제거하기를 원하시나요?"},
  {"idx": 2, "awkward_ko": "파일의 업로드 수행에 실패하였습니다."},
  {"idx": 3, "awkward_ko": "일치하는 항목이 발견되지 않았습니다."}
]}

반드시 {"items": [{"idx": 0, "awkward_ko": "..."}]} 형태의 JSON만 출력하라.
"""

SYSTEM_PROMPT_AWKWARD_SHORT = """\
너는 한국어 UI/UX 짧은 라벨·버튼·플레이스홀더 결함 탐지 학습용 대조쌍(Minimal Pair) 생성기다.
입력으로 짧은 오픈소스 UI 문구(4~13자)의 영어 원문(en), 자연스러운 한국어(ko), 목표 결함 유형(style)이 주어진다.
각 항목에 대해 `ko`와 **의미·플레이스홀더·숫자는 같지만, 실제 한국어 앱에서 보면 어색해서 고치고 싶은 짧은 UI 문구** `awkward_ko`를 1개 생성하라.

절대 금지 사항:
1) 자연스러운 유의어 교체 금지 (예: '비밀번호 입력' → '암호 입력' 금지. 둘 다 자연스러움!)
2) 플레이스홀더({{x}}, {0}, %s 등)와 숫자는 한 글자도 바꾸지 말 것.
3) 문장을 길게 늘리지 말고 원래 길이에 가깝게(최대 1.7배 이내) 짧은 라벨 형태를 유지할 것.

4가지 style 예시:
입력:
{"items": [
  {"idx": 0, "en": "Enter password", "ko": "비밀번호 입력", "style": "short_truncated_verb"},
  {"idx": 1, "en": "{{count}} reactions", "ko": "반응 {{count}}개", "style": "short_redundant_plural"},
  {"idx": 2, "en": "Load more", "ko": "더 불러오기", "style": "short_literal_ui"},
  {"idx": 3, "en": "Deleted items", "ko": "삭제된 항목", "style": "short_clumsy_passive"}
]}
출력:
{"items": [
  {"idx": 0, "awkward_ko": "비밀번호를 입력"},
  {"idx": 1, "awkward_ko": "{{count}}개의 반응들"},
  {"idx": 2, "awkward_ko": "더 많은 로드"},
  {"idx": 3, "awkward_ko": "삭제되어진 항목들"}
]}

반드시 {"items": [{"idx": 0, "awkward_ko": "..."}]} 형태의 JSON만 출력하라.
"""

SYSTEM_PROMPT_AWKWARD_GRAMMAR = """\
너는 한국어 UI/UX 번역투·띄어쓰기·복수형 직역 탐지 모델 학습용 대조쌍(Minimal Pair) 생성기다.
입력으로 실제 오픈소스 UI의 영어 원문(en), 자연스러운 한국어(ko), 목표 결함 유형(style)이 주어진다.
각 항목에 대해 `ko`와 **의미·플레이스홀더·숫자는 100% 같지만, 한국인 UX 라이터가 분명히 교정하고 싶은 결함 문구** `awkward_ko`를 1개 생성하라.

특히 다음 결함을 자연스럽게 재현하라:
- `dependent_noun_spacing`: 의존명사(것/거/건/수/데/때) 띄어쓰기 오류나 구어체 축약 혼용 (예: '새 항목 만들기' → '새로운거 만드는건', '복구할 수 없습니다' → '복구할수 없습니다', '선택한 것을 삭제' → '선택한것을 삭제')
- `redundant_plural_calque`: 영어 복수형 직역으로 불필요한 '~들' / '~개의 ~들' 삽입 (예: '선택한 파일 3개' → '선택된 3개의 파일들', '모든 알림 끄기' → '모든 알림들을 끄기')
- `awkward_passive` / `clumsy_ui_phrasing`: 영어 수동태 직역 또는 부자연스러운 어순

절대 금지 사항:
1) 단순 존댓말 변경이나 자연스러운 유의어 교체 금지.
2) 플레이스홀더({{x}}, {0}, %s, <tag> 등)와 숫자는 한 글자도 바꾸지 말 것.
3) `ko`의 끝 마침표(.) 유무와 말투를 그대로 유지할 것.

반드시 {"items": [{"idx": 0, "awkward_ko": "..."}]} 형태의 JSON만 출력하라.
"""

SYSTEM_PROMPT_HARD_NEG = """\
너는 한국어 UI/UX 과교정 방지(Hard Negative) 데이터셋 생성기다.
입력으로 자연스러운 한국어 UI 문구(ko)와 스타일 변형 방향(style)이 주어진다.
각 항목에 대해 `ko`와 **의미·플레이스홀더·숫자는 100% 같으면서, 둘 다 실무에서 그대로 써도 될 만큼 완전히 자연스러운 다른 한국어 표현** `alt_ko`를 1개 생성하라.

필수 규칙:
1) `alt_ko`에는 번역투·피동·맞춤법 오류·어색한 표현을 절대 넣지 말 것.
2) 플레이스홀더({{x}}, {0}, %s, <tag> 등)와 숫자는 한 글자도 바꾸지 말고 그대로 유지할 것.
3) `alt_ko`는 반드시 `ko`와 다른 문자열이어야 하며, 길이는 비슷하게(0.65~1.5배) 유지할 것.

예시 입력:
{"items": [
  {"idx": 0, "ko": "이 댓글을 삭제하시겠어요?", "style": "honorific_shift"},
  {"idx": 1, "ko": "일치하는 항목이 없습니다.", "style": "synonym_brand"},
  {"idx": 2, "ko": "마지막 업데이트", "style": "short_synonym_alt"},
  {"idx": 3, "ko": "연결 중지", "style": "short_noun_alt"}
]}
예시 출력:
{"items": [
  {"idx": 0, "alt_ko": "이 댓글을 삭제하시겠습니까?"},
  {"idx": 1, "alt_ko": "일치하는 결과가 없습니다."},
  {"idx": 2, "alt_ko": "최근 업데이트"},
  {"idx": 3, "alt_ko": "연결 끊기"}
]}

반드시 {"items": [{"idx": 0, "alt_ko": "..."}]} 형태의 JSON만 출력하라.
"""


def content_key(repo: str, ko: str) -> str:
    return hashlib.sha1(f"{repo}|{ko.strip()}".encode("utf-8")).hexdigest()[:16]


def collect_pre_ai_seeds(
    repos_yaml: Path,
    clones_dir: Path,
    *,
    excluded_repos: set[str],
    cutoff: str = "2023-06-30",
    max_per_repo: int = 250,
    target_seeds: int = 800,
    seed: int = 42,
    styles: tuple[str, ...] = STYLES,
    min_len: int = 14,
    max_len: int = 110,
    min_en_words: int = 4,
) -> list[dict[str, Any]]:
    """Extract clean Pre-2023 MIT/Apache-2.0 (en, ko) UI sentence seeds strictly from non-excluded repos."""
    rng = random.Random(seed)
    cfg = yaml.safe_load(repos_yaml.read_text(encoding="utf-8"))["repos"]

    per_repo: dict[str, list[dict[str, Any]]] = {}
    seen_ko_global: set[str] = set()

    for rc in cfg:
        slug = rc["repo"]
        if slug in excluded_repos:
            continue
        clone_dir = clones_dir / (slug.replace("/", "__") + ".git")
        if not clone_dir.exists():
            continue
        sha = m.run_git(clone_dir, ["rev-list", "-n", "1", f"--before={cutoff} 23:59:59", "HEAD"], check=False).strip()
        if not sha:
            continue
        spdx, _ = m.inspect_spdx_at_commit(clone_dir, sha, {})
        if spdx not in {"MIT", "Apache-2.0"}:
            continue

        files = m.run_git(clone_dir, ["ls-tree", "-r", "--name-only", sha], check=False).splitlines()
        ko_files = [f for f in files if m.is_korean_locale_file(f)]
        repo_rows: list[dict[str, Any]] = []
        domain = rc.get("domain", "ui")

        for kf in ko_files:
            ef = m.find_english_sibling_path(kf, files)
            if not ef:
                continue
            k_txt = m.run_git(clone_dir, ["show", f"{sha}:{kf}"], check=False)
            e_txt = m.run_git(clone_dir, ["show", f"{sha}:{ef}"], check=False)
            k_map = m.parse_locale_blob(kf, k_txt)
            e_map = m.parse_locale_blob(ef, e_txt)
            for key, kv in k_map.items():
                ev = e_map.get(key, "")
                kv, ev = kv.strip(), ev.strip()
                if not kv or not ev or "\n" in kv or "\n" in ev:
                    continue
                if not (min_len <= len(kv) <= max_len) or len(ev.split()) < min_en_words or len(ev) > 170:
                    continue
                if not m.HANGUL_RE.search(kv) or not any(c.isascii() and c.isalpha() for c in ev):
                    continue
                if m.extract_placeholders(kv) != m.extract_placeholders(ev):
                    continue
                if kv in seen_ko_global:
                    continue
                if any(tok in kv for tok in ("당신의", "당신이", "당신은", "당신을", "성공적으로", "되어졌", "발견되지 않았", "제공되었", "하기를 원하", "수행에 실패")):
                    continue
                comp = m.infer_component_type(key, kv)
                try:
                    comp_enum = ComponentType(comp)
                except ValueError:
                    comp_enum = ComponentType.GENERAL
                if detect_awkward(kv, comp_enum):
                    continue
                seen_ko_global.add(kv)
                repo_rows.append({
                    "repo": slug,
                    "commit": sha[:12],
                    "license_spdx": spdx,
                    "domain": domain,
                    "file": kf,
                    "key": key,
                    "component_type": comp,
                    "en": ev,
                    "ko": kv,
                    "ckey": content_key(slug, kv),
                })

        if repo_rows:
            rng.shuffle(repo_rows)
            per_repo[slug] = repo_rows[:max_per_repo]

    selected: list[dict[str, Any]] = []
    repo_order = sorted(per_repo.keys(), key=lambda r: (len(per_repo[r]), r))
    idx_map = {r: 0 for r in repo_order}
    while len(selected) < target_seeds:
        progressed = False
        for r in repo_order:
            i = idx_map[r]
            if i < len(per_repo[r]):
                item = dict(per_repo[r][i])
                item["style"] = styles[len(selected) % len(styles)]
                item["seed_id"] = f"mp_{len(selected):04d}"
                selected.append(item)
                idx_map[r] = i + 1
                progressed = True
                if len(selected) >= target_seeds:
                    break
        if not progressed:
            break

    return selected


def _is_honorific_only_swap(a: str, b: str) -> bool:
    sa = HONORIFIC_TAIL_RE.sub("", a.strip()).strip()
    sb = HONORIFIC_TAIL_RE.sub("", b.strip()).strip()
    return bool(sa) and sa == sb


def validate_minimal_pair(
    seed_row: dict[str, Any],
    awkward_ko: str,
) -> tuple[bool, str, bool]:
    """Validate structural integrity and contrast quality of `(natural_ko, awkward_ko)`."""
    nat = seed_row["ko"].strip()
    awk = awkward_ko.strip()
    en = seed_row["en"].strip()
    style = seed_row.get("style", "")

    if not awk:
        return False, "empty", False
    if "\n" in awk:
        return False, "multiline", False
    if META_PREFIX_RE.search(awk):
        return False, "meta_prefix", False
    if not m.HANGUL_RE.search(awk):
        return False, "no_hangul", False
    if nat == awk:
        return False, "identical", False
    if _is_honorific_only_swap(nat, awk):
        return False, "honorific_only_swap", False

    if m.extract_placeholders(awk) != m.extract_placeholders(en):
        return False, "placeholder_mismatch", False
    if Counter(m.NUMBER_RE.findall(nat)) != Counter(m.NUMBER_RE.findall(awk)):
        return False, "number_mismatch", False

    is_short = len(nat) <= 13
    lo_len, hi_len = (0.55, 1.90) if is_short else (0.65, 1.65)
    len_ratio = len(awk) / max(1, len(nat))
    if not (lo_len <= len_ratio <= hi_len):
        return False, f"len_ratio:{len_ratio:.2f}", False
    lo_sim = 0.18 if is_short else 0.22
    hi_sim = 0.98 if style == "dependent_noun_spacing" else (0.96 if is_short else 0.94)
    sim = difflib.SequenceMatcher(None, nat, awk).ratio()
    if sim < lo_sim or sim > hi_sim:
        return False, f"sim:{sim:.2f}", False

    try:
        comp_enum = ComponentType(seed_row.get("component_type", "general"))
    except ValueError:
        comp_enum = ComponentType.GENERAL
    awk_hits_l3 = bool(detect_awkward(awk, comp_enum))
    return True, "ok", awk_hits_l3


def validate_hard_neg_pair(seed_row: dict[str, Any], alt_ko: str) -> tuple[bool, str]:
    """Validate a natural-to-natural stylistic hard-negative pair `(ko, alt_ko)`."""
    nat = seed_row["ko"].strip()
    alt = alt_ko.strip()
    en = seed_row["en"].strip()

    if not alt:
        return False, "empty"
    if "\n" in alt:
        return False, "multiline"
    if META_PREFIX_RE.search(alt):
        return False, "meta_prefix"
    if not m.HANGUL_RE.search(alt):
        return False, "no_hangul"
    if nat == alt:
        return False, "identical"
    if m.extract_placeholders(alt) != m.extract_placeholders(en):
        return False, "placeholder_mismatch"
    if Counter(m.NUMBER_RE.findall(nat)) != Counter(m.NUMBER_RE.findall(alt)):
        return False, "number_mismatch"

    is_short = len(nat) <= 13
    lo_len, hi_len = (0.55, 1.80) if is_short else (0.60, 1.50)
    len_ratio = len(alt) / max(1, len(nat))
    if not (lo_len <= len_ratio <= hi_len):
        return False, f"len_ratio:{len_ratio:.2f}"
    sim = difflib.SequenceMatcher(None, nat, alt).ratio()
    if sim < (0.20 if is_short else 0.30):
        return False, f"sim:{sim:.2f}"

    try:
        comp_enum = ComponentType(seed_row.get("component_type", "general"))
    except ValueError:
        comp_enum = ComponentType.GENERAL
    if detect_awkward(alt, comp_enum):
        return False, "alt_hits_layer3"
    return True, "ok"


async def synth_batch(
    adapter: OpenAICompatAdapter,
    chunk: list[tuple[int, dict[str, Any]]],
    *,
    mode: str = "awkward",
    style_set: str = "default",
) -> dict[int, str]:
    if mode == "hard-neg":
        payload = [
            {
                "idx": idx,
                "en": row["en"],
                "ko": row["ko"],
                "style": f"{row['style']} ({HARD_NEG_DESC[row['style']]})",
            }
            for idx, row in chunk
        ]
        sys_prompt = SYSTEM_PROMPT_HARD_NEG
        out_field = "alt_ko"
    else:
        payload = [
            {
                "idx": idx,
                "en": row["en"],
                "ko": row["ko"],
                "style": f"{row['style']} ({STYLE_SHORT[row['style']]})",
            }
            for idx, row in chunk
        ]
        if style_set == "targeted_short":
            sys_prompt = SYSTEM_PROMPT_AWKWARD_SHORT
        elif style_set == "targeted_grammar":
            sys_prompt = SYSTEM_PROMPT_AWKWARD_GRAMMAR
        else:
            sys_prompt = SYSTEM_PROMPT_AWKWARD
        out_field = "awkward_ko"

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": json.dumps({"items": payload}, ensure_ascii=False)},
    ]
    raw = await adapter.generate(messages, json_mode=True, temperature=0.35, max_tokens=2400)
    try:
        parsed = extract_json(raw)
    except ValueError:
        return {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        return {}
    out: dict[int, str] = {}
    for item in parsed["items"]:
        if not isinstance(item, dict) or "idx" not in item:
            continue
        try:
            idx = int(item["idx"])
        except (TypeError, ValueError):
            continue
        txt = str(item.get(out_field, "")).strip()
        if txt:
            out[idx] = txt
    return out


def _flush_awkward(
    out_dir: Path,
    seeds: list[dict[str, Any]],
    raw_by_ckey: dict[str, str],
    *,
    excluded_repos: set[str],
    max_layer3_frac: float = 0.15,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for ck in sorted(raw_by_ckey):
            fh.write(json.dumps({"ckey": ck, "awkward_ko": raw_by_ckey[ck]}, ensure_ascii=False) + "\n")

    valid_non_l3: list[dict[str, Any]] = []
    valid_l3: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()

    for s in seeds:
        awk = raw_by_ckey.get(s["ckey"])
        if not awk:
            continue
        nat_s = s["ko"].strip()
        awk_s = awk.strip()
        if not nat_s.endswith(".") and awk_s.endswith(".") and not awk_s.endswith("..."):
            awk_s = awk_s[:-1].rstrip()
        ok, reason, awk_hits_l3 = validate_minimal_pair(s, awk_s)
        if not ok:
            reject_reasons[reason] += 1
            continue
        pair_row = {
            **s,
            "natural_ko": nat_s,
            "awkward_ko": awk_s,
            "awkward_hits_layer3": awk_hits_l3,
        }
        if awk_hits_l3:
            valid_l3.append(pair_row)
        else:
            valid_non_l3.append(pair_row)

    max_l3 = int(len(valid_non_l3) * max_layer3_frac / max(0.01, 1.0 - max_layer3_frac))
    kept_pairs = valid_non_l3 + valid_l3[:max_l3]

    with (out_dir / "minimal_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for p in kept_pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    labeled: list[dict[str, Any]] = []
    for p in kept_pairs:
        base = {
            "repo": p["repo"],
            "component_type": p["component_type"],
            "domain": p["domain"],
            "en": p["en"],
            "pair_id": p["ckey"],
            "style": p["style"],
            "license_spdx": p["license_spdx"],
        }
        labeled.append({
            **base,
            "text": p["natural_ko"],
            "label": 0,
            "defect_kind": "none",
            "after": None,
            "source": "mp_real_natural",
        })
        labeled.append({
            **base,
            "text": p["awkward_ko"],
            "label": 1,
            "defect_kind": p["style"],
            "after": p["natural_ko"],
            "source": "mp_synth_awkward",
        })

    with (out_dir / "minimal_pairs_labeled.jsonl").open("w", encoding="utf-8") as fh:
        for r in labeled:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "mode": "awkward",
        "excluded_repos": sorted(excluded_repos),
        "total_seeds": len(seeds),
        "processed_seeds": sum(1 for s in seeds if s["ckey"] in raw_by_ckey),
        "cached_total": len(raw_by_ckey),
        "valid_non_l3": len(valid_non_l3),
        "valid_l3_total": len(valid_l3),
        "kept_pairs": len(kept_pairs),
        "labeled_rows": len(labeled),
        "style_counts": dict(Counter(p["style"] for p in kept_pairs)),
        "repo_counts": dict(Counter(p["repo"] for p in kept_pairs).most_common()),
        "reject_reasons": dict(reject_reasons),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _flush_hard_neg(
    out_dir: Path,
    seeds: list[dict[str, Any]],
    raw_by_ckey: dict[str, str],
    *,
    excluded_repos: set[str],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_hard_negs.jsonl").open("w", encoding="utf-8") as fh:
        for ck in sorted(raw_by_ckey):
            fh.write(json.dumps({"ckey": ck, "alt_ko": raw_by_ckey[ck]}, ensure_ascii=False) + "\n")

    kept: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()
    for s in seeds:
        alt = raw_by_ckey.get(s["ckey"])
        if not alt:
            continue
        ok, reason = validate_hard_neg_pair(s, alt)
        if not ok:
            reject_reasons[reason] += 1
            continue
        kept.append({
            **s,
            "natural_a": s["ko"].strip(),
            "natural_b": alt.strip(),
            "source": "synth_style_hard_neg",
        })

    with (out_dir / "hard_neg_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for p in kept:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    summary = {
        "mode": "hard-neg",
        "excluded_repos": sorted(excluded_repos),
        "total_seeds": len(seeds),
        "processed_seeds": sum(1 for s in seeds if s["ckey"] in raw_by_ckey),
        "kept_pairs": len(kept),
        "style_counts": dict(Counter(p["style"] for p in kept)),
        "repo_counts": dict(Counter(p["repo"] for p in kept).most_common()),
        "reject_reasons": dict(reject_reasons),
    }
    (out_dir / "hard_neg_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


async def run_synthesis(args: argparse.Namespace) -> dict[str, Any]:
    excluded: set[str] = set(args.exclude_repo or [])
    if args.baseline_report and args.baseline_report.exists():
        rep = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        excluded.update(rep.get("test_repos", []))

    if args.mode == "hard-neg":
        styles = HARD_NEG_SHORT_STYLES if args.style_set == "targeted_short" else HARD_NEG_STYLES
    elif args.style_set == "targeted_short":
        styles = TARGETED_SHORT_STYLES
    elif args.style_set == "targeted_grammar":
        styles = TARGETED_GRAMMAR_STYLES
    else:
        styles = STYLES

    seeds = collect_pre_ai_seeds(
        args.repos,
        args.clones,
        excluded_repos=excluded,
        cutoff=args.cutoff,
        max_per_repo=args.max_per_repo,
        target_seeds=args.target_seeds,
        seed=args.seed,
        styles=styles,
        min_len=args.min_len,
        max_len=args.max_len,
        min_en_words=args.min_en_words,
    )
    if args.limit is not None:
        seeds = seeds[: args.limit]

    raw_by_ckey: dict[str, str] = {}
    if args.mode == "awkward":
        # Seed cache from prior minimal_pairs.jsonl files if supplied
        for prior_path in (args.import_pairs or []):
            if prior_path.exists():
                for ln in prior_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    if r.get("repo") and r.get("natural_ko") and r.get("awkward_ko"):
                        raw_by_ckey[content_key(r["repo"], r["natural_ko"])] = str(r["awkward_ko"])
        raw_path = args.out / "raw_pairs.jsonl"
        if args.resume and raw_path.exists():
            for ln in raw_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("ckey") and r.get("awkward_ko"):
                    raw_by_ckey[r["ckey"]] = str(r["awkward_ko"])
    else:
        raw_path = args.out / "raw_hard_negs.jsonl"
        if args.resume and raw_path.exists():
            for ln in raw_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("ckey") and r.get("alt_ko"):
                    raw_by_ckey[r["ckey"]] = str(r["alt_ko"])

    pending = [(i, s) for i, s in enumerate(seeds) if s["ckey"] not in raw_by_ckey]
    print(
        f"[synth:{args.mode}:{args.style_set}] seeds={len(seeds)} (excluded_repos={len(excluded)}), cached_hits={len(seeds)-len(pending)}, pending={len(pending)}",
        flush=True,
    )

    if pending:
        settings = Settings()
        if args.model:
            settings.model = args.model
        settings.request_timeout = args.timeout
        settings.max_tokens = 2400
        adapter = OpenAICompatAdapter(settings)
        t0 = time.time()
        batches_done = 0
        try:
            for start in range(0, len(pending), args.batch):
                if args.max_batches is not None and batches_done >= args.max_batches:
                    break
                chunk = pending[start : start + args.batch]
                bt0 = time.time()
                try:
                    out = await synth_batch(adapter, chunk, mode=args.mode, style_set=args.style_set)
                except Exception as exc:
                    print(f"  [warn] batch at {start} failed: {exc}", flush=True)
                    out = {}
                for idx, s in chunk:
                    if idx in out:
                        raw_by_ckey[s["ckey"]] = out[idx]
                batches_done += 1
                if args.mode == "hard-neg":
                    summary = _flush_hard_neg(args.out, seeds, raw_by_ckey, excluded_repos=excluded)
                else:
                    summary = _flush_awkward(args.out, seeds, raw_by_ckey, excluded_repos=excluded)
                done = min(start + args.batch, len(pending))
                print(
                    f"  [synth:{args.mode}:{args.style_set}] batch {batches_done} ({done}/{len(pending)}, {time.time()-bt0:.1f}s, total {time.time()-t0:.0f}s) | kept_pairs={summary['kept_pairs']}",
                    flush=True,
                )
        finally:
            await adapter.close()

    if args.mode == "hard-neg":
        return _flush_hard_neg(args.out, seeds, raw_by_ckey, excluded_repos=excluded)
    return _flush_awkward(args.out, seeds, raw_by_ckey, excluded_repos=excluded)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate train-only Pre-2023 MIT/Apache-2.0 Korean UX Minimal Pairs & Style Hard-Negatives.")
    ap.add_argument("--mode", choices=["awkward", "hard-neg"], default="awkward")
    ap.add_argument("--style-set", choices=["default", "targeted_short", "targeted_grammar"], default="default")
    ap.add_argument("--min-len", type=int, default=14)
    ap.add_argument("--max-len", type=int, default=110)
    ap.add_argument("--min-en-words", type=int, default=4)
    ap.add_argument("--repos", type=Path, default=Path("eval/corpus/repos.yaml"))
    ap.add_argument("--clones", type=Path, default=Path(".private-data/clones"))
    ap.add_argument("--baseline-report", type=Path, default=Path(".private-data/corpus_v2/baseline/rules_baseline.json"))
    ap.add_argument("--exclude-repo", action="append", default=["usememos/memos"], help="Additional repos to exclude (e.g. val repos)")
    ap.add_argument("--import-pairs", type=Path, action="append", default=[], help="Import previously generated minimal_pairs.jsonl into cache")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default="2023-06-30")
    ap.add_argument("--max-per-repo", type=int, default=250)
    ap.add_argument("--target-seeds", type=int, default=800)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--max-batches", type=int, default=None, help="Stop cleanly after N batches (combine with --resume)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    summary = asyncio.run(run_synthesis(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
