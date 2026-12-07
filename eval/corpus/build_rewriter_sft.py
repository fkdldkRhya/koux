#!/usr/bin/env python3
"""Build zero-leakage SFT chat dataset (`train.jsonl`, `valid.jsonl`) for MLX QLoRA minimal-edit rewriter.

Produces exact `koux` native prompt/response pairs using `build_messages()` and `protect()`
so the fine-tuned Apache-2.0 rewriter drops straight into `koux.engine.Engine` with
identical JSON schema, `⟦0⟧` placeholder protection, 3 tones (`friendly`/`b2b`/`formal`),
and mixed-batch (`1..5` items) minimal-edit + `keep` supervision.

Strict hygiene:
- Excludes all `test_repos` and `val_repos` (`usememos/memos`).
- Repo-stratified train/valid split (`excalidraw/excalidraw`, `wallabag/wallabag` -> valid).
- Asserts ZERO exact text overlap against `eval/holdout.jsonl`, `eval/naturalness.jsonl`,
  `real_ui_sample_55.jsonl`, and `baseline/test.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from koux.gate import _CASUAL_END, _ends_hapsyo  # noqa: E402
from koux.glossary import load_glossary  # noqa: E402
from koux.naturalness import detect_awkward, format_hint  # noqa: E402
from koux.placeholders import placeholder_multiset, protect  # noqa: E402
from koux.prompt import MaskedItem, build_messages  # noqa: E402
from koux.types import ComponentType, Tone  # noqa: E402

VALID_REPOS = frozenset({"excalidraw/excalidraw", "wallabag/wallabag"})

STYLE_REASON = {
    "awkward_passive": "불필요한 피동 번역투 개선",
    "literal_calque": "영어 직역 표현 개선",
    "nominalized_verbose": "장황한 명사화 표현 간결화",
    "clumsy_ui_phrasing": "부자연스러운 UI 표현 개선",
    "morph_dep_noun_spacing": "의존명사 띄어쓰기 교정",
    "morph_short_truncated_verb": "잘린 서술어·조사 정리",
    "morph_count_plural_calque": "불필요한 복수형 직역 제거",
    "short_redundant_plural": "불필요한 복수형 '들' 제거",
    "redundant_plural_calque": "불필요한 복수형 '들' 제거",
    "short_clumsy_passive": "이중피동 표현 개선",
    "real_human_defect": "자연스러운 한국어 UI 표현",
    "tone_to_friendly": "해요체 톤 통일",
    "tone_to_formal": "합쇼체 톤 통일",
    "comp_button_noun": "버튼은 간결한 명사형",
    "comp_placeholder_ellipsis": "플레이스홀더 말줄임표 제거",
    "l3_translationese": "번역투 표현 개선",
    "l3_ai_punct": "AI체 기호 정리",
}

HAPSYO_TO_HAEYO: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"하시겠습니까(\?)?$"), r"하시겠어요\1"),
    (re.compile(r"해\s*주십시오([.!])?$"), r"해 주세요\1"),
    (re.compile(r"주십시오([.!])?$"), r"주세요\1"),
    (re.compile(r"하십시오([.!])?$"), r"하세요\1"),
    (re.compile(r"없습니다([.!])?$"), r"없어요\1"),
    (re.compile(r"있습니다([.!])?$"), r"있어요\1"),
    (re.compile(r"않습니다([.!])?$"), r"않아요\1"),
    (re.compile(r"되었습니다([.!])?$"), r"됐어요\1"),
    (re.compile(r"됐습니다([.!])?$"), r"됐어요\1"),
    (re.compile(r"했습니다([.!])?$"), r"했어요\1"),
    (re.compile(r"하였습니다([.!])?$"), r"했어요\1"),
    (re.compile(r"합니다([.!])?$"), r"해요\1"),
    (re.compile(r"됩니다([.!])?$"), r"돼요\1"),
    (re.compile(r"입니다([.!])?$"), r"이에요\1"),
]

HAEYO_TO_HAPSYO: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"하시겠어요(\?)?$"), r"하시겠습니까\1"),
    (re.compile(r"해\s*주세요([.!])?$"), r"해 주십시오\1"),
    (re.compile(r"없어요([.!])?$"), r"없습니다\1"),
    (re.compile(r"있어요([.!])?$"), r"있습니다\1"),
    (re.compile(r"않아요([.!])?$"), r"않습니다\1"),
    (re.compile(r"됐어요([.!])?$"), r"되었습니다\1"),
    (re.compile(r"했어요([.!])?$"), r"했습니다\1"),
    (re.compile(r"해요([.!])?$"), r"합니다\1"),
    (re.compile(r"돼요([.!])?$"), r"됩니다\1"),
]

_SIMPLE_NOUN_ACTION = re.compile(r"^([가-힣]{2,6})\s+(입력|선택|삭제|제거|저장|변경|추가|생성|수정|편집|검색|복사|이동|설정|확인|취소|적용|전송|연결|해제)$")


_ANY_HAPSYO = re.compile(r"(?:습니다|습니까|십시오|합니다|됩니다|입니다)(?:[.!?]|\s|$)")
_ANY_HAEYO = re.compile(r"(?:해요|어요|아요|예요|이에요|세요|가요|나요|까요)(?:[.!?]|\s|$)")


def detect_ending(text: str) -> str:
    s = text.strip()
    if _ends_hapsyo(s) or _ANY_HAPSYO.search(s):
        return "hapsyo"
    if _CASUAL_END.search(s) or _ANY_HAEYO.search(s):
        return "haeyo"
    return "noun_or_other"


def pick_matching_tone(target_text: str, rng: random.Random) -> Tone:
    end = detect_ending(target_text)
    if end == "haeyo":
        return Tone.FRIENDLY
    if end == "hapsyo":
        return rng.choice([Tone.FORMAL, Tone.B2B])
    return rng.choice([Tone.FRIENDLY, Tone.B2B, Tone.FORMAL])


def safe_component(raw: str | None) -> ComponentType:
    try:
        return ComponentType((raw or "general").strip().lower())
    except ValueError:
        return ComponentType.GENERAL


def _is_multi_sentence(s: str) -> bool:
    return bool(re.search(r"[.!?]\s+\S", s))


def convert_hapsyo_to_haeyo(text: str) -> str | None:
    s = text.strip()
    if _is_multi_sentence(s) or not _ends_hapsyo(s):
        return None
    # Avoid batchim ambiguity on 입니다 -> 이에요/예요 by skipping 입니다 unless clearly batchim
    if re.search(r"입니다[.!]?$", s):
        core = re.sub(r"입니다[.!]?$", "", s)
        if not core or not ("가" <= core[-1] <= "힣"):
            return None
        has_bat = ((ord(core[-1]) - 0xAC00) % 28) != 0
        tail = s[-1] if s[-1] in ".!" else ""
        return f"{core}{'이에요' if has_bat else '예요'}{tail}"
    for pat, repl in HAPSYO_TO_HAEYO:
        out, n = pat.subn(repl, s, count=1)
        if n > 0 and out != s:
            return out
    return None


def convert_haeyo_to_hapsyo(text: str) -> str | None:
    s = text.strip()
    if _is_multi_sentence(s) or not _CASUAL_END.search(s):
        return None
    for pat, repl in HAEYO_TO_HAPSYO:
        out, n = pat.subn(repl, s, count=1)
        if n > 0 and out != s:
            return out
    return None


def norm_key(s: str) -> str:
    return " ".join(s.strip().split())


def load_blocked_eval_texts(paths: list[Path]) -> set[str]:
    blocked: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("text", "expected", "after", "natural_ko", "awkward_ko"):
                if isinstance(r.get(k), str) and r[k].strip():
                    blocked.add(norm_key(r[k]))
    return blocked


def _has_avoid_term(text: str, avoid_terms: tuple[str, ...]) -> bool:
    return any(term and term in text for term in avoid_terms)


def make_item_record(
    *,
    repo: str,
    src_text: str,
    tgt_text: str,
    component: ComponentType,
    tone: Tone,
    reason: str,
    source_kind: str,
    blocked_texts: set[str],
    avoid_terms: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    src = src_text.strip()
    tgt = tgt_text.strip()
    if not src or not tgt or "\n" in src or "\n" in tgt:
        return None
    if norm_key(src) in blocked_texts or norm_key(tgt) in blocked_texts:
        return None
    if placeholder_multiset(src) != placeholder_multiset(tgt):
        return None

    is_change = (src != tgt)
    hint = format_hint(src, component)

    # Hygiene: never teach `keep` on strings that violate Layer 3 hints, glossary avoid-terms,
    # or tone/component rules; and never teach a `change` target that still trips Layer 3 hints.
    if not is_change:
        if hint or _has_avoid_term(src, avoid_terms):
            return None
        if component == ComponentType.BUTTON and (_ends_hapsyo(src) or _CASUAL_END.search(src)):
            return None
        end = detect_ending(src)
        if tone == Tone.FRIENDLY and end == "hapsyo":
            return None
        if tone == Tone.FORMAL and end == "haeyo":
            return None
    else:
        if format_hint(tgt, component) or _has_avoid_term(tgt, avoid_terms):
            return None

    # Verify exact protect() token parity so the model learns 100% lossless ⟦0⟧ preservation
    m_src, slots_src = protect(src)
    m_tgt, slots_tgt = protect(tgt)
    if len(slots_src) != len(slots_tgt):
        return None
    # Ensure exact placeholder mapping parity when placeholders exist
    if slots_src and sorted(slots_src) != sorted(slots_tgt):
        return None
    # If placeholder order changed, remap m_tgt to match slots_src indices
    if slots_src and slots_src != slots_tgt:
        # Remap each placeholder in tgt using slots_src exact indices
        remapped = tgt
        used = [False] * len(slots_src)
        ok = True
        for raw_tok in slots_tgt:
            idx = next((j for j, st in enumerate(slots_src) if st == raw_tok and not used[j]), None)
            if idx is None:
                ok = False
                break
            used[idx] = True
            remapped = remapped.replace(raw_tok, f"⟦{idx}⟧", 1)
        if not ok:
            return None
        m_tgt = remapped

    if placeholder_multiset(m_src) != placeholder_multiset(m_tgt):
        return None

    if not is_change:
        reason = ""
    return {
        "repo": repo,
        "tone": tone.value,
        "component_type": component.value,
        "masked_src": m_src,
        "masked_tgt": m_tgt,
        "reason": reason,
        "hint": hint,
        "changed": is_change,
        "source_kind": source_kind,
    }


def pack_into_chat_samples(
    records: list[dict[str, Any]],
    *,
    glossary: Any,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Pack per-item records of the same tone into 1..5-item koux Engine chat examples."""
    by_tone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_tone[r["tone"]].append(r)

    samples: list[dict[str, Any]] = []
    batch_sizes = [1, 4, 5, 5, 5, 5]  # Mix single-item (check) and 4-5-item (audit/eval batch=5)

    for tone_name, group in sorted(by_tone.items()):
        rng.shuffle(group)
        tone = Tone(tone_name)
        idx = 0
        while idx < len(group):
            bsz = rng.choice(batch_sizes)
            chunk = group[idx : idx + bsz]
            idx += len(chunk)

            masked_items: list[MaskedItem] = []
            out_items: list[dict[str, str]] = []
            for j, rec in enumerate(chunk, start=1):
                iid = str(j)
                masked_items.append(
                    MaskedItem(
                        id=iid,
                        text=rec["masked_src"],
                        component_type=ComponentType(rec["component_type"]),
                        context=None,
                        hint=rec["hint"],
                    )
                )
                out_items.append(
                    {
                        "id": iid,
                        "polished": rec["masked_tgt"],
                        "reason": rec["reason"],
                    }
                )

            messages = build_messages(masked_items, tone, glossary)
            assistant_json = json.dumps({"items": out_items}, ensure_ascii=False)
            messages.append({"role": "assistant", "content": assistant_json})
            samples.append({"messages": messages})

    rng.shuffle(samples)
    return samples


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage MLX QLoRA SFT dataset for koux minimal-edit rewriter.")
    ap.add_argument("--mp-file", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v5/minimal_pairs.jsonl"))
    ap.add_argument("--hn-file", type=Path, default=Path(".private-data/corpus_v2/minimal_pairs_v5/hard_neg_pairs.jsonl"))
    ap.add_argument("--triaged-file", type=Path, default=Path(".private-data/corpus_v2/triage/triaged_all.jsonl"))
    ap.add_argument("--baseline-dir", type=Path, default=Path(".private-data/corpus_v2/baseline"))
    ap.add_argument("--out", type=Path, default=Path(".private-data/corpus_v2/rewriter_sft_v1"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    glossary = load_glossary()

    rep = json.loads((args.baseline_dir / "rules_baseline.json").read_text(encoding="utf-8"))
    excluded_repos = set(rep.get("test_repos", [])) | {"usememos/memos"}

    blocked_texts = load_blocked_eval_texts(
        [
            ROOT / "eval" / "holdout.jsonl",
            ROOT / "eval" / "naturalness.jsonl",
            ROOT / ".private-data" / "corpus_v2" / "real_ui_sample_55.jsonl",
            args.baseline_dir / "test.jsonl",
        ]
    )

    train_recs: list[dict[str, Any]] = []
    valid_recs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    def add_rec(rec: dict[str, Any] | None) -> None:
        if rec is None:
            return
        assert rec["repo"] not in excluded_repos, f"Repo leakage: {rec['repo']}"
        if rec["repo"] in VALID_REPOS:
            valid_recs.append(rec)
        else:
            train_recs.append(rec)
        stats[f"{rec['source_kind']}:{'change' if rec['changed'] else 'keep'}"] += 1

    # 1. Minimal pairs (928): change (awkward -> natural) + keep (natural -> natural)
    mp_rows = [json.loads(l) for l in args.mp_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    clean_hapsyo_pool: list[tuple[str, str, ComponentType]] = []
    clean_haeyo_pool: list[tuple[str, str, ComponentType]] = []
    clean_short_action_pool: list[tuple[str, str, ComponentType]] = []

    for r in mp_rows:
        repo = r["repo"]
        if repo in excluded_repos:
            continue
        nat = r["natural_ko"].strip()
        awk = r["awkward_ko"].strip()
        comp = safe_component(r.get("component_type"))
        tone = pick_matching_tone(nat, rng)
        reason = STYLE_REASON.get(r.get("style", ""), "자연스러운 한국어 UI 표현")

        add_rec(
            make_item_record(
                repo=repo, src_text=awk, tgt_text=nat, component=comp,
                tone=tone, reason=reason, source_kind="minimal_pair", blocked_texts=blocked_texts,
            )
        )
        # Matching clean keep example (55% subsample so change/keep stays balanced)
        if rng.random() < 0.55:
            add_rec(
                make_item_record(
                    repo=repo, src_text=nat, tgt_text=nat, component=comp,
                    tone=tone, reason="", source_kind="minimal_pair", blocked_texts=blocked_texts,
                )
            )
        end = detect_ending(nat)
        if end == "hapsyo":
            clean_hapsyo_pool.append((repo, nat, comp))
        elif end == "haeyo":
            clean_haeyo_pool.append((repo, nat, comp))
        if _SIMPLE_NOUN_ACTION.match(nat):
            clean_short_action_pool.append((repo, nat, comp))

    # 2. Hard-Negative pairs (237 pairs = 474 clean keep strings)
    hn_rows = [json.loads(l) for l in args.hn_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in hn_rows:
        repo = r["repo"]
        if repo in excluded_repos:
            continue
        comp = safe_component(r.get("component_type"))
        for side in ("natural_a", "natural_b"):
            txt = (r.get(side) or "").strip()
            if not txt:
                continue
            tone = pick_matching_tone(txt, rng)
            add_rec(
                make_item_record(
                    repo=repo, src_text=txt, tgt_text=txt, component=comp,
                    tone=tone, reason="", source_kind="hard_neg", blocked_texts=blocked_texts,
                )
            )
            if _SIMPLE_NOUN_ACTION.match(txt):
                clean_short_action_pool.append((repo, txt, comp))

    # 3. Real Pre-AI triaged pairs (defects -> change; house_style -> keep)
    tri_rows = [json.loads(l) for l in args.triaged_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in tri_rows:
        repo = r.get("repo", "")
        if not repo or repo in excluded_repos:
            continue
        b = (r.get("before") or "").strip()
        a = (r.get("after") or "").strip()
        if not b or not a:
            continue
        comp = safe_component(r.get("component_type"))
        ctype = r.get("change_type")
        if ctype == "defect" and b != a:
            tone = pick_matching_tone(a, rng)
            add_rec(
                make_item_record(
                    repo=repo, src_text=b, tgt_text=a, component=comp,
                    tone=tone, reason=STYLE_REASON["real_human_defect"],
                    source_kind="real_defect", blocked_texts=blocked_texts,
                )
            )
        elif ctype == "house_style":
            for txt in (b, a):
                tone = pick_matching_tone(txt, rng)
                add_rec(
                    make_item_record(
                        repo=repo, src_text=txt, tgt_text=txt, component=comp,
                        tone=tone, reason="", source_kind="real_house_style", blocked_texts=blocked_texts,
                    )
                )

    # 4. Deterministic Tone-Conversion pairs (hapsyo <-> haeyo) from clean Pre-2023 non-test pools
    rng.shuffle(clean_hapsyo_pool)
    tone_conv_cnt = 0
    for repo, hapsyo_s, comp in clean_hapsyo_pool:
        if tone_conv_cnt >= 160:
            break
        haeyo_s = convert_hapsyo_to_haeyo(hapsyo_s)
        if not haeyo_s or haeyo_s == hapsyo_s:
            continue
        # friendly: hapsyo -> haeyo (change) + haeyo -> haeyo (keep)
        add_rec(
            make_item_record(
                repo=repo, src_text=hapsyo_s, tgt_text=haeyo_s, component=comp,
                tone=Tone.FRIENDLY, reason=STYLE_REASON["tone_to_friendly"],
                source_kind="tone_conv", blocked_texts=blocked_texts,
            )
        )
        if tone_conv_cnt % 2 == 0:
            add_rec(
                make_item_record(
                    repo=repo, src_text=haeyo_s, tgt_text=haeyo_s, component=comp,
                    tone=Tone.FRIENDLY, reason="", source_kind="tone_conv", blocked_texts=blocked_texts,
                )
            )
        # formal: haeyo -> hapsyo (change)
        if tone_conv_cnt % 2 == 1:
            add_rec(
                make_item_record(
                    repo=repo, src_text=haeyo_s, tgt_text=hapsyo_s, component=comp,
                    tone=Tone.FORMAL, reason=STYLE_REASON["tone_to_formal"],
                    source_kind="tone_conv", blocked_texts=blocked_texts,
                )
            )
        tone_conv_cnt += 1

    # Also convert real Pre-2023 haeyo -> hapsyo for formal tone
    for repo, haeyo_s, comp in clean_haeyo_pool[:60]:
        hapsyo_s = convert_haeyo_to_hapsyo(haeyo_s)
        if hapsyo_s and hapsyo_s != haeyo_s:
            add_rec(
                make_item_record(
                    repo=repo, src_text=haeyo_s, tgt_text=hapsyo_s, component=comp,
                    tone=Tone.FORMAL, reason=STYLE_REASON["tone_to_formal"],
                    source_kind="tone_conv", blocked_texts=blocked_texts,
                )
            )

    # 5. Deterministic Component-Rule pairs (button sentence-ending & placeholder ellipsis)
    seen_short = set()
    comp_cnt = 0
    rng.shuffle(clean_short_action_pool)
    for repo, txt, _ in clean_short_action_pool:
        if txt in seen_short or comp_cnt >= 60:
            continue
        seen_short.add(txt)
        m = _SIMPLE_NOUN_ACTION.match(txt)
        if not m:
            continue
        noun, act = m.group(1), m.group(2)
        has_bat = ((ord(noun[-1]) - 0xAC00) % 28) != 0
        josa = "을" if has_bat else "를"
        bad_btn = f"{noun}{josa} {act}합니다"
        tone = rng.choice([Tone.FRIENDLY, Tone.B2B, Tone.FORMAL])
        add_rec(
            make_item_record(
                repo=repo, src_text=bad_btn, tgt_text=txt, component=ComponentType.BUTTON,
                tone=tone, reason=STYLE_REASON["comp_button_noun"],
                source_kind="comp_rule", blocked_texts=blocked_texts,
            )
        )
        add_rec(
            make_item_record(
                repo=repo, src_text=txt, tgt_text=txt, component=ComponentType.BUTTON,
                tone=tone, reason="", source_kind="comp_rule", blocked_texts=blocked_texts,
            )
        )
        if act == "입력":
            add_rec(
                make_item_record(
                    repo=repo, src_text=f"{txt}...", tgt_text=txt, component=ComponentType.PLACEHOLDER,
                    tone=tone, reason=STYLE_REASON["comp_placeholder_ellipsis"],
                    source_kind="comp_rule", blocked_texts=blocked_texts,
                )
            )
            add_rec(
                make_item_record(
                    repo=repo, src_text=txt, tgt_text=txt, component=ComponentType.PLACEHOLDER,
                    tone=tone, reason="", source_kind="comp_rule", blocked_texts=blocked_texts,
                )
            )
        comp_cnt += 1

    # 6. Deterministic Layer 3 hint-guided pairs (translationese + AI punctuation)
    l3_cnt = 0
    for repo, nat, comp in clean_hapsyo_pool[160:260]:
        if l3_cnt >= 80:
            break
        tone = pick_matching_tone(nat, rng)
        bad = None
        kind = "l3_translationese"
        if "계정" in nat and "당신의" not in nat:
            bad = nat.replace("계정", "당신의 계정", 1)
        elif "저장" in nat and "성공적으로" not in nat:
            bad = nat.replace("저장", "성공적으로 저장", 1)
        elif "삭제" in nat and "성공적으로" not in nat:
            bad = nat.replace("삭제", "성공적으로 삭제", 1)
        elif "업로드" in nat and "성공적으로" not in nat:
            bad = nat.replace("업로드", "성공적으로 업로드", 1)
        elif ", " in nat and " — " not in nat:
            bad = nat.replace(", ", " — ", 1)
            kind = "l3_ai_punct"
        if bad and bad != nat:
            add_rec(
                make_item_record(
                    repo=repo, src_text=bad, tgt_text=nat, component=comp,
                    tone=tone, reason=STYLE_REASON[kind],
                    source_kind=kind, blocked_texts=blocked_texts,
                )
            )
            l3_cnt += 1

    train_samples = pack_into_chat_samples(train_recs, glossary=glossary, rng=rng)
    valid_samples = pack_into_chat_samples(valid_recs, glossary=glossary, rng=rng)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for s in train_samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    with (args.out / "valid.jsonl").open("w", encoding="utf-8") as fh:
        for s in valid_samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = {
        "train_items": len(train_recs),
        "train_change": sum(1 for r in train_recs if r["changed"]),
        "train_keep": sum(1 for r in train_recs if not r["changed"]),
        "train_chat_batches": len(train_samples),
        "valid_items": len(valid_recs),
        "valid_change": sum(1 for r in valid_recs if r["changed"]),
        "valid_keep": sum(1 for r in valid_recs if not r["changed"]),
        "valid_chat_batches": len(valid_samples),
        "train_tone_counts": dict(Counter(r["tone"] for r in train_recs)),
        "source_breakdown": dict(stats),
        "excluded_repos": sorted(excluded_repos),
        "valid_repos": sorted(VALID_REPOS),
        "blocked_eval_texts_count": len(blocked_texts),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
