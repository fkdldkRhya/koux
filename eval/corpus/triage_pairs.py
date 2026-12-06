#!/usr/bin/env python3
"""2nd-stage corpus triage: classify mined Pre-AI edit pairs into
`defect` | `house_style` | `regression` | `semantic` so encoder/rewriter
training only learns genuine Korean UX defects.

Supports:
  - Deterministic pre-triage (high-precision regressions, dynamic particle fixes,
    naturalness.py defect resolutions, pure loanword house-style swaps)
  - Optional local LLM batch judge (--mode llm, default via KOUX_BASE_URL / gemma3:12b)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from koux.adapters.openai_compat import OpenAICompatAdapter
from koux.config import Settings
from koux.jsonparse import extract_json
from koux.naturalness import detect_awkward
from koux.types import ComponentType

# High-confidence loanword/synonym house-style swaps (both sides acceptable depending on brand)
HOUSE_STYLE_SWAPS: set[frozenset[str]] = {
    frozenset({"사용자", "유저"}),
    frozenset({"장치", "디바이스"}),
    frozenset({"라이트", "화이트"}),
    frozenset({"다크", "블랙"}),
    frozenset({"로그인", "사인인"}),
    frozenset({"프로필", "프로파일"}),
    frozenset({"대시보드", "현황판"}),
    frozenset({"웹후크", "웹훅"}),
}

DYNAMIC_PARTICLE_FIX_RE = re.compile(r"(?:\}\}|\}|\])[은는이가을를으로과와](?!\()")
DYNAMIC_PARTICLE_SAFE_RE = re.compile(r"(?:\}\}|\}|\])(?:\(으\)로|은\(는\)|이\(가\)|을\(를\)|과\(와\))")

# Common Korean spacing regressions introduced by contributors
SPACE_REGRESSION_RE = re.compile(
    r"(?:삭제|저장|변경|추가|제거|생성|수정|확인|취소|로그인|로그아웃|연결|해제)\s+하(?:시겠|세요|기|여|면|고|는|지|였|였습|였어|였음)"
    r"|\b할경우\b|\b될경우\b|\b있을경우\b|\s{2,}"
)

TRIAGE_PROMPT = """당신은 한국어 UI/UX 데이터셋 검수자입니다.
아래 `(before -> after)` 쌍은 오픈소스 한국어 UI 커밋에서 채굴한 후보입니다.
각 쌍을 아래 4가지 `change_type` 중 하나로 정확히 분류하세요.

- `defect`: `before`에 명백한 한국어 결함이 있고 `after`가 객관적으로 개선함
  (예: 오탈자·띄어쓰기 수정, 동적 조사 버그 수정 `{{x}}로 -> {{x}}(으)로`, 영어 번역투·어색한 직역 개선, `복사됨 -> 복사했습니다` 같은 어색한 피동/단절 해소, 명백히 불명확한 표현 개선)
- `house_style`: `before`와 `after` 모두 자연스러운 한국어이며 팀/브랜드 취향이나 동의어 선택 차이일 뿐임
  (예: `사용자 키 -> 유저 키`, `장치 -> 디바이스`, `경고 -> 주의`, 문장부호 `!`/`.` 취향, 해요체↔합쇼체 단순 전환)
- `regression`: `after`에 오히려 오타·띄어쓰기 오류(`삭제 하시겠습니까?`, 이중 공백 등)가 생기거나 더 어색해짐
- `semantic`: 표현 다듬기가 아니라 기능·조건·의미 대상 자체가 달라짐

`defect`인 경우 `defect_kind`를 아래 중 하나로 지정하세요 (`defect`가 아니면 `"none"`):
`typo_spacing` | `particle` | `translationese` | `passive_noun` | `ai_punctuation` | `clarity` | `none`

설명 없이 아래 JSON 객체 하나만 출력하세요.
{"items": [{"idx": 0, "change_type": "defect|house_style|regression|semantic", "defect_kind": "...", "why": "한 줄 이유"}]}

<pairs>
$pairs_json
</pairs>
"""


def _norm_ws(s: str) -> str:
    return " ".join(s.split())


def deterministic_triage(rec: dict[str, Any]) -> tuple[str, str, str] | None:
    """Return (change_type, defect_kind, reason) for high-confidence rules, else None."""
    before = rec["before"].strip()
    after = rec["after"].strip()

    # 1. Double-space / broken compound verb spacing regression
    if "  " in after and "  " not in before:
        return ("regression", "none", "이중 공백 유입")
    if SPACE_REGRESSION_RE.search(after) and not SPACE_REGRESSION_RE.search(before):
        return ("regression", "none", "동사 띄어쓰기 오류 유입")

    # 2. Pure double-space cleanup
    if "  " in before and "  " not in after and _norm_ws(before) == _norm_ws(after):
        return ("defect", "typo_spacing", "중복 공백 제거")

    # 3. Dynamic Korean particle fix: {{x}}로 -> {{x}}(으)로
    if DYNAMIC_PARTICLE_FIX_RE.search(before) and DYNAMIC_PARTICLE_SAFE_RE.search(after):
        return ("defect", "particle", "동적 변수 뒤 받침 대응 조사 표기 보완")

    # 4. Deterministic naturalness.py rule fired on `before` and resolved in `after`
    try:
        comp = ComponentType(rec.get("component_type", "general"))
    except ValueError:
        comp = ComponentType.GENERAL
    hits_b = detect_awkward(before, comp)
    hits_a = detect_awkward(after, comp)
    if hits_b and len(hits_a) < len(hits_b):
        kinds = ",".join(sorted({h.kind for h in hits_b}))
        kind = "ai_punctuation" if any(h.kind == "ai_punctuation" for h in hits_b) else "translationese"
        return ("defect", kind, f"결정적 결함 해소({kinds})")

    # 5. Pure 1-token loanword / synonym house-style swap
    b_toks = before.split()
    a_toks = after.split()
    if len(b_toks) == len(a_toks):
        diffs = [(x, y) for x, y in zip(b_toks, a_toks) if x != y]
        if len(diffs) == 1 and frozenset(diffs[0]) in HOUSE_STYLE_SWAPS:
            return ("house_style", "none", f"동의어·외래어 취향 교체({diffs[0][0]}->{diffs[0][1]})")

    return None


async def llm_triage_batch(
    adapter: OpenAICompatAdapter,
    batch: list[tuple[int, dict[str, Any]]],
) -> dict[int, tuple[str, str, str]]:
    payload = [
        {
            "idx": idx,
            "component_type": rec.get("component_type", "general"),
            "key": rec.get("key"),
            **({"en": rec["en_after"]} if rec.get("en_after") else {}),
            "before": rec["before"],
            "after": rec["after"],
        }
        for idx, rec in batch
    ]
    prompt = TRIAGE_PROMPT.replace("$pairs_json", json.dumps(payload, ensure_ascii=False))
    raw = await adapter.generate(
        [{"role": "user", "content": prompt}],
        json_mode=True,
        temperature=0.0,
        max_tokens=3072,
    )
    try:
        parsed = extract_json(raw)
    except ValueError:
        return {}
    out: dict[int, tuple[str, str, str]] = {}
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        return out
    valid_types = {"defect", "house_style", "regression", "semantic"}
    valid_kinds = {"typo_spacing", "particle", "translationese", "passive_noun", "ai_punctuation", "clarity", "none"}
    for row in parsed["items"]:
        if not isinstance(row, dict) or "idx" not in row:
            continue
        try:
            idx = int(row["idx"])
        except (TypeError, ValueError):
            continue
        ct = str(row.get("change_type", "")).strip()
        dk = str(row.get("defect_kind", "none")).strip()
        why = str(row.get("why", "")).strip()
        if ct in valid_types:
            out[idx] = (ct, dk if dk in valid_kinds else "none", why)
    return out


def _flush_outputs(input_path: Path, out_dir: Path, mode: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "triaged_all.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    defects = [r for r in results if r["change_type"] == "defect"]
    with (out_dir / "gold_defects.jsonl").open("w", encoding="utf-8") as fh:
        for r in defects:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type = Counter(r["change_type"] for r in results)
    by_kind = Counter(r["defect_kind"] for r in defects)
    by_repo: dict[str, dict[str, int]] = {}
    for r in results:
        c = by_repo.setdefault(r["repo"], Counter())
        c[r["change_type"]] += 1

    summary = {
        "input": str(input_path),
        "mode": mode,
        "total": len(results),
        "by_change_type": dict(by_type),
        "defect_kinds": dict(by_kind),
        "by_repo": {k: dict(v) for k, v in by_repo.items()},
    }
    (out_dir / "triage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def _resume_key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (
        r.get("repo", ""),
        r.get("sha", ""),
        r.get("file", ""),
        r.get("key", ""),
        r.get("before", ""),
        r.get("after", ""),
    )


async def run_triage(
    input_path: Path,
    out_dir: Path,
    *,
    mode: str = "llm",
    batch_size: int = 16,
    model: str | None = None,
    resume: bool = False,
    max_batches: int | None = None,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prior: dict[tuple[Any, ...], dict[str, Any]] = {}
    prior_path = out_dir / "triaged_all.jsonl"
    if resume and prior_path.exists():
        for ln in prior_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("change_type") and r["change_type"] != "unreviewed":
                prior[_resume_key(r)] = r

    results: list[dict[str, Any]] = []
    pending: list[tuple[int, dict[str, Any]]] = []

    for i, rec in enumerate(rows):
        rk = _resume_key(rec)
        if rk in prior:
            results.append(prior[rk])
            continue
        det = deterministic_triage(rec)
        if det is not None:
            ct, dk, why = det
            results.append({
                **rec,
                "change_type": ct,
                "defect_kind": dk,
                "triage_reason": why,
                "triage_source": "rules",
            })
        else:
            results.append({
                **rec,
                "change_type": "unreviewed",
                "defect_kind": "none",
                "triage_reason": "",
                "triage_source": "pending",
            })
            pending.append((i, rec))

    if mode == "llm" and pending:
        settings = Settings()
        if model:
            settings.model = model
        adapter = OpenAICompatAdapter(settings)
        batches_done = 0
        try:
            for start in range(0, len(pending), batch_size):
                if max_batches is not None and batches_done >= max_batches:
                    break
                chunk = pending[start : start + batch_size]
                judged = await llm_triage_batch(adapter, chunk)
                for idx, _ in chunk:
                    if idx in judged:
                        ct, dk, why = judged[idx]
                        results[idx].update({
                            "change_type": ct,
                            "defect_kind": dk,
                            "triage_reason": why,
                            "triage_source": f"llm:{settings.model}",
                        })
                batches_done += 1
                _flush_outputs(input_path, out_dir, mode, results)
                print(f"  [triage] {min(start + batch_size, len(pending))}/{len(pending)} judged (saved)", flush=True)
        finally:
            await adapter.close()

    return _flush_outputs(input_path, out_dir, mode, results)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Triage mined Pre-AI edit pairs into defect/house_style/regression/semantic.")
    ap.add_argument("input", type=Path, help="Path to pairs_clean.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--mode", choices=["rules", "llm"], default="llm")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default=None)
    ap.add_argument("--resume", action="store_true", help="Reuse already-triaged IDs from <out>/triaged_all.jsonl")
    ap.add_argument("--max-batches", type=int, default=None, help="Stop after N LLM batches (combine with --resume)")
    args = ap.parse_args(argv)

    summary = asyncio.run(
        run_triage(
            args.input,
            args.out,
            mode=args.mode,
            batch_size=args.batch,
            model=args.model,
            resume=args.resume,
            max_batches=args.max_batches,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
