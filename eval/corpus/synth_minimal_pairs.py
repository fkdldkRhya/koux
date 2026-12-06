#!/usr/bin/env python3
"""Synthesize train-only Korean UX Minimal Pairs from Pre-2023 MIT/Apache-2.0 repos.

Single-direction controlled degradation:
- Input: real Pre-2023 MIT/Apache-2.0 `(en, human_ko)` UI sentences strictly from
  non-test / non-val repositories (zero repo leakage).
- Output: 1:1 contrast pairs `(natural_ko = human_ko [label=0], awkward_ko [label=1])`
  preserving exact placeholders, numbers, meaning, and similar length, while injecting
  an UNMISTAKABLE sentence-level Korean UX defect (awkward English passive, literal
  calque syntax, verbose nominalization, or clumsy non-idiomatic UI phrasing) — never
  mere honorific swaps (`~해요` vs `~합니다`) or brand synonyms.
"""
from __future__ import annotations

import argparse
import asyncio
import difflib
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
}

META_PREFIX_RE = re.compile(r"^(?:원문|수정|자연스러운|어색한|번역|결과)\s*[:：]|```")
HONORIFIC_TAIL_RE = re.compile(r"(?:하시겠습니까|하시겠어요|하십시오|하세요|해\s*주세요|해주세요|합니다|해요|습니다|어요|아요|됩니다|돼요)[.!?]?$")

SYSTEM_PROMPT = """\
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


def collect_pre_ai_seeds(
    repos_yaml: Path,
    clones_dir: Path,
    *,
    excluded_repos: set[str],
    cutoff: str = "2023-06-30",
    max_per_repo: int = 85,
    target_seeds: int = 420,
    seed: int = 42,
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
                if not (14 <= len(kv) <= 110) or len(ev.split()) < 4 or len(ev) > 170:
                    continue
                if not m.HANGUL_RE.search(kv) or not any(c.isascii() and c.isalpha() for c in ev):
                    continue
                if m.extract_placeholders(kv) != m.extract_placeholders(ev):
                    continue
                if kv in seen_ko_global:
                    continue
                # Exclude obviously awkward raw strings as label=0 seeds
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
                item["style"] = STYLES[len(selected) % len(STYLES)]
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
    """Validate structural integrity and contrast quality of `(natural_ko, awkward_ko)`.

    Returns (is_valid, reason, awkward_hits_layer3).
    """
    nat = seed_row["ko"].strip()
    awk = awkward_ko.strip()
    en = seed_row["en"].strip()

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

    len_ratio = len(awk) / max(1, len(nat))
    if not (0.65 <= len_ratio <= 1.65):
        return False, f"len_ratio:{len_ratio:.2f}", False
    sim = difflib.SequenceMatcher(None, nat, awk).ratio()
    if sim < 0.22 or sim > 0.94:
        return False, f"sim:{sim:.2f}", False

    try:
        comp_enum = ComponentType(seed_row.get("component_type", "general"))
    except ValueError:
        comp_enum = ComponentType.GENERAL
    awk_hits_l3 = bool(detect_awkward(awk, comp_enum))
    return True, "ok", awk_hits_l3


async def synth_batch(adapter: OpenAICompatAdapter, chunk: list[tuple[int, dict[str, Any]]]) -> dict[int, str]:
    payload = [
        {
            "idx": idx,
            "en": row["en"],
            "ko": row["ko"],
            "style": f"{row['style']} ({STYLE_SHORT[row['style']]})",
        }
        for idx, row in chunk
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"items": payload}, ensure_ascii=False)},
    ]
    raw = await adapter.generate(messages, json_mode=True, temperature=0.35, max_tokens=1600)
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
        awk = str(item.get("awkward_ko", "")).strip()
        if awk:
            out[idx] = awk
    return out


def _flush_outputs(
    out_dir: Path,
    seeds: list[dict[str, Any]],
    raw_by_id: dict[str, str],
    *,
    excluded_repos: set[str],
    max_layer3_frac: float = 0.15,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "raw_pairs.jsonl").open("w", encoding="utf-8") as fh:
        for sid in sorted(raw_by_id):
            fh.write(json.dumps({"seed_id": sid, "awkward_ko": raw_by_id[sid]}, ensure_ascii=False) + "\n")

    valid_non_l3: list[dict[str, Any]] = []
    valid_l3: list[dict[str, Any]] = []
    reject_reasons: Counter[str] = Counter()

    for s in seeds:
        awk = raw_by_id.get(s["seed_id"])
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
            "pair_id": p["seed_id"],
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
        "excluded_repos": sorted(excluded_repos),
        "total_seeds": len(seeds),
        "processed_seeds": len(raw_by_id),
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


async def run_synthesis(args: argparse.Namespace) -> dict[str, Any]:
    excluded: set[str] = set(args.exclude_repo or [])
    if args.baseline_report and args.baseline_report.exists():
        rep = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        excluded.update(rep.get("test_repos", []))

    seeds = collect_pre_ai_seeds(
        args.repos,
        args.clones,
        excluded_repos=excluded,
        cutoff=args.cutoff,
        max_per_repo=args.max_per_repo,
        target_seeds=args.target_seeds,
        seed=args.seed,
    )
    if args.limit is not None:
        seeds = seeds[: args.limit]

    raw_by_id: dict[str, str] = {}
    raw_path = args.out / "raw_pairs.jsonl"
    if args.resume and raw_path.exists():
        for ln in raw_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r.get("seed_id") and r.get("awkward_ko"):
                    raw_by_id[r["seed_id"]] = str(r["awkward_ko"])

    pending = [(i, s) for i, s in enumerate(seeds) if s["seed_id"] not in raw_by_id]
    print(
        f"[synth] seeds={len(seeds)} (excluded_repos={len(excluded)}), cached={len(raw_by_id)}, pending={len(pending)}",
        flush=True,
    )

    if pending:
        settings = Settings()
        if args.model:
            settings.model = args.model
        settings.request_timeout = args.timeout
        settings.max_tokens = 1600
        adapter = OpenAICompatAdapter(settings)
        t0 = time.time()
        try:
            for start in range(0, len(pending), args.batch):
                chunk = pending[start : start + args.batch]
                bt0 = time.time()
                try:
                    out = await synth_batch(adapter, chunk)
                except Exception as exc:
                    print(f"  [warn] batch at {start} failed: {exc}", flush=True)
                    out = {}
                for idx, s in chunk:
                    if idx in out:
                        raw_by_id[s["seed_id"]] = out[idx]
                summary = _flush_outputs(args.out, seeds, raw_by_id, excluded_repos=excluded)
                done = min(start + args.batch, len(pending))
                print(
                    f"  [synth] {done}/{len(pending)} ({time.time()-bt0:.1f}s, total {time.time()-t0:.0f}s) | kept_pairs={summary['kept_pairs']} (non_l3={summary['valid_non_l3']}, l3={summary['valid_l3_total']})",
                    flush=True,
                )
        finally:
            await adapter.close()

    return _flush_outputs(args.out, seeds, raw_by_id, excluded_repos=excluded)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate train-only Pre-2023 MIT/Apache-2.0 Korean UX Minimal Pairs.")
    ap.add_argument("--repos", type=Path, default=Path("eval/corpus/repos.yaml"))
    ap.add_argument("--clones", type=Path, default=Path(".private-data/clones"))
    ap.add_argument("--baseline-report", type=Path, default=Path(".private-data/corpus_v2/baseline/rules_baseline.json"))
    ap.add_argument("--exclude-repo", action="append", default=["usememos/memos"], help="Additional repos to exclude (e.g. val repos)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default="2023-06-30")
    ap.add_argument("--max-per-repo", type=int, default=85)
    ap.add_argument("--target-seeds", type=int, default=420)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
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
