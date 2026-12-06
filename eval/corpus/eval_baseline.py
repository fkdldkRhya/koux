#!/usr/bin/env python3
"""Evaluate `rules-only` (`koux.naturalness.detect_awkward`) baseline and build
a multi-repo stratified train/test split from triaged Pre-AI corpus outputs.

Per Fable/Astra review discipline:
- Never leak repositories across train and test splits (repo-level grouping).
- Optionally include triaged `house_style` pairs as hard negatives (`label=0`)
  so models learn NOT to overcorrect stylistic/brand-preference text, while
  reporting FPR separately for `survived_keep` and `house_style`.
- Always report Wilson 95% confidence intervals alongside point metrics.
- Compare `rules-only` first before adopting a learned encoder gate.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from koux.naturalness import detect_awkward
from koux.types import ComponentType


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def build_labeled_examples(
    defects: list[dict[str, Any]],
    survived_keep: list[dict[str, Any]],
    house_style: list[dict[str, Any]] | None = None,
    excluded_neg_texts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Build deduplicated binary examples (`label=1` defect, `label=0` keep/hard-neg).

    Any string that appears as a defect `before` or a triaged `regression` `after`
    is excluded from negatives to prevent label collision/pollution.
    """
    seen_pos: set[tuple[str, str]] = set()
    examples: list[dict[str, Any]] = []
    blocked_neg: set[str] = set(excluded_neg_texts or ())

    for r in defects:
        txt = r["before"].strip()
        key = (r["repo"], txt)
        if not txt or key in seen_pos:
            continue
        seen_pos.add(key)
        blocked_neg.add(txt)
        examples.append({
            "text": txt,
            "label": 1,
            "repo": r["repo"],
            "component_type": r.get("component_type", "general"),
            "domain": r.get("domain", "ui"),
            "defect_kind": r.get("defect_kind", "none"),
            "after": r.get("after"),
            "en": r.get("en_after"),
            "source": "gold_defect",
        })

    seen_neg: set[tuple[str, str]] = set()

    for r in survived_keep:
        txt = r["text"].strip()
        key = (r["repo"], txt)
        if not txt or txt in blocked_neg or key in seen_neg:
            continue
        seen_neg.add(key)
        examples.append({
            "text": txt,
            "label": 0,
            "repo": r["repo"],
            "component_type": r.get("component_type", "general"),
            "domain": r.get("domain", "ui"),
            "defect_kind": "none",
            "after": None,
            "en": r.get("en"),
            "source": "survived_keep",
        })

    # Hard negatives: `house_style` edits where BOTH before and after are natural Korean.
    # Adding `before` (which humans changed purely for style/brand preference) teaches
    # the detector NOT to overcorrect valid phrasing.
    if house_style:
        for r in house_style:
            for field in ("before", "after"):
                txt = (r.get(field) or "").strip()
                key = (r["repo"], txt)
                if not txt or txt in blocked_neg or key in seen_neg:
                    continue
                seen_neg.add(key)
                examples.append({
                    "text": txt,
                    "label": 0,
                    "repo": r["repo"],
                    "component_type": r.get("component_type", "general"),
                    "domain": r.get("domain", "ui"),
                    "defect_kind": "none",
                    "after": None,
                    "en": r.get("en_after"),
                    "source": f"house_style_{field}",
                })

    return examples


def repo_stratified_split(
    examples: list[dict[str, Any]],
    *,
    test_ratio: float = 0.28,
    min_test_repos: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Assign entire repositories to train or test (zero repo leakage).

    Tries to place at least `min_test_repos` repositories (when enough repos with
    positives exist) into `test` so test metrics are not dominated by a single repo,
    while keeping `test` positive fraction close to `test_ratio`.
    """
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pos_by_repo: Counter[str] = Counter()
    for ex in examples:
        by_repo[ex["repo"]].append(ex)
        if ex["label"] == 1:
            pos_by_repo[ex["repo"]] += 1

    if len(by_repo) <= 1:
        return list(examples), [], []

    total = len(examples)
    total_pos = sum(pos_by_repo.values())
    target_test = max(1, round(total * test_ratio))
    target_pos = max(1, round(total_pos * test_ratio)) if total_pos else 0

    # Keep the largest positive repo in train, then interleave remaining positive
    # repos (every 2nd/3rd repo to test) so BOTH train and test have strong multi-repo
    # diversity while test positive share stays close to test_ratio.
    repos_by_pos = sorted(by_repo.keys(), key=lambda r: (-pos_by_repo[r], -len(by_repo[r]), r))
    anchor_train = repos_by_pos[0]

    candidates = [r for r in repos_by_pos if r != anchor_train]
    pos_cands = [r for r in candidates if pos_by_repo[r] > 0]
    neg_only_cands = [r for r in candidates if pos_by_repo[r] == 0]

    test_repos: set[str] = set()
    test_n = 0
    test_pos = 0

    # Pick every other positive repo starting at index 0 (2nd largest overall -> test,
    # 3rd -> train, 4th -> test, ...) while respecting upper cap & min_test_repos.
    for idx, repo in enumerate(pos_cands):
        sz = len(by_repo[repo])
        p = pos_by_repo[repo]
        if idx % 2 == 1 and len(pos_cands) >= min_test_repos * 2:
            continue
        if test_pos >= target_pos and len(test_repos) >= min_test_repos:
            break
        if test_n + sz <= total * 0.48 and (test_pos + p <= total_pos * 0.45 or not test_repos):
            test_repos.add(repo)
            test_n += sz
            test_pos += p

    # If we still haven't met min_test_repos, fill from skipped smaller positive repos
    if len(test_repos) < min_test_repos:
        for repo in reversed(pos_cands):
            if repo in test_repos:
                continue
            sz = len(by_repo[repo])
            p = pos_by_repo[repo]
            if test_n + sz <= total * 0.48 and test_pos + p <= total_pos * 0.48:
                test_repos.add(repo)
                test_n += sz
                test_pos += p
            if len(test_repos) >= min_test_repos:
                break

    # Top up negative-only repos only if test is below target total size
    for idx, repo in enumerate(neg_only_cands):
        if test_n >= target_test:
            break
        if idx % 2 == 1:
            continue
        sz = len(by_repo[repo])
        if test_n + sz <= total * 0.42:
            test_repos.add(repo)
            test_n += sz

    if not test_repos:
        test_repos.add(candidates[-1])

    train = [ex for ex in examples if ex["repo"] not in test_repos]
    test = [ex for ex in examples if ex["repo"] in test_repos]
    return train, test, sorted(test_repos)


def evaluate_predictions(
    examples: list[dict[str, Any]],
    preds: list[int],
    *,
    extra_hit_tags: list[list[str]] | None = None,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    by_kind_total: Counter[str] = Counter()
    by_kind_hit: Counter[str] = Counter()
    neg_src_total: Counter[str] = Counter()
    neg_src_fp: Counter[str] = Counter()
    fp_samples: list[dict[str, Any]] = []
    fn_samples: list[dict[str, Any]] = []

    for i, (ex, pred) in enumerate(zip(examples, preds)):
        y = ex["label"]
        if y == 1:
            kind = ex.get("defect_kind", "none")
            by_kind_total[kind] += 1
            if pred == 1:
                tp += 1
                by_kind_hit[kind] += 1
            else:
                fn += 1
                if len(fn_samples) < 15:
                    fn_samples.append({
                        "repo": ex["repo"],
                        "defect_kind": kind,
                        "before": ex["text"],
                        "after": ex.get("after"),
                    })
        else:
            src = ex.get("source", "keep")
            neg_src_total[src] += 1
            if pred == 1:
                fp += 1
                neg_src_fp[src] += 1
                if len(fp_samples) < 15:
                    sample = {"repo": ex["repo"], "source": src, "text": ex["text"]}
                    if extra_hit_tags:
                        sample["hits"] = extra_hit_tags[i]
                    fp_samples.append(sample)
            else:
                tn += 1

    pos = tp + fn
    neg = fp + tn
    recall = tp / pos if pos else 0.0
    fpr = fp / neg if neg else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "n_total": len(examples),
        "n_pos": pos,
        "n_neg": neg,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "recall": round(recall, 4),
        "recall_ci95": [round(x, 4) for x in wilson_ci(tp, pos)],
        "fpr_overcorrection": round(fpr, 4),
        "fpr_ci95": [round(x, 4) for x in wilson_ci(fp, neg)],
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "recall_by_defect_kind": {
            k: {
                "hit": by_kind_hit[k],
                "total": by_kind_total[k],
                "recall": round(by_kind_hit[k] / by_kind_total[k], 4),
            }
            for k in sorted(by_kind_total)
        },
        "fpr_by_neg_source": {
            src: {
                "fp": neg_src_fp[src],
                "total": neg_src_total[src],
                "fpr": round(neg_src_fp[src] / neg_src_total[src], 4),
                "fpr_ci95": [round(x, 4) for x in wilson_ci(neg_src_fp[src], neg_src_total[src])],
            }
            for src in sorted(neg_src_total)
        },
        "fp_samples": fp_samples,
        "fn_samples": fn_samples,
    }


def evaluate_rules_only(examples: list[dict[str, Any]]) -> dict[str, Any]:
    preds: list[int] = []
    tags: list[list[str]] = []
    for ex in examples:
        try:
            comp = ComponentType(ex.get("component_type", "general"))
        except ValueError:
            comp = ComponentType.GENERAL
        hits = detect_awkward(ex["text"], comp)
        preds.append(1 if hits else 0)
        tags.append([f"{h.kind}:{h.token}" for h in hits])
    return evaluate_predictions(examples, preds, extra_hit_tags=tags)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build multi-repo stratified split and run rules-only baseline.")
    ap.add_argument("--corpus", type=Path, required=True, help="Corpus directory (contains survived_keep.jsonl and triage/)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (defaults to <corpus>/baseline)")
    ap.add_argument("--test-ratio", type=float, default=0.28)
    ap.add_argument("--min-test-repos", type=int, default=3)
    ap.add_argument("--no-house-style-negatives", action="store_true", help="Exclude house_style hard negatives")
    args = ap.parse_args(argv)

    defects_path = args.corpus / "triage" / "gold_defects.jsonl"
    triaged_path = args.corpus / "triage" / "triaged_all.jsonl"
    keep_path = args.corpus / "survived_keep.jsonl"

    defects = [json.loads(ln) for ln in defects_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [json.loads(ln) for ln in keep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    house_style: list[dict[str, Any]] = []
    excluded_neg_texts: set[str] = set()
    if triaged_path.exists():
        triaged_rows = [
            json.loads(ln) for ln in triaged_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not args.no_house_style_negatives:
            house_style = [r for r in triaged_rows if r.get("change_type") == "house_style"]
        excluded_neg_texts = {
            (r.get("after") or "").strip()
            for r in triaged_rows
            if r.get("change_type") == "regression" and (r.get("after") or "").strip()
        }

    examples = build_labeled_examples(
        defects, keep, house_style=house_style, excluded_neg_texts=excluded_neg_texts
    )
    train, test, test_repos = repo_stratified_split(
        examples, test_ratio=args.test_ratio, min_test_repos=args.min_test_repos
    )

    out_dir = args.out or (args.corpus / "baseline")
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "test.jsonl", test)

    report = {
        "corpus": str(args.corpus),
        "include_house_style_negatives": not args.no_house_style_negatives,
        "test_repos": test_repos,
        "train_repos": sorted({ex["repo"] for ex in train}),
        "all": evaluate_rules_only(examples),
        "train": evaluate_rules_only(train),
        "test": evaluate_rules_only(test),
    }
    (out_dir / "rules_baseline.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
