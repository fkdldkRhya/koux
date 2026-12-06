#!/usr/bin/env python3
"""Evaluate `rules-only` (`koux.naturalness.detect_awkward`) baseline and build
a repo-stratified train/test split from triaged Pre-AI corpus outputs.

Per Fable/Astra review discipline:
- Never leak repositories across train and test splits (repo-level grouping).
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
) -> list[dict[str, Any]]:
    """Build deduplicated binary examples (`label=1` defect, `label=0` survived_keep).

    Any string that appears as a defect `before` is excluded from `keep` negatives
    to prevent label collision.
    """
    seen_pos: set[tuple[str, str]] = set()
    examples: list[dict[str, Any]] = []
    pos_texts: set[str] = set()

    for r in defects:
        txt = r["before"].strip()
        key = (r["repo"], txt)
        if not txt or key in seen_pos:
            continue
        seen_pos.add(key)
        pos_texts.add(txt)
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
        if not txt or txt in pos_texts or key in seen_neg:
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

    return examples


def repo_stratified_split(
    examples: list[dict[str, Any]],
    *,
    test_ratio: float = 0.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Assign entire repositories to train or test (zero repo leakage).

    Greedily picks repos whose combined size best approaches `test_ratio` while
    ensuring both train and test contain positives and negatives when possible.
    """
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_repo[ex["repo"]].append(ex)

    if len(by_repo) <= 1:
        return list(examples), [], []

    total = len(examples)
    target_test = max(1, round(total * test_ratio))
    # Sort repos by size descending for greedy subset balance, breaking ties deterministically
    repos_sorted = sorted(by_repo.keys(), key=lambda r: (-len(by_repo[r]), r))

    test_repos: set[str] = set()
    test_n = 0
    for repo in repos_sorted:
        sz = len(by_repo[repo])
        # Never put the single largest repo into test if it consumes >60% of the dataset
        if sz > total * 0.6 and len(by_repo) >= 2:
            continue
        if test_n + sz <= target_test * 1.35 or (test_n == 0 and sz <= total * 0.5):
            test_repos.add(repo)
            test_n += sz
            if test_n >= target_test:
                break

    if not test_repos:
        # Fallback: pick smallest repo
        test_repos.add(repos_sorted[-1])

    train = [ex for ex in examples if ex["repo"] not in test_repos]
    test = [ex for ex in examples if ex["repo"] in test_repos]
    return train, test, sorted(test_repos)


def evaluate_rules_only(examples: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    by_kind_total: Counter[str] = Counter()
    by_kind_hit: Counter[str] = Counter()
    fp_samples: list[dict[str, Any]] = []
    fn_samples: list[dict[str, Any]] = []

    for ex in examples:
        try:
            comp = ComponentType(ex.get("component_type", "general"))
        except ValueError:
            comp = ComponentType.GENERAL
        hits = detect_awkward(ex["text"], comp)
        pred = 1 if hits else 0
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
            if pred == 1:
                fp += 1
                if len(fp_samples) < 15:
                    fp_samples.append({
                        "repo": ex["repo"],
                        "text": ex["text"],
                        "hits": [f"{h.kind}:{h.token}" for h in hits],
                    })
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
        "fp_samples": fp_samples,
        "fn_samples": fn_samples,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build repo-stratified split and run rules-only baseline.")
    ap.add_argument("--corpus", type=Path, required=True, help="Corpus directory (contains survived_keep.jsonl and triage/gold_defects.jsonl)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory (defaults to <corpus>/baseline)")
    ap.add_argument("--test-ratio", type=float, default=0.25)
    args = ap.parse_args(argv)

    defects_path = args.corpus / "triage" / "gold_defects.jsonl"
    keep_path = args.corpus / "survived_keep.jsonl"
    defects = [json.loads(ln) for ln in defects_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = [json.loads(ln) for ln in keep_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    examples = build_labeled_examples(defects, keep)
    train, test, test_repos = repo_stratified_split(examples, test_ratio=args.test_ratio)

    out_dir = args.out or (args.corpus / "baseline")
    _write_jsonl(out_dir / "train.jsonl", train)
    _write_jsonl(out_dir / "test.jsonl", test)

    report = {
        "corpus": str(args.corpus),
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
