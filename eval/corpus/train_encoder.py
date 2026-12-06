#!/usr/bin/env python3
"""Pilot Korean UX defect encoder gate trainer & evaluator (Apple MPS / CUDA / CPU).

Trains a permissive-license Korean bidirectional encoder
(`monologg/koelectra-base-v3-discriminator`, Apache-2.0, ~110M) on a repo-stratified
`train.jsonl` and evaluates strictly on held-out `test.jsonl` (zero repo leakage),
comparing directly against `rules-only` (`koux.naturalness.detect_awkward`) and
a TF-IDF + LogisticRegression linear baseline.

Run with the isolated training venv:
  .private-data/.venv-train/bin/python eval/corpus/train_encoder.py \
    --data .private-data/corpus_v2/baseline \
    --out .private-data/corpus_v2/encoder_v1
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

# Import eval_baseline helpers directly without requiring editable install in .venv-train
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from eval_baseline import evaluate_predictions, evaluate_rules_only, wilson_ci  # noqa: E402


DEFAULT_MODEL = "monologg/koelectra-base-v3-discriminator"  # Apache-2.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def format_input(ex: dict[str, Any], *, use_context: bool = True, use_en: bool = False) -> str:
    txt = ex["text"].strip()
    en = (ex.get("en") or "").strip() if use_en else ""
    en_tail = f" | en: {en}" if en else ""
    if not use_context:
        return f"{txt}{en_tail}"
    dom = ex.get("domain", "ui")
    comp = ex.get("component_type", "general")
    return f"[{dom}:{comp}] {txt}{en_tail}"


def split_train_val_by_repo(
    train_rows: list[dict[str, Any]],
    val_ratio: float = 0.22,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Hold out whole repo(s) inside train for threshold & early-stopping selection."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pos_by_repo: Counter[str] = Counter()
    for ex in train_rows:
        by_repo[ex["repo"]].append(ex)
        if ex["label"] == 1:
            pos_by_repo[ex["repo"]] += 1

    if len(by_repo) <= 2:
        # Stratified fallback if too few repos
        pos = [r for r in train_rows if r["label"] == 1]
        neg = [r for r in train_rows if r["label"] == 0]
        vp = max(1, round(len(pos) * val_ratio))
        vn = max(1, round(len(neg) * val_ratio))
        return pos[vp:] + neg[vn:], pos[:vp] + neg[:vn], ["<stratified>"]

    total_pos = sum(pos_by_repo.values())
    target_pos = max(2, round(total_pos * val_ratio))
    repos_sorted = sorted(by_repo.keys(), key=lambda r: (-pos_by_repo[r], -len(by_repo[r]), r))
    anchor = repos_sorted[0]  # keep largest repo in fit split

    val_repos: set[str] = set()
    val_pos = 0
    for r in sorted(repos_sorted[1:], key=lambda x: (-pos_by_repo[x], x)):
        if pos_by_repo[r] == 0:
            continue
        if val_pos + pos_by_repo[r] <= total_pos * 0.4 or not val_repos:
            val_repos.add(r)
            val_pos += pos_by_repo[r]
            if val_pos >= target_pos:
                break

    if not val_repos:
        val_repos.add(repos_sorted[-1])

    fit = [ex for ex in train_rows if ex["repo"] not in val_repos]
    val = [ex for ex in train_rows if ex["repo"] in val_repos]
    return fit, val, sorted(val_repos)


class TextClsDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_len: int = 160,
        use_context: bool = True,
        use_en: bool = False,
    ) -> None:
        self.texts = [format_input(r, use_context=use_context, use_en=use_en) for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.enc = tokenizer(
            self.texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def pick_thresholds(y_true: list[int], probs: list[float]) -> dict[str, float]:
    """Select operating thresholds strictly on validation probabilities."""
    best_f1_t = 0.5
    best_f1 = -1.0

    low_fpr_10_t = 0.95
    low_fpr_10_rec = -1.0

    low_fpr_5_t = 0.95
    low_fpr_5_rec = -1.0

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs)
    pos_n = int((y_arr == 1).sum())
    neg_n = int((y_arr == 0).sum())

    for t in np.linspace(0.05, 0.95, 91):
        pred = (p_arr >= t).astype(int)
        tp = int(((pred == 1) & (y_arr == 1)).sum())
        fp = int(((pred == 1) & (y_arr == 0)).sum())
        rec = tp / pos_n if pos_n else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        fpr = fp / neg_n if neg_n else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_f1_t = float(round(t, 3))
        if fpr <= 0.10 and rec >= low_fpr_10_rec:
            low_fpr_10_rec = rec
            low_fpr_10_t = float(round(t, 3))
        if fpr <= 0.05 and rec >= low_fpr_5_rec:
            low_fpr_5_rec = rec
            low_fpr_5_t = float(round(t, 3))

    return {
        "best_f1": best_f1_t,
        "low_fpr_10pct": low_fpr_10_t,
        "low_fpr_5pct": low_fpr_5_t,
    }


def score_probs(examples: list[dict[str, Any]], probs: list[float], thresholds: dict[str, float]) -> dict[str, Any]:
    y = [int(ex["label"]) for ex in examples]
    roc = float(roc_auc_score(y, probs)) if len(set(y)) > 1 else 0.0
    pr = float(average_precision_score(y, probs)) if len(set(y)) > 1 else 0.0
    out: dict[str, Any] = {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "operating_points": {},
    }
    for name, thr in thresholds.items():
        preds = [1 if p >= thr else 0 for p in probs]
        m = evaluate_predictions(examples, preds)
        m["threshold"] = thr
        out["operating_points"][name] = m
    return out


def score_hybrid(examples: list[dict[str, Any]], probs: list[float], thresholds: dict[str, float]) -> dict[str, Any]:
    """Evaluate Layer 3 deterministic rules OR Layer 4 encoder gate cascade."""
    from koux.naturalness import detect_awkward
    from koux.types import ComponentType

    rule_hits: list[list[str]] = []
    for ex in examples:
        try:
            comp = ComponentType(ex.get("component_type", "general"))
        except ValueError:
            comp = ComponentType.GENERAL
        hits = detect_awkward(ex["text"], comp)
        rule_hits.append([f"{h.kind}:{h.token}" for h in hits])

    out: dict[str, Any] = {"operating_points": {}}
    for name, thr in thresholds.items():
        preds = [1 if (rh or p >= thr) else 0 for rh, p in zip(rule_hits, probs)]
        tags = [rh + ([f"encoder:{p:.2f}"] if p >= thr else []) for rh, p in zip(rule_hits, probs)]
        m = evaluate_predictions(examples, preds, extra_hit_tags=tags)
        m["threshold"] = thr
        out["operating_points"][name] = m
    return out


def run_tfidf_baseline(
    fit_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    use_context: bool = True,
) -> dict[str, Any]:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_features=30000)
    X_fit = vec.fit_transform([format_input(r, use_context=use_context) for r in fit_rows])
    y_fit = [int(r["label"]) for r in fit_rows]

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.5)
    clf.fit(X_fit, y_fit)

    val_probs = clf.predict_proba(vec.transform([format_input(r, use_context=use_context) for r in val_rows]))[:, 1].tolist()
    test_probs = clf.predict_proba(vec.transform([format_input(r, use_context=use_context) for r in test_rows]))[:, 1].tolist()

    thrs = pick_thresholds([int(r["label"]) for r in val_rows], val_probs)
    return {
        "val": score_probs(val_rows, val_probs, thrs),
        "test": score_probs(test_rows, test_probs, thrs),
        "thresholds": thrs,
    }


def _trim_batch(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Trim trailing pad tokens to the longest sequence in the current batch."""
    max_t = max(8, int(inputs["attention_mask"].sum(dim=1).max().item()))
    return {k: v[:, :max_t] for k, v in inputs.items()}


@torch.no_grad()
def predict_probs(model: Any, loader: DataLoader, device: torch.device) -> list[float]:
    model.eval()
    probs: list[float] = []
    for batch in loader:
        inputs = _trim_batch({k: v.to(device) for k, v in batch.items() if k != "labels"})
        logits = model(**inputs).logits
        p1 = torch.softmax(logits, dim=-1)[:, 1]
        probs.extend(p1.detach().cpu().tolist())
    return probs


class PairClsDataset(Dataset):
    """Yields matched (natural_ko, awkward_ko) pairs for length-invariant pairwise margin training."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        tokenizer: Any,
        max_len: int = 160,
        use_context: bool = True,
        use_en: bool = False,
    ) -> None:
        nat_texts = [format_input({**p, "text": p["natural_ko"]}, use_context=use_context, use_en=use_en) for p in pairs]
        awk_texts = [format_input({**p, "text": p["awkward_ko"]}, use_context=use_context, use_en=use_en) for p in pairs]
        self.nat_enc = tokenizer(nat_texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        self.awk_enc = tokenizer(awk_texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

    def __len__(self) -> int:
        return self.nat_enc["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "nat": {k: v[idx] for k, v in self.nat_enc.items()},
            "awk": {k: v[idx] for k, v in self.awk_enc.items()},
        }


class HardNegPairDataset(Dataset):
    """Yields matched (natural_a, natural_b) hard-negative pairs where BOTH sides are natural Korean (label=0)."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        tokenizer: Any,
        max_len: int = 160,
        use_context: bool = True,
        use_en: bool = False,
    ) -> None:
        a_texts = [format_input({**p, "text": p["natural_a"]}, use_context=use_context, use_en=use_en) for p in pairs]
        b_texts = [format_input({**p, "text": p["natural_b"]}, use_context=use_context, use_en=use_en) for p in pairs]
        self.a_enc = tokenizer(a_texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        self.b_enc = tokenizer(b_texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")

    def __len__(self) -> int:
        return self.a_enc["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "a": {k: v[idx] for k, v in self.a_enc.items()},
            "b": {k: v[idx] for k, v in self.b_enc.items()},
        }


def train_koelectra(
    fit_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    *,
    model_name: str,
    out_dir: Path,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_len: int = 160,
    seed: int = 42,
    use_context: bool = True,
    use_en: bool = False,
    pairwise_fit: list[dict[str, Any]] | None = None,
    pairwise_val: list[dict[str, Any]] | None = None,
    hard_neg_fit: list[dict[str, Any]] | None = None,
    naturalness_rows: list[dict[str, Any]] | None = None,
    margin: float = 1.5,
    hn_weight: float = 0.35,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    fit_ds = TextClsDataset(fit_rows, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en) if fit_rows else None
    val_ds = TextClsDataset(val_rows, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en)
    test_ds = TextClsDataset(test_rows, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en)

    fit_loader = DataLoader(fit_ds, batch_size=batch_size, shuffle=True) if fit_ds is not None else None
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    pair_loader = (
        DataLoader(
            PairClsDataset(pairwise_fit, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en),
            batch_size=max(4, batch_size // 2),
            shuffle=True,
        )
        if pairwise_fit
        else None
    )
    hn_loader = (
        DataLoader(
            HardNegPairDataset(hard_neg_fit, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en),
            batch_size=max(4, batch_size // 2),
            shuffle=True,
        )
        if hard_neg_fit
        else None
    )
    pair_val_rows: list[dict[str, Any]] = []
    if pairwise_val:
        for p in pairwise_val:
            pair_val_rows.append({**p, "text": p["natural_ko"], "label": 0})
            pair_val_rows.append({**p, "text": p["awkward_ko"], "label": 1})
    pair_val_loader = (
        DataLoader(TextClsDataset(pair_val_rows, tokenizer, max_len=max_len, use_context=use_context, use_en=use_en), batch_size=32, shuffle=False)
        if pair_val_rows
        else None
    )

    n_pos = sum(1 for r in fit_rows if r["label"] == 1)
    n_neg = len(fit_rows) - n_pos
    pos_weight = min(3.0, max(1.0, n_neg / max(1, n_pos))) if fit_rows else 1.0
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight], device=device))
    ce_unweighted = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_ep = (
        (len(fit_loader) if fit_loader else 0)
        + (len(pair_loader) if pair_loader else 0)
        + (len(hn_loader) if (hn_loader and hn_weight > 0.0) else 0)
    )
    total_steps = max(1, steps_per_ep * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.1)), num_training_steps=total_steps
    )

    best_sel_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    y_val = [int(r["label"]) for r in val_rows]
    y_pval = [int(r["label"]) for r in pair_val_rows]

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0

        # Interleave pair, hard-negative, and real batches randomly within each epoch
        # to prevent sequential all-negative blocks from collapsing positive probabilities.
        step_pool: list[tuple[str, Any]] = []
        if pair_loader is not None:
            step_pool.extend(("pair", b) for b in pair_loader)
        if hn_loader is not None and hn_weight > 0.0:
            step_pool.extend(("hn", b) for b in hn_loader)
        if fit_loader is not None:
            step_pool.extend(("fit", b) for b in fit_loader)
        random.Random(seed + ep).shuffle(step_pool)

        for kind, batch in step_pool:
            optimizer.zero_grad()
            if kind == "pair":
                nat_in = _trim_batch({k: v.to(device) for k, v in batch["nat"].items()})
                awk_in = _trim_batch({k: v.to(device) for k, v in batch["awk"].items()})
                logits_nat = model(**nat_in).logits
                logits_awk = model(**awk_in).logits
                bsz = logits_nat.shape[0]
                ce = 0.5 * (
                    ce_unweighted(logits_nat, torch.zeros(bsz, dtype=torch.long, device=device))
                    + ce_unweighted(logits_awk, torch.ones(bsz, dtype=torch.long, device=device))
                )
                s_nat = logits_nat[:, 1] - logits_nat[:, 0]
                s_awk = logits_awk[:, 1] - logits_awk[:, 0]
                rank_loss = torch.relu(margin - (s_awk - s_nat)).mean()
                loss = ce + 0.5 * rank_loss
            elif kind == "hn":
                a_in = _trim_batch({k: v.to(device) for k, v in batch["a"].items()})
                b_in = _trim_batch({k: v.to(device) for k, v in batch["b"].items()})
                logits_a = model(**a_in).logits
                logits_b = model(**b_in).logits
                bsz = logits_a.shape[0]
                zeros = torch.zeros(bsz, dtype=torch.long, device=device)
                ce_hn = 0.5 * (ce_unweighted(logits_a, zeros) + ce_unweighted(logits_b, zeros))
                s_a = logits_a[:, 1] - logits_a[:, 0]
                s_b = logits_b[:, 1] - logits_b[:, 0]
                # Both sides are acceptable stylistic variants -> gently pull toward label=0 and match scores
                consistency = ((s_a - s_b) ** 2).mean()
                loss = hn_weight * (ce_hn + 0.25 * consistency)
            else:
                labels = batch["labels"].to(device)
                inputs = _trim_batch({k: v.to(device) for k, v in batch.items() if k != "labels"})
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            n_steps += 1

        val_probs = predict_probs(model, val_loader, device)
        val_pr = float(average_precision_score(y_val, val_probs)) if len(set(y_val)) > 1 else 0.0
        val_roc = float(roc_auc_score(y_val, val_probs)) if len(set(y_val)) > 1 else 0.0

        pair_acc = None
        sel_score = val_pr
        if pair_val_loader is not None:
            pprobs = predict_probs(model, pair_val_loader, device)
            wins = sum(1 for i in range(0, len(pprobs), 2) if pprobs[i + 1] > pprobs[i])
            pair_acc = wins / max(1, len(pprobs) // 2)
            pval_roc = float(roc_auc_score(y_pval, pprobs))
            sel_score = 0.5 * pair_acc + 0.5 * val_roc
        else:
            pval_roc = None

        avg_loss = total_loss / max(1, n_steps)
        row_h: dict[str, Any] = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_pr_auc": round(val_pr, 4),
            "val_roc_auc": round(val_roc, 4),
        }
        if pair_acc is not None:
            row_h["pair_val_acc"] = round(pair_acc, 4)
            row_h["pair_val_roc"] = round(pval_roc, 4)
        history.append(row_h)
        extra_msg = f" pair_val_acc={pair_acc:.3f} pair_val_roc={pval_roc:.3f}" if pair_acc is not None else ""
        print(f"  [epoch {ep}/{epochs}] loss={avg_loss:.4f} val_pr_auc={val_pr:.4f} val_roc_auc={val_roc:.4f}{extra_msg}", flush=True)

        if sel_score > best_sel_score:
            best_sel_score = sel_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_probs = predict_probs(model, val_loader, device)
    test_probs = predict_probs(model, test_loader, device)
    thrs = pick_thresholds(y_val, val_probs)

    t_inf0 = time.time()
    _ = predict_probs(model, test_loader, device)
    inf_ms_per_item = ((time.time() - t_inf0) * 1000.0) / max(1, len(test_rows))

    ckpt_dir = out_dir / "best_model"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    with (out_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for ex, p in zip(test_rows, test_probs):
            fh.write(json.dumps({**ex, "prob_defect": round(p, 4)}, ensure_ascii=False) + "\n")

    nat_eval_res = None
    if naturalness_rows:
        nat_ds = TextClsDataset(naturalness_rows, tokenizer, max_len=max_len, use_context=use_context, use_en=False)
        nat_loader = DataLoader(nat_ds, batch_size=32, shuffle=False)
        nat_probs = predict_probs(model, nat_loader, device)
        nat_thrs = {**thrs, "fixed_0.65": 0.65, "fixed_0.75": 0.75}
        nat_eval_res = {
            "encoder_only": score_probs(naturalness_rows, nat_probs, nat_thrs),
            "hybrid": score_hybrid(naturalness_rows, nat_probs, nat_thrs),
        }

    return {
        "model_name": model_name,
        "device": str(device),
        "pos_weight": round(pos_weight, 3),
        "train_seconds": round(time.time() - t0, 1),
        "infer_ms_per_item": round(inf_ms_per_item, 2),
        "history": history,
        "thresholds": thrs,
        "val": score_probs(val_rows, val_probs, thrs),
        "test": score_probs(test_rows, test_probs, thrs),
        "hybrid_test": score_hybrid(test_rows, test_probs, thrs),
        "naturalness_eval": nat_eval_res,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Apache-2.0 Korean encoder gate and compare with rules-only & TF-IDF.")
    ap.add_argument("--data", type=Path, required=True, help="Baseline directory containing train.jsonl & test.jsonl")
    ap.add_argument("--extra-train", type=Path, default=None, help="Optional extra labeled JSONL merged into fit ONLY")
    ap.add_argument("--pairwise-pairs", type=Path, default=None, help="Optional minimal_pairs.jsonl for length-invariant pairwise margin training")
    ap.add_argument("--hard-neg-pairs", type=Path, default=None, help="Optional synthetic hard_neg_pairs.jsonl (natural_a, natural_b) for neutrality loss")
    ap.add_argument("--triaged-house-style", type=Path, default=None, help="Optional triaged_all.jsonl to extract non-test/non-val real house_style hard-neg pairs")
    ap.add_argument("--naturalness-eval", type=Path, default=Path("eval/naturalness.jsonl"), help="Optional zero-shot naturalness.jsonl benchmark")
    ap.add_argument("--min-real-len", type=int, default=0, help="Filter real fit_rows to min char length to avoid short-label length bias")
    ap.add_argument("--real-repeat", type=int, default=1, help="Repeat real fit_rows N times when merging with --extra-train")
    ap.add_argument("--margin", type=float, default=1.5, help="Margin for pairwise ranking loss")
    ap.add_argument("--hn-weight", type=float, default=0.35, help="Loss weight for hard-negative neutrality pairs")
    ap.add_argument("--use-en", action="store_true", help="Append English source text (`| en: ...`) when available")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--out", type=Path, required=True, help="Output directory for model & comparison report")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-context", action="store_true")
    args = ap.parse_args(argv)

    train_rows = [json.loads(ln) for ln in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_rows = [json.loads(ln) for ln in (args.data / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_repos = {r["repo"] for r in test_rows}

    fit_rows, val_rows, val_repos = split_train_val_by_repo(train_rows)
    if args.min_real_len > 0:
        fit_rows = [r for r in fit_rows if len(r["text"].strip()) >= args.min_real_len]
    real_fit_n = len(fit_rows)
    extra_fit_n = 0
    blocked_repos = test_repos | set(val_repos)

    pairwise_fit: list[dict[str, Any]] | None = None
    pairwise_val: list[dict[str, Any]] | None = None
    pair_val_repos: list[str] = []
    if args.pairwise_pairs:
        all_pairs = [json.loads(ln) for ln in args.pairwise_pairs.read_text(encoding="utf-8").splitlines() if ln.strip()]
        leaked = {p["repo"] for p in all_pairs} & blocked_repos
        if leaked:
            raise SystemExit(f"Leakage detected in --pairwise-pairs! Repos overlap val/test: {sorted(leaked)}")
        by_r = Counter(p["repo"] for p in all_pairs)
        target_pv = max(20, round(len(all_pairs) * 0.20))
        pv_repos: set[str] = set()
        pv_n = 0
        for r, cnt in sorted(by_r.items(), key=lambda kv: (-kv[1], kv[0])):
            if r in {"go-gitea/gitea", "casdoor/casdoor", "gogs/gogs"}:
                continue
            if pv_n < target_pv and pv_n + cnt <= len(all_pairs) * 0.30:
                pv_repos.add(r)
                pv_n += cnt
        pair_val_repos = sorted(pv_repos)
        pairwise_fit = [p for p in all_pairs if p["repo"] not in pv_repos]
        pairwise_val = [p for p in all_pairs if p["repo"] in pv_repos]
        fit_rows = [r for r in fit_rows if r["repo"] not in pv_repos]

    hard_neg_fit: list[dict[str, Any]] = []
    blocked_hn = blocked_repos | set(pair_val_repos)
    if args.hard_neg_pairs and args.hard_neg_pairs.exists():
        for ln in args.hard_neg_pairs.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            p = json.loads(ln)
            if p.get("repo") in blocked_hn:
                continue
            if p.get("natural_a") and p.get("natural_b"):
                hard_neg_fit.append(p)
    if args.triaged_house_style and args.triaged_house_style.exists():
        for ln in args.triaged_house_style.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("change_type") != "house_style" or r.get("repo") in blocked_hn:
                continue
            b = (r.get("before") or "").strip()
            a = (r.get("after") or "").strip()
            if b and a and b != a:
                hard_neg_fit.append({
                    "repo": r["repo"],
                    "domain": r.get("domain", "ui"),
                    "component_type": r.get("component_type", "general"),
                    "en": r.get("en_after"),
                    "natural_a": b,
                    "natural_b": a,
                    "source": "real_house_style",
                })

    if args.extra_train:
        extra_rows = [json.loads(ln) for ln in args.extra_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
        leaked = {r["repo"] for r in extra_rows} & blocked_repos
        if leaked:
            raise SystemExit(f"Leakage detected in --extra-train! Repos overlap val/test: {sorted(leaked)}")
        extra_fit_n = len(extra_rows)
        fit_rows = (fit_rows * max(1, args.real_repeat)) + extra_rows

    naturalness_rows: list[dict[str, Any]] | None = None
    if args.naturalness_eval and args.naturalness_eval.exists():
        naturalness_rows = []
        for ln in args.naturalness_eval.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            naturalness_rows.append({
                "repo": "eval/naturalness",
                "text": r["text"],
                "label": 0 if r["label"] == "keep" else 1,
                "component_type": r.get("component_type", "general"),
                "domain": "ui",
                "source": "naturalness_keep" if r["label"] == "keep" else "naturalness_change",
                "defect_kind": "none" if r["label"] == "keep" else "naturalness",
            })

    print(
        f"[split] fit={len(fit_rows)} (real={real_fit_n}, extra={extra_fit_n}, pos={sum(r['label'] for r in fit_rows)}), "
        f"pair_fit={len(pairwise_fit or [])}, pair_val={len(pairwise_val or [])} (repos={pair_val_repos}), "
        f"hard_neg_fit={len(hard_neg_fit)}, use_en={args.use_en}, "
        f"val={len(val_rows)} (pos={sum(r['label'] for r in val_rows)}, repos={val_repos}), "
        f"test={len(test_rows)} (pos={sum(r['label'] for r in test_rows)})",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    use_ctx = not args.no_context

    rules_test = evaluate_rules_only(test_rows)
    tfidf_fit = list(fit_rows)
    if pairwise_fit:
        for p in pairwise_fit:
            tfidf_fit.append({**p, "text": p["natural_ko"], "label": 0})
            tfidf_fit.append({**p, "text": p["awkward_ko"], "label": 1})
    for h in hard_neg_fit:
        tfidf_fit.append({**h, "text": h["natural_a"], "label": 0})
        tfidf_fit.append({**h, "text": h["natural_b"], "label": 0})
    tfidf_res = run_tfidf_baseline(tfidf_fit, val_rows, test_rows, use_context=use_ctx)
    enc_res = train_koelectra(
        fit_rows,
        val_rows,
        test_rows,
        model_name=args.model,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        max_len=args.max_len,
        seed=args.seed,
        use_context=use_ctx,
        use_en=args.use_en,
        pairwise_fit=pairwise_fit,
        pairwise_val=pairwise_val,
        hard_neg_fit=hard_neg_fit or None,
        naturalness_rows=naturalness_rows,
        margin=args.margin,
        hn_weight=args.hn_weight,
    )

    report = {
        "data_dir": str(args.data),
        "extra_train": str(args.extra_train) if args.extra_train else None,
        "pairwise_pairs": str(args.pairwise_pairs) if args.pairwise_pairs else None,
        "hard_neg_pairs": str(args.hard_neg_pairs) if args.hard_neg_pairs else None,
        "triaged_house_style": str(args.triaged_house_style) if args.triaged_house_style else None,
        "hn_weight": args.hn_weight,
        "min_real_len": args.min_real_len,
        "real_repeat": max(1, args.real_repeat),
        "use_context": use_ctx,
        "use_en": args.use_en,
        "splits": {
            "fit": {"n": len(fit_rows), "real_n": real_fit_n, "extra_n": extra_fit_n, "pos": sum(r["label"] for r in fit_rows)},
            "pairwise_fit": len(pairwise_fit or []),
            "pairwise_val": {"n": len(pairwise_val or []), "repos": pair_val_repos},
            "hard_neg_fit": len(hard_neg_fit),
            "val": {"n": len(val_rows), "pos": sum(r["label"] for r in val_rows), "repos": val_repos},
            "test": {"n": len(test_rows), "pos": sum(r["label"] for r in test_rows), "repos": sorted(test_repos)},
        },
        "rules_only_test": rules_test,
        "tfidf_logreg": tfidf_res,
        "encoder_koelectra": enc_res,
    }
    (args.out / "comparison_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    keys = ("threshold", "recall", "recall_ci95", "fpr_overcorrection", "fpr_ci95", "precision", "f1")
    summary_out: dict[str, Any] = {
        "rules_only": {k: rules_test[k] for k in ("recall", "recall_ci95", "fpr_overcorrection", "fpr_ci95", "precision", "f1")},
        "tfidf_best_f1": {k: tfidf_res["test"]["operating_points"]["best_f1"][k] for k in keys} | {"pr_auc": tfidf_res["test"]["pr_auc"], "roc_auc": tfidf_res["test"]["roc_auc"]},
        "koelectra_best_f1": {k: enc_res["test"]["operating_points"]["best_f1"][k] for k in keys} | {"pr_auc": enc_res["test"]["pr_auc"], "roc_auc": enc_res["test"]["roc_auc"]},
        "koelectra_low_fpr_10": {k: enc_res["test"]["operating_points"]["low_fpr_10pct"][k] for k in keys},
        "hybrid_low_fpr_10": {k: enc_res["hybrid_test"]["operating_points"]["low_fpr_10pct"][k] for k in keys},
        "hybrid_low_fpr_5": {k: enc_res["hybrid_test"]["operating_points"]["low_fpr_5pct"][k] for k in keys},
        "hybrid_best_f1": {k: enc_res["hybrid_test"]["operating_points"]["best_f1"][k] for k in keys},
    }
    if enc_res.get("naturalness_eval"):
        ne = enc_res["naturalness_eval"]
        summary_out["naturalness_eval"] = {
            "roc_auc": ne["encoder_only"]["roc_auc"],
            "pr_auc": ne["encoder_only"]["pr_auc"],
            "hybrid_0.65": {k: ne["hybrid"]["operating_points"]["fixed_0.65"][k] for k in ("recall", "fpr_overcorrection", "precision", "f1")},
            "hybrid_0.75": {k: ne["hybrid"]["operating_points"]["fixed_0.75"][k] for k in ("recall", "fpr_overcorrection", "precision", "f1")},
        }
    print("\n=== TEST COMPARISON SUMMARY ===")
    print(json.dumps(summary_out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


