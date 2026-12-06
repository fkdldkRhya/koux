"""Export a fine-tuned KoELECTRA checkpoint to ONNX FP32 + INT8 and verify parity & latency.

Usage:
  .private-data/.venv-train/bin/python eval/corpus/export_onnx_gate.py \
      --model-dir .private-data/corpus_v2/encoder_v4 \
      --out .private-data/corpus_v2/encoder_v4_onnx \
      --test-jsonl .private-data/corpus_v2/baseline/test.jsonl \
      --naturalness-jsonl eval/naturalness.jsonl
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import average_precision_score, roc_auc_score
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from koux.gate import format_gate_input  # noqa: E402


def resolve_model_dir(path: Path) -> Path:
    if not (path / "config.json").is_file() and (path / "best_model" / "config.json").is_file():
        return path / "best_model"
    return path


def load_eval_items(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = []
    for r in rows:
        lbl = r.get("label")
        y = int(lbl) if isinstance(lbl, int) else (0 if lbl == "keep" else 1)
        out.append(
            {
                "text": r["text"],
                "component_type": r.get("component_type", "general"),
                "label": y,
                "formatted": format_gate_input(r["text"], r.get("component_type")),
            }
        )
    return out


def export_fp32_onnx(model: Any, tokenizer: Any, onnx_path: Path, max_len: int) -> None:
    model_cpu = model.to("cpu").eval()
    sample = tokenizer(
        ["[ui:toast] 변경 사항을 저장했습니다.", "[ui:error] 요청하신 작업을 처리할 수 없습니다."],
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_names = ["input_ids", "attention_mask"]
    inputs = (sample["input_ids"], sample["attention_mask"])
    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "logits": {0: "batch"},
    }
    if "token_type_ids" in sample:
        input_names.append("token_type_ids")
        inputs = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])
        dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, use_token_type: bool) -> None:
            super().__init__()
            self.inner = inner
            self.use_token_type = use_token_type

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
            if self.use_token_type and token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            return self.inner(**kwargs).logits

    wrapper = _LogitsWrapper(model_cpu, use_token_type=("token_type_ids" in sample)).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            inputs,
            str(onnx_path),
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )


def softmax_pos(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.sum(exp, axis=-1, keepdims=True)
    return probs[:, 1]


def score_pytorch(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    max_len: int,
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    model.to(device).eval()
    # Warmup
    with torch.no_grad():
        w_enc = tokenizer(texts[:4], truncation=True, padding=True, max_length=max_len, return_tensors="pt")
        _ = model(**{k: v.to(device) for k, v in w_enc.items()}).logits
        if device.type == "mps":
            torch.mps.synchronize()

    t0 = time.perf_counter()
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            enc = tokenizer(chunk, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            p1 = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
            probs.extend(float(p) for p in p1)
        if device.type == "mps":
            torch.mps.synchronize()
    dt = time.perf_counter() - t0
    return np.asarray(probs, dtype=np.float64), dt


def score_onnx(
    onnx_path: Path,
    tok_json: Path,
    texts: list[str],
    max_len: int,
    providers: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, float, float]:
    t_load = time.perf_counter()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    tok = Tokenizer.from_file(str(tok_json))
    tok.enable_truncation(max_length=max_len)
    pad_id = tok.token_to_id("[PAD]") or 0
    tok.enable_padding(pad_id=pad_id, pad_token="[PAD]")
    load_s = time.perf_counter() - t_load

    input_names = {inp.name for inp in sess.get_inputs()}

    def _run_chunk(chunk: list[str]) -> np.ndarray:
        encs = tok.encode_batch(chunk)
        feed: dict[str, np.ndarray] = {
            "input_ids": np.asarray([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in encs], dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.asarray([e.type_ids for e in encs], dtype=np.int64)
        logits = sess.run(["logits"], feed)[0]
        return softmax_pos(logits)

    # Warmup
    _ = _run_chunk(texts[:4])

    t0 = time.perf_counter()
    out: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        out.append(_run_chunk(texts[i : i + batch_size]))
    dt = time.perf_counter() - t0
    return np.concatenate(out).astype(np.float64), dt, load_s


def compare_probs(ref: np.ndarray, cand: np.ndarray, labels: list[int], thr: float = 0.70) -> dict[str, Any]:
    diff = np.abs(ref - cand)
    corr = float(np.corrcoef(ref, cand)[0, 1]) if len(ref) > 1 else 1.0
    agree = float(np.mean((ref >= thr) == (cand >= thr)))
    return {
        "max_abs_diff": round(float(np.max(diff)), 5),
        "mae": round(float(np.mean(diff)), 5),
        "pearson_r": round(corr, 6),
        "thr_agree_0.70": round(agree, 4),
        "roc_auc": round(float(roc_auc_score(labels, cand)), 4),
        "pr_auc": round(float(average_precision_score(labels, cand)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--test-jsonl", type=Path, default=ROOT / ".private-data/corpus_v2/baseline/test.jsonl")
    ap.add_argument("--naturalness-jsonl", type=Path, default=ROOT / "eval/naturalness.jsonl")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    src_dir = resolve_model_dir(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[export] Loading PyTorch model from {src_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(src_dir))

    fp32_path = args.out / "model.onnx"
    int8_path = args.out / "model_int8.onnx"

    print(f"[export] Exporting FP32 ONNX -> {fp32_path}...", flush=True)
    export_fp32_onnx(model, tokenizer, fp32_path, max_len=args.max_len)

    print(f"[export] Quantizing INT8 dynamic ONNX -> {int8_path}...", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    for fname in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, args.out / fname)

    fp32_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
    safetensors_path = src_dir / "model.safetensors"
    pt_mb = round(safetensors_path.stat().st_size / (1024 * 1024), 2) if safetensors_path.is_file() else 0.0

    meta = {
        "format": "onnx",
        "onnx_file": "model_int8.onnx",
        "fp32_file": "model.onnx",
        "max_len": args.max_len,
        "default_threshold": 0.70,
        "source_model_dir": str(src_dir),
        "sizes_mb": {"pytorch_safetensors": pt_mb, "onnx_fp32": fp32_mb, "onnx_int8": int8_mb},
    }
    (args.out / "gate_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[export] Sizes: PyTorch={pt_mb}MB | ONNX FP32={fp32_mb}MB | ONNX INT8={int8_mb}MB ({round(100*int8_mb/max(1,pt_mb),1)}%)", flush=True)

    # Benchmark parity & latency across test_jsonl and naturalness_jsonl
    datasets: dict[str, list[dict[str, Any]]] = {}
    if args.test_jsonl.is_file():
        datasets["corpus_v2_test"] = load_eval_items(args.test_jsonl)
    if args.naturalness_jsonl.is_file():
        datasets["naturalness_eval"] = load_eval_items(args.naturalness_jsonl)

    pt_device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok_json = args.out / "tokenizer.json"

    report: dict[str, Any] = {"meta": meta, "benchmarks": {}}
    for ds_name, items in datasets.items():
        texts = [it["formatted"] for it in items]
        labels = [it["label"] for it in items]
        n = len(texts)

        pt_probs, pt_s = score_pytorch(model, tokenizer, texts, pt_device, args.max_len, args.batch_size)
        fp32_probs, fp32_s, fp32_load = score_onnx(fp32_path, tok_json, texts, args.max_len, ["CPUExecutionProvider"], args.batch_size)
        int8_probs, int8_s, int8_load = score_onnx(int8_path, tok_json, texts, args.max_len, ["CPUExecutionProvider"], args.batch_size)

        # Single-item batch=1 latency test (realistic hook/check latency)
        _, int8_s1, _ = score_onnx(int8_path, tok_json, texts[:20], args.max_len, ["CPUExecutionProvider"], batch_size=1)
        _, fp32_s1, _ = score_onnx(fp32_path, tok_json, texts[:20], args.max_len, ["CPUExecutionProvider"], batch_size=1)

        ds_rep = {
            "n": n,
            "pytorch_mps": {
                "device": str(pt_device),
                "total_ms": round(pt_s * 1000, 1),
                "ms_per_item_b32": round(pt_s * 1000 / n, 2),
                "roc_auc": round(float(roc_auc_score(labels, pt_probs)), 4),
                "pr_auc": round(float(average_precision_score(labels, pt_probs)), 4),
            },
            "onnx_fp32_cpu": {
                "load_s": round(fp32_load, 3),
                "total_ms": round(fp32_s * 1000, 1),
                "ms_per_item_b32": round(fp32_s * 1000 / n, 2),
                "ms_per_item_b1": round(fp32_s1 * 1000 / min(20, n), 2),
                **compare_probs(pt_probs, fp32_probs, labels),
            },
            "onnx_int8_cpu": {
                "load_s": round(int8_load, 3),
                "total_ms": round(int8_s * 1000, 1),
                "ms_per_item_b32": round(int8_s * 1000 / n, 2),
                "ms_per_item_b1": round(int8_s1 * 1000 / min(20, n), 2),
                **compare_probs(pt_probs, int8_probs, labels),
            },
        }
        report["benchmarks"][ds_name] = ds_rep
        print(f"\n=== Parity & Latency: {ds_name} (n={n}) ===", flush=True)
        print(json.dumps(ds_rep, ensure_ascii=False, indent=2), flush=True)

    (args.out / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[export] Saved report -> {args.out / 'export_report.json'}", flush=True)


if __name__ == "__main__":
    main()
