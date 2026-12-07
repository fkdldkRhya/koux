#!/usr/bin/env python3
"""Publish koux Layer 4 ONNX INT8 gate (and optional MLX LoRA adapter) to a PRIVATE Hugging Face Hub repo.

Strictly enforces `private=True` so proprietary/internal model bundles are never accidentally made public.

Usage:
  # 1) Dry run (generates staging manifest, SHA-256 checksums & Model Card preview)
  .private-data/.venv-train/bin/python scripts/publish_hf_private.py \
      --repo-id <your-hf-username>/koux-gate-encoder-v6 \
      --dry-run

  # 2) Upload to private Hugging Face repo (uses HF_TOKEN or `hf auth login` token)
  HF_TOKEN=hf_xxx .private-data/.venv-train/bin/python scripts/publish_hf_private.py \
      --repo-id <your-hf-username>/koux-gate-encoder-v6 \
      --mlx-adapter .private-data/corpus_v2/rewriter_kanana_8b_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_GATE_FILES = ("model_int8.onnx", "tokenizer.json")
OPTIONAL_GATE_FILES = ("gate_meta.json", "export_report.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_model_card(
    repo_id: str,
    *,
    int8_sha: str,
    int8_mb: float,
    has_mlx_adapter: bool,
) -> str:
    mlx_section = ""
    if has_mlx_adapter:
        mlx_section = """
## Included MLX LoRA Adapter (`mlx_adapter/`)
- Base model: `KYUNGYONG/kanana-1.5-8b-instruct-2505-mlx-4Bit` (Apache-2.0)
- Purpose: Standalone (no-gate) single-model Korean UX rewriter (`Aggregate F1 0.814`, `Overcorrection 9.0%`, `Real UI 55 F1 0.682`).
"""
    return f"""---
license: apache-2.0
language:
  - ko
tags:
  - korean
  - ux-writing
  - onnx
  - int8
  - koelectra
  - koux
---

# {repo_id} (Private)

Private Layer 4 ONNX INT8 defect gate model (`encoder_v6`, fine-tuned from `monologg/koelectra-base-v3-discriminator`, Apache-2.0) for **koux** Korean UX writing harness.

## Artifacts
- `model_int8.onnx` ({int8_mb:.2f} MB) — SHA-256: `{int8_sha}`
- `tokenizer.json` — Hugging Face fast WordPiece tokenizer
- `gate_meta.json` — Default max length (`160`) and threshold (`0.70`)
{mlx_section}
## Unseen Zero-Leakage Benchmark (`n=167`: Holdout 65 + Naturalness 47 + Real UI 55)
| Stack (Apache-2.0) | Holdout F1 | Naturalness F1 | Real UI 55 F1 | Aggregate F1 | Overcorrection | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `encoder_v6@0.70 + Qwen3-4B (MLX)` | 0.984 | 0.927 | **0.783** | **0.907** | 4.5% | **1.08s/it** |
| `encoder_v6@0.70 + Kanana-1.5-8B (MLX)` | 0.984 | **0.976** | 0.698 | 0.898 | **3.4%** | 1.73s/it |
| `encoder_v5@0.60 + Kanana-1.5-8B (MLX)` | 0.969 | 1.000 | 0.471 | 0.857 | 2.2% | 1.36s/it |

## Install into `koux` (Private Repo)
```bash
export HF_TOKEN=hf_xxx   # or `hf auth login`
koux gate install hf://{repo_id} --sha256 {int8_sha}
koux gate status
```
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Upload koux ONNX INT8 gate to a PRIVATE Hugging Face Hub repo.")
    ap.add_argument("--repo-id", required=True, help="Target HF repo ID (e.g. username/koux-gate-encoder-v6)")
    ap.add_argument(
        "--gate-dir",
        type=Path,
        default=ROOT / ".private-data" / "corpus_v2" / "encoder_v6_onnx",
        help="Local ONNX gate directory",
    )
    ap.add_argument(
        "--mlx-adapter",
        type=Path,
        default=None,
        help="Optional local MLX LoRA adapter directory to upload under `mlx_adapter/`",
    )
    ap.add_argument("--include-fp32", action="store_true", help="Also upload FP32 model.onnx (default: INT8 only)")
    ap.add_argument("--token", default=None, help="HF write token (default: HF_TOKEN env or cached login)")
    ap.add_argument("--commit-message", default="Upload koux encoder_v6 ONNX INT8 gate bundle")
    ap.add_argument("--dry-run", action="store_true", help="Stage files, print manifest & Model Card without uploading")
    args = ap.parse_args(argv)

    gate_dir = args.gate_dir.resolve()
    for fname in REQUIRED_GATE_FILES:
        if not (gate_dir / fname).is_file():
            raise FileNotFoundError(f"필수 게이트 파일이 없습니다: {gate_dir / fname}")

    int8_path = gate_dir / "model_int8.onnx"
    int8_sha = sha256_file(int8_path)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    with tempfile.TemporaryDirectory(prefix="koux-hf-stage-") as tmp:
        stage = Path(tmp)
        gate_files = list(REQUIRED_GATE_FILES)
        if args.include_fp32 and (gate_dir / "model.onnx").is_file():
            gate_files.append("model.onnx")
        for opt in OPTIONAL_GATE_FILES:
            if (gate_dir / opt).is_file():
                gate_files.append(opt)

        for fname in gate_files:
            shutil.copy2(gate_dir / fname, stage / fname)

        has_mlx = False
        if args.mlx_adapter is not None:
            ad_src = args.mlx_adapter.resolve()
            if not (ad_src / "adapters.safetensors").is_file():
                raise FileNotFoundError(f"MLX 어댑터 파일(adapters.safetensors)이 없습니다: {ad_src}")
            ad_dst = stage / "mlx_adapter"
            ad_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("adapters.safetensors", "adapter_config.json"):
                if (ad_src / fname).is_file():
                    shutil.copy2(ad_src / fname, ad_dst / fname)
            has_mlx = True

        readme = build_model_card(
            args.repo_id,
            int8_sha=int8_sha,
            int8_mb=int8_mb,
            has_mlx_adapter=has_mlx,
        )
        (stage / "README.md").write_text(readme, encoding="utf-8")

        manifest = []
        total_bytes = 0
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                sz = p.stat().st_size
                total_bytes += sz
                manifest.append({
                    "path": str(p.relative_to(stage)),
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "sha256": sha256_file(p),
                })

        print(json.dumps({
            "repo_id": args.repo_id,
            "private": True,
            "dry_run": args.dry_run,
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "files": manifest,
        }, ensure_ascii=False, indent=2))

        if args.dry_run:
            print("\n[dry-run] Skipping Hugging Face upload. Model Card preview generated cleanly.")
            return 0

        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub가 필요합니다 (`pip install 'koux[hf]'` 또는 `.private-data/.venv-train/bin/python` 사용)."
            ) from exc

        token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        api = HfApi(token=token)
        if not api.token:
            raise RuntimeError(
                "Hugging Face 쓰기 토큰이 없습니다. `HF_TOKEN=hf_...` 환경변수를 지정하거나 `hf auth login`을 먼저 실행하세요."
            )

        # Strictly create as PRIVATE repo
        repo_url = api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=True,
            exist_ok=True,
        )
        # Double-check privacy flag before uploading weights
        info = api.repo_info(repo_id=args.repo_id, repo_type="model")
        if not info.private:
            raise RuntimeError(
                f"보안 중단: 대상 저장소({args.repo_id})가 private=False(공개) 상태입니다! "
                "비공개 저장소로 전환한 뒤 다시 실행하세요."
            )

        print(f"[hf] Uploading to PRIVATE repo: {repo_url} ({total_bytes / (1024 * 1024):.2f} MB)...")
        api.upload_folder(
            folder_path=str(stage),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=args.commit_message,
        )
        print(f"[hf] ✓ Uploaded privately to {repo_url}")
        print(f"[hf]   Install command: HF_TOKEN=<token> koux gate install hf://{args.repo_id} --sha256 {int8_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
