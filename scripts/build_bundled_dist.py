#!/usr/bin/env python3
"""Build a self-contained koux wheel with the ONNX INT8 Layer 4 gate embedded inside `koux/bundled/gate/`.

Also creates a standalone `.tar.gz` + `.sha256` gate bundle archive in `dist/` for
private releases / Homebrew / CDN distribution.

Usage:
  .venv/bin/python scripts/build_bundled_dist.py \
      --gate-dir .private-data/corpus_v2/encoder_v6_onnx
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING_DIR = ROOT / "src" / "koux" / "bundled" / "gate"
REQUIRED_FILES = ("model_int8.onnx", "tokenizer.json")
OPTIONAL_FILES = ("gate_meta.json", "export_report.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_gate(src_dir: Path, *, include_fp32: bool = False) -> list[str]:
    for fname in REQUIRED_FILES:
        if not (src_dir / fname).is_file():
            raise FileNotFoundError(f"필수 게이트 파일이 없습니다: {src_dir / fname}")

    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale staged binaries
    for old in STAGING_DIR.iterdir():
        if old.is_file() and old.suffix in (".onnx", ".json"):
            old.unlink()

    files = list(REQUIRED_FILES)
    if include_fp32 and (src_dir / "model.onnx").is_file():
        files.append("model.onnx")
    for opt in OPTIONAL_FILES:
        if (src_dir / opt).is_file():
            files.append(opt)

    for fname in files:
        shutil.copy2(src_dir / fname, STAGING_DIR / fname)
    return files


def cleanup_staged() -> None:
    if not STAGING_DIR.is_dir():
        return
    for p in STAGING_DIR.iterdir():
        if p.is_file() and p.suffix in (".onnx", ".json"):
            p.unlink()


def build_tarball(src_dir: Path, files: list[str], out_path: Path, bundle_name: str) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for fname in files:
            tf.add(src_dir / fname, arcname=f"{bundle_name}/{fname}")
    digest = sha256_file(out_path)
    out_path.with_suffix(out_path.suffix + ".sha256").write_text(
        f"{digest}  {out_path.name}\n",
        encoding="utf-8",
    )
    return digest


def verify_wheel(wheel_path: Path, expected_files: list[str]) -> None:
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = set(zf.namelist())
    missing = [f for f in expected_files if f"koux/bundled/gate/{f}" not in names]
    if missing:
        raise RuntimeError(
            f"빌드된 wheel({wheel_path.name})에 내장 게이트 파일이 누락되었습니다: {missing}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build koux wheel with embedded ONNX INT8 gate model.")
    ap.add_argument(
        "--gate-dir",
        type=Path,
        default=ROOT / ".private-data" / "corpus_v2" / "encoder_v6_onnx",
        help="Source ONNX gate directory",
    )
    ap.add_argument("--bundle-name", default="koux-gate-encoder-v6-int8", help="Standalone archive base name")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist", help="Output dist directory")
    ap.add_argument("--include-fp32", action="store_true", help="Also include FP32 model.onnx")
    ap.add_argument("--keep-staged", action="store_true", help="Keep staged files in src/koux/bundled/gate/ after build")
    ap.add_argument("--skip-tarball", action="store_true", help="Skip standalone .tar.gz gate archive")
    args = ap.parse_args(argv)

    src_dir = args.gate_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[bundle] Staging gate files from {src_dir} -> {STAGING_DIR}")
    staged_files = stage_gate(src_dir, include_fp32=args.include_fp32)
    int8_sha = sha256_file(STAGING_DIR / "model_int8.onnx")

    try:
        # Remove previous wheel(s) to ensure we inspect the freshly built one
        for old_whl in args.out_dir.glob("koux-*.whl"):
            old_whl.unlink()

        cmd = ["uv", "build", "--wheel", "--out-dir", str(args.out_dir)]
        print(f"[bundle] Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(ROOT), check=True)

        wheels = sorted(args.out_dir.glob("koux-*.whl"))
        if not wheels:
            raise RuntimeError("uv build --wheel produced no wheel file.")
        wheel_path = wheels[-1]
        verify_wheel(wheel_path, staged_files)
        wheel_sha = sha256_file(wheel_path)
        wheel_path.with_suffix(".whl.sha256").write_text(
            f"{wheel_sha}  {wheel_path.name}\n",
            encoding="utf-8",
        )
        print(
            f"[bundle] ✓ Embedded wheel ready: {wheel_path} "
            f"({wheel_path.stat().st_size / (1024 * 1024):.2f} MB, sha256={wheel_sha[:12]}…)"
        )
        print(f"[bundle]   model_int8.onnx sha256={int8_sha}")

        if not args.skip_tarball:
            tar_path = args.out_dir / f"{args.bundle_name}.tar.gz"
            tar_sha = build_tarball(src_dir, staged_files, tar_path, args.bundle_name)
            print(
                f"[bundle] ✓ Standalone archive ready: {tar_path} "
                f"({tar_path.stat().st_size / (1024 * 1024):.2f} MB, sha256={tar_sha[:12]}…)"
            )
    finally:
        if not args.keep_staged:
            cleanup_staged()
            print("[bundle] Cleaned staged files from src/koux/bundled/gate/ (working tree clean).")
        else:
            print("[bundle] Kept staged files in src/koux/bundled/gate/ (--keep-staged).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
