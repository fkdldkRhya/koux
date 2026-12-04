"""문구를 참조하는 다른 위치(테스트·스냅샷·로케일) 찾기."""

import os
import subprocess
from pathlib import Path

from koux.hooks.extract import SKIP_DIRS
from koux.hooks.gitscan import SAFE_GIT

MAX_REFS = 20
_TEXT_SUFFIXES = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".json", ".snap", ".html", ".md", ".mdx", ".yaml", ".yml"}


def _same(a: Path, b: Path | None) -> bool:
    if b is None:
        return False
    try:
        return a.resolve() == Path(b).resolve()
    except OSError:
        return False


def find_references(root: Path, text: str, exclude: Path | None) -> list[str]:
    root = Path(root)
    out: list[str] = []
    try:
        r = subprocess.run(
            [*SAFE_GIT, "-C", str(root), "grep", "-n", "-I", "-F", "--no-textconv", "--untracked", "--", text],
            capture_output=True, text=True, timeout=10, env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"},
        )
        if r.returncode in (0, 1):
            for line in r.stdout.splitlines():
                path, num, _ = line.split(":", 2)
                if not _same(root / path, exclude) and not any(p in SKIP_DIRS for p in Path(path).parts):
                    out.append(f"{path}:{num}")
                if len(out) >= MAX_REFS:
                    break
            return out
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix not in _TEXT_SUFFIXES or _same(p, exclude):
                continue
            try:
                for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if text in line:
                        out.append(f"{p.relative_to(root).as_posix()}:{i}")
                        if len(out) >= MAX_REFS:
                            return out
            except (OSError, UnicodeDecodeError):
                continue
    return out
