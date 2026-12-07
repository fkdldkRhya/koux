"""훅을 거치지 않은 편집(셸·스크립트로 쓴 파일) 보강: git 기준 변경 파일을 훑는다."""

import os
import re
import subprocess
from pathlib import Path

from koux.hooks.agents.base import EditedFile

# 저장소 git 설정이 프로그램을 실행하지 못하게 막는다 (fsmonitor·외부 diff·textconv·pager)
SAFE_GIT = ["git", "-c", "core.fsmonitor=false", "-c", "diff.external=", "-c", "core.pager=cat", "-c", "core.hooksPath=/dev/null"]
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
MAX_FILES = 200


def _git(cwd: Path, *args: str) -> str | None:
    try:
        r = subprocess.run([*SAFE_GIT, "-C", str(cwd), *args], capture_output=True, text=True, timeout=10,
                           env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_EXTERNAL_DIFF": "", "GIT_PAGER": "cat"})
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def scan_git_changes(cwd: Path, base: str | None = None) -> list[EditedFile]:
    """수정된 추적 파일은 추가된 줄 덩어리(hunk)별로, 새 파일은 전체(changed_text=None)로.

    `base`가 주어지면(예: CI PR의 `origin/main`) `base...HEAD` 커밋 차이를 스캔한다.
    """
    top = _git(cwd, "rev-parse", "--show-toplevel")
    if not top:
        return []
    root = Path(top.strip())
    out: list[EditedFile] = []

    if base:
        ref = base.strip()
        if not ref or ref.startswith("-"):
            raise ValueError(f"유효하지 않은 git 기준 ref입니다: {base!r}")
        diff = _git(root, "diff", f"{ref}...HEAD", "-U0", "--no-color", "--no-ext-diff", "--no-textconv") or ""
    else:
        diff = _git(root, "diff", "HEAD", "-U0", "--no-color", "--no-ext-diff", "--no-textconv") or ""

    current: Path | None = None
    added: list[str] = []

    def flush() -> None:
        if current is not None and added:
            out.append(EditedFile(current, "\n".join(added)))
        added.clear()

    for line in diff.splitlines():
        if line.startswith("+++ "):
            flush()
            name = line[4:]
            current = root / name[2:] if name.startswith("b/") else None
        elif line.startswith("@@"):
            flush()
        elif line.startswith("+") and current is not None:
            added.append(line[1:])
    flush()

    if not base:
        untracked = _git(root, "ls-files", "--others", "--exclude-standard") or ""
        for name in untracked.splitlines():
            out.append(EditedFile(root / name, None))
    return out[:MAX_FILES]
