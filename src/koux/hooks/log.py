"""훅 진단 로그: ~/.koux/logs/hook.log (훅은 stdout/stderr를 에이전트와 공유하므로 파일로만)."""

import time
from pathlib import Path


def hook_log(settings, msg: str) -> None:
    try:
        p = Path(settings.home) / "logs" / "hook.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass
