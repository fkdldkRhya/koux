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


def usage_log(settings, root, **row) -> None:
    """사용 기록(짚은 문구, 에이전트가 고친 결과, 뜻이 유지됐는지): ~/.koux/usage/<저장소>.jsonl. 원문이 들어 있어 로컬에만 둔다."""
    import hashlib
    import json

    try:
        key = hashlib.sha1(str(Path(root).resolve()).encode()).hexdigest()[:16]
        p = Path(settings.home) / "usage" / f"{key}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}, ensure_ascii=False) + "\n")
    except OSError:
        pass
