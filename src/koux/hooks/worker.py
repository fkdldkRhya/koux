"""백그라운드 검수 작업: python -m koux.hooks.worker <job.json>"""

import asyncio
import json
import re
import sys
import time
from pathlib import Path

import httpx

from koux.config import Settings
from koux.hooks.extract import count_open
from koux.hooks.log import hook_log
from koux.hooks.refs import find_references
from koux.hooks.state import PendingIssue, SessionState, text_hash
from koux.projectcfg import load_project_config
from koux.types import AuditResult, CopyItem, Tone


MAX_SUGGESTED = 300
MAX_REASON = 200
_CTRL = re.compile(r"[\x00-\x1f\x7f]+")


def clean(s: str, limit: int) -> str:
    """모델 출력은 신뢰하지 않는다: 제어문자·줄바꿈 제거 + 길이 제한."""
    s = _CTRL.sub(" ", s or "").strip()
    return s if len(s) <= limit else s[: limit - 1] + "…"


def job_path(home: Path, job_id: str) -> Path:
    return Path(home) / "jobs" / f"{job_id}.json"


def write_job(home: Path, job: dict) -> Path:
    p = job_path(home, job["job_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    return p


def load_job(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


async def _audit(job: dict, settings: Settings, engine, timeout: float | None = None) -> AuditResult:
    items = [CopyItem(**i) for i in job["items"]]
    tone = Tone(job["tone"])
    if engine is None and settings.server_url:
        headers = {"Authorization": f"Bearer {settings.client_key}"} if settings.client_key else {}
        body = {"items": job["items"], "tone": tone.value, "glossary_overrides": job.get("overrides") or None}
        async with httpx.AsyncClient(timeout=timeout or settings.hook_timeout) as c:
            r = await c.post(settings.server_url.rstrip("/") + "/v1/audit", json=body, headers=headers)
        r.raise_for_status()
        return AuditResult.model_validate(r.json())
    if engine is None:
        from koux.cli import build_engine

        engine = build_engine(settings, load_project_config(Path(job["cwd"])), quiet=True)
    return await asyncio.wait_for(
        engine.audit(items, tone, overrides=job.get("overrides") or None, client=f"hook:{job['agent']}"),
        timeout=timeout or settings.hook_timeout,
    )


def process(path: Path, settings: Settings, engine=None, timeout: float | None = None) -> bool:
    """작업 하나를 처리하고 상태에 반영. 성공 여부 반환."""
    job = load_job(path)
    t0 = time.perf_counter()
    try:
        result = asyncio.run(_audit(job, settings, engine, timeout))
        error = None
    except Exception as e:  # 서버 다운·타임아웃 등: 통과(fail-open) 처리용으로 기록만
        result, error = None, f"{type(e).__name__}: {e}"
    root = load_project_config(Path(job["cwd"])).root
    with SessionState.locked(settings.home, job["agent"], job["session_id"], job["cwd"]) as st:
        j = st.jobs.get(job["job_id"])
        if result is None:
            if j:
                j.status, j.error = "failed", error
        else:
            by_id = {i["id"]: i for i in job["items"]}
            issued = set()
            for iss in result.issues:
                src = by_id.get(iss.id)
                if not src or iss.original != src["text"]:  # 보낸 문구와 다른 응답은 버린다
                    continue
                issued.add(iss.id)
                original = src["text"]
                suggested = clean(iss.suggested, MAX_SUGGESTED)
                f = Path(src["file"])
                count = count_open(f, original)
                key = PendingIssue.make_key(str(f), original)
                st.pending[key] = PendingIssue(
                    key=key, file=str(f), line=src.get("line") or 0, original=original, suggested=suggested,
                    reason=clean(iss.reason, MAX_REASON), refs=find_references(root, original, exclude=f), baseline_count=max(1, count),
                )
                st.suggested.add(text_hash(suggested))
            failed = set(result.failed_ids)
            for i in job["items"]:
                if i["id"] not in issued and i["id"] not in failed:
                    st.passed.add(text_hash(i["text"]))
            if j:
                j.status = "failed" if failed else "done"
                j.error = f"{len(failed)}건 검수 실패" if failed else None
    hook_log(settings, f"job {job['job_id']} {'ok' if result else 'fail'} {time.perf_counter() - t0:.1f}s {error or ''}")
    return result is not None and not result.failed_ids


def main() -> None:
    settings = Settings()
    try:
        process(Path(sys.argv[1]), settings)
    except Exception as e:
        hook_log(settings, f"worker crash: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
