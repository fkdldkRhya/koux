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
from koux.hooks.log import hook_log, usage_log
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


MIN_CHUNK = 5.0  # 남은 기한이 이보다 짧으면 새 배치를 시작하지 않는다


async def _audit(items: list[dict], job: dict, settings: Settings, engine, timeout: float) -> AuditResult:
    tone = Tone(job["tone"])
    if engine is None and settings.server_url:
        headers = {"Authorization": f"Bearer {settings.client_key}"} if settings.client_key else {}
        body = {"items": items, "tone": tone.value, "glossary_overrides": job.get("overrides") or None}
        async with httpx.AsyncClient(timeout=timeout) as c:
            r = await c.post(settings.server_url.rstrip("/") + "/v1/audit", json=body, headers=headers)
        r.raise_for_status()
        return AuditResult.model_validate(r.json())
    # 로컬 엔진은 검증 패스를 미루고(verify=False) 모든 문구를 먼저 검수한다. 검증은 _verify_phase가 남는 시간에 한다.
    return await asyncio.wait_for(
        engine.audit([CopyItem(**i) for i in items], tone, overrides=job.get("overrides") or None, client=f"hook:{job['agent']}", verify=False),
        timeout=timeout,
    )


def _detect(items: list[dict], job: dict, settings: Settings) -> AuditResult:
    """에이전트 리라이터 모드: 모델 없이 규칙·팀 기준·게이트로 고칠 곳만 짚는다. 고치는 일은 에이전트가 한다."""
    from koux.gate import gate_lint_items, load_gate
    from koux.gate_store import onnx_runtime_status, resolve_gate_model
    from koux.glossary import load_glossary, merge_glossary
    from koux.teamgate import TeamGate, gate_path

    glossary = merge_glossary(load_glossary(settings.glossary_path), job.get("overrides") or {})
    gate = None
    if settings.gate_enabled:
        path, source = resolve_gate_model(settings)
        if path is not None and not (source == "bundled" and not onnx_runtime_status()["ready"]):
            gate = load_gate(path)
    project = glossary.project
    return gate_lint_items(
        [CopyItem(**i) for i in items], Tone(job["tone"]),
        avoid=project.avoid if project else {}, concepts=project.concepts if project else {},
        gate=gate, threshold=settings.gate_threshold, project=project,
        team_gate=TeamGate.load(gate_path(settings.home, Path(job["cwd"]))), team_threshold=settings.team_gate_threshold,
    )


def _cut_off(lock: tuple, job: dict) -> bool:
    with SessionState.locked(*lock) as st:
        j = st.jobs.get(job["job_id"])
        return j is None or j.verify_cutoff


async def _verify_phase(job: dict, settings: Settings, engine, deadline: float, lock: tuple, edits: list[tuple[dict, str]]) -> None:
    """검수가 끝난 뒤 남는 시간에 수정안을 검증하고, 취향 수정은 제안 목록에서 빼서 통과로 바꾼다.
    시간이 모자라거나 실패하면 수정안을 그대로 둔다: 검증은 덜어 내는 단계라 건너뛰어도 놓치는 문구는 없다."""
    tone, bs = Tone(job["tone"]), max(1, settings.batch_size)
    for k in range(0, len(edits), bs):
        chunk = edits[k : k + bs]
        left = deadline - time.monotonic()
        if left < MIN_CHUNK or _cut_off(lock, job):
            return
        try:
            reverted = set(await asyncio.wait_for(
                engine.verify_edits([(CopyItem(**i), sug, why) for i, sug, why in chunk], tone,
                                    overrides=job.get("overrides") or None, client=f"hook:{job['agent']}"),
                timeout=left,
            ))
        except Exception:
            return
        with SessionState.locked(*lock) as st:
            j = st.jobs.get(job["job_id"])
            if j is None or j.verify_cutoff:  # 게이트가 이미 이 수정안을 보여 줬다
                return
            for i, sug, _ in chunk:
                key = PendingIssue.make_key(i["file"], i["text"])
                if i["id"] in reverted and key in st.pending:
                    del st.pending[key]
                    if all(p.suggested != sug for p in st.pending.values()):
                        st.suggested.discard(text_hash(sug))
                    st.passed.add(text_hash(i["text"]))


def _resolved(st: SessionState, item: dict) -> bool:
    """이미 결과가 반영된 문구: 재시도 때 다시 보내지 않는다."""
    h = text_hash(item["text"])
    return h in st.passed or h in st.suggested or PendingIssue.make_key(item["file"], item["text"]) in st.pending


def _apply(st: SessionState, root: Path, items: list[dict], result: AuditResult, settings: Settings | None = None) -> set[str]:
    """배치 결과를 상태에 반영하고 검수하지 못한 id를 돌려준다."""
    from koux.gate import NO_EXACT_FIX, SOFT_REVIEW

    by_id = {i["id"]: i for i in items}
    issued = set()
    for iss in result.issues:
        src = by_id.get(iss.id)
        if not src or iss.original != src["text"]:  # 보낸 문구와 다른 응답은 버린다
            continue
        issued.add(iss.id)
        original = src["text"]
        exact = iss.suggested not in NO_EXACT_FIX
        suggested = clean(iss.suggested, MAX_SUGGESTED) if exact else ""
        f = Path(src["file"])
        key = PendingIssue.make_key(str(f), original)
        st.pending[key] = PendingIssue(
            key=key, file=str(f), line=src.get("line") or 0, original=original, suggested=suggested,
            reason=clean(iss.reason, MAX_REASON), refs=find_references(root, original, exclude=f),
            baseline_count=max(1, count_open(f, original)),
            advice=clean(iss.advice, MAX_SUGGESTED) if iss.advice else None, exact=exact, soft=iss.suggested == SOFT_REVIEW,
        )
        if exact:
            st.suggested.add(text_hash(suggested))
        if settings is not None:
            usage_log(settings, root, event="flagged", file=str(f), text=original, reason=clean(iss.reason, MAX_REASON), suggested=suggested or None)
    failed = set(result.failed_ids) & set(by_id)
    for i in items:
        if i["id"] not in issued and i["id"] not in failed:
            st.passed.add(text_hash(i["text"]))
    return failed


async def _run(job: dict, settings: Settings, engine, deadline: float) -> tuple[int, str | None]:
    """남은 문구를 batch_size씩 검수하고 배치마다 상태에 반영. (검수 못 한 수, 마지막 오류)를 돌려준다."""
    lock = (settings.home, job["agent"], job["session_id"], job["cwd"])
    root = load_project_config(Path(job["cwd"])).root
    with SessionState.locked(*lock) as st:
        todo = [i for i in job["items"] if not _resolved(st, i)]
    if engine is None and not settings.server_url and todo and settings.hook_rewriter != "agent":
        from koux.cli import build_engine

        engine = build_engine(settings, load_project_config(Path(job["cwd"])), quiet=True)
    if settings.hook_rewriter == "agent" and engine is None:  # 모델을 부르지 않는다: 밀리초 단위
        result = _detect(todo, job, settings) if todo else None
        if result is not None:
            with SessionState.locked(*lock) as st:
                _apply(st, root, todo, result, settings)
        return 0, None
    bs = max(1, settings.batch_size)
    unchecked, error, edits = 0, None, []
    for k in range(0, len(todo), bs):
        chunk = todo[k : k + bs]
        left = deadline - time.monotonic()
        if left < MIN_CHUNK:
            unchecked += len(todo) - k
            error = error or "기한 초과"
            break
        try:
            result = await _audit(chunk, job, settings, engine, left)
        except Exception as e:  # 서버 다운·타임아웃: 이 배치만 미검수로 두고 다음 배치로
            unchecked += len(chunk)
            error = f"{type(e).__name__}: {e}"
            continue
        with SessionState.locked(*lock) as st:
            failed = _apply(st, root, chunk, result)
            by_id = {i["id"]: i for i in chunk}
            for iss in result.issues:
                src = by_id.get(iss.id)
                p = src and st.pending.get(PendingIssue.make_key(src["file"], src["text"]))
                if p and p.original == iss.original:
                    edits.append((src, p.suggested, p.reason))
        unchecked += len(failed)
    if engine is not None and settings.verify and edits:
        await _verify_phase(job, settings, engine, deadline, lock, edits)
    return unchecked, error


def process(path: Path, settings: Settings, engine=None, timeout: float | None = None) -> bool:
    """작업 하나를 처리하고 상태에 반영. 모든 문구를 검수했는지 반환."""
    job = load_job(path)
    t0 = time.perf_counter()
    deadline = time.monotonic() + (timeout or settings.hook_timeout)
    try:
        unchecked, error = asyncio.run(_run(job, settings, engine, deadline))
    except Exception as e:
        unchecked, error = len(job["items"]), f"{type(e).__name__}: {e}"
    with SessionState.locked(settings.home, job["agent"], job["session_id"], job["cwd"]) as st:
        j = st.jobs.get(job["job_id"])
        if j:
            j.status = "failed" if unchecked else "done"
            j.error = f"{unchecked}건 검수 실패" + (f" ({error})" if error else "") if unchecked else None
    hook_log(settings, f"job {job['job_id']} unchecked={unchecked} {time.perf_counter() - t0:.1f}s {error or ''}")
    return not unchecked


def main() -> None:
    settings = Settings()
    try:
        process(Path(sys.argv[1]), settings)
    except Exception as e:
        hook_log(settings, f"worker crash: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
