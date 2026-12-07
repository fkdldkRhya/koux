"""koux CLI: serve · check · audit · eval · hook · install · gate · doctor."""

import asyncio
import json
import time
from pathlib import Path

import typer
from rich import box
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from koux import __version__
from koux.adapters import registry
from koux.config import Settings
from koux.engine import Engine
from koux.evalrun import THRESHOLDS, run_eval
from koux.glossary import load_glossary, merge_glossary
from koux.profile import ProfileError, build_profile
from koux.projectcfg import CONFIG_NAME, FOLLOW_STRONG, FOLLOW_WEAK, ProjectConfig, write_auto_block, effective_tone, load_project_config, project_overrides
from koux.recorder import Recorder
from koux.types import ComponentType, Tone
from koux.ui.console import make_console

app = typer.Typer(help="koux — 한국어 UX 라이팅 하네스", no_args_is_help=True, add_completion=False)
gate_app = typer.Typer(help="Layer 4 경량 ONNX 인코더 게이트 모델 관리", no_args_is_help=True)
app.add_typer(gate_app, name="gate")


def build_engine(settings: Settings, project: ProjectConfig | None = None, *, quiet: bool = False) -> Engine:
    adapter = registry.create(settings.backend, settings)
    glossary = load_glossary(settings.glossary_path)
    over = project_overrides(project) if project else None
    if over:
        glossary = merge_glossary(glossary, over)
    level = "quiet" if quiet else settings.log_level
    recorder = Recorder(level, make_console(), settings.log_file)
    from koux.gate_store import onnx_runtime_status, resolve_gate_model

    gate = None
    gate_path, gate_source = resolve_gate_model(settings)
    if gate_path is not None:
        if gate_source == "bundled" and not onnx_runtime_status()["ready"]:
            gate = None
        else:
            from koux.gate import load_gate

            gate = load_gate(gate_path)
    return Engine(adapter, glossary, settings, recorder, gate=gate)


MODEL_HELP = "모델 태그 또는 HF repo (기본: KOUX_MODEL, MLX 기본: Kanana-1.5-8B-4bit)"
BACKEND_HELP = "추론 백엔드 (openai_compat | mlx, 기본: KOUX_BACKEND)"
MLX_ADAPTER_HELP = "MLX 로컬 LoRA 어댑터 디렉터리 (기본: KOUX_MLX_ADAPTER_PATH)"


def load_settings(
    model: str | None = None,
    backend: str | None = None,
    mlx_adapter: Path | None = None,
) -> Settings:
    from koux.adapters import DEFAULT_MLX_MODEL

    settings = Settings()
    updates: dict[str, object] = {}
    if backend:
        updates["backend"] = backend
    if mlx_adapter is not None:
        updates["mlx_adapter_path"] = mlx_adapter
    effective_backend = backend or settings.backend
    if model:
        updates["model"] = model
    elif backend == "mlx" and settings.model == Settings.model_fields["model"].default:
        updates["model"] = DEFAULT_MLX_MODEL
    elif effective_backend == "mlx" and settings.model == "gemma3:12b":
        updates["model"] = DEFAULT_MLX_MODEL
    return settings.model_copy(update=updates) if updates else settings


def resolve_tone(flag: Tone | None, project: ProjectConfig | None, settings: Settings) -> Tone:
    return flag or (effective_tone(project, settings.default_tone) if project else settings.default_tone)


@app.command()
def check(
    text: str = typer.Argument(..., help="검수할 한국어 문구"),
    type_: ComponentType = typer.Option(ComponentType.GENERAL, "--type", "-t", help="컴포넌트 종류"),
    tone: Tone | None = typer.Option(None, "--tone", help="톤 (기본: .koux.yaml > KOUX_DEFAULT_TONE)"),
    context: str | None = typer.Option(None, "--context", "-c", help="화면·행동 설명"),
    advise: bool = typer.Option(False, "--advise", help="모호한 도메인 용어가 있으면 비즈니스 맥락 기반 UX 대안까지 추천"),
    as_json: bool = typer.Option(False, "--json", help="결과 JSON을 stdout으로"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
) -> None:
    """문구 하나를 터미널에서 바로 윤문한다."""
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    project = load_project_config(Path.cwd())
    engine = build_engine(settings, project, quiet=True)
    t = resolve_tone(tone, project, settings)
    result = asyncio.run(engine.polish(text, type_, t, context, advise=advise))
    if as_json:
        typer.echo(result.model_dump_json())
        return
    con = make_console()
    body = f"[dim]원문[/]   {escape(result.original)}\n"
    if result.changed:
        body += f"[dim]수정[/]   [bold green]{escape(result.polished)}[/]\n[dim]이유[/]   {escape(result.reason)}"
    else:
        body += "[dim]수정[/]   [dim]그대로 좋아요[/]" + (f"\n[yellow]{escape(result.reason)}[/]" if result.reason else "")
    if result.advice:
        body += f"\n[dim]UX 추천[/] [cyan]{escape(result.advice)}[/]"
    con.print(Panel(body, title=f"koux · {type_.value} · {t.value}", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))


def _md_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip()


def _gh_escape_prop(value: str) -> str:
    return (
        value.replace("%", "%25")
        .replace("\r", "%0D")
        .replace("\n", "%0A")
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def _gh_escape_msg(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _rel_path(path: str | None, root: Path) -> str:
    if not path:
        return ""
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path


def _render_audit_markdown(res, root: Path, tone: Tone, *, gate_only: bool) -> str:
    if res.checked_count == 0:
        return "✅ **koux**: 검수할 한국어 문구가 없어요."
    mode = " · gate-only" if gate_only else ""
    if not res.issues and not res.advisories:
        return f"✅ **koux**: {res.checked_count}건 검수 완료 ({tone.value}{mode}) — 고칠 한국어 UX 문구가 없어요."
    lines: list[str] = [f"### koux 한국어 UX 검수 결과 ({res.issue_count}/{res.checked_count}건 · {tone.value}{mode})", ""]
    if res.issues:
        lines.extend(["| 위치 | 원문 | 수정안 | 이유 |", "| --- | --- | --- | --- |"])
        for iss in res.issues:
            loc = _rel_path(iss.file, root) + (f":{iss.line}" if iss.line else "")
            lines.append(
                f"| `{_md_cell(loc)}` | {_md_cell(iss.original)} | **{_md_cell(iss.suggested)}** | {_md_cell(iss.reason)} |"
            )
        lines.append("")
    else:
        lines.extend([f"✅ 문구 교정 이슈 없음 ({res.checked_count}건 검수).", ""])
    if res.advisories:
        lines.extend([f"#### 비즈니스 맥락 UX 추천 ({len(res.advisories)}건)", ""])
        lines.extend(["| 위치 | 용어/표현 | 추천 방향 |", "| --- | --- | --- |"])
        for adv in res.advisories:
            loc = _rel_path(adv.file, root) + (f":{adv.line}" if adv.line else "")
            lines.append(f"| `{_md_cell(loc)}` | `{_md_cell(adv.term)}` | {_md_cell(adv.suggestion)} |")
        lines.append("")
    if res.failed_ids:
        lines.append(f"> ⚠️ 미검수 {len(res.failed_ids)}건 (모델 응답 실패)")
    return "\n".join(lines).rstrip()


def _render_audit_github(res, root: Path) -> str:
    if res.checked_count == 0:
        return "::notice title=koux::검수할 한국어 문구가 없습니다."
    if not res.issues:
        return f"::notice title=koux::한국어 UX 검수 완료 ({res.checked_count}건 중 이슈 0건)"
    lines: list[str] = []
    for iss in res.issues:
        props: list[str] = []
        rel = _rel_path(iss.file, root)
        if rel:
            props.append(f"file={_gh_escape_prop(rel)}")
        if iss.line:
            props.append(f"line={iss.line}")
        props.append("title=koux UX lint")
        msg = f'원문: "{iss.original}" → {iss.suggested} ({iss.reason})'
        lines.append(f"::warning {','.join(props)}::{_gh_escape_msg(msg)}")
    return "\n".join(lines)


@app.command()
def audit(
    paths: list[Path] = typer.Argument(None, help="검수할 파일 또는 폴더 (생략하면 현재 폴더 또는 --diff)"),
    diff: bool = typer.Option(False, "--diff", help="git 변경분만 검수"),
    base: str | None = typer.Option(None, "--base", help="PR/커밋 diff 기준 ref (예: origin/main). 지정하면 자동으로 --diff 모드"),
    gate_only: bool = typer.Option(False, "--gate-only", help="LLM 없이 CPU만으로 Layer 3 규칙·금지어·Layer 4 ONNX 게이트 린트 실행 (CI/PR용)"),
    tone: Tone | None = typer.Option(None, "--tone", help="톤 (기본: .koux.yaml > KOUX_DEFAULT_TONE)"),
    advise: bool = typer.Option(False, "--advise", help="도메인 모호성이 감지된 문구에 비즈니스 맥락 기반 UX 대안까지 생성"),
    include_api_docs: bool = typer.Option(False, "--include-api-docs", help="OpenAPI/Swagger·@Api* 문서도 함께 검수"),
    limit: int = typer.Option(100, "--limit", help="최대 검수 문구 수"),
    fmt: str = typer.Option("table", "--format", "-f", help="출력 형식: table | json | markdown | github"),
    fail_on_issue: bool = typer.Option(False, "--fail-on-issue", help="이슈가 1건 이상 발견되면 종료 코드 1 반환 (CI 게이트용)"),
    as_json: bool = typer.Option(False, "--json", help="결과 JSON을 stdout으로 (--format json 단축)"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
) -> None:
    """파일·폴더 또는 git 변경분의 한국어 UX 문구를 일괄 검수하고 도메인 UX 추천을 출력한다."""
    from koux.hooks.extract import extract_strings, is_explicitly_included, is_target, is_test_file
    from koux.hooks.gitscan import scan_git_changes
    from koux.profile import _files
    from koux.types import AuditResult, CopyItem

    out_fmt = "json" if as_json else fmt.lower()
    if out_fmt not in ("table", "json", "markdown", "github"):
        raise typer.BadParameter("출력 형식은 table, json, markdown, github 중 하나여야 합니다.")

    anchor = (paths[0] if paths else Path.cwd()).resolve()
    project = load_project_config(anchor if anchor.is_dir() else anchor.parent)
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    t = resolve_tone(tone, project, settings)

    items: list[CopyItem] = []
    seen: set[tuple[str, str]] = set()

    def add_file(p: Path, changed_text: str | None = None) -> None:
        if len(items) >= limit or not p.is_file() or is_test_file(p, project.root):
            return
        opt_in = include_api_docs or is_explicitly_included(p, project)
        if not opt_in and not is_target(p, project):
            return
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        for fd in extract_strings(p, src, changed_text, include_api_docs=opt_in):
            if len(items) >= limit:
                break
            key = (str(p), fd.text)
            if key in seen:
                continue
            seen.add(key)
            items.append(CopyItem(
                id=str(len(items) + 1),
                text=fd.text,
                component_type=ComponentType(fd.component_type),
                context=fd.context,
                identifier=fd.identifier if fd.component_type == "api_doc" else None,
                file=str(p),
                line=fd.line or None,
            ))

    if diff or base is not None:
        try:
            edited = scan_git_changes(project.root, base=base)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        for ef in edited:
            add_file(ef.path, ef.changed_text)
    else:
        targets = paths or [Path.cwd()]
        for target in targets:
            resolved = target.resolve()
            if resolved.is_file():
                add_file(resolved)
            elif resolved.is_dir():
                for f in _files(resolved):
                    add_file(f)
                    if len(items) >= limit:
                        break

    con = make_console()
    if not items:
        empty_res = AuditResult(checked_count=0, issue_count=0, issues=[], request_id="", advisories=[])
        if out_fmt == "json":
            typer.echo(json.dumps({"checked_count": 0, "issue_count": 0, "issues": [], "advisories": []}, ensure_ascii=False))
        elif out_fmt == "markdown":
            typer.echo(_render_audit_markdown(empty_res, project.root, t, gate_only=gate_only))
        elif out_fmt == "github":
            typer.echo(_render_audit_github(empty_res, project.root))
        else:
            con.print("[dim]검수할 한국어 문구가 없어요.[/]")
        return

    if gate_only:
        from koux.gate import gate_lint_items, load_gate
        from koux.gate_store import onnx_runtime_status, resolve_gate_model

        glossary = load_glossary(settings.glossary_path)
        over = project_overrides(project) if project else None
        if over:
            glossary = merge_glossary(glossary, over)
        avoid_map = glossary.project.avoid if glossary.project else {}
        concepts_map = glossary.project.concepts if glossary.project else {}

        gate = None
        gate_path, gate_source = resolve_gate_model(settings)
        if gate_path is not None:
            if not (gate_source == "bundled" and not onnx_runtime_status()["ready"]):
                gate = load_gate(gate_path)

        if out_fmt == "table":
            with con.status(f"게이트(CPU)로 {len(items)}건 린트 중…"):
                res = gate_lint_items(
                    items,
                    t,
                    avoid=avoid_map,
                    concepts=concepts_map,
                    gate=gate,
                    threshold=settings.gate_threshold,
                )
        else:
            res = gate_lint_items(
                items,
                t,
                avoid=avoid_map,
                concepts=concepts_map,
                gate=gate,
                threshold=settings.gate_threshold,
            )
    else:
        engine = build_engine(settings, project, quiet=True)
        if out_fmt == "table":
            with con.status(f"{settings.model}로 {len(items)}건 검수 중…"):
                res = asyncio.run(engine.audit(items, t, advise=advise))
        else:
            res = asyncio.run(engine.audit(items, t, advise=advise))

    if out_fmt == "json":
        typer.echo(res.model_dump_json())
    elif out_fmt == "markdown":
        typer.echo(_render_audit_markdown(res, project.root, t, gate_only=gate_only))
    elif out_fmt == "github":
        typer.echo(_render_audit_github(res, project.root))
    else:
        if res.issues:
            mode_tag = " · gate-only" if gate_only else ""
            tbl = Table(box=box.SIMPLE_HEAD, title=f"문구 교정 · {res.issue_count}/{res.checked_count}건 ({t.value}{mode_tag})", title_justify="left")
            for col in ("위치", "원문", "수정안", "이유"):
                tbl.add_column(col)
            for iss in res.issues:
                loc = _rel_path(iss.file, project.root) + (f":{iss.line}" if iss.line else "")
                tbl.add_row(escape(loc), escape(iss.original), f"[green]{escape(iss.suggested)}[/]", escape(iss.reason))
            con.print(tbl)
        else:
            con.print(f"[green]{res.checked_count}건 검수 완료 — 고칠 문구가 없어요.[/]")

        if res.advisories:
            atbl = Table(box=box.SIMPLE_HEAD, title=f"비즈니스 맥락 UX 추천 · {len(res.advisories)}건", title_justify="left")
            for col in ("위치", "용어/표현", "추천 방향"):
                atbl.add_column(col)
            for adv in res.advisories:
                loc = _rel_path(adv.file, project.root) + (f":{adv.line}" if adv.line else "")
                atbl.add_row(escape(loc), f"[yellow]{escape(adv.term)}[/]", f"[cyan]{escape(adv.suggestion)}[/]")
            con.print(atbl)
        if res.failed_ids:
            con.print(f"[yellow]미검수 {len(res.failed_ids)}건 (모델 응답 실패)[/]")

    if fail_on_issue and res.issue_count > 0:
        raise typer.Exit(1)


@app.command("eval")
def eval_cmd(
    path: Path = typer.Argument(..., exists=True, help="평가셋 JSONL"),
    show_all: bool = typer.Option(False, "--all", help="바뀌지 않은 항목도 표시"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    batch: int = typer.Option(1, "--batch", "-b", help="한 번에 보낼 문구 수 (훅은 여러 개를 묶어 보냄)"),
    repeat: int = typer.Option(1, "--repeat", "-r", help="같은 조건으로 반복해 판정이 흔들리는 문구를 찾음"),
    auto: bool = typer.Option(False, "--auto", help="컴포넌트를 알려 주지 않고 모델이 추론하게 함 (훅과 같은 조건)"),
    temperature: float | None = typer.Option(None, "--temperature", help="샘플링 온도 (기본: 설정값)"),
    seed: int | None = typer.Option(None, "--seed", help="재현용 시드"),
    shuffle: int | None = typer.Option(None, "--shuffle", help="톤별로 섞어서 배치를 구성 (값은 섞기 시드)"),
    out: Path | None = typer.Option(None, "--out", help="요약을 JSON으로 저장"),
) -> None:
    """평가셋을 돌려 품질 지표를 합격선과 비교한다."""
    update = {"batch_size": max(batch, 1)}
    if temperature is not None:
        update["temperature"] = temperature
    if seed is not None:
        update["seed"] = seed
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter).model_copy(update=update)
    engine = build_engine(settings, quiet=True)
    con = make_console()
    with con.status(f"{settings.model}로 평가 중… (배치 {batch}, {repeat}회)"):
        rep = asyncio.run(run_eval(engine, path, settings.default_tone, batch=batch, repeat=repeat, auto_component=auto, shuffle=shuffle))
    tbl = Table(box=box.SIMPLE_HEAD, show_lines=False)
    for col in ("id", "컴포넌트", "원문", "제안", "정답", ""):
        tbl.add_column(col)
    for r in rep.rows:
        if r.run:
            continue
        wrong = (r.label == "keep" and r.changed) or (r.label == "change" and not r.changed)
        if not (show_all or r.changed or r.fallback_reason or wrong or (r.expected is not None and r.polished != r.expected)):
            continue
        if r.label == "change" and r.expected is None:
            mark = "[green]✓[/]" if r.changed else "[red]✗ 놓침[/]"
        else:
            mark = "" if r.expected is None else ("[green]✓[/]" if r.polished == r.expected else "[red]✗[/]")
        if r.id in rep.flips:
            mark += " [yellow]흔들림[/]"
        if r.fallback_reason:
            mark += f" [yellow]{escape(r.fallback_reason[:30])}[/]"
        tbl.add_row(r.id, r.component_type, escape(r.text), escape(r.polished) if r.changed else "[dim]그대로[/]", escape(r.expected or ""), mark)
    con.print(tbl)

    def verdict(ok: bool) -> str:
        return "[green]✓[/]" if ok else "[red]✗[/]"

    T = THRESHOLDS
    summary = Table.grid(padding=(0, 2))
    summary.add_row("변수·태그 누락", f"{rep.placeholder_failures}건", verdict(rep.placeholder_failures <= T["placeholder_failures"]))
    summary.add_row("JSON 실패율", f"{rep.parse_failure_rate:.1%}", verdict(rep.parse_failure_rate < T["parse_failure_rate"]))
    summary.add_row("미검수", f"{rep.unreviewed}건", verdict(rep.unreviewed <= T["unreviewed"]))
    summary.add_row("과교정", f"{rep.overcorrections}/{rep.keep_total} ({rep.overcorrection_rate:.1%})", verdict(rep.overcorrection_rate <= T["overcorrection_rate"]))
    if rep.change_total:
        summary.add_row("고칠 문구 고침", f"{rep.recalled}/{rep.change_total} ({rep.recall:.1%})", verdict(rep.recall >= T["recall"]))
    summary.add_row("호출 p50 / p95", f"{rep.call_p50:.1f}s / {rep.call_p95:.1f}s", verdict(rep.call_p95 <= T["call_p95"]))
    summary.add_row("문구당", f"{rep.seconds_per_item:.2f}s", verdict(rep.seconds_per_item <= T["seconds_per_item"]))
    if rep.expected_total:
        summary.add_row("정답 일치", f"{rep.exact_match}/{rep.expected_total}", "")
    if repeat > 1:
        summary.add_row("흔들린 문구", f"{len(rep.flips)}건 {' '.join(rep.flips[:10])}", "")
    title = f"평가 결과 · {settings.model} · {len(rep.rows)}건 · 배치 {batch}"
    con.print(Panel(summary, title=title, title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_summary(rep, settings.model, batch, repeat, auto) | {"shuffle": shuffle, "temperature": settings.temperature}, ensure_ascii=False, indent=1), encoding="utf-8")


def _summary(rep, model: str, batch: int, repeat: int, auto: bool) -> dict:
    keys = ("placeholder_failures", "parse_failure_rate", "unreviewed", "overcorrections", "keep_total", "overcorrection_rate",
            "recalled", "change_total", "recall", "call_p50", "call_p95", "seconds_per_item", "exact_match", "expected_total", "flips")
    d = {"model": model, "batch": batch, "repeat": repeat, "auto": auto, **{k: getattr(rep, k) for k in keys}}
    d["calls"] = len(rep.call_seconds)
    d["wrong"] = sorted({r.id for r in rep.rows if (r.label == "keep" and r.changed) or (r.label == "change" and not r.changed)})
    d["rows"] = [{"id": r.id, "run": r.run, "label": r.label, "text": r.text, "polished": r.polished, "changed": r.changed,
                  "verify_rule": r.verify_rule, "fallback": r.fallback_reason} for r in rep.rows]
    return d


def _lan_ip() -> str:
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


@app.command()
def serve(
    transport: str = typer.Option("http", "--transport", help="http (팀 공유) | stdio (개인 로컬)"),
    host: str | None = typer.Option(None, "--host", help="기본: KOUX_HOST (127.0.0.1). 팀 공유는 0.0.0.0"),
    port: int | None = typer.Option(None, "--port", help="기본: KOUX_PORT (8000)"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
) -> None:
    """MCP 서버를 띄운다."""
    from koux.server.app import build_server
    from koux.ui.banner import BannerInfo, render_banner

    if transport not in ("http", "stdio"):
        raise typer.BadParameter("http 또는 stdio")
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    host = host or settings.host
    port = port or settings.port
    engine = build_engine(settings)
    ok, msg = asyncio.run(engine.adapter.health())
    shown = _lan_ip() if host in ("0.0.0.0", "::") else host
    if settings.backend == "mlx":
        adp_suffix = f" + {settings.mlx_adapter_path.name}" if settings.mlx_adapter_path else ""
        adapter_label = f"mlx (local{adp_suffix})"
    else:
        adapter_label = f"{settings.backend} → {settings.base_url}"
    info = BannerInfo(
        transport="streamable-http" if transport == "http" else "stdio",
        url=f"http://{shown}:{port}/mcp" if transport == "http" else None,
        adapter=adapter_label, model=settings.model, connected=ok, connect_msg=msg,
        tone=settings.default_tone, key_count=len(settings.api_keys), rate_limit=settings.rate_limit_per_min,
        log_level=settings.log_level, log_file=settings.log_file, version=__version__,
    )
    render_banner(info, engine.recorder.console, compact=transport == "stdio")
    mcp = build_server(settings, engine)
    if transport == "http":
        mcp.run(transport="http", host=host, port=port, show_banner=False, log_level="warning")
    else:
        mcp.run(transport="stdio", show_banner=False)


@app.command()
def hook(
    agent: str = typer.Argument(..., help="claude | codex | cursor | gemini"),
    event: str = typer.Argument(..., help="post-edit | stop | after-edit | post-tool"),
) -> None:
    """에이전트 훅 엔트리포인트. stdin JSON → stdout. 어떤 오류에도 작업을 막지 않는다."""
    import sys
    import time

    from koux.hooks import core
    from koux.hooks.agents import AGENTS
    from koux.hooks.log import hook_log

    t0 = time.perf_counter()
    out, code = "", 0
    settings = None
    try:
        settings = Settings()
        adapter = AGENTS.get(agent)
        if adapter is None:
            raise ValueError(f"unknown agent {agent}")
        payload = json.loads(sys.stdin.read() or "{}")
        out, code = adapter.pass_output()
        if event == "stop":
            out, code = adapter.stop_output(core.handle_stop(adapter.parse_stop(payload), settings))
        elif event == "post-tool" and hasattr(adapter, "deliver"):
            out, code = adapter.deliver(payload, settings)
        elif event in ("post-edit", "after-edit"):
            ev = adapter.parse_edit(payload)
            if ev is not None:
                msg = core.handle_edit(ev, settings, deliver=event == "post-edit")
                if msg and event == "post-edit":
                    out, code = adapter.feedback_output(msg)
                elif event == "after-edit":
                    out, code = adapter.pass_output()
    except Exception as e:
        out, code = "", 0
        if settings is not None:
            hook_log(settings, f"hook {agent} {event} error: {type(e).__name__}: {e}")
    if settings is not None:
        hook_log(settings, f"hook {agent} {event} {time.perf_counter() - t0:.2f}s")
    if out:
        sys.stdout.write(out)
    raise typer.Exit(code)


@app.command()
def install(
    agents: list[str] = typer.Argument(None, help="claude codex cursor gemini antigravity (생략하면 감지된 전부)"),
    user: bool = typer.Option(False, "--user", help="프로젝트 대신 사용자 전역 설정에 설치"),
    server: str | None = typer.Option(None, "--server", help="팀 서버 URL (예: http://192.168.0.12:8000). 생략하면 로컬 stdio"),
    project: Path = typer.Option(Path("."), "--project", help="설치할 프로젝트 경로"),
    no_profile: bool = typer.Option(False, "--no-profile", help="설치 후 저장소 관례 분석(koux init)을 건너뜀"),
) -> None:
    """설치된 코딩 에이전트에 koux MCP·훅·규칙을 등록한다 (기존 설정은 병합, .koux.bak 백업)."""
    from koux.install import ALL_AGENTS, VERIFIED, detect_agents, install_agent

    con = make_console()
    detected = {a.name: a for a in detect_agents()}
    targets = agents or [n for n in ALL_AGENTS if detected[n].found]
    unknown = [a for a in targets if a not in ALL_AGENTS]
    if unknown:
        raise typer.BadParameter(f"알 수 없는 에이전트: {', '.join(unknown)}")
    if not targets:
        con.print("[yellow]감지된 에이전트가 없어요. 예: koux install claude[/]")
        raise typer.Exit(1)
    tbl = Table(box=box.ROUNDED, border_style="#8B5CF6", title="koux install", title_justify="left")
    for col in ("에이전트", "감지", "변경한 파일", "다음 할 일"):
        tbl.add_column(col)
    for name in targets:
        try:
            changed = install_agent(name, project.resolve(), "user" if user else "project", server)
            todo = []
            if name == "codex":
                todo.append("codex에서 /hooks 로 koux 훅 신뢰 승인")
            if name not in VERIFIED:
                todo.append("[yellow]미검증 (문서 기준)[/]")
            if server:
                todo.append("KOUX_CLIENT_KEY 환경변수 설정")
            tbl.add_row(name, detected[name].how, "\n".join(changed), "\n".join(todo) or "[green]완료[/]")
        except Exception as e:
            tbl.add_row(name, detected[name].how, f"[red]실패: {escape(str(e))}[/]", "")
    con.print(tbl)
    if not server:
        con.print("[dim]훅은 이 컴퓨터의 Ollama로 직접 검수합니다. 팀 서버를 쓰려면 KOUX_SERVER_URL·KOUX_CLIENT_KEY를 설정하세요.[/]")
    if not no_profile and not user:
        con.print("[dim]저장소 문구 관례를 분석해요 (약 2분, --no-profile로 생략)…[/]")
        try:
            root, prof = _make_profile(project, None)
            write_auto_block(root / CONFIG_NAME, prof)
            _print_profile(con, prof, root)
        except Exception as e:  # 모델이 없어도 설치는 성공: 나중에 koux init
            con.print(f"[yellow]관례 분석을 건너뛰었어요 ({escape(str(e))}). 나중에 koux init을 실행하세요.[/]")


def _stage(f: float) -> str:
    return "[green]강하게[/]" if f >= FOLLOW_STRONG else "[yellow]약하게[/]" if f >= FOLLOW_WEAK else "[dim]무시[/]"


def _print_profile(con, prof: dict, root: Path) -> None:
    if prof.get("insufficient"):
        con.print(f"[yellow]문구가 {prof['strings']}개뿐이라 관례를 정하지 않아요. 기본 가이드로 검수합니다.[/]")
        return
    tbl = Table(box=box.ROUNDED, border_style="#8B5CF6", title=f"koux profile · {escape(str(root))}", title_justify="left",
                caption=f"문구 {prof['strings']}개 · 품질 {prof['quality']:.2f} (표본 중 고칠 것 없는 비율, 모델 오탐 보정)")
    for col in ("축", "주된 값", "일관성", "따라갈 정도", "단계"):
        tbl.add_column(col)
    t = prof.get("tone")
    if t:
        tbl.add_row("말투", t["value"], f"{t['consistency']:.2f}", f"{t['follow']:.2f}", _stage(t["follow"]))
    label = {"question": "확인 질문", "request": "요청·안내", "sentence": "긴 문구"}
    value = {"soft": "~할까요?", "formal": "~하시겠습니까?", "세요": "~하세요", "주세요": "~해 주세요", "십시오": "~해 주십시오",
             "sentence": "문장", "noun": "명사형"}
    for name, e in (prof.get("endings") or {}).items():
        f = e["share"] * prof["quality"]
        tbl.add_row(label.get(name, name), value.get(e["value"], e["value"]), f"{e['share']:.2f} ({e['n']}개)", f"{f:.2f}",
                    _stage(f) if e["n"] >= 5 else "[dim]표본 부족[/]")
    for word, f in (prof.get("words") or {}).items():
        tbl.add_row("단어", escape(word), "", f"{f:.2f}", _stage(f))
    con.print(tbl)
    if product := prof.get("product"):
        con.print(f"제품·도메인 요약: [cyan]{escape(product)}[/]")
    terms = prof.get("term_candidates") or []
    if terms:
        con.print("보호할 용어 후보: " + ", ".join(f"{escape(c['term'])}({c['files']}파일·{c['count']}회)" for c in terms))
        con.print("[dim]확정하려면 .koux.yaml 위쪽 terms에 옮기고, 빼려면 ignore_terms에 적으세요.[/]")
    concepts = prof.get("concepts") or {}
    if concepts:
        con.print("추출된 도메인 개념: " + "; ".join(f"{escape(k)}={escape(v)}" for k, v in list(concepts.items())[:8]))
        con.print("[dim]도메인 용어의 실제 뜻과 권장 표현을 .koux.yaml 위쪽 concepts에 정리하면 UX 추천이 정확해집니다.[/]")
    awk = prof.get("awkward") or {}
    if awk:
        awk_label = {
            "colloquial_adverb": "구어 괄호 부사",
            "missing_predicate": "서술어 누락",
            "ambiguous_adnominal": "모호한 관형어",
            "everyday_for_term": "일상어 치환",
            "ai_punctuation": "AI체 기호(—·「」)",
            "dev_predicate": "개발자투·직역 서술어",
        }
        detail = ", ".join(f"{awk_label.get(k, k)} {v}건" for k, v in sorted(awk.items(), key=lambda kv: -kv[1]))
        con.print(f"어색한 조어 패턴 {sum(awk.values())}건: {detail}")
        con.print("[dim]검수 시 이 표현들은 힌트를 붙여 정착된 UI·기술 용어로 다듬습니다.[/]")


def _make_profile(path: Path, model: str | None) -> tuple[Path, dict]:
    settings = load_settings(model)
    project = load_project_config(path)
    engine = build_engine(settings, None, quiet=True)  # 이전 auto 값에 끌려가지 않게 기본 상태로 판정
    return project.root, asyncio.run(build_profile(project.root, project, engine, settings))


@app.command()
def init(
    path: Path = typer.Argument(Path("."), help="저장소 경로"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
) -> None:
    """저장소의 기존 문구를 분석해 .koux.yaml의 auto: 블록을 만든다 (위쪽 설정은 그대로)."""
    con = make_console()
    try:
        root, prof = _make_profile(path, model)
    except ProfileError as e:
        con.print(f"[red]{escape(str(e))}[/]")
        raise typer.Exit(1)
    write_auto_block(root / CONFIG_NAME, prof)
    _print_profile(con, prof, root)
    con.print(f"[green]{escape(str(root / CONFIG_NAME))}에 저장했어요.[/]")


@app.command("profile")
def profile_cmd(
    path: Path = typer.Argument(Path("."), help="저장소 경로"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
) -> None:
    """저장소의 말투·단어 관례와 점수를 보여 준다 (파일은 바꾸지 않음)."""
    con = make_console()
    try:
        root, prof = _make_profile(path, model)
    except ProfileError as e:
        con.print(f"[red]{escape(str(e))}[/]")
        raise typer.Exit(1)
    _print_profile(con, prof, root)


@gate_app.command("status")
def gate_status(
    as_json: bool = typer.Option(False, "--json", help="상태 정보를 JSON으로 출력"),
) -> None:
    """활성 게이트 모델, ONNX 런타임 상태, 패키지 내장/설치 번들 목록을 보여 준다."""
    from koux.gate_store import (
        bundled_gate_dir,
        inspect_gate_bundle,
        list_installed_gates,
        onnx_runtime_status,
        resolve_gate_model,
    )

    settings = load_settings()
    rt = onnx_runtime_status()
    active_path, source = resolve_gate_model(settings)
    active_info = inspect_gate_bundle(active_path) if active_path is not None else None
    bdir = bundled_gate_dir()
    bundled_info = inspect_gate_bundle(bdir) if bdir.exists() else None
    installed = list_installed_gates(settings.home)

    payload = {
        "runtime": rt,
        "enabled": settings.gate_enabled,
        "threshold": settings.gate_threshold,
        "active": {
            "source": source,
            "path": str(active_path) if active_path is not None else None,
            "info": active_info,
        },
        "bundled": {
            "available": bool(bundled_info and bundled_info["valid"]),
            "path": str(bdir),
            "info": bundled_info,
        },
        "installed": installed,
    }
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    con = make_console()
    grid = Table.grid(padding=(0, 2))
    rt_text = (
        f"[green]준비됨[/] (onnxruntime {rt['packages']['onnxruntime']}, tokenizers {rt['packages']['tokenizers']})"
        if rt["ready"]
        else "[yellow]미설치[/] (`pip install 'koux[gate]'`)"
    )
    grid.add_row("ONNX 런타임", rt_text)
    if active_path is not None and active_info is not None:
        src_labels = {
            "config": "KOUX_GATE_MODEL",
            "installed": "~/.koux/models/active",
            "bundled": "패키지 내장 (bundled)",
        }
        src_lbl = src_labels.get(source, source)
        status_tag = "[green]유효[/]" if active_info["valid"] else f"[red]오류: {escape(str(active_info['error']))}[/]"
        grid.add_row("활성 게이트", f"{escape(str(active_path))} ({src_lbl}) · {active_info['format']} · {active_info['size_mb']:.1f} MB · {status_tag}")
    elif source == "disabled":
        grid.add_row("활성 게이트", "[yellow]비활성화됨 (KOUX_GATE_ENABLED=false)[/]")
    else:
        grid.add_row("활성 게이트", "[dim]미설정 (LLM 직접 호출)[/]")
    grid.add_row("임계값", f"{settings.gate_threshold:.2f} (KOUX_GATE_THRESHOLD)")
    con.print(Panel(grid, title="koux gate status", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))

    if installed:
        tbl = Table(box=box.SIMPLE_HEAD, title=f"설치된 게이트 번들 · {settings.home / 'models'}", title_justify="left")
        for col in ("이름", "상태", "형식", "모델 파일", "크기"):
            tbl.add_column(col)
        for item in installed:
            state = "[green]활성[/]" if item["active"] else ("[dim]대기[/]" if item["valid"] else "[red]손상[/]")
            tbl.add_row(escape(item["name"]), state, item["format"], escape(item.get("onnx_file") or "-"), f"{item['size_mb']:.1f} MB")
        con.print(tbl)


@gate_app.command("install")
def gate_install(
    source: str = typer.Argument(..., help="로컬 ONNX 디렉터리, .tar.gz/.zip 아카이브, HTTPS URL, 또는 hf://owner/repo"),
    name: str | None = typer.Option(None, "--name", "-n", help="설치 이름 (생략 시 소스 이름 사용)"),
    sha256: str | None = typer.Option(None, "--sha256", help="선택적 SHA-256 해시 검증"),
    token: str | None = typer.Option(None, "--token", help="프라이빗 Hugging Face/HTTPS 인증 토큰 (생략 시 HF_TOKEN 또는 로컬 로그인 토큰 사용)"),
    revision: str = typer.Option("main", "--revision", help="hf:// 저장소 브랜치·태그·커밋 (기본: main)"),
    no_activate: bool = typer.Option(False, "--no-activate", help="설치만 하고 활성 모델은 바꾸지 않음"),
    include_fp32: bool = typer.Option(False, "--include-fp32", help="INT8 외에 FP32 model.onnx도 함께 복사"),
) -> None:
    """ONNX 게이트 모델 번들을 `~/.koux/models/`에 설치한다."""
    from koux.gate_store import inspect_gate_bundle, install_gate_bundle

    settings = load_settings()
    con = make_console()
    try:
        with con.status("게이트 모델 설치 중…"):
            bundle_name, target_dir = install_gate_bundle(
                source,
                settings.home,
                name=name,
                sha256=sha256,
                activate=not no_activate,
                include_fp32=include_fp32,
                token=token,
                revision=revision,
            )
    except Exception as exc:
        con.print(f"[red]설치 실패: {escape(str(exc))}[/]")
        raise typer.Exit(1)

    info = inspect_gate_bundle(target_dir)
    act_msg = "활성 게이트로 설정했어요." if not no_activate else "설치 완료 (--no-activate)."
    con.print(f"[green]✓[/] {escape(bundle_name)} ({info['onnx_file']}, {info['size_mb']:.1f} MB) → {escape(str(target_dir))} · {act_msg}")


@gate_app.command("use")
def gate_use(
    name: str = typer.Argument(..., help="활성화할 설치된 게이트 모델 이름"),
) -> None:
    """이미 설치된 게이트 모델 중 하나를 활성 모델로 전환한다."""
    from koux.gate_store import set_active_gate

    settings = load_settings()
    con = make_console()
    try:
        target = set_active_gate(settings.home, name)
    except Exception as exc:
        con.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    con.print(f"[green]✓[/] 활성 게이트 전환: {escape(name)} ({escape(str(target))})")


@gate_app.command("remove")
def gate_remove(
    name: str | None = typer.Argument(None, help="삭제할 모델 이름 (생략 시 현재 활성 모델)"),
    remove_all: bool = typer.Option(False, "--all", help="설치된 모든 게이트 모델 삭제"),
) -> None:
    """설치된 게이트 모델을 삭제하고 비활성화한다."""
    from koux.gate_store import remove_gate_bundle

    settings = load_settings()
    con = make_console()
    try:
        removed = remove_gate_bundle(settings.home, name, remove_all=remove_all)
    except Exception as exc:
        con.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    if not removed:
        con.print("[yellow]삭제할 게이트 모델이 없어요.[/]")
        return
    con.print(f"[green]✓[/] 삭제 완료: {', '.join(escape(r) for r in removed)}")


@gate_app.command("score")
def gate_score(
    text: str = typer.Argument(..., help="점수를 확인할 한국어 UI 문구"),
    type_: ComponentType = typer.Option(ComponentType.GENERAL, "--type", "-t", help="컴포넌트 종류"),
    tone: Tone = typer.Option(Tone.FRIENDLY, "--tone", help="목표 톤 (우회 규칙 판정용)"),
    model_path: Path | None = typer.Option(None, "--model-path", help="직접 지정할 게이트 모델 경로"),
    threshold: float | None = typer.Option(None, "--threshold", help="판정 임계값 (기본: KOUX_GATE_THRESHOLD)"),
    as_json: bool = typer.Option(False, "--json", help="결과를 JSON으로 출력"),
) -> None:
    """문구 하나에 대해 Layer 3·우회 규칙·Layer 4 게이트 점수와 라우팅 판정을 즉시 확인한다."""
    from koux.gate import detect_gate_bypass, load_gate
    from koux.gate_store import resolve_gate_model
    from koux.naturalness import detect_awkward

    settings = load_settings()
    thr = settings.gate_threshold if threshold is None else threshold
    resolved_path = model_path
    if resolved_path is None:
        resolved_path, _ = resolve_gate_model(settings)
    if resolved_path is None:
        con = make_console()
        con.print("[red]활성 게이트 모델이 없습니다. `koux gate install <경로>` 또는 `--model-path`로 지정하세요.[/]")
        raise typer.Exit(1)

    l3_hits = [h.kind for h in detect_awkward(text, type_)]
    bypass = detect_gate_bypass(text, type_, tone)

    t0 = time.perf_counter()
    gate = load_gate(resolved_path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    score = gate.score_batch([(text, type_.value)])[0]
    infer_ms = (time.perf_counter() - t1) * 1000.0

    if l3_hits:
        decision = "PASS_LLM"
        route_reason = f"layer3:{','.join(l3_hits)}"
    elif bypass:
        decision = "PASS_LLM"
        route_reason = f"bypass:{bypass}"
    elif score >= thr:
        decision = "PASS_LLM"
        route_reason = f"gate>={thr:.2f}"
    else:
        decision = "SKIP_CLEAN"
        route_reason = f"gate<{thr:.2f}"

    result = {
        "text": text,
        "component_type": type_.value,
        "tone": tone.value,
        "score": round(score, 6),
        "threshold": thr,
        "layer3_hits": l3_hits,
        "bypass": bypass,
        "decision": decision,
        "route_reason": route_reason,
        "load_ms": round(load_ms, 2),
        "infer_ms": round(infer_ms, 2),
        "model_path": str(resolved_path),
    }
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        return

    con = make_console()
    verdict = "[bold yellow]LLM 검수 진행[/]" if decision == "PASS_LLM" else "[bold green]스킵 (자연스러움)[/]"
    body = (
        f"[dim]문구[/]     {escape(text)}\n"
        f"[dim]점수[/]     {score:.4f} (임계값 {thr:.2f})\n"
        f"[dim]Layer 3[/]  {escape(', '.join(l3_hits)) if l3_hits else '[dim]없음[/]'}\n"
        f"[dim]우회 규칙[/] {escape(bypass) if bypass else '[dim]없음[/]'}\n"
        f"[dim]판정[/]     {verdict} ({escape(route_reason)})\n"
        f"[dim]지연[/]     추론 {infer_ms:.1f}ms · 로드 {load_ms:.0f}ms"
    )
    con.print(Panel(body, title=f"koux gate score · {type_.value} · {tone.value}", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))


@app.command()
def doctor(
    project: Path = typer.Option(Path("."), "--project", help="점검할 프로젝트 경로"),
    as_json: bool = typer.Option(False, "--json", help="진단 결과를 JSON으로 출력"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
) -> None:
    """로컬·팀 환경(ONNX 게이트, 추론 백엔드, 팀 서버, .koux.yaml, 코딩 에이전트)을 한 번에 점검한다."""
    import sys

    import httpx

    from koux.gate_store import inspect_gate_bundle, onnx_runtime_status, resolve_gate_model
    from koux.install import detect_agents

    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    checks: list[dict[str, object]] = []

    # 1. Runtime
    py_ver = sys.version.split()[0]
    checks.append({
        "name": "runtime",
        "label": "런타임",
        "status": "ok",
        "summary": f"koux {__version__} · Python {py_ver}",
        "hint": "",
    })

    # 2. ONNX runtime
    rt = onnx_runtime_status()
    if rt["ready"]:
        rt_summary = f"준비됨 (onnxruntime {rt['packages']['onnxruntime']}, tokenizers {rt['packages']['tokenizers']})"
        checks.append({"name": "onnx_runtime", "label": "ONNX 런타임", "status": "ok", "summary": rt_summary, "hint": ""})
    else:
        missing = [k for k, v in rt["packages"].items() if not v]
        checks.append({
            "name": "onnx_runtime",
            "label": "ONNX 런타임",
            "status": "warn",
            "summary": f"미설치 ({', '.join(missing)})",
            "hint": "pip install 'koux[gate]' 또는 번들 wheel 설치",
        })

    # 3. Layer 4 Gate Model
    gate_path, gate_source = resolve_gate_model(settings)
    gate_ready = False
    if gate_source == "disabled":
        checks.append({
            "name": "gate_model",
            "label": "Layer 4 게이트",
            "status": "warn",
            "summary": "비활성화됨 (KOUX_GATE_ENABLED=false)",
            "hint": "게이트를 켜려면 KOUX_GATE_ENABLED=true",
        })
    elif gate_path is None:
        checks.append({
            "name": "gate_model",
            "label": "Layer 4 게이트",
            "status": "warn",
            "summary": "미설정 (Layer 3 규칙만 사용 또는 LLM 직접 호출)",
            "hint": "koux gate install hf://<owner>/<repo> 또는 내장 wheel 사용",
        })
    else:
        info = inspect_gate_bundle(gate_path)
        if not info["valid"]:
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 게이트",
                "status": "error",
                "summary": f"손상됨 ({gate_source}: {info['error']})",
                "hint": "koux gate install 로 모델 번들을 다시 설치하세요",
            })
        elif gate_source == "bundled" and not rt["ready"]:
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 게이트",
                "status": "warn",
                "summary": f"내장 모델 있음 ({info['size_mb']:.1f} MB) · ONNX 런타임 미설치",
                "hint": "pip install 'koux[gate]'로 런타임을 설치하세요",
            })
        else:
            gate_ready = True
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 게이트",
                "status": "ok",
                "summary": f"{gate_source} · {info['format']} ({info['size_mb']:.1f} MB, thr={settings.gate_threshold:.2f})",
                "hint": "",
            })

    # 4. Inference backend health
    llm_ready = False
    try:
        adapter = registry.create(settings.backend, settings)
        ok, msg = asyncio.run(adapter.health())
        llm_ready = ok
        target = settings.model if settings.backend == "mlx" else f"{settings.model} @ {settings.base_url}"
        checks.append({
            "name": "backend",
            "label": f"추론 백엔드 ({settings.backend})",
            "status": "ok" if ok else "warn",
            "summary": f"{target} — {msg}",
            "hint": "" if ok else "Ollama/vLLM을 실행하거나 CI에서는 `koux audit --gate-only`를 사용하세요",
        })
    except Exception as exc:
        checks.append({
            "name": "backend",
            "label": f"추론 백엔드 ({settings.backend})",
            "status": "error",
            "summary": f"초기화 실패: {exc}",
            "hint": "KOUX_BACKEND 및 백엔드 설정을 확인하세요",
        })

    # 5. Optional team server
    if settings.server_url:
        url = settings.server_url.rstrip("/") + "/health"
        try:
            resp = httpx.get(url, timeout=3.0)
            ok_srv = resp.status_code == 200
            key_note = "키 설정됨" if settings.client_key else "KOUX_CLIENT_KEY 미설정"
            checks.append({
                "name": "team_server",
                "label": "팀 서버",
                "status": "ok" if ok_srv else "warn",
                "summary": f"{settings.server_url} (HTTP {resp.status_code}, {key_note})",
                "hint": "" if ok_srv else "팀 서버 상태 및 네트워크를 확인하세요",
            })
        except Exception as exc:
            checks.append({
                "name": "team_server",
                "label": "팀 서버",
                "status": "warn",
                "summary": f"{settings.server_url} 연결 실패 ({type(exc).__name__})",
                "hint": "KOUX_SERVER_URL 서버가 실행 중인지 확인하세요",
            })

    # 6. Project config (.koux.yaml)
    proj_path = project.resolve()
    cfg_dir = proj_path if proj_path.is_dir() else proj_path.parent
    proj_cfg = load_project_config(cfg_dir)
    cfg_file = proj_cfg.root / CONFIG_NAME
    if cfg_file.is_file():
        tone_eff = effective_tone(proj_cfg, settings.default_tone)
        checks.append({
            "name": "project_config",
            "label": "프로젝트 설정",
            "status": "ok",
            "summary": f"{cfg_file.name} (tone={tone_eff.value}, terms={len(proj_cfg.terms)}, avoid={len(proj_cfg.avoid)}, concepts={len(proj_cfg.concepts)})",
            "hint": "",
        })
    else:
        checks.append({
            "name": "project_config",
            "label": "프로젝트 설정",
            "status": "warn",
            "summary": f"{CONFIG_NAME} 없음 (기본 톤 {settings.default_tone.value} 사용)",
            "hint": "`koux init`으로 저장소 관례를 자동 생성할 수 있어요",
        })

    # 7. Detected coding agents
    detected = detect_agents()
    found_agents = [a.name for a in detected if a.found]
    checks.append({
        "name": "agents",
        "label": "코딩 에이전트",
        "status": "ok" if found_agents else "warn",
        "summary": ", ".join(found_agents) if found_agents else "감지된 에이전트 없음",
        "hint": "" if found_agents else "Claude Code / Codex / Cursor / Gemini CLI 설치 후 `koux install`",
    })

    has_error = any(c["status"] == "error" for c in checks)
    payload = {
        "healthy": not has_error,
        "ready_for_gate_only": True,
        "gate_model_active": gate_ready,
        "ready_for_llm": llm_ready,
        "checks": checks,
    }
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        if has_error:
            raise typer.Exit(1)
        return

    con = make_console()
    tbl = Table(box=box.ROUNDED, border_style="#8B5CF6", title="koux doctor", title_justify="left")
    for col in ("상태", "항목", "진단 내용", "권장 조치"):
        tbl.add_column(col)
    badge = {"ok": "[green]✓ OK[/]", "warn": "[yellow]! WARN[/]", "error": "[red]✗ ERR[/]"}
    for c in checks:
        st = str(c["status"])
        tbl.add_row(badge[st], escape(str(c["label"])), escape(str(c["summary"])), escape(str(c["hint"])))
    con.print(tbl)
    if has_error:
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """버전 출력."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
