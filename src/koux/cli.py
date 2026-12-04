"""koux CLI: serve · check · eval · hook · install."""

import asyncio
import json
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
from koux.projectcfg import ProjectConfig, load_project_config
from koux.recorder import Recorder
from koux.types import ComponentType, Tone
from koux.ui.console import make_console

app = typer.Typer(help="koux — 한국어 UX 라이팅 하네스", no_args_is_help=True, add_completion=False)


def build_engine(settings: Settings, project: ProjectConfig | None = None, *, quiet: bool = False) -> Engine:
    adapter = registry.create(settings.backend, settings)
    glossary = load_glossary(settings.glossary_path)
    if project and project.glossary:
        glossary = merge_glossary(glossary, project.glossary)
    level = "quiet" if quiet else settings.log_level
    recorder = Recorder(level, make_console(), settings.log_file)
    return Engine(adapter, glossary, settings, recorder)


def resolve_tone(flag: Tone | None, project: ProjectConfig | None, settings: Settings) -> Tone:
    return flag or (project.tone if project else None) or settings.default_tone


@app.command()
def check(
    text: str = typer.Argument(..., help="검수할 한국어 문구"),
    type_: ComponentType = typer.Option(ComponentType.GENERAL, "--type", "-t", help="컴포넌트 종류"),
    tone: Tone | None = typer.Option(None, "--tone", help="톤 (기본: .koux.yaml > KOUX_DEFAULT_TONE)"),
    context: str | None = typer.Option(None, "--context", "-c", help="화면·행동 설명"),
    as_json: bool = typer.Option(False, "--json", help="결과 JSON을 stdout으로"),
) -> None:
    """문구 하나를 터미널에서 바로 윤문한다."""
    settings = Settings()
    project = load_project_config(Path.cwd())
    engine = build_engine(settings, project, quiet=True)
    t = resolve_tone(tone, project, settings)
    result = asyncio.run(engine.polish(text, type_, t, context))
    if as_json:
        typer.echo(result.model_dump_json())
        return
    con = make_console()
    body = f"[dim]원문[/]   {escape(result.original)}\n"
    if result.changed:
        body += f"[dim]수정[/]   [bold green]{escape(result.polished)}[/]\n[dim]이유[/]   {escape(result.reason)}"
    else:
        body += "[dim]수정[/]   [dim]그대로 좋아요[/]" + (f"\n[yellow]{escape(result.reason)}[/]" if result.reason else "")
    con.print(Panel(body, title=f"koux · {type_.value} · {t.value}", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))


@app.command("eval")
def eval_cmd(
    path: Path = typer.Argument(..., exists=True, help="평가셋 JSONL"),
    show_all: bool = typer.Option(False, "--all", help="바뀌지 않은 항목도 표시"),
) -> None:
    """평가셋을 돌려 품질 지표를 합격선과 비교한다."""
    settings = Settings()
    engine = build_engine(settings, quiet=True)
    con = make_console()
    with con.status(f"{settings.model}로 평가 중…"):
        rep = asyncio.run(run_eval(engine, path, settings.default_tone))
    tbl = Table(box=box.SIMPLE_HEAD, show_lines=False)
    for col in ("id", "컴포넌트", "원문", "제안", "정답", ""):
        tbl.add_column(col)
    for r in rep.rows:
        if not (show_all or r.changed or r.fallback_reason or (r.expected is not None and r.polished != r.expected)):
            continue
        mark = "" if r.expected is None else ("[green]✓[/]" if r.polished == r.expected else "[red]✗[/]")
        if r.fallback_reason:
            mark += f" [yellow]{escape(r.fallback_reason[:30])}[/]"
        tbl.add_row(r.id, r.component_type, escape(r.text), escape(r.polished) if r.changed else "[dim]그대로[/]", escape(r.expected or ""), mark)
    con.print(tbl)

    def verdict(ok: bool) -> str:
        return "[green]✓[/]" if ok else "[red]✗[/]"

    summary = Table.grid(padding=(0, 2))
    summary.add_row("변수·태그 누락", f"{rep.placeholder_failures}건", verdict(rep.placeholder_failures <= THRESHOLDS["placeholder_failures"]))
    summary.add_row("JSON 실패율", f"{rep.parse_failure_rate:.1%}", verdict(rep.parse_failure_rate < THRESHOLDS["parse_failure_rate"]))
    summary.add_row("과교정", f"{rep.overcorrections}/{rep.keep_total} ({rep.overcorrection_rate:.1%})", verdict(rep.overcorrection_rate < THRESHOLDS["overcorrection_rate"]))
    summary.add_row("지연 p50 / p95", f"{rep.latency_p50:.2f}s / {rep.latency_p95:.2f}s", verdict(rep.latency_p95 <= THRESHOLDS["latency_p95"]))
    summary.add_row("정답 일치", f"{rep.exact_match}/{rep.expected_total}", "")
    con.print(Panel(summary, title=f"평가 결과 · {settings.model} · {len(rep.rows)}건", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))


@app.command()
def version() -> None:
    """버전 출력."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
