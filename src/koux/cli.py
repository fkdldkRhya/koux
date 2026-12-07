"""koux CLI: serve · check · audit · eval · hook · install · gate · doctor."""

import asyncio
import json
import time
from pathlib import Path

import typer
from rich import box
from rich.console import Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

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

app = typer.Typer(help="koux — Korean UX Writing Harness", no_args_is_help=True, add_completion=False)
gate_app = typer.Typer(help="Manage the Layer 4 ONNX encoder gate model", no_args_is_help=True)
app.add_typer(gate_app, name="gate")


def _kv_grid(min_label_width: int = 10) -> Table:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", min_width=min_label_width, no_wrap=True)
    grid.add_column()
    return grid


def _kv_row(grid: Table, label: str, value) -> None:
    marker = Text("▸", style="#8B5CF6") if label else Text(" ")
    grid.add_row(Text.assemble(marker, " ", label) if label else "", value)


def _panel_title(dot_color: str, name: str, meta: str = "") -> Text:
    t = Text.assemble(("● ", dot_color), (name, "bold"))
    if meta:
        t.append(f"  ·  {meta}", style="dim")
    return t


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
    team_gate = None
    if project is not None:
        from koux.teamgate import TeamGate, gate_path

        team_gate = TeamGate.load(gate_path(settings.home, project.root))
    return Engine(adapter, glossary, settings, recorder, gate=gate, team_gate=team_gate)


MODEL_HELP = "Model tag or HF repo (default: KOUX_MODEL; MLX default: Kanana-1.5-8B-4bit)"
BACKEND_HELP = "Inference backend (openai_compat | mlx, default: KOUX_BACKEND)"
MLX_ADAPTER_HELP = "Local MLX LoRA adapter directory (default: KOUX_MLX_ADAPTER_PATH)"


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


def _format_duration(ms: float) -> str:
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms / 1000:.2f}s"


def _format_gate_detail(stats) -> Text | None:
    if not stats or stats.gate_checked <= 0:
        return None
    if stats.gate_route == "skipped":
        if stats.gate_score is not None and stats.gate_threshold is not None:
            detail = f"score {stats.gate_score:.2f} < {stats.gate_threshold:.2f}"
        else:
            detail = "below threshold"
        return Text.assemble(("skipped LLM ", "#10B981"), (f"({detail})", "dim"))
    route_labels = {
        "layer3": "Layer 3 rule",
        "avoid": "glossary avoid rule",
        "contract": "tone/component rule",
    }
    if stats.gate_route == "encoder" and stats.gate_score is not None and stats.gate_threshold is not None:
        detail = f"score {stats.gate_score:.2f} >= {stats.gate_threshold:.2f}"
    else:
        detail = route_labels.get(
            stats.gate_route or "",
            f"{stats.gate_checked - stats.gate_skipped}/{stats.gate_checked} routed",
        )
    return Text.assemble(("routed to LLM ", "#38BDF8"), (f"({detail})", "dim"))


def _format_latency_detail(stats) -> Text:
    total = f"{stats.elapsed_ms / 1000:.2f}s"
    parts = [f"{st.stage} {_format_duration(st.ms)}" for st in stats.steps]
    if stats.llm_calls == 0:
        parts.append("0 LLM calls")
    if parts:
        return Text.assemble((total, "#A78BFA"), (f"  ({' · '.join(parts)})", "dim"))
    return Text(total, style="#A78BFA")


def _format_tokens_detail(stats) -> Text | None:
    if stats.total_tokens is None and stats.prompt_tokens is None and stats.completion_tokens is None:
        return None
    chunks: list[tuple[str, str]] = []
    if stats.prompt_tokens is not None:
        if stats.cached_tokens:
            chunks.append((f"{stats.prompt_tokens:,} in ({stats.cached_tokens:,} cached)", ""))
        else:
            chunks.append((f"{stats.prompt_tokens:,} in", ""))
    if stats.completion_tokens is not None:
        chunks.append((f"{stats.completion_tokens:,} out", ""))
    if stats.total_tokens is not None:
        chunks.append((f"{stats.total_tokens:,} total", "dim"))
    if stats.tokens_per_sec is not None:
        chunks.append((f"{stats.tokens_per_sec:.1f} tok/s", "#38BDF8"))
    t = Text()
    for idx, (label, style) in enumerate(chunks):
        if idx > 0:
            t.append(" · ", style="dim")
        t.append(label, style=style)
    return t


def _format_audit_stats_line(stats) -> Text:
    t = Text("  ")
    if stats.adapter:
        t.append(stats.adapter, style="#38BDF8")
        t.append("  ·  ", style="dim")
    t.append(f"{stats.elapsed_ms / 1000:.2f}s", style="#A78BFA")
    if stats.llm_calls > 0:
        call_word = "call" if stats.llm_calls == 1 else "calls"
        t.append(f"  ·  {stats.llm_calls} {call_word}", style="dim")
    elif stats.adapter == "gate_only" or stats.gate_checked > 0 or stats.cache_hits > 0:
        t.append("  ·  0 LLM calls", style="dim")
    if stats.total_tokens is not None:
        detail_parts: list[str] = []
        if stats.prompt_tokens is not None and stats.completion_tokens is not None:
            in_part = (
                f"{stats.prompt_tokens:,} in ({stats.cached_tokens:,} cached)"
                if stats.cached_tokens
                else f"{stats.prompt_tokens:,} in"
            )
            detail_parts.append(f"{in_part} / {stats.completion_tokens:,} out")
        if stats.tokens_per_sec is not None:
            detail_parts.append(f"{stats.tokens_per_sec:.1f} tok/s")
        suffix = f" ({' · '.join(detail_parts)})" if detail_parts else ""
        t.append(f"  ·  {stats.total_tokens:,} tok{suffix}", style="dim")
    if stats.cache_hits > 0:
        t.append(f"  ·  cache hits {stats.cache_hits}", style="#10B981")
    if stats.gate_checked > 0:
        t.append(f"  ·  gate skipped {stats.gate_skipped}/{stats.gate_checked}", style="dim")
    return t


def _resolve_remote_server(
    settings: Settings,
    *,
    server: str | None,
    local: bool,
    model: str | None,
    backend: str | None,
    mlx_adapter: Path | None,
) -> str | None:
    from koux.config import normalize_server_url

    if local:
        return None
    if server:
        cleaned = normalize_server_url(server)
        return cleaned or None
    if model or backend or mlx_adapter is not None:
        return None
    return settings.server_url


def _remote_headers(settings: Settings) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if settings.client_key:
        headers["Authorization"] = f"Bearer {settings.client_key}"
    return headers


def _remote_polish(
    base_url: str,
    settings: Settings,
    *,
    text: str,
    component_type: ComponentType,
    tone: Tone,
    context: str | None,
    overrides: dict | None,
    advise: bool,
    include_reason: bool | None = None,
):
    import httpx

    from koux.types import AuditResult, PolishResult

    headers = _remote_headers(settings)
    payload: dict[str, object] = {
        "text": text,
        "component_type": component_type.value,
        "tone": tone.value,
        "advise": advise,
    }
    if context:
        payload["context"] = context
    if overrides:
        payload["glossary_overrides"] = overrides
    if include_reason is not None:
        payload["include_reason"] = include_reason
    timeout = max(settings.request_timeout, 120.0)
    with httpx.Client(headers=headers, timeout=timeout) as client:
        r = client.post(f"{base_url}/v1/polish", json=payload)
        if r.status_code == 404:
            # Older team server without /v1/polish: fall back transparently to /v1/audit
            audit_payload: dict[str, object] = {
                "items": [
                    {
                        "id": "1",
                        "text": text,
                        "component_type": component_type.value,
                        **({"context": context} if context else {}),
                    }
                ],
                "tone": tone.value,
                **({"glossary_overrides": overrides} if overrides else {}),
                **({"include_reason": include_reason} if include_reason is not None else {}),
            }
            r = client.post(f"{base_url}/v1/audit", json=audit_payload)
            r.raise_for_status()
            ar = AuditResult.model_validate(r.json())
            iss = ar.issues[0] if ar.issues else None
            adv = ar.advisories[0].suggestion if ar.advisories else None
            adapter_name = (ar.stats.adapter if ar.stats and ar.stats.adapter else "team_server")
            return PolishResult(
                original=text,
                polished=iss.suggested if iss else text,
                changed=iss is not None,
                reason=iss.reason if iss else "",
                tone=tone,
                adapter=adapter_name,
                request_id=ar.request_id,
                advice=adv,
                stats=ar.stats,
            )
        r.raise_for_status()
        return PolishResult.model_validate(r.json())


def _remote_audit(
    base_url: str,
    settings: Settings,
    *,
    items: list,
    tone: Tone,
    overrides: dict | None,
    advise: bool,
    include_reason: bool | None = None,
):
    import httpx

    from koux.types import AuditResult

    headers = _remote_headers(settings)
    payload: dict[str, object] = {
        "items": [i.model_dump(exclude_none=True) for i in items],
        "tone": tone.value,
        "advise": advise,
    }
    if overrides:
        payload["glossary_overrides"] = overrides
    if include_reason is not None:
        payload["include_reason"] = include_reason
    timeout = max(settings.request_timeout * 2, 180.0)
    with httpx.Client(headers=headers, timeout=timeout) as client:
        r = client.post(f"{base_url}/v1/audit", json=payload)
        r.raise_for_status()
        return AuditResult.model_validate(r.json())


@app.command()
def check(
    text: str = typer.Argument(..., help="Korean UI copy to polish"),
    type_: ComponentType = typer.Option(ComponentType.GENERAL, "--type", "-t", help="UI component type"),
    tone: Tone | None = typer.Option(None, "--tone", help="Target tone (default: .koux.yaml > KOUX_DEFAULT_TONE)"),
    context: str | None = typer.Option(None, "--context", "-c", help="Screen or action context"),
    advise: bool = typer.Option(False, "--advise", help="Include domain-aware UX alternatives for ambiguous terms"),
    reason: bool | None = typer.Option(
        None, "--reason/--no-reason", help="Include concise edit reason (default: KOUX_INCLUDE_REASON; --no-reason is faster)"
    ),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON to stdout"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    server: str | None = typer.Option(None, "--server", help="Remote team server URL (defaults to KOUX_SERVER_URL when set)"),
    local: bool = typer.Option(False, "--local", help="Force local inference even when KOUX_SERVER_URL is configured"),
) -> None:
    """Polish a single Korean UI string from the terminal."""
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    project = load_project_config(Path.cwd())
    t = resolve_tone(tone, project, settings)
    remote = _resolve_remote_server(
        settings, server=server, local=local, model=model, backend=backend, mlx_adapter=mlx_adapter
    )
    if remote:
        try:
            over = project_overrides(project) if project else None
            result = _remote_polish(
                remote,
                settings,
                text=text,
                component_type=type_,
                tone=t,
                context=context,
                overrides=over,
                advise=advise,
                include_reason=reason,
            )
        except Exception as e:
            raise typer.BadParameter(f"Team server request failed ({remote}): {e}") from e
    else:
        engine = build_engine(settings, project, quiet=True)
        result = asyncio.run(engine.polish(text, type_, t, context, advise=advise, include_reason=reason))
    if as_json:
        typer.echo(result.model_dump_json())
        return
    con = make_console()
    grid = _kv_grid(9)
    _kv_row(grid, "Input", escape(result.original))
    if result.changed:
        _kv_row(grid, "Output", Text(result.polished, style="bold #10B981"))
        if result.reason:
            _kv_row(grid, "Reason", escape(result.reason))
    else:
        _kv_row(grid, "Output", Text("unchanged", style="dim"))
        if result.reason:
            _kv_row(grid, "Note", Text(result.reason, style="#FBBF24"))
    if result.advice:
        _kv_row(grid, "Advice", Text(result.advice, style="#38BDF8"))
    if result.stats is not None:
        grid.add_row("", "")
        model_label = f"remote · {result.adapter}  ({remote})" if remote else result.adapter
        _kv_row(grid, "Model", Text(model_label, style="#38BDF8"))
        if result.stats.cache_hits > 0 and result.stats.llm_calls == 0:
            _kv_row(grid, "Cache", Text("hit (0 LLM calls)", style="#10B981"))
        gate_txt = _format_gate_detail(result.stats)
        if gate_txt is not None:
            _kv_row(grid, "Gate", gate_txt)
        _kv_row(grid, "Latency", _format_latency_detail(result.stats))
        tok_txt = _format_tokens_detail(result.stats)
        if tok_txt is not None:
            _kv_row(grid, "Tokens", tok_txt)
    dot = "#10B981" if result.changed else "#8B5CF6"
    con.print(
        Panel(
            grid,
            title=_panel_title(dot, "koux check", f"{type_.value}  ·  {t.value}"),
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(1, 2),
            expand=False,
        )
    )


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
    paths: list[Path] = typer.Argument(None, help="Files or directories to audit (defaults to current dir or --diff)"),
    diff: bool = typer.Option(False, "--diff", help="Audit git diff changes only"),
    base: str | None = typer.Option(None, "--base", help="Base git ref for PR/commit diff (e.g. origin/main); implies --diff"),
    gate_only: bool = typer.Option(False, "--gate-only", help="CPU-only lint via Layer 3 rules, glossary, and Layer 4 ONNX gate (no LLM)"),
    tone: Tone | None = typer.Option(None, "--tone", help="Target tone (default: .koux.yaml > KOUX_DEFAULT_TONE)"),
    advise: bool = typer.Option(False, "--advise", help="Generate domain-aware UX alternatives for ambiguous terms"),
    reason: bool | None = typer.Option(
        None, "--reason/--no-reason", help="Include concise edit reason (default: KOUX_INCLUDE_REASON; --no-reason is faster)"
    ),
    include_api_docs: bool = typer.Option(False, "--include-api-docs", help="Include OpenAPI/Swagger and @Api* annotations"),
    limit: int = typer.Option(100, "--limit", help="Maximum number of strings to audit"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table | json | markdown | github"),
    fail_on_issue: bool = typer.Option(False, "--fail-on-issue", help="Exit with code 1 when one or more issues are found (CI gate)"),
    as_json: bool = typer.Option(False, "--json", help="Output JSON to stdout (shorthand for --format json)"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    server: str | None = typer.Option(None, "--server", help="Remote team server URL (defaults to KOUX_SERVER_URL when set)"),
    local: bool = typer.Option(False, "--local", help="Force local inference even when KOUX_SERVER_URL is configured"),
) -> None:
    """Batch-audit Korean UX copy across files, directories, or git diffs."""
    from koux.hooks.extract import extract_strings, is_explicitly_included, is_target, is_test_file
    from koux.hooks.gitscan import scan_git_changes
    from koux.profile import _files
    from koux.types import AuditResult, CopyItem

    out_fmt = "json" if as_json else fmt.lower()
    if out_fmt not in ("table", "json", "markdown", "github"):
        raise typer.BadParameter("Format must be one of: table, json, markdown, github.")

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
            con.print("[dim]No Korean UI strings found to audit.[/]")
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

        t0 = time.perf_counter()
        if out_fmt == "table":
            with con.status(f"Linting {len(items)} strings (CPU gate)…"):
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
        from koux.types import RunStats

        res = res.model_copy(
            update={
                "stats": RunStats(
                    adapter="gate_only",
                    elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                    gate_checked=len(items),
                    gate_skipped=max(0, len(items) - res.issue_count),
                    gate_threshold=settings.gate_threshold if gate is not None else None,
                )
            }
        )
    else:
        remote = _resolve_remote_server(
            settings, server=server, local=local, model=model, backend=backend, mlx_adapter=mlx_adapter
        )
        if remote:
            over = project_overrides(project) if project else None
            try:
                if out_fmt == "table":
                    with con.status(f"Auditing {len(items)} strings via {remote}…"):
                        res = _remote_audit(
                            remote, settings, items=items, tone=t, overrides=over, advise=advise, include_reason=reason
                        )
                else:
                    res = _remote_audit(
                        remote, settings, items=items, tone=t, overrides=over, advise=advise, include_reason=reason
                    )
            except Exception as e:
                raise typer.BadParameter(f"Team server request failed ({remote}): {e}") from e
            if res.stats is not None and res.stats.adapter and not res.stats.adapter.startswith("remote"):
                res = res.model_copy(
                    update={"stats": res.stats.model_copy(update={"adapter": f"remote · {res.stats.adapter}"})}
                )
        else:
            engine = build_engine(settings, project, quiet=True)
            if out_fmt == "table":
                with con.status(f"Auditing {len(items)} strings via {settings.model}…"):
                    res = asyncio.run(engine.audit(items, t, advise=advise, include_reason=reason))
            else:
                res = asyncio.run(engine.audit(items, t, advise=advise, include_reason=reason))

    if out_fmt == "json":
        typer.echo(res.model_dump_json())
    elif out_fmt == "markdown":
        typer.echo(_render_audit_markdown(res, project.root, t, gate_only=gate_only))
    elif out_fmt == "github":
        typer.echo(_render_audit_github(res, project.root))
    else:
        if res.issues:
            mode_tag = " · gate-only" if gate_only else ""
            tbl = Table(
                box=box.SIMPLE_HEAD,
                header_style="bold #C4B5FD",
                pad_edge=False,
                padding=(0, 2),
                title=f"koux audit · {res.issue_count}/{res.checked_count} issues ({t.value}{mode_tag})",
                title_justify="left",
                title_style="bold",
            )
            tbl.add_column("Location", style="#38BDF8", no_wrap=True)
            tbl.add_column("Original")
            tbl.add_column("Suggested", style="bold #10B981")
            tbl.add_column("Reason", style="dim")
            for iss in res.issues:
                loc = _rel_path(iss.file, project.root) + (f":{iss.line}" if iss.line else "")
                tbl.add_row(escape(loc), escape(iss.original), escape(iss.suggested), escape(iss.reason))
            con.print(tbl)
        else:
            con.print(f"[bold #10B981]●[/] Audited {res.checked_count} strings — no issues found.")

        if res.advisories:
            atbl = Table(
                box=box.SIMPLE_HEAD,
                header_style="bold #C4B5FD",
                pad_edge=False,
                padding=(0, 2),
                title=f"UX Advisories · {len(res.advisories)}",
                title_justify="left",
                title_style="bold",
            )
            atbl.add_column("Location", style="#38BDF8", no_wrap=True)
            atbl.add_column("Term", style="#FBBF24")
            atbl.add_column("Suggestion")
            for adv in res.advisories:
                loc = _rel_path(adv.file, project.root) + (f":{adv.line}" if adv.line else "")
                atbl.add_row(escape(loc), escape(adv.term), escape(adv.suggestion))
            con.print(atbl)
        if res.failed_ids:
            con.print(f"[#FBBF24]▲ {len(res.failed_ids)} strings skipped (model response error)[/]")
        if res.stats is not None:
            con.print(_format_audit_stats_line(res.stats))

    if fail_on_issue and res.issue_count > 0:
        raise typer.Exit(1)


@app.command("eval")
def eval_cmd(
    path: Path = typer.Argument(..., exists=True, help="Evaluation dataset JSONL"),
    show_all: bool = typer.Option(False, "--all", help="Show unchanged rows as well"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    batch: int = typer.Option(1, "--batch", "-b", help="Items per model call"),
    repeat: int = typer.Option(1, "--repeat", "-r", help="Repeat runs to detect flip instability"),
    auto: bool = typer.Option(False, "--auto", help="Let the model infer component types (matches hook mode)"),
    temperature: float | None = typer.Option(None, "--temperature", help="Sampling temperature (default: config)"),
    seed: int | None = typer.Option(None, "--seed", help="Reproducibility seed"),
    shuffle: int | None = typer.Option(None, "--shuffle", help="Shuffle batches per tone using this seed"),
    out: Path | None = typer.Option(None, "--out", help="Write JSON summary to file"),
) -> None:
    """Run an evaluation set and compare quality metrics against thresholds."""
    update = {"batch_size": max(batch, 1)}
    if temperature is not None:
        update["temperature"] = temperature
    if seed is not None:
        update["seed"] = seed
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter).model_copy(update=update)
    engine = build_engine(settings, quiet=True)
    con = make_console()
    with con.status(f"Evaluating via {settings.model}… (batch {batch}, {repeat}x)"):
        rep = asyncio.run(run_eval(engine, path, settings.default_tone, batch=batch, repeat=repeat, auto_component=auto, shuffle=shuffle))
    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold #C4B5FD", show_lines=False)
    for col in ("ID", "Type", "Input", "Output", "Expected", ""):
        tbl.add_column(col)
    for r in rep.rows:
        if r.run:
            continue
        wrong = (r.label == "keep" and r.changed) or (r.label == "change" and not r.changed)
        if not (show_all or r.changed or r.fallback_reason or wrong or (r.expected is not None and r.polished != r.expected)):
            continue
        if r.label == "change" and r.expected is None:
            mark = "[bold #10B981]✓[/]" if r.changed else "[bold #EF4444]✗ miss[/]"
        else:
            mark = "" if r.expected is None else ("[bold #10B981]✓[/]" if r.polished == r.expected else "[bold #EF4444]✗[/]")
        if r.id in rep.flips:
            mark += " [#FBBF24]flip[/]"
        if r.fallback_reason:
            mark += f" [#FBBF24]{escape(r.fallback_reason[:30])}[/]"
        tbl.add_row(r.id, r.component_type, escape(r.text), escape(r.polished) if r.changed else "[dim]unchanged[/]", escape(r.expected or ""), mark)
    con.print(tbl)

    def verdict(ok: bool) -> str:
        return "[bold #10B981]PASS[/]" if ok else "[bold #EF4444]FAIL[/]"

    T = THRESHOLDS
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="dim", min_width=18)
    summary.add_column()
    summary.add_column()
    summary.add_row("Placeholders", f"{rep.placeholder_failures}", verdict(rep.placeholder_failures <= T["placeholder_failures"]))
    summary.add_row("JSON Parse Fail", f"{rep.parse_failure_rate:.1%}", verdict(rep.parse_failure_rate < T["parse_failure_rate"]))
    summary.add_row("Unreviewed", f"{rep.unreviewed}", verdict(rep.unreviewed <= T["unreviewed"]))
    summary.add_row("Overcorrection", f"{rep.overcorrections}/{rep.keep_total} ({rep.overcorrection_rate:.1%})", verdict(rep.overcorrection_rate <= T["overcorrection_rate"]))
    if rep.change_total:
        summary.add_row("Recall", f"{rep.recalled}/{rep.change_total} ({rep.recall:.1%})", verdict(rep.recall >= T["recall"]))
    summary.add_row("Latency p50 / p95", f"{rep.call_p50:.1f}s / {rep.call_p95:.1f}s", verdict(rep.call_p95 <= T["call_p95"]))
    summary.add_row("Sec / Item", f"{rep.seconds_per_item:.2f}s", verdict(rep.seconds_per_item <= T["seconds_per_item"]))
    if rep.expected_total:
        summary.add_row("Exact Match", f"{rep.exact_match}/{rep.expected_total}", "")
    if repeat > 1:
        summary.add_row("Flips", f"{len(rep.flips)} {' '.join(rep.flips[:10])}", "")
    con.print(
        Panel(
            summary,
            title=_panel_title("#8B5CF6", "koux eval", f"{settings.model}  ·  {len(rep.rows)} items  ·  batch {batch}"),
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(1, 2),
            expand=False,
        )
    )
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


def _format_gate_summary(settings: Settings) -> str:
    from koux.gate_store import inspect_gate_bundle, onnx_runtime_status, resolve_gate_model

    gate_path, gate_source = resolve_gate_model(settings)
    if gate_source == "disabled":
        return "disabled"
    if gate_path is None:
        return "none (direct LLM)"
    if gate_source == "bundled" and not onnx_runtime_status()["ready"]:
        return "bundled (onnxruntime missing)"
    info = inspect_gate_bundle(gate_path)
    if not info["valid"]:
        return f"invalid ({info['error']})"
    name = gate_path.resolve().name if gate_path.exists() else gate_path.name
    return f"{name} · {info['format']} · {info['size_mb']:.1f} MB · thr={settings.gate_threshold:.2f}"


@app.command()
def serve(
    transport: str = typer.Option("http", "--transport", help="http (shared team server) | stdio (local client)"),
    host: str | None = typer.Option(None, "--host", help="Bind host (default: KOUX_HOST; use 0.0.0.0 for LAN/Docker)"),
    port: int | None = typer.Option(None, "--port", help="Bind port (default: KOUX_PORT, 8000)"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    warmup: bool | None = typer.Option(
        None, "--warmup/--no-warmup", help="Preload model and warm system prompt KV cache on startup (default: on for http)"
    ),
    reason: bool | None = typer.Option(
        None, "--reason/--no-reason", help="Include concise edit reason by default (default: KOUX_INCLUDE_REASON; --no-reason is faster)"
    ),
) -> None:
    """Start the koux MCP server."""
    from koux.server.app import build_server
    from koux.ui.banner import BannerInfo, render_banner

    if transport not in ("http", "stdio"):
        raise typer.BadParameter("Transport must be 'http' or 'stdio'.")
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    if reason is not None:
        settings.include_reason = reason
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
        adapter=adapter_label,
        model=settings.model,
        connected=ok,
        connect_msg=msg,
        tone=settings.default_tone,
        key_count=len(settings.api_keys),
        rate_limit=settings.rate_limit_per_min,
        log_level=settings.log_level,
        log_file=settings.log_file,
        version=__version__,
        gate_summary=_format_gate_summary(settings),
    )
    render_banner(info, engine.recorder.console, compact=transport == "stdio")
    do_warmup = (transport == "http") if warmup is None else warmup
    if ok and do_warmup:
        con = engine.recorder.console
        with con.status(f"Warming up {settings.model} (model load & KV prefix cache)…"):
            w_ok, w_sec = asyncio.run(engine.adapter.warmup(engine.warmup_messages()))
        if w_ok:
            con.print(f"  [bold #10B981]●[/] [dim]Warmup[/]    ready in [#A78BFA]{w_sec:.2f}s[/] [dim](KV prefix cached)[/]")
        else:
            con.print(f"  [bold #FBBF24]▲[/] [dim]Warmup[/]    skipped ({w_sec:.2f}s — will load on first request)")
    mcp = build_server(settings, engine)
    if transport == "http":
        mcp.run(transport="http", host=host, port=port, show_banner=False, log_level="warning")
    else:
        mcp.run(transport="stdio", show_banner=False)


@app.command()
def hook(
    agent: str = typer.Argument(..., help="claude | codex | cursor | gemini"),
    event: str = typer.Argument(..., help="post-edit | stop | after-edit | post-tool | session-start"),
) -> None:
    """Coding-agent hook entrypoint (stdin JSON -> stdout; never blocks on error)."""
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
        elif event == "session-start":
            if hasattr(adapter, "session_output") and (brief := core.session_brief(Path(payload.get("cwd") or "."))):
                out, code = adapter.session_output(brief)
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
    agents: list[str] = typer.Argument(None, help="claude codex cursor gemini antigravity (defaults to all detected)"),
    user: bool = typer.Option(False, "--user", help="Install into user-global config instead of project config"),
    server: str | None = typer.Option(None, "--server", help="Shared team server URL (e.g. http://192.168.0.12:8000); omit for local stdio"),
    project: Path = typer.Option(Path("."), "--project", help="Target project directory"),
    no_profile: bool = typer.Option(False, "--no-profile", help="Skip repository convention profiling (koux init) after install"),
) -> None:
    """Register koux MCP, hooks, and rules in detected coding agents (merges existing config, backs up to .koux.bak)."""
    from koux.install import ALL_AGENTS, VERIFIED, detect_agents, install_agent

    con = make_console()
    detected = {a.name: a for a in detect_agents()}
    targets = agents or [n for n in ALL_AGENTS if detected[n].found]
    unknown = [a for a in targets if a not in ALL_AGENTS]
    if unknown:
        raise typer.BadParameter(f"Unknown agents: {', '.join(unknown)}")
    if not targets:
        con.print("[#FBBF24]▲ No coding agents detected. Try: koux install claude[/]")
        raise typer.Exit(1)
    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold #C4B5FD", pad_edge=False, padding=(0, 2))
    tbl.add_column("Agent", style="bold")
    tbl.add_column("Detected", style="dim")
    tbl.add_column("Updated Files", style="#38BDF8")
    tbl.add_column("Next Steps")
    for name in targets:
        try:
            changed = install_agent(name, project.resolve(), "user" if user else "project", server)
            todo = []
            if name == "codex":
                todo.append("Approve koux hook via /hooks in codex")
            if name not in VERIFIED:
                todo.append("[#FBBF24]unverified (spec-based)[/]")
            if server:
                todo.append("Set KOUX_CLIENT_KEY env var")
            tbl.add_row(name, detected[name].how, "\n".join(changed), "\n".join(todo) or "[bold #10B981]● ready[/]")
        except Exception as e:
            tbl.add_row(name, detected[name].how, f"[bold #EF4444]failed: {escape(str(e))}[/]", "")
    con.print(
        Panel(
            tbl,
            title=_panel_title("#10B981", "koux install"),
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(0, 2),
            expand=False,
        )
    )
    if not server:
        con.print("[dim]Hooks will use your local Ollama instance. To connect a team server, set KOUX_SERVER_URL and KOUX_CLIENT_KEY.[/]")
    if not no_profile and not user:
        try:
            root, prof = _make_profile(project, None, server=server, con=con)
            write_auto_block(root / CONFIG_NAME, prof)
            _print_profile(con, prof, root)
        except Exception as e:  # Install still succeeds without a live model; user can run koux init later
            con.print(f"[#FBBF24]▲ Skipped convention profiling ({escape(str(e))}). Run `koux init` later.[/]")


def _stage(f: float) -> str:
    return "[bold #10B981]strong[/]" if f >= FOLLOW_STRONG else "[#FBBF24]weak[/]" if f >= FOLLOW_WEAK else "[dim]ignore[/]"


def _print_profile(con, prof: dict, root: Path) -> None:
    if prof.get("insufficient"):
        con.print(f"[#FBBF24]▲ Only {prof['strings']} strings found — keeping default UX guidelines.[/]")
        return
    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold #C4B5FD", pad_edge=False, padding=(0, 2))
    for col in ("Axis", "Dominant", "Consistency", "Follow", "Level"):
        tbl.add_column(col)
    t = prof.get("tone")
    if t:
        tbl.add_row("Tone", t["value"], f"{t['consistency']:.2f}", f"{t['follow']:.2f}", _stage(t["follow"]))
    label = {"question": "Question", "request": "Request", "sentence": "Long copy"}
    value = {
        "soft": "~할까요?",
        "formal": "~하시겠습니까?",
        "세요": "~하세요",
        "주세요": "~해 주세요",
        "십시오": "~해 주십시오",
        "sentence": "sentence",
        "noun": "noun",
    }
    for name, e in (prof.get("endings") or {}).items():
        f = e["share"] * prof["quality"]
        tbl.add_row(
            label.get(name, name),
            value.get(e["value"], e["value"]),
            f"{e['share']:.2f} (n={e['n']})",
            f"{f:.2f}",
            _stage(f) if e["n"] >= 5 else "[dim]low sample[/]",
        )
    for word, f in (prof.get("words") or {}).items():
        tbl.add_row("Word", escape(word), "", f"{f:.2f}", _stage(f))
    awk = prof.get("awkward") or {}
    sub_parts = [f"{prof['strings']:,} strings", f"quality {prof['quality']:.2f}"]
    if prof.get("sample_total"):
        clean = int(prof.get("sample_clean", 0))
        total = int(prof["sample_total"])
        sub_parts.append(f"sample {clean}/{total} clean ({round(100 * clean / total)}%)")
    if awk and prof.get("strings"):
        awk_total = sum(awk.values())
        sub_parts.append(f"awkward {awk_total} ({100 * awk_total / prof['strings']:.1f}%)")
    con.print(
        Panel(
            tbl,
            title=_panel_title("#8B5CF6", "koux profile", escape(str(root))),
            subtitle=f"[dim]{' · '.join(sub_parts)}[/]",
            subtitle_align="left",
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(0, 2),
            expand=False,
        )
    )
    if product := prof.get("product"):
        con.print(f"[dim]Domain summary:[/] [#38BDF8]{escape(product)}[/]")
    repl = prof.get("replacements") or {}
    if repl:
        con.print("[dim]Team replacements (git history):[/] "
                  + ", ".join(f"{escape(u)} → {escape(v)}" for u, v in list(repl.items())[:12]) + (" …" if len(repl) > 12 else ""))
        con.print("[dim]To drop one, list the left-hand word under `ignore_terms:` in .koux.yaml.[/]")
    if tg := prof.get("team_gate"):
        con.print(f"[dim]Team detector:[/] trained on {tg['positives']} strings this team edited vs {tg['negatives']} it kept (stored locally)")
    terms = prof.get("term_candidates") or []
    if terms:
        con.print("[dim]Term candidates (suggestions):[/] " + ", ".join(f"{escape(c['term'])} ({c['files']}f·{c['count']}x)" for c in terms))
        con.print("[dim]Not auto-enforced — copy confirmed domain terms into `terms:` in .koux.yaml.[/]")
    concepts = prof.get("concepts") or {}
    if concepts:
        con.print("[dim]Concept candidates (suggestions):[/] " + "; ".join(f"{escape(k)}={escape(v)}" for k, v in list(concepts.items())[:8]))
        con.print("[dim]Not auto-injected — copy verified definitions into `concepts:` in .koux.yaml.[/]")
    if awk:
        detail = ", ".join(f"{k} ({v})" for k, v in sorted(awk.items(), key=lambda kv: -kv[1]))
        con.print(f"[dim]Awkward patterns ({sum(awk.values())}):[/] {detail}")


class _RemoteProfileEngine:
    """Routes build_profile sampling to a shared team server (/v1/audit) instead of local Ollama."""

    adapter = None

    def __init__(self, base_url: str, settings: Settings) -> None:
        self.base_url = base_url
        self.settings = settings
        self.target_label = base_url
        self._on_progress = None

    async def run(self, items, tone: Tone, *, verify: bool = True, include_reason: bool | None = False):
        from koux.types import ItemOutcome

        try:
            ar = await asyncio.to_thread(
                _remote_audit,
                self.base_url,
                self.settings,
                items=items,
                tone=tone,
                overrides=None,
                advise=False,
                include_reason=include_reason,
            )
        except Exception as e:
            raise ProfileError(f"팀 서버({self.base_url})에 연결하지 못했어요: {e}") from e

        issues_by_id = {iss.id: iss for iss in ar.issues}
        failed_ids = set(ar.failed_ids)
        outcomes: list[ItemOutcome] = []
        for it in items:
            if it.id in failed_ids:
                outcomes.append(
                    ItemOutcome(
                        id=it.id,
                        original=it.text,
                        polished=it.text,
                        changed=False,
                        reason="",
                        fallback_reason="model_unavailable",
                    )
                )
            elif it.id in issues_by_id:
                iss = issues_by_id[it.id]
                outcomes.append(
                    ItemOutcome(
                        id=it.id,
                        original=it.text,
                        polished=iss.suggested,
                        changed=True,
                        reason=iss.reason,
                    )
                )
            else:
                outcomes.append(
                    ItemOutcome(id=it.id, original=it.text, polished=it.text, changed=False, reason="")
                )
        return outcomes, None


def _make_profile(
    path: Path,
    model: str | None,
    *,
    backend: str | None = None,
    mlx_adapter: Path | None = None,
    server: str | None = None,
    local: bool = False,
    con=None,
) -> tuple[Path, dict]:
    settings = load_settings(model, backend=backend, mlx_adapter=mlx_adapter)
    project = load_project_config(path)
    remote = _resolve_remote_server(
        settings, server=server, local=local, model=model, backend=backend, mlx_adapter=mlx_adapter
    )
    if remote:
        engine = _RemoteProfileEngine(remote, settings)
    else:
        engine = build_engine(settings, None, quiet=True)  # Evaluate cleanly without previous auto block bias

    if con is not None:
        with con.status(f"Analyzing repository copy ({escape(str(project.root))})…") as st:
            engine._on_progress = lambda msg: st.update(escape(msg))
            prof = asyncio.run(build_profile(project.root, project, engine, settings))
        return project.root, prof
    return project.root, asyncio.run(build_profile(project.root, project, engine, settings))


@app.command()
def init(
    path: Path = typer.Argument(Path("."), help="Repository path"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    server: str | None = typer.Option(None, "--server", help="Remote team server URL (defaults to KOUX_SERVER_URL when set)"),
    local: bool = typer.Option(False, "--local", help="Force local inference even when KOUX_SERVER_URL is configured"),
) -> None:
    """Analyze repository copy and write the auto: block in .koux.yaml (preserves manual settings)."""
    con = make_console()
    try:
        root, prof = _make_profile(
            path, model, backend=backend, mlx_adapter=mlx_adapter, server=server, local=local, con=con
        )
    except ProfileError as e:
        con.print(f"[bold #EF4444]✖ {escape(str(e))}[/]")
        raise typer.Exit(1)
    write_auto_block(root / CONFIG_NAME, prof)
    _print_profile(con, prof, root)
    con.print(f"[bold #10B981]●[/] Saved {escape(str(root / CONFIG_NAME))}")


@app.command("profile")
def profile_cmd(
    path: Path = typer.Argument(Path("."), help="Repository path"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
    server: str | None = typer.Option(None, "--server", help="Remote team server URL (defaults to KOUX_SERVER_URL when set)"),
    local: bool = typer.Option(False, "--local", help="Force local inference even when KOUX_SERVER_URL is configured"),
) -> None:
    """Preview repository tone and wording conventions without modifying .koux.yaml."""
    con = make_console()
    try:
        root, prof = _make_profile(
            path, model, backend=backend, mlx_adapter=mlx_adapter, server=server, local=local, con=con
        )
    except ProfileError as e:
        con.print(f"[bold #EF4444]✖ {escape(str(e))}[/]")
        raise typer.Exit(1)
    _print_profile(con, prof, root)


@gate_app.command("status")
def gate_status(
    as_json: bool = typer.Option(False, "--json", help="Output status as JSON"),
) -> None:
    """Show active Layer 4 gate model, ONNX runtime status, and installed bundles."""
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
    grid = _kv_grid(13)
    if rt["ready"]:
        rt_text = Text.assemble(
            ("● ready", "bold #10B981"),
            (f"  onnxruntime {rt['packages']['onnxruntime']}, tokenizers {rt['packages']['tokenizers']}", "dim"),
        )
    else:
        rt_text = Text.assemble(
            ("▲ missing", "bold #FBBF24"),
            ("  run: pip install 'koux[gate]'", "dim"),
        )
    _kv_row(grid, "ONNX Runtime", rt_text)

    dot = "#10B981"
    if active_path is not None and active_info is not None:
        src_labels = {
            "config": "KOUX_GATE_MODEL",
            "installed": "installed",
            "bundled": "bundled",
        }
        src_lbl = src_labels.get(source, source)
        if active_info["valid"]:
            badge = ("● valid", "bold #10B981")
        else:
            dot = "#EF4444"
            badge = (f"✖ invalid ({active_info['error']})", "bold #EF4444")
        gate_val = Text.assemble(
            (str(active_path), "#38BDF8"),
            (f"  ({src_lbl} · {active_info['format']} · {active_info['size_mb']:.1f} MB)  ", "dim"),
            badge,
        )
        _kv_row(grid, "Active Gate", gate_val)
    elif source == "disabled":
        dot = "#FBBF24"
        _kv_row(grid, "Active Gate", Text("disabled (KOUX_GATE_ENABLED=false)", style="#FBBF24"))
    else:
        dot = "#FBBF24"
        _kv_row(grid, "Active Gate", Text("not configured (direct LLM)", style="dim"))

    _kv_row(
        grid,
        "Threshold",
        Text.assemble((f"{settings.gate_threshold:.2f}", "bold"), ("  (KOUX_GATE_THRESHOLD)", "dim")),
    )
    con.print(
        Panel(
            grid,
            title=_panel_title(dot, "koux gate status"),
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(1, 2),
            expand=False,
        )
    )

    if installed:
        tbl = Table(
            box=box.SIMPLE_HEAD,
            header_style="bold #C4B5FD",
            pad_edge=False,
            padding=(0, 2),
            title=f"Installed Bundles · {settings.home / 'models'}",
            title_justify="left",
            title_style="bold",
        )
        tbl.add_column("Name", style="bold")
        tbl.add_column("Status", no_wrap=True)
        tbl.add_column("Format", style="dim")
        tbl.add_column("Model File", style="#38BDF8")
        tbl.add_column("Size", justify="right")
        for item in installed:
            state = "[bold #10B981]● active[/]" if item["active"] else ("[dim]idle[/]" if item["valid"] else "[bold #EF4444]✖ corrupt[/]")
            tbl.add_row(escape(item["name"]), state, item["format"], escape(item.get("onnx_file") or "-"), f"{item['size_mb']:.1f} MB")
        con.print(tbl)


@gate_app.command("install")
def gate_install(
    source: str = typer.Argument(..., help="Local ONNX dir, .tar.gz/.zip archive, HTTPS URL, or hf://owner/repo"),
    name: str | None = typer.Option(None, "--name", "-n", help="Install name (defaults to source name)"),
    sha256: str | None = typer.Option(None, "--sha256", help="Optional SHA-256 digest verification"),
    token: str | None = typer.Option(None, "--token", help="Private Hugging Face / HTTPS token (defaults to HF_TOKEN or cached login)"),
    revision: str = typer.Option("main", "--revision", help="hf:// branch, tag, or commit (default: main)"),
    no_activate: bool = typer.Option(False, "--no-activate", help="Install without switching the active gate"),
    include_fp32: bool = typer.Option(False, "--include-fp32", help="Also copy FP32 model.onnx alongside INT8"),
) -> None:
    """Install an ONNX gate model bundle into ~/.koux/models/."""
    from koux.gate_store import inspect_gate_bundle, install_gate_bundle

    settings = load_settings()
    con = make_console()
    try:
        with con.status("Installing gate bundle…"):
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
        con.print(f"[bold #EF4444]✖ Install failed:[/] {escape(str(exc))}")
        raise typer.Exit(1)

    info = inspect_gate_bundle(target_dir)
    act_msg = "activated" if not no_activate else "installed (--no-activate)"
    con.print(
        f"[bold #10B981]●[/] {escape(bundle_name)} [dim]({info['onnx_file']}, {info['size_mb']:.1f} MB)[/] "
        f"→ [#38BDF8]{escape(str(target_dir))}[/]  [dim]· {act_msg}[/]"
    )


@gate_app.command("use")
def gate_use(
    name: str = typer.Argument(..., help="Installed gate bundle name to activate"),
) -> None:
    """Switch the active Layer 4 gate model to an installed bundle."""
    from koux.gate_store import set_active_gate

    settings = load_settings()
    con = make_console()
    try:
        target = set_active_gate(settings.home, name)
    except Exception as exc:
        con.print(f"[bold #EF4444]✖ {escape(str(exc))}[/]")
        raise typer.Exit(1)
    con.print(f"[bold #10B981]●[/] Active gate switched to [bold]{escape(name)}[/] [dim]({escape(str(target))})[/]")


@gate_app.command("remove")
def gate_remove(
    name: str | None = typer.Argument(None, help="Bundle name to remove (defaults to active model)"),
    remove_all: bool = typer.Option(False, "--all", help="Remove all installed gate bundles"),
) -> None:
    """Remove installed gate model bundle(s)."""
    from koux.gate_store import remove_gate_bundle

    settings = load_settings()
    con = make_console()
    try:
        removed = remove_gate_bundle(settings.home, name, remove_all=remove_all)
    except Exception as exc:
        con.print(f"[bold #EF4444]✖ {escape(str(exc))}[/]")
        raise typer.Exit(1)
    if not removed:
        con.print("[#FBBF24]▲ No gate bundles to remove.[/]")
        return
    con.print(f"[bold #10B981]●[/] Removed: {', '.join(escape(r) for r in removed)}")


@gate_app.command("score")
def gate_score(
    text: str = typer.Argument(..., help="Korean UI string to score"),
    type_: ComponentType = typer.Option(ComponentType.GENERAL, "--type", "-t", help="UI component type"),
    tone: Tone = typer.Option(Tone.FRIENDLY, "--tone", help="Target tone (for bypass rules)"),
    model_path: Path | None = typer.Option(None, "--model-path", help="Explicit path to a gate model directory"),
    threshold: float | None = typer.Option(None, "--threshold", help="Decision threshold (default: KOUX_GATE_THRESHOLD)"),
    as_json: bool = typer.Option(False, "--json", help="Output result as JSON"),
) -> None:
    """Inspect Layer 3 hits, bypass rules, Layer 4 gate score, and routing decision."""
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
        con.print("[bold #EF4444]✖ No active gate model.[/] Run `koux gate install <source>` or pass `--model-path`.")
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
    grid = _kv_grid(10)
    _kv_row(grid, "Text", escape(text))
    score_style = "bold #FBBF24" if score >= thr else "bold #10B981"
    _kv_row(grid, "Score", Text.assemble((f"{score:.4f}", score_style), (f"  (threshold {thr:.2f})", "dim")))
    _kv_row(grid, "Layer 3", escape(", ".join(l3_hits)) if l3_hits else Text("none", style="dim"))
    _kv_row(grid, "Bypass", escape(bypass) if bypass else Text("none", style="dim"))
    verdict = (
        Text.assemble(("PASS_LLM", "bold #FBBF24"), (f"  ({route_reason})", "dim"))
        if decision == "PASS_LLM"
        else Text.assemble(("SKIP_CLEAN", "bold #10B981"), (f"  ({route_reason})", "dim"))
    )
    _kv_row(grid, "Decision", verdict)
    _kv_row(grid, "Latency", Text(f"infer {infer_ms:.1f}ms  ·  load {load_ms:.0f}ms", style="dim"))
    dot = "#FBBF24" if decision == "PASS_LLM" else "#10B981"
    con.print(
        Panel(
            grid,
            title=_panel_title(dot, "koux gate score", f"{type_.value}  ·  {tone.value}"),
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(1, 2),
            expand=False,
        )
    )


@app.command()
def doctor(
    project: Path = typer.Option(Path("."), "--project", help="Project directory to inspect"),
    as_json: bool = typer.Option(False, "--json", help="Output diagnostics as JSON"),
    model: str | None = typer.Option(None, "--model", "-m", help=MODEL_HELP),
    backend: str | None = typer.Option(None, "--backend", help=BACKEND_HELP),
    mlx_adapter: Path | None = typer.Option(None, "--mlx-adapter", help=MLX_ADAPTER_HELP),
) -> None:
    """Run environment diagnostics (ONNX gate, inference backend, team server, .koux.yaml, coding agents)."""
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
        "label": "Runtime",
        "status": "ok",
        "summary": f"koux {__version__} · Python {py_ver}",
        "hint": "",
    })

    # 2. Optional team server (probe first so remote gate/LLM status informs downstream checks)
    remote_reachable = False
    remote_llm_ready = False
    remote_model: str | None = None
    remote_gate: dict[str, object] | None = None
    if settings.server_url:
        url = settings.server_url.rstrip("/") + "/health"
        headers = {"Authorization": f"Bearer {settings.client_key}"} if settings.client_key else {}
        try:
            resp = httpx.get(url, headers=headers, timeout=3.0)
            ok_srv = resp.status_code == 200
            remote_reachable = ok_srv
            key_note = "key set" if settings.client_key else "KOUX_CLIENT_KEY unset"
            extra = ""
            hint = "" if ok_srv else "Check team server health and network"
            status = "ok" if ok_srv else "warn"
            if ok_srv:
                try:
                    body = resp.json()
                except ValueError:
                    body = {}
                if isinstance(body, dict):
                    if "model" in body:
                        remote_model = str(body["model"])
                        remote_llm_ready = bool(body.get("connected", True))
                        state = "ready" if remote_llm_ready else f"offline ({body.get('message', '')})"
                        extra = f"{remote_model} · {state}, "
                        if not remote_llm_ready:
                            status = "warn"
                            hint = "Team server is up, but its LLM backend is unreachable"
                    if isinstance(body.get("gate"), dict):
                        remote_gate = body["gate"]
            checks.append({
                "name": "team_server",
                "label": "Team Server",
                "status": status,
                "summary": f"{settings.server_url} ({extra}HTTP {resp.status_code}, {key_note})",
                "hint": hint,
            })
        except Exception as exc:
            checks.append({
                "name": "team_server",
                "label": "Team Server",
                "status": "warn",
                "summary": f"{settings.server_url} unreachable ({type(exc).__name__})",
                "hint": "Verify KOUX_SERVER_URL is running",
            })

    remote_gate_active = bool(remote_gate and remote_gate.get("active"))

    def _fmt_remote_gate(rg: dict[str, object]) -> str:
        name = str(rg.get("name") or "remote")
        fmt = str(rg.get("format") or "onnx")
        size = rg.get("size_mb")
        thr = rg.get("threshold")
        parts: list[str] = []
        if isinstance(size, (int, float)):
            parts.append(f"{float(size):.1f} MB")
        if isinstance(thr, (int, float)):
            parts.append(f"thr={float(thr):.2f}")
        meta = f" ({', '.join(parts)})" if parts else ""
        return f"remote · {name} · {fmt}{meta}"

    # 3. ONNX runtime
    rt = onnx_runtime_status()
    if rt["ready"]:
        rt_summary = f"ready (onnxruntime {rt['packages']['onnxruntime']}, tokenizers {rt['packages']['tokenizers']})"
        checks.append({"name": "onnx_runtime", "label": "ONNX Runtime", "status": "ok", "summary": rt_summary, "hint": ""})
    elif remote_gate_active:
        checks.append({
            "name": "onnx_runtime",
            "label": "ONNX Runtime",
            "status": "ok",
            "summary": "remote · handled by team server (not required locally)",
            "hint": "",
        })
    else:
        missing = [k for k, v in rt["packages"].items() if not v]
        checks.append({
            "name": "onnx_runtime",
            "label": "ONNX Runtime",
            "status": "warn",
            "summary": f"missing ({', '.join(missing)})",
            "hint": "pip install 'koux[gate]'",
        })

    # 4. Layer 4 Gate Model (local vs remote)
    gate_path, gate_source = resolve_gate_model(settings)
    gate_ready = False
    if gate_path is not None and gate_source != "disabled":
        info = inspect_gate_bundle(gate_path)
        if not info["valid"]:
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 Gate",
                "status": "error",
                "summary": f"local · corrupt ({gate_source}: {info['error']})",
                "hint": "Reinstall via `koux gate install <source>`",
            })
        elif gate_source == "bundled" and not rt["ready"]:
            if remote_gate_active and remote_gate is not None:
                gate_ready = True
                checks.append({
                    "name": "gate_model",
                    "label": "Layer 4 Gate",
                    "status": "ok",
                    "summary": _fmt_remote_gate(remote_gate),
                    "hint": "",
                })
            else:
                checks.append({
                    "name": "gate_model",
                    "label": "Layer 4 Gate",
                    "status": "warn",
                    "summary": f"local · bundled ({info['size_mb']:.1f} MB) · ONNX runtime missing",
                    "hint": "pip install 'koux[gate]'",
                })
        else:
            gate_ready = True
            gate_name = gate_path.resolve().name if gate_path.exists() else gate_source
            local_desc = f"{gate_name} · {info['format']} ({info['size_mb']:.1f} MB, thr={settings.gate_threshold:.2f})"
            if settings.server_url:
                remote_note = f" · remote: {remote_gate.get('name')}" if (remote_gate_active and remote_gate) else ""
                summary_text = f"local · {local_desc}{remote_note}"
            else:
                summary_text = local_desc
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 Gate",
                "status": "ok",
                "summary": summary_text,
                "hint": "",
            })
    elif remote_gate_active and remote_gate is not None:
        gate_ready = True
        checks.append({
            "name": "gate_model",
            "label": "Layer 4 Gate",
            "status": "ok",
            "summary": _fmt_remote_gate(remote_gate),
            "hint": "",
        })
    elif gate_source == "disabled":
        checks.append({
            "name": "gate_model",
            "label": "Layer 4 Gate",
            "status": "warn",
            "summary": "disabled (KOUX_GATE_ENABLED=false)",
            "hint": "Set KOUX_GATE_ENABLED=true to enable CPU pre-filtering",
        })
    elif settings.server_url and remote_reachable:
        if remote_gate is None:
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 Gate",
                "status": "warn",
                "summary": "not configured locally (update team server to report remote gate)",
                "hint": "Rebuild team server, or install locally via `koux gate install hf://<owner>/<repo>`",
            })
        else:
            checks.append({
                "name": "gate_model",
                "label": "Layer 4 Gate",
                "status": "warn",
                "summary": "not configured (local & team server)",
                "hint": "Install on team server or locally via `koux gate install hf://<owner>/<repo>`",
            })
    else:
        checks.append({
            "name": "gate_model",
            "label": "Layer 4 Gate",
            "status": "warn",
            "summary": "not configured (Layer 3 rules or direct LLM)",
            "hint": "koux gate install hf://<owner>/<repo>",
        })

    # 5. Inference backend health (team server remote vs local)
    llm_ready = False
    local_ok = False
    local_msg = ""
    local_err: Exception | None = None
    try:
        adapter = registry.create(settings.backend, settings)
        local_ok, local_msg = asyncio.run(adapter.health())
    except Exception as exc:
        local_err = exc

    if settings.server_url and remote_llm_ready:
        llm_ready = True
        local_note = f"local: {settings.model} also connected" if local_ok else "local backend not running"
        checks.append({
            "name": "backend",
            "label": "Backend",
            "status": "ok",
            "summary": f"remote · {remote_model} via team server ({local_note})",
            "hint": "",
        })
    elif local_err is not None:
        checks.append({
            "name": "backend",
            "label": "Backend",
            "status": "error",
            "summary": f"{settings.backend} init failed: {local_err}",
            "hint": "Check KOUX_BACKEND and backend settings",
        })
    else:
        llm_ready = local_ok
        target = f"mlx:{settings.model}" if settings.backend == "mlx" else f"{settings.model} @ {settings.base_url}"
        prefix = "local · " if settings.server_url else ""
        checks.append({
            "name": "backend",
            "label": "Backend",
            "status": "ok" if local_ok else "warn",
            "summary": f"{prefix}{target} — {local_msg}",
            "hint": "" if local_ok else "Start Ollama/vLLM or run `koux audit --gate-only` in CI",
        })
    from koux.adapters.openai_compat import is_external_url

    if settings.backend == "openai_compat" and not settings.server_url and is_external_url(settings.base_url):
        checks.append({
            "name": "external",
            "label": "External Model",
            "status": "warn",
            "summary": ("UI copy that passes the gate is sent to " + settings.base_url) if settings.allow_external
            else "blocked — copy is not sent outside this machine/network",
            "hint": "Source code is never sent" if settings.allow_external else "Set KOUX_ALLOW_EXTERNAL=true in ~/.koux/.env to allow",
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
            "label": "Project Config",
            "status": "ok",
            "summary": f"{cfg_file.name} (tone={tone_eff.value}, terms={len(proj_cfg.terms)}, avoid={len(proj_cfg.avoid)}, concepts={len(proj_cfg.concepts)})",
            "hint": "",
        })
    else:
        checks.append({
            "name": "project_config",
            "label": "Project Config",
            "status": "warn",
            "summary": f"{CONFIG_NAME} not found (default tone: {settings.default_tone.value})",
            "hint": "Run `koux init` to auto-generate repo conventions",
        })

    # 7. Detected coding agents
    detected = detect_agents()
    found_agents = [a.name for a in detected if a.found]
    checks.append({
        "name": "agents",
        "label": "Coding Agents",
        "status": "ok" if found_agents else "warn",
        "summary": ", ".join(found_agents) if found_agents else "none detected",
        "hint": "" if found_agents else "Install Claude Code / Codex / Cursor / Gemini CLI, then run `koux install`",
    })

    has_error = any(c["status"] == "error" for c in checks)
    mode = "team_server" if settings.server_url else "local"
    payload = {
        "healthy": not has_error,
        "mode": mode,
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
    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold #C4B5FD", pad_edge=False, padding=(0, 2))
    tbl.add_column("Status", no_wrap=True)
    tbl.add_column("Check", style="bold", no_wrap=True)
    tbl.add_column("Details")
    badge = {
        "ok": "[bold #10B981]● PASS[/]",
        "warn": "[bold #FBBF24]▲ WARN[/]",
        "error": "[bold #EF4444]✖ FAIL[/]",
    }
    for c in checks:
        st = str(c["status"])
        detail = Text(str(c["summary"]))
        hint = str(c["hint"])
        if hint:
            detail.append(f"\n↳ {hint}", style="dim")
        tbl.add_row(badge[st], escape(str(c["label"])), detail)

    n_ok = sum(1 for c in checks if c["status"] == "ok")
    n_warn = sum(1 for c in checks if c["status"] == "warn")
    n_err = sum(1 for c in checks if c["status"] == "error")
    footer_parts = [f"[bold #10B981]{n_ok} passed[/]"]
    if n_warn:
        w_unit = "warning" if n_warn == 1 else "warnings"
        footer_parts.append(f"[#FBBF24]{n_warn} {w_unit}[/]")
    if n_err:
        footer_parts.append(f"[bold #EF4444]{n_err} failed[/]")
    dot = "#EF4444" if has_error else ("#FBBF24" if n_warn else "#10B981")
    mode_label = "team server" if settings.server_url else "local"

    con.print(
        Panel(
            Group(tbl),
            title=_panel_title(dot, "koux doctor", f"v{__version__}  ·  {mode_label}"),
            subtitle="  ·  ".join(footer_parts),
            subtitle_align="left",
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(0, 2),
            expand=False,
        )
    )
    if has_error:
        raise typer.Exit(1)


@app.command()
def version() -> None:
    """Print koux version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
