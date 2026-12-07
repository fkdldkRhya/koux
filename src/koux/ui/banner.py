"""Startup banner: brand gradient wordmark + clean English server status panel."""

from dataclasses import dataclass
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from koux.types import Tone

LOGO = [
    "██╗  ██╗ ██████╗ ██╗   ██╗██╗  ██╗",
    "██║ ██╔╝██╔═══██╗██║   ██║╚██╗██╔╝",
    "█████╔╝ ██║   ██║██║   ██║ ╚███╔╝ ",
    "██╔═██╗ ██║   ██║██║   ██║ ██╔██╗ ",
    "██║  ██╗╚██████╔╝╚██████╔╝██╔╝ ██╗",
    "╚═╝  ╚═╝ ╚═════╝  ╚═════╝ ╚═╝  ╚═╝",
]
# Brand palette matching docs/assets/logo.png (#C4B5FD -> #8B5CF6 -> #38BDF8)
_STOPS = (
    (0xC4, 0xB5, 0xFD),
    (0x8B, 0x5C, 0xF6),
    (0x38, 0xBD, 0xF8),
)
TONE_LABEL = {
    Tone.FRIENDLY: "friendly (해요체)",
    Tone.B2B: "b2b (단정체)",
    Tone.FORMAL: "formal (합쇼체)",
}


@dataclass
class BannerInfo:
    transport: str
    url: str | None
    adapter: str
    model: str
    connected: bool
    connect_msg: str
    tone: Tone
    key_count: int
    rate_limit: int
    log_level: str
    log_file: Path | None
    version: str
    gate_summary: str | None = None


def _gradient_line(line: str) -> Text:
    t = Text()
    n = max(1, len(line) - 1)
    for i, ch in enumerate(line):
        pos = i / n
        if pos <= 0.5:
            ratio = pos * 2.0
            c0, c1 = _STOPS[0], _STOPS[1]
        else:
            ratio = (pos - 0.5) * 2.0
            c0, c1 = _STOPS[1], _STOPS[2]
        r, g, b = (int(a + (b_ - a) * ratio) for a, b_ in zip(c0, c1))
        t.append(ch, style=f"bold #{r:02x}{g:02x}{b:02x}")
    return t


def render_banner(info: BannerInfo, console: Console, compact: bool = False) -> None:
    status_badge = Text("● ready", style="bold #10B981") if info.connected else Text("● offline", style="bold #EF4444")
    if compact:
        line = Text()
        line.append("koux", style="bold #8B5CF6")
        line.append(f" v{info.version}", style="dim")
        line.append(f"  ·  {info.transport}  ·  {info.model}  ")
        line.append_text(status_badge)
        console.print(line, soft_wrap=True)
        return

    console.print()
    for row in LOGO:
        console.print(Text("  ").append_text(_gradient_line(row)))
    subtitle = Text("  Korean UX Writing Harness", style="bold #E2E8F0")
    subtitle.append(f"  ·  v{info.version}", style="dim")
    console.print(subtitle)
    console.print()

    tbl = Table.grid(padding=(0, 2))
    tbl.add_column(style="dim", min_width=11)
    tbl.add_column()

    def row(label: str, value) -> None:
        marker = Text("▸", style="#8B5CF6") if label else Text(" ")
        tbl.add_row(Text.assemble(marker, " ", label) if label else "", value)

    if info.url:
        ep = Text(info.url, style="bold #38BDF8")
        if info.url.endswith("/mcp"):
            ep.append("  (/health)", style="dim")
        row("Endpoint", ep)
    row("Transport", info.transport)
    row("Backend", info.adapter)
    row("Model", Text.assemble(Text(info.model, style="bold"), "  ", status_badge))
    if not info.connected and info.connect_msg:
        row("", Text(info.connect_msg, style="#F87171"))
    if info.gate_summary:
        gate_style = "#10B981" if "disabled" not in info.gate_summary and "none" not in info.gate_summary else "dim"
        row("Gate (L4)", Text(info.gate_summary, style=gate_style))
    row("Tone", TONE_LABEL.get(info.tone, info.tone.value))
    if info.key_count:
        unit = "key" if info.key_count == 1 else "keys"
        row("Auth", Text(f"{info.key_count} {unit} · {info.rate_limit} req/min", style="#10B981"))
    else:
        row("Auth", Text("open (set KOUX_API_KEYS to enable auth)", style="bold #FBBF24"))
    log_val = info.log_level + (f"  →  {info.log_file}" if info.log_file else "")
    row("Log", Text(log_val, style="dim"))

    panel_title = Text.assemble(
        ("● ", "#10B981" if info.connected else "#EF4444"),
        ("Server Status", "bold"),
    )
    console.print(
        Panel(
            Group(tbl),
            title=panel_title,
            title_align="left",
            box=box.ROUNDED,
            border_style="#8B5CF6",
            padding=(1, 2),
            expand=False,
        )
    )
    console.print()
