"""시작 배너: 그라데이션 로고 + 서버 상태 패널."""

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
CORAL = (0xFF, 0x7A, 0x59)
VIOLET = (0x8B, 0x5C, 0xF6)
TONE_LABEL = {Tone.FRIENDLY: "friendly (해요체)", Tone.B2B: "b2b (단정체)", Tone.FORMAL: "formal (합쇼체)"}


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


def _gradient_line(line: str) -> Text:
    t = Text()
    n = max(1, len(line) - 1)
    for i, ch in enumerate(line):
        r, g, b = (int(a + (b_ - a) * i / n) for a, b_ in zip(CORAL, VIOLET))
        t.append(ch, style=f"bold #{r:02x}{g:02x}{b:02x}")
    return t


def render_banner(info: BannerInfo, console: Console, compact: bool = False) -> None:
    ok = Text("✓ 연결됨", style="green") if info.connected else Text("✗ 연결 안 됨", style="bold red")
    if compact:
        line = Text()
        line.append("koux", style="bold #FF7A59")
        line.append(f" v{info.version} · {info.transport} · 모델 {info.model} ")
        line.append_text(ok)
        console.print(line, soft_wrap=True)
        return

    console.print()
    for row in LOGO:
        console.print(Text("  ").append_text(_gradient_line(row)))
    console.print(Text(f"  한국어 UX 라이팅 하네스 · v{info.version}", style="dim"))
    console.print()

    tbl = Table.grid(padding=(0, 2))
    tbl.add_column(style="dim")
    tbl.add_column()
    dot = Text("●", style="#FF7A59")

    def row(label: str, value) -> None:
        tbl.add_row(Text.assemble(dot, " ", label), value)

    row("전송", info.transport)
    if info.url:
        row("주소", Text(info.url, style="bold cyan"))
    row("백엔드", info.adapter)
    row("모델", Text.assemble(Text(info.model, style="bold"), "  ", ok))
    if not info.connected:
        row("", Text(info.connect_msg, style="red"))
    row("기본 톤", TONE_LABEL.get(info.tone, info.tone.value))
    if info.key_count:
        row("인증", f"키 {info.key_count}개 · 분당 {info.rate_limit}회")
    else:
        row("인증", Text("⚠ 인증 꺼짐 — KOUX_API_KEYS를 설정하세요", style="yellow"))
    row("로그", f"{info.log_level}" + (f" · {info.log_file}" if info.log_file else ""))
    console.print(Panel(Group(tbl), title="서버 상태", title_align="left", box=box.ROUNDED, border_style="#8B5CF6", expand=False))
    console.print()
