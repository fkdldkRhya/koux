import sys

from rich.console import Console


def make_console() -> Console:
    """모든 UI·로그는 stderr로 (stdout은 MCP stdio·훅 응답 전용)."""
    if sys.stderr.isatty():
        return Console(stderr=True)
    return Console(stderr=True, no_color=True, force_terminal=False, highlight=False)
