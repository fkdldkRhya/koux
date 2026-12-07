import os
import sys

from rich.console import Console


def make_console() -> Console:
    """All CLI chrome and server logs go to stderr (stdout is reserved for MCP stdio, hooks, and JSON)."""
    force_color = os.environ.get("FORCE_COLOR", "").strip().lower() in ("1", "true", "yes")
    if sys.stderr.isatty() or force_color:
        return Console(stderr=True, force_terminal=True if force_color else None)
    return Console(stderr=True, no_color=True, force_terminal=False, highlight=False)
