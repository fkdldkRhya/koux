"""Single-line structured English request log formatter."""

from datetime import datetime

from rich.text import Text

from koux.trace import Trace
from koux.types import ItemOutcome


def format_summary(trace: Trace, outcomes: list[ItemOutcome]) -> Text:
    changed = [o for o in outcomes if o.changed]
    fb = sum(1 for o in outcomes if o.fallback_reason)

    t = Text()
    t.append(datetime.fromtimestamp(trace.ts).strftime("%H:%M:%S"), style="dim")

    if fb:
        t.append("  WARN", style="bold #FBBF24")
    elif changed:
        t.append("  EDIT", style="bold #10B981")
    else:
        t.append("  PASS", style="bold #64748B")

    t.append(f"  {trace.client:<6}", style="#38BDF8")
    t.append(f"  {trace.tool:<6}", style="bold")

    if trace.tool == "polish" and len(outcomes) == 1:
        o = outcomes[0]
        if o.changed:
            t.append(f'  "{o.original}" ', style="")
            t.append("→", style="dim")
            t.append(f' "{o.polished}"', style="#10B981")
        else:
            t.append(f'  "{o.original}" ', style="dim")
            t.append("(unchanged)", style="dim")
    else:
        t.append(f"  {len(changed)}/{len(outcomes)} changed", style="#10B981" if changed else "dim")

    if fb:
        t.append(f"  · {fb} fallback", style="#FBBF24")

    t.append(f"  · {trace.total_ms / 1000:.2f}s", style="#A78BFA")
    return t
