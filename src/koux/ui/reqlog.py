"""요청 한 줄 요약."""

from datetime import datetime

from rich.text import Text

from koux.trace import Trace
from koux.types import ItemOutcome


def format_summary(trace: Trace, outcomes: list[ItemOutcome]) -> Text:
    t = Text()
    t.append(datetime.fromtimestamp(trace.ts).strftime("%H:%M:%S"), style="dim")
    t.append(f"  {trace.client:<5}", style="cyan")
    t.append(f"  {trace.tool:<6}", style="bold")
    changed = [o for o in outcomes if o.changed]
    if trace.tool == "polish" and len(outcomes) == 1:
        o = outcomes[0]
        if o.changed:
            t.append(f'  "{o.original}" → ', style="")
            t.append(f'"{o.polished}"', style="green")
        else:
            t.append(f'  "{o.original}" 그대로', style="dim")
    else:
        t.append(f"  {len(outcomes)}건 → ")
        t.append(f"{len(changed)}건 수정", style="green" if changed else "dim")
    fb = sum(1 for o in outcomes if o.fallback_reason)
    if fb:
        t.append(f"  폴백 {fb}건", style="yellow")
    t.append(f"  {trace.total_ms / 1000:.1f}s", style="magenta")
    return t
