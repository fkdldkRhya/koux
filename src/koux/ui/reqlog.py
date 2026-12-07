"""Single-line structured English request log formatter."""

from datetime import datetime

from rich.text import Text

from koux.trace import Trace, summarize_trace
from koux.types import ItemOutcome


def format_summary(trace: Trace, outcomes: list[ItemOutcome]) -> Text:
    changed = [o for o in outcomes if o.changed]
    fb = sum(1 for o in outcomes if o.fallback_reason)
    stats = summarize_trace(trace)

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

    if stats.cache_hits > 0 and stats.llm_calls == 0 and stats.gate_checked == 0:
        t.append("  · cache hit", style="#10B981")
    elif stats.cache_hits > 0:
        t.append(f"  · {stats.cache_hits} cached", style="dim")

    if stats.gate_checked > 0 and stats.gate_skipped == stats.gate_checked and stats.llm_calls == 0:
        t.append("  · gate skip", style="#10B981")
    elif stats.gate_skipped > 0:
        t.append(f"  · gate {stats.gate_skipped}/{stats.gate_checked} skip", style="dim")

    t.append(f"  · {trace.total_ms / 1000:.2f}s", style="#A78BFA")

    if stats.total_tokens is not None:
        meta_parts: list[str] = []
        if stats.cached_tokens and stats.prompt_tokens:
            pct = round(100 * stats.cached_tokens / stats.prompt_tokens)
            meta_parts.append(f"{pct}% kv-cached")
        if stats.tokens_per_sec is not None:
            meta_parts.append(f"{stats.tokens_per_sec:.1f} tok/s")
        suffix = f" ({' · '.join(meta_parts)})" if meta_parts else ""
        t.append(f"  · {stats.total_tokens:,} tok{suffix}", style="dim")

    if stats.llm_calls > 1:
        t.append(f"  · {stats.llm_calls} calls", style="dim")

    return t
