from koux.hooks.agents.claude import ClaudeAdapter
from koux.hooks.agents.codex import CodexAdapter

AGENTS: dict = {"claude": ClaudeAdapter(), "codex": CodexAdapter()}
