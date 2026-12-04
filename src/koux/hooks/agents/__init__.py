from koux.hooks.agents.antigravity import AntigravityAdapter
from koux.hooks.agents.claude import ClaudeAdapter
from koux.hooks.agents.codex import CodexAdapter
from koux.hooks.agents.cursor import CursorAdapter
from koux.hooks.agents.gemini import GeminiAdapter

AGENTS: dict = {
    "claude": ClaudeAdapter(),
    "codex": CodexAdapter(),
    "cursor": CursorAdapter(),
    "gemini": GeminiAdapter(),
    "antigravity": AntigravityAdapter(),
}
