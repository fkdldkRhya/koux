"""저장소별 .koux.yaml (톤·glossary 덮어쓰기·대상/제외 경로)."""

from pathlib import Path

import yaml
from pydantic import BaseModel

from koux.types import Tone

CONFIG_NAME = ".koux.yaml"


class ProjectConfig(BaseModel):
    root: Path
    tone: Tone | None = None
    glossary: dict = {}
    include: list[str] = []
    exclude: list[str] = []


def load_project_config(start: Path) -> ProjectConfig:
    start = Path(start).resolve()
    if start.is_file():
        start = start.parent
    git_root = None
    for d in [start, *start.parents]:
        cfg = d / CONFIG_NAME
        if cfg.is_file():
            data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            return ProjectConfig(root=d, **data)
        if (d / ".git").exists():
            git_root = d
            break
    return ProjectConfig(root=git_root or start)
