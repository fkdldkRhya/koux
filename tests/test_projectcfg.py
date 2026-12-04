from koux.projectcfg import load_project_config
from koux.types import Tone


def test_project_config_found_upwards(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".koux.yaml").write_text("tone: b2b\nexclude: ['legacy/**']\n")
    sub = tmp_path / "src" / "ui"
    sub.mkdir(parents=True)
    cfg = load_project_config(sub)
    assert cfg.tone == Tone.B2B and cfg.root == tmp_path and cfg.exclude == ["legacy/**"]


def test_missing_config_defaults_to_git_root(tmp_path):
    (tmp_path / ".git").mkdir()
    sub = tmp_path / "a"
    sub.mkdir()
    cfg = load_project_config(sub)
    assert cfg.tone is None and cfg.root == tmp_path and cfg.glossary == {}


def test_does_not_cross_git_root(tmp_path):
    (tmp_path / ".koux.yaml").write_text("tone: formal\n")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    assert load_project_config(repo).tone is None
